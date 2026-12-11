"""What happens after a customer message: Models 1-3 -> Model 4 + SHAP -> alerts -> bot reply.

Used by the live worker and by the history replay (seed), so both produce data the same way.
"""
from __future__ import annotations

import logging

from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app import chatbot, dialogue, learning
from backend.app.db import Alert, Conversation, Message, ReplyVariant, RiskScore, utcnow
from backend.app.ml_service import conversation_payload

log = logging.getLogger("convo.pipeline")
ALERT_RULES = {"C1_manager_request": "Customer asked for a manager",
               "C3_escalate_word": "Customer asked to escalate",
               "C4_formal_or_legal": "Customer mentioned a formal complaint or legal action"}


def alert_decisions(level: str, request_rule: str | None, open_kinds: set[str]) -> list[tuple[str, str]]:
    """Pure rule: at most one open alert per kind per conversation.

    risk:    Model 4 risk enters the high band (probability >= the validation-chosen threshold)
    request: the customer explicitly asks for a manager, to escalate, or mentions a formal complaint/legal action
    """
    out = []
    if request_rule in ALERT_RULES and "request" not in open_kinds:
        out.append(("request", ALERT_RULES[request_rule]))
    if level == "high" and "risk" not in open_kinds:
        out.append(("risk", "Escalation risk entered the high band"))
    return out


def history_counts(s: Session, conv: Conversation) -> tuple[int, int]:
    flags = s.scalars(select(Conversation.escalated).where(
        Conversation.customer_id == conv.customer_id, Conversation.started_at < conv.started_at)).all()
    return len(flags), sum(bool(f) for f in flags)


def process_customer_message(s: Session, models, msg: Message, live: bool = True, analysis: dict | None = None,
                             now=None) -> dict:
    """Analyse one customer message and update the conversation. Returns the events to publish."""
    conv = s.get(Conversation, msg.conversation_id)
    events = {"staff": [], "customer": []}
    intent_scores = None
    if msg.analyzed_at is None:
        a = analysis if analysis is not None else models.analyze([msg.text])[0]
        if a:
            intent_scores = a.get("intent_scores")
            for k, v in a.items():
                if k != "intent_scores":                     # kept in memory only, for clarifying questions
                    setattr(msg, k, v)
        msg.analyzed_at = now or utcnow()
        if conv.first_intent is None and a:
            conv.first_intent = a["intent"]

    msgs = s.scalars(select(Message).where(Message.conversation_id == conv.id, Message.id <= msg.id)
                     .order_by(Message.created_at, Message.id)).all()
    prev_n, prev_esc = history_counts(s, conv)
    r = models.risk(conversation_payload(msgs, prev_n, prev_esc))
    rs = RiskScore(conversation_id=conv.id, message_id=msg.id, probability=r["escalation_probability"],
                   level=r["risk_level"], prediction=r["escalation_prediction"], threshold=r["threshold"],
                   top_factors=r["top_factors"], shap=r.get("shap"), model_version=models.version,
                   created_at=now or utcnow())
    s.add(rs)
    conv.risk_probability, conv.risk_level, conv.risk_factors = rs.probability, rs.level, rs.top_factors
    conv.updated_at = now or utcnow()
    events["staff"].append(("message.analyzed", {"conversation_id": conv.id, "message_id": msg.id}))
    events["staff"].append(("risk.updated", {"conversation_id": conv.id, "probability": rs.probability,
                                             "level": rs.level, "top_factors": rs.top_factors}))

    req = chatbot.escalation_request(msg.text)
    open_kinds = set(s.scalars(select(Alert.kind).where(Alert.conversation_id == conv.id,
                                                        Alert.status != "resolved")).all())
    coaching = conv.source == "coaching"
    for kind, reason in ([] if coaching else alert_decisions(rs.level, req, open_kinds)):
        al = Alert(conversation_id=conv.id, kind=kind, reason=reason, probability=rs.probability,
                   factors=rs.top_factors, created_at=now or utcnow())
        s.add(al)
        s.flush()
        conv.escalated = True
        events["staff"].append(("alert.created", {"id": al.id, "conversation_id": conv.id, "kind": kind,
                                                  "reason": reason, "probability": rs.probability}))

    if live and conv.status == "bot":
        before = [m for m in msgs if m.id != msg.id]
        vids = {m.variant_id for m in before if m.variant_id}
        keys = {v.id: v.key for v in s.scalars(select(ReplyVariant).where(ReplyVariant.id.in_(vids)))} if vids else {}
        turns = [dialogue.Turn(m.sender, m.text, keys.get(m.variant_id)) for m in before]
        full = None if msg.sentiment is None else {"intent": msg.intent, "intent_confidence": msg.intent_confidence,
                                                   "sentiment": msg.sentiment, "detected_emotions": msg.detected_emotions}
        fixed = learning.corrected_intent(s, msg.text) if full else None   # a tutor corrected a near-identical message
        first = conv.customer.name.split()[0] if conv.customer and conv.customer.name else None
        d = dialogue.decide(msg.text, full, rs.level, turns, first_name=first, forced_topic=fixed,
                            intent_scores=intent_scores)
        msg.bot_intent = d.topic
        handoff = d.handoff
        v = learning.pick(s, d.key)
        text = dialogue.render(v.text, d.slots, d.prefix if v.source == "seed" else "")
        bot = Message(conversation_id=conv.id, sender="bot", text=text, variant_id=v.id)
        s.add(bot)
        if handoff:
            conv.status, conv.handoff_at, conv.handoff_reason, conv.escalated = "waiting", utcnow(), handoff, True
            events["staff"].append(("handoff.requested", {"conversation_id": conv.id, "reason": handoff}))
        s.flush()
        payload = {"conversation_id": conv.id, "message": {"id": bot.id, "sender": "bot", "text": bot.text,
                                                           "created_at": bot.created_at.isoformat() + "Z"},
                   "status": conv.status}
        events["customer"].append(("message.created", payload))
        events["staff"].append(("message.created", payload))
    s.commit()
    if coaching:                                   # tutor practice chats never reach the support team
        events["staff"] = []
    return events
