"""DB rows -> JSON. Customer views never include model outputs."""
from __future__ import annotations

from backend.app.db import Alert, Conversation, Message, RiskScore


def iso(t):
    return t.isoformat() + "Z" if t else None


def customer_message(m: Message, agent_name: str | None = None) -> dict:
    return {"id": m.id, "sender": m.sender, "text": m.text, "created_at": iso(m.created_at),
            "client_id": m.client_id, "agent_name": agent_name if m.sender == "agent" else None}


def staff_message(m: Message) -> dict:
    d = {"id": m.id, "sender": m.sender, "text": m.text, "created_at": iso(m.created_at),
         "sender_user_id": m.sender_user_id, "analyzed": m.analyzed_at is not None}
    if m.sender == "customer" and m.sentiment is not None:
        d["analysis"] = {"sentiment": m.sentiment, "sentiment_scores": m.sentiment_scores, "emotion": m.emotion,
                         "emotions": m.emotions, "detected_emotions": m.detected_emotions, "intent": m.intent,
                         "intent_confidence": m.intent_confidence}
    return d


def risk(r: RiskScore | None, base_rate: float) -> dict | None:
    if r is None:
        return None
    return {"message_id": r.message_id, "probability": r.probability, "level": r.level, "prediction": r.prediction,
            "threshold": r.threshold, "times_typical": round(r.probability / base_rate, 1),
            "top_factors": r.top_factors, "shap": r.shap, "model_version": r.model_version,
            "created_at": iso(r.created_at)}


def conversation_summary(c: Conversation, last: Message | None, mood: list[str], waiting_since=None,
                         base_rate: float = 0.0124) -> dict:
    return {"id": c.id, "status": c.status, "source": c.source, "customer": {"id": c.customer.id,
                                                                            "name": c.customer.name},
            "agent": {"id": c.agent.id, "name": c.agent.name} if c.agent else None,
            "team": c.team.name if c.team else None, "first_intent": c.first_intent,
            "started_at": iso(c.started_at), "updated_at": iso(c.updated_at), "handoff_reason": c.handoff_reason,
            "risk": None if c.risk_probability is None else {
                "probability": c.risk_probability, "level": c.risk_level,
                "times_typical": round(c.risk_probability / base_rate, 1), "top_factors": c.risk_factors or []},
            "last_message": None if last is None else {"sender": last.sender, "text": last.text[:160],
                                                       "created_at": iso(last.created_at)},
            "mood": mood, "waiting_since": iso(waiting_since), "csat": c.csat}


def alert(a: Alert) -> dict:
    c = a.conversation
    return {"id": a.id, "conversation_id": a.conversation_id, "kind": a.kind, "reason": a.reason,
            "probability": a.probability, "factors": a.factors or [], "status": a.status,
            "created_at": iso(a.created_at), "acknowledged_at": iso(a.acknowledged_at),
            "resolved_at": iso(a.resolved_at), "customer": c.customer.name if c else None,
            "conversation_status": c.status if c else None, "agent": c.agent.name if c and c.agent else None}
