"""Coaching: a tutor plays the customer in a written scenario, then scores the bot. The feedback changes the bot
(see learning.py) and every session is kept as a human-labelled dataset (GET /api/coach/export)."""
from __future__ import annotations

import json
from pathlib import Path
from statistics import mean

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app import learning
from backend.app import dialogue
from backend.app.db import (CoachingSession, Conversation, IntentCorrection, Message, MessageFeedback, ReplyVariant,
                            User, utcnow)
from backend.app.deps import db, tutor
from backend.app.serializers import iso
from backend.app.worker import worker

router = APIRouter(prefix="/api/coach")
SCENARIOS = json.loads((Path(__file__).resolve().parents[1] / "coaching/scenarios.json").read_text())
BY_ID = {x["id"]: x for x in SCENARIOS}
TOPICS = sorted([*dialogue.TOPIC_NAMES, "other"])
VERDICTS = ("right_time", "too_early", "too_late", "should_have", "not_needed")


def _variant_view(v: ReplyVariant | None) -> dict | None:
    if v is None:
        return None
    return {"id": v.id, "key": v.key, "source": v.source, "uses": v.uses, "mean_rating": learning.mean_rating(v),
            "ratings": round(v.rating_n, 1), "active": v.active}


def _own(s: Session, user: User, sid: int) -> CoachingSession:
    cs = s.get(CoachingSession, sid)
    if cs is None or cs.tutor_id != user.id:
        raise HTTPException(404, "Coaching session not found.")
    return cs


def _session_view(s: Session, cs: CoachingSession) -> dict:
    conv = cs.conversation
    msgs = s.scalars(select(Message).where(Message.conversation_id == conv.id)
                     .order_by(Message.created_at, Message.id)).all()
    fb = {f.message_id: f for f in s.scalars(select(MessageFeedback).where(MessageFeedback.session_id == cs.id))}
    out = []
    for m in msgs:
        d = {"id": m.id, "sender": m.sender, "text": m.text, "created_at": iso(m.created_at)}
        if m.sender == "bot":
            d["variant"] = _variant_view(s.get(ReplyVariant, m.variant_id) if m.variant_id else None)
        else:
            d["analysis"] = None if m.analyzed_at is None else {
                "sentiment": m.sentiment, "intent": m.intent, "intent_confidence": m.intent_confidence,
                "bot_intent": m.bot_intent, "emotions": m.detected_emotions}
        if m.id in fb:
            f = fb[m.id]
            d["feedback"] = {"rating": f.rating, "better_reply": f.better_reply, "corrected_intent": f.corrected_intent}
        out.append(d)
    pending = any(m.sender == "customer" and m.analyzed_at is None for m in msgs) or (
        conv.status == "bot" and bool(msgs) and msgs[-1].sender == "customer")
    return {"id": cs.id, "status": cs.status, "scenario": BY_ID.get(cs.scenario_id), "chat_status": conv.status,
            "handoff_reason": conv.handoff_reason, "risk": {"probability": conv.risk_probability,
                                                             "level": conv.risk_level},
            "started_at": iso(cs.started_at), "scored_at": iso(cs.scored_at), "scores": cs.scores,
            "handover_verdict": cs.handover_verdict, "notes": cs.notes, "learned": cs.learned,
            "bot_typing": pending, "messages": out}


@router.get("/me")
def me(user: User = Depends(tutor)):
    return {"id": user.id, "name": user.name, "role": user.role}


@router.get("/scenarios")
def scenarios(user: User = Depends(tutor), s: Session = Depends(db)):
    done: dict[str, list] = {}
    for cs in s.scalars(select(CoachingSession).where(CoachingSession.tutor_id == user.id,
                                                      CoachingSession.status == "scored")):
        done.setdefault(cs.scenario_id, []).append(cs.scores["overall"])
    return {"topics": TOPICS, "verdicts": VERDICTS,
            "scenarios": [{**x, "times_coached": len(done.get(x["id"], [])),
                           "last_overall": done[x["id"]][-1] if x["id"] in done else None} for x in SCENARIOS]}


class StartBody(BaseModel):
    scenario_id: str


@router.post("/sessions", status_code=201)
def start(body: StartBody, user: User = Depends(tutor), s: Session = Depends(db)):
    if body.scenario_id not in BY_ID:
        raise HTTPException(404, "Unknown scenario.")
    conv = Conversation(customer_id=user.id, status="bot", source="coaching")
    s.add(conv)
    s.flush()
    g = learning.pick(s, "greeting:0")
    first = user.name.split()[0] if user.name else None
    s.add(Message(conversation_id=conv.id, sender="bot", variant_id=g.id,
                  text=dialogue.render(g.text, {"first_name_comma": f" {first}," if first else ","})))
    cs = CoachingSession(tutor_id=user.id, conversation_id=conv.id, scenario_id=body.scenario_id)
    s.add(cs)
    s.commit()
    return _session_view(s, cs)


@router.get("/sessions")
def my_sessions(user: User = Depends(tutor), s: Session = Depends(db)):
    rows = s.scalars(select(CoachingSession).where(CoachingSession.tutor_id == user.id)
                     .order_by(CoachingSession.id.desc()).limit(200)).all()
    return [{"id": c.id, "scenario_id": c.scenario_id, "title": BY_ID.get(c.scenario_id, {}).get("title"),
             "status": c.status, "started_at": iso(c.started_at), "overall": (c.scores or {}).get("overall")}
            for c in rows]


@router.get("/sessions/{sid}")
def get_session(sid: int, user: User = Depends(tutor), s: Session = Depends(db)):
    return _session_view(s, _own(s, user, sid))


class SayBody(BaseModel):
    text: str = Field(min_length=1, max_length=2000)


@router.post("/sessions/{sid}/messages", status_code=201)
def say(sid: int, body: SayBody, user: User = Depends(tutor), s: Session = Depends(db)):
    cs = _own(s, user, sid)
    if cs.status != "chatting":
        raise HTTPException(409, "This session has been scored. Start the scenario again to practise more.")
    text = body.text.strip()
    if not text:
        raise HTTPException(422, "Type a message first.")
    m = Message(conversation_id=cs.conversation_id, sender="customer", sender_user_id=user.id, text=text)
    s.add(m)
    s.commit()
    worker.submit(m.id)
    return _session_view(s, cs)


class Score(BaseModel):
    understanding: int = Field(ge=1, le=5)
    helpfulness: int = Field(ge=1, le=5)
    tone: int = Field(ge=1, le=5)
    overall: int = Field(ge=1, le=5)


class MessageNote(BaseModel):
    message_id: int
    rating: int | None = Field(default=None, ge=1, le=5)
    better_reply: str | None = Field(default=None, max_length=1500)
    corrected_intent: str | None = None


class ScoreBody(BaseModel):
    scores: Score
    handover_verdict: str | None = None
    notes: str | None = Field(default=None, max_length=4000)
    messages: list[MessageNote] = []


def _topic_key(key: str, topic: str) -> str:
    """A better reply to a *general* topic answer is re-filed under the corrected topic's general answer.
    Replies to a specific situation (chosen by a rule, not by Model 3) stay with that situation."""
    head, _, pos = key.rpartition(":")
    if head.endswith(".general") and f"{topic}.general" in dialogue.BY_KEY:
        return f"{topic}.general:{pos}"
    return key


@router.post("/sessions/{sid}/score")
def score(sid: int, body: ScoreBody, user: User = Depends(tutor), s: Session = Depends(db)):
    cs = _own(s, user, sid)
    if cs.status == "scored":
        raise HTTPException(409, "This session is already scored.")
    if body.handover_verdict and body.handover_verdict not in VERDICTS:
        raise HTTPException(422, "Unknown hand-over verdict.")
    msgs = s.scalars(select(Message).where(Message.conversation_id == cs.conversation_id)
                     .order_by(Message.created_at, Message.id)).all()
    if not any(m.sender == "customer" for m in msgs):
        raise HTTPException(409, "Say something as the customer before scoring.")
    by_id = {m.id: m for m in msgs}
    notes = {n.message_id: n for n in body.messages}
    for mid in notes:
        if mid not in by_id:
            raise HTTPException(422, f"Message {mid} is not in this session.")
    learned = {"ratings": 0, "new_replies": [], "topic_corrections": [], "retired": [], "credited_from_session": 0}

    corrected_before: dict[int, str] = {}      # bot message id -> topic correction of the customer message before it
    last_fix = None
    for m in msgs:
        n = notes.get(m.id)
        if m.sender == "customer":
            last_fix = None
            if n and n.corrected_intent:
                if n.corrected_intent not in TOPICS:
                    raise HTTPException(422, f"Unknown topic {n.corrected_intent}.")
                acted = m.bot_intent or m.intent
                if n.corrected_intent != acted:
                    s.add(IntentCorrection(text=m.text, norm=learning.normalise(m.text), predicted=acted,
                                           corrected=n.corrected_intent, tutor_id=user.id))
                    learned["topic_corrections"].append({"text": m.text[:120], "from": acted,
                                                         "to": n.corrected_intent})
                    last_fix = n.corrected_intent
        elif m.sender == "bot" and last_fix:
            corrected_before[m.id] = last_fix

    touched: set[int] = set()
    for m in msgs:
        if m.sender != "bot" or not m.variant_id:
            continue
        v = s.get(ReplyVariant, m.variant_id)
        n = notes.get(m.id)
        if n and n.rating:
            learning.rate(v, n.rating)
            learned["ratings"] += 1
            touched.add(v.id)
        elif v.key != "greeting:0":                  # unrated reply: half-weight credit from the session score
            learning.rate(v, body.scores.helpfulness, 0.5)
            learned["credited_from_session"] += 1
            touched.add(v.id)
        if n and n.better_reply and n.better_reply.strip():
            key = _topic_key(v.key, corrected_before[m.id]) if m.id in corrected_before else v.key
            nv = learning.add_variant(s, key, n.better_reply, user.id)
            if nv:
                learned["new_replies"].append({"key": key, "text": nv.text[:160]})
    for vid in touched:
        v = s.get(ReplyVariant, vid)
        if learning.retire_if_poor(s, v):
            learned["retired"].append({"key": v.key, "text": v.text[:160], "why": v.retired_reason})

    for n in body.messages:
        if n.rating or (n.better_reply or "").strip() or n.corrected_intent:
            s.add(MessageFeedback(session_id=cs.id, message_id=n.message_id, rating=n.rating,
                                  better_reply=(n.better_reply or "").strip() or None,
                                  corrected_intent=n.corrected_intent))
    cs.scores = body.scores.model_dump()
    cs.handover_verdict, cs.notes = body.handover_verdict, (body.notes or "").strip() or None
    cs.status, cs.scored_at, cs.learned = "scored", utcnow(), learned
    conv = cs.conversation
    if conv.status != "resolved":
        conv.status, conv.resolved_at = "resolved", utcnow()
    s.commit()
    return _session_view(s, cs)


@router.get("/progress")
def progress(user: User = Depends(tutor), s: Session = Depends(db)):
    done = s.scalars(select(CoachingSession).where(CoachingSession.status == "scored")
                     .order_by(CoachingSession.scored_at)).all()
    series = [{"n": i + 1, "session_id": c.id, "scenario_id": c.scenario_id,
               "title": BY_ID.get(c.scenario_id, {}).get("title"), "scored_at": iso(c.scored_at), **c.scores}
              for i, c in enumerate(done)]
    for i, r in enumerate(series):                     # rolling mean of the last 5 sessions
        w = series[max(0, i - 4):i + 1]
        r["overall_rolling5"] = round(mean(x["overall"] for x in w), 2)
    variants = s.scalars(select(ReplyVariant).where(ReplyVariant.uses > 0)
                         .order_by(ReplyVariant.key, ReplyVariant.id)).all()
    tutor_written = s.scalars(select(ReplyVariant).where(ReplyVariant.source == "tutor")).all()
    by_key: dict[str, list] = {}
    for v in {*variants, *tutor_written}:
        by_key.setdefault(v.key, []).append(v)
    replies = [{"key": k, "variants": [{**_variant_view(v), "text": v.text, "retired_reason": v.retired_reason}
                                       for v in sorted(vs, key=lambda v: v.id)]}
               for k, vs in sorted(by_key.items())]
    redo = {}                                          # scenarios coached more than once: first vs latest score
    for c in done:
        redo.setdefault(c.scenario_id, []).append(c.scores["overall"])
    repeats = [{"scenario_id": k, "title": BY_ID[k]["title"], "first": v[0], "latest": v[-1], "times": len(v)}
               for k, v in redo.items() if len(v) > 1 and k in BY_ID]
    notes = [{"session_id": c.id, "title": BY_ID.get(c.scenario_id, {}).get("title"), "notes": c.notes,
              "scored_at": iso(c.scored_at)} for c in reversed(done) if c.notes][:30]
    n_corr = len(s.scalars(select(IntentCorrection.id)).all())
    return {"sessions": series, "replies": replies, "repeats": repeats, "notes": notes,
            "totals": {"sessions": len(done), "scenarios_covered": len(redo), "scenarios_total": len(SCENARIOS),
                       "tutor_replies": len(tutor_written), "retired": sum(not v.active for v in tutor_written)
                       + len(s.scalars(select(ReplyVariant.id).where(ReplyVariant.active.is_(False),
                                                                     ReplyVariant.source == "seed")).all()),
                       "topic_corrections": n_corr}}


@router.get("/export/sessions.jsonl", response_class=PlainTextResponse)
def export_sessions(user: User = Depends(tutor), s: Session = Depends(db)):
    """One JSON line per scored session: scenario, transcript, model outputs, the tutor's scores and edits."""
    lines = []
    for cs in s.scalars(select(CoachingSession).where(CoachingSession.status == "scored").order_by(CoachingSession.id)):
        v = _session_view(s, cs)
        lines.append(json.dumps({"session_id": cs.id, "tutor_id": cs.tutor_id, "scenario": v["scenario"],
                                 "scores": cs.scores, "handover_verdict": cs.handover_verdict, "notes": cs.notes,
                                 "chat_status": v["chat_status"], "handoff_reason": v["handoff_reason"],
                                 "final_risk": v["risk"], "messages": v["messages"], "learned": cs.learned,
                                 "scored_at": v["scored_at"]}, ensure_ascii=False))
    return "\n".join(lines) + ("\n" if lines else "")


@router.get("/export/intent_corrections.csv", response_class=PlainTextResponse)
def export_corrections(user: User = Depends(tutor), s: Session = Depends(db)):
    """Human topic labels for Model 3 retraining. Columns: text, predicted, corrected, created_at."""
    import csv
    import io
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["text", "predicted", "corrected", "created_at"])
    for c in s.scalars(select(IntentCorrection).order_by(IntentCorrection.id)):
        w.writerow([c.text, c.predicted, c.corrected, iso(c.created_at)])
    return buf.getvalue()


