"""Support console API: queue, conversation detail with model outputs and SHAP, actions, alerts."""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.db import Alert, Conversation, Message, RiskScore, User, utcnow
from backend.app.deps import db, staff, supervisor
from backend.app.events import STAFF, customer_room, hub
from backend.app.ml_service import get_models
from backend.app.pipeline import history_counts
from backend.app.security import make_token, verify_password
from backend.app.serializers import alert, conversation_summary, customer_message, iso, risk, staff_message

router = APIRouter(prefix="/api")


def base_rate() -> float:
    try:
        return get_models().base_rate
    except Exception:
        return 0.0124


class StaffLogin(BaseModel):
    username: str
    password: str


@router.post("/auth/staff")
def staff_login(body: StaffLogin, s: Session = Depends(db)):
    u = s.scalar(select(User).where(User.username == body.username.strip().lower()))
    if u is None or u.role not in ("agent", "supervisor", "tutor") or not verify_password(body.password, u.password_hash):
        raise HTTPException(401, "That username and password don't match a staff account.")
    return {"token": make_token(u.id, u.role), "user": _me(u)}


def _me(u: User) -> dict:
    return {"id": u.id, "name": u.name, "role": u.role, "team": u.team.name if u.team else None}


@router.get("/staff/me")
def me(user: User = Depends(staff)):
    return _me(user)


@router.get("/staff/people")
def people(user: User = Depends(staff), s: Session = Depends(db)):
    us = s.scalars(select(User).where(User.role.in_(["agent", "supervisor"])).order_by(User.name)).all()
    return [_me(u) for u in us]


def _mood(s: Session, cid: int) -> list[str]:
    rows = s.scalars(select(Message.sentiment).where(Message.conversation_id == cid, Message.sender == "customer")
                     .order_by(Message.created_at, Message.id)).all()
    return [r or "pending" for r in rows][-14:]


@router.get("/staff/queue")
def queue(status: str = Query("open", pattern="^(open|waiting|agent|bot|resolved|all)$"),
          mine: bool = False, source: str = Query("live", pattern="^(live|replay|all)$"), limit: int = 200,
          user: User = Depends(staff), s: Session = Depends(db)):
    q = select(Conversation)
    if status == "open":
        q = q.where(Conversation.status != "resolved")
    elif status != "all":
        q = q.where(Conversation.status == status)
    q = q.where(Conversation.source == source) if source != "all" else q.where(Conversation.source != "coaching")
    if mine:
        q = q.where(Conversation.agent_id == user.id)
    cs = s.scalars(q.order_by(Conversation.updated_at.desc()).limit(min(limit, 500))).all()
    br, out = base_rate(), []
    for c in cs:
        last = s.scalar(select(Message).where(Message.conversation_id == c.id)
                        .order_by(Message.created_at.desc(), Message.id.desc()).limit(1))
        out.append(conversation_summary(c, last, _mood(s, c.id), c.handoff_at if c.status == "waiting" else None,
                                        br))
    order = {"waiting": 0, "agent": 1, "bot": 2, "resolved": 3}
    out.sort(key=lambda d: (order.get(d["status"], 9), -(d["risk"]["probability"] if d["risk"] else 0)))
    return out


def _conv(s: Session, cid: int) -> Conversation:
    c = s.get(Conversation, cid)
    if c is None:
        raise HTTPException(404, "Conversation not found.")
    return c


@router.get("/staff/conversations/{cid}")
def detail(cid: int, user: User = Depends(staff), s: Session = Depends(db)):
    c = _conv(s, cid)
    msgs = s.scalars(select(Message).where(Message.conversation_id == cid).order_by(Message.created_at,
                                                                                     Message.id)).all()
    scores = s.scalars(select(RiskScore).where(RiskScore.conversation_id == cid).order_by(RiskScore.id)).all()
    alerts = s.scalars(select(Alert).where(Alert.conversation_id == cid).order_by(Alert.id)).all()
    n_prev, n_esc = history_counts(s, c)
    br = base_rate()
    return {**conversation_summary(c, msgs[-1] if msgs else None, _mood(s, cid), c.handoff_at, br),
            "customer_history": {"previous_conversations": n_prev, "previous_escalations": n_esc},
            "messages": [staff_message(m) for m in msgs],
            "risk_timeline": [{"message_id": r.message_id, "probability": r.probability, "level": r.level,
                               "created_at": iso(r.created_at)} for r in scores],
            "latest_risk": risk(scores[-1] if scores else None, br),
            "alerts": [alert(a) for a in alerts], "csat_comment": c.csat_comment,
            "first_agent_reply_at": iso(c.first_agent_reply_at), "resolved_at": iso(c.resolved_at)}


def _broadcast(c: Conversation, m: Message | None = None) -> None:
    data = {"conversation_id": c.id, "status": c.status, "agent_name": c.agent.name.split()[0] if c.agent else None}
    hub.publish(STAFF, "conversation.updated", data)
    hub.publish(customer_room(c.id), "conversation.updated", data)
    if m is not None:
        agent = c.agent.name.split()[0] if c.agent else None
        hub.publish(customer_room(c.id), "message.created",
                    {"conversation_id": c.id, "message": customer_message(m, agent), "status": c.status})
        hub.publish(STAFF, "message.created", {"conversation_id": c.id, "message": staff_message(m),
                                               "status": c.status})


@router.post("/staff/conversations/{cid}/accept")
def accept(cid: int, user: User = Depends(staff), s: Session = Depends(db)):
    c = _conv(s, cid)
    if c.status == "resolved":
        raise HTTPException(409, "This conversation is already resolved.")
    if c.agent_id and c.agent_id != user.id and c.status == "agent":
        raise HTTPException(409, f"{c.agent.name} is already handling this conversation.")
    c.agent_id, c.team_id, c.status = user.id, user.team_id, "agent"
    c.handoff_at = c.handoff_at or utcnow()
    c.escalated = True
    note = Message(conversation_id=cid, sender="bot", text=f"{user.name.split()[0]} from our support team has joined.")
    s.add(note)
    s.commit()
    _broadcast(c, note)
    return {"ok": True}


class Reply(BaseModel):
    text: str = Field(min_length=1, max_length=4000)


@router.post("/staff/conversations/{cid}/messages", status_code=201)
def reply(cid: int, body: Reply, user: User = Depends(staff), s: Session = Depends(db)):
    c = _conv(s, cid)
    if c.status == "resolved":
        raise HTTPException(409, "This conversation is resolved. The customer can start a new one.")
    if c.agent_id != user.id:
        raise HTTPException(409, "Take the conversation before replying.")
    m = Message(conversation_id=cid, sender="agent", sender_user_id=user.id, text=body.text.strip())
    s.add(m)
    c.first_agent_reply_at = c.first_agent_reply_at or utcnow()
    c.updated_at = utcnow()
    s.commit()
    _broadcast(c, m)
    return staff_message(m)


@router.post("/staff/conversations/{cid}/resolve")
def resolve(cid: int, user: User = Depends(staff), s: Session = Depends(db)):
    c = _conv(s, cid)
    c.status, c.resolved_at = "resolved", utcnow()
    for a in s.scalars(select(Alert).where(Alert.conversation_id == cid, Alert.status != "resolved")):
        a.status, a.resolved_at = "resolved", utcnow()
    note = Message(conversation_id=cid, sender="bot", text="This conversation has been marked as resolved.")
    s.add(note)
    s.commit()
    _broadcast(c, note)
    return {"ok": True}


class Assign(BaseModel):
    agent_id: int


@router.post("/staff/conversations/{cid}/assign")
def assign(cid: int, body: Assign, user: User = Depends(supervisor), s: Session = Depends(db)):
    c = _conv(s, cid)
    a = s.get(User, body.agent_id)
    if a is None or a.role not in ("agent", "supervisor"):
        raise HTTPException(404, "No staff member with that id.")
    c.agent_id, c.team_id = a.id, a.team_id
    if c.status in ("bot", "waiting"):
        c.status, c.handoff_at = "agent", c.handoff_at or utcnow()
    s.commit()
    _broadcast(c)
    return {"ok": True}


@router.get("/staff/alerts")
def alerts(status: str = Query("active", pattern="^(active|open|acknowledged|resolved|all)$"),
           source: str = Query("live", pattern="^(live|replay|all)$"), limit: int = 200,
           user: User = Depends(staff), s: Session = Depends(db)):
    q = select(Alert).join(Conversation)
    if status == "active":
        q = q.where(Alert.status != "resolved")
    elif status != "all":
        q = q.where(Alert.status == status)
    q = q.where(Conversation.source == source) if source != "all" else q.where(Conversation.source != "coaching")
    return [alert(a) for a in s.scalars(q.order_by(Alert.created_at.desc()).limit(min(limit, 500)))]


@router.post("/staff/alerts/{aid}/{action}")
def alert_action(aid: int, action: str, user: User = Depends(staff), s: Session = Depends(db)):
    a = s.get(Alert, aid)
    if a is None:
        raise HTTPException(404, "Alert not found.")
    if action == "acknowledge" and a.status == "open":
        a.status, a.acknowledged_by, a.acknowledged_at = "acknowledged", user.id, utcnow()
    elif action == "resolve":
        a.status, a.resolved_at = "resolved", utcnow()
    elif action not in ("acknowledge", "resolve"):
        raise HTTPException(404, "Unknown action.")
    s.commit()
    hub.publish(STAFF, "alert.updated", {"id": a.id, "status": a.status})
    return alert(a)
