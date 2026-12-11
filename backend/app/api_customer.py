"""Customer chat API. Responses never include sentiment, emotion, intent, risk or alerts.

The details endpoint returns a case summary built from the customer's own words and the assistant's replies."""
from __future__ import annotations

import re

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app import case_info, chatbot, dialogue, learning
from backend.app.db import Conversation, Message, User, utcnow
from backend.app.deps import customer, db
from backend.app.events import STAFF, customer_room, hub
from backend.app.security import make_token
from backend.app.serializers import customer_message, iso
from backend.app.worker import worker

router = APIRouter(prefix="/api")
EMAIL = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


class CustomerLogin(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    email: str = Field(max_length=200)


@router.post("/auth/customer")
def customer_login(body: CustomerLogin, s: Session = Depends(db)):
    email = body.email.strip().lower()
    if not EMAIL.match(email):
        raise HTTPException(422, "Enter an email address like name@example.com.")
    u = s.scalar(select(User).where(User.email == email))
    if u is None:
        u = User(role="customer", name=body.name.strip(), email=email)
        s.add(u)
        s.commit()
    elif u.role != "customer":
        raise HTTPException(403, "Staff accounts sign in on the support console.")
    return {"token": make_token(u.id, u.role), "user": {"id": u.id, "name": u.name, "role": u.role}}


def _own(s: Session, user: User, cid: int) -> Conversation:
    c = s.get(Conversation, cid)
    if c is None or c.customer_id != user.id:
        raise HTTPException(404, "Conversation not found.")
    return c


def _view(s: Session, c: Conversation) -> dict:
    msgs = s.scalars(select(Message).where(Message.conversation_id == c.id).order_by(Message.created_at,
                                                                                     Message.id)).all()
    agent = c.agent.name.split()[0] if c.agent else None
    return {"id": c.id, "status": c.status, "started_at": iso(c.started_at), "agent_name": agent,
            "csat": c.csat, "messages": [customer_message(m, agent) for m in msgs]}


@router.get("/chat/conversations")
def my_conversations(user: User = Depends(customer), s: Session = Depends(db)):
    cs = s.scalars(select(Conversation).where(Conversation.customer_id == user.id)
                   .order_by(Conversation.started_at.desc())).all()
    out = []
    for c in cs:
        first = s.scalar(select(Message).where(Message.conversation_id == c.id, Message.sender == "customer")
                         .order_by(Message.id).limit(1))
        out.append({"id": c.id, "status": c.status, "started_at": iso(c.started_at),
                    "preview": first.text[:80] if first else None})
    return out


@router.post("/chat/conversations")
def start_conversation(user: User = Depends(customer), s: Session = Depends(db)):
    c = Conversation(customer_id=user.id, status="bot")
    s.add(c)
    s.flush()
    g = learning.pick(s, "greeting:0")
    first = user.name.split()[0] if user.name else None
    s.add(Message(conversation_id=c.id, sender="bot", variant_id=g.id,
                  text=dialogue.render(g.text, {"first_name_comma": f" {first}," if first else ","})))
    s.commit()
    return _view(s, c)


@router.get("/chat/conversations/{cid}")
def get_conversation(cid: int, user: User = Depends(customer), s: Session = Depends(db)):
    return _view(s, _own(s, user, cid))


@router.get("/chat/conversations/{cid}/details")
def conversation_details(cid: int, user: User = Depends(customer), s: Session = Depends(db)):
    d = case_info.details(s, _own(s, user, cid))
    d["customer"] = {"name": user.name, "email": user.email}
    return d


class NewMessage(BaseModel):
    text: str = Field(min_length=1, max_length=2000)
    client_id: str | None = Field(default=None, max_length=64)


@router.post("/chat/conversations/{cid}/messages", status_code=201)
def send_message(cid: int, body: NewMessage, user: User = Depends(customer), s: Session = Depends(db)):
    c = _own(s, user, cid)
    if c.status == "resolved":
        raise HTTPException(409, "This conversation is closed. Start a new one to ask something else.")
    if not body.text.strip():
        raise HTTPException(422, "Type a message before sending.")
    if body.client_id:                                   # idempotent resend after a reconnect
        dup = s.scalar(select(Message).where(Message.conversation_id == cid, Message.client_id == body.client_id))
        if dup:
            return customer_message(dup)
    m = Message(conversation_id=cid, sender="customer", sender_user_id=user.id, text=body.text.strip(),
                client_id=body.client_id)
    s.add(m)
    c.updated_at = utcnow()
    s.commit()
    data = {"conversation_id": cid, "message": customer_message(m), "status": c.status}
    hub.publish(STAFF, "message.created", data)
    worker.submit(m.id)
    return customer_message(m)


@router.post("/chat/conversations/{cid}/handoff")
def ask_for_person(cid: int, user: User = Depends(customer), s: Session = Depends(db)):
    c = _own(s, user, cid)
    if c.status == "bot":
        c.status, c.handoff_at, c.handoff_reason, c.escalated = "waiting", utcnow(), "Customer pressed 'Talk to a person'", True
        bot = Message(conversation_id=cid, sender="bot", text=chatbot.HANDOFF["request"])
        s.add(bot)
        s.commit()
        hub.publish(STAFF, "handoff.requested", {"conversation_id": cid, "reason": c.handoff_reason})
        hub.publish(customer_room(cid), "message.created",
                    {"conversation_id": cid, "message": customer_message(bot), "status": c.status})
    return _view(s, c)


class Feedback(BaseModel):
    rating: int = Field(ge=1, le=5)
    comment: str | None = Field(default=None, max_length=1000)


@router.post("/chat/conversations/{cid}/end")
def end_conversation(cid: int, user: User = Depends(customer), s: Session = Depends(db)):
    c = _own(s, user, cid)
    if c.status != "resolved":
        c.status, c.resolved_at = "resolved", utcnow()
        s.commit()
        hub.publish(STAFF, "conversation.updated", {"conversation_id": cid, "status": "resolved"})
    return _view(s, c)


@router.post("/chat/conversations/{cid}/feedback")
def feedback(cid: int, body: Feedback, user: User = Depends(customer), s: Session = Depends(db)):
    c = _own(s, user, cid)
    if c.status != "resolved":
        raise HTTPException(409, "You can rate the conversation once it has ended.")
    c.csat, c.csat_comment = body.rating, (body.comment or "").strip() or None
    s.commit()
    return _view(s, c)
