"""Database models (SQLite by default; any SQLAlchemy URL works).

Customers never receive anything from message analysis, risk scores or alerts: those are staff-only.
"""
from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import (JSON, Boolean, DateTime, Float, ForeignKey, Integer, String, Text, create_engine, event,
                        select)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship, sessionmaker

from backend.app.config import DB_URL


def utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


engine = create_engine(DB_URL, connect_args={"check_same_thread": False} if DB_URL.startswith("sqlite") else {})


@event.listens_for(engine, "connect")
def _sqlite_pragmas(conn, _):
    if DB_URL.startswith("sqlite"):
        cur = conn.cursor()
        cur.execute("PRAGMA journal_mode=WAL")
        cur.execute("PRAGMA foreign_keys=ON")
        cur.close()


SessionLocal = sessionmaker(engine, expire_on_commit=False)


class Base(DeclarativeBase):
    pass


class Team(Base):
    __tablename__ = "teams"
    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(80), unique=True)


class User(Base):
    __tablename__ = "users"
    id: Mapped[int] = mapped_column(primary_key=True)
    role: Mapped[str] = mapped_column(String(16))                 # customer | agent | supervisor | tutor
    name: Mapped[str] = mapped_column(String(120))
    email: Mapped[str | None] = mapped_column(String(200), unique=True)
    username: Mapped[str | None] = mapped_column(String(60), unique=True)
    password_hash: Mapped[str | None] = mapped_column(String(200))
    team_id: Mapped[int | None] = mapped_column(ForeignKey("teams.id"))
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
    team: Mapped[Team | None] = relationship()


class Conversation(Base):
    __tablename__ = "conversations"
    id: Mapped[int] = mapped_column(primary_key=True)
    customer_id: Mapped[int] = mapped_column(ForeignKey("users.id"), index=True)
    # bot -> waiting (customer asked for / was handed to a person) -> agent -> resolved
    status: Mapped[str] = mapped_column(String(16), default="bot", index=True)
    source: Mapped[str] = mapped_column(String(16), default="live")    # live | replay (TWCS demo) | coaching
    team_id: Mapped[int | None] = mapped_column(ForeignKey("teams.id"))
    agent_id: Mapped[int | None] = mapped_column(ForeignKey("users.id"))
    started_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, index=True)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
    handoff_at: Mapped[datetime | None] = mapped_column(DateTime)
    handoff_reason: Mapped[str | None] = mapped_column(String(200))
    first_agent_reply_at: Mapped[datetime | None] = mapped_column(DateTime)
    resolved_at: Mapped[datetime | None] = mapped_column(DateTime)
    escalated: Mapped[bool] = mapped_column(Boolean, default=False)     # handed to a person or alert raised
    first_intent: Mapped[str | None] = mapped_column(String(40))
    risk_probability: Mapped[float | None] = mapped_column(Float)
    risk_level: Mapped[str | None] = mapped_column(String(8))
    risk_factors: Mapped[list | None] = mapped_column(JSON)
    csat: Mapped[int | None] = mapped_column(Integer)
    csat_comment: Mapped[str | None] = mapped_column(Text)
    customer: Mapped[User] = relationship(foreign_keys=[customer_id])
    agent: Mapped[User | None] = relationship(foreign_keys=[agent_id])
    team: Mapped[Team | None] = relationship()


class Message(Base):
    __tablename__ = "messages"
    id: Mapped[int] = mapped_column(primary_key=True)
    conversation_id: Mapped[int] = mapped_column(ForeignKey("conversations.id"), index=True)
    sender: Mapped[str] = mapped_column(String(10))            # customer | bot | agent
    sender_user_id: Mapped[int | None] = mapped_column(ForeignKey("users.id"))
    text: Mapped[str] = mapped_column(Text)
    client_id: Mapped[str | None] = mapped_column(String(64))
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, index=True)
    variant_id: Mapped[int | None] = mapped_column(ForeignKey("reply_variants.id"))   # bot replies: which variant
    bot_intent: Mapped[str | None] = mapped_column(String(40))     # customer msgs: topic the bot acted on
    # Models 1-3 (customer messages only)
    sentiment: Mapped[str | None] = mapped_column(String(10))
    sentiment_scores: Mapped[dict | None] = mapped_column(JSON)
    emotion: Mapped[str | None] = mapped_column(String(16))
    emotions: Mapped[dict | None] = mapped_column(JSON)
    detected_emotions: Mapped[list | None] = mapped_column(JSON)
    intent: Mapped[str | None] = mapped_column(String(40))
    intent_confidence: Mapped[float | None] = mapped_column(Float)
    analyzed_at: Mapped[datetime | None] = mapped_column(DateTime)


class RiskScore(Base):
    """Model 4 output after a customer message (the conversation as of that message)."""
    __tablename__ = "risk_scores"
    id: Mapped[int] = mapped_column(primary_key=True)
    conversation_id: Mapped[int] = mapped_column(ForeignKey("conversations.id"), index=True)
    message_id: Mapped[int] = mapped_column(ForeignKey("messages.id"))
    probability: Mapped[float] = mapped_column(Float)
    level: Mapped[str] = mapped_column(String(8))
    prediction: Mapped[bool] = mapped_column(Boolean)
    threshold: Mapped[float] = mapped_column(Float)
    top_factors: Mapped[list] = mapped_column(JSON)
    shap: Mapped[dict | None] = mapped_column(JSON)
    model_version: Mapped[str] = mapped_column(String(40))
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, index=True)


class Alert(Base):
    __tablename__ = "alerts"
    id: Mapped[int] = mapped_column(primary_key=True)
    conversation_id: Mapped[int] = mapped_column(ForeignKey("conversations.id"), index=True)
    kind: Mapped[str] = mapped_column(String(16))              # risk | request
    reason: Mapped[str] = mapped_column(String(300))
    probability: Mapped[float | None] = mapped_column(Float)
    factors: Mapped[list | None] = mapped_column(JSON)
    status: Mapped[str] = mapped_column(String(14), default="open", index=True)   # open | acknowledged | resolved
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, index=True)
    acknowledged_by: Mapped[int | None] = mapped_column(ForeignKey("users.id"))
    acknowledged_at: Mapped[datetime | None] = mapped_column(DateTime)
    resolved_at: Mapped[datetime | None] = mapped_column(DateTime)
    conversation: Mapped[Conversation] = relationship()


class ReplyVariant(Base):
    """One way of answering a bot situation (key), e.g. key "refund_request:0" = first reply about a refund.
    Seed variants come from chatbot.py; tutors add their own. Ratings decide which variant the bot prefers."""
    __tablename__ = "reply_variants"
    id: Mapped[int] = mapped_column(primary_key=True)
    key: Mapped[str] = mapped_column(String(60), index=True)
    text: Mapped[str] = mapped_column(Text)
    source: Mapped[str] = mapped_column(String(10))               # seed | tutor
    created_by: Mapped[int | None] = mapped_column(ForeignKey("users.id"))
    uses: Mapped[int] = mapped_column(Integer, default=0)
    rating_sum: Mapped[float] = mapped_column(Float, default=0.0)
    rating_n: Mapped[float] = mapped_column(Float, default=0.0)
    active: Mapped[bool] = mapped_column(Boolean, default=True)
    retired_reason: Mapped[str | None] = mapped_column(String(200))
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)


class CoachingSession(Base):
    __tablename__ = "coaching_sessions"
    id: Mapped[int] = mapped_column(primary_key=True)
    tutor_id: Mapped[int] = mapped_column(ForeignKey("users.id"))
    conversation_id: Mapped[int] = mapped_column(ForeignKey("conversations.id"))
    scenario_id: Mapped[str] = mapped_column(String(8), index=True)
    status: Mapped[str] = mapped_column(String(10), default="chatting")       # chatting | scored
    started_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
    scored_at: Mapped[datetime | None] = mapped_column(DateTime)
    scores: Mapped[dict | None] = mapped_column(JSON)          # understanding, helpfulness, tone, overall (1-5)
    handover_verdict: Mapped[str | None] = mapped_column(String(20))
    notes: Mapped[str | None] = mapped_column(Text)
    learned: Mapped[dict | None] = mapped_column(JSON)         # what the feedback changed
    conversation: Mapped[Conversation] = relationship()


class MessageFeedback(Base):
    __tablename__ = "message_feedback"
    id: Mapped[int] = mapped_column(primary_key=True)
    session_id: Mapped[int] = mapped_column(ForeignKey("coaching_sessions.id"), index=True)
    message_id: Mapped[int] = mapped_column(ForeignKey("messages.id"))
    rating: Mapped[int | None] = mapped_column(Integer)
    better_reply: Mapped[str | None] = mapped_column(Text)
    corrected_intent: Mapped[str | None] = mapped_column(String(40))


class IntentCorrection(Base):
    """Tutor says Model 3's topic was wrong. Used by the bot for near-identical messages, and exported as
    human-labelled data for retraining Model 3."""
    __tablename__ = "intent_corrections"
    id: Mapped[int] = mapped_column(primary_key=True)
    text: Mapped[str] = mapped_column(Text)
    norm: Mapped[str] = mapped_column(Text, index=True)
    predicted: Mapped[str | None] = mapped_column(String(40))
    corrected: Mapped[str] = mapped_column(String(40))
    tutor_id: Mapped[int] = mapped_column(ForeignKey("users.id"))
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)


def init_db() -> None:
    Base.metadata.create_all(engine)
    _add_missing_columns()


def _add_missing_columns() -> None:
    """Tiny migration for databases created before coaching existed (SQLite ALTER TABLE ADD COLUMN)."""
    from sqlalchemy import inspect, text
    have = {c["name"] for c in inspect(engine).get_columns("messages")}
    with engine.begin() as conn:
        if "variant_id" not in have:
            conn.execute(text("ALTER TABLE messages ADD COLUMN variant_id INTEGER REFERENCES reply_variants(id)"))
        if "bot_intent" not in have:
            conn.execute(text("ALTER TABLE messages ADD COLUMN bot_intent VARCHAR(40)"))


__all__ = ["Alert", "Base", "CoachingSession", "Conversation", "IntentCorrection", "Message", "MessageFeedback",
           "ReplyVariant", "RiskScore", "SessionLocal", "Team", "User", "engine", "init_db", "select", "utcnow"]
