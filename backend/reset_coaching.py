"""Delete all coaching data (sessions, feedback, topic corrections, tutor-written replies, practice chats) and reset
the reply bank's usage and ratings. Live and replay conversations are untouched.

    ml/.venv/bin/python -m backend.reset_coaching
"""
from __future__ import annotations

from sqlalchemy import delete, select, update

from backend.app import learning
from backend.app.db import (Alert, CoachingSession, Conversation, IntentCorrection, Message, MessageFeedback,
                            ReplyVariant, RiskScore, SessionLocal, init_db)


def main() -> None:
    init_db()
    with SessionLocal() as s:
        cids = s.scalars(select(Conversation.id).where(Conversation.source == "coaching")).all()
        s.execute(delete(MessageFeedback))
        s.execute(delete(CoachingSession))
        s.execute(delete(IntentCorrection))
        s.execute(delete(RiskScore).where(RiskScore.conversation_id.in_(cids)))
        s.execute(delete(Alert).where(Alert.conversation_id.in_(cids)))
        s.execute(update(Message).values(variant_id=None))
        s.execute(delete(Message).where(Message.conversation_id.in_(cids)))
        s.execute(delete(Conversation).where(Conversation.id.in_(cids)))
        s.execute(delete(ReplyVariant).where(ReplyVariant.source == "tutor"))
        s.execute(update(ReplyVariant).values(uses=0, rating_sum=0.0, rating_n=0.0, active=True, retired_reason=None))
        learning.seed_bank(s)
        s.commit()
        print(f"coaching data cleared ({len(cids)} practice chats removed); reply bank reset to the original replies")


if __name__ == "__main__":
    main()
