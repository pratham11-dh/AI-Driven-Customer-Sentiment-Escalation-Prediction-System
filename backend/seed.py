"""Create the demo support team and replay real historical conversations for the trend dashboards.

History = English retail conversations from the HELD-OUT validation/test period of TWCS (public Twitter support,
Nov-Dec 2017), never used to train any model. Their dates are shifted so they end today. Every sentiment, emotion,
intent and risk value is produced by running our four models on the real text, exactly as live chats are processed.
What is NOT real: the team structure and agent names (fictional), and which agent handled which replayed
conversation (assigned by first intent and a hash). Replayed conversations have no CSAT (TWCS has none).

Run:  ml/.venv/bin/python -m backend.seed [--conversations 700] [--reset]
"""
from __future__ import annotations

import argparse
import hashlib
import time

import pandas as pd

from backend.app import learning
from backend.app.ml_service import get_models   # first: PyTorch before XGBoost
from backend.app.config import DATA_DIR, ROOT
from backend.app.db import Alert, Base, Conversation, Message, SessionLocal, Team, User, engine, init_db, select, utcnow
from backend.app.pipeline import process_customer_message
from backend.app.security import hash_password

DEMO_PASSWORD = "larkfield-demo"      # local demo only; change before any shared deployment
TEAMS = {
    "Orders & Delivery": ["order_tracking", "delivery_issue", "order_cancellation"],
    "Payments & Refunds": ["refund_request", "payment_issue", "subscription_issue"],
    "Returns & Products": ["return_replacement", "product_complaint", "technical_support", "account_access",
                           "general_inquiry", "other"],
}
STAFF = [("maya", "Maya Okafor", "supervisor", None),
         ("tom", "Tom Becker", "agent", "Orders & Delivery"), ("priya", "Priya Nair", "agent", "Orders & Delivery"),
         ("daniel", "Daniel Reyes", "agent", "Payments & Refunds"),
         ("sofia", "Sofia Lindqvist", "agent", "Payments & Refunds"),
         ("arjun", "Arjun Mehta", "agent", "Returns & Products"), ("chloe", "Chloe Martin", "agent", "Returns & Products"),
         ("tutor", "Coach", "tutor", None)]
ESC = ROOT / "data/processed/escalation"


def seed_staff(s) -> dict:
    teams = {}
    for name in TEAMS:
        t = s.scalar(select(Team).where(Team.name == name)) or Team(name=name)
        s.add(t)
        teams[name] = t
    s.flush()
    for username, name, role, team in STAFF:
        if not s.scalar(select(User).where(User.username == username)):
            s.add(User(role=role, name=name, username=username, password_hash=hash_password(DEMO_PASSWORD),
                       team_id=teams[team].id if team else None))
    s.commit()
    return {t.name: t for t in s.scalars(select(Team))}


def pick_history(n: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    th = pd.read_parquet(ESC / "threads.parquet")
    th = th[th.split.isin(["validation", "test"]) & (th.n_messages >= 2)].sample(n, random_state=7)
    m = pd.read_parquet(ESC / "messages.parquet", columns=["thread_id", "seq", "role", "ts", "text"])
    m = m[m.thread_id.isin(th.thread_id)].sort_values(["thread_id", "seq"])
    return th.sort_values("start_ts"), m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--conversations", type=int, default=700)
    ap.add_argument("--reset", action="store_true", help="delete the database first")
    a = ap.parse_args()
    if a.reset:
        Base.metadata.drop_all(engine)
    init_db()
    models = get_models()
    with SessionLocal() as s:
        teams = seed_staff(s)
        learning.seed_bank(s)
        s.commit()
        if s.scalar(select(Conversation).where(Conversation.source == "replay").limit(1)):
            print("history already present (use --reset to rebuild)")
            return
        agents = {t: [u for u in s.scalars(select(User).where(User.team_id == teams[t].id))] for t in teams}
        th, m = pick_history(a.conversations)
        shift = pd.Timestamp(utcnow()) - (pd.to_datetime(th.end_ts).max().tz_localize(None)
                                          + pd.Timedelta(minutes=30))
        cust = m[m.role == "customer"]
        t0 = time.time()
        analyses = dict(zip(cust.index, models.analyze(cust.text.tolist())))
        print(f"Models 1-3 on {len(cust)} customer messages: {time.time() - t0:.0f}s")
        team_of = {i: t for t, intents in TEAMS.items() for i in intents}
        for k, row in enumerate(th.itertuples()):
            msgs = m[m.thread_id == row.thread_id]
            ts = [t.to_pydatetime() for t in (pd.to_datetime(msgs.ts).dt.tz_localize(None) + shift)]
            first = next((analyses[i] for i in msgs.index if i in analyses and analyses[i]), None)
            team = team_of.get(first["intent"] if first else "other", "Returns & Products")
            pool = agents[team]
            agent = pool[int(hashlib.md5(str(row.thread_id).encode()).hexdigest(), 16) % len(pool)]
            email = f"twcs-{row.customer_id}@replay.invalid"
            u = s.scalar(select(User).where(User.email == email))
            if u is None:
                u = User(role="customer", name=f"Customer {str(row.customer_id)[-5:]}", email=email)
                s.add(u)
                s.flush()
            c = Conversation(customer_id=u.id, status="resolved", source="replay", team_id=teams[team].id,
                             agent_id=agent.id, started_at=ts[0], updated_at=ts[-1], handoff_at=ts[0],
                             handoff_reason="Replayed conversation (handled by a person)", resolved_at=ts[-1])
            s.add(c)
            s.flush()
            for (i, r), t in zip(msgs.iterrows(), ts):
                is_c = r.role == "customer"
                msg = Message(conversation_id=c.id, sender="customer" if is_c else "agent", text=r.text,
                              sender_user_id=u.id if is_c else agent.id, created_at=t)
                s.add(msg)
                s.flush()
                if is_c:
                    process_customer_message(s, models, msg, live=False, analysis=analyses[i], now=t)
                elif c.first_agent_reply_at is None:
                    c.first_agent_reply_at = t
            for al in s.scalars(select(Alert).where(Alert.conversation_id == c.id)):
                al.status, al.resolved_at = "resolved", ts[-1]
            s.commit()
            if k % 100 == 0:
                print(f"replayed {k}/{len(th)}", flush=True)
        print(f"done: {len(th)} conversations replayed into {DATA_DIR}")


if __name__ == "__main__":
    main()
