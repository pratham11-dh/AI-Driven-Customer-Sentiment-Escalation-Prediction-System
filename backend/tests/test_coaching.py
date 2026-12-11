"""Coaching loop with keyword stand-in models: a tutor's ratings, better replies and topic corrections change
what the bot says next time. Fake models: 'refund' -> refund_request, anything else -> order_tracking."""
from __future__ import annotations

import os
import tempfile
import time

os.environ["CONVO_FAKE_MODELS"] = "1"
os.environ.setdefault("CONVO_DATA_DIR", tempfile.mkdtemp(prefix="convo_test_"))

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from backend.app import learning  # noqa: E402
from backend.app.db import ReplyVariant, SessionLocal, User, init_db  # noqa: E402
from backend.app.main import app  # noqa: E402
from backend.app.security import hash_password  # noqa: E402


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        init_db()
        with SessionLocal() as s:
            if not s.query(User).filter_by(username="coach1").first():
                s.add(User(role="tutor", name="Coach One", username="coach1", password_hash=hash_password("pw")))
                s.commit()
            learning.seed_bank(s)
            s.commit()
        yield c


def tutor(c):
    t = c.post("/api/auth/staff", json={"username": "coach1", "password": "pw"}).json()["token"]
    return {"Authorization": f"Bearer {t}"}


def chat(c, h, scenario, text):
    sid = c.post("/api/coach/sessions", headers=h, json={"scenario_id": scenario}).json()["id"]
    c.post(f"/api/coach/sessions/{sid}/messages", headers=h, json={"text": text})
    end = time.time() + 5
    while time.time() < end:
        v = c.get(f"/api/coach/sessions/{sid}", headers=h).json()
        if not v["bot_typing"] and v["messages"][-1]["sender"] == "bot":
            return v
        time.sleep(0.05)
    raise AssertionError("bot did not reply")


def score(c, h, v, overall=3, messages=()):
    body = {"scores": {"understanding": overall, "helpfulness": overall, "tone": overall, "overall": overall},
            "handover_verdict": "not_needed", "notes": "test", "messages": list(messages)}
    r = c.post(f"/api/coach/sessions/{v['id']}/score", headers=h, json=body)
    assert r.status_code == 200, r.text
    return r.json()


def test_scenarios_listed_and_tutor_only_sees_coaching(client):
    h = tutor(client)
    d = client.get("/api/coach/scenarios", headers=h).json()
    assert len(d["scenarios"]) == 50 and len({x["id"] for x in d["scenarios"]}) == 50
    assert client.get("/api/staff/queue", headers=h).status_code == 403          # tutors are not support staff
    cust = client.post("/api/auth/customer", json={"name": "C", "email": "coachtest@example.com"}).json()["token"]
    assert client.get("/api/coach/scenarios", headers={"Authorization": f"Bearer {cust}"}).status_code == 403


def test_better_reply_is_used_next_time(client):
    h = tutor(client)
    v = chat(client, h, "S01", "where is my lamp")
    bot = v["messages"][-1]
    assert bot["variant"]["key"] == "order_tracking.general:0"
    better = "Sorry for the wait. Standard delivery takes 3-5 working days; 'label created' means it is packed."
    out = score(client, h, v, 4, [{"message_id": bot["id"], "rating": 2, "better_reply": better}])
    assert out["learned"]["new_replies"][0]["key"] == "order_tracking.general:0"
    v2 = chat(client, h, "S01", "where is my lamp")
    assert v2["messages"][-1]["text"] == better        # tutor prior 3.5 beats the seed's 2-rated reply


def test_topic_correction_changes_the_bot_and_files_reply_under_right_topic(client):
    h = tutor(client)
    v = chat(client, h, "S12", "my money for the slippers has not come back")   # fake model says order_tracking
    cust = [m for m in v["messages"] if m["sender"] == "customer"][0]
    bot = v["messages"][-1]
    assert cust["analysis"]["bot_intent"] == "order_tracking"
    out = score(client, h, v, 2, [{"message_id": cust["id"], "corrected_intent": "refund_request"},
                                  {"message_id": bot["id"], "rating": 1,
                                   "better_reply": "Refunds arrive within 5 working days of the return reaching us."}])
    assert out["learned"]["topic_corrections"][0]["to"] == "refund_request"
    assert out["learned"]["new_replies"][0]["key"] == "refund_request.general:0"
    v2 = chat(client, h, "S12", "My money for the slippers has not come back!")
    assert [m for m in v2["messages"] if m["sender"] == "customer"][0]["analysis"]["bot_intent"] == "refund_request"
    assert v2["messages"][-1]["variant"]["key"] == "refund_request.general:0"
    csv = client.get("/api/coach/export/intent_corrections.csv", headers=h).text
    assert "refund_request" in csv.splitlines()[1]


def test_poorly_rated_reply_is_retired_only_if_an_alternative_exists(client):
    with SessionLocal() as s:
        a = ReplyVariant(key="test_key:0", text="A", source="seed")
        s.add(a)
        s.flush()
        for _ in range(3):
            learning.rate(a, 1)
        assert not learning.retire_if_poor(s, a)       # only variant: keep it
        b = ReplyVariant(key="test_key:0", text="B", source="tutor")
        s.add(b)
        s.flush()
        assert learning.retire_if_poor(s, a) and not a.active
        assert learning.pick(s, "test_key:0").text == "B"
        s.rollback()


def test_scoring_rules(client):
    h = tutor(client)
    sid = client.post("/api/coach/sessions", headers=h, json={"scenario_id": "S02"}).json()["id"]
    body = {"scores": {"understanding": 3, "helpfulness": 3, "tone": 3, "overall": 3}}
    assert client.post(f"/api/coach/sessions/{sid}/score", headers=h, json=body).status_code == 409   # nothing said
    v = chat(client, h, "S02", "which courier")
    score(client, h, v)
    assert client.post(f"/api/coach/sessions/{v['id']}/score", headers=h, json=body).status_code == 409   # twice
    assert client.post(f"/api/coach/sessions/{v['id']}/messages", headers=h, json={"text": "hi"}).status_code == 409
    p = client.get("/api/coach/progress", headers=h).json()
    assert p["totals"]["sessions"] >= 1 and p["sessions"][-1]["overall_rolling5"] is not None
    lines = client.get("/api/coach/export/sessions.jsonl", headers=h).text.strip().splitlines()
    assert len(lines) == p["totals"]["sessions"]


def test_coaching_chats_stay_out_of_staff_views(client):
    t = client.post("/api/auth/staff", json={"username": "coach1", "password": "pw"}).json()["token"]
    h = {"Authorization": f"Bearer {t}"}
    chat(client, h, "S49", "I don't want a bot, get me a person")              # hands over
    with SessionLocal() as s:
        if not s.query(User).filter_by(username="sup_c").first():
            s.add(User(role="supervisor", name="Sup", username="sup_c", password_hash=hash_password("pw")))
            s.commit()
    sh = {"Authorization": "Bearer " + client.post("/api/auth/staff", json={"username": "sup_c", "password": "pw"})
          .json()["token"]}
    q = client.get("/api/staff/queue?status=all&source=all", headers=sh).json()
    items = q if isinstance(q, list) else q.get("items", q.get("conversations", []))
    assert items is not None and all(c.get("source") != "coaching" for c in items)
    assert all(a.get("source") != "coaching" for a in client.get("/api/staff/alerts?status=all&source=all",
                                                                  headers=sh).json())
