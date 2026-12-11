"""API tests with keyword stand-in models (CONVO_FAKE_MODELS=1): routing, auth, privacy, handoff, alerts.
The real models are exercised by backend/tests/test_real_models.py."""
from __future__ import annotations

import os
import tempfile
import time

os.environ["CONVO_FAKE_MODELS"] = "1"
os.environ["CONVO_DATA_DIR"] = tempfile.mkdtemp(prefix="convo_test_")

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from backend.app.chatbot import escalation_request  # noqa: E402
from backend.app.db import SessionLocal, User, init_db  # noqa: E402
from backend.app.main import app  # noqa: E402
from backend.app.pipeline import alert_decisions  # noqa: E402
from backend.app.security import hash_password, make_token, read_token  # noqa: E402

ANALYSIS_KEYS = {"sentiment", "emotion", "intent", "analysis", "risk", "risk_level", "top_factors", "shap"}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        init_db()
        with SessionLocal() as s:
            if not s.query(User).filter_by(username="tester").first():
                s.add(User(role="agent", name="Test Agent", username="tester", password_hash=hash_password("pw")))
                s.add(User(role="supervisor", name="Test Super", username="boss", password_hash=hash_password("pw")))
                s.commit()
        yield c


def customer(c, email="a@example.com"):
    t = c.post("/api/auth/customer", json={"name": "Asha", "email": email}).json()["token"]
    return {"Authorization": f"Bearer {t}"}


def staff(c, user="tester"):
    t = c.post("/api/auth/staff", json={"username": user, "password": "pw"}).json()["token"]
    return {"Authorization": f"Bearer {t}"}


def wait_for(fn, timeout=5.0):
    end = time.time() + timeout
    while time.time() < end:
        r = fn()
        if r:
            return r
        time.sleep(0.05)
    raise AssertionError("condition not met in time")


def test_token_roundtrip_and_tamper():
    t = make_token(7, "agent")
    assert read_token(t)["uid"] == 7
    assert read_token(t[:-2] + "xx") is None
    assert read_token("garbage") is None


def test_bad_logins(client):
    assert client.post("/api/auth/staff", json={"username": "tester", "password": "wrong"}).status_code == 401
    assert client.post("/api/auth/customer", json={"name": "A", "email": "not-an-email"}).status_code == 422


def test_customer_cannot_use_staff_api(client):
    h = customer(client)
    assert client.get("/api/staff/queue", headers=h).status_code == 403
    assert client.get("/api/staff/analytics/overview", headers=h).status_code == 403
    assert client.get("/api/chat/conversations").status_code == 401


def test_customer_never_sees_model_outputs(client):
    h = customer(client, "privacy@example.com")
    cid = client.post("/api/chat/conversations", headers=h).json()["id"]
    client.post(f"/api/chat/conversations/{cid}/messages", headers=h, json={"text": "where is my order"})
    v = wait_for(lambda: (r := client.get(f"/api/chat/conversations/{cid}", headers=h).json())
                 and len(r["messages"]) >= 3 and r)
    for m in v["messages"]:
        assert not ANALYSIS_KEYS & set(m)
    assert not ANALYSIS_KEYS & set(v)


def test_other_customers_conversation_is_hidden(client):
    h1, h2 = customer(client, "one@example.com"), customer(client, "two@example.com")
    cid = client.post("/api/chat/conversations", headers=h1).json()["id"]
    assert client.get(f"/api/chat/conversations/{cid}", headers=h2).status_code == 404
    assert client.post(f"/api/chat/conversations/{cid}/messages", headers=h2, json={"text": "hi"}).status_code == 404


def test_idempotent_resend(client):
    h = customer(client, "dup@example.com")
    cid = client.post("/api/chat/conversations", headers=h).json()["id"]
    a = client.post(f"/api/chat/conversations/{cid}/messages", headers=h, json={"text": "hello", "client_id": "x1"})
    b = client.post(f"/api/chat/conversations/{cid}/messages", headers=h, json={"text": "hello", "client_id": "x1"})
    assert a.json()["id"] == b.json()["id"]


def test_manager_request_hands_off_and_alerts(client):
    h, hs = customer(client, "mgr@example.com"), staff(client)
    cid = client.post("/api/chat/conversations", headers=h).json()["id"]
    client.post(f"/api/chat/conversations/{cid}/messages", headers=h, json={"text": "I want to speak to a manager"})
    wait_for(lambda: client.get(f"/api/chat/conversations/{cid}", headers=h).json()["status"] == "waiting")
    d = client.get(f"/api/staff/conversations/{cid}", headers=hs).json()
    assert d["messages"][1]["analysis"]["intent"]                  # staff see the analysis
    assert d["latest_risk"]["probability"] > 0
    assert any(a["kind"] == "request" for a in d["alerts"])
    assert any(q["id"] == cid for q in client.get("/api/staff/queue?status=waiting", headers=hs).json())


def test_agent_flow_take_reply_resolve_rate(client):
    h, hs = customer(client, "flow@example.com"), staff(client)
    cid = client.post("/api/chat/conversations", headers=h).json()["id"]
    client.post(f"/api/chat/conversations/{cid}/handoff", headers=h)
    assert client.post(f"/api/staff/conversations/{cid}/messages", headers=hs, json={"text": "hi"}).status_code == 409
    assert client.post(f"/api/staff/conversations/{cid}/accept", headers=hs).status_code == 200
    assert client.post(f"/api/staff/conversations/{cid}/messages", headers=hs, json={"text": "On it."}).status_code == 201
    v = client.get(f"/api/chat/conversations/{cid}", headers=h).json()
    assert v["status"] == "agent" and v["agent_name"] == "Test" and v["messages"][-1]["sender"] == "agent"
    assert client.post(f"/api/chat/conversations/{cid}/feedback", headers=h, json={"rating": 5}).status_code == 409
    client.post(f"/api/staff/conversations/{cid}/resolve", headers=hs)
    assert client.post(f"/api/chat/conversations/{cid}/feedback", headers=h, json={"rating": 4}).json()["csat"] == 4
    assert client.post(f"/api/chat/conversations/{cid}/messages", headers=h, json={"text": "x"}).status_code == 409


def test_assign_is_supervisor_only(client):
    h = customer(client, "assign@example.com")
    cid = client.post("/api/chat/conversations", headers=h).json()["id"]
    agent_id = next(p["id"] for p in client.get("/api/staff/people", headers=staff(client)).json()
                    if p["name"] == "Test Agent")
    assert client.post(f"/api/staff/conversations/{cid}/assign", headers=staff(client),
                       json={"agent_id": agent_id}).status_code == 403
    assert client.post(f"/api/staff/conversations/{cid}/assign", headers=staff(client, "boss"),
                       json={"agent_id": agent_id}).status_code == 200


def test_analytics_endpoints(client):
    hs = staff(client)
    ov = client.get("/api/staff/analytics/overview?days=7", headers=hs).json()
    assert ov["conversations"] >= 1 and "now" in ov
    tr = client.get("/api/staff/analytics/sentiment-trend?days=7&group=team", headers=hs).json()
    assert len(tr["dates"]) == 8
    assert client.get("/api/staff/analytics/breakdown", headers=hs).status_code == 200
    assert client.get("/api/staff/analytics/agents", headers=hs).status_code == 200


def test_alert_rule_is_one_open_alert_per_kind():
    assert alert_decisions("high", None, set()) == [("risk", "Escalation risk entered the high band")]
    assert alert_decisions("high", None, {"risk"}) == []
    assert [k for k, _ in alert_decisions("low", "C4_formal_or_legal", set())] == ["request"]
    assert alert_decisions("medium", "C2_human_request", set()) == []       # asking for a person is a handoff


@pytest.mark.parametrize("text,expected", [
    ("can I talk to a real person please", True), ("I want a manager", True), ("I will file a formal complaint", True),
    ("where is my parcel", False), ("the escalator in your store is broken", False)])
def test_escalation_request_detection(text, expected):
    assert (escalation_request(text) is not None) == expected


# Conversation policy (situations, memory, offers, hand-overs) is tested in test_dialogue.py.


def test_case_details_for_the_side_panel(client):
    h = customer(client, "details@example.com")
    cid = client.post("/api/chat/conversations", headers=h).json()["id"]
    d = client.get(f"/api/chat/conversations/{cid}/details", headers=h).json()
    assert d["case_ref"].startswith("LFC-") and d["orders"] == [] and d["suggestions"]   # opening chips
    client.post(f"/api/chat/conversations/{cid}/messages", headers=h,
                json={"text": "My order LF-20644 never came, I paid £49.99. Call me on 07700 900123"})
    wait_for(lambda: len(client.get(f"/api/chat/conversations/{cid}", headers=h).json()["messages"]) >= 3)
    d = client.get(f"/api/chat/conversations/{cid}/details", headers=h).json()
    assert d["orders"] == ["LF-20644"] and d["amounts"] == ["£49.99"] and d["phones"] == ["07700 900123"]
    assert d["customer"]["email"] == "details@example.com"
    assert not ANALYSIS_KEYS & set(d)
    other = customer(client, "nosy@example.com")
    assert client.get(f"/api/chat/conversations/{cid}/details", headers=other).status_code == 404
