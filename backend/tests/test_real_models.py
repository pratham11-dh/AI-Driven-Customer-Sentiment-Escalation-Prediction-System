"""End-to-end with the REAL four models: a customer message goes through Models 1-3, Model 4 + SHAP and the bot.
Run in its own pytest process (it loads PyTorch and XGBoost):
    ml/.venv/bin/python -m pytest backend/tests/test_real_models.py
"""
from __future__ import annotations

import os
import tempfile
import time

import pytest

os.environ.pop("CONVO_FAKE_MODELS", None)
os.environ["CONVO_DATA_DIR"] = tempfile.mkdtemp(prefix="convo_real_")

from backend.app.config import ESCALATION_ARTIFACTS  # noqa: E402

pytestmark = pytest.mark.skipif(not (ESCALATION_ARTIFACTS / "model.joblib").exists(), reason="no trained Model 4")


def test_live_message_is_analysed_scored_explained_and_answered():
    from fastapi.testclient import TestClient

    from backend.app.config import FAKE_MODELS
    from backend.app.main import app
    from backend.app.worker import worker
    assert not FAKE_MODELS
    with TestClient(app) as c:
        assert worker.ready.wait(600), worker.error
        h = {"Authorization": "Bearer " + c.post("/api/auth/customer", json={"name": "R", "email": "r@example.com"})
             .json()["token"]}
        cid = c.post("/api/chat/conversations", headers=h).json()["id"]
        c.post(f"/api/chat/conversations/{cid}/messages", headers=h,
               json={"text": "My parcel was meant to arrive on Monday and it still hasn't come. Where is it?"})
        end = time.time() + 120
        while time.time() < end and len(c.get(f"/api/chat/conversations/{cid}", headers=h).json()["messages"]) < 3:
            time.sleep(0.2)
        msgs = c.get(f"/api/chat/conversations/{cid}", headers=h).json()["messages"]
        assert msgs[-1]["sender"] == "bot"

        from backend.app.db import SessionLocal, User
        from backend.app.security import hash_password, make_token
        with SessionLocal() as s:
            u = User(role="agent", name="Real Test", username="realtest", password_hash=hash_password("x"))
            s.add(u)
            s.commit()
            hs = {"Authorization": "Bearer " + make_token(u.id, "agent")}
        d = c.get(f"/api/staff/conversations/{cid}", headers=hs).json()
        a = d["messages"][1]["analysis"]
        assert a["sentiment"] in ("negative", "neutral", "positive")
        assert abs(sum(a["sentiment_scores"].values()) - 1) < 1e-3
        assert a["intent"] in ("delivery_issue", "order_tracking"), a["intent"]
        r = d["latest_risk"]
        assert 0 < r["probability"] < 1 and r["level"] in ("low", "medium", "high")
        assert len(r["shap"]["contributions"]) == 12
        assert all(set(x) == {"feature", "label", "value", "shap"} for x in r["shap"]["contributions"])
