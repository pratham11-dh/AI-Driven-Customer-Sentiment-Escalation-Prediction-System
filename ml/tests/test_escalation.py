"""Tests for Model 4 (escalation): weak-label rules, leakage guards, features and inference."""
from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pytest

from ml.escalation.common import ART, DATA
from ml.escalation.features import FACTOR_TEXT, History, Message, conversation_features, feature_names
from ml.escalation.labels import match_rules

ROOT = Path(__file__).resolve().parents[2]


# ---------------- weak-label rules (cases taken from the label audit)
@pytest.mark.parametrize("text,role,expected", [
    ("dragged up the escalator in @marksandspencer", "customer", []),
    ("PLEASE ESCALATE Order 406", "customer", ["C3_escalate_word"]),
    ("Is there any way that I can talk to an Amazon supervisor?", "customer", ["C1_manager_request"]),
    ("is there a number I can speak to a human on?", "customer", ["C2_human_request"]),
    ("call on the phone = real person named Liam that takes care of the issue", "customer", []),
    ("when I tried to complaint the chat agent Sunil treated me badly", "customer", []),
    ("I'm taking legal action by 4pm today", "customer", ["C4_formal_or_legal"]),
    ("an email will be sent by our account specialist team", "agent", []),
    ("Please DM us your order number", "agent", []),
    ("Did you happen to escalate this to our support team here?", "agent", []),
    ("Thanks for the feedback Lena, I've passed it on to the relevant team!", "agent", []),
    ("We've escalated the issue to our concerned team, we'll get back", "agent", ["A1_agent_escalated"]),
    ("I have passed your complaint to our Management Team so this can be addressed.", "agent", ["A1_agent_escalated"]),
])
def test_label_rules(text, role, expected):
    assert match_rules(text, role) == expected


# ---------------- features
T0 = datetime(2026, 12, 9, 10, tzinfo=timezone.utc)


def _scores(neg=0.1, frus=0.1, intent="delivery_issue"):
    rest = (1 - neg) / 2
    return {"sent_negative": neg, "sent_neutral": rest, "sent_positive": rest, "emo_anger": 0.05,
            "emo_frustration": frus, "emo_sadness": 0.0, "emo_happiness": 0.1, "emo_fear": 0.0,
            "emo_confusion": 0.05, "emo_neutral": 0.5, "intent": intent, "intent_conf": 0.9}


def test_features_ignore_messages_after_prediction_point():
    base = [Message("customer", T0, "where is my parcel?", _scores()),
            Message("agent", T0 + timedelta(minutes=10), "sorry, checking")]
    later = base + [Message("agent", T0 + timedelta(minutes=99), "we have escalated this to our team")]
    assert conversation_features(base) == conversation_features(later)


def test_features_without_agent_reply_and_counts():
    msgs = [Message("customer", T0, "hello?", _scores()),
            Message("customer", T0 + timedelta(minutes=30), "ANYONE THERE??", _scores(0.9, 0.8))]
    f = conversation_features(msgs, History(3, 1))
    assert len(f) == len(feature_names())
    assert f["has_agent_reply"] == 0 and f["minutes_since_last_agent"] == 30
    assert f["pending_customer_msgs"] == 2 and f["unanswered_questions"] == 2
    assert f["repeated_intent_msgs"] == 1 and f["previous_escalations"] == 1


def test_features_require_customer_message_and_scores():
    with pytest.raises(ValueError):
        conversation_features([Message("agent", T0, "hi")])
    with pytest.raises(ValueError):
        conversation_features([Message("customer", T0, "hi", None)])


def test_every_feature_has_explanation_text():
    assert set(FACTOR_TEXT) == set(feature_names())


# ---------------- data / leakage guards
needs_data = pytest.mark.skipif(not (DATA / "features.parquet").exists(), reason="features not built")


@needs_data
def test_no_prediction_point_at_or_after_trigger():
    f = pd.read_parquet(DATA / "features.parquet", columns=["thread_id", "seq", "label"])
    th = pd.read_parquet(DATA / "threads.parquet").set_index("thread_id")
    pos = f[f.label == 1].join(th.trigger_seq, on="thread_id")
    assert (pos.seq < pos.trigger_seq).all()


@needs_data
def test_splits_are_time_ordered_and_disjoint():
    th = pd.read_parquet(DATA / "threads.parquet")
    r = th.groupby("split").start_ts.agg(["min", "max"])
    assert r.loc["train", "max"] <= r.loc["validation", "min"] <= r.loc["validation", "max"] <= r.loc["test", "min"]
    f = pd.read_parquet(DATA / "features.parquet", columns=["thread_id", "split"])
    assert f.groupby("thread_id").split.nunique().max() == 1


# ---------------- inference
needs_model = pytest.mark.skipif(not (ART / "model.joblib").exists(), reason="Model 4 not trained")


def _conv(texts, gap_min=30):
    msgs = []
    for k, (role, text) in enumerate(texts):
        msgs.append({"role": role, "text": text, "timestamp": (T0 + timedelta(minutes=gap_min * k)).isoformat()})
    return {"messages": msgs}


CALM = _conv([("customer", "Hi, can you tell me when my order will arrive? Thanks!"),
              ("agent", "Hi! It's out for delivery today."), ("customer", "Great, thank you so much!")])
ANGRY = _conv([("customer", "My parcel is 2 weeks late and nobody replies."),
               ("agent", "Sorry, please DM us your order number."),
               ("customer", "I sent it yesterday. STILL nothing. This is ridiculous!!"),
               ("customer", "Why is nobody answering?? Worst service ever, I want my money back!!"),
               ("customer", "Hello?? Still waiting. Absolutely disgusting service.")], gap_min=180)


@pytest.fixture(scope="module")
def predictor():
    from ml.escalation.predict import EscalationPredictor
    return EscalationPredictor()


@needs_model
def test_output_schema_and_consistency(predictor):
    r = predictor.predict(ANGRY)
    assert set(r) == {"escalation_probability", "escalation_prediction", "risk_level", "threshold", "top_factors"}
    assert 0 <= r["escalation_probability"] <= 1
    assert r["escalation_prediction"] == (r["escalation_probability"] >= r["threshold"])
    assert r["risk_level"] in {"low", "medium", "high"}
    assert (r["risk_level"] == "high") == r["escalation_prediction"]
    assert len(r["top_factors"]) <= 3 and all(t in FACTOR_TEXT.values() for t in r["top_factors"])
    json.dumps(r)


@needs_model
def test_angry_conversation_scores_higher_than_calm(predictor):
    assert predictor.predict(ANGRY)["escalation_probability"] > predictor.predict(CALM)["escalation_probability"]


@needs_model
def test_precomputed_model_outputs_match_internal_scoring(predictor):
    from ml.emotion.predict import EmotionPredictor
    from ml.intent.predict import IntentPredictor
    from ml.sentiment.predict import SentimentPredictor
    s, e, i = SentimentPredictor(), EmotionPredictor(), IntentPredictor()
    conv = json.loads(json.dumps(ANGRY))
    for m in conv["messages"]:
        if m["role"] == "customer":
            m["model_outputs"] = {"sentiment": s.predict(m["text"], return_scores=True),
                                  "emotion": e.predict(m["text"]), "intent": i.predict(m["text"])}
    a, b = predictor.predict(conv), predictor.predict(ANGRY)
    assert abs(a["escalation_probability"] - b["escalation_probability"]) < 0.02


@needs_model
@pytest.mark.parametrize("bad", [{}, {"messages": []}, {"messages": [{"role": "bot", "text": "x", "timestamp": "2026-01-01T00:00:00"}]},
                                 {"messages": [{"role": "agent", "text": "hi", "timestamp": "2026-01-01T00:00:00"}]},
                                 {"messages": [{"role": "customer", "text": "hi"}]}])
def test_invalid_input_rejected(predictor, bad):
    with pytest.raises(ValueError):
        predictor.predict(bad)


@needs_model
def test_cli_exit_codes(tmp_path):
    good = tmp_path / "c.json"
    good.write_text(json.dumps(CALM))
    r = subprocess.run([sys.executable, "-m", "ml.escalation.predict", str(good)], cwd=ROOT, capture_output=True,
                       text=True)
    assert r.returncode == 0 and "escalation_probability" in json.loads(r.stdout)
    bad = subprocess.run([sys.executable, "-m", "ml.escalation.predict", "-"], cwd=ROOT, input="{}",
                         capture_output=True, text=True)
    assert bad.returncode == 2 and "error" in json.loads(bad.stderr.strip().splitlines()[-1])


def test_import_order_guard_gives_clear_error_not_segfault():
    """XGBoost loaded before PyTorch segfaults on macOS; predict.py must refuse with a clear ImportError instead."""
    code = ("import xgboost\ntry:\n    import ml.escalation.predict\nexcept ImportError as e:\n    print('GUARD', e)\n")
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0 and "GUARD" in r.stdout


@needs_model
def test_predictor_first_then_upstream_models_no_crash():
    """Fresh process: Model 4 loaded first, then Models 1-3 run inside predict() (previously segfaulted)."""
    code = ("from ml.escalation.predict import EscalationPredictor\n"
            "from ml.tests.test_escalation import ANGRY\n"
            "print(EscalationPredictor(device='cpu').predict(ANGRY)['risk_level'])\n")
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-500:]


@needs_model
@pytest.mark.parametrize("conv", [ANGRY, CALM])
def test_listed_factors_are_true_for_the_conversation(predictor, conv):
    from ml.escalation.features import phrase_is_true
    r = predictor.predict(conv, details=True)
    for d in r["factor_details"]:
        assert d["shap"] > 0
        assert phrase_is_true(d["feature"], d["value"], predictor.medians[d["feature"]], predictor.p75[d["feature"]])
