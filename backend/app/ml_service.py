"""Loads the four trained models once and runs them for the backend.

Import order matters on macOS: ml.escalation.predict loads PyTorch's OpenMP runtime before XGBoost's (see
ml/escalation/README.md, "Serving"), so it is imported first here and nothing in the backend imports xgboost.
All inference runs on ONE worker thread (backend.app.worker), so the models are never called concurrently.
"""
from __future__ import annotations

import hashlib
from datetime import datetime

from backend.app.config import DEVICE, ESCALATION_ARTIFACTS, FAKE_MODELS

EMOTIONS = ["anger", "frustration", "sadness", "happiness", "fear", "confusion", "neutral"]


class Models:
    """Models 1-3 per message + Model 4 per conversation."""

    def __init__(self):
        from ml.escalation.predict import EscalationPredictor        # must be first (OpenMP order)
        from ml.emotion.predict import EmotionPredictor
        from ml.intent.predict import IntentPredictor
        from ml.sentiment.predict import SentimentPredictor
        from ml.sentiment.text_preprocessing import clean_text
        self.escalation = EscalationPredictor(ESCALATION_ARTIFACTS, device=DEVICE)
        self.sentiment = SentimentPredictor(device=DEVICE)
        self.emotion = EmotionPredictor(device=DEVICE)
        self.intent = IntentPredictor(device=DEVICE)
        self._clean = clean_text
        self.version = "m4-" + hashlib.sha1((ESCALATION_ARTIFACTS / "model.joblib").read_bytes()).hexdigest()[:8]
        self.base_rate = _base_rate()

    def analyze(self, texts: list[str]) -> list[dict]:
        """Models 1-3 for customer messages. Texts with nothing left after cleaning get no analysis (None)."""
        out: list[dict | None] = [None] * len(texts)
        idx = [i for i, t in enumerate(texts) if self._clean(t or "")]
        for b in range(0, len(idx), 32):
            part = idx[b:b + 32]
            batch = [texts[i] for i in part]
            s = self.sentiment.predict_batch(batch, return_scores=True)
            e = self.emotion.predict_batch(batch, return_detected=True)
            it = self.intent.predict_batch(batch)
            for k, i in enumerate(part):
                out[i] = {"sentiment": s[k]["sentiment"], "sentiment_scores": s[k]["scores"],
                          "emotion": e[k]["emotion"], "emotions": e[k]["all_emotions"],
                          "detected_emotions": e[k]["detected_emotions"],
                          "intent": it[k]["intent"], "intent_confidence": it[k]["confidence"],
                          "intent_scores": it[k]["all_intents"]}
        return out

    def risk(self, conversation: dict) -> dict:
        return self.escalation.predict(conversation, details=True)


class FakeModels:
    """Keyword stand-ins used ONLY by API tests (CONVO_FAKE_MODELS=1). Never used for real analysis."""
    version = "fake"
    base_rate = 0.0124

    def analyze(self, texts):
        out = []
        for t in texts:
            neg = any(w in t.lower() for w in ("angry", "terrible", "worst", "never", "useless"))
            out.append({"sentiment": "negative" if neg else "neutral",
                        "sentiment_scores": {"negative": 0.9 if neg else 0.1, "neutral": 0.1 if neg else 0.8,
                                             "positive": 0.0 if neg else 0.1},
                        "emotion": "anger" if neg else "neutral",
                        "emotions": {e: (0.9 if (e == "anger") == neg else 0.05) for e in EMOTIONS},
                        "detected_emotions": ["anger" if neg else "neutral"],
                        "intent": "refund_request" if "refund" in t.lower() else "order_tracking",
                        "intent_confidence": 0.9})
        return out

    def risk(self, conversation):
        neg = sum(1 for m in conversation["messages"] if m["role"] == "customer"
                  and m.get("model_outputs", {}).get("sentiment", {}).get("scores", {}).get("negative", 0) > 0.5)
        p = min(0.9, 0.005 + 0.02 * neg)
        lvl = "high" if p >= 0.0235 else "medium" if p >= 0.007 else "low"
        return {"escalation_probability": p, "escalation_prediction": p >= 0.0235, "risk_level": lvl,
                "threshold": 0.0235, "top_factors": ["Strongly negative message"] if neg else [],
                "shap": {"base_value": 0.0, "space": "log-odds before calibration", "contributions": []}}


def _base_rate() -> float:
    import json
    m = json.loads((ESCALATION_ARTIFACTS / "metrics.json").read_text())
    return float(m["validation_at_threshold"]["base_rate"])


def model_outputs(a: dict | None) -> dict:
    """Native Model 1-3 outputs in the form Model 4 accepts; neutral placeholder if the text had no content."""
    if a is None:
        return {"sentiment": {"scores": {"negative": 0.0, "neutral": 1.0, "positive": 0.0}},
                "emotion": {"all_emotions": {e: float(e == "neutral") for e in EMOTIONS}},
                "intent": {"intent": "other", "confidence": 0.0}}
    return {"sentiment": {"scores": a["sentiment_scores"]}, "emotion": {"all_emotions": a["emotions"]},
            "intent": {"intent": a["intent"], "confidence": a["intent_confidence"]}}


def conversation_payload(messages: list, previous_conversations: int, previous_escalations: int) -> dict:
    """Model 4 input from DB messages up to and including the latest customer message.

    Bot and human-agent replies both count as the company side ("agent"), as the company replies did in training.
    """
    last_c = max(i for i, m in enumerate(messages) if m.sender == "customer")
    msgs = []
    for m in messages[:last_c + 1]:
        row = {"role": "customer" if m.sender == "customer" else "agent", "text": m.text,
               "timestamp": _iso(m.created_at)}
        if m.sender == "customer":
            row["model_outputs"] = model_outputs(_analysis_of(m))
        msgs.append(row)
    return {"messages": msgs, "customer_history": {"previous_conversations": previous_conversations,
                                                   "previous_escalations": previous_escalations}}


def _analysis_of(m) -> dict | None:
    if m.sentiment is None:
        return None
    return {"sentiment_scores": m.sentiment_scores, "emotions": m.emotions, "intent": m.intent,
            "intent_confidence": m.intent_confidence}


def _iso(t: datetime) -> str:
    return t.isoformat() + "Z"


_models = None


def get_models():
    global _models
    if _models is None:
        _models = FakeModels() if FAKE_MODELS else Models()
    return _models
