"""Run Models 1-3 on customer messages and return one flat score record per message.

Used both to build training features and at inference time, so the escalation model always sees
upstream outputs produced by exactly the same code, artifacts and preprocessing.
"""
from __future__ import annotations

import numpy as np

from ml.emotion.labels import EMOTIONS
from ml.emotion.predict import EmotionPredictor
from ml.intent.labels import INTENTS
from ml.intent.predict import IntentPredictor
from ml.sentiment.predict import SentimentPredictor
from ml.sentiment.text_preprocessing import clean_text

SENTIMENTS = ["negative", "neutral", "positive"]
SCORE_COLUMNS = ([f"sent_{s}" for s in SENTIMENTS] + [f"emo_{e}" for e in EMOTIONS]
                 + ["intent", "intent_conf"])


class UpstreamModels:
    def __init__(self, device: str | None = None):
        self.sent = SentimentPredictor(device=device)
        self.emo = EmotionPredictor(device=device)
        self.intent = IntentPredictor(device=device)

    def score(self, texts: list[str], batch_size: int = 64) -> list[dict]:
        """Scores for each text. Texts that are empty after cleaning get neutral placeholders (flag empty=1)."""
        out: list[dict | None] = [None] * len(texts)
        keep = [i for i, t in enumerate(texts) if clean_text(t or "")]
        order = sorted(keep, key=lambda i: len(texts[i]))          # length-sorted batches pad less
        for b in range(0, len(order), batch_size):
            idx = order[b:b + batch_size]
            batch = [texts[i] for i in idx]
            s = self.sent.predict_batch(batch, return_scores=True)
            e = self.emo.predict_proba(batch)
            it = self.intent.predict_batch(batch)
            for k, i in enumerate(idx):
                rec = {f"sent_{c}": s[k]["scores"][c] for c in SENTIMENTS}
                rec.update({f"emo_{c}": round(float(e[k, j]), 4) for j, c in enumerate(EMOTIONS)})
                rec.update({"intent": it[k]["intent"], "intent_conf": it[k]["confidence"], "empty": 0})
                out[i] = rec
        for i, r in enumerate(out):
            if r is None:
                out[i] = {**{f"sent_{c}": float(c == "neutral") for c in SENTIMENTS},
                          **{f"emo_{c}": float(c == "neutral") for c in EMOTIONS},
                          "intent": "other", "intent_conf": 0.0, "empty": 1}
        return out


def emotion_names() -> list[str]:
    return list(EMOTIONS)


def intent_names() -> list[str]:
    return list(INTENTS)


__all__ = ["UpstreamModels", "SCORE_COLUMNS", "SENTIMENTS", "emotion_names", "intent_names", "np"]
