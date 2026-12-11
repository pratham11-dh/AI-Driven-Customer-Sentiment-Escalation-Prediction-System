"""Production inference for Model 2 (emotion). Same interface style as Model 1.

Library:
    from ml.emotion.predict import EmotionPredictor
    p = EmotionPredictor()
    p.predict("I've asked three times and still no answer")
    # {"emotion": "frustration", "confidence": 0.91, "all_emotions": {...7 probabilities...}}

CLI:
    ml/.venv/bin/python -m ml.emotion.predict "I've asked three times and still no answer"
    ml/.venv/bin/python -m ml.emotion.predict --jsonl messages.txt --detected

"all_emotions" holds independent sigmoid probabilities from the trained model
(multi-label), so they do not sum to 1. "emotion" is the primary emotion chosen
by the rule stored in inference_config.json. With return_detected=True the
result also lists every emotion above its validation-tuned threshold.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from ml.sentiment.text_preprocessing import clean_text

DEFAULT_DIR = Path(__file__).resolve().parents[2] / "ml/artifacts/emotion"
MAX_CHARS = 5000


class EmotionPredictor:
    def __init__(self, artifact_dir: str | Path = DEFAULT_DIR, device: str | None = None):
        artifact_dir = Path(artifact_dir)
        if not (artifact_dir / "model").exists():
            raise FileNotFoundError(f"No trained model at {artifact_dir / 'model'}. See ml/emotion/README.md.")
        cfg = json.loads((artifact_dir / "inference_config.json").read_text())
        self.emotions: list[str] = cfg["emotions"]
        self.thresholds = np.array([cfg["thresholds"][e] for e in self.emotions])
        self.primary_rule: str = cfg["primary_rule"]
        self.max_len: int = cfg["max_len"]
        self.tokenizer = AutoTokenizer.from_pretrained(artifact_dir / "model")
        self.model = AutoModelForSequenceClassification.from_pretrained(artifact_dir / "model")
        self.device = torch.device(device or "cpu")
        self.model.to(self.device).eval()

    @torch.inference_mode()
    def predict_proba(self, texts: list[str]) -> np.ndarray:
        if not isinstance(texts, list) or not all(isinstance(t, str) for t in texts):
            raise TypeError("texts must be a list of strings")
        cleaned = [clean_text(t[:MAX_CHARS]) for t in texts]
        if any(not c for c in cleaned):
            raise ValueError(f"empty message(s) after cleaning at index {[i for i, c in enumerate(cleaned) if not c]}")
        enc = self.tokenizer(cleaned, truncation=True, max_length=self.max_len, padding=True,
                             return_tensors="pt").to(self.device)
        return torch.sigmoid(self.model(**enc).logits.float()).cpu().numpy()

    def _format(self, p: np.ndarray, return_detected: bool) -> dict:
        score = p / self.thresholds if self.primary_rule == "prob_over_threshold" else p
        i = int(np.argmax(score))
        r = {"emotion": self.emotions[i], "confidence": round(float(p[i]), 4),
             "all_emotions": {e: round(float(p[j]), 4) for j, e in enumerate(self.emotions)}}
        if return_detected:
            det = [e for j, e in enumerate(self.emotions) if p[j] >= self.thresholds[j]]
            r["detected_emotions"] = det or [self.emotions[i]]
        return r

    def predict_batch(self, texts: list[str], return_detected: bool = False) -> list[dict]:
        return [self._format(row, return_detected) for row in self.predict_proba(texts)]

    def predict(self, text: str, return_detected: bool = False) -> dict:
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        return self.predict_batch([text], return_detected)[0]


def main() -> int:
    ap = argparse.ArgumentParser(description="Detect the emotion in a customer message.")
    ap.add_argument("text", nargs="?", help="message text, or '-' for stdin")
    ap.add_argument("--jsonl", type=Path, help="file with one message per line")
    ap.add_argument("--detected", action="store_true", help="also list all emotions above threshold")
    ap.add_argument("--artifacts", type=Path, default=DEFAULT_DIR)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    try:
        p = EmotionPredictor(a.artifacts, a.device)
        if a.jsonl:
            lines = [l for l in a.jsonl.read_text().splitlines() if l.strip()]
            for i in range(0, len(lines), 64):
                for r in p.predict_batch(lines[i:i + 64], a.detected):
                    print(json.dumps(r))
            return 0
        if a.text is None:
            ap.error("give a message, '-' for stdin, or --jsonl FILE")
        print(json.dumps(p.predict(sys.stdin.read() if a.text == "-" else a.text, a.detected)))
        return 0
    except (ValueError, TypeError, FileNotFoundError) as e:
        print(json.dumps({"error": str(e)}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
