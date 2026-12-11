"""Production inference for Model 1 (sentiment).

Library use:
    from ml.sentiment.predict import SentimentPredictor
    p = SentimentPredictor()                     # loads ml/artifacts/sentiment once
    p.predict("My refund still hasn't arrived")  # {"sentiment": "negative", "confidence": 0.93}

CLI:
    ml/.venv/bin/python -m ml.sentiment.predict "My refund still hasn't arrived"
    echo "thanks, that fixed it" | ml/.venv/bin/python -m ml.sentiment.predict -
    ml/.venv/bin/python -m ml.sentiment.predict --jsonl messages.txt   # one message per line
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from ml.sentiment.text_preprocessing import clean_text

DEFAULT_DIR = Path(__file__).resolve().parents[2] / "ml/artifacts/sentiment"
MAX_CHARS = 5000  # guard against pathological inputs before tokenisation


class SentimentPredictor:
    def __init__(self, artifact_dir: str | Path = DEFAULT_DIR, device: str | None = None):
        artifact_dir = Path(artifact_dir)
        model_dir = artifact_dir / "model"
        if not model_dir.exists():
            raise FileNotFoundError(f"No trained model at {model_dir}. Train it first (see ml/sentiment/README.md).")
        cfg_path = artifact_dir / "inference_config.json"
        self.config = json.loads(cfg_path.read_text()) if cfg_path.exists() else {"max_len": 128}
        enc_path = artifact_dir / "label_encoder.json"
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir)
        if enc_path.exists():
            id2label = {int(k): v for k, v in json.loads(enc_path.read_text())["id2label"].items()}
        else:
            id2label = {int(k): v for k, v in self.model.config.id2label.items()}
        self.id2label = id2label
        self.device = torch.device(device or "cpu")   # CPU by default: predictable latency, no GPU needed
        self.model.to(self.device).eval()

    @torch.inference_mode()
    def predict_batch(self, texts: list[str], return_scores: bool = False) -> list[dict]:
        if not isinstance(texts, list) or not all(isinstance(t, str) for t in texts):
            raise TypeError("texts must be a list of strings")
        cleaned = [clean_text(t[:MAX_CHARS]) for t in texts]
        if any(not c for c in cleaned):
            bad = [i for i, c in enumerate(cleaned) if not c]
            raise ValueError(f"empty message(s) after cleaning at index {bad}")
        enc = self.tokenizer(cleaned, truncation=True, max_length=self.config.get("max_len", 128),
                             padding=True, return_tensors="pt").to(self.device)
        probs = torch.softmax(self.model(**enc).logits.float(), dim=-1).cpu()
        out = []
        for row in probs:
            i = int(row.argmax())
            r = {"sentiment": self.id2label[i], "confidence": round(float(row[i]), 4)}
            if return_scores:
                r["scores"] = {self.id2label[j]: round(float(row[j]), 4) for j in range(len(row))}
            out.append(r)
        return out

    def predict(self, text: str, return_scores: bool = False) -> dict:
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        return self.predict_batch([text], return_scores)[0]


def main() -> int:
    ap = argparse.ArgumentParser(description="Classify customer message sentiment.")
    ap.add_argument("text", nargs="?", help="message text, or '-' to read one message from stdin")
    ap.add_argument("--jsonl", type=Path, help="file with one message per line; prints one JSON per line")
    ap.add_argument("--scores", action="store_true", help="include all class probabilities")
    ap.add_argument("--artifacts", type=Path, default=DEFAULT_DIR)
    ap.add_argument("--device", default=None, help="cpu (default), mps or cuda")
    a = ap.parse_args()
    try:
        p = SentimentPredictor(a.artifacts, a.device)
        if a.jsonl:
            lines = [l.rstrip("\n") for l in a.jsonl.read_text().splitlines() if l.strip()]
            for i in range(0, len(lines), 64):
                for r in p.predict_batch(lines[i:i + 64], a.scores):
                    print(json.dumps(r))
            return 0
        if a.text is None:
            ap.error("give a message, '-' for stdin, or --jsonl FILE")
        text = sys.stdin.read() if a.text == "-" else a.text
        print(json.dumps(p.predict(text, a.scores)))
        return 0
    except (ValueError, TypeError, FileNotFoundError) as e:
        print(json.dumps({"error": str(e)}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
