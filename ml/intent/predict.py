"""Production inference for Model 3 (intent). Same interface style as Models 1 and 2.

    from ml.intent.predict import IntentPredictor
    IntentPredictor().predict("I want my money back for order 1234")
    # {"intent": "refund_request", "confidence": 0.96, "all_intents": {12 softmax probabilities}}

CLI:
    ml/.venv/bin/python -m ml.intent.predict "where is my parcel?"
    ml/.venv/bin/python -m ml.intent.predict --jsonl messages.txt
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from ml.sentiment.text_preprocessing import clean_text

DEFAULT_DIR = Path(__file__).resolve().parents[2] / "ml/artifacts/intent"
MAX_CHARS = 5000
_MENTION = re.compile(r"(?<!\w)@user\b\s*")


def prepare(text: str) -> str:
    """clean_text, then drop @-mentions. The training data has no mentions, and the word "user" occurs in 742
    account_access examples, so an unseen "@user" token pushed tweets like "@Shop thanks" to account_access with
    ~100% confidence (found 2026-12-09). Removing mentions matches the training distribution."""
    return _MENTION.sub("", clean_text(text[:MAX_CHARS])).strip()


class IntentPredictor:
    def __init__(self, artifact_dir: str | Path = DEFAULT_DIR, device: str | None = None):
        artifact_dir = Path(artifact_dir)
        if not (artifact_dir / "model").exists():
            raise FileNotFoundError(f"No trained model at {artifact_dir / 'model'}. See ml/intent/README.md.")
        cfg = json.loads((artifact_dir / "inference_config.json").read_text())
        enc = json.loads((artifact_dir / "label_encoder.json").read_text())
        self.intents = [enc["id2label"][str(i)] for i in range(len(enc["id2label"]))]
        self.max_len = cfg["max_len"]
        self.tokenizer = AutoTokenizer.from_pretrained(artifact_dir / "model")
        self.model = AutoModelForSequenceClassification.from_pretrained(artifact_dir / "model")
        self.device = torch.device(device or "cpu")
        self.model.to(self.device).eval()

    @torch.inference_mode()
    def predict_batch(self, texts: list[str]) -> list[dict]:
        if not isinstance(texts, list) or not all(isinstance(t, str) for t in texts):
            raise TypeError("texts must be a list of strings")
        if any(not clean_text(t[:MAX_CHARS]) for t in texts):
            raise ValueError(f"empty message(s) after cleaning at index "
                             f"{[i for i, t in enumerate(texts) if not clean_text(t[:MAX_CHARS])]}")
        cleaned = [prepare(t) for t in texts]
        keep = [i for i, c in enumerate(cleaned) if c]
        out: list[dict] = [{"intent": "other", "confidence": 0.0, "all_intents": {},
                            "note": "only @-mentions, nothing to classify"}] * len(texts)
        if keep:
            x = self.tokenizer([cleaned[i] for i in keep], truncation=True, max_length=self.max_len, padding=True,
                               return_tensors="pt").to(self.device)
            probs = torch.softmax(self.model(**x).logits.float(), -1).cpu()
            for i, row in zip(keep, probs):
                k = int(row.argmax())
                out[i] = {"intent": self.intents[k], "confidence": round(float(row[k]), 4),
                          "all_intents": {l: round(float(row[j]), 4) for j, l in enumerate(self.intents)}}
        return out

    def predict(self, text: str) -> dict:
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        return self.predict_batch([text])[0]


def main() -> int:
    ap = argparse.ArgumentParser(description="Classify the intent of a customer message.")
    ap.add_argument("text", nargs="?", help="message text, or '-' for stdin")
    ap.add_argument("--jsonl", type=Path, help="file with one message per line")
    ap.add_argument("--artifacts", type=Path, default=DEFAULT_DIR)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    try:
        p = IntentPredictor(a.artifacts, a.device)
        if a.jsonl:
            lines = [l for l in a.jsonl.read_text().splitlines() if l.strip()]
            for i in range(0, len(lines), 64):
                for r in p.predict_batch(lines[i:i + 64]):
                    print(json.dumps(r))
            return 0
        if a.text is None:
            ap.error("give a message, '-' for stdin, or --jsonl FILE")
        print(json.dumps(p.predict(sys.stdin.read() if a.text == "-" else a.text)))
        return 0
    except (ValueError, TypeError, FileNotFoundError) as e:
        print(json.dumps({"error": str(e)}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
