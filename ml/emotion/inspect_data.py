"""Stage 1 for Model 2: inspect GoEmotions (simplified) and dair-ai/emotion.

Writes ml/reports/emotion/data_inspection.json.
Run: ml/.venv/bin/python -m ml.emotion.inspect_data
"""
from __future__ import annotations

import hashlib
import itertools
import json
from collections import Counter
from pathlib import Path

import pandas as pd
from transformers import AutoTokenizer

from ml.sentiment.text_preprocessing import clean_text, dedup_key

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/raw"
OUT = ROOT / "ml/reports/emotion"

GO_LABELS = ["admiration", "amusement", "anger", "annoyance", "approval", "caring", "confusion", "curiosity",
             "desire", "disappointment", "disapproval", "disgust", "embarrassment", "excitement", "fear",
             "gratitude", "grief", "joy", "love", "nervousness", "optimism", "pride", "realization", "relief",
             "remorse", "sadness", "surprise", "neutral"]
DAIR_LABELS = ["sadness", "joy", "love", "anger", "fear", "surprise"]


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def inspect_goemotions(tok) -> dict:
    rep: dict = {"splits": {}}
    keys = {}
    for s in ["train", "validation", "test"]:
        p = RAW / f"goemotions/simplified_{s}.parquet"
        df = pd.read_parquet(p)
        n_lab = df["labels"].map(len)
        c = Counter(GO_LABELS[i] for ls in df["labels"] for i in ls)
        k = df["text"].map(dedup_key); keys[s] = k
        tl = pd.Series([len(x) for x in tok(df["text"].map(clean_text).tolist())["input_ids"]])
        pairs = Counter(tuple(sorted(GO_LABELS[i] for i in pr)) for ls in df["labels"] if len(ls) > 1
                        for pr in itertools.combinations(ls, 2))
        rep["splits"][s] = {
            "sha256": sha(p), "rows": len(df), "columns": list(df.columns),
            "missing_values": {c_: int(df[c_].isna().sum()) for c_ in df.columns},
            "empty_text": int((df["text"].str.strip() == "").sum()),
            "labels_per_example": {str(k_): int(v) for k_, v in n_lab.value_counts().sort_index().items()},
            "multi_label_share": round(float((n_lab > 1).mean()), 4),
            "label_counts": dict(c.most_common()),
            "top_cooccurring_pairs": [[list(p_), n] for p_, n in pairs.most_common(12)],
            "exact_duplicate_rows_incl_first": int(df["text"].duplicated(keep=False).sum()),
            "normalised_duplicate_rows_incl_first": int(k.duplicated(keep=False).sum()),
            "unique_comment_ids": int(df["id"].nunique()),
            "share_with_name_placeholder": round(float(df["text"].str.contains(r"\[NAME\]").mean()), 4),
            "share_with_religion_placeholder": round(float(df["text"].str.contains(r"\[RELIGION\]").mean()), 4),
            "tokens_after_cleaning": {"p50": int(tl.median()), "p95": int(tl.quantile(.95)),
                                      "p99": int(tl.quantile(.99)), "max": int(tl.max())},
        }
    rep["cross_split_overlap_normalised"] = {
        "validation_in_train": int(keys["validation"].isin(set(keys["train"])).sum()),
        "test_in_train": int(keys["test"].isin(set(keys["train"])).sum()),
        "test_in_validation": int(keys["test"].isin(set(keys["validation"])).sum()),
    }
    tr = pd.read_parquet(RAW / "goemotions/simplified_train.parquet")
    rep["samples"] = {lab: tr[tr["labels"].map(lambda ls: GO_LABELS.index(lab) in ls)]
                      .sample(6, random_state=42)["text"].tolist()
                      for lab in ["anger", "annoyance", "disappointment", "confusion", "fear", "nervousness",
                                  "sadness", "joy", "gratitude", "neutral"]}
    return rep


def inspect_dair() -> dict:
    rep: dict = {"splits": {}}
    for s in ["train", "validation", "test"]:
        p = RAW / f"dair_emotion/{s}.parquet"
        df = pd.read_parquet(p)
        rep["splits"][s] = {
            "sha256": sha(p), "rows": len(df), "columns": list(df.columns),
            "missing_values": {c: int(df[c].isna().sum()) for c in df.columns},
            "label_type": "single-label",
            "label_counts": {DAIR_LABELS[i]: int(n) for i, n in df["label"].value_counts().sort_index().items()},
            "exact_duplicate_rows_incl_first": int(df["text"].duplicated(keep=False).sum()),
            "share_starting_i_feel_or_im_feeling": round(float(
                df["text"].str.contains(r"\bi (?:feel|am feeling|m feeling)\b", regex=True).mean()), 4),
            "lowercase_only_share": round(float((df["text"] == df["text"].str.lower()).mean()), 4),
        }
    tr = pd.read_parquet(RAW / "dair_emotion/train.parquet")
    rep["samples"] = {DAIR_LABELS[i]: tr[tr["label"] == i].sample(4, random_state=42)["text"].tolist()
                      for i in range(6)}
    return rep


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained("roberta-base")
    rep = {"goemotions": inspect_goemotions(tok), "dair_ai_emotion": inspect_dair()}
    (OUT / "data_inspection.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False))
    print(json.dumps(rep, indent=1, ensure_ascii=False)[:14000])


if __name__ == "__main__":
    main()
