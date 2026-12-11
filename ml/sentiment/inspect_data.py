"""Stage 1: inspect the TweetEval sentiment dataset before any training.

Writes ml/reports/sentiment/data_inspection.json and .md.
Run: ml/.venv/bin/python -m ml.sentiment.inspect_data
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import pandas as pd
from transformers import AutoTokenizer

from ml.sentiment.text_preprocessing import clean_text, dedup_key

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/raw/tweeteval_sentiment"
OUT = ROOT / "ml/reports/sentiment"
LABELS = {0: "negative", 1: "neutral", 2: "positive"}
SEED = 42


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    splits = {s: pd.read_parquet(RAW / f"{s}.parquet") for s in ["train", "validation", "test"]}
    rep: dict = {"source": "cardiffnlp/tweet_eval (config: sentiment), SemEval-2017 Task 4A",
                 "files": {s: {"sha256": sha256(RAW / f"{s}.parquet")} for s in splits}, "splits": {}}

    keys = {}
    for name, df in splits.items():
        text = df["text"]
        empty = text.isna() | (text.fillna("").str.strip() == "")
        lens_words = text.fillna("").str.split().str.len()
        tok_lens = [len(x) for x in tok(text.fillna("").map(clean_text).tolist(), truncation=False)["input_ids"]]
        tl = pd.Series(tok_lens)
        k = text.fillna("").map(dedup_key)
        keys[name] = k
        dup_exact = text.duplicated(keep=False)
        dup_norm = k.duplicated(keep=False)
        # same normalised text but different labels inside this split = label noise
        g = pd.DataFrame({"k": k, "y": df["label"]}).groupby("k")["y"].nunique()
        conflicting = int((g > 1).sum())
        rep["splits"][name] = {
            "rows": len(df),
            "columns": {c: str(t) for c, t in df.dtypes.items()},
            "missing_values": df.isna().sum().to_dict(),
            "empty_text": int(empty.sum()),
            "label_values": sorted(df["label"].unique().tolist()),
            "class_counts": {LABELS[i]: int(c) for i, c in df["label"].value_counts().sort_index().items()},
            "class_share": {LABELS[i]: round(float(c), 4) for i, c in df["label"].value_counts(normalize=True).sort_index().items()},
            "exact_duplicate_rows_incl_first": int(dup_exact.sum()),
            "normalised_duplicate_rows_incl_first": int(dup_norm.sum()),
            "normalised_duplicate_groups_with_conflicting_labels": conflicting,
            "words": {"mean": round(float(lens_words.mean()), 1), "max": int(lens_words.max())},
            "distilbert_tokens_after_cleaning": {q: int(tl.quantile(v)) for q, v in
                                                 [("p50", .5), ("p95", .95), ("p99", .99), ("max", 1.0)]},
            "share_with_url_token": round(float(text.str.contains(r"\bhttp", regex=True).mean()), 4),
            "share_with_user_mention": round(float(text.str.contains("@user", regex=False).mean()), 4),
            "share_with_emoji": round(float(text.map(lambda t: any(ch in __import__('emoji').EMOJI_DATA for ch in t)).mean()), 4),
            "share_non_ascii": round(float(text.map(lambda t: bool(re.search(r"[^\x00-\x7f]", t))).mean()), 4),
        }

    def overlap(a, b):
        return int(keys[a].isin(set(keys[b])).sum())
    rep["cross_split_overlap_normalised"] = {
        "train_in_validation": overlap("validation", "train"),
        "train_in_test": overlap("test", "train"),
        "validation_in_test": overlap("test", "validation"),
    }

    samples = {}
    tr = splits["train"]
    for i, lab in LABELS.items():
        samples[lab] = tr[tr["label"] == i].sample(15, random_state=SEED)["text"].tolist()
    rep["random_samples_train"] = samples

    (OUT / "data_inspection.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False))
    print(json.dumps({k: v for k, v in rep.items() if k != "random_samples_train"}, indent=2))


if __name__ == "__main__":
    main()
