"""Stage 2: clean text, remove duplicates and leakage, write processed splits.

Policy (see ml/sentiment/README.md, "Preprocessing"):
- Keep the official TweetEval train / validation / test splits. The test split
  comes from a later SemEval collection, so it is a genuinely independent test.
- Missing / empty text after cleaning: dropped (there are none in TweetEval).
- Within a split, rows with the same normalised text: one copy kept if the
  labels agree; the whole group dropped if the labels conflict (label noise).
  The test split is NOT modified, so results stay comparable to the benchmark;
  its few duplicates are reported instead.
- Leakage: any train row whose normalised text also appears in validation or
  test is removed from train; any validation row also in test is removed from
  validation.

Run: ml/.venv/bin/python -m ml.sentiment.prepare_data
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

from ml.sentiment.text_preprocessing import clean_text, dedup_key

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/raw/tweeteval_sentiment"
OUT = ROOT / "data/processed/sentiment"
REPORT = ROOT / "ml/reports/sentiment"


def dedup_within(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    n_labels = df.groupby("key")["label"].transform("nunique")
    conflicting = n_labels > 1
    kept = df[~conflicting].drop_duplicates("key", keep="first")
    return kept, {"dropped_conflicting_label_rows": int(conflicting.sum()),
                  "dropped_duplicate_rows": int((~conflicting).sum() - len(kept))}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    data = {}
    log: dict = {}
    for s in ["train", "validation", "test"]:
        df = pd.read_parquet(RAW / f"{s}.parquet").rename(columns={"text": "text_raw"})
        df["text"] = df["text_raw"].map(clean_text)
        df["key"] = df["text_raw"].map(dedup_key)
        before = len(df)
        df = df[df["text"].str.len() > 0]
        log[s] = {"rows_raw": before, "dropped_empty": before - len(df)}
        data[s] = df

    for s in ["train", "validation"]:
        data[s], info = dedup_within(data[s])
        log[s].update(info)

    test_keys = set(data["test"]["key"])
    val_keys = set(data["validation"]["key"])
    m = data["validation"]["key"].isin(test_keys)
    log["validation"]["dropped_overlap_with_test"] = int(m.sum())
    data["validation"] = data["validation"][~m]
    m = data["train"]["key"].isin(test_keys | val_keys)
    log["train"]["dropped_overlap_with_validation_or_test"] = int(m.sum())
    data["train"] = data["train"][~m]

    # Final assertion: no normalised text is shared between any two splits.
    k = {s: set(d["key"]) for s, d in data.items()}
    assert not (k["train"] & k["validation"]) and not (k["train"] & k["test"]) and not (k["validation"] & k["test"])

    for s, df in data.items():
        df = df.reset_index(drop=True)[["text_raw", "text", "label"]]
        path = OUT / f"{s}.parquet"
        df.to_parquet(path, index=False)
        log[s]["rows_final"] = len(df)
        log[s]["class_counts_final"] = df["label"].value_counts().sort_index().to_dict()
        log[s]["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()

    (REPORT / "preprocessing_log.json").write_text(json.dumps(log, indent=2, default=int))
    print(json.dumps(log, indent=2, default=int))


if __name__ == "__main__":
    main()
