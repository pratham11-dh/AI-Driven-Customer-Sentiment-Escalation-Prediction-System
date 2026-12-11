"""Stage 2 for Model 2: map GoEmotions to 7 emotions, clean, de-duplicate, remove leakage.

- Official GoEmotions simplified train / validation / test splits are kept.
- Text cleaned with the same function as Model 1 (ml.sentiment.text_preprocessing).
- Labels mapped with ml.emotion.labels.MAPPING; examples whose labels are all
  unmapped are removed from every split (they have no target).
- Within train/validation: duplicate texts with identical mapped labels -> one kept;
  duplicate texts with different label sets -> all dropped (annotator disagreement).
- Leakage: train rows whose normalised text appears in validation or test are
  removed; validation rows that appear in test are removed. Test is otherwise
  untouched.

Run: ml/.venv/bin/python -m ml.emotion.prepare_data
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ml.emotion.labels import DROPPED, EMOTIONS, MAPPING, map_labels
from ml.sentiment.text_preprocessing import clean_text, dedup_key

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/raw/goemotions"
OUT = ROOT / "data/processed/emotion"
REPORT = ROOT / "ml/reports/emotion"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True); REPORT.mkdir(parents=True, exist_ok=True)
    data, log = {}, {"mapping": MAPPING, "dropped_goemotions_labels": DROPPED}
    for s in ["train", "validation", "test"]:
        df = pd.read_parquet(RAW / f"simplified_{s}.parquet").rename(columns={"text": "text_raw"})
        df["target_ids"] = df["labels"].map(map_labels)
        df["text"] = df["text_raw"].map(clean_text)
        df["key"] = df["text_raw"].map(dedup_key)
        n = len(df)
        no_target = df["target_ids"].map(len) == 0
        empty = df["text"].str.len() == 0
        df = df[~no_target & ~empty].copy()
        log[s] = {"rows_raw": n, "dropped_no_mapped_label": int(no_target.sum()), "dropped_empty": int(empty.sum())}
        data[s] = df

    for s in ["train", "validation"]:
        df = data[s]
        df["lab_key"] = df["target_ids"].map(tuple)
        conflicting = df.groupby("key")["lab_key"].transform("nunique") > 1
        kept = df[~conflicting].drop_duplicates("key")
        log[s]["dropped_conflicting_label_rows"] = int(conflicting.sum())
        log[s]["dropped_duplicate_rows"] = int((~conflicting).sum() - len(kept))
        data[s] = kept

    test_k, val_k = set(data["test"]["key"]), set(data["validation"]["key"])
    m = data["validation"]["key"].isin(test_k)
    log["validation"]["dropped_overlap_with_test"] = int(m.sum()); data["validation"] = data["validation"][~m]
    m = data["train"]["key"].isin(test_k | val_k)
    log["train"]["dropped_overlap_with_validation_or_test"] = int(m.sum()); data["train"] = data["train"][~m]
    k = {s: set(d["key"]) for s, d in data.items()}
    assert not (k["train"] & k["validation"]) and not (k["train"] & k["test"]) and not (k["validation"] & k["test"])

    for s, df in data.items():
        y = np.zeros((len(df), len(EMOTIONS)), dtype=np.int8)
        for r, ids in enumerate(df["target_ids"]):
            y[r, ids] = 1
        out = pd.DataFrame({"id": df["id"].values, "text_raw": df["text_raw"].values, "text": df["text"].values,
                            "go_labels": df["labels"].map(list).values})
        for j, e in enumerate(EMOTIONS):
            out[e] = y[:, j]
        path = OUT / f"{s}.parquet"
        out.to_parquet(path, index=False)
        log[s].update({
            "rows_final": len(out),
            "positives_per_emotion": {e: int(out[e].sum()) for e in EMOTIONS},
            "labels_per_example": {str(i): int(c) for i, c in pd.Series(y.sum(1)).value_counts().sort_index().items()},
            "single_label_share": round(float((y.sum(1) == 1).mean()), 4),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    (REPORT / "preprocessing_log.json").write_text(json.dumps(log, indent=2))
    print(json.dumps(log, indent=2))


if __name__ == "__main__":
    main()
