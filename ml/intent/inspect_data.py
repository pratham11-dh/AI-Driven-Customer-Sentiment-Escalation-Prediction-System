"""Stage 1 for Model 3: inspect Bitext, BANKING77 and CLINC150 (plus).

Writes ml/reports/intent/data_inspection.json.
Run: ml/.venv/bin/python -m ml.intent.inspect_data
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import pandas as pd

from ml.sentiment.text_preprocessing import dedup_key

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/raw"
OUT = ROOT / "ml/reports/intent"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def label_names(card: Path, config_marker: str | None = None) -> list[str]:
    """Read ClassLabel names from a HF dataset card (YAML block)."""
    txt = card.read_text()
    if config_marker:
        txt = txt[txt.index(config_marker):]
    block = txt[txt.index("names:"):]
    names = []
    for line in block.splitlines()[1:]:
        m = re.match(r"\s+'?(\d+)'?: (.+)", line)
        if not m:
            break
        names.append(m.group(2).strip().strip("'\""))
    return names


def basic(df: pd.DataFrame, text: str, label: str) -> dict:
    k = df[text].map(dedup_key)
    conflicts = df.assign(k=k).groupby("k")[label].nunique()
    return {"rows": len(df), "columns": list(df.columns),
            "missing_values": {c: int(df[c].isna().sum()) for c in df.columns},
            "empty_text": int((df[text].fillna("").str.strip() == "").sum()),
            "exact_duplicate_rows_incl_first": int(df[text].duplicated(keep=False).sum()),
            "normalised_duplicate_rows_incl_first": int(k.duplicated(keep=False).sum()),
            "normalised_dup_groups_with_conflicting_labels": int((conflicts > 1).sum()),
            "words": {"mean": round(float(df[text].str.split().str.len().mean()), 1),
                      "max": int(df[text].str.split().str.len().max())}}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rep = {}

    # ---- Bitext
    p = RAW / "bitext/bitext_27k_v11.csv"
    b = pd.read_csv(p)
    rep["bitext"] = {"sha256": sha(p), **basic(b, "instruction", "intent"),
                     "n_intents": int(b["intent"].nunique()),
                     "intent_counts": b["intent"].value_counts().to_dict(),
                     "category_by_intent": b.groupby("intent")["category"].first().to_dict(),
                     "top_flags": b["flags"].value_counts().head(10).to_dict(),
                     "share_with_template_placeholder": round(float(b["instruction"].str.contains(r"\{\{").mean()), 4),
                     "placeholder_examples": sorted(set(re.findall(r"\{\{[^}]+\}\}", " ".join(b["instruction"]))))[:40],
                     "samples": {i: g["instruction"].sample(3, random_state=0).tolist() for i, g in b.groupby("intent")}}

    # ---- BANKING77 (no official validation split)
    names = label_names(RAW / "banking77/README_card.md")
    rep["banking77"] = {}
    for s in ["train", "test"]:
        p = RAW / f"banking77/{s}.parquet"
        d = pd.read_parquet(p)
        d["intent"] = d["label"].map(lambda i: names[i])
        rep["banking77"][s] = {"sha256": sha(p), **basic(d, "text", "intent"),
                               "n_intents": int(d["intent"].nunique()),
                               "intent_counts": d["intent"].value_counts().to_dict()}
    tr = pd.read_parquet(RAW / "banking77/train.parquet"); tr["intent"] = tr["label"].map(lambda i: names[i])
    rep["banking77"]["samples"] = {i: g["text"].sample(2, random_state=0).tolist() for i, g in tr.groupby("intent")}
    rep["banking77"]["label_names"] = names

    # ---- CLINC150 plus
    names_c = label_names(RAW / "clinc150/README_card.md", "config_name: plus")
    rep["clinc150"] = {"label_names_count": len(names_c)}
    for s in ["train", "validation", "test"]:
        p = RAW / f"clinc150/{s}.parquet"
        d = pd.read_parquet(p)
        d["intent"] = d["intent"].map(lambda i: names_c[i])
        rep["clinc150"][s] = {"sha256": sha(p), **basic(d, "text", "intent"), "n_intents": int(d["intent"].nunique()),
                              "min_per_intent": int(d["intent"].value_counts().min()),
                              "oos_rows": int((d["intent"] == "oos").sum())}
    rep["clinc150"]["label_names"] = names_c
    (OUT / "data_inspection.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False))

    print("BITEXT", json.dumps({k: v for k, v in rep["bitext"].items() if k != "samples"}, indent=1)[:5000])
    print("B77", json.dumps({s: {k: v for k, v in rep["banking77"][s].items() if k != "intent_counts"}
                             for s in ["train", "test"]}, indent=1))
    print("B77 counts min/max", min(rep["banking77"]["train"]["intent_counts"].values()),
          max(rep["banking77"]["train"]["intent_counts"].values()))
    print("CLINC", json.dumps({s: rep["clinc150"][s] for s in ["train", "validation", "test"]}, indent=1))
    print("CLINC labels", names_c)


if __name__ == "__main__":
    main()
