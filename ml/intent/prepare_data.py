"""Stage 2 for Model 3: map, clean, de-duplicate, split without leakage, balance.

Sources (see labels.py for the mapping): Bitext Customer Support 27K, Bitext
Retail eCommerce, Bitext Media (subscription intents only), BANKING77 (15
intents), CLINC150 plus (3 intents + "other").

Leakage control
- Bitext is template-generated: many rows are paraphrases of one seed. Rows are
  grouped by a "skeleton" (sorted set of content words, ignoring stop words,
  politeness and profanity) and whole groups go to one split (80/10/10 by hash).
- BANKING77 and CLINC150 keep their official test splits; BANKING77 train is
  split 90/10 into train/validation by the same group hashing.
- Exact/normalised duplicates: one copy kept; groups with conflicting targets dropped.
- Any train text whose normalised form appears in validation/test is removed.
- A TF-IDF nearest-neighbour audit reports how close test texts are to train.

Run: ml/.venv/bin/python -m ml.intent.prepare_data
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors

from ml.intent.labels import (BANKING77, BITEXT_CS, BITEXT_ECOM, BITEXT_MEDIA, CLINC_EXCLUDE, CLINC_TO_TARGET,
                              INTENTS, MEDIA_EXCLUDE_REGEX, PLACEHOLDERS)
from ml.intent.inspect_data import label_names
from ml.sentiment.text_preprocessing import clean_text, dedup_key

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/raw"
OUT = ROOT / "data/processed/intent"
REPORT = ROOT / "ml/reports/intent"
SEED = 42
CAPS = {"train": 3000, "validation": 500, "test": 800}     # max rows per target intent per split

STOP = set("""a an the i im i'm me my mine we our you your u ur ya yall it its is am are was were be been being to of
for in on at by with from and or but so if then than that this these those there here do does did doing done
have has had having can could would should will shall may might must need needs want wanna gotta got get
like id i'd ill i'll ive i've please pls plz help assist assistance support how what where when why which who
some any all just still really very much more too also know tell show give let lemme me hey hi hello thanks
thank kindly possible able way someone something wanted trying try find see check look looking
fucking fuck fucked goddamn damn damned shit shitty bloody crap freaking bitch ass""".split())


def fill_placeholders(t: str) -> str:
    return re.sub(r"\{\{\s*([^}]+?)\s*\}\}", lambda m: PLACEHOLDERS.get(m.group(1).lower(), m.group(1).lower()), t)


def skeleton(t: str) -> str:
    words = re.findall(r"[a-z]+", t.lower())
    return " ".join(sorted({w for w in words if w not in STOP and len(w) > 1})) or t.lower()


def bucket(key: str) -> int:
    return int(hashlib.md5(key.encode()).hexdigest(), 16) % 100


def load_sources() -> pd.DataFrame:
    rows = []
    b = pd.read_csv(RAW / "bitext/bitext_27k_v11.csv")
    rows.append(pd.DataFrame({"source": "bitext_cs", "source_intent": b["intent"], "text_raw": b["instruction"],
                              "official_split": None}))
    e = pd.read_csv(RAW / "bitext_ecommerce/ecommerce.csv")
    rows.append(pd.DataFrame({"source": "bitext_ecom", "source_intent": e["intent"], "text_raw": e["instruction"],
                              "official_split": None}))
    m = pd.read_csv(RAW / "bitext_media/media.csv")
    m = m[m["intent"].isin(BITEXT_MEDIA)]
    excluded_media = int(m["instruction"].str.contains(MEDIA_EXCLUDE_REGEX, case=False, regex=True).sum())
    m = m[~m["instruction"].str.contains(MEDIA_EXCLUDE_REGEX, case=False, regex=True)]
    rows.append(pd.DataFrame({"source": "bitext_media", "source_intent": m["intent"], "text_raw": m["instruction"],
                              "official_split": None}))
    names = label_names(RAW / "banking77/README_card.md")
    for s in ["train", "test"]:
        d = pd.read_parquet(RAW / f"banking77/{s}.parquet")
        rows.append(pd.DataFrame({"source": "banking77", "source_intent": d["label"].map(lambda i: names[i]),
                                  "text_raw": d["text"], "official_split": s}))
    cn = label_names(RAW / "clinc150/README_card.md", "config_name: plus")
    for s in ["train", "validation", "test"]:
        d = pd.read_parquet(RAW / f"clinc150/{s}.parquet")
        rows.append(pd.DataFrame({"source": "clinc150", "source_intent": d["intent"].map(lambda i: cn[i]),
                                  "text_raw": d["text"], "official_split": s}))
    df = pd.concat(rows, ignore_index=True)
    df.attrs["excluded_media_account_rows"] = excluded_media
    return df


def target_of(row) -> str | None:
    s, i = row.source, row.source_intent
    if s == "bitext_cs":
        return BITEXT_CS.get(i)
    if s == "bitext_ecom":
        return BITEXT_ECOM.get(i)
    if s == "bitext_media":
        return BITEXT_MEDIA.get(i)
    if s == "banking77":
        return BANKING77.get(i)
    if s == "clinc150":
        if i in CLINC_TO_TARGET:
            return CLINC_TO_TARGET[i]
        return None if i in CLINC_EXCLUDE else "other"
    return None


def assign_split(row) -> str:
    if row.source == "clinc150":
        return row.official_split
    b = bucket(f"{row.source}|{row.skel}")
    if row.source == "banking77":
        return "test" if row.official_split == "test" else ("validation" if b >= 90 else "train")
    return "train" if b < 80 else ("validation" if b < 90 else "test")


def balanced_sample(df: pd.DataFrame, cap: int, rng: np.random.Generator) -> pd.DataFrame:
    """Up to `cap` rows, spread as evenly as possible over (source, source_intent)."""
    if len(df) <= cap:
        return df
    groups = [g.sample(frac=1, random_state=int(rng.integers(1e9))) for _, g in df.groupby(["source", "source_intent"])]
    quota = math.ceil(cap / len(groups))
    taken = pd.concat([g.head(quota) for g in groups])
    if len(taken) < cap:
        rest = pd.concat([g.iloc[quota:] for g in groups])
        taken = pd.concat([taken, rest.sample(cap - len(taken), random_state=SEED)])
    return taken.sample(n=min(cap, len(taken)), random_state=SEED)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True); REPORT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    df = load_sources()
    log: dict = {"rows_loaded_by_source": df["source"].value_counts().to_dict(),
                 "media_rows_excluded_for_account_wording": df.attrs["excluded_media_account_rows"]}
    df["target"] = [target_of(r) for r in df.itertuples()]
    log["rows_dropped_unmapped_by_source"] = df[df["target"].isna()]["source"].value_counts().to_dict()
    df = df[df["target"].notna()].copy()

    df["text"] = df["text_raw"].map(lambda t: clean_text(fill_placeholders(str(t))))
    df = df[df["text"].str.len() > 0]
    df["key"] = df["text"].map(dedup_key)
    df["skel"] = df["text"].map(skeleton)

    conflict = df.groupby("key")["target"].transform("nunique") > 1
    log["rows_dropped_conflicting_targets"] = int(conflict.sum())
    log["conflicting_examples"] = df[conflict].groupby("key")[["source", "source_intent"]].agg(list).head(15).reset_index().to_dict("records")
    df = df[~conflict]
    df["split"] = [assign_split(r) for r in df.itertuples()]

    # duplicates: prefer keeping the copy in test, then validation (so train loses it)
    order = {"test": 0, "validation": 1, "train": 2}
    df = df.sort_values("split", key=lambda s: s.map(order))
    n = len(df); df = df.drop_duplicates("key", keep="first")
    log["rows_dropped_duplicates"] = n - len(df)

    # a skeleton must live in one split per source (BANKING77/CLINC official splits may share one)
    held = df[df["split"] != "train"]
    leak = (df["split"] == "train") & df["skel"].isin(set(held["skel"]))
    log["train_rows_dropped_sharing_skeleton_with_val_or_test"] = int(leak.sum())
    df = df[~leak]
    vk = set(df[df["split"] == "validation"]["skel"])
    leak = (df["split"] == "validation") & df["skel"].isin(set(df[df["split"] == "test"]["skel"]))
    log["validation_rows_dropped_sharing_skeleton_with_test"] = int(leak.sum())
    df = df[~leak]

    log["before_caps"] = pd.crosstab(df["target"], df["split"]).to_dict()
    parts = []
    for s, cap in CAPS.items():
        for t in INTENTS:
            parts.append(balanced_sample(df[(df["split"] == s) & (df["target"] == t)], cap, rng))
    df = pd.concat(parts)
    df["label"] = df["target"].map(INTENTS.index)

    k = {s: set(df[df["split"] == s]["key"]) for s in CAPS}
    assert not (k["train"] & k["validation"]) and not (k["train"] & k["test"]) and not (k["validation"] & k["test"])

    # near-duplicate audit (character TF-IDF cosine, test -> nearest train text)
    tr, te = df[df["split"] == "train"], df[df["split"] == "test"]
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2).fit(tr["text"])
    nn = NearestNeighbors(n_neighbors=1, metric="cosine").fit(vec.transform(tr["text"]))
    sim = 1 - nn.kneighbors(vec.transform(te["text"]))[0][:, 0]
    te = te.assign(nn_sim=sim)
    log["test_nearest_train_cosine"] = {
        "overall": {"p50": round(float(np.median(sim)), 3), "share_ge_0.9": round(float((sim >= .9).mean()), 3),
                    "share_ge_0.8": round(float((sim >= .8).mean()), 3)},
        "by_source": {src: {"p50": round(float(g["nn_sim"].median()), 3),
                            "share_ge_0.9": round(float((g["nn_sim"] >= .9).mean()), 3)}
                      for src, g in te.groupby("source")}}

    for s in CAPS:
        part = df[df["split"] == s][["text_raw", "text", "label", "target", "source", "source_intent"]]
        part = part.sample(frac=1, random_state=SEED).reset_index(drop=True)
        path = OUT / f"{s}.parquet"
        part.to_parquet(path, index=False)
        log[s] = {"rows": len(part), "per_intent": part["target"].value_counts().reindex(INTENTS).fillna(0).astype(int).to_dict(),
                  "per_source": part["source"].value_counts().to_dict(),
                  "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    (REPORT / "preprocessing_log.json").write_text(json.dumps(log, indent=2, default=str))
    print(json.dumps({k_: v for k_, v in log.items() if k_ not in ("conflicting_examples",)}, indent=1, default=str))


if __name__ == "__main__":
    main()
