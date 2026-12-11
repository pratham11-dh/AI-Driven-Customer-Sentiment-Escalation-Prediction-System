"""Recompute only Model 3's columns (intent, intent_conf) in message_scores.parquet.

Needed after a Model 3 inference change (2026-12-09: @-mentions are now removed before classification), so Model 4
trains on the same intent outputs it will receive when serving. Sentiment and emotion columns are unchanged.
Messages flagged empty=1 (nothing left after cleaning) keep their neutral placeholder.
"""
from __future__ import annotations

import argparse
import time

import pandas as pd

from ml.escalation.common import DATA
from ml.intent.predict import IntentPredictor


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="mps")
    ap.add_argument("--batch-size", type=int, default=128)
    a = ap.parse_args()
    f = DATA / "message_scores.parquet"
    sc = pd.read_parquet(f)
    text = pd.read_parquet(DATA / "messages.parquet", columns=["tweet_id", "text"]).set_index("tweet_id").text
    todo = sc.index[sc["empty"] == 0]
    texts = text.reindex(sc.loc[todo, "tweet_id"]).tolist()
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    p = IntentPredictor(device=a.device)
    intent, conf = [None] * len(texts), [None] * len(texts)
    t0 = time.time()
    for b in range(0, len(order), a.batch_size):
        idx = order[b:b + a.batch_size]
        for i, r in zip(idx, p.predict_batch([texts[i] for i in idx])):
            intent[i], conf[i] = r["intent"], r["confidence"]
        if (b // a.batch_size) % 100 == 0:
            print(f"{b}/{len(order)}  {time.time() - t0:.0f}s", flush=True)
    old = sc.loc[todo, "intent"].copy()
    sc.loc[todo, "intent"], sc.loc[todo, "intent_conf"] = intent, conf
    sc.to_parquet(f, index=False)
    changed = int((old.to_numpy() != sc.loc[todo, "intent"].to_numpy()).sum())
    print(f"DONE {len(todo)} messages re-classified, {changed} changed intent", flush=True)
    print("intent counts now:", sc.loc[todo, "intent"].value_counts().to_dict(), flush=True)


if __name__ == "__main__":
    main()
