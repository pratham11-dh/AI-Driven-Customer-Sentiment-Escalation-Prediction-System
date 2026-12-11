"""Score customer messages with Models 1-3 (resumable, chunked).

Models 1-3 were trained on TweetEval, GoEmotions, Bitext, BANKING77 and CLINC150, never on TWCS, so their outputs
here are genuinely out-of-sample (the train-serving equivalent of out-of-fold predictions).

Which conversations are scored:
  - validation and test: ALL conversations (natural escalation rate, used for calibration/threshold/metrics)
  - train: all weakly-escalated conversations + a random TRAIN_NEG_SAMPLE of the others (compute budget)
Only customer messages that can appear in a training prefix are scored (messages before the label trigger).
Writes data/processed/escalation/message_scores.parquet (tweet_id + scores) and marks threads.in_sample.
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

from ml.escalation.common import DATA, SEED
from ml.escalation.upstream import UpstreamModels

TRAIN_NEG_SAMPLE = 30_000
CHUNK = 4096


def select(th: pd.DataFrame, m: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(SEED)
    neg_train = th.index[(th.split == "train") & (th.label == 0)].to_numpy()
    keep_neg = set(rng.choice(neg_train, size=min(TRAIN_NEG_SAMPLE, len(neg_train)), replace=False).tolist())
    th["in_sample"] = (th.split != "train") | (th.label == 1) | th.index.isin(keep_neg)
    trig = th.trigger_seq.fillna(10**6)
    mm = m.join(trig.rename("trigger_seq"), on="thread_id")
    mm = mm[mm.thread_id.isin(th.index[th.in_sample]) & (mm.role == "customer") & (mm.seq < mm.trigger_seq)]
    return th, mm


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="mps")
    ap.add_argument("--batch-size", type=int, default=64)
    a = ap.parse_args()
    th = pd.read_parquet(DATA / "threads.parquet").set_index("thread_id")
    m = pd.read_parquet(DATA / "messages.parquet")
    th, todo = select(th, m)
    th.reset_index().to_parquet(DATA / "threads.parquet", index=False)
    print(f"threads in sample: {int(th.in_sample.sum())}; customer messages to score: {len(todo)}", flush=True)

    # Reuse scores already computed for the same tweets (scores depend only on the tweet text and Models 1-3).
    cache_f = DATA / "message_scores.parquet"
    cache = pd.read_parquet(cache_f) if cache_f.exists() else pd.DataFrame(columns=["tweet_id"])
    cache = cache[cache.tweet_id.isin(todo.tweet_id)]
    todo_all, todo = todo, todo[~todo.tweet_id.isin(cache.tweet_id)]
    print(f"reused from previous run: {len(cache)}; new messages to score: {len(todo)}", flush=True)
    out_dir = DATA / f"score_chunks_n{len(todo_all)}"
    out_dir.mkdir(exist_ok=True)
    todo = todo.sort_values("tweet_id")
    chunks = [todo.iloc[i:i + CHUNK] for i in range(0, len(todo), CHUNK)]
    up = UpstreamModels(device=a.device)
    t0 = time.time()
    for k, ch in enumerate(chunks):
        f = out_dir / f"chunk_{k:04d}.parquet"
        if f.exists():
            continue
        recs = up.score(ch.text.tolist(), batch_size=a.batch_size)
        pd.DataFrame(recs).assign(tweet_id=ch.tweet_id.to_numpy()).to_parquet(f, index=False)
        done = k + 1
        el = time.time() - t0
        print(f"chunk {done}/{len(chunks)}  {el/60:.1f} min elapsed", flush=True)
    scores = pd.concat([cache] + [pd.read_parquet(p) for p in sorted(out_dir.glob("chunk_*.parquet"))],
                       ignore_index=True)
    assert set(scores.tweet_id) == set(todo_all.tweet_id), "scores do not cover every message to score"
    scores.to_parquet(DATA / "message_scores.parquet", index=False)
    print(f"DONE {len(scores)} messages scored; empty-after-cleaning: {int(scores["empty"].sum())}", flush=True)


if __name__ == "__main__":
    main()
