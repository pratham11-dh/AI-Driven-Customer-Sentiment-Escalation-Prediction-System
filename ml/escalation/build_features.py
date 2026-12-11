"""Turn scored conversations into training rows (one row per prediction point).

Prediction point = each customer message. The row uses only messages up to and including it.
  label 1: the conversation is weakly labelled escalated AND the trigger message comes later
  label 0: the conversation never triggers a weak-label rule
Conversations whose very first message is the trigger have no prediction point and are dropped (logged).

Customer history (previous_conversations / previous_escalations) counts the same customer's earlier
conversations in the retail TWCS subset that ENDED before this conversation started (no future information).

Output: data/processed/escalation/features.parquet  (thread_id, split, seq, label, weight, <features>)
weight = 1 / prediction points in the conversation, so each conversation counts once in training.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from ml.escalation.common import DATA, REPORTS
from ml.escalation.features import History, Message, conversation_features, feature_names
from ml.escalation.upstream import SCORE_COLUMNS


def customer_history(th: pd.DataFrame) -> pd.DataFrame:
    """previous_conversations / previous_escalations per thread, from earlier-ended threads of the same customer."""
    rows = []
    for cid, g in th.groupby("customer_id"):
        if len(g) == 1:
            rows.append((g.index[0], 0, 0))
            continue
        ends = g.end_ts.to_numpy()
        labs = g.label.to_numpy()
        for tid, start in zip(g.index, g.start_ts.to_numpy()):
            prior = ends < start
            rows.append((tid, int(prior.sum()), int(labs[prior].sum())))
    return pd.DataFrame(rows, columns=["thread_id", "previous_conversations", "previous_escalations"]).set_index("thread_id")


def main() -> None:
    th = pd.read_parquet(DATA / "threads.parquet").set_index("thread_id")
    hist = customer_history(th)
    m = pd.read_parquet(DATA / "messages.parquet")
    sc = pd.read_parquet(DATA / "message_scores.parquet").set_index("tweet_id")
    m = m[m.thread_id.isin(th.index[th.in_sample])]
    rows, dropped_first = [], 0
    for tid, g in m.groupby("thread_id", sort=False):
        t = th.loc[tid]
        trig = int(t.trigger_seq) if t.label == 1 else 10**6
        msgs: list[Message] = []
        for r in g.itertuples(index=False):
            if r.seq >= trig:
                break
            scores = None
            if r.role == "customer":
                s = sc.loc[r.tweet_id]
                scores = {c: s[c] for c in SCORE_COLUMNS}
            msgs.append(Message(r.role, r.ts.to_pydatetime(), r.text, scores))
        points = [i for i, mm in enumerate(msgs) if mm.role == "customer"]
        if not points:
            dropped_first += 1
            continue
        h = History(int(hist.loc[tid, "previous_conversations"]), int(hist.loc[tid, "previous_escalations"]))
        for i in points:
            f = conversation_features(msgs[:i + 1], h)
            rows.append({"thread_id": tid, "split": t.split, "seq": i, "label": int(t.label),
                         "weight": 1.0 / len(points), **f})
    df = pd.DataFrame(rows)
    df.to_parquet(DATA / "features.parquet", index=False)
    log = {"prediction_rows": len(df), "conversations": int(df.thread_id.nunique()),
           "conversations_dropped_trigger_at_first_message": dropped_first,
           "rows_by_split_label": {f"{s}_{l}": int(n) for (s, l), n in df.groupby(["split", "label"]).size().items()},
           "conversations_by_split_label": {f"{s}_{l}": int(n) for (s, l), n in
                                            df.groupby(["split", "label"]).thread_id.nunique().items()},
           "n_features": len(feature_names()),
           "feature_missing_values": int(df[feature_names()].isna().sum().sum())}
    (REPORTS / "features_log.json").write_text(json.dumps(log, indent=2))
    print(json.dumps(log, indent=2))


if __name__ == "__main__":
    main()
