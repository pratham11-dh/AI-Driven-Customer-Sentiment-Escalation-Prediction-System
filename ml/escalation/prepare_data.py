"""Build e-commerce support conversations from TWCS, apply weak labels, split by time.

Outputs (data/processed/escalation/):
  messages.parquet  one row per tweet: thread_id, seq, role (customer/agent), ts, text, tweet_id
  threads.parquet   one row per conversation: company, customer_id, start/end, label, trigger_seq,
                    trigger_rules, split
Report: ml/reports/escalation/preprocessing_log.json

Thread = connected component of reply links (in_response_to_tweet_id). Kept: exactly one customer and one
retail company account, 2..MAX_THREAD_MESSAGES tweets, first tweet written by the customer, and the
conversation is in ENGLISH (lingua language detector on the whole thread). Models 1-3 and the weak-label rules are
English-only; keeping other languages taught the model that "foreign-looking text means low risk".
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from ml.escalation.common import DATA, MAX_THREAD_MESSAGES, REPORTS, RETAIL_COMPANIES, SPLIT_FRACTIONS, TWCS_CSV
from ml.escalation.labels import RULES, match_rules

_CLEAN = __import__("re").compile(r"@\w+|https?://\S+|\^\w+|[#*]")


def english_threads(m: pd.DataFrame) -> pd.Series:
    """True for threads whose combined text is detected as English (lingua, 8 candidate languages)."""
    from lingua import Language, LanguageDetectorBuilder
    langs = [Language.ENGLISH, Language.SPANISH, Language.FRENCH, Language.GERMAN, Language.ITALIAN,
             Language.PORTUGUESE, Language.DUTCH, Language.JAPANESE]
    det = LanguageDetectorBuilder.from_languages(*langs).build()
    text = m.groupby("thread_id").text.apply(lambda s: _CLEAN.sub(" ", " ".join(s)))
    found = det.detect_languages_in_parallel_of(text.tolist())
    ascii_only = text.map(lambda t: t.isascii())
    return pd.Series([f == Language.ENGLISH or (f is None and a) for f, a in zip(found, ascii_only)],
                     index=text.index), pd.Series([getattr(f, "name", "UNKNOWN") for f in found], index=text.index)


def build_threads(df: pd.DataFrame) -> pd.Series:
    ids = df.tweet_id.to_numpy()
    rep = df.in_response_to_tweet_id.to_numpy()
    pos = pd.Series(np.arange(len(ids)), index=ids)
    par = np.arange(len(ids))

    def find(i):
        while par[i] != i:
            par[i] = par[par[i]]
            i = par[i]
        return i
    has = ~np.isnan(rep)
    tgt = pos.reindex(rep[has].astype(np.int64)).to_numpy()
    for i, j in zip(np.flatnonzero(has), tgt):
        if not np.isnan(j):
            a, b = find(i), find(int(j))
            if a != b:
                par[a] = b
    return pd.Series([find(i) for i in range(len(ids))], index=df.index)


def main() -> None:
    log: dict = {}
    df = pd.read_csv(TWCS_CSV, dtype={"author_id": str, "response_tweet_id": str})
    log["twcs_rows"] = len(df)
    log["twcs_missing_values"] = {k: int(v) for k, v in df.isna().sum().items()}
    log["twcs_duplicate_tweet_ids"] = int(df.tweet_id.duplicated().sum())
    df["thread_id"] = build_threads(df)
    df["ts"] = pd.to_datetime(df.created_at, format="%a %b %d %H:%M:%S %z %Y")

    g = df.groupby("thread_id")
    info = g.agg(n=("tweet_id", "size"), n_authors=("author_id", "nunique"))
    agents = df[~df.inbound].groupby("thread_id").author_id.agg(lambda s: s.iloc[0] if s.nunique() == 1 else None)
    info["company"] = agents
    first = df.sort_values(["thread_id", "ts", "tweet_id"]).groupby("thread_id").first()
    info["first_inbound"] = first.inbound
    log["threads_total"] = len(info)
    keep = (info.company.isin(RETAIL_COMPANIES) & (info.n_authors == 2) & info.first_inbound
            & info.n.between(2, MAX_THREAD_MESSAGES))
    log["threads_retail_two_party_any_length"] = int((info.company.isin(RETAIL_COMPANIES) & (info.n_authors == 2)).sum())
    log["threads_kept"] = int(keep.sum())
    info = info[keep]

    m = df[df.thread_id.isin(info.index)].sort_values(["thread_id", "ts", "tweet_id"]).copy()
    m["role"] = np.where(m.inbound, "customer", "agent")
    m["seq"] = m.groupby("thread_id").cumcount()
    m["rules"] = [match_rules(t, r) for t, r in zip(m.text, m.role)]
    m = m[["thread_id", "seq", "tweet_id", "author_id", "role", "ts", "text", "rules"]]

    is_en, lang = english_threads(m)
    log["threads_by_detected_language"] = lang.value_counts().to_dict()
    log["threads_dropped_not_english"] = int((~is_en).sum())
    info = info[is_en.reindex(info.index).fillna(False).to_numpy()]
    m = m[m.thread_id.isin(info.index)]
    log["threads_kept_english"] = len(info)

    fired = m[m.rules.str.len() > 0]
    trig = fired.groupby("thread_id").first()
    th = info[["company", "n"]].rename(columns={"n": "n_messages"}).copy()
    cust = m[m.role == "customer"].groupby("thread_id").author_id.first()
    th["customer_id"] = cust
    th["start_ts"] = m.groupby("thread_id").ts.min()
    th["end_ts"] = m.groupby("thread_id").ts.max()
    th["label"] = th.index.isin(trig.index).astype(int)
    th["trigger_seq"] = trig.seq.reindex(th.index)
    th["trigger_rules"] = trig.rules.reindex(th.index)
    th["trigger_text"] = trig.text.reindex(th.index)

    # time-based split by conversation start
    th = th.sort_values("start_ts")
    cuts = np.cumsum([SPLIT_FRACTIONS[s] for s in ["train", "validation"]]) * len(th)
    rank = np.arange(len(th))
    th["split"] = np.where(rank < cuts[0], "train", np.where(rank < cuts[1], "validation", "test"))

    rule_counts = {}
    for rlist in trig.rules:
        for r in rlist:
            rule_counts[r] = rule_counts.get(r, 0) + 1
    log["weak_label_rules"] = list(RULES)
    log["threads_by_trigger_rule"] = rule_counts
    log["label_rate_by_split"] = th.groupby("split").label.mean().round(4).to_dict()
    log["threads_by_split"] = th.split.value_counts().to_dict()
    log["split_time_ranges"] = {s: [str(g.start_ts.min()), str(g.start_ts.max())] for s, g in th.groupby("split")}
    log["threads_by_company"] = th.company.value_counts().to_dict()
    log["label_rate_by_company"] = th.groupby("company").label.mean().round(4).to_dict()
    log["trigger_position"] = {"trigger_is_first_message": int((th.trigger_seq == 0).sum()),
                               "trigger_role_customer": int(trig.rules.map(lambda r: r[0].startswith("C")).sum())}
    log["duplicate_customer_texts_across_threads"] = int(m[m.role == "customer"].text.duplicated().sum())

    DATA.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    m.to_parquet(DATA / "messages.parquet", index=False)
    th.reset_index().to_parquet(DATA / "threads.parquet", index=False)
    (REPORTS / "preprocessing_log.json").write_text(json.dumps(log, indent=2, default=str))
    print(json.dumps(log, indent=2, default=str))


if __name__ == "__main__":
    main()
