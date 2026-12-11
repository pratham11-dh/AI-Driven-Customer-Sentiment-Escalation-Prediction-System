"""Human-labelled evaluation of Model 4 (the honest real-world check).

  make  -> data/labeling/m4_human_eval.csv  (300 TEST conversations to label) + a hidden key file
  score -> ml/reports/escalation/human_eval.json  (after you fill the 'human_label' column)

Sample: 150 conversations the weak rules call escalated + 150 they call not escalated (random, test split, all
with at least one prediction point). The sheet does NOT show the weak label or the model score, so they cannot
bias the labeller. Because the sample is stratified, population estimates are re-weighted by stratum size.

Labelling question for each conversation (full transcript shown):
  human_label = 1  if the customer's issue needed to go beyond front-line replies (manager / specialist team /
                   formal complaint / human hand-off), or clearly should have.
  human_label = 0  otherwise. Leave blank to skip.
"""
from __future__ import annotations

import argparse
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, f1_score, precision_score, recall_score, roc_auc_score)

from ml.escalation.common import ART, DATA, REPORTS, ROOT, SEED
from ml.escalation.evaluate import calibrate
from ml.escalation.features import feature_names

SHEET = ROOT / "data/labeling/m4_human_eval.csv"
KEY = ROOT / "data/labeling/m4_human_eval_key.csv"
PER_STRATUM = 150


def make() -> None:
    th = pd.read_parquet(DATA / "threads.parquet").set_index("thread_id")
    f = pd.read_parquet(DATA / "features.parquet", columns=["thread_id", "split"])
    ok = th.index.isin(f[f.split == "test"].thread_id.unique())
    rng = np.random.default_rng(SEED)
    picks = []
    for lab in [1, 0]:
        ids = th.index[ok & (th.label == lab)].to_numpy()
        picks += [(int(t), lab) for t in rng.choice(ids, size=min(PER_STRATUM, len(ids)), replace=False)]
    rng.shuffle(picks)
    m = pd.read_parquet(DATA / "messages.parquet")
    m = m[m.thread_id.isin([t for t, _ in picks])].sort_values(["thread_id", "seq"])
    tr = {tid: "\n".join(f"[{r.ts:%Y-%m-%d %H:%M}] {'CUSTOMER' if r.role == 'customer' else 'AGENT'}: {r.text}"
                         for r in g.itertuples()) for tid, g in m.groupby("thread_id")}
    SHEET.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"sample_id": k, "company": th.loc[t, "company"], "transcript": tr[t], "human_label": "",
                   "notes": ""} for k, (t, _) in enumerate(picks)]).to_csv(SHEET, index=False)
    pd.DataFrame([{"sample_id": k, "thread_id": t, "weak_label": lab} for k, (t, lab) in enumerate(picks)]
                 ).to_csv(KEY, index=False)
    print(f"wrote {SHEET} ({len(picks)} conversations) and key {KEY}")


def score() -> None:
    s = pd.read_csv(SHEET).merge(pd.read_csv(KEY), on="sample_id")
    s = s[s.human_label.astype(str).str.strip().isin(["0", "1", "0.0", "1.0"])].copy()
    if s.empty:
        raise SystemExit("no human labels yet: fill the human_label column with 0/1")
    s["human_label"] = s.human_label.astype(float).astype(int)
    th = pd.read_parquet(DATA / "threads.parquet").set_index("thread_id")
    feats = pd.read_parquet(DATA / "features.parquet")
    cfg = json.loads((ART / "config.json").read_text())
    est = joblib.load(ART / "model.joblib")
    feats = feats[feats.thread_id.isin(s.thread_id)]
    feats["p"] = calibrate(est.predict_proba(feats[feature_names()])[:, 1], cfg["calibration"])
    s = s.join(feats.groupby("thread_id").p.max(), on="thread_id")
    thr = cfg["decision_threshold"]
    s["model_flag"] = (s.p >= thr).astype(int)
    test = th[th.split == "test"]
    w_pop = {1: int((test.label == 1).sum()), 0: int((test.label == 0).sum())}
    s["w"] = s.weak_label.map(lambda l: w_pop[l] / int((s.weak_label == l).sum()))
    y, w = s.human_label.to_numpy(), s.w.to_numpy()
    rep = {"labelled": int(len(s)), "by_stratum": s.groupby("weak_label").human_label.agg(["count", "mean"]).to_dict(),
           "weak_label_precision": float(s[s.weak_label == 1].human_label.mean()),
           "weak_label_miss_rate_among_negatives": float(s[s.weak_label == 0].human_label.mean()),
           "estimated_human_escalation_rate_test": float(np.average(y, weights=w)),
           "model_vs_human_reweighted": {
               "precision": float(precision_score(y, s.model_flag, sample_weight=w, zero_division=0)),
               "recall": float(recall_score(y, s.model_flag, sample_weight=w, zero_division=0)),
               "f1": float(f1_score(y, s.model_flag, sample_weight=w, zero_division=0)),
               "roc_auc": float(roc_auc_score(y, s.p, sample_weight=w)) if len(set(y)) == 2 else None,
               "pr_auc": float(average_precision_score(y, s.p, sample_weight=w)) if len(set(y)) == 2 else None},
           "threshold": thr,
           "note": "Human labels from the project owner on TWCS test conversations; stratified sample re-weighted."}
    (REPORTS / "human_eval.json").write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["make", "score"])
    {"make": make, "score": score}[ap.parse_args().action]()
