"""Compare the weak labels and Model 4 with a human's labels on test-split conversations.

Input: data/labeling/m4_label50_answers.txt ("LABELS50: 1N 2Y 3S ..."), the page order file and the blind key.
Model 4 score per conversation = highest calibrated risk at any customer message (for rule-positive threads only
messages before the rule fired exist as prediction points, the same "flagged in time" view as evaluate.py).
Writes reports/escalation/human_agreement.json. Does not import torch (XGBoost-only process).

    ml/.venv/bin/python -m ml.escalation.human_agreement
"""
from __future__ import annotations

import json
import math
import re

import joblib
import numpy as np
import pandas as pd
from scipy.stats import fisher_exact
from sklearn.metrics import roc_auc_score

from ml.escalation.common import ART, DATA, REPORTS, ROOT
from ml.escalation.evaluate import FEATURES, calibrate

LAB = ROOT / "data/labeling"


def wilson(k: int, n: int, z: float = 1.96) -> list[float]:
    if n == 0:
        return [0.0, 1.0]
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(c - h, 3), round(c + h, 3)]


def agreement(h: np.ndarray, p: np.ndarray) -> dict:
    po = float((h == p).mean())
    pe = h.mean() * p.mean() + (1 - h.mean()) * (1 - p.mean())
    tp, fp, fn = int(((p == 1) & (h == 1)).sum()), int(((p == 1) & (h == 0)).sum()), int(((p == 0) & (h == 1)).sum())
    return {"n": int(len(h)), "agreement": round(po, 3), "cohen_kappa": round((po - pe) / (1 - pe), 3) if pe < 1 else None,
            "precision_vs_human": round(tp / (tp + fp), 3) if tp + fp else None,
            "precision_ci95": wilson(tp, tp + fp), "recall_vs_human": round(tp / (tp + fn), 3) if tp + fn else None,
            "recall_ci95": wilson(tp, tp + fn), "confusion_human_rows": [[int(((h == 0) & (p == 0)).sum()), fp],
                                                                        [fn, tp]]}


def main() -> None:
    ans = {int(n): v for n, v in re.findall(r"(\d+)([YNS])", (LAB / "m4_label50_answers.txt").read_text())}
    d = pd.read_csv(LAB / "m4_label50_order.csv").merge(pd.read_csv(LAB / "m4_human_eval_key.csv"), on="sample_id")
    d["human"] = d.page_no.map(ans)
    th = pd.read_parquet(DATA / "threads.parquet").set_index("thread_id")
    d["rule"] = d.thread_id.map(lambda t: (list(th.loc[t, "trigger_rules"]) or [None])[0]
                                if th.loc[t, "label"] == 1 else None)
    d["split"] = d.thread_id.map(th["split"])
    x = d[d.human.isin(["Y", "N"])].copy()
    x["h"] = (x.human == "Y").astype(int)

    cfg = json.loads((ART / "config.json").read_text())
    est = joblib.load(ART / "model.joblib")
    f = pd.read_parquet(DATA / "features.parquet")
    f = f[f.thread_id.isin(x.thread_id)]
    f["p"] = calibrate(est.predict_proba(f[FEATURES])[:, 1], cfg["calibration"])
    x["m4_pmax"] = x.thread_id.map(f.groupby("thread_id").p.max())
    thr = cfg["decision_threshold"]
    x["m4_flag"] = (x.m4_pmax >= thr).astype(int)

    a1 = x[x.rule == "A1_agent_escalated"]
    cust = x[x.rule.notna() & (x.rule != "A1_agent_escalated")]
    out = {
        "n_labelled": int(len(d)), "n_skipped": int((d.human == "S").sum()), "n_used": int(len(x)),
        "splits": d.split.value_counts().to_dict(), "human_yes": int(x.h.sum()),
        "sample_note": "25 weak-positive + 25 weak-negative test conversations (balanced, NOT the natural 1.4% rate): "
                       "precision/recall here describe this sample only.",
        "weak_rules_vs_human": agreement(x.h.to_numpy(), x.weak_label.to_numpy()),
        "weak_precision_by_rule_type": {
            "A1_agent_escalated": {"n": int(len(a1)), "human_yes": int(a1.h.sum()), "ci95": wilson(int(a1.h.sum()), len(a1))},
            "customer_rules_C1_C4": {"n": int(len(cust)), "human_yes": int(cust.h.sum()),
                                     "ci95": wilson(int(cust.h.sum()), len(cust))},
            "fisher_exact_p": round(float(fisher_exact([[int(a1.h.sum()), int(len(a1) - a1.h.sum())],
                                                        [int(cust.h.sum()), int(len(cust) - cust.h.sum())]])[1]), 4),
        },
        "rule_negative_but_human_yes": int(((x.weak_label == 0) & (x.h == 1)).sum()),
        "model4_threshold": thr, "model4_scored": int(x.m4_pmax.notna().sum()),
        "model4_vs_human": agreement(x.h.to_numpy(), x.m4_flag.to_numpy()),
        "model4_roc_auc_vs_human": round(float(roc_auc_score(x.h, x.m4_pmax.fillna(0))), 3),
        "model4_roc_auc_vs_weak": round(float(roc_auc_score(x.weak_label, x.m4_pmax.fillna(0))), 3),
    }
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "human_agreement.json").write_text(json.dumps(out, indent=2))
    x[["page_no", "thread_id", "human", "weak_label", "rule", "m4_pmax", "m4_flag"]].to_csv(
        LAB / "m4_label50_scored.csv", index=False)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
