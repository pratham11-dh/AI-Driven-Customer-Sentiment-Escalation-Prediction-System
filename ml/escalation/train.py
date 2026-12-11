"""Train Model 4 (escalation): Logistic Regression vs Random Forest vs XGBoost.

1. Hyper-parameter search per family with 5-fold GroupKFold on TRAIN (groups = conversation), scored by PR-AUC.
2. Refit each family's best config on all of train; compare on VALIDATION (natural escalation rate).
   Selection: highest validation PR-AUC; XGBoost (the planned primary model) is kept if within 0.01 of the best.
3. Platt calibration of the selected model on validation (train negatives were sub-sampled, so raw
   probabilities over-state the 1.5% base rate).
4. Decision threshold chosen on calibrated validation probabilities: maximise F2 (recall weighted 2x).
The test split is NOT touched here (see evaluate.py).
"""
from __future__ import annotations

import json
import time

import joblib
import mlflow
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.model_selection import GroupKFold, ParameterSampler
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from ml.escalation.common import ART, DATA, EXPERIMENT, MLFLOW_URI, SEED
from ml.escalation.features import feature_names

FEATURES = feature_names()


def make(family: str, p: dict, pos_weight: float):
    if family == "logreg":
        return Pipeline([("scale", StandardScaler()), ("model", LogisticRegression(
            C=p["C"], class_weight="balanced", max_iter=3000, random_state=SEED))])
    if family == "random_forest":
        return Pipeline([("model", RandomForestClassifier(
            n_estimators=400, max_depth=p["max_depth"], min_samples_leaf=p["min_samples_leaf"],
            max_features=p["max_features"], class_weight="balanced_subsample", n_jobs=-1, random_state=SEED))])
    return Pipeline([("model", XGBClassifier(
        n_estimators=p["n_estimators"], max_depth=p["max_depth"], learning_rate=p["learning_rate"],
        min_child_weight=p["min_child_weight"], subsample=p["subsample"], colsample_bytree=p["colsample_bytree"],
        reg_lambda=p["reg_lambda"], scale_pos_weight=pos_weight, eval_metric="aucpr", tree_method="hist",
        n_jobs=-1, random_state=SEED))])


SPACES = {
    "logreg": ({"C": [0.01, 0.1, 1.0, 10.0]}, 4),
    "random_forest": ({"max_depth": [6, 10, 16, None], "min_samples_leaf": [5, 20, 50],
                       "max_features": ["sqrt", 0.3]}, 8),
    "xgboost": ({"n_estimators": [200, 400, 700], "max_depth": [3, 4, 6], "learning_rate": [0.03, 0.06, 0.1],
                 "min_child_weight": [1, 5, 20], "subsample": [0.7, 0.9], "colsample_bytree": [0.6, 0.9],
                 "reg_lambda": [1.0, 5.0]}, 16),
}


def fit(est, X, y, w):
    est.fit(X, y, model__sample_weight=w)
    return est


def cv_score(family, params, X, y, w, groups, pos_weight) -> float:
    scores = []
    for tr, va in GroupKFold(n_splits=5).split(X, y, groups):
        est = fit(make(family, params, pos_weight), X.iloc[tr], y[tr], w[tr])
        scores.append(average_precision_score(y[va], est.predict_proba(X.iloc[va])[:, 1]))
    return float(np.mean(scores))


def fbeta_threshold(y, p, beta=2.0):
    prec, rec, thr = precision_recall_curve(y, p)
    fb = (1 + beta**2) * prec * rec / np.maximum(beta**2 * prec + rec, 1e-12)
    i = int(np.nanargmax(fb[:-1]))
    return float(thr[i]), {"precision": float(prec[i]), "recall": float(rec[i]), f"f{beta:g}": float(fb[i])}


def recall_threshold(y, p, target):
    prec, rec, thr = precision_recall_curve(y, p)
    ok = np.flatnonzero(rec[:-1] >= target)
    return float(thr[ok[-1]]) if len(ok) else float(thr[0])


def feature_medians(tr: pd.DataFrame) -> dict:
    """Training medians, used only to word explanations truthfully ("high"/"low" relative to typical values)."""
    return {f: float(tr[f].median()) for f in FEATURES}


def add_reference_to_config() -> None:
    tr = pd.read_parquet(DATA / "features.parquet").query("split == 'train'")
    cfg = json.loads((ART / "config.json").read_text())
    cfg["feature_medians_train"] = feature_medians(tr)
    cfg["feature_p75_train"] = {f: float(tr[f].quantile(0.75)) for f in FEATURES}
    (ART / "config.json").write_text(json.dumps(cfg, indent=2, default=str))
    print("feature_medians_train and feature_p75_train added to config.json")


def main() -> None:
    import sys
    if "--reference-only" in sys.argv:
        return add_reference_to_config()
    df = pd.read_parquet(DATA / "features.parquet")
    tr, va = df[df.split == "train"], df[df.split == "validation"]
    Xtr, ytr, wtr, gtr = tr[FEATURES], tr.label.to_numpy(), tr.weight.to_numpy(), tr.thread_id.to_numpy()
    Xva, yva = va[FEATURES], va.label.to_numpy()
    pos_weight = float(wtr[ytr == 0].sum() / wtr[ytr == 1].sum())
    print(f"train rows {len(tr)} (pos {ytr.sum()}), val rows {len(va)} (pos {yva.sum()}), "
          f"scale_pos_weight {pos_weight:.2f}", flush=True)

    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment(EXPERIMENT)
    results = {}
    for family, (space, n) in SPACES.items():
        t0 = time.time()
        cands = list(ParameterSampler(space, n_iter=n, random_state=SEED)) if family != "logreg" else \
            [{"C": c} for c in space["C"]]
        scored = []
        for p in cands:
            s = cv_score(family, p, Xtr, ytr, wtr, gtr, pos_weight)
            scored.append((s, p))
            print(f"  {family} cv_pr_auc={s:.4f} {p}", flush=True)
        best_cv, best_p = max(scored, key=lambda x: x[0])
        est = fit(make(family, best_p, pos_weight), Xtr, ytr, wtr)
        pv = est.predict_proba(Xva)[:, 1]
        results[family] = {"best_params": best_p, "cv_pr_auc": best_cv,
                           "cv_all": [{"cv_pr_auc": s, "params": p} for s, p in scored],
                           "val_pr_auc": float(average_precision_score(yva, pv)),
                           "val_roc_auc": float(roc_auc_score(yva, pv)), "fit_minutes": (time.time() - t0) / 60}
        with mlflow.start_run(run_name=f"m4-{family}"):
            mlflow.log_params({k: str(v) for k, v in best_p.items()})
            mlflow.log_metrics({k: results[family][k] for k in ["cv_pr_auc", "val_pr_auc", "val_roc_auc"]})
        joblib.dump(est, ART / f"candidate_{family}.joblib")
        print(f"{family}: cv {best_cv:.4f}  val PR-AUC {results[family]['val_pr_auc']:.4f}  "
              f"ROC-AUC {results[family]['val_roc_auc']:.4f}", flush=True)

    best = max(results, key=lambda f: results[f]["val_pr_auc"])
    selected = "xgboost" if results["xgboost"]["val_pr_auc"] >= results[best]["val_pr_auc"] - 0.01 else best
    est = joblib.load(ART / f"candidate_{selected}.joblib")
    raw = np.clip(est.predict_proba(Xva)[:, 1], 1e-6, 1 - 1e-6)
    logit = np.log(raw / (1 - raw)).reshape(-1, 1)
    platt = LogisticRegression(C=1e6, max_iter=1000).fit(logit, yva)
    cal = platt.predict_proba(logit)[:, 1]
    thr, thr_stats = fbeta_threshold(yva, cal, beta=2.0)
    med = min(recall_threshold(yva, cal, 0.90), thr)
    cfg = {
        "selected_model": selected, "selection_rule": "highest validation PR-AUC; XGBoost kept if within 0.01",
        "candidates": results, "features": FEATURES, "n_features": len(FEATURES),
        "calibration": {"method": "platt_on_validation", "coef": float(platt.coef_[0, 0]),
                        "intercept": float(platt.intercept_[0])},
        "decision_threshold": thr, "threshold_rule": "maximise F2 on calibrated validation probabilities",
        "threshold_validation_stats": thr_stats,
        "risk_levels": {"high": f">= {thr:.4f} (decision threshold)",
                        "medium": f">= {med:.4f} (validation recall 0.90 point, capped at decision threshold)",
                        "low": "below medium"},
        "medium_threshold": med, "scale_pos_weight": pos_weight,
        "train_rows": int(len(tr)), "validation_rows": int(len(va)),
        "feature_medians_train": feature_medians(tr),
        "feature_p75_train": {f: float(tr[f].quantile(0.75)) for f in FEATURES},
        "label_definition": "WEAK labels from rules in ml/escalation/labels.py - not real escalation outcomes",
    }
    joblib.dump(est, ART / "model.joblib")
    if selected == "xgboost":
        est.named_steps["model"].save_model(ART / "xgboost_model.json")
    (ART / "feature_names.json").write_text(json.dumps(FEATURES, indent=2))
    (ART / "config.json").write_text(json.dumps(cfg, indent=2, default=str))
    with mlflow.start_run(run_name=f"m4-selected-{selected}"):
        mlflow.log_params({"selected": selected, "threshold": round(thr, 4), "medium_threshold": round(med, 4)})
        mlflow.log_metrics({"val_pr_auc": results[selected]["val_pr_auc"], **{f"val_{k}": v for k, v in thr_stats.items()}})
        mlflow.log_artifact(str(ART / "config.json"))
    print("SELECTED", selected, "threshold", round(thr, 4), thr_stats, flush=True)


if __name__ == "__main__":
    main()
