"""Evaluate Model 4 once on the held-out TEST split (latest week of conversations), plus SHAP explainability.

Reports:
  - accuracy, precision, recall, F1, F2, ROC-AUC, PR-AUC, Brier, confusion matrix at the validation threshold
  - the same at 0.5 for reference; all three candidate families on test (selection was already made on validation)
  - conversation-level detection: flagged before the trigger at any customer message
  - recall per weak-label rule (which kinds of escalation are caught)
  - ablations on VALIDATION: conversation-only features, Model 1-3 output features only, length-only baseline
  - SHAP: global mean |SHAP|, beeswarm and bar plots, example explanations
"""
from __future__ import annotations

import json

import joblib
import matplotlib
import mlflow
import numpy as np
import pandas as pd
import shap
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss, confusion_matrix,
                             f1_score, fbeta_score, precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ml.escalation.common import ART, DATA, EXPERIMENT, MLFLOW_URI, REPORTS, SEED
from ml.escalation.features import FACTOR_TEXT, feature_names

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

FEATURES = feature_names()
MODEL_OUTPUT_FEATURES = [f for f in FEATURES if f.startswith(("sent_", "neg_", "emo_", "first_intent_", "intent_",
                                                              "n_distinct_intents", "repeated_intent"))]
MODEL_OUTPUT_FEATURES = [f for f in MODEL_OUTPUT_FEATURES if f not in ("neg_msgs_after_agent_reply",)]
CONVERSATION_FEATURES = [f for f in FEATURES if f not in MODEL_OUTPUT_FEATURES]
LENGTH_ONLY = ["n_customer_msgs", "n_agent_msgs", "minutes_since_start"]


def calibrate(raw: np.ndarray, cal: dict) -> np.ndarray:
    raw = np.clip(raw, 1e-6, 1 - 1e-6)
    z = cal["coef"] * np.log(raw / (1 - raw)) + cal["intercept"]
    return 1 / (1 + np.exp(-z))


def binary_metrics(y, p, thr) -> dict:
    yhat = (p >= thr).astype(int)
    cm = confusion_matrix(y, yhat, labels=[0, 1])
    return {"threshold": float(thr), "n": int(len(y)), "positives": int(y.sum()), "base_rate": float(y.mean()),
            "accuracy": accuracy_score(y, yhat), "precision": precision_score(y, yhat, zero_division=0),
            "recall": recall_score(y, yhat), "f1": f1_score(y, yhat), "f2": fbeta_score(y, yhat, beta=2),
            "roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p), "brier": brier_score_loss(y, p),
            "confusion_matrix": {"labels": [0, 1], "rows_true_cols_pred": cm.tolist()}}


def ablation(est, cols, tr, va) -> float:
    e = clone(est)
    if "scale" not in e.named_steps and cols == LENGTH_ONLY:
        e = Pipeline([("scale", StandardScaler()), ("model", LogisticRegression(class_weight="balanced", max_iter=2000))])
    e.fit(tr[cols], tr.label, model__sample_weight=tr.weight.to_numpy())
    return float(average_precision_score(va.label, e.predict_proba(va[cols])[:, 1]))


def main() -> None:
    cfg = json.loads((ART / "config.json").read_text())
    est = joblib.load(ART / "model.joblib")
    thr, cal = cfg["decision_threshold"], cfg["calibration"]
    df = pd.read_parquet(DATA / "features.parquet")
    th = pd.read_parquet(DATA / "threads.parquet").set_index("thread_id")
    tr, va, te = (df[df.split == s] for s in ["train", "validation", "test"])

    p_va = calibrate(est.predict_proba(va[FEATURES])[:, 1], cal)
    p_te = calibrate(est.predict_proba(te[FEATURES])[:, 1], cal)
    y_te = te.label.to_numpy()
    out = {"selected_model": cfg["selected_model"],
           "label_note": "Targets are WEAK labels (rule-based, ml/escalation/labels.py), not real escalation outcomes.",
           "validation_at_threshold": binary_metrics(va.label.to_numpy(), p_va, thr),
           "test_at_threshold": binary_metrics(y_te, p_te, thr),
           "test_at_0.5": binary_metrics(y_te, p_te, 0.5)}

    # all candidate families on test (information only; selection used validation)
    out["candidates_test"] = {}
    for fam in ["logreg", "random_forest", "xgboost"]:
        c = joblib.load(ART / f"candidate_{fam}.joblib")
        pr = c.predict_proba(te[FEATURES])[:, 1]
        out["candidates_test"][fam] = {"pr_auc": float(average_precision_score(y_te, pr)),
                                       "roc_auc": float(roc_auc_score(y_te, pr)),
                                       "val_pr_auc": cfg["candidates"][fam]["val_pr_auc"]}

    # conversation level: flagged at any prediction point before the trigger
    te = te.assign(p=p_te)
    conv = te.groupby("thread_id").agg(label=("label", "first"), pmax=("p", "max"))
    out["test_conversation_level"] = binary_metrics(conv.label.to_numpy(), conv.pmax.to_numpy(), thr)
    conv = conv.join(th.trigger_rules)
    pos = conv[conv.label == 1].copy()
    pos["rule"] = pos.trigger_rules.map(lambda r: r[0])
    out["test_conversation_recall_by_rule"] = {r: {"n": int(len(g)), "recall": float((g.pmax >= thr).mean())}
                                               for r, g in pos.groupby("rule")}
    # risk level distribution
    med = cfg["medium_threshold"]
    lvl = np.where(p_te >= thr, "high", np.where(p_te >= med, "medium", "low"))
    out["test_risk_levels"] = {l: {"n": int((lvl == l).sum()), "escalation_rate": float(y_te[lvl == l].mean())
                                   if (lvl == l).any() else None} for l in ["low", "medium", "high"]}

    # ablations on validation (same selected config)
    out["ablation_validation_pr_auc"] = {
        "all_features": float(average_precision_score(va.label, est.predict_proba(va[FEATURES])[:, 1])),
        "conversation_features_only": ablation(est, CONVERSATION_FEATURES, tr, va),
        "model_1_3_outputs_only": ablation(est, MODEL_OUTPUT_FEATURES, tr, va),
        "length_only_logreg": ablation(est, LENGTH_ONLY, tr, va),
        "base_rate": float(va.label.mean())}

    # calibration curve
    frac, mean_pred = calibration_curve(y_te, p_te, n_bins=10, strategy="quantile")
    out["test_calibration_curve"] = {"mean_predicted": mean_pred.tolist(), "fraction_positive": frac.tolist()}

    # ---- SHAP
    model = est.named_steps["model"]
    rng = np.random.default_rng(SEED)
    idx = np.concatenate([np.flatnonzero(y_te == 1),
                          rng.choice(np.flatnonzero(y_te == 0), size=min(3000, int((y_te == 0).sum())), replace=False)])
    Xs = te[FEATURES].iloc[idx]
    if cfg["selected_model"] in ("xgboost", "random_forest"):
        sv = shap.TreeExplainer(model).shap_values(Xs)
        if isinstance(sv, list):
            sv = sv[1]
        if sv.ndim == 3:
            sv = sv[:, :, 1]
    else:
        scaled = est.named_steps["scale"].transform(Xs)
        sv = scaled * model.coef_[0]
    imp = pd.Series(np.abs(sv).mean(0), index=FEATURES).sort_values(ascending=False)
    direction = {f: float(np.corrcoef(Xs[f], sv[:, i])[0, 1]) if Xs[f].std() > 0 else 0.0
                 for i, f in enumerate(FEATURES)}
    out["shap_global_top15"] = [{"feature": f, "mean_abs_shap": float(v), "description": FACTOR_TEXT[f],
                                 "higher_value_raises_risk": direction[f] > 0} for f, v in imp.head(15).items()]
    out["shap_note"] = ("SHAP values show which features moved the model's score on this data. They describe "
                        "associations learned from weak labels, not causes of escalation.")
    plt.figure()
    shap.summary_plot(sv, Xs, feature_names=FEATURES, show=False, max_display=20)
    plt.tight_layout(); plt.savefig(ART / "shap_beeswarm.png", dpi=130); plt.close()
    plt.figure()
    shap.summary_plot(sv, Xs, feature_names=FEATURES, plot_type="bar", show=False, max_display=20)
    plt.tight_layout(); plt.savefig(ART / "shap_bar.png", dpi=130); plt.close()
    pd.DataFrame({"feature": imp.index, "mean_abs_shap": imp.values}).to_csv(ART / "shap_importance.csv", index=False)

    # confusion matrix plot
    cm = np.array(out["test_at_threshold"]["confusion_matrix"]["rows_true_cols_pred"])
    fig, ax = plt.subplots(figsize=(4, 3.5))
    ax.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, str(v), ha="center", va="center")
    ax.set_xticks([0, 1], ["no esc.", "esc."]); ax.set_yticks([0, 1], ["no esc.", "esc."])
    ax.set_xlabel("predicted"); ax.set_ylabel("weak label"); ax.set_title(f"Test, threshold {thr:.3f}")
    fig.tight_layout(); fig.savefig(ART / "confusion_test.png", dpi=130); plt.close(fig)

    (ART / "metrics.json").write_text(json.dumps(out, indent=2, default=float))
    (REPORTS / "metrics.json").write_text(json.dumps(out, indent=2, default=float))
    mlflow.set_tracking_uri(MLFLOW_URI); mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name="m4-test-evaluation"):
        t = out["test_at_threshold"]
        mlflow.log_metrics({f"test_{k}": float(t[k]) for k in ["accuracy", "precision", "recall", "f1", "f2",
                                                                "roc_auc", "pr_auc", "brier"]})
        for f in ["metrics.json", "shap_beeswarm.png", "shap_bar.png", "confusion_test.png"]:
            mlflow.log_artifact(str(ART / f))
    print(json.dumps({k: v for k, v in out.items() if k not in ("shap_global_top15", "test_calibration_curve")},
                     indent=1, default=float))
    print("SHAP top:", [d["feature"] for d in out["shap_global_top15"][:10]])


if __name__ == "__main__":
    main()
