"""Model 3 baseline: TF-IDF (word + char) + Logistic Regression, grid-searched on validation.

Run: ml/.venv/bin/python -m ml.intent.train_baseline
"""
from __future__ import annotations

import itertools
import time

import joblib
import mlflow
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

from ml.intent.common import ART, EXPERIMENT, MLFLOW_URI, REPORTS, load, metrics, plot_confusion, save_json, subset_metrics


def build(C, cw):
    feats = FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3, sublinear_tf=True))])
    return Pipeline([("tfidf", feats), ("clf", LogisticRegression(C=C, class_weight=cw, max_iter=3000, random_state=42))])


def main() -> None:
    tr, va, te = load("train"), load("validation"), load("test")
    mlflow.set_tracking_uri(MLFLOW_URI); mlflow.set_experiment(EXPERIMENT)
    res = []
    with mlflow.start_run(run_name="baseline-tfidf-logreg-grid"):
        for C, cw in itertools.product([1.0, 4.0, 16.0], [None, "balanced"]):
            t0 = time.time()
            pipe = build(C, cw).fit(tr["text"], tr["label"])
            m = metrics(va["label"], pipe.predict(va["text"]))
            res.append((m["macro_f1"], {"C": C, "class_weight": str(cw)}))
            print(f"C={C} cw={cw} val macro-F1={m['macro_f1']:.4f} ({time.time() - t0:.0f}s)", flush=True)
            with mlflow.start_run(run_name=f"C={C},cw={cw}", nested=True):
                mlflow.log_params({"C": C, "class_weight": str(cw)}); mlflow.log_metric("val_macro_f1", m["macro_f1"])
        f1, best = max(res, key=lambda x: x[0])
        pipe = build(best["C"], None if best["class_weight"] == "None" else "balanced").fit(tr["text"], tr["label"])
        val_m = metrics(va["label"], pipe.predict(va["text"]))
        t0 = time.perf_counter(); yp = pipe.predict(te["text"]); ms = (time.perf_counter() - t0) / len(te) * 1000
        test_m = metrics(te["label"], yp)
        out = ART / "baseline"; out.mkdir(parents=True, exist_ok=True)
        joblib.dump(pipe, out / "tfidf_logreg.joblib")
        summary = {"model": "tfidf(word1-2 + char2-5) + logreg", "selected": best,
                   "grid": [{"val_macro_f1": a, **b} for a, b in res], "validation": val_m, "test": test_m,
                   "test_by_source": subset_metrics(te, yp), "batch_ms_per_message_cpu": ms}
        save_json(summary, out / "metrics.json"); save_json(summary, REPORTS / "baseline_metrics.json")
        plot_confusion(test_m["confusion_matrix"]["rows_true_cols_pred"], "Intent baseline TF-IDF+LR, test",
                       REPORTS / "baseline_confusion_test.png")
        mlflow.log_params({f"best_{k}": v for k, v in best.items()})
        mlflow.log_metrics({"val_macro_f1": val_m["macro_f1"], "test_macro_f1": test_m["macro_f1"],
                            "test_accuracy": test_m["accuracy"],
                            "test_natural_macro_f1": summary["test_by_source"]["natural_text_subset"]["macro_f1"]})
    print("BEST", best, "\nTEST\n" + test_m["report_text"])
    print("natural subset:", {k: round(v, 4) for k, v in summary["test_by_source"]["natural_text_subset"].items()
                              if isinstance(v, float)})


if __name__ == "__main__":
    main()
