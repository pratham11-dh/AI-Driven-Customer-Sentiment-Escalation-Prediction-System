"""Stage 3a: TF-IDF + Logistic Regression baseline.

Grid search uses the validation split only. The test split is scored once, for
the selected configuration, so the baseline can be compared with DistilBERT.

Run: ml/.venv/bin/python -m ml.sentiment.train_baseline
"""
from __future__ import annotations

import itertools
import time

import joblib
import mlflow
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

from ml.sentiment.common import (ARTIFACTS, EXPERIMENT, MLFLOW_URI, REPORTS, SEED, compute_metrics,
                                 flat_metrics, load_split, plot_confusion, save_json, set_seed)

GRID = {
    "C": [0.5, 1.0, 2.0, 4.0],
    "class_weight": [None, "balanced"],
    "char_ngrams": [False, True],
}


def build(C, class_weight, char_ngrams) -> Pipeline:
    word = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=200_000, sublinear_tf=True,
                           lowercase=True)
    feats = FeatureUnion([("word", word), ("char", TfidfVectorizer(
        analyzer="char_wb", ngram_range=(2, 5), min_df=3, max_features=300_000, sublinear_tf=True))]) \
        if char_ngrams else word
    clf = LogisticRegression(C=C, class_weight=class_weight, max_iter=3000, random_state=SEED)
    return Pipeline([("tfidf", feats), ("clf", clf)])


def main() -> None:
    set_seed()
    tr, va, te = load_split("train"), load_split("validation"), load_split("test")
    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment(EXPERIMENT)

    results = []
    with mlflow.start_run(run_name="baseline-tfidf-logreg-grid"):
        for C, cw, ch in itertools.product(*GRID.values()):
            t0 = time.time()
            pipe = build(C, cw, ch).fit(tr["text"], tr["label"])
            m = compute_metrics(va["label"], pipe.predict(va["text"]))
            cfg = {"C": C, "class_weight": str(cw), "char_ngrams": ch}
            results.append((m["macro_f1"], cfg))
            with mlflow.start_run(run_name=f"C={C},cw={cw},char={ch}", nested=True):
                mlflow.log_params(cfg)
                mlflow.log_metrics({"val_macro_f1": m["macro_f1"], "val_accuracy": m["accuracy"],
                                    "val_macro_recall": m["macro_recall"], "fit_seconds": time.time() - t0})
            print(f"{cfg}  val macro-F1={m['macro_f1']:.4f}  acc={m['accuracy']:.4f}  ({time.time()-t0:.0f}s)")

        best_f1, best = max(results, key=lambda x: x[0])
        print("BEST", best, best_f1)
        pipe = build(best["C"], None if best["class_weight"] == "None" else best["class_weight"],
                     best["char_ngrams"]).fit(tr["text"], tr["label"])
        val_m = compute_metrics(va["label"], pipe.predict(va["text"]))
        t0 = time.perf_counter()
        test_pred = pipe.predict(te["text"])
        per_msg_ms = (time.perf_counter() - t0) / len(te) * 1000
        test_m = compute_metrics(te["label"], test_pred)

        out = ARTIFACTS / "baseline"
        out.mkdir(parents=True, exist_ok=True)
        joblib.dump(pipe, out / "tfidf_logreg.joblib")
        summary = {"model": "tfidf+logreg", "selected_config": best, "grid_results": [
            {"val_macro_f1": f, **c} for f, c in results],
            "validation": val_m, "test": test_m, "batch_inference_ms_per_message_cpu": per_msg_ms}
        save_json(summary, out / "metrics.json")
        save_json(summary, REPORTS / "baseline_metrics.json")
        plot_confusion(test_m["confusion_matrix"]["rows_true_cols_pred"],
                       "Baseline TF-IDF+LR, test (TweetEval)", REPORTS / "baseline_confusion_test.png")
        mlflow.log_params({f"best_{k}": v for k, v in best.items()})
        mlflow.log_metrics({**flat_metrics(val_m, "val"), **flat_metrics(test_m, "test"),
                            "inference_ms_per_msg": per_msg_ms})
        mlflow.log_artifact(str(out / "metrics.json"))
        print("VALIDATION\n" + val_m["report_text"])
        print("TEST\n" + test_m["report_text"])
        print(f"inference: {per_msg_ms:.3f} ms/message (batch, CPU)")


if __name__ == "__main__":
    main()
