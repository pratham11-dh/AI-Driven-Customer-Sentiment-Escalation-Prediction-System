"""Stage 5/6: evaluate the saved DistilBERT model and write the remaining artifacts.

Reads ml/artifacts/sentiment/model (written by train_transformer --save) and writes:
  metrics.json, label_encoder.json, inference_config.json, confusion_*.png,
  error_samples.json, and logs everything to MLflow.
The test split is scored here, once, after model selection is finished.

Run: ml/.venv/bin/python -m ml.sentiment.evaluate
"""
from __future__ import annotations

import json
import platform
import statistics
import time

import mlflow
import numpy as np
import torch
import transformers

from ml.sentiment.common import (ARTIFACTS, EXPERIMENT, LABEL2ID, LABELS, MLFLOW_URI, REPORTS,
                                 compute_metrics, flat_metrics, load_split, plot_confusion, save_json)
from ml.sentiment.predict import SentimentPredictor
from ml.sentiment.train_transformer import MAX_LEN, device


def batched_probs(p: SentimentPredictor, texts: list[str], bs: int = 128) -> np.ndarray:
    out = []
    for i in range(0, len(texts), bs):
        out += [[r["scores"][l] for l in LABELS] for r in p.predict_batch(texts[i:i + bs], True)]
    return np.asarray(out)


def main() -> None:
    save_json({"labels": LABELS, "label2id": LABEL2ID, "id2label": {str(i): l for i, l in enumerate(LABELS)}},
              ARTIFACTS / "label_encoder.json")
    hist = json.loads((ARTIFACTS / "training_history.json").read_text())
    save_json({"base_model": hist["config"]["base_model"], "max_len": MAX_LEN,
               "preprocessing": "ml.sentiment.text_preprocessing.clean_text (demojize=True)",
               "labels": LABELS, "training_config": hist["config"], "best_epoch": hist["best_epoch"],
               "torch": torch.__version__, "transformers": transformers.__version__},
              ARTIFACTS / "inference_config.json")

    fast = SentimentPredictor(ARTIFACTS, device=str(device()))   # GPU for bulk scoring
    va, te = load_split("validation"), load_split("test")
    # Score raw text: the predictor cleans it, exactly as in production.
    val_probs = batched_probs(fast, va["text_raw"].tolist())
    test_probs = batched_probs(fast, te["text_raw"].tolist())
    val_m = compute_metrics(va["label"], val_probs.argmax(1))
    test_m = compute_metrics(te["label"], test_probs.argmax(1))

    # Confidence vs correctness on test (is "confidence" meaningful?)
    conf, correct = test_probs.max(1), test_probs.argmax(1) == te["label"].to_numpy()
    bins = [(0, .5), (.5, .7), (.7, .9), (.9, 1.01)]
    calib = [{"confidence_range": f"{lo:.1f}-{min(hi, 1):.1f}", "n": int(((conf >= lo) & (conf < hi)).sum()),
              "accuracy": float(correct[(conf >= lo) & (conf < hi)].mean()) if ((conf >= lo) & (conf < hi)).any() else None}
             for lo, hi in bins]

    # Latency on CPU, single message (the realistic serving path)
    cpu = SentimentPredictor(ARTIFACTS, device="cpu")
    sample = te["text_raw"].sample(200, random_state=0).tolist()
    for t in sample[:10]:
        cpu.predict(t)                       # warm-up
    lat = []
    for t in sample:
        t0 = time.perf_counter(); cpu.predict(t); lat.append((time.perf_counter() - t0) * 1000)
    lat.sort()
    latency = {"device": "cpu", "machine": platform.machine(), "torch_threads": torch.get_num_threads(),
               "n": len(lat), "p50_ms": round(statistics.median(lat), 2),
               "p95_ms": round(lat[int(.95 * len(lat)) - 1], 2), "mean_ms": round(statistics.mean(lat), 2)}

    wrong = te.assign(pred=[LABELS[i] for i in test_probs.argmax(1)], conf=conf.round(3),
                      true=[LABELS[i] for i in te["label"]])[~correct]
    errors = {f"{t}->{p}": g.sort_values("conf", ascending=False).head(12)[["text_raw", "conf"]].to_dict("records")
              for (t, p), g in wrong.groupby(["true", "pred"])}
    save_json(errors, REPORTS / "error_samples_test.json")

    baseline = json.loads((REPORTS / "baseline_metrics.json").read_text())
    metrics = {"model": "distilbert-base-uncased fine-tuned on TweetEval sentiment",
               "validation": val_m, "test": test_m, "test_confidence_vs_accuracy": calib,
               "cpu_latency_single_message": latency,
               "baseline_tfidf_logreg": {"validation_macro_f1": baseline["validation"]["macro_f1"],
                                         "test_macro_f1": baseline["test"]["macro_f1"],
                                         "test_accuracy": baseline["test"]["accuracy"],
                                         "test_macro_recall": baseline["test"]["macro_recall"]}}
    save_json(metrics, ARTIFACTS / "metrics.json")
    save_json(metrics, REPORTS / "distilbert_metrics.json")
    for name, m in [("validation", val_m), ("test", test_m)]:
        plot_confusion(m["confusion_matrix"]["rows_true_cols_pred"], f"DistilBERT, {name} (TweetEval)",
                       ARTIFACTS / f"confusion_{name}.png")

    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name="distilbert-final-evaluation"):
        mlflow.log_params({"artifact_dir": str(ARTIFACTS), **{k: v for k, v in hist["config"].items()
                                                              if k != "run_name"}})
        mlflow.log_metrics({**flat_metrics(val_m, "val"), **flat_metrics(test_m, "test"),
                            "cpu_latency_p50_ms": latency["p50_ms"], "cpu_latency_p95_ms": latency["p95_ms"]})
        for f in ["metrics.json", "label_encoder.json", "inference_config.json", "training_history.json",
                  "confusion_validation.png", "confusion_test.png"]:
            mlflow.log_artifact(str(ARTIFACTS / f))

    print("VALIDATION\n" + val_m["report_text"])
    print("TEST\n" + test_m["report_text"])
    print("confidence vs accuracy:", json.dumps(calib))
    print("latency:", json.dumps(latency))


if __name__ == "__main__":
    main()
