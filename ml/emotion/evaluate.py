"""Stage 5/6 for Model 2: choose between candidates on VALIDATION, then test once.

1. For each trained candidate (ml/artifacts/emotion/candidates/*): validation
   probabilities, per-emotion thresholds tuned on validation, validation macro-F1,
   CPU latency.
2. Select the candidate (highest validation macro-F1; if within 0.01 the faster wins).
3. Choose the primary-emotion rule on validation (argmax prob vs prob/threshold).
4. Copy the winner to ml/artifacts/emotion/model, write label mappings, inference
   config, metrics, confusion matrices; score the test split once.

Run: ml/.venv/bin/python -m ml.emotion.evaluate
"""
from __future__ import annotations

import json
import platform
import shutil
import statistics
import time

import mlflow
import numpy as np
import pandas as pd
import torch
import transformers

from ml.emotion.labels import DROPPED, EMOTIONS, MAPPING
from ml.emotion.metrics import multilabel_metrics, plot_confusion, primary_metrics, tune_thresholds
from ml.emotion.predict import EmotionPredictor
from ml.emotion.train import ART, DATA, EXPERIMENT, MAX_LEN, MLFLOW_URI
from ml.sentiment.train_transformer import device

REPORTS = ART.parents[1] / "reports/emotion"


def probs(p: EmotionPredictor, texts: list[str], bs=128) -> np.ndarray:
    return np.concatenate([p.predict_proba(texts[i:i + bs]) for i in range(0, len(texts), bs)])


def cpu_latency(model_dir, texts) -> dict:
    p = EmotionPredictor(model_dir, device="cpu")
    for t in texts[:10]:
        p.predict(t)
    lat = []
    for t in texts:
        t0 = time.perf_counter(); p.predict(t); lat.append((time.perf_counter() - t0) * 1000)
    lat.sort()
    return {"device": "cpu", "machine": platform.machine(), "torch_threads": torch.get_num_threads(), "n": len(lat),
            "p50_ms": round(statistics.median(lat), 2), "p95_ms": round(lat[int(.95 * len(lat)) - 1], 2)}


def write_cfg(dir_, th, rule, hist):
    (dir_ / "inference_config.json").write_text(json.dumps({
        "emotions": EMOTIONS, "thresholds": dict(zip(EMOTIONS, map(float, th))), "primary_rule": rule,
        "max_len": MAX_LEN, "multi_label": True, "output": "sigmoid probability per emotion",
        "preprocessing": "ml.sentiment.text_preprocessing.clean_text (shared with Model 1)",
        "base_model": hist["config"]["base_model"], "best_epoch": hist["best_epoch"],
        "torch": torch.__version__, "transformers": transformers.__version__}, indent=2))


def main() -> None:
    va, te = pd.read_parquet(DATA / "validation.parquet"), pd.read_parquet(DATA / "test.parquet")
    yva, yte = va[EMOTIONS].to_numpy(), te[EMOTIONS].to_numpy()
    lat_texts = te["text_raw"].sample(200, random_state=0).tolist()
    dev = str(device())

    cands = {}
    for d in sorted((ART / "candidates").iterdir()):
        if not (d / "model").exists():
            continue
        hist = json.loads((d / "training_history.json").read_text())
        write_cfg(d, np.full(len(EMOTIONS), .5), "prob", hist)          # temp config to load the predictor
        pv = probs(EmotionPredictor(d, dev), va["text_raw"].tolist())
        th = tune_thresholds(yva, pv)
        m = multilabel_metrics(yva, pv, th)
        cands[d.name] = {"dir": d, "hist": hist, "pv": pv, "th": th, "val": m, "latency": cpu_latency(d, lat_texts),
                         "params_millions": round(sum(x.numel() for x in EmotionPredictor(d).model.parameters()) / 1e6, 1)}
        print(f"{d.name}: val macro-F1 {m['macro_f1']:.4f}  micro-F1 {m['micro_f1']:.4f}  "
              f"CPU p50 {cands[d.name]['latency']['p50_ms']} ms", flush=True)

    best = max(cands, key=lambda k: cands[k]["val"]["macro_f1"])
    for k, c in cands.items():   # prefer the faster model when quality is within 0.01 macro-F1
        if k != best and cands[best]["val"]["macro_f1"] - c["val"]["macro_f1"] <= 0.01 \
                and c["latency"]["p50_ms"] < cands[best]["latency"]["p50_ms"]:
            best = k
    c = cands[best]
    rules = {r: primary_metrics(yva, c["pv"], c["th"], r)["macro_f1"] for r in ["prob", "prob_over_threshold"]}
    rule = max(rules, key=rules.get)
    print("selected", best, "primary rule", rule, rules)

    dst = ART / "model"
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(c["dir"] / "model", dst)
    shutil.copy(c["dir"] / "training_history.json", ART / "training_history.json")
    write_cfg(ART, c["th"], rule, c["hist"])
    (ART / "label_mapping.json").write_text(json.dumps({
        "emotions": EMOTIONS, "label2id": {e: i for i, e in enumerate(EMOTIONS)},
        "id2label": {str(i): e for i, e in enumerate(EMOTIONS)}, "goemotions_to_target": MAPPING,
        "goemotions_dropped": DROPPED}, indent=2))

    final = EmotionPredictor(ART, dev)
    pt = probs(final, te["text_raw"].tolist())                       # TEST: scored once, here
    test_ml = multilabel_metrics(yte, pt, c["th"])
    test_pr = primary_metrics(yte, pt, c["th"], rule)
    val_pr = primary_metrics(yva, c["pv"], c["th"], rule)
    plot_confusion(test_pr["confusion_matrix"]["rows_true_cols_pred"], f"Emotion ({best}), test, single-label examples",
                   ART / "confusion_test.png")
    plot_confusion(val_pr["confusion_matrix"]["rows_true_cols_pred"], f"Emotion ({best}), validation",
                   ART / "confusion_validation.png")

    pred = [EMOTIONS[i] for i in np.argmax(pt / c["th"] if rule == "prob_over_threshold" else pt, 1)]
    single = yte.sum(1) == 1
    gold = [EMOTIONS[i] if s else "multi" for i, s in zip(yte.argmax(1), single)]
    err = pd.DataFrame({"text": te["text_raw"], "gold": gold, "pred": pred})
    err = err[(err.gold != "multi") & (err.gold != err.pred)]
    errors = {f"{g}->{p}": grp["text"].head(8).tolist() for (g, p), grp in err.groupby(["gold", "pred"]) if len(grp) >= 15}

    metrics = {
        "selected_model": best, "base_model": c["hist"]["config"]["base_model"],
        "selection_rule": "highest validation macro-F1; faster model preferred if within 0.01",
        "candidates_validation": {k: {"base_model": v["hist"]["config"]["base_model"], "best_epoch": v["hist"]["best_epoch"],
                                      "val_macro_f1": v["val"]["macro_f1"], "val_micro_f1": v["val"]["micro_f1"],
                                      "val_macro_average_precision": v["val"]["macro_average_precision"],
                                      "cpu_latency": v["latency"], "params_millions": v["params_millions"]}
                                  for k, v in cands.items()},
        "primary_rule_validation_macro_f1": rules, "primary_rule": rule,
        "validation": {"multilabel": c["val"], "primary_emotion": val_pr},
        "test": {"multilabel": test_ml, "primary_emotion": test_pr},
    }
    for d in (ART, REPORTS):
        (d / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (REPORTS / "error_samples_test.json").write_text(json.dumps(errors, indent=2, ensure_ascii=False))

    mlflow.set_tracking_uri(MLFLOW_URI); mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=f"final-evaluation ({best})"):
        mlflow.log_params({"selected": best, "primary_rule": rule, **{f"threshold_{e}": float(t) for e, t in zip(EMOTIONS, c["th"])}})
        flat = {f"test_{k}": v for k, v in test_ml.items() if isinstance(v, float)}
        flat |= {f"test_primary_{k}": v for k, v in test_pr.items() if isinstance(v, float)}
        flat |= {f"test_{e}_f1": d["f1"] for e, d in test_ml["per_emotion"].items()}
        mlflow.log_metrics(flat)
        for f in ["metrics.json", "inference_config.json", "label_mapping.json", "confusion_test.png", "confusion_validation.png"]:
            mlflow.log_artifact(str(ART / f))

    print("\nTEST multi-label:", json.dumps({k: round(v, 4) for k, v in test_ml.items() if isinstance(v, float)}))
    print({e: round(d["f1"], 3) for e, d in test_ml["per_emotion"].items()})
    print("TEST primary emotion (single-label examples)\n" + test_pr["report_text"])


if __name__ == "__main__":
    main()
