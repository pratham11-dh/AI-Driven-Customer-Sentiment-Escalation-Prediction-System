"""Model 3: select on VALIDATION, then score the test split once, then an unlabelled real-world check.

Selection: highest validation macro-F1 on the human-written subset (BANKING77 +
CLINC150) because full-validation scores saturate near 0.99 on template text;
ties within 0.01 go to the faster model on CPU.

Run: ml/.venv/bin/python -m ml.intent.evaluate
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

from ml.intent import labels as L
from ml.intent.common import (ART, EXPERIMENT, MINORITY, MLFLOW_URI, NATURAL_SOURCES, REPORTS, ROOT, load, metrics,
                              plot_confusion, save_json, subset_metrics)
from ml.intent.predict import IntentPredictor
from ml.intent.train import MAX_LEN
from ml.sentiment.train_transformer import device


def write_static(dir_, hist):
    save_json({"labels": L.INTENTS, "label2id": {l: i for i, l in enumerate(L.INTENTS)},
               "id2label": {str(i): l for i, l in enumerate(L.INTENTS)}}, dir_ / "label_encoder.json")
    save_json({"base_model": hist["config"]["base_model"], "max_len": MAX_LEN, "best_epoch": hist["best_epoch"],
               "preprocessing": "ml.sentiment.text_preprocessing.clean_text (shared with Models 1-2)",
               "output": "softmax over 12 intents", "torch": torch.__version__,
               "transformers": transformers.__version__}, dir_ / "inference_config.json")


def probs(p, texts, bs=128):
    out = []
    for i in range(0, len(texts), bs):
        out += [[r["all_intents"][l] for l in L.INTENTS] for r in p.predict_batch(texts[i:i + bs])]
    return np.asarray(out)


def latency(dir_, texts):
    p = IntentPredictor(dir_, "cpu")
    for t in texts[:10]:
        p.predict(t)
    lat = []
    for t in texts:
        t0 = time.perf_counter(); p.predict(t); lat.append((time.perf_counter() - t0) * 1000)
    lat.sort()
    return {"device": "cpu", "machine": platform.machine(), "n": len(lat),
            "p50_ms": round(statistics.median(lat), 2), "p95_ms": round(lat[int(.95 * len(lat)) - 1], 2)}


def twcs_check(p) -> dict:
    """Unlabelled real customer tweets: prediction distribution + examples. NOT an accuracy measurement."""
    path = ROOT.parent / "archive/twcs/twcs.csv"
    if not path.exists():
        return {"skipped": f"{path} not found"}
    d = pd.read_csv(path, usecols=["inbound", "text", "in_response_to_tweet_id"], nrows=300_000)
    d = d[(d["inbound"]) & (d["in_response_to_tweet_id"].isna())]          # first customer message of a thread
    d = d[d["text"].str.split().str.len() >= 5].sample(400, random_state=7)
    res = p.predict_batch(d["text"].tolist())
    conf = np.array([r["confidence"] for r in res])
    pred = pd.Series([r["intent"] for r in res])
    ex = [{"text": t, "intent": r["intent"], "confidence": r["confidence"]} for t, r in zip(d["text"], res)]
    return {"n": len(d), "predicted_distribution": pred.value_counts().to_dict(),
            "confidence": {"median": float(np.median(conf)), "share_below_0.5": float((conf < .5).mean()),
                           "share_below_0.8": float((conf < .8).mean())},
            "examples_first_40": ex[:40]}


def main() -> None:
    va, te = load("validation"), load("test")
    nat = va["source"].isin(NATURAL_SOURCES).to_numpy()
    dev = str(device())
    lat_texts = te["text_raw"].sample(200, random_state=0).tolist()
    cands = {}
    for d in sorted((ART / "candidates").iterdir()):
        if not (d / "model").exists():
            continue
        hist = json.loads((d / "training_history.json").read_text())
        write_static(d, hist)
        pv = probs(IntentPredictor(d, dev), va["text_raw"].tolist()); yp = pv.argmax(1)
        cands[d.name] = {"dir": d, "hist": hist, "val": metrics(va["label"], yp),
                         "val_nat": metrics(va["label"].to_numpy()[nat], yp[nat]), "lat": latency(d, lat_texts)}
        c = cands[d.name]
        print(f"{d.name}: val macro-F1 {c['val']['macro_f1']:.4f} natural {c['val_nat']['macro_f1']:.4f} "
              f"CPU p50 {c['lat']['p50_ms']} ms", flush=True)
    best = max(cands, key=lambda k: cands[k]["val_nat"]["macro_f1"])
    for k, c in cands.items():
        if k != best and cands[best]["val_nat"]["macro_f1"] - c["val_nat"]["macro_f1"] <= 0.01 \
                and c["lat"]["p50_ms"] < cands[best]["lat"]["p50_ms"]:
            best = k
    c = cands[best]; print("selected:", best)

    if (ART / "model").exists():
        shutil.rmtree(ART / "model")
    shutil.copytree(c["dir"] / "model", ART / "model")
    shutil.copy(c["dir"] / "training_history.json", ART / "training_history.json")
    write_static(ART, c["hist"])
    save_json({"targets": L.INTENTS, "rule": (L.__doc__ or "").strip(),
               "bitext_customer_support": L.BITEXT_CS, "bitext_retail_ecommerce": L.BITEXT_ECOM,
               "bitext_media": L.BITEXT_MEDIA, "bitext_media_excluded_regex": L.MEDIA_EXCLUDE_REGEX,
               "banking77": L.BANKING77, "clinc150_to_target": L.CLINC_TO_TARGET,
               "clinc150_other": "all CLINC150 intents incl. oos, except those in clinc150_excluded",
               "clinc150_excluded": sorted(L.CLINC_EXCLUDE), "placeholders": L.PLACEHOLDERS}, ART / "intent_mapping.json")

    final = IntentPredictor(ART, dev)
    pt = probs(final, te["text_raw"].tolist()); yp = pt.argmax(1)          # TEST: scored once
    test_m = metrics(te["label"], yp)
    by_src = subset_metrics(te, yp)
    plot_confusion(test_m["confusion_matrix"]["rows_true_cols_pred"], f"Intent ({best}), test", ART / "confusion_test.png")
    plot_confusion(c["val"]["confusion_matrix"]["rows_true_cols_pred"], f"Intent ({best}), validation",
                   ART / "confusion_validation.png")
    wrong = te.assign(pred=[L.INTENTS[i] for i in yp], conf=pt.max(1).round(3))[yp != te["label"].to_numpy()]
    errors = wrong[["text_raw", "target", "pred", "conf", "source"]].head(80).to_dict("records")
    tw = twcs_check(IntentPredictor(ART, dev))
    base = json.loads((REPORTS / "baseline_metrics.json").read_text())

    out = {"selected_model": best, "base_model": c["hist"]["config"]["base_model"],
           "selection_rule": "highest validation macro-F1 on human-written subset; faster model if within 0.01",
           "candidates_validation": {k: {"base_model": v["hist"]["config"]["base_model"], "best_epoch": v["hist"]["best_epoch"],
                                         "val_accuracy": v["val"]["accuracy"], "val_macro_f1": v["val"]["macro_f1"],
                                         "val_natural_macro_f1": v["val_nat"]["macro_f1"], "cpu_latency": v["lat"]}
                                     for k, v in cands.items()}
           | {"tfidf_logreg_baseline": {"val_macro_f1": base["validation"]["macro_f1"],
                                        "test_macro_f1": base["test"]["macro_f1"],
                                        "test_natural_macro_f1": base["test_by_source"]["natural_text_subset"]["macro_f1"],
                                        "batch_ms_per_message_cpu": base["batch_ms_per_message_cpu"]}},
           "validation": c["val"], "test": test_m, "test_by_source": by_src,
           "minority_intents_test": {i: test_m["per_intent"][i] for i in MINORITY},
           "twcs_unlabelled_check": tw}
    save_json(out, ART / "metrics.json"); save_json(out, REPORTS / "metrics.json")
    save_json(errors, REPORTS / "error_samples_test.json")

    mlflow.set_tracking_uri(MLFLOW_URI); mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=f"final-evaluation ({best})"):
        mlflow.log_param("selected", best)
        mlflow.log_metrics({"test_accuracy": test_m["accuracy"], "test_macro_f1": test_m["macro_f1"],
                            "test_weighted_f1": test_m["weighted_f1"],
                            "test_natural_macro_f1": by_src["natural_text_subset"]["macro_f1"],
                            **{f"test_{i}_f1": d["f1"] for i, d in test_m["per_intent"].items()}})
        for f in ["metrics.json", "label_encoder.json", "intent_mapping.json", "inference_config.json",
                  "confusion_test.png", "training_history.json"]:
            mlflow.log_artifact(str(ART / f))
    print("TEST\n" + test_m["report_text"])
    print("by source:", json.dumps({k: {kk: round(vv, 4) for kk, vv in v.items() if isinstance(vv, float)}
                                    for k, v in by_src.items()}))
    print("TWCS:", json.dumps({k: v for k, v in tw.items() if k != "examples_first_40"}))


if __name__ == "__main__":
    main()
