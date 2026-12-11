"""Bring Model 3 candidates trained on Colab back into this project.

Usage (from the project root):
    ml/.venv/bin/python -m ml.scripts.import_colab_intent ~/Downloads/intent_candidates_colab.zip

Extracts the zip into ml/artifacts/intent/candidates/ and logs each candidate's training history to the local
MLflow experiment (tagged source=colab), since the Colab runs wrote to a throwaway MLflow database there.
The local queue's m3_train_* steps then skip those candidates (COLAB_DONE marker) and m3_evaluate scores them.
"""
from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path

import mlflow

from ml.intent.common import ART, EXPERIMENT, MLFLOW_URI

PREFIX = "ml/artifacts/intent/candidates/"


def main(zip_path: str) -> None:
    root = ART.parents[2]
    with zipfile.ZipFile(zip_path) as z:
        names = z.namelist()
        bad = [n for n in names if not n.startswith(PREFIX) or ".." in Path(n).parts]
        if bad:
            sys.exit(f"refusing zip: unexpected paths {bad[:5]}")
        z.extractall(root)
    mlflow.set_tracking_uri(MLFLOW_URI); mlflow.set_experiment(EXPERIMENT)
    for d in sorted((ART / "candidates").iterdir()):
        hist_f, done, imported = d / "training_history.json", d / "COLAB_DONE", d / "MLFLOW_IMPORTED"
        if not (done.exists() and hist_f.exists()) or imported.exists():
            continue
        h = json.loads(hist_f.read_text())
        with mlflow.start_run(run_name=f"{d.name} ({h['config']['base_model']}) [colab]"):
            mlflow.set_tags({"source": "colab", "device": h["device"]})
            mlflow.log_params({k: (json.dumps(v) if isinstance(v, (dict, list)) else v) for k, v in h["config"].items()})
            for rec in h["history"]:
                mlflow.log_metrics({k: v for k, v in rec.items() if k != "epoch"}, step=rec["epoch"])
            best = next(r for r in h["history"] if r["epoch"] == h["best_epoch"])
            mlflow.log_metrics({"best_val_macro_f1": best["val_macro_f1"], "best_epoch": h["best_epoch"]})
            mlflow.log_artifact(str(hist_f))
        imported.write_text("logged to local MLflow\n")
        print(f"imported {d.name}: device={h['device']} best_epoch={h['best_epoch']} val_macro_f1={best['val_macro_f1']:.4f}")


if __name__ == "__main__":
    main(sys.argv[1])
