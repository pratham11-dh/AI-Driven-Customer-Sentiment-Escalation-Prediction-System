"""Shared constants, data loading, metrics and MLflow setup for Model 1."""
from __future__ import annotations

import json
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             precision_recall_fscore_support)

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/processed/sentiment"
ARTIFACTS = ROOT / "ml/artifacts/sentiment"
REPORTS = ROOT / "ml/reports/sentiment"
LABELS = ["negative", "neutral", "positive"]          # index == label id
LABEL2ID = {l: i for i, l in enumerate(LABELS)}
SEED = 42
MLFLOW_URI = f"sqlite:///{ROOT / 'ml/mlflow.db'}"
EXPERIMENT = "model1-sentiment"


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass


def load_split(name: str) -> pd.DataFrame:
    return pd.read_parquet(DATA / f"{name}.parquet")


def compute_metrics(y_true, y_pred) -> dict:
    """Accuracy, macro and weighted P/R/F1, per-class metrics and confusion matrix.

    macro_recall is also TweetEval's official sentiment metric, so results can
    be compared with its leaderboard.
    """
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=range(3), zero_division=0)
    mp, mr, mf, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    wp, wr, wf, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(mp), "macro_recall": float(mr), "macro_f1": float(mf),
        "weighted_precision": float(wp), "weighted_recall": float(wr), "weighted_f1": float(wf),
        "per_class": {LABELS[i]: {"precision": float(p[i]), "recall": float(r[i]),
                                  "f1": float(f[i]), "support": int(s[i])} for i in range(3)},
        "confusion_matrix": {"labels": LABELS,
                             "rows_true_cols_pred": confusion_matrix(y_true, y_pred, labels=range(3)).tolist()},
        "report_text": classification_report(y_true, y_pred, labels=range(3), target_names=LABELS,
                                             digits=4, zero_division=0),
    }


def flat_metrics(m: dict, prefix: str) -> dict:
    out = {f"{prefix}_{k}": v for k, v in m.items() if isinstance(v, float)}
    for lab, d in m["per_class"].items():
        for k in ("precision", "recall", "f1"):
            out[f"{prefix}_{lab}_{k}"] = d[k]
    return out


def save_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2))


def plot_confusion(cm, title: str, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cm = np.asarray(cm)
    norm = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(5, 4.2))
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{cm[i, j]}\n{norm[i, j]:.1%}", ha="center", va="center",
                    color="white" if norm[i, j] > .5 else "black", fontsize=9)
    ax.set_xticks(range(3), LABELS); ax.set_yticks(range(3), LABELS)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(title, fontsize=10)
    fig.tight_layout(); path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130); plt.close(fig)
