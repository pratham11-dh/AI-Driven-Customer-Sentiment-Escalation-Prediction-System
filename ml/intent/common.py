"""Shared paths, loading and metrics for Model 3 (intent)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             precision_recall_fscore_support)

from ml.intent.labels import INTENTS

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/processed/intent"
ART = ROOT / "ml/artifacts/intent"
REPORTS = ROOT / "ml/reports/intent"
MLFLOW_URI = f"sqlite:///{ROOT / 'ml/mlflow.db'}"
EXPERIMENT = "model3-intent"
K = len(INTENTS)
MINORITY = ["technical_support", "product_complaint", "order_cancellation"]   # smallest train classes
NATURAL_SOURCES = ["banking77", "clinc150"]                                    # human-written (non-template)


def load(split: str) -> pd.DataFrame:
    return pd.read_parquet(DATA / f"{split}.parquet")


def metrics(y, yp) -> dict:
    y, yp = np.asarray(y), np.asarray(yp)
    labels = sorted(set(y.tolist()))   # subsets may not contain every intent
    p, r, f, s = precision_recall_fscore_support(y, yp, labels=range(K), zero_division=0)
    out = {"n": int(len(y)), "accuracy": float(accuracy_score(y, yp))}
    for avg in ["macro", "weighted"]:
        a, b, c, _ = precision_recall_fscore_support(y, yp, labels=labels, average=avg, zero_division=0)
        out.update({f"{avg}_precision": float(a), f"{avg}_recall": float(b), f"{avg}_f1": float(c)})
    out["per_intent"] = {INTENTS[i]: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]),
                                      "support": int(s[i])} for i in range(K)}
    out["confusion_matrix"] = {"labels": INTENTS,
                               "rows_true_cols_pred": confusion_matrix(y, yp, labels=range(K)).tolist()}
    out["report_text"] = classification_report(y, yp, labels=range(K), target_names=INTENTS, digits=4,
                                               zero_division=0)
    return out


def subset_metrics(df: pd.DataFrame, yp: np.ndarray) -> dict:
    """Metrics per source and on the human-written subset (BANKING77 + CLINC150)."""
    out = {}
    for src, idx in df.groupby("source").groups.items():
        m = metrics(df.loc[idx, "label"], yp[df.index.get_indexer(idx)])
        out[src] = {k: v for k, v in m.items() if k in ("n", "accuracy", "macro_f1", "weighted_f1")}
    nat = df["source"].isin(NATURAL_SOURCES).to_numpy()
    m = metrics(df["label"].to_numpy()[nat], yp[nat])
    out["natural_text_subset"] = {k: v for k, v in m.items() if k not in ("report_text", "confusion_matrix")}
    return out


def save_json(o, p: Path) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(o, indent=2))


def plot_confusion(cm, title: str, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cm = np.asarray(cm); norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(10, 8.5))
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(K):
        for j in range(K):
            if cm[i, j]:
                ax.text(j, i, f"{cm[i, j]}\n{norm[i, j]:.0%}", ha="center", va="center", fontsize=6.5,
                        color="white" if norm[i, j] > .5 else "black")
    ax.set_xticks(range(K), INTENTS, rotation=40, ha="right", fontsize=8); ax.set_yticks(range(K), INTENTS, fontsize=8)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(title, fontsize=10)
    fig.tight_layout(); path.parent.mkdir(parents=True, exist_ok=True); fig.savefig(path, dpi=130); plt.close(fig)
