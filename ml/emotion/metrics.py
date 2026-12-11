"""Multi-label and primary-emotion metrics for Model 2."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, classification_report, confusion_matrix,
                             f1_score, hamming_loss, multilabel_confusion_matrix,
                             precision_recall_fscore_support, roc_auc_score)

from ml.emotion.labels import EMOTIONS

K = len(EMOTIONS)


def tune_thresholds(y: np.ndarray, p: np.ndarray, grid=np.arange(0.05, 0.96, 0.01)) -> np.ndarray:
    """Per-emotion threshold maximising that emotion's F1 (validation data only)."""
    th = np.zeros(K)
    for j in range(K):
        scores = [f1_score(y[:, j], p[:, j] >= t, zero_division=0) for t in grid]
        th[j] = float(grid[int(np.argmax(scores))])
    return th


def binarize(p: np.ndarray, th: np.ndarray) -> np.ndarray:
    """Apply thresholds; if nothing passes, keep the top-scoring emotion (every message gets >=1 label)."""
    yhat = (p >= th).astype(int)
    empty = yhat.sum(1) == 0
    yhat[empty, np.argmax(p[empty] / th, axis=1)] = 1
    return yhat


def primary(p: np.ndarray, th: np.ndarray, rule: str) -> np.ndarray:
    return np.argmax(p / th if rule == "prob_over_threshold" else p, axis=1)


def multilabel_metrics(y: np.ndarray, p: np.ndarray, th: np.ndarray) -> dict:
    yhat = binarize(p, th)
    pc = precision_recall_fscore_support(y, yhat, zero_division=0)
    out = {"subset_accuracy": float(accuracy_score(y, yhat)), "hamming_loss": float(hamming_loss(y, yhat))}
    for avg in ["micro", "macro", "weighted", "samples"]:
        pr, rc, f1, _ = precision_recall_fscore_support(y, yhat, average=avg, zero_division=0)
        out.update({f"{avg}_precision": float(pr), f"{avg}_recall": float(rc), f"{avg}_f1": float(f1)})
    out["macro_roc_auc"] = float(roc_auc_score(y, p, average="macro"))
    out["macro_average_precision"] = float(average_precision_score(y, p, average="macro"))
    mcm = multilabel_confusion_matrix(y, yhat)
    out["per_emotion"] = {e: {"precision": float(pc[0][j]), "recall": float(pc[1][j]), "f1": float(pc[2][j]),
                              "support": int(pc[3][j]), "threshold": float(th[j]),
                              "roc_auc": float(roc_auc_score(y[:, j], p[:, j])),
                              "average_precision": float(average_precision_score(y[:, j], p[:, j])),
                              "confusion_2x2_[[tn,fp],[fn,tp]]": mcm[j].tolist()}
                          for j, e in enumerate(EMOTIONS)}
    return out


def primary_metrics(y: np.ndarray, p: np.ndarray, th: np.ndarray, rule: str) -> dict:
    """Single-label view: examples with exactly one gold emotion; predicted = primary emotion.

    This is what the API's "emotion" field returns, so it gets the standard
    accuracy / precision / recall / F1 / KxK confusion matrix.
    """
    single = y.sum(1) == 1
    yt, yp = y[single].argmax(1), primary(p[single], th, rule)
    pr, rc, f1, sup = precision_recall_fscore_support(yt, yp, labels=range(K), zero_division=0)
    mp, mr, mf, _ = precision_recall_fscore_support(yt, yp, average="macro", labels=range(K), zero_division=0)
    wp, wr, wf, _ = precision_recall_fscore_support(yt, yp, average="weighted", labels=range(K), zero_division=0)
    # Lenient top-1: primary prediction is any of the gold labels (all examples)
    lenient = float(np.mean(y[np.arange(len(y)), primary(p, th, rule)] == 1))
    return {"n_single_label_examples": int(single.sum()), "rule": rule,
            "accuracy": float(accuracy_score(yt, yp)),
            "macro_precision": float(mp), "macro_recall": float(mr), "macro_f1": float(mf),
            "weighted_precision": float(wp), "weighted_recall": float(wr), "weighted_f1": float(wf),
            "top1_in_gold_all_examples": lenient,
            "per_emotion": {e: {"precision": float(pr[j]), "recall": float(rc[j]), "f1": float(f1[j]),
                                "support": int(sup[j])} for j, e in enumerate(EMOTIONS)},
            "confusion_matrix": {"labels": EMOTIONS, "rows_true_cols_pred":
                                 confusion_matrix(yt, yp, labels=range(K)).tolist()},
            "report_text": classification_report(yt, yp, labels=range(K), target_names=EMOTIONS, digits=4,
                                                 zero_division=0)}


def plot_confusion(cm, title: str, path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cm = np.asarray(cm); norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(7.2, 6))
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(K):
        for j in range(K):
            ax.text(j, i, f"{cm[i, j]}\n{norm[i, j]:.0%}", ha="center", va="center", fontsize=7.5,
                    color="white" if norm[i, j] > .5 else "black")
    ax.set_xticks(range(K), EMOTIONS, rotation=35, ha="right"); ax.set_yticks(range(K), EMOTIONS)
    ax.set_xlabel("Predicted (primary emotion)"); ax.set_ylabel("True"); ax.set_title(title, fontsize=10)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)
