"""Stage 3/4 for Model 2: fine-tune a pretrained encoder for multi-label emotion detection.

Starts from base checkpoints only (distilbert-base-uncased / roberta-base), never
from an emotion classifier. Loss: BCEWithLogits with per-emotion pos_weight
(sqrt of negative/positive ratio, capped at 10) for class imbalance.
Epoch selection uses validation macro-F1 (thresholds tuned on validation);
the test split is not read here.

  ml/.venv/bin/python -m ml.emotion.train --model roberta-base --name roberta
  ml/.venv/bin/python -m ml.emotion.train --model distilbert-base-uncased --name distilbert
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import (AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding,
                          get_linear_schedule_with_warmup)

from ml.emotion.labels import EMOTIONS, MAPPING
from ml.emotion.metrics import multilabel_metrics, tune_thresholds
from ml.sentiment.common import set_seed
from ml.sentiment.train_transformer import device

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/processed/emotion"
ART = ROOT / "ml/artifacts/emotion"
MLFLOW_URI = f"sqlite:///{ROOT / 'ml/mlflow.db'}"
EXPERIMENT = "model2-emotion"
MAX_LEN = 128      # p99 of tokens is 36; long outliers are truncated


def load(split: str) -> tuple[list[str], np.ndarray, pd.DataFrame]:
    df = pd.read_parquet(DATA / f"{split}.parquet")
    return df["text"].tolist(), df[EMOTIONS].to_numpy(np.float32), df


class DS(torch.utils.data.Dataset):
    def __init__(self, enc, y):
        self.enc, self.y = enc, y

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        d = {k: self.enc[k][i] for k in self.enc}
        d["labels"] = self.y[i]
        return d


def collate_fn(tok):
    pad = DataCollatorWithPadding(tok)

    def f(batch):
        labels = torch.tensor(np.stack([b.pop("labels") for b in batch]))
        out = pad(batch); out["labels"] = labels
        return out
    return f


@torch.inference_mode()
def predict_probs(model, loader, dev) -> np.ndarray:
    model.eval(); out = []
    for b in loader:
        b.pop("labels", None)
        out.append(torch.sigmoid(model(**{k: v.to(dev) for k, v in b.items()}).logits.float()).cpu().numpy())
    return np.concatenate(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="roberta-base")
    ap.add_argument("--name", required=True, help="candidate name, e.g. roberta")
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--patience", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-train", type=int, default=None)
    a = ap.parse_args()
    cfg = {"base_model": a.model, "lr": a.lr, "epochs": a.epochs, "batch_size": a.batch_size,
           "patience": a.patience, "seed": a.seed, "max_len": MAX_LEN, "weight_decay": 0.01,
           "warmup_ratio": 0.06, "loss": "BCEWithLogits + pos_weight=sqrt(neg/pos) capped 10",
           "emotions": EMOTIONS, "mapping": MAPPING}
    set_seed(a.seed); dev = device()
    out_dir = ART / "candidates" / a.name

    tok = AutoTokenizer.from_pretrained(a.model)
    xtr, ytr, _ = load("train"); xva, yva, _ = load("validation")
    if a.max_train:
        idx = np.random.default_rng(a.seed).choice(len(xtr), a.max_train, replace=False)
        xtr, ytr = [xtr[i] for i in idx], ytr[idx]
    enc = lambda x: tok(x, truncation=True, max_length=MAX_LEN)
    g = torch.Generator().manual_seed(a.seed)
    tl = DataLoader(DS(enc(xtr), ytr), batch_size=a.batch_size, shuffle=True, collate_fn=collate_fn(tok), generator=g)
    vl = DataLoader(DS(enc(xva), yva), batch_size=128, collate_fn=collate_fn(tok))

    model = AutoModelForSequenceClassification.from_pretrained(
        a.model, num_labels=len(EMOTIONS), problem_type="multi_label_classification",
        id2label=dict(enumerate(EMOTIONS)), label2id={e: i for i, e in enumerate(EMOTIONS)}).to(dev)
    pos = ytr.sum(0); pw = np.clip(np.sqrt((len(ytr) - pos) / pos), 1.0, 10.0)
    cfg["pos_weight"] = dict(zip(EMOTIONS, np.round(pw, 3).tolist()))
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pw, dtype=torch.float32, device=dev))
    plain_bce = torch.nn.BCEWithLogitsLoss()
    nd = ["bias", "LayerNorm.weight", "layer_norm.weight"]
    opt = torch.optim.AdamW([
        {"params": [p for n, p in model.named_parameters() if not any(x in n for x in nd)], "weight_decay": 0.01},
        {"params": [p for n, p in model.named_parameters() if any(x in n for x in nd)], "weight_decay": 0.0}], lr=a.lr)
    total = len(tl) * a.epochs
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * total), total)

    mlflow.set_tracking_uri(MLFLOW_URI); mlflow.set_experiment(EXPERIMENT)
    history, best, bad = [], {"val_macro_f1": -1}, 0
    with mlflow.start_run(run_name=f"{a.name} ({a.model})"):
        mlflow.log_params({k: (json.dumps(v) if isinstance(v, (dict, list)) else v) for k, v in cfg.items()}
                          | {"device": str(dev), "train_rows": len(ytr), "val_rows": len(yva)})
        step = 0
        for ep in range(1, a.epochs + 1):
            model.train(); t0 = time.time(); run = 0.0
            for i, b in enumerate(tl, 1):
                y = b.pop("labels").to(dev)
                loss = loss_fn(model(**{k: v.to(dev) for k, v in b.items()}).logits, y)
                loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
                run += loss.item(); step += 1
                if i % 200 == 0:
                    mlflow.log_metric("train_loss_running", run / i, step=step)
                    print(f"  ep {ep} step {i}/{len(tl)} loss {run / i:.4f} ({(time.time() - t0) / i:.3f}s/step)", flush=True)
            pv = predict_probs(model, vl, dev)
            val_loss = float(plain_bce(torch.logit(torch.tensor(pv).clamp(1e-6, 1 - 1e-6)), torch.tensor(yva)))
            th = tune_thresholds(yva, pv)
            m = multilabel_metrics(yva, pv, th)
            m05 = multilabel_metrics(yva, pv, np.full(len(EMOTIONS), 0.5))
            rec = {"epoch": ep, "train_loss_weighted": run / len(tl), "val_loss_bce": val_loss,
                   "val_macro_f1": m["macro_f1"], "val_micro_f1": m["micro_f1"], "val_macro_f1_at_0.5": m05["macro_f1"],
                   "val_macro_ap": m["macro_average_precision"], "epoch_seconds": time.time() - t0}
            history.append(rec)
            mlflow.log_metrics({k: v for k, v in rec.items() if k != "epoch"}, step=ep)
            print("epoch", json.dumps({k: round(v, 4) for k, v in rec.items()}), flush=True)
            if m["macro_f1"] > best["val_macro_f1"]:
                best, bad = rec, 0
                out_dir.mkdir(parents=True, exist_ok=True)
                model.save_pretrained(out_dir / "model", safe_serialization=True)
                tok.save_pretrained(out_dir / "model")
            else:
                bad += 1
                if bad > a.patience:
                    print("early stopping"); break
        (out_dir / "training_history.json").write_text(json.dumps(
            {"config": cfg, "history": history, "best_epoch": best["epoch"], "device": str(dev)}, indent=2))
        mlflow.log_metrics({"best_val_macro_f1": best["val_macro_f1"], "best_epoch": best["epoch"]})
        mlflow.log_artifact(str(out_dir / "training_history.json"))
    print("BEST", json.dumps(best))


if __name__ == "__main__":
    main()
