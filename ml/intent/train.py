"""Model 3: fine-tune a pretrained encoder (base checkpoint) for 12-way intent classification.

Weighted cross-entropy (sqrt inverse frequency) for the smaller intents.
Best epoch chosen on validation macro-F1; the test split is not read here.

  ml/.venv/bin/python -m ml.intent.train --model distilbert-base-uncased --name distilbert
  ml/.venv/bin/python -m ml.intent.train --model roberta-base --name roberta --lr 3e-5
"""
from __future__ import annotations

import argparse
import json
import time

import mlflow
import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import (AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding,
                          get_linear_schedule_with_warmup)

from ml.intent.common import ART, EXPERIMENT, K, MLFLOW_URI, NATURAL_SOURCES, load, metrics
from ml.intent.labels import INTENTS
from ml.sentiment.common import set_seed
from ml.sentiment.train_transformer import Encoded, device

MAX_LEN = 64   # longest message is 79 words (BANKING77); p99 is far shorter


@torch.inference_mode()
def predict(model, loader, dev):
    model.eval(); P, L, n = [], 0.0, 0
    for b in loader:
        b = {k: v.to(dev) for k, v in b.items()}
        out = model(**b); L += out.loss.item() * len(b["labels"]); n += len(b["labels"])
        P.append(torch.softmax(out.logits.float(), -1).cpu().numpy())
    return np.concatenate(P), L / n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="distilbert-base-uncased")
    ap.add_argument("--name", required=True)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--patience", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-train", type=int, default=None)
    a = ap.parse_args()
    set_seed(a.seed); dev = device()
    out_dir = ART / "candidates" / a.name
    # Candidate already trained on a cloud GPU (Colab) and copied back: reuse it instead of retraining.
    if (out_dir / "COLAB_DONE").exists() and (out_dir / "model").is_dir() and (out_dir / "training_history.json").exists():
        print(f"SKIP {a.name}: using Colab-trained candidate in {out_dir}")
        print("BEST", json.dumps(json.loads((out_dir / "training_history.json").read_text()).get("best_epoch")))
        return
    tr, va = load("train"), load("validation")
    if a.max_train:
        tr = tr.sample(a.max_train, random_state=a.seed)
    tok = AutoTokenizer.from_pretrained(a.model)
    enc = lambda df: Encoded(tok(df["text"].tolist(), truncation=True, max_length=MAX_LEN), df["label"].to_numpy())
    coll = DataCollatorWithPadding(tok)
    tl = DataLoader(enc(tr), batch_size=a.batch_size, shuffle=True, collate_fn=coll,
                    generator=torch.Generator().manual_seed(a.seed))
    vl = DataLoader(enc(va), batch_size=128, collate_fn=coll)
    model = AutoModelForSequenceClassification.from_pretrained(
        a.model, num_labels=K, id2label=dict(enumerate(INTENTS)), label2id={l: i for i, l in enumerate(INTENTS)}).to(dev)
    cnt = np.bincount(tr["label"], minlength=K).astype(float)
    w = np.sqrt(cnt.sum() / (K * cnt)); w = w / w.mean()
    loss_fn = torch.nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32, device=dev))
    nd = ["bias", "LayerNorm.weight", "layer_norm.weight"]
    opt = torch.optim.AdamW([
        {"params": [p for n, p in model.named_parameters() if not any(x in n for x in nd)], "weight_decay": 0.01},
        {"params": [p for n, p in model.named_parameters() if any(x in n for x in nd)], "weight_decay": 0.0}], lr=a.lr)
    total = len(tl) * a.epochs
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * total), total)
    cfg = {"base_model": a.model, "lr": a.lr, "epochs": a.epochs, "batch_size": a.batch_size, "max_len": MAX_LEN,
           "patience": a.patience, "seed": a.seed, "weight_decay": 0.01, "warmup_ratio": 0.06,
           "class_weights": dict(zip(INTENTS, np.round(w, 3).tolist())), "intents": INTENTS}
    nat = va["source"].isin(NATURAL_SOURCES).to_numpy()

    mlflow.set_tracking_uri(MLFLOW_URI); mlflow.set_experiment(EXPERIMENT)
    hist, best, bad, step = [], {"val_macro_f1": -1}, 0, 0
    with mlflow.start_run(run_name=f"{a.name} ({a.model})"):
        mlflow.log_params({k: (json.dumps(v) if isinstance(v, (dict, list)) else v) for k, v in cfg.items()}
                          | {"device": str(dev), "train_rows": len(tr)})
        for ep in range(1, a.epochs + 1):
            model.train(); t0 = time.time(); run = 0.0
            for i, b in enumerate(tl, 1):
                b = {k: v.to(dev) for k, v in b.items()}
                y = b.pop("labels")
                loss = loss_fn(model(**b).logits, y)
                loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
                run += loss.item(); step += 1
                if i % 200 == 0:
                    mlflow.log_metric("train_loss_running", run / i, step=step)
                    print(f"  ep {ep} step {i}/{len(tl)} loss {run / i:.4f}", flush=True)
            pv, vloss = predict(model, vl, dev)
            yp = pv.argmax(1); m = metrics(va["label"], yp); mn = metrics(va["label"].to_numpy()[nat], yp[nat])
            rec = {"epoch": ep, "train_loss": run / len(tl), "val_loss": vloss, "val_accuracy": m["accuracy"],
                   "val_macro_f1": m["macro_f1"], "val_natural_macro_f1": mn["macro_f1"],
                   "epoch_seconds": time.time() - t0}
            hist.append(rec); mlflow.log_metrics({k: v for k, v in rec.items() if k != "epoch"}, step=ep)
            print("epoch", json.dumps({k: round(v, 4) for k, v in rec.items()}), flush=True)
            score = (m["macro_f1"], mn["macro_f1"])
            if score > (best["val_macro_f1"], best.get("val_natural_macro_f1", -1)):
                best, bad = rec, 0
                out_dir.mkdir(parents=True, exist_ok=True)
                model.save_pretrained(out_dir / "model", safe_serialization=True); tok.save_pretrained(out_dir / "model")
            else:
                bad += 1
                if bad > a.patience:
                    print("early stopping"); break
        (out_dir / "training_history.json").write_text(json.dumps(
            {"config": cfg, "history": hist, "best_epoch": best["epoch"], "device": str(dev)}, indent=2))
        mlflow.log_metrics({"best_val_macro_f1": best["val_macro_f1"], "best_epoch": best["epoch"]})
        mlflow.log_artifact(str(out_dir / "training_history.json"))
    print("BEST", json.dumps(best))


if __name__ == "__main__":
    main()
