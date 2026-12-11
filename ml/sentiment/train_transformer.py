"""Stage 3b/4: fine-tune DistilBERT (from the base, non-fine-tuned checkpoint).

Model selection uses validation macro-F1 only; the test split is never read here.

Examples:
  # hyper-parameter sweep (no weights saved)
  ml/.venv/bin/python -m ml.sentiment.train_transformer --sweep
  # final run with chosen settings, saves to ml/artifacts/sentiment/
  ml/.venv/bin/python -m ml.sentiment.train_transformer --lr 3e-5 --class-weighting sqrt --epochs 4 --save
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import time
from pathlib import Path

import mlflow
import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import (AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding,
                          get_linear_schedule_with_warmup)

from ml.sentiment.common import (ARTIFACTS, EXPERIMENT, LABEL2ID, LABELS, MLFLOW_URI, SEED,
                                 compute_metrics, load_split, save_json, set_seed)

BASE_MODEL = "distilbert-base-uncased"   # pretrained language model, NOT a sentiment classifier
MAX_LEN = 128                            # p99 of cleaned token length is 51, max 104


def device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class Encoded(torch.utils.data.Dataset):
    def __init__(self, enc, labels):
        self.enc, self.labels = enc, labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        item = {k: self.enc[k][i] for k in self.enc}
        item["labels"] = int(self.labels[i])
        return item


def class_weights(y: np.ndarray, mode: str) -> torch.Tensor | None:
    if mode == "none":
        return None
    counts = np.bincount(y, minlength=3).astype(float)
    w = counts.sum() / (3 * counts)            # "balanced" inverse frequency
    if mode == "sqrt":
        w = np.sqrt(w)
    return torch.tensor(w / w.mean(), dtype=torch.float32)


@torch.inference_mode()
def predict(model, loader, dev) -> tuple[np.ndarray, np.ndarray, float]:
    model.eval()
    probs, ys, loss_sum, n = [], [], 0.0, 0
    for b in loader:
        b = {k: v.to(dev) for k, v in b.items()}
        out = model(**b)
        loss_sum += float(out.loss) * len(b["labels"]); n += len(b["labels"])
        probs.append(torch.softmax(out.logits.float(), -1).cpu().numpy()); ys.append(b["labels"].cpu().numpy())
    return np.concatenate(probs), np.concatenate(ys), loss_sum / n


def train_one(cfg: dict, save_dir: Path | None, max_train: int | None, parent_run: bool) -> dict:
    set_seed(cfg["seed"])
    dev = device()
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    tr, va = load_split("train"), load_split("validation")
    if max_train:
        tr = tr.sample(max_train, random_state=cfg["seed"])
    enc = lambda df: Encoded(tok(df["text"].tolist(), truncation=True, max_length=MAX_LEN), df["label"].to_numpy())
    coll = DataCollatorWithPadding(tok)
    g = torch.Generator().manual_seed(cfg["seed"])
    tl = DataLoader(enc(tr), batch_size=cfg["batch_size"], shuffle=True, collate_fn=coll, generator=g)
    vl = DataLoader(enc(va), batch_size=128, shuffle=False, collate_fn=coll)

    model = AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL, num_labels=3, id2label=dict(enumerate(LABELS)), label2id=LABEL2ID).to(dev)
    w = class_weights(tr["label"].to_numpy(), cfg["class_weighting"])
    loss_fn = torch.nn.CrossEntropyLoss(weight=None if w is None else w.to(dev))
    no_decay = ["bias", "LayerNorm.weight"]
    params = [{"params": [p for n, p in model.named_parameters() if not any(x in n for x in no_decay)],
               "weight_decay": cfg["weight_decay"]},
              {"params": [p for n, p in model.named_parameters() if any(x in n for x in no_decay)],
               "weight_decay": 0.0}]
    opt = torch.optim.AdamW(params, lr=cfg["lr"])
    total = len(tl) * cfg["epochs"]
    sched = get_linear_schedule_with_warmup(opt, int(cfg["warmup_ratio"] * total), total)

    history, best = [], {"val_macro_f1": -1.0}
    bad_epochs = 0
    run_name = cfg.get("run_name") or f"distilbert lr={cfg['lr']} cw={cfg['class_weighting']}"
    with mlflow.start_run(run_name=run_name, nested=parent_run):
        mlflow.log_params({**cfg, "base_model": BASE_MODEL, "max_len": MAX_LEN, "device": str(dev),
                           "train_rows": len(tr), "val_rows": len(va),
                           "class_weights": None if w is None else [round(x, 4) for x in w.tolist()]})
        step = 0
        for epoch in range(1, cfg["epochs"] + 1):
            model.train(); t0 = time.time(); run_loss = 0.0
            for i, b in enumerate(tl, 1):
                b = {k: v.to(dev) for k, v in b.items()}
                labels = b.pop("labels")
                logits = model(**b).logits
                loss = loss_fn(logits, labels)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
                run_loss += loss.item(); step += 1
                if i % 200 == 0:
                    mlflow.log_metric("train_loss_running", run_loss / i, step=step)
                    print(f"  epoch {epoch} step {i}/{len(tl)} loss {run_loss / i:.4f} "
                          f"({(time.time() - t0) / i:.3f}s/step)", flush=True)
            probs, ys, val_loss = predict(model, vl, dev)
            m = compute_metrics(ys, probs.argmax(1))
            rec = {"epoch": epoch, "train_loss": run_loss / len(tl), "val_loss": val_loss,
                   "val_accuracy": m["accuracy"], "val_macro_f1": m["macro_f1"],
                   "val_macro_recall": m["macro_recall"], "epoch_seconds": time.time() - t0}
            history.append(rec)
            mlflow.log_metrics({k: v for k, v in rec.items() if k != "epoch"}, step=epoch)
            print(f"epoch {epoch}: {json.dumps({k: round(v, 4) for k, v in rec.items()})}", flush=True)
            if m["macro_f1"] > best["val_macro_f1"]:
                best = {**rec, "val_metrics": m}
                bad_epochs = 0
                if save_dir:
                    save_dir.mkdir(parents=True, exist_ok=True)
                    model.save_pretrained(save_dir / "model", safe_serialization=True)
                    tok.save_pretrained(save_dir / "model")
            else:
                bad_epochs += 1
                if bad_epochs > cfg["patience"]:
                    print("early stopping"); break
        mlflow.log_metrics({"best_val_macro_f1": best["val_macro_f1"], "best_epoch": best["epoch"]})
        if save_dir:
            save_json({"config": {**cfg, "base_model": BASE_MODEL, "max_len": MAX_LEN, "device": str(dev)},
                       "history": history, "best_epoch": best["epoch"]}, save_dir / "training_history.json")
            mlflow.log_artifact(str(save_dir / "training_history.json"))
            mlflow.set_tag("saved_to", str(save_dir))
    return {"cfg": cfg, "best": {k: v for k, v in best.items() if k != "val_metrics"}, "history": history}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--class-weighting", choices=["none", "sqrt", "balanced"], default="sqrt")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--patience", type=int, default=1)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--max-train", type=int, default=None, help="subsample train (timing/smoke tests)")
    ap.add_argument("--save", action="store_true")
    ap.add_argument("--configs", default=None, help="sweep only these lr:weighting pairs (resume)")
    ap.add_argument("--sweep-out", default="sweep_results.json")
    a = ap.parse_args()

    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment(EXPERIMENT)
    base = {"lr": a.lr, "class_weighting": a.class_weighting, "epochs": a.epochs, "batch_size": a.batch_size,
            "weight_decay": 0.01, "warmup_ratio": 0.06, "patience": a.patience, "seed": a.seed}

    if a.sweep:
        grid = list(itertools.product([2e-5, 3e-5, 5e-5], ["none", "sqrt"]))
        if a.configs:   # resume: run only these, e.g. "3e-5:sqrt,5e-5:none"
            grid = [(float(c.split(":")[0]), c.split(":")[1]) for c in a.configs.split(",")]
        results = []
        with mlflow.start_run(run_name="distilbert-sweep"):
            for lr, cw in grid:
                r = train_one({**base, "lr": lr, "class_weighting": cw}, None, a.max_train, parent_run=True)
                results.append(r)
                print(f"SWEEP lr={lr} cw={cw} best val macro-F1={r['best']['val_macro_f1']:.4f} "
                      f"(epoch {r['best']['epoch']})", flush=True)
        save_json([{"lr": r["cfg"]["lr"], "class_weighting": r["cfg"]["class_weighting"], **r["best"],
                    "history": r["history"]} for r in results], ARTIFACTS.parent.parent / "reports/sentiment" / a.sweep_out)
        best = max(results, key=lambda r: r["best"]["val_macro_f1"])
        print("BEST CONFIG", best["cfg"], best["best"])
    else:
        save_dir = ARTIFACTS if a.save else None
        r = train_one({**base, "run_name": "distilbert-final" if a.save else None}, save_dir, a.max_train,
                      parent_run=False)
        print("RESULT", json.dumps(r["best"], indent=2))


if __name__ == "__main__":
    main()
