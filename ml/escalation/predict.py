"""Model 4 inference: escalation risk for a conversation (as of its latest customer message).

Input (JSON-serialisable, FastAPI-friendly):
{
  "messages": [
    {"role": "customer", "text": "Where is my parcel?", "timestamp": "2026-12-09T10:00:00Z"},
    {"role": "agent",    "text": "Sorry! Can you DM us your order number?", "timestamp": "2026-12-09T10:20:00Z"},
    {"role": "customer", "text": "Sent it an hour ago. Still nothing!!", "timestamp": "2026-12-09T11:30:00Z",
     "model_outputs": {...optional: outputs of Models 1-3 for this message, see below...}}
  ],
  "customer_history": {"previous_conversations": 2, "previous_escalations": 0}      # optional
}
`model_outputs` may hold the native outputs of the other models, so the backend does not run them twice:
  {"sentiment": <Model 1 output with "scores">, "emotion": <Model 2 output>, "intent": <Model 3 output>}
Customer messages without it are scored here with Models 1-3.

Output:
{"escalation_probability": 0.87, "escalation_prediction": true, "risk_level": "high", "threshold": 0.31,
 "top_factors": ["High frustration probability", ...]}
All values come from the trained model, its calibration and SHAP values for this conversation. Top factors are the
features that raised this conversation's score the most; they are associations, not proven causes.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

# PyTorch (Models 1-3) and XGBoost each ship their own OpenMP runtime; on macOS, running both multi-threaded in
# one process segfaults (verified 2026-12-09). Initialising XGBoost's runtime single-threaded avoids it in either
# import order; the variable is restored once XGBoost is warmed up (see EscalationPredictor._init_xgboost_runtime).
if "xgboost" in sys.modules and "torch" not in sys.modules:
    # XGBoost's OpenMP was loaded first; loading PyTorch now would segfault (verified on macOS arm64).
    raise ImportError("Import ml.escalation.predict (or torch) BEFORE xgboost in this process - "
                      "PyTorch must load its OpenMP runtime first. See ml/escalation/README.md, 'Serving'.")
_PREV_OMP = os.environ.get("OMP_NUM_THREADS")
os.environ["OMP_NUM_THREADS"] = "1"
# Load PyTorch's OpenMP runtime BEFORE XGBoost's: the order "torch first, then XGBoost" is the one verified safe.
import torch  # noqa: E402,F401

torch.zeros(1).add_(1)   # make sure torch's runtime is initialised now, not later

import joblib  # noqa: E402
import numpy as np
import pandas as pd

from ml.escalation.features import (FACTOR_TEXT, History, Message, conversation_features, feature_label,
                                    phrase_is_true)

DEFAULT_DIR = Path(__file__).resolve().parents[2] / "ml/artifacts/escalation"
SENT = ["negative", "neutral", "positive"]


def _ts(v) -> datetime:
    if isinstance(v, datetime):
        return v
    if not isinstance(v, str):
        raise ValueError("each message needs an ISO-8601 'timestamp'")
    return datetime.fromisoformat(v.replace("Z", "+00:00"))


def _flat_from_outputs(o: dict) -> dict:
    """Convert native Model 1-3 outputs into the flat score record used by the features."""
    try:
        s, e, i = o["sentiment"], o["emotion"], o["intent"]
        rec = {f"sent_{c}": float(s["scores"][c]) for c in SENT}
        rec.update({f"emo_{k}": float(v) for k, v in e["all_emotions"].items()})
        rec.update({"intent": i["intent"], "intent_conf": float(i["confidence"])})
        return rec
    except (KeyError, TypeError) as exc:
        raise ValueError("model_outputs must contain sentiment (with 'scores'), emotion (with 'all_emotions') "
                         "and intent (with 'intent' and 'confidence')") from exc


class EscalationPredictor:
    def __init__(self, artifact_dir: str | Path = DEFAULT_DIR, device: str | None = None):
        d = Path(artifact_dir)
        if not (d / "model.joblib").exists():
            raise FileNotFoundError(f"No trained escalation model in {d}. See ml/escalation/README.md.")
        self.cfg = json.loads((d / "config.json").read_text())
        self.features = json.loads((d / "feature_names.json").read_text())
        self.pipeline = joblib.load(d / "model.joblib")
        self.threshold = float(self.cfg["decision_threshold"])
        self.medium = float(self.cfg["medium_threshold"])
        self.medians = self.cfg.get("feature_medians_train", {})
        self.p75 = self.cfg.get("feature_p75_train", {})
        self.device = device
        self._upstream = None
        self._explainer = None
        self._init_xgboost_runtime()

    def _init_xgboost_runtime(self) -> None:
        """Run one prediction + SHAP call now so XGBoost's OpenMP starts single-threaded, then restore the env."""
        model = self.pipeline.named_steps["model"]
        if hasattr(model, "get_booster"):
            model.set_params(n_jobs=1)
        x = pd.DataFrame([[0.0] * len(self.features)], columns=self.features)
        self.pipeline.predict_proba(x)
        self._explain(x)
        if _PREV_OMP is None:
            os.environ.pop("OMP_NUM_THREADS", None)
        else:
            os.environ["OMP_NUM_THREADS"] = _PREV_OMP

    @property
    def upstream(self):
        if self._upstream is None:            # loaded only if some customer message lacks model_outputs
            from ml.escalation.upstream import UpstreamModels
            self._upstream = UpstreamModels(device=self.device)
        return self._upstream

    def _messages(self, conv: dict) -> list[Message]:
        raw = conv.get("messages") if isinstance(conv, dict) else None
        if not raw or not isinstance(raw, list):
            raise ValueError("conversation must have a non-empty 'messages' list")
        msgs, need = [], []
        for k, m in enumerate(raw):
            role = m.get("role")
            if role not in ("customer", "agent"):
                raise ValueError(f"message {k}: role must be 'customer' or 'agent'")
            text = m.get("text")
            if not isinstance(text, str):
                raise ValueError(f"message {k}: 'text' must be a string")
            scores = _flat_from_outputs(m["model_outputs"]) if role == "customer" and m.get("model_outputs") else None
            msgs.append(Message(role, _ts(m.get("timestamp")), text, scores))
            if role == "customer" and scores is None:
                need.append(len(msgs) - 1)
        if not any(m.role == "customer" for m in msgs):
            raise ValueError("conversation has no customer message")
        if any(b.ts < a.ts for a, b in zip(msgs, msgs[1:])):
            raise ValueError("messages must be in chronological order")
        if need:
            for i, s in zip(need, self.upstream.score([msgs[i].text for i in need])):
                msgs[i].scores = s
        return msgs

    def _explain(self, x: pd.DataFrame) -> np.ndarray:
        model = self.pipeline.named_steps["model"]
        if self.cfg["selected_model"] in ("xgboost", "random_forest"):
            if self._explainer is None:
                import shap
                self._explainer = shap.TreeExplainer(model)
            sv = self._explainer.shap_values(x)
            if isinstance(sv, list):
                sv = sv[1]
            sv = np.asarray(sv)
            return sv[0, :, 1] if sv.ndim == 3 else sv[0]
        return (self.pipeline.named_steps["scale"].transform(x) * model.coef_[0])[0]

    def predict(self, conversation: dict, details: bool = False) -> dict:
        msgs = self._messages(conversation)
        h = conversation.get("customer_history") or {}
        feats = conversation_features(msgs, History(int(h.get("previous_conversations", 0)),
                                                    int(h.get("previous_escalations", 0))))
        x = pd.DataFrame([feats])[self.features]
        raw = float(np.clip(self.pipeline.predict_proba(x)[0, 1], 1e-6, 1 - 1e-6))
        c = self.cfg["calibration"]
        p = float(1 / (1 + np.exp(-(c["coef"] * np.log(raw / (1 - raw)) + c["intercept"]))))
        sv = self._explain(x)
        order = np.argsort(-sv)
        factors, seen, detail = [], set(), []
        for j in order:
            if sv[j] <= 0 or len(factors) == 3:
                break
            name = self.features[j]
            phrase = FACTOR_TEXT[name]
            if not phrase_is_true(name, feats[name], self.medians.get(name, 0.0), self.p75.get(name)):
                continue          # SHAP pushed the score up, but the wording would be false for this conversation
            if phrase not in seen:
                seen.add(phrase)
                factors.append(phrase)
                detail.append({"feature": name, "value": round(feats[name], 4), "shap": round(float(sv[j]), 4)})
        out = {"escalation_probability": round(p, 4),
               "escalation_prediction": bool(p >= self.threshold),
               "risk_level": "high" if p >= self.threshold else "medium" if p >= self.medium else "low",
               "threshold": round(self.threshold, 4),
               "top_factors": factors}
        if details:
            out["factor_details"] = detail
            # Full SHAP breakdown (log-odds of the uncalibrated model; positive = pushed risk up). For dashboards.
            top = np.argsort(-np.abs(sv))[:12]
            out["shap"] = {
                "base_value": round(self._base_value(), 4),
                "space": "log-odds before calibration",
                "contributions": [{"feature": self.features[j], "label": feature_label(self.features[j]),
                                   "value": round(float(feats[self.features[j]]), 4), "shap": round(float(sv[j]), 4)}
                                  for j in top]}
        return out

    def _base_value(self) -> float:
        if self._explainer is not None:
            ev = np.ravel(self._explainer.expected_value)
            return float(ev[-1])
        return float(self.pipeline.named_steps["model"].intercept_[0])


def main() -> int:
    ap = argparse.ArgumentParser(description="Predict escalation risk for a conversation JSON.")
    ap.add_argument("file", nargs="?", default="-", help="conversation JSON file, or '-' for stdin")
    ap.add_argument("--details", action="store_true", help="include feature values and SHAP contributions")
    ap.add_argument("--artifacts", default=str(DEFAULT_DIR))
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    try:
        conv = json.load(sys.stdin if a.file == "-" else open(a.file))
        print(json.dumps(EscalationPredictor(a.artifacts, a.device).predict(conv, details=a.details)))
        return 0
    except (ValueError, TypeError, json.JSONDecodeError) as e:
        print(json.dumps({"error": str(e)}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
