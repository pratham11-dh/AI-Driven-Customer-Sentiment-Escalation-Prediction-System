"""Offline checks of the conversation manager with the real models.

1. Topic accuracy on Model 3's held-out TEST split (6,737 labelled messages the rules were not written against):
   Model 3 alone vs. the bot's choice (situation rules first, then Model 3). Reported overall, on the human-written
   subset (BANKING77 + CLINC150) and on the Bitext template subset, plus how often a rule fired and how precise it was.
2. The 50 coaching scenario openings through Models 1-3 + the conversation manager, printed for reading. These were
   written by the same developer as the rules, so they are a demo, not a measurement.

    ml/.venv/bin/python -m backend.evaluate_bot
Writes ml/reports/bot/topic_eval.json and ml/reports/bot/scenario_replies.md.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import torch  # noqa: F401  (PyTorch before XGBoost, see ml/escalation/predict.py)
from sklearn.metrics import accuracy_score, f1_score

from backend.app.dialogue import choose, decide, default_replies, render
from ml.emotion.predict import EmotionPredictor
from ml.intent.predict import IntentPredictor
from ml.sentiment.predict import SentimentPredictor

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "ml/reports/bot"


def bot_topic(text: str, model_intent: str, conf: float) -> tuple[str, bool, bool]:
    """(topic the bot acts on, a rule fired, a rule changed Model 3's topic) - same logic as dialogue.decide()."""
    s, topic = choose(text, model_intent, conf)
    topic = topic or model_intent
    return topic, s is not None, topic != model_intent


def predict(intent: IntentPredictor, split: str) -> pd.DataFrame:
    d = pd.read_parquet(ROOT / f"data/processed/intent/{split}.parquet")
    preds = []
    for i in range(0, len(d), 128):
        preds += intent.predict_batch(d.text_raw.iloc[i:i + 128].tolist())
    d["model"] = [r["intent"] for r in preds]
    d["conf"] = [r["confidence"] for r in preds]
    return d


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    intent = IntentPredictor(device=dev)
    te = predict(intent, "test")
    te[["bot", "rule_fired", "overrode"]] = [bot_topic(t, m, c) for t, m, c in zip(te.text_raw, te.model, te.conf)]
    te["human_written"] = te.source.isin(["banking77", "clinc150"])

    def block(d: pd.DataFrame) -> dict:
        fired = d[d.rule_fired]
        over = d[d.overrode]
        return {"n": int(len(d)),
                "model3_accuracy": round(accuracy_score(d.target, d.model), 4),
                "model3_macro_f1": round(f1_score(d.target, d.model, average="macro"), 4),
                "bot_accuracy": round(accuracy_score(d.target, d.bot), 4),
                "bot_macro_f1": round(f1_score(d.target, d.bot, average="macro"), 4),
                "rule_fired_share": round(len(fired) / len(d), 4),
                "rule_precision": round(float((fired.bot == fired.target).mean()), 4) if len(fired) else None,
                "overrode_model3": int(len(over)),
                "overrides_correct": int((over.bot == over.target).sum()),
                "overrides_that_broke_a_correct_model3": int((over.model == over.target).sum()),
                "model3_accuracy_where_rule_fired": round(float((fired.model == fired.target).mean()), 4)
                if len(fired) else None}

    res = {"all": block(te), "human_written": block(te[te.human_written]), "bitext": block(te[~te.human_written])}
    wrong = te[te.overrode & (te.bot != te.target)]
    res["override_errors"] = [{"text": t[:120], "gold": g, "model3": m, "conf": round(c, 3), "bot": b}
                              for t, g, m, c, b in zip(wrong.text_raw, wrong.target, wrong.model, wrong.conf, wrong.bot)][:40]
    (OUT / "topic_eval.json").write_text(json.dumps(res, indent=2))
    print(json.dumps({k: res[k] for k in ("all", "human_written", "bitext")}, indent=2))
    print("override errors:", len(wrong))

    # scenario openings, first reply only
    sent, emo = SentimentPredictor(device=dev), EmotionPredictor(device=dev)
    sc = json.loads((ROOT / "backend/coaching/scenarios.json").read_text())
    lines = ["# First replies to the 50 scenario openings (real Models 1-3, risk not applied)\n"]
    for x in sc:
        t = x["opening"]
        a = {"intent": (ir := intent.predict(t))["intent"], "intent_confidence": ir["confidence"],
             "sentiment": sent.predict(t)["sentiment"], "detected_emotions": emo.predict(t, return_detected=True)["detected_emotions"]}
        d = decide(t, a, "low", [], intent_scores=ir["all_intents"])
        reply = render(default_replies()[d.key], d.slots, d.prefix)
        lines.append(f"**{x['id']} {x['title']}** ({x['mood']}; should hand over: {x['should_hand_over']})  \n"
                     f"Customer: {t}  \nModel 3: {a['intent']} {a['intent_confidence']:.2f} · {a['sentiment']} · "
                     f"{', '.join(a['detected_emotions'])}  \nBot [{d.key}]{' → HAND-OVER: ' + d.handoff if d.handoff else ''}: "
                     f"{reply}\n")
    (OUT / "scenario_replies.md").write_text("\n".join(lines))
    print("wrote", OUT / "scenario_replies.md")


if __name__ == "__main__":
    main()
