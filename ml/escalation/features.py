"""Conversation-level features for escalation prediction: ONE implementation for training and serving.

A feature row describes a conversation *as of its latest customer message* (the prediction point). Only
messages at or before that point are used, so nothing from the future (agent replies that came later, the
label trigger, the conversation outcome) can leak in.

Deliberately excluded:
  - keyword features that echo the weak-label rules ("manager", "escalate", "lawyer", ...)
  - the company / brand (it mostly encodes how each brand words its replies, which would not transfer
    to a single-store deployment)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

import numpy as np

from ml.emotion.labels import EMOTIONS
from ml.intent.labels import INTENTS

NEG_EMOTIONS = ["anger", "frustration", "confusion", "sadness", "fear"]
NON_REPEAT_INTENTS = {"other", "general_inquiry"}


@dataclass
class Message:
    role: str                    # "customer" | "agent"
    ts: datetime
    text: str
    scores: dict | None = None   # customer messages: flat Model 1-3 outputs (see upstream.SCORE_COLUMNS)


@dataclass
class History:
    previous_conversations: int = 0
    previous_escalations: int = 0
    extra: dict = field(default_factory=dict)


def feature_names() -> list[str]:
    names = ["sent_neg_mean", "sent_neg_max", "sent_neg_last", "sent_pos_mean", "neg_msg_count", "neg_msg_share",
             "neg_streak_at_end", "sent_neg_trend"]
    for e in NEG_EMOTIONS:
        names += [f"emo_{e}_mean", f"emo_{e}_max"]
    names += ["emo_anger_last", "emo_frustration_last", "emo_confusion_last", "emo_happiness_mean"]
    names += [f"first_intent_{i}" for i in INTENTS]
    names += ["intent_conf_mean", "intent_conf_last", "n_distinct_intents", "intent_changed", "repeated_intent_msgs"]
    names += ["n_customer_msgs", "n_agent_msgs", "customer_chars_mean", "customer_chars_max", "caps_ratio_max",
              "exclaim_count", "question_msgs", "neg_msgs_after_agent_reply", "pending_customer_msgs",
              "unanswered_questions", "customer_msgs_per_hour"]
    names += ["minutes_since_start", "has_agent_reply", "minutes_since_last_agent", "first_response_min",
              "max_agent_delay_min", "mean_agent_delay_min", "customer_msgs_last_60min"]
    names += ["previous_conversations", "previous_escalations"]
    return names


def _caps_ratio(t: str) -> float:
    letters = [c for c in t if c.isalpha()]
    return sum(c.isupper() for c in letters) / len(letters) if len(letters) >= 8 else 0.0


def conversation_features(messages: list[Message], history: History | None = None) -> dict[str, float]:
    """Features as of the LAST customer message in `messages` (later messages are ignored)."""
    history = history or History()
    last_c = max((i for i, m in enumerate(messages) if m.role == "customer"), default=None)
    if last_c is None:
        raise ValueError("conversation has no customer message")
    msgs = messages[:last_c + 1]
    cust = [m for m in msgs if m.role == "customer"]
    if any(m.scores is None for m in cust):
        raise ValueError("every customer message needs Model 1-3 scores")
    now = cust[-1].ts
    f: dict[str, float] = {}

    neg = np.array([m.scores["sent_negative"] for m in cust])
    pos = np.array([m.scores["sent_positive"] for m in cust])
    neu = np.array([m.scores["sent_neutral"] for m in cust])
    is_neg = (neg >= pos) & (neg >= neu)
    f["sent_neg_mean"], f["sent_neg_max"], f["sent_neg_last"] = neg.mean(), neg.max(), neg[-1]
    f["sent_pos_mean"] = pos.mean()
    f["neg_msg_count"], f["neg_msg_share"] = float(is_neg.sum()), float(is_neg.mean())
    streak = 0
    for v in is_neg[::-1]:
        if not v:
            break
        streak += 1
    f["neg_streak_at_end"] = float(streak)
    f["sent_neg_trend"] = float(neg[-1] - neg[0])

    for e in NEG_EMOTIONS:
        v = np.array([m.scores[f"emo_{e}"] for m in cust])
        f[f"emo_{e}_mean"], f[f"emo_{e}_max"] = v.mean(), v.max()
    for e in ["anger", "frustration", "confusion"]:
        f[f"emo_{e}_last"] = cust[-1].scores[f"emo_{e}"]
    f["emo_happiness_mean"] = float(np.mean([m.scores["emo_happiness"] for m in cust]))

    intents = [m.scores["intent"] for m in cust]
    for i in INTENTS:
        f[f"first_intent_{i}"] = float(intents[0] == i)
    conf = np.array([m.scores["intent_conf"] for m in cust])
    f["intent_conf_mean"], f["intent_conf_last"] = conf.mean(), conf[-1]
    f["n_distinct_intents"] = float(len(set(intents)))
    f["intent_changed"] = float(intents[-1] != intents[0])
    seen, rep = set(), 0
    for it in intents:
        if it in seen and it not in NON_REPEAT_INTENTS:
            rep += 1
        seen.add(it)
    f["repeated_intent_msgs"] = float(rep)

    agent_idx = [i for i, m in enumerate(msgs) if m.role == "agent"]
    lens = [len(m.text or "") for m in cust]
    f["n_customer_msgs"], f["n_agent_msgs"] = float(len(cust)), float(len(agent_idx))
    f["customer_chars_mean"], f["customer_chars_max"] = float(np.mean(lens)), float(max(lens))
    f["caps_ratio_max"] = max(_caps_ratio(m.text or "") for m in cust)
    f["exclaim_count"] = float(sum((m.text or "").count("!") for m in cust))
    f["question_msgs"] = float(sum("?" in (m.text or "") for m in cust))
    first_agent = agent_idx[0] if agent_idx else None
    f["neg_msgs_after_agent_reply"] = float(sum(
        1 for i, m in enumerate(msgs) if m.role == "customer" and first_agent is not None and i > first_agent
        and m.scores["sent_negative"] >= max(m.scores["sent_positive"], m.scores["sent_neutral"])))
    last_agent = agent_idx[-1] if agent_idx else -1
    pending = [m for m in msgs[last_agent + 1:] if m.role == "customer"]
    f["pending_customer_msgs"] = float(len(pending))
    f["unanswered_questions"] = float(sum("?" in (m.text or "") for m in pending))

    start = msgs[0].ts
    minutes = lambda a, b: max((b - a).total_seconds() / 60.0, 0.0)  # noqa: E731
    f["minutes_since_start"] = minutes(start, now)
    f["customer_msgs_per_hour"] = len(cust) / max(f["minutes_since_start"] / 60.0, 1.0)
    f["has_agent_reply"] = float(bool(agent_idx))
    # with no agent reply yet, the customer has been waiting since the conversation started
    f["minutes_since_last_agent"] = minutes(msgs[last_agent].ts, now) if agent_idx else f["minutes_since_start"]
    delays = []
    for i in agent_idx:   # agent delay = agent reply time - the customer message just before it
        prev = next((msgs[j] for j in range(i - 1, -1, -1) if msgs[j].role == "customer"), None)
        if prev is not None:
            delays.append(minutes(prev.ts, msgs[i].ts))
    f["first_response_min"] = delays[0] if delays else f["minutes_since_start"]
    f["max_agent_delay_min"] = max(delays) if delays else f["minutes_since_start"]
    f["mean_agent_delay_min"] = float(np.mean(delays)) if delays else f["minutes_since_start"]
    f["customer_msgs_last_60min"] = float(sum(minutes(m.ts, now) <= 60 for m in cust))
    f["previous_conversations"] = float(history.previous_conversations)
    f["previous_escalations"] = float(history.previous_escalations)

    out = {k: float(f[k]) for k in feature_names()}
    assert len(out) == len(feature_names())
    return out


# Human-readable phrases used for explanations ("top_factors"). They describe what pushed the model's score up;
# they are associations learned from weakly-labelled data, not causes of escalation.
FACTOR_TEXT = {
    "sent_neg_mean": "Mostly negative customer messages", "sent_neg_max": "Strongly negative message",
    "sent_neg_last": "Latest message is negative", "neg_msg_count": "Repeated negative messages",
    "neg_msg_share": "High share of negative messages", "neg_streak_at_end": "Consecutive negative messages",
    "sent_neg_trend": "Sentiment getting worse", "sent_pos_mean": "Little positive sentiment",
    "emo_anger_mean": "High anger probability", "emo_anger_max": "High anger probability",
    "emo_anger_last": "Anger in latest message", "emo_frustration_mean": "High frustration probability",
    "emo_frustration_max": "High frustration probability", "emo_frustration_last": "Frustration in latest message",
    "emo_confusion_mean": "High confusion probability", "emo_confusion_max": "High confusion probability",
    "emo_confusion_last": "Confusion in latest message", "emo_sadness_mean": "Sadness detected",
    "emo_sadness_max": "Sadness detected", "emo_fear_mean": "Worry / fear detected", "emo_fear_max": "Worry / fear detected",
    "emo_happiness_mean": "Little positive emotion", "intent_conf_mean": "Unclear issue type (low intent confidence)",
    "intent_conf_last": "Unclear issue type (low intent confidence)", "n_distinct_intents": "Several different issues raised",
    "intent_changed": "Issue changed during conversation", "repeated_intent_msgs": "Same issue raised repeatedly",
    "n_customer_msgs": "Many customer messages", "n_agent_msgs": "Many agent replies",
    "customer_chars_mean": "Long customer messages", "customer_chars_max": "Long customer messages",
    "caps_ratio_max": "Shouting (capital letters)", "exclaim_count": "Many exclamation marks",
    "question_msgs": "Many questions asked", "neg_msgs_after_agent_reply": "Still negative after agent replied",
    "pending_customer_msgs": "Multiple unresolved queries", "unanswered_questions": "Unanswered questions",
    "customer_msgs_per_hour": "Rapid follow-up messages", "minutes_since_start": "Long-running conversation",
    "has_agent_reply": "No agent reply yet", "minutes_since_last_agent": "Long wait since last agent response",
    "first_response_min": "Slow first response", "max_agent_delay_min": "Long response delays",
    "mean_agent_delay_min": "Long response delays", "customer_msgs_last_60min": "Many messages in the last hour",
    "previous_conversations": "Previous support conversations", "previous_escalations": "Previous escalations",
}
for _i in INTENTS:
    FACTOR_TEXT[f"first_intent_{_i}"] = f"Issue type: {_i.replace('_', ' ')}"
assert set(FACTOR_TEXT) == set(feature_names())

# Which value range each phrase describes, so a factor is only shown when its wording is TRUE for the conversation:
#   "high": value above the training 75th percentile (and > 0); "low": below the training median; "onehot": value == 1
LOW_PHRASED = {"sent_pos_mean", "emo_happiness_mean", "intent_conf_mean", "intent_conf_last", "has_agent_reply"}


def factor_polarity(name: str) -> str:
    if name.startswith("first_intent_"):
        return "onehot"
    return "low" if name in LOW_PHRASED else "high"


def phrase_is_true(name: str, value: float, median: float, p75: float | None = None) -> bool:
    """"High"/"long"/"many" phrases need a value above the training 75th percentile (falls back to the median);
    "little"/"low" phrases need a value below the training median."""
    pol = factor_polarity(name)
    if pol == "onehot":
        return value == 1.0
    if pol == "low":
        return value < median
    return value > (median if p75 is None else max(median, p75)) and value > 0
EMOTION_NAMES = list(EMOTIONS)


# Neutral names for charts that show every contribution, whichever way it pushed (e.g. the SHAP chart).
def feature_label(name: str) -> str:
    emo = {"mean": "Average {}", "max": "Peak {}", "last": "{} in latest message"}
    if name.startswith("first_intent_"):
        return "First topic: " + name[len("first_intent_"):].replace("_", " ")
    if name.startswith("emo_"):
        _, e, agg = name.split("_")
        return emo[agg].format(e).capitalize()
    return {
        "sent_neg_mean": "Average negativity", "sent_neg_max": "Most negative message",
        "sent_neg_last": "Negativity of latest message", "sent_pos_mean": "Average positivity",
        "neg_msg_count": "Negative messages", "neg_msg_share": "Share of negative messages",
        "neg_streak_at_end": "Negative messages in a row", "sent_neg_trend": "Change in negativity since first message",
        "intent_conf_mean": "Topic confidence (average)", "intent_conf_last": "Topic confidence (latest)",
        "n_distinct_intents": "Different topics raised", "intent_changed": "Topic changed",
        "repeated_intent_msgs": "Messages repeating the same issue", "n_customer_msgs": "Customer messages",
        "n_agent_msgs": "Replies from support", "customer_chars_mean": "Average message length",
        "customer_chars_max": "Longest message", "caps_ratio_max": "Most capital letters in a message",
        "exclaim_count": "Exclamation marks", "question_msgs": "Messages with a question",
        "neg_msgs_after_agent_reply": "Negative messages after a reply",
        "pending_customer_msgs": "Customer messages since last reply", "unanswered_questions": "Unanswered questions",
        "customer_msgs_per_hour": "Customer messages per hour", "minutes_since_start": "Conversation length",
        "has_agent_reply": "Support has replied", "minutes_since_last_agent": "Time since last reply",
        "first_response_min": "First response time", "max_agent_delay_min": "Longest wait for a reply",
        "mean_agent_delay_min": "Average wait for a reply", "customer_msgs_last_60min": "Customer messages in last hour",
        "previous_conversations": "Earlier conversations", "previous_escalations": "Earlier escalations",
    }[name]
