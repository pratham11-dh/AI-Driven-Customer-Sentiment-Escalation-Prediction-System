"""Emotion label space for Model 2 and the GoEmotions -> Convo Intel mapping."""
from __future__ import annotations

EMOTIONS = ["anger", "frustration", "sadness", "happiness", "fear", "confusion", "neutral"]

GO_LABELS = ["admiration", "amusement", "anger", "annoyance", "approval", "caring", "confusion", "curiosity",
             "desire", "disappointment", "disapproval", "disgust", "embarrassment", "excitement", "fear",
             "gratitude", "grief", "joy", "love", "nervousness", "optimism", "pride", "realization", "relief",
             "remorse", "sadness", "surprise", "neutral"]

# GoEmotions has no "frustration" label: annoyance / disappointment / disapproval are
# used as its proxy. This is a modelling decision, documented as a limitation.
MAPPING = {
    "anger": ["anger", "disgust"],
    "frustration": ["annoyance", "disappointment", "disapproval"],
    "sadness": ["sadness", "grief", "remorse"],
    "happiness": ["joy", "amusement", "excitement", "gratitude", "relief", "optimism", "admiration", "love", "pride"],
    "fear": ["fear", "nervousness"],
    "confusion": ["confusion"],
    "neutral": ["neutral"],
}
# Not mapped: approval, caring, curiosity, desire, embarrassment, realization, surprise.
# They have no clear equivalent among the 7 targets (e.g. curiosity is a question, not
# confusion; surprise can be positive or negative). An example keeps only its mapped
# labels; an example with no mapped label is removed (not relabelled as neutral).
DROPPED = sorted(set(GO_LABELS) - {g for v in MAPPING.values() for g in v})

GO_TO_TARGET = {g: t for t, gs in MAPPING.items() for g in gs}


def map_labels(go_ids) -> list[int]:
    """GoEmotions label ids -> sorted list of target ids (may be empty)."""
    out = {EMOTIONS.index(GO_TO_TARGET[GO_LABELS[i]]) for i in go_ids if GO_LABELS[i] in GO_TO_TARGET}
    return sorted(out)
