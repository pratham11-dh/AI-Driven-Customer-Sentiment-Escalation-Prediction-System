"""Tests for Model 2 (emotion). Model tests skip if artifacts are missing.

Run: ml/.venv/bin/python -m pytest ml/tests/test_emotion.py -q
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ml.emotion.labels import DROPPED, EMOTIONS, GO_LABELS, MAPPING, map_labels
from ml.emotion.metrics import binarize, tune_thresholds
from ml.sentiment.text_preprocessing import dedup_key

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / "ml/artifacts/emotion"
HAS_MODEL = (ART / "model").exists() and (ART / "inference_config.json").exists()


# ---------------------------------------------------------------- labels & data
def test_mapping_covers_each_goemotion_once():
    mapped = [g for gs in MAPPING.values() for g in gs]
    assert len(mapped) == len(set(mapped))
    assert set(mapped) | set(DROPPED) == set(GO_LABELS)
    assert list(MAPPING) == EMOTIONS


def test_map_labels():
    gi = GO_LABELS.index
    assert map_labels([gi("annoyance"), gi("anger")]) == [EMOTIONS.index("anger"), EMOTIONS.index("frustration")]
    assert map_labels([gi("gratitude")]) == [EMOTIONS.index("happiness")]
    assert map_labels([gi("curiosity")]) == []          # unmapped -> example removed


def test_binarize_always_returns_one_label():
    p = np.array([[0.1] * 7, [0.9] + [0.1] * 6])
    out = binarize(p, np.full(7, 0.5))
    assert (out.sum(1) >= 1).all()


def test_tune_thresholds_shape():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, (200, 7)); p = rng.random((200, 7))
    th = tune_thresholds(y, p)
    assert th.shape == (7,) and ((th > 0) & (th < 1)).all()


def test_processed_splits_no_overlap_and_valid_labels():
    d = ROOT / "data/processed/emotion"
    if not d.exists():
        pytest.skip("processed data missing")
    dfs = {s: pd.read_parquet(d / f"{s}.parquet") for s in ["train", "validation", "test"]}
    k = {s: set(df["text_raw"].map(dedup_key)) for s, df in dfs.items()}
    assert not k["train"] & k["validation"] and not k["train"] & k["test"] and not k["validation"] & k["test"]
    for df in dfs.values():
        assert (df[EMOTIONS].sum(1) >= 1).all()
        assert df["text"].str.len().min() > 0


# ---------------------------------------------------------------- inference
@pytest.fixture(scope="module")
def predictor():
    if not HAS_MODEL:
        pytest.skip("trained model not found")
    from ml.emotion.predict import EmotionPredictor
    return EmotionPredictor(ART)


def test_output_schema(predictor):
    r = predictor.predict("I've contacted you four times and nobody has fixed my account.")
    assert set(r) == {"emotion", "confidence", "all_emotions"}
    assert r["emotion"] in EMOTIONS
    assert list(r["all_emotions"]) == EMOTIONS
    assert all(0 <= v <= 1 for v in r["all_emotions"].values())
    assert r["confidence"] == r["all_emotions"][r["emotion"]]


def test_detected_option(predictor):
    r = predictor.predict("Thank you so much, this is great!", return_detected=True)
    assert set(r["detected_emotions"]) <= set(EMOTIONS) and r["detected_emotions"]


def test_batch_matches_single(predictor):
    texts = ["Why was I charged twice? I don't understand this bill.", "Thanks a lot, you saved my day!",
             "I'm scared my card details were stolen."]
    for t, b in zip(texts, predictor.predict_batch(texts)):
        s = predictor.predict(t)
        assert s["emotion"] == b["emotion"] and abs(s["confidence"] - b["confidence"]) < 1e-3


def test_deterministic(predictor):
    t = "My order is late again."
    assert predictor.predict(t) == predictor.predict(t)


def test_bad_input(predictor):
    with pytest.raises(ValueError):
        predictor.predict("  ")
    with pytest.raises(TypeError):
        predictor.predict(None)


def test_long_and_unicode_input(predictor):
    assert predictor.predict("awful " * 3000)["emotion"] in EMOTIONS
    assert predictor.predict("Still no refund 😡😡 – día 10…")["emotion"] in EMOTIONS


# Clear-cut sanity checks on obvious messages (NOT a support-domain accuracy evaluation).
@pytest.mark.parametrize("text,emotion", [
    ("Thank you so much, the agent was wonderful and fixed everything!", "happiness"),
    ("I'm really scared someone has hacked my account and stolen my money.", "fear"),
    ("I don't understand, what does this error code mean? I'm confused.", "confusion"),
    ("What time does the store open tomorrow?", "neutral"),
])
def test_clear_cases(predictor, text, emotion):
    assert predictor.predict(text)["emotion"] == emotion


def test_cli_json():
    if not HAS_MODEL:
        pytest.skip("trained model not found")
    out = subprocess.run([sys.executable, "-m", "ml.emotion.predict", "This is the third time my delivery failed!"],
                         cwd=ROOT, capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, out.stderr
    r = json.loads(out.stdout.strip().splitlines()[-1])
    assert set(r) == {"emotion", "confidence", "all_emotions"}
