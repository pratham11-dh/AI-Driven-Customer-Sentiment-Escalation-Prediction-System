"""Tests for Model 1. Model tests are skipped if the trained artifacts are missing.

Run: ml/.venv/bin/python -m pytest ml/tests -q
"""
import json
import subprocess
import sys
from pathlib import Path

import pytest

from ml.sentiment.text_preprocessing import clean_text, dedup_key

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / "ml/artifacts/sentiment"
HAS_MODEL = (ART / "model").exists() and (ART / "label_encoder.json").exists()


# ---------------------------------------------------------------- preprocessing
@pytest.mark.parametrize("raw,expected", [
    (r"Saturday, January 19", "Saturday, January 19"),
    (r"can’t", "can't"),
    ("see https://t.co/abc now", "see http now"),
    ("@AmazonHelp where is it", "@user where is it"),
    ("sooooo bad", "sooo bad"),
    ("a &amp; b", "a & b"),
    ("  lots   of\n space ", "lots of space"),
    (None, ""),
])
def test_clean_text(raw, expected):
    assert clean_text(raw) == expected


def test_emoji_becomes_words():
    assert "face with tears of joy" in clean_text("ok 😂")


def test_dedup_key_ignores_case_and_punctuation():
    assert dedup_key("Hello, World!!") == dedup_key("hello world")


def test_processed_splits_do_not_overlap():
    import pandas as pd
    d = ROOT / "data/processed/sentiment"
    if not d.exists():
        pytest.skip("processed data missing")
    k = {s: set(pd.read_parquet(d / f"{s}.parquet")["text_raw"].map(dedup_key)) for s in ["train", "validation", "test"]}
    assert not k["train"] & k["test"]
    assert not k["train"] & k["validation"]
    assert not k["validation"] & k["test"]


# ---------------------------------------------------------------- inference
@pytest.fixture(scope="module")
def predictor():
    if not HAS_MODEL:
        pytest.skip("trained model not found")
    from ml.sentiment.predict import SentimentPredictor
    return SentimentPredictor(ART)


def test_output_schema(predictor):
    r = predictor.predict("My order arrived broken and nobody answers my emails.")
    assert set(r) == {"sentiment", "confidence"}
    assert r["sentiment"] in {"positive", "negative", "neutral"}
    assert 0.0 <= r["confidence"] <= 1.0


def test_scores_sum_to_one(predictor):
    r = predictor.predict("Where is my package?", return_scores=True)
    assert abs(sum(r["scores"].values()) - 1) < 1e-3
    assert r["confidence"] == max(r["scores"].values())


def test_batch_matches_single(predictor):
    texts = ["Thank you so much, the agent was brilliant!", "I want a refund now, this is a scam.",
             "What are your opening hours on Sunday?"]
    batch = predictor.predict_batch(texts)
    for t, b in zip(texts, batch):
        s = predictor.predict(t)
        assert s["sentiment"] == b["sentiment"]
        assert abs(s["confidence"] - b["confidence"]) < 1e-3


def test_deterministic(predictor):
    t = "The app keeps crashing when I log in."
    assert predictor.predict(t) == predictor.predict(t)


def test_empty_input_rejected(predictor):
    with pytest.raises(ValueError):
        predictor.predict("   ")


def test_non_string_rejected(predictor):
    with pytest.raises(TypeError):
        predictor.predict(None)


def test_very_long_input_is_truncated_not_crashing(predictor):
    r = predictor.predict("terrible service " * 2000)
    assert r["sentiment"] in {"positive", "negative", "neutral"}


def test_emoji_and_unicode_input(predictor):
    r = predictor.predict("Still waiting for my refund 😡😡 – día 10…")
    assert r["sentiment"] in {"positive", "negative", "neutral"}


# Clear-cut behavioural checks. These are sanity tests on obvious cases, NOT an
# evaluation of support-domain accuracy (there is no labelled support data yet).
@pytest.mark.parametrize("text,label", [
    ("This is the worst customer service I have ever experienced. I am furious.", "negative"),
    ("I've been charged twice and still no refund after three weeks. Absolutely unacceptable.", "negative"),
    ("Thank you so much! The agent solved my problem in two minutes, great service.", "positive"),
    ("Love the new update, everything works perfectly now. Thanks team!", "positive"),
])
def test_clear_cases(predictor, label, text):
    assert predictor.predict(text)["sentiment"] == label


def test_cli_returns_json():
    if not HAS_MODEL:
        pytest.skip("trained model not found")
    out = subprocess.run([sys.executable, "-m", "ml.sentiment.predict", "My package never arrived and I'm very upset"],
                         cwd=ROOT, capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, out.stderr
    r = json.loads(out.stdout.strip().splitlines()[-1])
    assert set(r) == {"sentiment", "confidence"}


def test_cli_empty_message_exit_code():
    if not HAS_MODEL:
        pytest.skip("trained model not found")
    out = subprocess.run([sys.executable, "-m", "ml.sentiment.predict", "   "], cwd=ROOT,
                         capture_output=True, text=True, timeout=300)
    assert out.returncode == 2
    assert "error" in json.loads(out.stderr.strip().splitlines()[-1])
