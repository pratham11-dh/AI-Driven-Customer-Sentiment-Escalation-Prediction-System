"""Tests for Model 3 (intent). Model tests skip if artifacts are missing.

Run: ml/.venv/bin/python -m pytest ml/tests/test_intent.py -q
"""
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from ml.intent import labels as L
from ml.intent.prepare_data import fill_placeholders, skeleton
from ml.sentiment.text_preprocessing import dedup_key

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / "ml/artifacts/intent"
HAS_MODEL = (ART / "model").exists() and (ART / "label_encoder.json").exists()


def test_twelve_intents_and_all_mapped_targets_valid():
    assert len(L.INTENTS) == 12 and len(set(L.INTENTS)) == 12
    for m in [L.BITEXT_CS, L.BITEXT_ECOM, L.BITEXT_MEDIA, L.BANKING77, L.CLINC_TO_TARGET]:
        assert set(m.values()) <= set(L.INTENTS)


def test_placeholders_filled():
    assert "{{" not in fill_placeholders("cancel order {{Order Number}} for {{Person Name}}")
    assert fill_placeholders("{{Unknown Slot}}") == "unknown slot"


def test_skeleton_ignores_politeness_and_profanity():
    assert skeleton("could you please help me cancel my order") == skeleton("I need to fucking cancel order")


def test_processed_splits_no_overlap_every_class_present():
    d = ROOT / "data/processed/intent"
    if not d.exists():
        pytest.skip("processed data missing")
    dfs = {s: pd.read_parquet(d / f"{s}.parquet") for s in ["train", "validation", "test"]}
    k = {s: set(df["text"].map(dedup_key)) for s, df in dfs.items()}
    assert not k["train"] & k["validation"] and not k["train"] & k["test"] and not k["validation"] & k["test"]
    for df in dfs.values():
        assert set(df["target"]) == set(L.INTENTS)


@pytest.fixture(scope="module")
def predictor():
    if not HAS_MODEL:
        pytest.skip("trained model not found")
    from ml.intent.predict import IntentPredictor
    return IntentPredictor(ART)


def test_output_schema_all_12(predictor):
    r = predictor.predict("I want a refund for order 5521, the product never worked.")
    assert set(r) == {"intent", "confidence", "all_intents"}
    assert list(r["all_intents"]) == L.INTENTS
    assert abs(sum(r["all_intents"].values()) - 1) < 1e-2
    assert r["confidence"] == max(r["all_intents"].values()) == r["all_intents"][r["intent"]]


def test_batch_matches_single(predictor):
    texts = ["where is my package", "cancel my order please", "I can't log in to my account"]
    for t, b in zip(texts, predictor.predict_batch(texts)):
        assert predictor.predict(t)["intent"] == b["intent"]


def test_bad_input(predictor):
    with pytest.raises(ValueError):
        predictor.predict("")
    with pytest.raises(TypeError):
        predictor.predict(123)


def test_long_and_unicode(predictor):
    assert predictor.predict("refund " * 3000)["intent"] in L.INTENTS
    assert predictor.predict("Où est ma commande?? 😡 order #123")["intent"] in L.INTENTS


# Clear-cut sanity checks written for this test (not from any dataset). Not an accuracy evaluation.
@pytest.mark.parametrize("text,intent", [
    ("Can I get a refund for my order?", "refund_request"),
    ("Please cancel the order I placed this morning", "order_cancellation"),
    ("Where is my parcel? The tracking hasn't updated in days", "order_tracking"),
    ("My card payment keeps getting declined at checkout", "payment_issue"),
    ("The app crashes every time I open it on my phone", "technical_support"),
    ("I forgot my password and can't log in", "account_access"),
    ("I want to cancel my monthly subscription plan", "subscription_issue"),
    ("I'd like to return these shoes, they don't fit", "return_replacement"),
    ("What's the weather like in Paris tomorrow?", "other"),
])
def test_clear_cases(predictor, text, intent):
    assert predictor.predict(text)["intent"] == intent


# Known limitation, kept visible on purpose: messages mixing payment and refund cues ("charged" + "money back")
# are classified as payment_issue (RoBERTa: 0.86 payment_issue vs 0.14 refund_request). Documented in the README.
@pytest.mark.xfail(strict=True, reason="mixed payment+refund cues -> payment_issue (known limitation)")
def test_known_limitation_mixed_payment_refund(predictor):
    assert predictor.predict("I was charged but the item was faulty, I want my money back")["intent"] == "refund_request"


def test_cli_json():
    if not HAS_MODEL:
        pytest.skip("trained model not found")
    o = subprocess.run([sys.executable, "-m", "ml.intent.predict", "my order arrived damaged"], cwd=ROOT,
                       capture_output=True, text=True, timeout=300)
    assert o.returncode == 0, o.stderr
    assert len(json.loads(o.stdout.strip().splitlines()[-1])["all_intents"]) == 12


@pytest.mark.parametrize("text", ["@AmazonHelp Thankyou", "@Tesco yes", "@AskTarget DMed.",
                                  "@AmazonHelp No worries, it's been solved, thank you!"])
def test_mentions_do_not_force_account_access(predictor, text):
    """Regression (2026-12-09): an unseen '@user' token sent acknowledgements to account_access at ~100%."""
    assert predictor.predict(text)["intent"] == "other"


def test_mention_does_not_change_the_topic(predictor):
    assert predictor.predict("@AmazonHelp where is my parcel")["intent"] == predictor.predict("where is my parcel")["intent"]


def test_mention_only_message_is_other_with_zero_confidence(predictor):
    r = predictor.predict("@AmazonHelp")
    assert r["intent"] == "other" and r["confidence"] == 0.0
