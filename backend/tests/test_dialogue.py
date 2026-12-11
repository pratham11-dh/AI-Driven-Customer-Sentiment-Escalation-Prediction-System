"""Conversation manager (dialogue.py): situation rules, memory across turns, offers, tone, clarifying questions.
Pure unit tests: analyses are written by hand, no models are loaded."""
from __future__ import annotations

import re

import pytest

from backend.app.dialogue import (ASK_ORDER, EMPATHY, OFFER_KEYS, REPEAT_NOTE, Turn, decide, default_replies, detect,
                                  render)

CALM = {"sentiment": "neutral", "detected_emotions": ["neutral"]}
ANGRY = {"sentiment": "negative", "detected_emotions": ["anger", "frustration"]}


def an(intent="other", conf=0.3, mood=CALM):
    return {"intent": intent, "intent_confidence": conf, **mood}


class Chat:
    """Plays a conversation through decide() the way the pipeline does."""

    def __init__(self, name=None):
        self.turns: list[Turn] = []
        self.name = name

    def say(self, text, analysis=None, risk="low", **kw):
        d = decide(text, analysis or an(), risk, list(self.turns), first_name=self.name, **kw)
        out = render(default_replies()[d.key], d.slots, d.prefix)
        self.turns += [Turn("customer", text), Turn("bot", out, d.key)]
        return d, out


def test_every_reply_renders_without_leftover_slots():
    slots = {"order_ref": "order LF-1", "order_ref_or_this": "order LF-1", "ask_order": ASK_ORDER, "team": "x team",
             "first_name_comma": " A,", "option_a": "a", "option_b": "b"}
    for key, text in default_replies().items():
        assert not re.search(r"\{\w+\}", render(text, slots)), key


def test_rule_overrides_wrong_model_topic_and_remembers_the_order():
    c = Chat()
    d, out = c.say("It says delivered but I never got anything. I was home all day.", an("payment_issue", 0.77))
    assert d.key == "delivery.not_received:0" and d.topic == "delivery_issue" and ASK_ORDER in out
    d, out = c.say("it's LF-20644", an("account_access", 0.4))
    assert d.key == "delivery.not_received:1" and "order LF-20644" in out and d.key in OFFER_KEYS
    d, out = c.say("yes please")
    assert d.key == "handoff_accepted:0" and d.handoff and "order LF-20644" in out and "delivery team" in out


def test_declined_offer_then_goodbye():
    c = Chat()
    c.say("my discount code says it's invalid")
    c.say("still not working", an("technical_support"))
    d, _ = c.say("no thanks")
    assert d.key == "declined:0" and not d.handoff
    d, _ = c.say("no that's all")
    assert d.key == "goodbye:0"


def test_order_given_up_front_is_not_asked_again():
    d, out = Chat().say("Tracking for LF-19803 hasn't moved in a week", an("order_tracking"))
    assert d.key == "tracking.stuck:0" and ASK_ORDER not in out


def test_unclear_follow_up_stays_on_the_topic_then_hands_over():
    c = Chat()
    assert c.say("When will I get my refund?", an("refund_request", 0.95))[0].key == "refund_request.general:0"
    assert c.say("it's been 9 days!!", an("account_access", 0.37))[0].key == "refund_request.general:1"
    d, _ = c.say("still nothing", an("other", 0.3))
    assert d.key == "handoff_repeat:0" and d.handoff


@pytest.mark.parametrize("text,reason", [
    ("Your heater sparked and nearly caught fire", "safety"),
    ("There's a £120 charge I don't recognise, have I been hacked?", "recognise"),
    ("The replacement blender is broken too", "faulty"),
    ("I cancelled Plus and you charged me again", "Plus"),
    ("My account is locked and the sale ends tonight", "locked")])
def test_urgent_situations_hand_over_at_once(text, reason):
    d, _ = Chat().say(text)
    assert d.handoff and reason.lower() in d.handoff.lower()


def test_explicit_request_and_high_risk_hand_over():
    assert Chat().say("I want to speak to a manager")[0].key == "handoff_request:0"
    assert Chat().say("where is my parcel", an("order_tracking"), risk="high")[0].key == "handoff_risk:0"


def test_repeated_problem_reported_angrily_goes_straight_to_a_person():
    d, out = Chat().say("This is the THIRD time your driver says I wasn't home!", an("delivery_issue", mood=ANGRY))
    assert d.key == "handoff_repeat_reported:0" and "delivery team" in out


def test_empathy_once_and_only_when_upset():
    c = Chat()
    _, out = c.say("how do I get into my account", an("account_access", mood=ANGRY))
    assert out.startswith(EMPATHY["angry"])
    _, out2 = c.say("I want to change my email address", an("account_access", mood=ANGRY))
    assert not out2.startswith(EMPATHY["angry"])
    _, calm = Chat().say("how do I get into my account", an("account_access"))
    assert not calm.startswith(EMPATHY["angry"])


def test_repeat_note_when_customer_says_again():
    _, out = Chat().say("Can I change the delivery address again?", an("delivery_issue"))
    assert out.startswith(REPEAT_NOTE)


def test_clarifying_question_then_hand_over():
    c = Chat()
    scores = {"refund_request": 0.4, "payment_issue": 0.35, "other": 0.25}
    d, out = c.say("about the money thing", an("refund_request", 0.4), intent_scores=scores)
    assert d.key == "refund_request.general:0" or d.key == "clarify:0"     # "money" is not a topic word
    c2 = Chat()
    d, out = c2.say("hmm the thing from before", an("other", 0.4), intent_scores=scores)
    assert d.key == "clarify:0" and "a refund" in out and "a payment" in out
    d, _ = c2.say("blah", an("other", 0.3))
    assert d.key == "handoff_not_understood:0"


def test_small_talk():
    c = Chat("Asha")
    assert c.say("hi")[0].key == "hello_back:0"
    assert c.say("Thanks, that sorted it!")[0].key == "thanks:0"
    assert c.say("no, that's all")[0].key == "goodbye:0"
    assert render(default_replies()["greeting:0"], {"first_name_comma": " Asha,"}).startswith("Hi Asha, ")


def test_tutor_topic_correction_limits_the_rules():
    assert detect("I haven't received my refund").key == "refund.overdue"
    assert detect("It says delivered but I never got anything", topic="refund_request") is None
    d, _ = Chat().say("my money for the slippers has not come back", an("order_tracking"), forced_topic="refund_request")
    assert d.key == "refund_request.general:0" and d.topic == "refund_request"


@pytest.mark.parametrize("text,key", [
    ("I haven't received my refund yet", "refund.overdue"),
    ("I never got the reset email", "account.reset_email_missing"),
    ("My discount code doesn't work", "tech.discount_code"),
    ("I cancelled my order but I've still been charged", "cancel.charged"),
    ("I cancelled this and you delivered it anyway", "cancel.delivered_anyway"),
    ("I ordered the wrong thing", "cancel.how"),
    ("I got the wrong colour", "delivery.wrong_item"),
    ("How do I cancel Larkfield Plus?", "subscription.cancel"),
    ("Do you deliver to Ireland?", "general.abroad"),
])
def test_rule_priorities(text, key):
    assert detect(text).key == key


def test_short_new_topic_is_not_swallowed_by_the_current_one():
    c = Chat()
    c.say("Which courier is delivering my towels?", an("order_tracking"))
    d, _ = c.say("I want a refund", an("refund_request", 0.95))
    assert d.key == "refund_request.general:0"


def test_confident_model3_is_trusted_over_rules():
    # Model 3 sure it's the account: the address rule must not turn it into a delivery question
    d, _ = Chat().say("What do I need to do to change the address on my account?", an("account_access", 0.99))
    assert d.topic == "account_access" and d.key == "account_access.general:0"
    # catch-all classes ("other", "general_inquiry") may be refined by a store rule: Model 3 is often confidently
    # "other" on everyday complaint wording (measured cost on its test split: backend/evaluate_bot.py)
    d, _ = Chat().say("My toaster broke after one week. Not impressed.", an("other", 0.99))
    assert d.key == "product.faulty:0"
    d, _ = Chat().say("what's the weather like tomorrow", an("other", 0.99))
    assert d.key in ("not_understood:0", "clarify:0")
    # but safety always wins
    d, _ = Chat().say("the lamp sparked when I plugged it in", an("other", 0.99))
    assert d.handoff


@pytest.mark.parametrize("text,order", [("it's LF-20644", "LF-20644"), ("order no is 123456789", "123456789"),
                                        ("Order #55512 please", "55512"), ("123456789", "123456789"),
                                        ("I waited 12 days", None), ("call 07700900123 now", None)])
def test_order_numbers(text, order):
    from backend.app.dialogue import find_order
    assert find_order(text) == order


def test_bare_order_number_continues_the_current_issue():
    c = Chat()
    c.say("My toaster broke after one week. Not impressed.", an("other", 0.99))
    d, out = c.say("LF-20333", an("payment_issue", 0.98))          # Model 3 guesses a topic for a bare number
    assert d.key == "product.faulty:1" and "order LF-20333" in out
    d, _ = Chat().say("LF-20333", an("payment_issue", 0.98))
    assert d.key == "order_noted:0"


def test_suggested_replies_lead_somewhere_sensible():
    from backend.app.case_info import suggestions
    c = Chat()
    d, _ = c.say("It says delivered but I never got anything.", an("delivery_issue", 0.95))
    assert "I don't have the order number" in suggestions(d.key, "bot", True)
    d, out = c.say("I don't have the order number")
    assert d.key == "no_order:0" and "delivery team" in out and d.key in OFFER_KEYS
    assert suggestions(d.key, "bot", True) == ["Yes, please", "No thanks"]
    d, _ = c.say("No thanks")
    assert d.key == "declined:0"
    d, _ = c.say("I have another question")
    assert d.key == "another:0"
    d, _ = Chat().say("That didn't help", an("other", 0.3))
    assert d.key in ("not_understood:0", "clarify:0")
    c = Chat()
    c.say("my discount code says it's invalid")
    d, _ = c.say("That didn't help", an("other", 0.4))
    assert d.key.startswith("tech.discount_code:")
    d, _ = c.say("Thanks, that's sorted it")
    assert d.key == "thanks:0"
    assert suggestions("handoff_request:0", "waiting", True) == []


def test_marked_delivered_wins_over_a_confident_wrong_topic():
    d, _ = Chat().say("It says delivered but I never got anything. I paid £49.99 for it.", an("payment_issue", 0.99))
    assert d.key == "delivery.not_received:0"
