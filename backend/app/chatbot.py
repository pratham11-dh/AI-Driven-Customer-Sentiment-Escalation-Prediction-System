"""Hand-over rules for the support bot. The conversation itself is handled by dialogue.py (offline, no LLM).

Explicit requests use the same rules as the Model 4 weak labels (ml/escalation/labels.py), plus a "real person"
rule. The other hand-over triggers (high risk, urgent situations, not understood twice, still unsorted after a
follow-up, customer accepts an offer) are in dialogue.decide().
"""
from __future__ import annotations

import re

from ml.escalation.labels import match_rules

HANDOFF = {
    "request": "Of course. I'm passing you to a member of our support team now. They'll see everything above, "
               "so you won't need to repeat yourself.",
    "risk": "I'm bringing in a member of our support team to help with this directly. They'll see this conversation.",
    "not_understood": "I'm not getting this right, sorry. I'm passing you to a member of our support team.",
    "repeat": "This still isn't sorted, so I'm passing you to a member of our support team.",
}


def escalation_request(text: str) -> str | None:
    """'request' if the customer asks for a person/manager or mentions escalating or a formal complaint."""
    rules = match_rules(text, "customer")
    if rules:
        return rules[0]
    if re.search(r"\b(?:human|real person|an agent|a person|representative|someone real)\b", text, re.I) and \
            re.search(r"\b(?:speak|talk|chat|want|need|get|connect|give)\b", text, re.I):
        return "C2_human_request"
    return None
