"""Weak-supervision rules for the escalation label.

THESE ARE NOT REAL ESCALATION OUTCOMES. TWCS has no escalation field. A conversation is weakly labelled
ESCALATED (1) when a message shows that the case left (or was demanded to leave) front-line support:

  C1  customer explicitly asks for a manager / supervisor / someone senior
  C2  customer explicitly asks for a human / real person
  C3  customer uses the word escalate / escalation
  C4  customer raises a formal complaint, legal or regulatory threat, or chargeback
  A1  agent states the case was escalated / raised / passed to a management, specialist, executive,
      investigation, complaints or customer-relations team

Deliberately NOT escalation (routine in TWCS): "please DM us" (24% of threads), "call us / chat with us",
"I've passed your feedback on", churn threats ("never shopping here again") — documented in README.

The label event is the FIRST matching message. Training examples are only conversation prefixes that end
BEFORE that message, so the trigger text is never visible to the model (no label leakage).
"""
from __future__ import annotations

import re

_TEAM = (r"(?:our |the |a )?(?:management|manager|specialist|relevant|senior|executive|investigations?|"
         r"complaints?|customer relations|escalations?|concern) (?:team|department|dept|colleagues?)")

RULES: dict[str, tuple[str, re.Pattern]] = {
    "C1_manager_request": ("customer", re.compile(
        r"\b(?:speak|talk|escalat\w*|transfer\w*|put me through|call ?back|want|need|ask(?:ed|ing)? for|get me|"
        r"contact|demand\w*)\W+(?:\w+\W+){0,6}?(?:a |the |your )?(?:manager|supervisor|someone (?:more )?senior|"
        r"head office|ceo)\b", re.I)),
    "C2_human_request": ("customer", re.compile(
        r"\b(?:speak|talk|chat|get through|reach|contact|call|get hold of)\s+(?:to |with )?(?:a |an )?"
        r"(?:(?:real |actual |live )?(?:human(?: being)?|person)|(?:real|actual|live) agent)\b(?! (?:named|called))", re.I)),
    "C3_escalate_word": ("customer", re.compile(r"\bescalat(?:e|ed|es|ing|ion|ions)\b", re.I)),   # not "escalator"
    "C4_formal_or_legal": ("customer", re.compile(
        r"\b(?:formal complaint|(?:make|file|lodge|raise|submit)\w* (?:a |an )?(?:official |formal )?complaint|"
        r"ombudsman|trading standards|bbb|better business bureau|lawyer|attorney|solicitor|legal action|"
        r"small claims|sue (?:you|amazon|them)|chargeback|charge back|watchdog|consumer (?:court|forum|rights))\b",
        re.I)),
    "A1_agent_escalated": ("agent", re.compile(
        r"\b(?:we|i|i'?ve|we'?ve|we have|i have|i'?ll|we'?ll|i'?d like to|we'?d like to|will|to|has been|have been|been|"
        r"get (?:this|it)|getting (?:this|it))\s+(?:\w+\s+){0,3}?escalat(?:e|ed|ing)\b"
        r"|\braised (?:this|it|a complaint|a case|an investigation|an escalation)\b"
        r"|\b(?:passed|forwarded|referred|sent|handed)\s+(?:this|it|your (?:case|complaint|details|concerns?|issue))"
        r"\s+(?:on\s+)?(?:over\s+)?to\s+" + _TEAM
, re.I)),
}


# Agent phrasings that mention escalation but are NOT an escalation of this case (found in the label audit):
# feedback routing, questions to the customer, and advice.
A1_EXCLUDE = re.compile(
    r"\b(?:did|have|were|was|has) (?:you|we|it) (?:\w+ ){0,3}?(?:escalat|rais)\w*"
    r"|\bmake sure to escalate\b|\bfor improvement\b", re.I)
A1_FEEDBACK = re.compile(r"\bfeedback\b", re.I)
A1_EXPLICIT = re.compile(r"\b(?:we|i)(?:'ve| have) escalated\b", re.I)


def match_rules(text: str, role: str) -> list[str]:
    """Names of the weak-label rules fired by one message (role = 'customer' or 'agent')."""
    text = text or ""
    hits = [name for name, (r, pat) in RULES.items() if r == role and pat.search(text)]
    if "A1_agent_escalated" in hits and (A1_EXCLUDE.search(text) or
                                         (A1_FEEDBACK.search(text) and not A1_EXPLICIT.search(text))):
        hits.remove("A1_agent_escalated")
    return hits
