"""How Larkfield learns from tutor coaching. No language model: the bot only says replies that exist in the bank.

1. Reply bank. Every bot situation ("key", e.g. "refund_request:0") has one or more reply variants. The original
   templates are the seeds; a tutor's "better reply" becomes a new variant for that key straight away.
2. Choosing a variant: the highest score of  mean rating (shrunk towards a prior) + an exploration bonus  (UCB1).
   Well-rated replies get used more; rarely used ones still get tried; nothing is chosen at random.
3. Ratings: a per-message rating (1-5) goes to that reply's variant. If a bot message got no rating of its own, the
   session's "helpfulness" score is credited to it, with half weight.
4. Retiring: a variant whose mean rating is below 2.0 after at least 3 ratings stops being used, provided another
   active variant exists for its key. It is kept (inactive) for the record.
5. Topic corrections: if a tutor corrects Model 3's topic, the bot uses the corrected topic for messages that are
   almost identical (similarity >= 0.85). Corrections are exported as human labels for retraining Model 3.
"""
from __future__ import annotations

import math
import re
from difflib import SequenceMatcher

from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.dialogue import default_replies
from backend.app.db import IntentCorrection, ReplyVariant

PRIOR = {"seed": 3.0, "tutor": 3.5}     # tutor-written replies start slightly above the original templates
PRIOR_WEIGHT = 2.0
EXPLORE = 0.7
RETIRE_MEAN, RETIRE_MIN_N = 2.0, 3
SIMILAR = 0.85


def seed_bank(s: Session) -> int:
    current = default_replies()
    for old in s.scalars(select(ReplyVariant).where(ReplyVariant.source == "seed", ReplyVariant.active.is_(True))):
        if old.key not in current:                    # reply key from an older version of the bot
            old.active, old.retired_reason = False, "situation no longer used by the bot"
    seeds = {v.key: v for v in s.scalars(select(ReplyVariant).where(ReplyVariant.source == "seed"))}
    added = 0
    for key, text in current.items():
        old = seeds.get(key)
        if old is not None and old.text != text:     # original wording changed in code: refresh it, reset its record
            old.text, old.uses, old.rating_sum, old.rating_n = text, 0, 0.0, 0.0
            old.active, old.retired_reason = True, None
        if key not in seeds:
            s.add(ReplyVariant(key=key, text=text, source="seed"))
            added += 1
    s.flush()
    return added


def score(v: ReplyVariant, total_uses: int) -> float:
    mean = (v.rating_sum + PRIOR[v.source] * PRIOR_WEIGHT) / (v.rating_n + PRIOR_WEIGHT)
    return mean + EXPLORE * math.sqrt(math.log(total_uses + 1) / (v.uses + 1))


def mean_rating(v: ReplyVariant) -> float | None:
    return round(v.rating_sum / v.rating_n, 2) if v.rating_n else None


def pick(s: Session, key: str) -> ReplyVariant:
    vs = s.scalars(select(ReplyVariant).where(ReplyVariant.key == key, ReplyVariant.active.is_(True))
                   .order_by(ReplyVariant.id)).all()
    if not vs:
        seed_bank(s)
        vs = s.scalars(select(ReplyVariant).where(ReplyVariant.key == key, ReplyVariant.active.is_(True))).all()
    total = sum(v.uses for v in vs)
    best = max(vs, key=lambda v: (score(v, total), -v.id))
    best.uses += 1
    return best


def rate(v: ReplyVariant, rating: float, weight: float = 1.0) -> None:
    v.rating_sum += rating * weight
    v.rating_n += weight


def retire_if_poor(s: Session, v: ReplyVariant) -> bool:
    others = s.scalars(select(ReplyVariant).where(ReplyVariant.key == v.key, ReplyVariant.active.is_(True),
                                                  ReplyVariant.id != v.id)).all()
    if v.active and others and v.rating_n >= RETIRE_MIN_N and v.rating_sum / v.rating_n < RETIRE_MEAN:
        v.active = False
        v.retired_reason = f"mean rating {v.rating_sum / v.rating_n:.1f} after {v.rating_n:g} ratings"
        return True
    return False


def add_variant(s: Session, key: str, text: str, tutor_id: int) -> ReplyVariant | None:
    text = text.strip()
    if not text:
        return None
    dup = s.scalar(select(ReplyVariant).where(ReplyVariant.key == key, ReplyVariant.text == text))
    if dup:
        dup.active = True
        return dup
    v = ReplyVariant(key=key, text=text, source="tutor", created_by=tutor_id)
    s.add(v)
    s.flush()
    return v


def normalise(text: str) -> str:
    t = re.sub(r"@\w+|https?://\S+", " ", text.lower())
    return " ".join(re.sub(r"[^a-z0-9 ]+", " ", t).split())


def corrected_intent(s: Session, text: str) -> str | None:
    """Topic a tutor gave for a near-identical message, if any (most recent correction wins)."""
    n = normalise(text)
    best, best_r = None, SIMILAR
    for c in s.scalars(select(IntentCorrection).order_by(IntentCorrection.id.desc()).limit(2000)):
        r = 1.0 if c.norm == n else SequenceMatcher(None, c.norm, n).ratio()
        if r >= best_r:
            best, best_r = c.corrected, r
            if r == 1.0:
                break
    return best
