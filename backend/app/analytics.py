"""Historical trends for the support console: sentiment over time (overall / by team / by agent), breakdowns,
agent performance and the models' real evaluation numbers."""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from datetime import timedelta
from statistics import mean, median

from fastapi import APIRouter, Depends, Query
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backend.app.config import ESCALATION_ARTIFACTS, ROOT
from backend.app.db import Alert, Conversation, Message, User, utcnow
from backend.app.deps import db, staff

router = APIRouter(prefix="/api/staff/analytics")
SOURCE = Query("all", pattern="^(live|replay|all)$")


def _window(days: int):
    end = utcnow()
    return end - timedelta(days=days), end


def _convs(s: Session, days: int, source: str) -> list[Conversation]:
    start, _ = _window(days)
    q = select(Conversation).where(Conversation.started_at >= start)
    q = q.where(Conversation.source == source) if source != "all" else q.where(Conversation.source != "coaching")
    return s.scalars(q).all()


def _customer_msgs(s: Session, ids: list[int]):
    if not ids:
        return []
    rows = []
    for k in range(0, len(ids), 800):
        rows += s.execute(select(Message.conversation_id, Message.created_at, Message.sentiment,
                                 Message.sentiment_scores, Message.emotion, Message.intent)
                          .where(Message.conversation_id.in_(ids[k:k + 800]), Message.sender == "customer",
                                 Message.sentiment.is_not(None))).all()
    return rows


def _minutes(a, b):
    return None if a is None or b is None else max(0.0, (b - a).total_seconds() / 60)


@router.get("/overview")
def overview(days: int = Query(7, ge=1, le=90), source: str = SOURCE, user: User = Depends(staff),
             s: Session = Depends(db)):
    cs = _convs(s, days, source)
    ids = [c.id for c in cs]
    msgs = _customer_msgs(s, ids)
    handed = [c for c in cs if c.handoff_at or c.agent_id]
    live = [c for c in cs if c.source == "live"]          # replayed conversations were all answered by people
    live_handed = [c for c in live if c.handoff_at or c.agent_id]
    frt = [m for c in handed if (m := _minutes(c.handoff_at or c.started_at, c.first_agent_reply_at)) is not None]
    csat = [c.csat for c in cs if c.csat]
    start, _ = _window(days)
    aq = select(func.count(Alert.id)).join(Conversation, Alert.conversation_id == Conversation.id).where(
        Alert.created_at >= start)
    if source != "all":
        aq = aq.where(Conversation.source == source)
    n_alerts = s.scalar(aq)
    open_cs = s.scalars(select(Conversation).where(Conversation.status != "resolved",
                                                   Conversation.source != "coaching")).all()
    return {
        "days": days, "conversations": len(cs),
        "handed_to_person_pct": round(100 * len(live_handed) / len(live), 1) if live else None,
        "live_conversations": len(live),
        "negative_message_pct": round(100 * sum(m.sentiment == "negative" for m in msgs) / len(msgs), 1)
        if msgs else None,
        "net_sentiment": round(mean((m.sentiment_scores["positive"] - m.sentiment_scores["negative"])
                                    for m in msgs), 3) if msgs else None,
        "median_first_response_min": round(median(frt), 1) if frt else None,
        "csat_avg": round(mean(csat), 2) if csat else None, "csat_n": len(csat),
        "alerts_raised": int(n_alerts or 0),
        "now": {"waiting": sum(c.status == "waiting" for c in open_cs),
                "with_agent": sum(c.status == "agent" for c in open_cs),
                "with_bot": sum(c.status == "bot" for c in open_cs),
                "high_risk": sum(c.risk_level == "high" for c in open_cs),
                "open_alerts": s.scalar(select(func.count(Alert.id)).where(Alert.status != "resolved"))},
    }


@router.get("/sentiment-trend")
def sentiment_trend(days: int = Query(14, ge=1, le=90), group: str = Query("all", pattern="^(all|team|agent)$"),
                    source: str = SOURCE, user: User = Depends(staff), s: Session = Depends(db)):
    """Daily share of negative/neutral/positive customer messages and mean net sentiment (P(pos) - P(neg))."""
    cs = {c.id: c for c in _convs(s, days, source)}
    key = {cid: ("All conversations" if group == "all" else
                 (c.team.name if c.team else "Bot only") if group == "team" else
                 (c.agent.name if c.agent else "Bot only")) for cid, c in cs.items()}
    buckets: dict = defaultdict(lambda: defaultdict(list))
    for m in _customer_msgs(s, list(cs)):
        buckets[key[m.conversation_id]][m.created_at.date().isoformat()].append(m)
    start, end = _window(days)
    dates = [(start + timedelta(days=i)).date().isoformat() for i in range((end.date() - start.date()).days + 1)]
    series = []
    for name, by_day in sorted(buckets.items()):
        pts = []
        for d in dates:
            ms = by_day.get(d, [])
            n = len(ms)
            pts.append({"date": d, "n": n,
                        "negative": round(sum(x.sentiment == "negative" for x in ms) / n, 3) if n else None,
                        "neutral": round(sum(x.sentiment == "neutral" for x in ms) / n, 3) if n else None,
                        "positive": round(sum(x.sentiment == "positive" for x in ms) / n, 3) if n else None,
                        "net": round(mean(x.sentiment_scores["positive"] - x.sentiment_scores["negative"]
                                          for x in ms), 3) if n else None})
        series.append({"name": name, "messages": sum(p["n"] for p in pts), "points": pts})
    return {"days": days, "group": group, "dates": dates, "series": series}


@router.get("/breakdown")
def breakdown(days: int = Query(14, ge=1, le=90), source: str = SOURCE, user: User = Depends(staff),
              s: Session = Depends(db)):
    cs = _convs(s, days, source)
    msgs = _customer_msgs(s, [c.id for c in cs])
    return {"emotions": Counter(m.emotion for m in msgs).most_common(),
            "intents": Counter(m.intent for m in msgs).most_common(),
            "risk_levels": Counter(c.risk_level for c in cs if c.risk_level).most_common(),
            "statuses": Counter(c.status for c in cs).most_common()}


@router.get("/agents")
def agents(days: int = Query(14, ge=1, le=90), source: str = SOURCE, user: User = Depends(staff),
           s: Session = Depends(db)):
    cs = [c for c in _convs(s, days, source) if c.agent_id]
    last_sent = {}
    for m in sorted(_customer_msgs(s, [c.id for c in cs]), key=lambda r: r.created_at):
        last_sent[m.conversation_id] = m.sentiment
    alerts = Counter(a.conversation_id for a in s.scalars(select(Alert).where(
        Alert.conversation_id.in_([c.id for c in cs] or [-1]))))
    by: dict = defaultdict(list)
    for c in cs:
        by[c.agent_id].append(c)
    out = []
    for aid, group in by.items():
        u = s.get(User, aid)
        frt = [m for c in group if (m := _minutes(c.handoff_at or c.started_at, c.first_agent_reply_at)) is not None]
        res = [m / 60 for c in group if (m := _minutes(c.started_at, c.resolved_at)) is not None]
        csat = [c.csat for c in group if c.csat]
        ends = [last_sent.get(c.id) for c in group if last_sent.get(c.id)]
        out.append({"agent_id": aid, "name": u.name, "team": u.team.name if u.team else None,
                    "conversations": len(group),
                    "median_first_response_min": round(median(frt), 1) if frt else None,
                    "median_resolution_h": round(median(res), 1) if res else None,
                    "ended_negative_pct": round(100 * sum(e == "negative" for e in ends) / len(ends), 1)
                    if ends else None,
                    "alerts": sum(alerts[c.id] for c in group),
                    "csat_avg": round(mean(csat), 2) if csat else None, "csat_n": len(csat)})
    return sorted(out, key=lambda r: -r["conversations"])


def _get(d: dict, path: str):
    for k in path.split("."):
        d = d[k]
    return d


@router.get("/models")
def models(user: User = Depends(staff)):
    """Offline test results exactly as saved by each model's evaluation script."""
    A = ROOT / "ml/artifacts"
    load = lambda p: json.loads(p.read_text())          # noqa: E731
    se, em, it, es = (load(A / f"{m}/metrics.json") for m in ("sentiment", "emotion", "intent", "escalation"))
    cfg = load(ESCALATION_ARTIFACTS / "config.json")
    t = es["test_at_threshold"]
    return [
        {"model": "Sentiment", "architecture": "DistilBERT (fine-tuned here)", "data": "TweetEval sentiment",
         "metrics": {"test macro F1": _get(se, "test.macro_f1"), "test accuracy": _get(se, "test.accuracy")}},
        {"model": "Emotion", "architecture": "RoBERTa, multi-label (fine-tuned here)", "data": "GoEmotions, 7 groups",
         "metrics": {"test macro F1": _get(em, "test.multilabel.macro_f1"),
                     "test macro ROC-AUC": _get(em, "test.multilabel.macro_roc_auc")}},
        {"model": "Intent", "architecture": "RoBERTa (fine-tuned here)", "data": "Bitext, BANKING77, CLINC150",
         "metrics": {"test macro F1, human-written subset": _get(it, "test_by_source.natural_text_subset.macro_f1"),
                     "test macro F1, all": _get(it, "test.macro_f1")}},
        {"model": "Escalation", "architecture": {"xgboost": "XGBoost", "random_forest": "Random forest", "logreg": "Logistic regression"}[cfg["selected_model"]] + " on 59 conversation features",
         "data": "Twitter customer support 2017, English retail threads, rule-based weak labels",
         "metrics": {"test ROC-AUC": t["roc_auc"], "test PR-AUC": t["pr_auc"], "base rate": t["base_rate"],
                     "recall at threshold": t["recall"], "precision at threshold": t["precision"],
                     "threshold": cfg["decision_threshold"]},
         "caveat": "Labels come from text rules, not real escalation outcomes. Numbers measure agreement with those "
                   "rules. Use the risk level to prioritise, not as an automatic decision."},
    ]
