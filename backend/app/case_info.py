"""Customer-facing case summary and reply suggestions for the chat page.

Everything here is built from what the customer wrote and which reply the assistant chose. No model scores
(sentiment, emotion, intent confidence, risk) are exposed.
"""
from __future__ import annotations

import re

from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app import dialogue
from backend.app.db import Conversation, Message, ReplyVariant

ISSUE_TITLES = {
    "product.unsafe": "Unsafe item", "account.hacked": "Account may be compromised",
    "payment.unknown_charge": "Charge you don't recognise", "returns.replacement_faulty": "Replacement also faulty",
    "cancel.delivered_anyway": "Cancelled order delivered", "subscription.charged_after_cancel": "Charged after cancelling Plus",
    "account.locked": "Account locked", "subscription.cancel": "Cancel Larkfield Plus",
    "cancel.charged": "Charged for a cancelled order", "cancel.no_button": "Can't find the cancel option",
    "cancel.how": "Cancel an order", "refund.closed_card": "Refund to a closed card", "refund.amount": "Refund amount looks wrong",
    "refund.overdue": "Refund not received", "account.reset_email_missing": "Password reset email missing",
    "tech.no_emails": "Not receiving our emails", "tracking.paid_express_late": "Express delivery late",
    "tracking.stuck": "Tracking not updating", "tracking.split_parcel": "Order arriving in parts",
    "tracking.courier": "Which courier has my parcel", "delivery.not_received": "Marked delivered, not received",
    "delivery.failed_attempt": "Missed delivery", "delivery.damaged": "Arrived damaged",
    "delivery.wrong_item": "Wrong item received", "delivery.change_address": "Change delivery address",
    "delivery.late": "Delivery late", "refund.one_item": "Refund for one item", "payment.double_charge": "Charged twice",
    "returns.late": "Return after 30 days", "returns.label": "Return label", "returns.exchange": "Exchange an item",
    "returns.how": "Return an item", "payment.declined": "Payment declined", "payment.invoice": "Invoice or VAT receipt",
    "payment.methods": "Ways to pay", "tech.checkout_error": "Checkout error", "tech.discount_code": "Discount code not working",
    "product.missing_parts": "Parts missing", "product.not_as_shown": "Item not as described", "product.faulty": "Faulty item",
    "tech.app": "App problem", "account.forgot_password": "Forgotten password", "account.change_email": "Change account email",
    "subscription.emails": "Email preferences", "general.abroad": "Delivery abroad", "general.gift_wrap": "Gift wrapping",
    "general.contact": "Contacting Larkfield",
}
TOPIC_TITLES = {
    "order_tracking": "Order tracking", "delivery_issue": "Delivery problem", "refund_request": "Refund",
    "return_replacement": "Return or exchange", "order_cancellation": "Cancellation", "payment_issue": "Payment",
    "product_complaint": "Problem with an item", "technical_support": "Website or app", "account_access": "Account",
    "subscription_issue": "Larkfield Plus or emails", "general_inquiry": "General question",
}
EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
PHONE = re.compile(r"(?<!\w)(?:\+?\d[\d\s-]{8,14}\d)(?!\w)")
AMOUNT = re.compile(r"(?:£|\$|€|₹|rs\.?\s?|inr\s?)\s?\d[\d,]*(?:\.\d{1,2})?|\b\d[\d,]*(?:\.\d{1,2})?\s?(?:pounds|dollars|euros|rupees)\b", re.I)
GENERIC = ["Where's my order?", "I'd like to return an item", "I was charged twice", "Talk to a person"]


def case_ref(c: Conversation) -> str:
    return f"LFC-{c.started_at:%y%m%d}-{c.id:04d}"


def _issue(key: str | None) -> tuple[str | None, str | None]:
    """(issue title, team) for a reply-bank key such as 'delivery.not_received:1'."""
    sit, _ = dialogue._sit_of(key)
    if not sit:
        return None, None
    title = ISSUE_TITLES.get(sit.key) or TOPIC_TITLES.get(sit.topic)
    return title, dialogue.TEAMS.get(sit.topic, "support team")


def _uniq(xs):
    return list(dict.fromkeys(x for x in xs if x))


def details(s: Session, c: Conversation) -> dict:
    msgs = s.scalars(select(Message).where(Message.conversation_id == c.id).order_by(Message.created_at, Message.id)).all()
    keys = {v.id: v.key for v in s.scalars(select(ReplyVariant).where(
        ReplyVariant.id.in_([m.variant_id for m in msgs if m.variant_id])))}
    cust = [m.text for m in msgs if m.sender == "customer"]
    issues, team = [], None
    for m in msgs:
        title, t = _issue(keys.get(m.variant_id))
        if title:
            issues.append(title)
            team = t
    phones = [p.strip() for t in cust for p in PHONE.findall(t)
              if not dialogue.find_order(p) and len(re.sub(r"\D", "", p)) >= 10]
    last_bot = next((m for m in reversed(msgs) if m.sender == "bot" and m.variant_id), None)
    return {
        "case_ref": case_ref(c),
        "status": c.status,
        "orders": _uniq(dialogue.find_order(t) for t in cust),
        "issues": _uniq(issues),
        "team": team if c.status in ("waiting", "agent") or team else None,
        "agent_name": c.agent.name.split()[0] if c.agent else None,
        "emails": _uniq(e for t in cust for e in EMAIL.findall(t)),
        "phones": _uniq(phones),
        "amounts": _uniq(a.strip() for t in cust for a in AMOUNT.findall(t)),
        "started_at": c.started_at.isoformat() + ("Z" if c.started_at.tzinfo is None else ""),
        "message_count": len(cust),
        "suggestions": suggestions(keys.get(last_bot.variant_id) if last_bot else None, c.status, bool(cust)),
    }


def suggestions(key: str | None, status: str, has_customer_text: bool) -> list[str]:
    """One-tap replies that fit the assistant's last message."""
    if status != "bot":
        return []
    if key in dialogue.OFFER_KEYS:
        return ["Yes, please", "No thanks"]
    if key in ("declined:0", "thanks:0", "ack:0", "order_noted:0"):
        return ["No, that's all", "I have another question"]
    if key in ("clarify:0", "not_understood:0"):
        return ["An order or delivery", "A refund or return", "A payment", "My account"]
    if key in ("hello_back:0",) or not has_customer_text:
        return GENERIC
    sit, step = dialogue._sit_of(key)
    if sit:
        out = []
        if sit.needs_order and step == 0:
            out.append("I don't have the order number")
        out += ["That didn't help", "Thanks, that's sorted it"]
        return out
    return []
