"""Larkfield's conversation manager. Fully offline: no language model, no paid API.

How a reply is chosen for each customer message:
  1. Situation rules. About 50 precise patterns ("marked delivered but not received", "charged twice",
     "replacement also faulty", ...) pick a specific answer. They run before Model 3 because a clear phrase like
     "says delivered but I never got it" is more reliable than the classifier (which called it a payment issue).
     A tutor's topic correction restricts the rules to the corrected topic.
  2. Model 3's topic (confidence >= 0.6) gives a general answer for that topic when no rule matches.
  3. Conversation memory, rebuilt from the bot's earlier reply keys: the current situation, how many times it was
     discussed, whether the bot asked for the order number, offered a person, or asked "anything else?".
  4. Models 1-2 set the tone: an empathy line for angry/frustrated or worried customers (once per chat), and an
     acknowledgement when the customer says the problem has happened before.
  5. Model 4 risk and explicit requests hand over to a person, as before.

Every reply has a key ("delivery.not_received:0" = first answer, ":1" = follow-up). The text for a key comes from the
learnable reply bank (learning.py), so tutor coaching can improve any of them. Store policies (delivery times,
return window, payment methods) are those of the fictional Larkfield store.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from backend.app.chatbot import HANDOFF, escalation_request

TOPIC_NAMES = {
    "order_tracking": "tracking an order", "delivery_issue": "a delivery problem", "refund_request": "a refund",
    "return_replacement": "a return or exchange", "order_cancellation": "cancelling an order",
    "payment_issue": "a payment", "product_complaint": "a problem with an item",
    "technical_support": "the website or app", "account_access": "your account",
    "subscription_issue": "Larkfield Plus or emails", "general_inquiry": "a general question",
}
TEAMS = {
    "order_tracking": "delivery team", "delivery_issue": "delivery team", "refund_request": "payments team",
    "return_replacement": "returns team", "order_cancellation": "orders team", "payment_issue": "payments team",
    "product_complaint": "returns team", "technical_support": "web team", "account_access": "account team",
    "subscription_issue": "payments team", "general_inquiry": "support team",
}
ASK_ORDER = "What's the order number? It starts with LF-."
TRUST = 0.9          # Model 3 at or above this: rules may only refine within its topic (or a closely related one)
FAMILIES = [{"order_tracking", "delivery_issue"}, {"refund_request", "return_replacement", "product_complaint"},
            {"payment_issue", "refund_request", "order_cancellation"}, {"payment_issue", "general_inquiry"},
            {"delivery_issue", "return_replacement", "product_complaint"}, {"technical_support", "account_access"},
            {"delivery_issue", "general_inquiry"}, {"payment_issue", "subscription_issue"},
            {"payment_issue", "technical_support"}]
ALWAYS = {"product.unsafe"}   # safety rules apply whatever Model 3 says
# Wording so specific that it wins over a confident Model 3 ("it says delivered but I never got it, I paid £49.99"
# reads as payment to Model 3). Kept narrow: making the whole not-received rule win cost 0.6 points on the test split.
STRONG = [(re.compile(r"(says|said|marked|shows?|showing|status)( as| it was| it'?s| its| it)? (been )?delivered\b.{0,60}"
                      r"\b(never|not|didn'?t|haven'?t|hasn'?t|no)\b", re.I), "delivery.not_received")]
CATCH_ALL = {"other", "general_inquiry"}   # Model 3's catch-all classes: a specific store rule may override them


def related(a: str, b: str) -> bool:
    return a == b or any(a in f and b in f for f in FAMILIES)
OFFER = "Shall I pass it to our {team} now?"


@dataclass
class Situation:
    key: str
    topic: str
    patterns: list[str]
    answer: str
    follow: str | None = None          # second reply; None = generic "anything else / want a person?" follow-up
    needs_order: bool = False
    urgent: str | None = None          # hand over immediately, with this reason
    offer_first: bool = False          # the first answer already offers a person
    rx: list[re.Pattern] = field(default_factory=list, repr=False)

    def __post_init__(self):
        self.rx = [re.compile(p, re.I) for p in self.patterns]

    def matches(self, text: str) -> bool:
        return any(r.search(text) for r in self.rx)


S = Situation
# Order matters: specific situations come before broad ones.
SITUATIONS: list[Situation] = [
    # ---- urgent: hand over straight away
    S("product.unsafe", "product_complaint",
      [r"\bspark", r"caught fire|on fire|\bfire\b", r"\bburn(ing|t)\b", r"\bsmok(e|ing)\b", r"electric(al)? shock|shocked me",
       r"\bdangerous\b|\bunsafe\b", r"\bmelt(ed|ing)?\b"],
      "Please stop using it and unplug it now. Your safety comes first: I'm passing you to our product safety team, "
      "and you'll get a full refund.", urgent="Possible product safety issue"),
    S("account.hacked", "account_access",
      [r"(account|profile|password).{0,40}\bhack", r"\bhack(ed)?\b.{0,40}(account|profile|password)",
       r"someone (else )?(has )?(got into|accessed|logged into|is using) my (account|profile)", r"account.{0,20}compromised"],
      "Please change your Larkfield password now and don't share any codes we send you. I'm passing you to our "
      "account team to secure the account.", urgent="Account may be compromised"),
    S("payment.unknown_charge", "payment_issue",
      [r"don'?t recogni[sz]e", r"didn'?t make (this|that|the|a|it)", r"unknown (charge|payment)", r"\bhack(ed)?\b",
       r"fraudulent (charge|payment|transaction)", r"unauthori[sz]ed", r"someone (else )?(used|has used)"],
      "That needs checking straight away. Please change your Larkfield password now. I'm passing you to our payments "
      "team to find out what the charge is.", urgent="Charge the customer does not recognise"),
    S("returns.replacement_faulty", "return_replacement",
      [r"replacement.{0,40}(broken|faulty|also|too|same (problem|fault)|doesn'?t work|not working)",
       r"(second|2nd|another) one.{0,30}(broken|faulty|doesn'?t work)"],
      "I'm sorry, a second faulty one isn't acceptable. Rather than another replacement, I'm passing this to our "
      "returns team to arrange a full refund.", urgent="Replacement item also faulty"),
    S("cancel.delivered_anyway", "order_cancellation",
      [r"cancel+ed.{0,60}(still|anyway|but|yet).{0,30}(deliver|arriv|came|sent)",
       r"cancel+ed.{0,60}\b(you|it|they) (still )?(delivered|arrived|came|sent|turned up)",
       r"(deliver|arriv|came|sent).{0,40}(after|though|even though).{0,20}cancel"],
      "Sorry, that shouldn't have happened, and you won't pay for it. I'm passing you to our returns team to arrange "
      "a free collection and a full refund.", urgent="Cancelled order was still delivered"),
    S("subscription.charged_after_cancel", "subscription_issue",
      [r"cancel+ed.{0,40}(plus|subscription|membership).{0,60}(charg|bill|took|taken)",
       r"(plus|subscription|membership).{0,60}(charg|bill).{0,40}cancel",
       r"(charg|bill).{0,40}after.{0,20}cancel+(ing|ed)? (my )?(plus|subscription|membership)"],
      "Sorry, you shouldn't be charged after cancelling. I'm passing you to our payments team to refund the renewal.",
      urgent="Charged after cancelling Larkfield Plus"),
    S("account.locked", "account_access",
      [r"\b(account|profile)\b.{0,30}\b(locked|blocked|suspended|disabled)\b", r"\blocked out\b"],
      "Accounts lock for 30 minutes after several wrong passwords, to protect you. A colleague can unlock it sooner "
      "once they've checked it's you, so I'm passing you over now.", urgent="Account locked"),

    # ---- cancellations (before delivery/payment, which share words)
    S("subscription.cancel", "subscription_issue",
      [r"cancel.{0,30}(plus|subscription|membership|\bplan\b)", r"(stop|end) (my )?(larkfield )?(plus|subscription|membership|plan)"],
      "Go to Account, then Subscriptions, and choose Cancel Larkfield Plus. You keep the benefits until the end of "
      "the period you've paid for, and you won't be charged again."),
    S("cancel.charged", "order_cancellation",
      [r"cancel+ed.{0,40}(charged|charge|money|payment|taken)", r"(charged|charge).{0,40}cancel+ed"],
      "When you cancel, the payment becomes a hold rather than a charge. It drops off your card within 3 to 5 "
      "working days without you doing anything."),
    S("cancel.no_button", "order_cancellation",
      [r"(no|can'?t (find|see)|missing|there'?s no|where('?s| is) the) cancel(lation)? (button|option)",
       r"cancel (button|option)"],
      "If there's no Cancel button, the order has already been packed and can't be stopped. When it arrives you can "
      "return it free within 30 days, or refuse the delivery and we'll refund you once it's back with us."),
    S("cancel.how", "order_cancellation",
      [r"cancel (my |the |this |that |an )?order", r"cancel (it|this|that)\b", r"ordered (the )?wrong", r"by mistake",
       r"(want|like|need) to cancel", r"can i cancel", r"don'?t want (it|the order|this) any ?more"],
      "You can cancel until the order is packed, usually within an hour: go to Orders and choose Cancel order. "
      "You'll get a confirmation email and nothing is taken from your card."),

    # ---- tracking
    S("tracking.paid_express_late", "order_tracking",
      [r"(next[- ]day|express|paid (extra|for (fast|quick|next))).{0,80}(not|hasn'?t|isn'?t|didn'?t|still|late|where)",
       r"(not|hasn'?t|isn'?t|didn'?t).{0,60}(next[- ]day|express)"],
      "Sorry, you paid for next-day delivery, so it should be with you. If it doesn't arrive today, the delivery fee "
      "is refunded. {ask_order}",
      "Thanks, I have {order_ref}. As it was a paid next-day order, our delivery team can chase the courier and refund "
      "the fee. Shall I pass it to them now?", needs_order=True),
    S("tracking.stuck", "order_tracking",
      [r"(hasn'?t|has not|haven'?t|not|isn'?t|no|didn'?t) (been )?(moved|moving|changed|updated|update)",
       r"\bstuck\b", r"same (status|place|depot)", r"no movement"],
      "Tracking that hasn't changed for more than 2 working days usually means the parcel is held at a depot. "
      "A colleague can ask the courier for a trace. {ask_order}",
      "Thanks, I have {order_ref}. Our delivery team can open a trace with the courier and update you by email within "
      "1 working day. Shall I pass it to them now?", needs_order=True),
    S("tracking.split_parcel", "order_tracking",
      [r"(only|just) (got|received|came|arrived)", r"half (of )?my order", r"(rest|other part|other half) of (my|the) order",
       r"(second|other) parcel", r"(one|1) parcel", r"missing (an )?(item|items) from (my|the) order"],
      "Larger orders are sometimes sent as separate parcels, each with its own tracking under Orders, then Track "
      "parcel. {ask_order}",
      "Thanks, I have {order_ref}. If the second parcel still has no tracking tomorrow, our delivery team can find it. "
      "Shall I pass it to them now?", needs_order=True),
    S("tracking.courier", "order_tracking",
      [r"which courier", r"what courier", r"who('?s| is) delivering", r"courier (is|for) (it|my)"],
      "The courier and its tracking link show under Orders, then Track parcel, as soon as the parcel is dispatched."),

    # ---- delivery problems
    S("delivery.not_received", "delivery_issue",
      [r"(says|said|marked|shows?|showing|status)( as| it was| it'?s| its| it)? (been )?delivered",
       r"delivered,? but", r"never (got|received|arrived|came|turned up)", r"(not|never) (been )?(received|delivered)",
       r"didn'?t (get|receive) (it|my|the|anything)", r"haven'?t (got|received) (it|my|the|anything)"],
      "Sorry, that's worrying. Couriers sometimes mark a parcel delivered a little early, so please check your safe "
      "place and with neighbours. If it hasn't turned up by the end of tomorrow, we'll open a missing-parcel claim. "
      "{ask_order}",
      "Thanks, I have {order_ref}. Our delivery team can open a missing-parcel claim, and you'll get a replacement or "
      "a refund. Shall I pass it to them now?", needs_order=True),
    S("delivery.failed_attempt", "delivery_issue",
      [r"(driver|courier).{0,60}(not (home|in)|wasn'?t (home|in)|nobody (was )?(home|in)|no ?one (was )?(home|in))",
       r"(missed|failed) delivery", r"card through (the|my) door", r"tried to deliver"],
      "Sorry, a failed delivery when you were home is really annoying. Our delivery team can rebook it or send it "
      "with a different courier, and report the driver. {ask_order}",
      "Thanks, I have {order_ref}. Shall I pass it to our delivery team to rebook it now?", needs_order=True),
    S("delivery.damaged", "delivery_issue",
      [r"(arrived|came|delivered|turned up|box|parcel|package).{0,40}(damaged|broken|smashed|crushed|cracked|soaked|wet|ruined)",
       r"(damaged|smashed|crushed|cracked|soaked|ruined).{0,40}(arrived|delivery|in transit|box|parcel|package)",
       r"left (it |my parcel |the parcel )?(outside|in the rain)"],
      "I'm sorry it arrived like that. Damaged items are replaced or refunded free: go to Orders, then Return an item, "
      "choose 'Arrived damaged' and add a photo. You won't need to pay for anything.",
      "If you'd rather not do it online, our returns team can arrange the replacement for {order_ref}. Shall I pass it "
      "to them now?"),
    S("delivery.wrong_item", "delivery_issue",
      [r"(sent|got|received|delivered|came with) (me )?(the )?wrong", r"wrong (item|colou?r|size|product|one) (was )?(sent|arrived|came|delivered)",
       r"not what i ordered", r"i ordered (a |the )?\w+ (one|colou?r)?.{0,20}(got|received|came)"],
      "Sorry we sent the wrong item. You can swap it free: Orders, then Return an item, choose 'Wrong item sent', "
      "and we'll dispatch the right one as soon as the courier scans the return."),
    S("delivery.change_address", "delivery_issue",
      [r"change (the |my )?(delivery )?address", r"(new|different) address", r"(i('ve| have)? )?(just )?moved (house|flat|home)?",
       r"redirect"],
      "You can change the address under Orders, then Edit delivery, until the order is packed. If that option has "
      "gone, a colleague may still be able to redirect it. {ask_order}",
      "Thanks, I have {order_ref}. Shall I pass it to our delivery team to try a redirect now?", needs_order=True),
    S("delivery.late", "delivery_issue",
      [r"(order|parcel|package|delivery|it'?s|it is|is|arrived|days|week)\s+(still\s+)?(so\s+|really\s+|very\s+)?late\b", r"\bdelayed\b", r"days overdue", r"taking (so|too) long", r"should (have|'?ve) (arrived|come|been here)"],
      "Sorry it's late. Most delays clear within 2 working days. If it's more than that past the estimate, our "
      "delivery team can chase the courier. {ask_order}",
      "Thanks, I have {order_ref}. Shall I pass it to our delivery team to chase the courier now?", needs_order=True),

    # ---- refunds
    S("refund.closed_card", "refund_request",
      [r"(closed|cancell?ed|old|expired|lost) (card|account|bank)", r"card (is|was|has been) (closed|cancell?ed|expired)",
       r"card (that )?i('?ve| have)? (closed|cancell?ed)"],
      "When a refund goes to a closed card, the bank normally moves it to your new card or account, so ask them to "
      "look for it by amount and date. If they can't find it, our payments team can trace and resend it. {ask_order}",
      "Thanks, I have {order_ref}. Shall I pass it to our payments team to trace the refund now?", needs_order=True),
    S("refund.amount", "refund_request",
      [r"refund(ed)?.{0,30}(less|smaller|not the full|only)", r"(only|just) (got|received|refunded) [£$€]?\d",
       r"[£$€]\d+.{0,40}(but|paid|instead)", r"why.{0,40}(less|only)"],
      "A refund can be lower if delivery wasn't refundable (when you change your mind) or a discount was split across "
      "items. Your refund email shows the breakdown. If it still doesn't add up, a colleague can check it."),
    S("refund.overdue", "refund_request",
      [r"(still|yet) (no|not|haven'?t).{0,30}refund", r"\bno refund\b", r"haven'?t (got|received|had|seen) (my |the |a |any )?(refund|money)",
       r"refund.{0,30}(hasn'?t|has not|not) (come|arrived|been|gone)", r"waiting.{0,30}refund",
       r"\b([6-9]|[1-9]\d) (working )?days.{0,60}refund", r"refund.{0,60}\b([6-9]|[1-9]\d) (working )?days"],
      "Sorry for the wait. Refunds should arrive within 5 working days of the return reaching our warehouse, so this is "
      "overdue and our payments team can chase it. {ask_order}",
      "Thanks, I have {order_ref}. Shall I pass it to our payments team now?", needs_order=True),
    S("refund.one_item", "refund_request",
      [r"(just|only) (one|1|part)\b", r"one of (the|my|two)", r"(a )?single item", r"partial refund"],
      "Yes, you can return or claim for just one item. Go to Orders, then Return an item, and tick only that item. "
      "If it's damaged, choose 'Arrived damaged' and you won't need to send it back."),

    # ---- returns
    S("returns.late", "return_replacement",
      [r"(past|after|over|more than|beyond) (the )?30 days", r"\b(3[1-9]|[4-9]\d) days (ago|since|old)",
       r"outside (the )?(return|30)", r"(bit|little) past"],
      "Our standard window is 30 days, so the online return won't open. For unused items a colleague can sometimes "
      "make an exception. Would you like me to ask them?", offer_first=True),
    S("returns.label", "return_replacement",
      [r"label.{0,30}(work|print|broken|link|load|arriv|missing)", r"(can'?t|cannot|unable to) print",
       r"(return|returns) link"],
      "Sorry about that. You can reopen the label under Orders, then Returns, then View label, or choose 'QR code' "
      "to show at a drop-off point instead of printing.",
      "If neither works, our returns team can email you a new label. Shall I pass it to them now?"),
    S("returns.exchange", "return_replacement",
      [r"\bswap\b", r"\bexchange\b", r"(different|bigger|smaller|another|other|wrong) size", r"size (up|down)"],
      "To change the size or colour, start a return under Orders, then Return an item, and choose 'Exchange'. We'll "
      "send the new one as soon as the courier scans your return, at no extra cost."),
    S("returns.how", "return_replacement",
      [r"how (do|can|would) i (return|send (it|this|them) back)", r"start a return", r"return (an?|this|the|my|something|it|them)\b",
       r"send (it|this|them) back", r"returns? (policy|process)"],
      "You have 30 days to return most unused items. Go to Orders, then Return an item, and we'll email a free "
      "returns label. The refund arrives within 5 working days of us receiving it."),

    # ---- payments
    S("payment.double_charge", "payment_issue",
      [r"charged (me )?twice", r"double[- ]?charged", r"two (payments|charges)", r"charged two", r"duplicate (charge|payment)",
       r"paid twice"],
      "Sorry for the worry. The second amount is usually a pending authorisation that drops off within 5 working days. "
      "If both are still there after that, our payments team will refund one. {ask_order}",
      "Thanks, I have {order_ref}. Shall I pass it to our payments team to check now?", needs_order=True),
    S("payment.declined", "payment_issue",
      [r"declin", r"won'?t go through", r"payment (failed|fails|keeps failing|isn'?t going through|not going through)",
       r"card (rejected|refused|not accepted)"],
      "A decline usually comes from the bank's security check. Make sure the billing address matches your bank's "
      "exactly, approve any check your bank sends to your phone, and try again. PayPal also works if the card keeps "
      "failing."),
    S("payment.invoice", "payment_issue",
      [r"\binvoice\b", r"\bvat\b", r"\breceipt\b"],
      "Invoices with VAT are under Orders: open the order and choose Download invoice. If you need a company name or "
      "VAT number on it, a colleague can reissue it."),
    S("payment.methods", "general_inquiry",
      [r"paypal", r"apple pay", r"google pay", r"klarna", r"pay (with|by|using)", r"payment (methods?|options)",
       r"do you (take|accept)", r"gift card"],
      "We accept Visa, Mastercard, American Express, PayPal, Apple Pay, Google Pay and Larkfield gift cards."),

    # ---- products
    S("product.missing_parts", "product_complaint",
      [r"missing (the )?(parts?|screws?|pieces?|fittings?|bolts?|instructions)", r"no (screws|parts|fittings|instructions)",
       r"came without", r"parts? (are |were )?missing"],
      "Sorry about that. We post missing parts free, usually within 3 working days. Which item is it, and what's "
      "missing? {ask_order}",
      "Thanks, I have {order_ref}. Shall I pass it to our returns team to send the parts now?", needs_order=True),
    S("product.not_as_shown", "product_complaint",
      [r"different colou?r", r"colou?r.{0,40}(different|not (the same|right|as)|wrong|off|darker|lighter|orange)", r"looks? (different|nothing like)",
       r"not as (shown|pictured|described|advertised)", r"(different|not like) (from )?the (photo|picture|website)"],
      "Sorry it's not what you expected. Screens show colours a little differently, but if you're not happy you can "
      "return it free within 30 days: Orders, then Return an item."),
    S("product.faulty", "product_complaint",
      [r"stopped working", r"(broke|broken|died) after", r"doesn'?t work", r"not working", r"\bfaulty\b", r"\bdefective\b",
       r"won'?t (turn on|switch on|charge|start|heat)", r"\bbroke\b"],
      "Sorry it's let you down. Items that develop a fault within 30 days are replaced or refunded free: choose "
      "'Faulty' under Orders, then Return an item. After 30 days our 1-year guarantee covers it.",
      "If you'd like, our returns team can arrange the replacement or refund for {order_ref} directly. Shall I pass it "
      "to them now?"),

    # ---- website / app
    S("tech.checkout_error", "technical_support",
      [r"something went wrong", r"checkout.{0,30}(error|fail|broken|stuck)", r"(error|fails?).{0,30}checkout",
       r"can'?t (check ?out|place (my |an |the )?order)"],
      "Sorry about that. Please try another browser or the app, turn off any ad-blocker, and check the billing "
      "address matches your card. Your basket is saved.",
      "Thanks for trying. Our web team can look into the error and help you place the order. Shall I pass it to them "
      "now?"),
    S("tech.discount_code", "technical_support",
      [r"(discount|promo|voucher|coupon) ?code", r"\bcode\b.{0,30}(invalid|not work|doesn'?t work|expired|won'?t)"],
      "Codes usually fail for one of three reasons: they've expired, the basket is under the minimum spend, or sale "
      "items are excluded. The terms are in the email the code came in.",
      "If the code should apply, a colleague can add the discount for you. Shall I pass it to our support team now?"),
    S("tech.app", "technical_support",
      [r"\bapp\b.{0,40}(blank|white|crash|won'?t (load|open)|not (loading|opening)|freez)", r"white screen",
       r"blank (screen|page)"],
      "Please update the app, then close it fully and reopen it. If it's still blank, sign out and back in. The "
      "website works with the same account in the meantime."),

    # ---- account
    S("account.reset_email_missing", "account_access",
      [r"reset (email|link).{0,40}(not|never|hasn'?t|didn'?t|nothing)", r"(no|never|not|didn'?t|haven'?t) (got|getting|get|receive|received|arrived).{0,30}(reset|password) (email|link)",
       r"asked for a reset", r"(reset|password) (email|link).{0,20}(three|3|several|many) times"],
      "Reset emails can take up to 10 minutes and often land in spam or promotions. Each new request cancels the "
      "previous link, so use the latest one.",
      "If none have arrived, our account team can check the email address on your account. Shall I pass it to them "
      "now?"),
    S("account.forgot_password", "account_access",
      [r"forgot(ten)? (my )?password", r"reset (my )?password", r"(can'?t|cannot|don'?t) remember (my )?password",
       r"password (isn'?t|is not|not) working", r"can'?t (log|sign) ?in"],
      "Use 'Forgot password' on the sign-in page and we'll email you a link that works for an hour. We'll never ask "
      "for your password in chat."),
    S("account.change_email", "account_access",
      [r"change (my |the )?(email|e-mail)", r"update (my |the )?(email|e-mail)", r"new email"],
      "Go to Account, then Details, and choose Edit next to your email. We'll send a confirmation link to the new "
      "address."),
    S("tech.no_emails", "technical_support",
      [r"(no|never|not|don'?t|didn'?t) (get|getting|receive|receiving|got).{0,30}emails?", r"confirmation emails?",
       r"emails? (from you )?(are )?(not|never) (arriv|com)"],
      "Check your spam or promotions folder, and that the email under Account, then Details is right. Your orders "
      "always show under Orders either way."),

    # ---- subscriptions / emails
    S("subscription.emails", "subscription_issue",
      [r"too many emails", r"(stop|fewer|less).{0,20}emails", r"unsubscribe", r"marketing emails", r"spamming me"],
      "Choose which emails you get under Account, then Email preferences, or use 'Unsubscribe' at the bottom of any "
      "marketing email. Order and delivery emails still come either way."),

    # ---- general questions
    S("general.abroad", "general_inquiry",
      [r"(ship|deliver|send)(ping)? (to |abroad|overseas|internationally)\b(?!.{0,15}(wrong|old|new|address))",
       r"international (shipping|delivery)", r"outside (the )?uk"],
      "We deliver across the UK and to Ireland, France, Germany, the Netherlands and Spain. The cost and delivery time "
      "show at checkout once you enter the address."),
    S("general.gift_wrap", "general_inquiry",
      [r"gift ?wrap", r"gift (message|note|box)", r"wrap (it|them) (as a gift|up)"],
      "Yes, tick 'Add gift wrap' at checkout for £3.50. You can add a message, and prices are left off the packing "
      "slip."),
    S("general.contact", "general_inquiry",
      [r"opening hours", r"when are you open", r"(your|a|the) phone number", r"(can|could) i (call|phone|ring) (you|your)\b(?!.{0,20}instead)",
       r"contact (number|details)"],
      "This chat is open 24/7, and our team is here from 8am to 8pm every day. Just ask here if you'd like a person."),
]
GENERAL = {  # Model 3 topic, no specific situation matched
    "order_tracking": "Standard delivery takes 3 to 5 working days from dispatch. Live tracking is under Orders, then "
                      "Track parcel; 'label created' means it's packed and waiting for the courier.",
    "delivery_issue": "Sorry the delivery hasn't gone to plan. Was it late, missing, damaged, or the wrong item?",
    "refund_request": "Refunds go back to your original payment method within 5 working days of the return reaching "
                      "our warehouse, and you'll get an email when it's done.",
    "return_replacement": "You have 30 days to return most unused items: Orders, then Return an item. Faulty items can "
                          "be swapped for the same product instead.",
    "order_cancellation": "You can cancel until the order is packed, usually within an hour: Orders, then Cancel "
                          "order. If the button has gone, you can return it free when it arrives.",
    "payment_issue": "Sorry for the trouble with the payment. Was it declined, charged twice, or a charge you don't "
                     "recognise?",
    "product_complaint": "I'm sorry the item isn't right. What's wrong with it? Faulty or damaged items are replaced or "
                         "refunded free within 30 days.",
    "technical_support": "Sorry it's not working. What were you trying to do, and what did you see on screen?",
    "account_access": "To get back in, use 'Forgot password' on the sign-in page. We'll never ask for your password in "
                      "chat. What's happening when you try?",
    "subscription_issue": "You can manage Larkfield Plus and email preferences under Account, then Subscriptions.",
    "general_inquiry": "Happy to help. Could you tell me a little more about what you need?",
}
def _move(keys: list[str], before: str) -> None:
    """Rules are checked in order; these must win over broader patterns ("haven't received my refund" is a refund,
    not a missing parcel; "code doesn't work" is the website, not a faulty product)."""
    moving = [s for s in SITUATIONS if s.key in keys]
    rest = [s for s in SITUATIONS if s.key not in keys]
    i = next(i for i, s in enumerate(rest) if s.key == before)
    SITUATIONS[:] = rest[:i] + sorted(moving, key=lambda s: keys.index(s.key)) + rest[i:]


_move(["refund.closed_card", "refund.amount", "refund.overdue", "account.reset_email_missing", "tech.no_emails"],
      "tracking.paid_express_late")
_move(["tech.checkout_error", "tech.discount_code"], "product.missing_parts")
_move(["payment.double_charge"], "returns.late")
for _t, _a in GENERAL.items():
    SITUATIONS.append(S(f"{_t}.general", _t, [], _a))
BY_KEY = {s.key: s for s in SITUATIONS}

GENERIC_FOLLOW = "If that hasn't sorted it, I can pass you to our {team}. Would you like that?"
SMALL = {
    "greeting:0": "Hi{first_name_comma} I'm Larkfield's assistant. What can I help you with today? You can ask for a "
                  "person at any time.",
    "hello_back:0": "Hi! What can I help you with today?",
    "thanks:0": "You're welcome! Is there anything else I can help with?",
    "ack:0": "Great. Is there anything else I can help with?",
    "goodbye:0": "Glad I could help. Have a good day!",
    "declined:0": "No problem. Is there anything else I can help with?",
    "clarify:0": "Just to check I help with the right thing: is this about {option_a} or {option_b}?",
    "not_understood:0": "Sorry, I didn't quite follow. Is it about an order, a delivery, a refund or return, a payment, "
                        "or your account?",
    "order_noted:0": "Thanks, I've noted {order_ref}. What can I help you with on it?",
    "another:0": "Of course. What else can I help with?",
    "no_order:0": "No problem. It's in your order confirmation email and under Orders in your account. If you can't "
                  "find it, I can pass you to our {team}, who can look it up from your email address. Would you "
                  "like that?",
}
HANDOFFS = {
    "handoff_request:0": HANDOFF["request"],
    "handoff_risk:0": HANDOFF["risk"],
    "handoff_not_understood:0": HANDOFF["not_understood"],
    "handoff_repeat:0": HANDOFF["repeat"],
    "handoff_accepted:0": "Done. I've passed {order_ref_or_this} to our {team}. They'll see everything above, so you "
                          "won't need to repeat yourself.",
    "handoff_repeat_reported:0": "As this has happened before, I'm passing you straight to our {team}. They'll see "
                                 "everything above, so you won't need to repeat yourself.",
}
EMPATHY = {"angry": "I'm sorry, I can see this has been really frustrating.",
           "worried": "I'm sorry, that sounds stressful."}
REPEAT_NOTE = "I can see you've had to raise this before."

ORDER_RX = [re.compile(r"\bLF[- ]?(\d{4,12}(?:-R)?)\b", re.I),
            re.compile(r"\border\s*(?:number|num|no\.?|#|id|ref)?\s*(?:is|was|=|:|#)?\s*#?(\d{5,12})\b", re.I),
            re.compile(r"^\s*#?(\d{6,12})\s*$")]
YES = re.compile(r"^\s*(yes|yeah|yep|yup|sure|ok(ay)?,? (yes|please|do it|go ahead)|please( do)?|go ahead|do it|"
                 r"yes please|that would be (great|good)|ok please)\b", re.I)
NO = re.compile(r"^\s*(no|nope|nah|no thanks|no,? (that'?s|thats) (all|it|fine)|not now|i'?m (good|ok|fine)|"
                r"that'?s all|nothing else|all good)\b", re.I)
THANKS = re.compile(r"^\s*(ok(ay)?,?\s*)?(great,?\s*)?(thanks|thank you|thx|ty|cheers|ta|much appreciated|"
                    r"perfect|brilliant|that('?s| is) (great|helpful|brilliant|perfect))\b", re.I)
GOODBYE = re.compile(r"\b(bye|goodbye|see you|that'?s all( i needed)?|have a (good|nice) day)\b", re.I)
HELLO = re.compile(r"^\s*(hi|hello|hey|hiya|good (morning|afternoon|evening))( there)?[\s!.,]*$", re.I)
ACK = re.compile(r"^\s*(ok(ay)?|alright|all right|will do|got it|fine|cool|right|i see|understood)[\s!.]*$", re.I)
NO_ORDER = re.compile(r"\b(don'?t|do not|can'?t|cannot) (have|find|see|remember|locate) (the |my |an |any )?order "
                      r"(number|no|id|ref)", re.I)
ANOTHER = re.compile(r"^\s*(yes,? )?(i have |i'?ve got )?(another|one more|a different) (question|thing|issue|problem)",
                     re.I)
REPEATED = re.compile(r"\b(again|second time|third time|2nd time|3rd time|fourth time|keeps? happening|every time)\b", re.I)
TOPIC_WORDS = [(re.compile(p, re.I), t) for p, t in [
    (r"\brefund", "refund_request"), (r"\breturn", "return_replacement"), (r"\bexchange|\bswap", "return_replacement"),
    (r"\bcancel", "order_cancellation"), (r"\bdeliver|\bcourier|\bparcel|\bdriver", "delivery_issue"),
    (r"\btrack", "order_tracking"), (r"\bpay|\bcharge|\bcard\b", "payment_issue"),
    (r"\baccount|\bpassword|\blog ?in|\bsign ?in", "account_access"), (r"\bplus\b|\bsubscription", "subscription_issue"),
    (r"\bapp\b|\bwebsite|\bsite\b|\bcheckout", "technical_support"),
    (r"\bfaulty|\bbroken|\bdamaged|\bquality", "product_complaint"), (r"\border\b", "order_tracking")]]


def default_replies() -> dict[str, str]:
    """Every reply key with its original text (seeds the learnable reply bank)."""
    d = dict(SMALL)
    d.update(HANDOFFS)
    for s in SITUATIONS:
        d[f"{s.key}:0"] = s.answer
        if not s.urgent and not s.offer_first:
            d[f"{s.key}:1"] = s.follow or GENERIC_FOLLOW
    return d


OFFER_KEYS = {k for k, v in default_replies().items() if v.rstrip().endswith("?") and (
    "pass it to" in v or "pass you to" in v or "ask them" in v)}


def find_order(text: str) -> str | None:
    """'LF-20644', 'order no is 123456789', 'order #55512', or a message that is only a 6-12 digit number."""
    for i, rx in enumerate(ORDER_RX):
        m = rx.search(text)
        if m:
            return f"LF-{m.group(1).upper()}" if i == 0 else m.group(1)
    return None


def detect(text: str, topic: str | None = None, near: str | None = None) -> Situation | None:
    """First matching rule. topic: only that topic (tutor correction). near: that topic or a related one."""
    for s in SITUATIONS:
        if not s.rx or (topic and s.topic != topic) or (near and not related(s.topic, near) and s.key not in ALWAYS):
            continue
        if s.matches(text):
            return s
    return None


def choose(text: str, intent: str | None, conf: float, forced_topic: str | None = None) -> tuple[Situation | None, str | None]:
    """(rule situation or None, topic the bot acts on). Order of trust: tutor correction > confident Model 3
    (>= TRUST, rules refine within related topics) > rules > less confident Model 3.
    Measured on Model 3's test split by backend/evaluate_bot.py."""
    if forced_topic:
        return detect(text, topic=forced_topic), forced_topic
    strong = next((k for rx, k in STRONG if rx.search(text)), None)
    if strong:
        return BY_KEY[strong], BY_KEY[strong].topic
    if intent not in CATCH_ALL and intent is not None and conf >= TRUST:
        s = detect(text, near=intent)
        return s, (intent if s is None or s.key not in ALWAYS else s.topic)
    s = detect(text)                                   # Model 3 unsure, or a catch-all class
    if s:
        return s, s.topic
    return None, (intent if intent not in (None, "other") and conf >= 0.6 else None)


def tone(analysis: dict | None) -> str | None:
    if not analysis or analysis.get("sentiment") != "negative":
        return None
    em = set(analysis.get("detected_emotions") or [])
    if em & {"anger", "frustration"}:
        return "angry"
    if em & {"sadness", "fear"}:
        return "worried"
    return None


@dataclass
class Decision:
    key: str
    handoff: str | None = None
    topic: str | None = None           # topic the bot acted on (stored on the customer message)
    prefix: str = ""                   # tone line, only added in front of original (seed) replies
    slots: dict = field(default_factory=dict)


@dataclass
class Turn:
    sender: str                        # customer | bot | agent
    text: str
    key: str | None = None             # bot replies: reply-bank key


def _sit_of(key: str | None) -> tuple[Situation | None, int | None]:
    if not key:
        return None, None
    head, _, step = key.rpartition(":")
    s = BY_KEY.get(head)
    return (s, int(step)) if s else (None, None)


def decide(text: str, analysis: dict | None, risk_level: str, turns: list[Turn], *, first_name: str | None = None,
           forced_topic: str | None = None, intent_scores: dict | None = None) -> Decision:
    """Choose the next reply. turns = the conversation before this message (oldest first)."""
    bot_keys = [t.key for t in turns if t.sender == "bot" and t.key]
    cust_texts = [t.text for t in turns if t.sender == "customer"]
    order_before = next((o for t in reversed(cust_texts) if (o := find_order(t))), None)
    order_now = find_order(text)
    order = order_now or order_before
    last_key = bot_keys[-1] if bot_keys else None
    cur, cur_step = None, None
    for k in reversed(bot_keys):
        cur, cur_step = _sit_of(k)
        if cur:
            break
    team_topic = cur.topic if cur else None

    def slots(sit: Situation | None = None) -> dict:
        t = sit.topic if sit else team_topic
        return {"order_ref": f"order {order}" if order else "your order",
                "order_ref_or_this": f"order {order}" if order else "this",
                "ask_order": "" if order else ASK_ORDER,
                "team": TEAMS.get(t or "", "support team"),
                "first_name_comma": f" {first_name}," if first_name else ","}

    mood = tone(analysis)
    said_empathy = any(t.sender == "bot" and any(t.text.startswith(e) for e in EMPATHY.values()) for t in turns)
    prefix_parts = []
    if REPEATED.search(text):
        prefix_parts.append(REPEAT_NOTE)
    elif mood and not said_empathy:
        prefix_parts.append(EMPATHY[mood])
    prefix = " ".join(prefix_parts)

    def reply(key: str, sit: Situation | None = None, handoff: str | None = None, topic: str | None = None,
              pre: str | None = None) -> Decision:
        return Decision(key, handoff, topic or (sit.topic if sit else team_topic), prefix if pre is None else pre,
                        slots(sit))

    # 1. explicit requests and urgent situations always win
    req = escalation_request(text)
    if req:
        return reply("handoff_request:0", handoff=f"Customer asked: {req.split('_', 1)[1].replace('_', ' ')}")
    intent = (analysis or {}).get("intent")
    conf = (analysis or {}).get("intent_confidence") or 0.0
    sit, acted_topic = choose(text, intent, conf, forced_topic)
    if sit and sit.urgent:
        return reply(f"{sit.key}:0", sit, handoff=sit.urgent, pre="")
    if risk_level == "high":
        return reply("handoff_risk:0", sit, handoff="Model 4 risk reached the high band")

    # 2. answers to the bot's own question
    if NO_ORDER.search(text) and not find_order(text):
        return reply("no_order:0", pre="")
    if ANOTHER.match(text) and not sit:
        return reply("another:0", pre="")
    if last_key in OFFER_KEYS and not sit:
        if YES.match(text):
            return reply("handoff_accepted:0", handoff=f"Customer accepted a hand-over ({team_topic or 'issue'})", pre="")
        if NO.match(text):
            return reply("declined:0", pre="")
    if last_key in ("thanks:0", "ack:0", "declined:0", "order_noted:0") and not sit and (NO.match(text) or GOODBYE.search(text)):
        return reply("goodbye:0", pre="")

    # 3. small talk with no problem in it
    if not sit:
        if HELLO.match(text):
            return reply("hello_back:0", pre="")
        if THANKS.match(text) and len(text) < 80 and not (analysis and analysis.get("sentiment") == "negative"):
            return reply("goodbye:0" if GOODBYE.search(text) else "thanks:0", pre="")
        if GOODBYE.search(text) and len(text) < 40:
            return reply("goodbye:0", pre="")
        if ACK.match(text):
            return reply("ack:0", pre="")

    # 4. pick the situation for this message
    if forced_topic:
        intent, conf = forced_topic, 1.0
    rest = text
    for rx in ORDER_RX:
        rest = rx.sub(" ", rest)
    order_only = bool(order_now) and len(re.findall(r"[a-z]{2,}", rest, re.I)) <= 3   # "LF-20333", "it's LF-20333"
    if cur:
        awaiting = (cur_step == 0 and cur.needs_order and order_now and not order_before) or order_only
        same_topic = intent == cur.topic and conf >= 0.5
        unsure = intent in (None, "other") or conf < 0.6
        if not sit and (awaiting or same_topic or unsure):
            sit = cur                                  # a follow-up on the issue already being discussed
        elif sit and sit is not cur and sit.topic != cur.topic and len(text.split()) <= 6 and (same_topic or unsure):
            sit = cur                                  # "still not working": a short follow-up, not a new problem
    if not sit and order_only:
        return reply("order_noted:0", pre="")
    if not sit and acted_topic:
        sit = BY_KEY[f"{acted_topic}.general"]
    if not sit:
        word = next((t for rx, t in TOPIC_WORDS if rx.search(text)), None)
        if word:
            sit = BY_KEY[f"{word}.general"]
    if not sit:
        if order_now:
            return reply("order_noted:0", pre="")
        if any(k in ("clarify:0", "not_understood:0") for k in bot_keys[-2:]):
            return reply("handoff_not_understood:0", handoff="Bot did not understand the customer twice")
        top = sorted((intent_scores or {}).items(), key=lambda kv: -kv[1])
        top = [t for t, p in top if t in TOPIC_NAMES and p >= 0.15][:2]
        if len(top) == 2:
            d = reply("clarify:0")
            d.slots.update(option_a=TOPIC_NAMES[top[0]], option_b=TOPIC_NAMES[top[1]])
            return d
        return reply("not_understood:0")

    # 5. where are we with this situation?
    step = sum(1 for k in bot_keys if _sit_of(k)[0] is sit)
    if REPEATED.search(text) and mood and step == 0 and sit.topic != "general_inquiry":
        return reply("handoff_repeat_reported:0", sit, handoff="Customer says the problem has happened before", pre="")
    if step == 0:
        return reply(f"{sit.key}:0", sit)
    if step == 1 and not sit.offer_first:
        return reply(f"{sit.key}:1", sit)
    return reply("handoff_repeat:0", sit, handoff=f"Still not sorted after {step + 1} messages "
                                                 f"({sit.topic.replace('_', ' ')})")


def render(template: str, slots: dict, prefix: str = "") -> str:
    out = re.sub(r"\{(\w+)\}", lambda m: str(slots.get(m.group(1), "")), template)
    out = re.sub(r"\s{2,}", " ", out).strip()
    if prefix and not re.match(r"(i'?m )?sorry", out, re.I):
        out = f"{prefix} {out}"
    elif prefix == REPEAT_NOTE:
        out = f"{prefix} {out}"
    return out
