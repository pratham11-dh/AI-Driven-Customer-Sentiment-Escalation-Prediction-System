"""Model 3 label space and the documented source -> target intent mapping.

MAPPING RULE: a source intent maps to the target whose support queue would
handle it (routing by topic). Questions about a policy or fee for an action go
to that action's intent (e.g. refund policy -> refund_request). A source intent
is DROPPED when it is ambiguous (could belong to several targets) or belongs to
a domain that does not exist in our product (banking transfers, top-ups, ATMs).
Every source intent not listed below is dropped.
"""
from __future__ import annotations

INTENTS = ["refund_request", "order_cancellation", "order_tracking", "payment_issue", "product_complaint",
           "technical_support", "account_access", "subscription_issue", "delivery_issue", "general_inquiry",
           "return_replacement", "other"]

# ---- Bitext Customer Support 27K (e-commerce)
BITEXT_CS = {
    "get_refund": "refund_request", "track_refund": "refund_request", "check_refund_policy": "refund_request",
    "cancel_order": "order_cancellation", "check_cancellation_fee": "order_cancellation",
    "track_order": "order_tracking",
    "payment_issue": "payment_issue", "check_invoice": "payment_issue", "get_invoice": "payment_issue",
    "complaint": "product_complaint",
    "recover_password": "account_access", "registration_problems": "account_access",
    "create_account": "account_access", "edit_account": "account_access", "switch_account": "account_access",
    "delete_account": "account_access",
    "newsletter_subscription": "subscription_issue",
    "delivery_period": "delivery_issue", "delivery_options": "delivery_issue",
    "change_shipping_address": "delivery_issue", "set_up_shipping_address": "delivery_issue",
    "contact_customer_service": "general_inquiry", "contact_human_agent": "general_inquiry",
    "check_payment_methods": "general_inquiry", "place_order": "general_inquiry", "change_order": "general_inquiry",
    # dropped: review (product feedback; can be praise or complaint)
}

# ---- Bitext Retail eCommerce (46 intents)
BITEXT_ECOM = {
    "request_refund": "refund_request", "refund_status": "refund_request", "refund_policy": "refund_request",
    "cancel_order": "order_cancellation",
    "track_order": "order_tracking", "track_delivery": "order_tracking",
    "payment_issue": "payment_issue", "request_invoice": "payment_issue",
    "product_issue": "product_complaint",
    "technical_issue": "technical_support", "use_app": "technical_support",
    "recover_password": "account_access", "change_account": "account_access", "close_account": "account_access",
    "open_account": "account_access",
    "delivery_issue": "delivery_issue", "delivery_time": "delivery_issue", "damaged_delivery": "delivery_issue",
    "missing_item": "delivery_issue", "wrong_item": "delivery_issue",
    "return_product": "return_replacement", "return_product_in_store": "return_replacement",
    "return_product_online": "return_replacement", "exchange_product": "return_replacement",
    "exchange_product_in_store": "return_replacement", "return_policy": "return_replacement",
    "customer_service": "general_inquiry", "human_agent": "general_inquiry", "payment_methods": "general_inquiry",
    "availability": "general_inquiry", "availability_in_store": "general_inquiry",
    "availability_online": "general_inquiry", "product_information": "general_inquiry",
    "store_location": "general_inquiry", "store_opening_hours": "general_inquiry", "sales_period": "general_inquiry",
    "shipping_costs": "general_inquiry", "order_history": "general_inquiry", "change_order": "general_inquiry",
    "add_product": "general_inquiry", "remove_product": "general_inquiry",
    # dropped: pay (mixes "pay" and "make transfers"), submit_feedback, submit_product_feedback,
    # submit_product_idea, request_right_to_rectification (GDPR request; no target)
}

# ---- Bitext Media: only the SUBSCRIPTION category is used (fills subscription_issue).
BITEXT_MEDIA = {i: "subscription_issue" for i in
                ["cancel_subscription", "change_subscription", "free_trial", "premium_subscription",
                 "renew_subscription", "subscribe", "subscription", "subscription_prices"]}
MEDIA_EXCLUDE_REGEX = r"\baccount\b"   # "delete my account" rows conflict with account_access

# ---- BANKING77: only intents with a clear e-commerce equivalent (natural, human-written text)
BANKING77 = {
    "Refund_not_showing_up": "refund_request", "request_refund": "refund_request",
    "declined_card_payment": "payment_issue", "transaction_charged_twice": "payment_issue",
    "card_payment_not_recognised": "payment_issue", "extra_charge_on_statement": "payment_issue",
    "pending_card_payment": "payment_issue", "reverted_card_payment?": "payment_issue",
    "card_payment_fee_charged": "payment_issue", "direct_debit_payment_not_recognised": "payment_issue",
    "card_not_working": "payment_issue",
    "passcode_forgotten": "account_access", "unable_to_verify_identity": "account_access",
    "edit_personal_details": "account_access", "terminate_account": "account_access",
    # all other 62 intents dropped: banking-specific (transfers, top-ups, ATM, FX, card ordering)
}

# ---- CLINC150 (plus): three intents map to targets; out-of-scope + clearly unrelated
# assistant intents (travel, kitchen, small talk, ...) become "other".
CLINC_TO_TARGET = {"order_status": "order_tracking", "card_declined": "payment_issue",
                   "account_blocked": "account_access"}
# Never used as "other": finance / credit-card / shopping intents that overlap our targets.
CLINC_EXCLUDE = {
    "transfer", "transactions", "balance", "freeze_account", "pay_bill", "bill_balance", "bill_due", "interest_rate",
    "routing", "min_payment", "order_checks", "pin_change", "report_fraud", "spending_history", "credit_score",
    "report_lost_card", "credit_limit", "rewards_balance", "new_card", "application_status", "international_fees",
    "apr", "redeem_rewards", "credit_limit_change", "damaged_card", "replacement_card_duration",
    "improve_credit_score", "expiration_date", "exchange_rate", "direct_deposit", "income", "taxes",
    "order", "cancel", "shopping_list", "shopping_list_update", "user_name", "change_user_name",
    "insurance", "insurance_change", "w2", "rollover_401k", "payday", "account_blocked", "card_declined",
    "order_status",
}

PLACEHOLDERS = {  # Bitext template slots -> realistic values (applied before cleaning)
    "order number": "ORD-48213", "invoice number": "INV-77120", "person name": "Alex", "name": "Alex",
    "refund amount": "$45", "currency symbol": "$", "delivery city": "Chicago", "delivery country": "Canada",
    "account type": "premium", "account category": "personal", "email address": "alex@example.com",
    "tracking number": "1Z999AA10123456784", "store location": "the downtown store",
    "customer support phone number": "our support line", "company website url": "our website",
    "website url": "our website", "support email address": "our support email",
}
