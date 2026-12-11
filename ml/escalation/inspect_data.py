"""Dataset inspection for Model 4. Writes ml/reports/escalation/data_inspection.json.

Question answered: does any available dataset contain REAL escalation outcomes? (Answer: no - see report.)
"""
from __future__ import annotations

import json

import pandas as pd

from ml.escalation.common import REPORTS, ROOT, TWCS_CSV

BITEXT = ROOT.parent / "Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv"
OTHER_KNOWN = {  # reviewed from their documentation, NOT downloaded or verified locally
    "ABCD (ASAPP Action-Based Conversations)": "multi-turn e-commerce support with agent actions; no escalation "
                                                "outcome field",
    "MultiWOZ / Taskmaster / Schema-Guided Dialogue": "task-oriented booking dialogues, no support escalation",
    "Ubuntu Dialogue Corpus": "technical help chats, no escalation labels",
    "Kaggle 'Customer Support Ticket Dataset'": "synthetic tickets with priority/status fields; synthetic, "
                                                "not real escalation outcomes",
}


def main() -> None:
    rep: dict = {}
    df = pd.read_csv(TWCS_CSV, dtype={"author_id": str, "response_tweet_id": str})
    rep["twcs"] = {
        "path": str(TWCS_CSV), "rows": len(df), "columns": list(df.columns),
        "dtypes": {c: str(t) for c, t in df.dtypes.items()},
        "missing_values": {k: int(v) for k, v in df.isna().sum().items()},
        "missing_explained": "response_tweet_id empty = nobody replied; in_response_to_tweet_id empty = thread start",
        "duplicate_tweet_ids": int(df.tweet_id.duplicated().sum()),
        "duplicate_texts": int(df.text.duplicated().sum()),
        "inbound_share": float(df.inbound.mean()),
        "companies": int(df[~df.inbound].author_id.nunique()),
        "date_range": [str(pd.to_datetime(df.created_at, format="%a %b %d %H:%M:%S %z %Y").min()),
                       str(pd.to_datetime(df.created_at, format="%a %b %d %H:%M:%S %z %Y").max())],
        "has_escalation_label": False,
        "label_columns_found": [c for c in df.columns if any(k in c.lower() for k in ("escal", "label", "outcome"))],
        "licence": "Kaggle 'Customer Support on Twitter' (ThoughtVector); believed CC BY-NC-SA 4.0 - UNVERIFIED, "
                   "non-commercial terms would restrict commercial use",
        "suitability": "Real multi-turn customer<->company conversations with timestamps: suitable for "
                       "conversation-level features. No escalation outcome -> weak labels required.",
    }
    b = pd.read_csv(BITEXT)
    rep["bitext_customer_support_27k"] = {
        "rows": len(b), "columns": list(b.columns), "missing_values": {k: int(v) for k, v in b.isna().sum().items()},
        "duplicate_instructions": int(b.instruction.duplicated().sum()),
        "has_escalation_label": False,
        "contact_human_agent_rows": int((b.intent == "contact_human_agent").sum()),
        "suitability": "Single-turn synthetic request/response pairs: no conversations, no timestamps, no outcome. "
                       "Not usable for conversation-level escalation. (Its 'contact_human_agent' intent is a "
                       "single-message request type, not an escalation outcome.)",
    }
    rep["other_public_datasets_reviewed_not_downloaded"] = OTHER_KNOWN
    rep["conclusion"] = ("No available dataset contains real historical escalation outcomes. Model 4 is trained on "
                         "TWCS e-commerce conversations with documented WEAK labels (ml/escalation/labels.py). "
                         "Metrics measure agreement with those weak labels, not real-world escalation accuracy.")
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "data_inspection.json").write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
