"""Shared paths and constants for Model 4 (escalation prediction)."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TWCS_CSV = ROOT.parent / "archive/twcs/twcs.csv"
DATA = ROOT / "data/processed/escalation"
REPORTS = ROOT / "ml/reports/escalation"
ART = ROOT / "ml/artifacts/escalation"
MLFLOW_URI = f"sqlite:///{ROOT / 'ml/mlflow.db'}"
EXPERIMENT = "model4-escalation"
SEED = 42

# Target domain is e-commerce support: retail, marketplace and parcel-delivery accounts in TWCS.
RETAIL_COMPANIES = ["AmazonHelp", "Tesco", "sainsburys", "UPSHelp", "AskTarget", "ArgosHelpers", "marksandspencer",
                    "Morrisons", "AskeBay", "AldiUK", "Walmart", "NikeSupport", "NeweggService", "sizehelpteam", "MOO"]
MAX_THREAD_MESSAGES = 40   # longer threads (0.3%) are mostly multi-issue chains; excluded

# Time-based split on conversation start (no conversation spans two splits).
SPLIT_FRACTIONS = {"train": 0.70, "validation": 0.15, "test": 0.15}
