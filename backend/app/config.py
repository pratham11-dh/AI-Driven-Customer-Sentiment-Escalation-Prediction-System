"""Settings for the Convo Intel backend. Override with environment variables."""
from __future__ import annotations

import os
import secrets
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("CONVO_DATA_DIR", ROOT / "data/app"))
DATA_DIR.mkdir(parents=True, exist_ok=True)
DB_URL = os.environ.get("CONVO_DB_URL", f"sqlite:///{DATA_DIR / 'convo_intel.db'}")
FRONTEND_DIST = ROOT / "frontend/dist"
ESCALATION_ARTIFACTS = Path(os.environ.get("CONVO_ESCALATION_DIR", ROOT / "ml/artifacts/escalation"))

# Device for Models 1-3 ("mps", "cuda", "cpu"). None = each predictor's own default.
DEVICE = os.environ.get("CONVO_DEVICE") or None
# Set CONVO_FAKE_MODELS=1 to run the API without loading any model (tests of routing/auth only).
FAKE_MODELS = os.environ.get("CONVO_FAKE_MODELS") == "1"

TOKEN_TTL_HOURS = 12


def _secret() -> str:
    if os.environ.get("CONVO_SECRET"):
        return os.environ["CONVO_SECRET"]
    f = DATA_DIR / ".secret"
    if not f.exists():
        f.write_text(secrets.token_hex(32))
        f.chmod(0o600)
    return f.read_text().strip()


SECRET = _secret()

STORE_NAME = "Larkfield"          # fictional e-commerce store used by the demo chatbot
