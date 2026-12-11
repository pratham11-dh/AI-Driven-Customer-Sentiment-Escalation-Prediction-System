# AI-Driven Customer Sentiment & Escalation Prediction System

An e-commerce customer-support system built around **four machine-learning models that I fine-tuned and trained myself**. It reads every customer message, works out the customer's mood and what they want, predicts which conversations are likely to escalate, and alerts a supervisor before they do. An offline chatbot, **Larkfield**, answers customers without any paid LLM API.

**Stack:** PyTorch · Hugging Face Transformers (DistilBERT, RoBERTa) · XGBoost · SHAP · MLflow · FastAPI · SQLAlchemy/SQLite · WebSockets · React + TypeScript (Vite) · Motion · Recharts

## The four models

| # | Task | Model | Data | Test result (held-out test set) |
|---|---|---|---|---|
| 1 | Sentiment (positive / neutral / negative) | DistilBERT, fine-tuned | TweetEval Sentiment | accuracy 0.682, **macro F1 0.682** (TF-IDF baseline 0.628) |
| 2 | Emotion, multi-label (anger, frustration, sadness, fear, gratitude, joy, confusion, neutral) | RoBERTa-base, fine-tuned | GoEmotions (mapped) | **macro F1 0.668**, micro F1 0.743, macro ROC-AUC 0.938 |
| 3 | Intent (12 support topics) | RoBERTa-base, fine-tuned (beat DistilBERT on validation) | BANKING77, CLINC150, Bitext customer-support sets | macro F1 0.996 overall; **0.985 on the human-written subset** |
| 4 | Escalation prediction | XGBoost, calibrated, with SHAP explanations | Customer Support on Twitter (TWCS), conversation-level features built from Models 1–3 | ROC-AUC 0.710, PR-AUC 0.033 (base rate 0.014) |

**Notes on the results:**
- **Model 3:** about 78% of its test data is template-generated, so the human-written figure (0.985) is the honest one.
- **Model 4:** trained on *weak labels*, i.e. rules for "the customer asked for a manager or threatened to complain". I labelled 48 conversations by hand to check it: it agreed with my labels much better than the rules did (Cohen's κ 0.62 vs 0.13).

None of these figures are real-world accuracy claims; every model's README lists its limitations.

**Engineering practices:**
- Each dataset was inspected and its licence checked before training.
- Leakage-safe splits: template-grouped for Bitext; grouped by conversation and split by time for TWCS.
- Independent test sets, each scored once at the end.
- Hyper-parameters tuned on validation only.
- Experiments tracked with MLflow.
- Probability calibration and a decision threshold chosen on validation for Model 4.

## The application

- **`/chat`, the customer chat (Larkfield):**
  - an offline conversation manager (`backend/app/dialogue.py`) with about 50 situation rules, guided by Model 3, plus memory of the order number and earlier answers, tone from Models 1–2, and hand-over rules;
  - a case-details panel where every field (order number, case reference, issue, amounts) copies with one click, plus suggested-reply chips;
  - topic accuracy 99.32% on Model 3's 6,737-message test split.
- **`/console`, the support console:**
  - a live queue with each message's sentiment, emotion and intent, and the escalation risk with SHAP reasons;
  - alerts, and sentiment trends by team and agent;
  - a model report card.
- **`/coach`, human-in-the-loop coaching:** a tutor role-plays 50 e-commerce scenarios and scores each reply. Larkfield learns which wording works (UCB1 bandit over a reply bank) and accepts topic corrections.

## Repository layout

```
ml/            training, evaluation and prediction code for the four models (each folder has a README)
ml/reports/    real metrics, data-inspection and preprocessing logs
ml/artifacts/  small artifacts: XGBoost model, tokenizers, configs, SHAP plots (large weights are not in git)
backend/       FastAPI app, inference worker, chatbot, coaching, tests
frontend/      React + TypeScript pages: chat, console, coach
colab/         notebooks used to train Model 3 on a cloud GPU
docs/          architecture and the Model 4 data plan
data/labeling/ the 50-conversation human labelling set for Model 4
```

## Running it

The fine-tuned transformer weights (about 2.7 GB) are not in this repository. Re-create them with the training commands in `ml/<model>/README.md`; datasets are downloaded and prepared by each model's `prepare_data.py`.

```bash
python3 -m venv ml/.venv && ml/.venv/bin/pip install -r ml/requirements.txt
cd frontend && npm install && npm run build && cd ..
ml/.venv/bin/python -m backend.seed --reset          # demo staff accounts and replayed history
ml/.venv/bin/python -m uvicorn backend.app.main:app --port 8000
```

Then open http://localhost:8000/chat, http://localhost:8000/console or http://localhost:8000/coach. The demo staff password is set in `backend/seed.py` and is for local use only. Full details are in [backend/README.md](backend/README.md).

```bash
ml/.venv/bin/python -m pytest backend/tests/test_api.py backend/tests/test_coaching.py backend/tests/test_dialogue.py
```

## Data sources and licences

- **TweetEval:** CC BY 3.0 annotations; the tweet text is also subject to X/Twitter terms.
- **GoEmotions:** Apache 2.0.
- **BANKING77 and CLINC150:** CC BY.
- **Bitext:** CDLA-Sharing-1.0.
- **TWCS:** believed to be CC BY-NC-SA 4.0 (non-commercial; unverified).
- **React Bits components** (`frontend/src/vendor/reactbits`): MIT + Commons Clause.

Raw datasets are not redistributed here. "Larkfield" is a fictional store, and team and agent names are made up.
