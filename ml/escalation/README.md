# Model 4 – Escalation prediction (Convo Intel)

Predicts, after every customer message, whether an e-commerce support conversation is likely to **escalate later**:
- 0 = no escalation
- 1 = escalation required

The prediction comes with a calibrated probability, a risk level and SHAP-based reasons. It is an XGBoost classifier that we trained on conversation-level features, which combine the outputs of Models 1–3 with conversation patterns.

```json
{"escalation_probability": 0.0149, "escalation_prediction": false, "risk_level": "medium",
 "threshold": 0.0235,
 "top_factors": ["Little positive sentiment", "Strongly negative message", "Mostly negative customer messages"]}
```

> **Read this first – the labels are weak, not real.** No available dataset records real escalation outcomes.
> The model is trained and evaluated on **rule-based weak labels** derived from real Twitter support conversations.
> Every metric below measures how well the model anticipates *those labels*, **not** real-world escalation accuracy.
> The first real-world check is the human-labelled sample in §8: on 48 test conversations labelled by the project
> owner, Model 4 agreed with the human (κ = 0.62) far better than the weak rules it was trained on did (κ = 0.13).

## 1. Datasets (`inspect_data.py` → `ml/reports/escalation/data_inspection.json`)

| Dataset | Escalation label? | Used? |
|---|---|---|
| **TWCS – Customer Support on Twitter** (2.81M tweets, 108 companies, 2017) | No | **Yes**: real multi-turn conversations with timestamps |
| Bitext Customer Support 27K | No (single-turn, synthetic) | No |
| ABCD, MultiWOZ, Taskmaster, Ubuntu Dialogue, Kaggle synthetic tickets (reviewed from their docs) | No real outcomes | No |

**Licence:** TWCS is believed to be CC BY-NC-SA 4.0 (**unverified**). If so it is non-commercial, so check before any commercial use.

**Domain filter (e-commerce):** 15 retail, marketplace and parcel accounts. Amazon makes up 47% of the conversations before the language filter (41% after), followed by Tesco, UPS, Target, Sainsbury's, M&S, Argos, Aldi, Morrisons, eBay, Walmart, Nike, Newegg, size? and MOO.
Conversations are kept only if they have one customer and one company, start with the customer, and have 2–40 tweets. That leaves 164,508 conversations.

**English only.** The `lingua` language detector runs on each whole thread, and **18,658 non-English threads (11%) are dropped**: Japanese 6,481, Spanish 4,331, French 3,143, German 2,342, Portuguese 1,543, Italian 730, Dutch 67. That leaves **145,850 conversations** (Amazon is 41%). Models 1–3 and the label rules are English-only. In a first version that kept those threads, *none* of them could ever be labelled escalated, so the model could learn "foreign-looking text means low risk". A few short English threads (emoji-only, for example) may also be dropped by mistake.

TWCS quality:
- Missing values appear only in the reply-link columns, where they are expected.
- There are 0 duplicate tweet IDs.
- About 5k customer texts repeat across threads (copy-paste complaints). They are kept, and the time-based split stops them leaking between splits.

## 2. Labelling strategy (`labels.py`)

A conversation is **weakly labelled escalated** when a message matches one of these rules:

| Rule | Who | Meaning | Conversations |
|---|---|---|---|
| C1 | customer | asks for a manager, supervisor or someone senior | 261 |
| C2 | customer | asks to speak to a human or real person | 102 |
| C3 | customer | says "escalate" or "escalation" (not "escalator") | 531 |
| C4 | customer | formal complaint, legal or regulatory threat, chargeback, consumer court | 743 |
| A1 | agent | states the case was escalated, raised, or passed to a management, specialist or complaints team | 791 |

In total, **2,390 conversations (1.64%)** are labelled escalated. The rule counts above add up to more, because one message can match several rules.

Deliberately **not** escalation, because these are routine in TWCS:
- "please DM us" (24% of threads)
- "call or chat with us"
- "I've passed your feedback on"
- agent questions such as "did you escalate…?"
- advice such as "make sure to escalate"
- churn threats

**Label audit.** Random trigger messages were reviewed with AI assistance. This is **not** a human audit.
- On the first rules, about 78% (47 of 60) were plausible escalations.
- The audit found false matches: "escalator", feedback-routing templates, agent questions, and "chat agent".
- After fixing those, a fresh sample of 50 gave about 90% (45 of 50).
- The fixed cases are unit tests in `ml/tests/test_escalation.py`.
- Recall of the rules, meaning how many real escalations they miss, is unknown. The human sheet (§8) measures it.

**Weak labels compared with real escalations.** Real company data would record actual outcomes: a ticket transferred to tier 2, a supervisor taking over, or a formal complaint opened. Our labels only see what is *written publicly* in the tweets. Escalations that happened by phone or DM are invisible to them, so many weak "0"s are probably real escalations.

## 3. Training examples and leakage control (`prepare_data.py`, `score_messages.py`, `build_features.py`)

- **Prediction point.** After every customer message, the model sees only the messages up to that point. A row is labelled 1 if the conversation escalates **later**.
- **Trigger excluded.** For escalated conversations, only prediction points *before* the first trigger message are used. The trigger text is never visible. 699 conversations whose first message is the trigger are dropped, because nothing comes before it.
- **No rule-echo features.** There are no keyword features matching the label rules, and no company or brand feature. Brand mostly encodes how each company words its replies, which would not transfer to a single store.
- **Time-based split by conversation start.**
  - train: up to 19 Nov 2017
  - validation: 19–27 Nov
  - test: 27 Nov – 3 Dec
  - No conversation spans two splits; this is enforced by a test.
- **Customer history uses the past only.** It counts the same customer's conversations that **ended before** this one started.
- **Models 1–3 never saw TWCS.** Their outputs are therefore genuinely out-of-sample, the train/serve equivalent of out-of-fold predictions. Training and serving share one scorer (`upstream.py`) and one feature function (`features.py`).
- **Compute sampling.** Scoring runs at about 55 messages per second on the M2 GPU, so the train split uses all escalated conversations plus 30,000 random others. Validation and test keep **every** conversation at the natural rate.

| split | prediction rows | of which label 1 | conversations | escalated conversations |
|---|---|---|---|---|
| train (sampled) | 60,013 | 3,255 | 31,213 | 1,213 |
| validation | 39,234 | 563 (1.43%) | 21,763 | 249 |
| test | 38,580 | 527 (1.37%) | 21,751 | 229 |

## 4. Features (`features.py`, 59 features, the same code for training and serving)

| Group | Features |
|---|---|
| **Model 1 – sentiment** | mean, max and last negative probability; mean positive probability; count and share of negative messages; negative streak at the end; trend (last − first) |
| **Model 2 – emotion** | mean and max of anger, frustration, confusion, sadness and fear; last anger, frustration and confusion; mean happiness |
| **Model 3 – intent** | first-message intent (one-hot, 12); mean and last intent confidence; number of distinct intents; intent changed; repeated-intent messages (same complaint again) |
| **Conversation** | number of customer and agent messages; mean and max message length; max share of capital letters; exclamation marks; question messages; negative messages after an agent replied; pending customer messages since the last agent reply (unresolved queries); unanswered questions; customer messages per hour |
| **Temporal** | minutes since start; whether the agent has replied yet; minutes since the last agent response; first-response delay; max and mean agent delay; customer messages in the last 60 minutes |
| **History** | previous conversations and previous escalations of this customer |

## 5. Model selection and training (`train.py`)

- **Tuning.** Each model family was tuned with **5-fold GroupKFold on train** (grouped by conversation), scored by PR-AUC. The configurations tried were 4 for LR, 8 for RF and 16 for XGBoost.
- **Training weights.** Each row is weighted by 1 / (prediction points in its conversation), so every conversation counts once. Class imbalance is handled by `class_weight="balanced"` for LR and RF, and `scale_pos_weight` for XGBoost.

| Candidate | CV PR-AUC (train, ~5% positive) | Val PR-AUC | Val ROC-AUC |
|---|---|---|---|
| Logistic Regression | 0.115 | 0.036 | 0.717 |
| Random Forest | 0.119 | 0.033 | 0.724 |
| **XGBoost (selected)** | 0.123 | 0.032 | 0.730 |

**Selection rule:** highest validation PR-AUC, with XGBoost (the planned primary model) kept if it is within 0.01 of the best. LR leads by 0.003 on validation, which is inside the 0.01 margin, so XGBoost was kept. On the test set XGBoost and LR tie (PR-AUC 0.033, ROC-AUC 0.710); RF is 0.030.
XGBoost suits this structured, mixed-scale tabular data:
- it handles non-linear interactions, such as "negative *and* no reply for hours", and skewed counts and durations
- it needs no scaling
- it has exact, fast SHAP explanations through TreeExplainer

Best parameters: 400 trees, depth 3, learning rate 0.06, min_child_weight 20, subsample 0.9, colsample 0.9, lambda 5.

- **Calibration.** Train negatives were sub-sampled, so the raw probabilities over-state risk. A Platt (sigmoid) calibration was fitted on validation, at the natural 1.2% rate.
- **Threshold.** It was chosen on validation, *not* left at 0.5: **0.0235**, the value that maximises F2 (recall weighted twice as much as precision).
- **Risk levels:**
  - high ≥ 0.0235
  - medium ≥ 0.0081 (the validation 90%-recall point)
  - low otherwise
- **Tracking:** MLflow experiment `model4-escalation`.

## 6. Results on the held-out test week (real numbers, `ml/artifacts/escalation/metrics.json`)

| Metric (prediction-point level, n = 38,580, 1.37% positive) | At threshold 0.0235 | At 0.5 |
|---|---|---|
| Accuracy | 0.798 | 0.986 (predicts nobody escalates) |
| Precision | **0.032** | 0.0 |
| Recall | **0.467** | 0.0 |
| ROC-AUC | **0.710** | |
| PR-AUC | **0.033** (random = 0.014) | |

Confusion matrix at the threshold (rows = weak label, columns = prediction):
`[[30541, 7512], [281, 246]]` (also saved as `confusion_test.png`).

**Conversation level** (flagged at any customer message before the trigger): recall 0.44, precision 0.025, ROC-AUC 0.699.

**Recall by type of escalation** (test conversations): agent escalation 0.38 (n = 120), manager request 0.52 (23), "escalate" 0.51 (35), formal or legal threat 0.48 (46), human request 0.60 (only 5).

**The risk levels are meaningfully ordered:**

| level | share of test prediction points | observed weak-escalation rate |
|---|---|---|
| low | 32% | 0.35% |
| medium | 48% | 1.28% |
| high | 20% | **3.17%**, which is 9.0× the low tier |

**Ablation (validation PR-AUC)** – do Models 1–3 help?

| features | PR-AUC |
|---|---|
| all features | 0.032 |
| Model 1–3 outputs only | 0.028 |
| conversation and temporal only | 0.027 |
| length only (number of messages and duration) | 0.019 |
| random baseline | 0.014 |

The sentiment, emotion and intent outputs carry most of the signal; combined with the conversation features they do best.

**Before and after the English-only filter:**

| test metric | with non-English threads | English only |
|---|---|---|
| ROC-AUC | 0.733 | 0.709 |
| PR-AUC (base rate) | 0.033 (0.012) | 0.035 (0.014) |
| recall / precision at threshold | 0.43 / 0.030 | 0.38 / 0.033 |

ROC-AUC fell because part of the old score came from easy non-English negatives the model could spot by their look alone.

**After the Model 3 @-mention fix (2026-12-09).** Model 3 had been labelling tweets that start with an @-mention as `account_access` (see `ml/intent/README.md`). Its outputs were recomputed for all 137,827 messages (`rescore_intent.py`; 34,579 changed topic) and Model 4 was retrained, so it trains on the same topic outputs it receives when serving:

| test metric | English only, before fix | after fix (current) |
|---|---|---|
| ROC-AUC | 0.709 | 0.710 |
| PR-AUC (base rate) | 0.035 (0.014) | 0.033 (0.014) |
| threshold (chosen on validation) | 0.0265 | 0.0235 |
| recall / precision at threshold | 0.38 / 0.033 | 0.47 / 0.032 |

Ranking quality is unchanged; the lower validation-chosen threshold trades accuracy for recall. The "after fix" numbers are the ones reported throughout this README. The previous artifacts are kept in `ml/artifacts/escalation_en_before_intentfix/`.

### What this means (honestly)

- Against the weak labels the model ranks conversations better than chance (ROC-AUC 0.71), and its risk levels separate low from high risk (9×). As a **triage and prioritisation signal** it is useful.
- Against the weak labels, as a **yes/no alarm** it looks weak: to catch 47% of the conversations that later escalate, about 30 are flagged for each real one (precision 3.2%). Part of that is label noise: the human sample in §8 found the rules themselves are wrong about half the time.
- Reasons this is hard:
  - The labels are noisy and incomplete. Escalations by DM or phone are invisible, so many "0"s are probably escalations.
  - Most conversations are 1–3 tweets, so there is little history *before* the trigger.
  - Many escalations happen at the second or third message.
- A hand-written live chat that demanded a manager scored only **medium (1.5%)**. The supervisor alert still fired, because the explicit-request rule is separate from the model (see `backend/README.md`). The model was not adjusted to make examples look better.

## 7. Explainability (SHAP)

`evaluate.py` runs TreeExplainer on test rows (all positives + 3,000 negatives). It saves:
- `shap_beeswarm.png` and `shap_bar.png`
- `shap_importance.csv`
- the top 15 features in `metrics.json`

**Top global factors** (mean |SHAP|):
1. longest customer message (higher → more risk)
2. first intent = "other" (lowers risk)
3. positive sentiment (lowers risk)
4. strongest negative message (↑)
5. confusion (lowers risk)
6. mean negative sentiment (↑)
7. mean message length (↑)
8. intent confidence (lowers risk)
9. peak frustration (↑)
10. happiness (lowers risk)

**Per prediction**, `top_factors` lists the 3 features with the largest *positive* SHAP values for that conversation. A factor is shown only if its wording is **true** for the conversation. "High" and "long" phrases need a value above the training 75th percentile; for example, "Long response delays" needs a wait of more than about 20 minutes, and "High anger probability" needs anger above 14%. "Little" phrases need a value below the training median. Without this rule, SHAP can push the score up on a feature whose phrase would be false.

**These factors are associations learned from weak labels, not causes.** "High frustration probability" means the model's score rose with frustration on this data. It does not mean frustration caused an escalation.

## 8. Human evaluation (`human_agreement.py` → `ml/reports/escalation/human_agreement.json`)

**What was labelled.** The project owner labelled **50 English conversations from the held-out test week**: 25 the rules call escalated and 25 they don't, shown shuffled and blind (`data/labeling/label_50_chats.html`). The question was "did this customer's problem need to go beyond the normal support reply?" 2 were skipped, so **48** are used (22 yes, 26 no). Answers: `data/labeling/m4_label50_answers.txt`; per-conversation results: `data/labeling/m4_label50_scored.csv`.

| compared with the human labels (n = 48) | agreement | Cohen's κ | precision (95% CI) | recall (95% CI) |
|---|---|---|---|---|
| weak-label rules | 0.56 | 0.13 | 0.52 (0.34–0.70) | 0.59 (0.39–0.77) |
| **Model 4** (any message ≥ threshold) | **0.81** | **0.62** | **0.84** (0.62–0.95) | **0.73** (0.52–0.87) |

Model 4's ROC-AUC is **0.86 against the human labels**, against 0.57 on the weak labels for the same 48 conversations.

**Which rules are wrong.** The agent-side rule A1 ("agent says it escalated/passed on/raised") was confirmed by the human in only **4 of 14** cases (29%, CI 12–55%). The customer-side rules C1–C4 were confirmed in **9 of 11** (82%, CI 52–95%). The difference is unlikely to be chance (Fisher's exact p = 0.015). A1 mostly fires on routine replies such as "I've passed this feedback on". In addition, **9 of 23** rule-negative conversations were judged escalation-worthy by the human (repeated failed deliveries, angry complaints with no escalation keyword), so the rules also miss many real cases.

**What this means, carefully.**
- The sample is small, balanced 50/50 (the real rate is about 1.4%), and labelled by one person. The precision/recall above describe this sample, not production.
- Even so, the model, which reads anger, frustration and negativity, matches a human's idea of escalation much better than its own training labels do. The low precision in §6 is largely a property of the noisy labels, not only of the model.
- **Next step it supports:** drop A1 from the label rules (or require a customer-side signal with it) and retrain. That is a label-definition change and should be re-checked against a fresh human sample.

The full 300-conversation blind sheet (`data/labeling/m4_human_eval.csv`, scored by `human_eval.py`) remains available for a larger check.

## 9. Inference and serving

```python
from ml.escalation.predict import EscalationPredictor     # import this BEFORE xgboost in your app
p = EscalationPredictor()                                   # device="mps"/"cuda" for Models 1-3 if wanted
p.predict({"messages": [
    {"role": "customer", "text": "Where is my parcel?", "timestamp": "2026-12-09T10:00:00Z"},
    {"role": "agent", "text": "Sorry! Can you DM us the order number?", "timestamp": "2026-12-09T10:20:00Z"},
    {"role": "customer", "text": "Sent it an hour ago. Still nothing!!", "timestamp": "2026-12-09T11:30:00Z"}],
  "customer_history": {"previous_conversations": 1, "previous_escalations": 0}})
```

```bash
ml/.venv/bin/python -m ml.escalation.predict conversation.json --details   # or '-' to read stdin
```

- **Scoring point.** The prediction is for the conversation as of its **latest customer message**; later agent messages are ignored. This matches training.
- **No double scoring.** A customer message can carry `model_outputs` with the native Model 1–3 outputs (sentiment with `scores`, emotion, intent), so the FastAPI backend does not run them twice. Missing outputs are computed with Models 1–3. Both routes give the same result, which is tested.
- **Errors.** Invalid input raises `ValueError` (in the CLI: exit code 2 and a JSON error on stderr).
- **`details=True`** adds each factor's feature value and SHAP contribution, plus `shap`: the 12 largest contributions in both directions, with neutral feature names. The console's "Why this score" chart uses these.
- **Serving caveat (important).** On macOS, PyTorch (Models 1–3) and XGBoost each ship their own OpenMP library, and the process segfaults if XGBoost's loads first.
  - `predict.py` loads PyTorch first and starts XGBoost single-threaded.
  - If an app imports `xgboost` before `ml.escalation.predict`, it now gets a clear `ImportError` instead of a segfault.
  - Both behaviours are covered by regression tests.

**Artifacts** in `ml/artifacts/escalation/`:
- `model.joblib`: the sklearn pipeline with the XGBoost model
- `xgboost_model.json`: a portable copy of the booster
- `feature_names.json`: the feature order
- `config.json`: threshold, risk levels, Platt calibration, training medians and 75th percentiles, all candidates and their CV results
- `metrics.json`
- `confusion_test.png`
- `shap_*.png` and `shap_importance.csv`
- `candidate_{logreg,random_forest,xgboost}.joblib`

## 10. Reproduce

```bash
ml/.venv/bin/python -m ml.escalation.inspect_data
ml/.venv/bin/python -m ml.escalation.prepare_data          # threads, weak labels, time split (~40 s)
ml/.venv/bin/python -m ml.escalation.score_messages        # Models 1-3 on 150k messages (~55 min on M2, resumable)
ml/.venv/bin/python -m ml.escalation.build_features
ml/.venv/bin/python -m ml.escalation.train                 # CV tuning + selection + calibration + threshold
ml/.venv/bin/python -m ml.escalation.evaluate              # test metrics, ablations, SHAP
ml/.venv/bin/python -m pytest ml/tests/test_escalation.py
```

Run the steps as separate processes, as shown. Do not train XGBoost in a process that has already loaded PyTorch.

## 11. Limitations and retraining with real company data

- **Weak labels.** Precision is about 90% in my audit; recall is unknown. Real escalations by DM or phone are invisible. Metrics are agreement with the rules, not real accuracy.
- **Domain.** 2017 public English tweets, dominated by Amazon (41%). A store's own chat is private, longer and differently phrased.
- **Low precision at useful recall.** Use the risk *level* and ranking to prioritise conversations for a supervisor, not as an automatic hand-off.
- **Upstream errors propagate.** Models 1–3 have their own limitations (see their READMEs).
- **Retraining plan:**
  1. Log every live conversation with the Model 1–3 outputs at each message.
  2. Record the **real outcome**: transferred to a human or tier 2, supervisor involved, complaint filed, refund override. Record it from the ticketing system, not from text rules.
  3. After a few thousand conversations, retrain on the real outcomes with the same pipeline: the same features, a time-based split, calibration and threshold on validation.
  4. Keep the weak-label model only as a cold-start baseline.
  5. Re-check calibration and the threshold monthly, because escalation rates drift with season and staffing.
