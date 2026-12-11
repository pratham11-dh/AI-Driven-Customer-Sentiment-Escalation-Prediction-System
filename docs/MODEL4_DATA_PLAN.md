# Model 4 (Escalation): dataset inspection and preprocessing plan

Written before any training code was run, as the project brief requires. The final numbers are in `ml/escalation/README.md`.

## 1. What was inspected (`ml/escalation/inspect_data.py` → `ml/reports/escalation/data_inspection.json`)

| Dataset | Structure | Escalation label? | Verdict |
|---|---|---|---|
| **TWCS** (Customer Support on Twitter, 2.81M tweets, 108 company accounts, mostly Oct–Dec 2017) | Tweets linked by reply IDs, giving real multi-turn customer↔company conversations with timestamps | **No**; no label or outcome column | **Use**, with weak labels |
| Bitext Customer Support 27K | 26,872 single-turn synthetic requests and responses | No. 999 rows of intent `contact_human_agent` are a single-message request type, not an outcome | Not usable: no conversations and no time |
| ABCD, MultiWOZ, Taskmaster, Ubuntu Dialogue, Kaggle synthetic tickets | Reviewed from their documentation only (not downloaded) | No real escalation outcome | Not usable |

TWCS quality checks:
- Missing values occur only in the reply-link columns, where they are expected (thread starts and tweets with no reply).
- There are 0 duplicate tweet IDs and 29k duplicate texts (spam and copy-paste); 4,992 customer texts repeat across retail threads.
- The licence is believed to be CC BY-NC-SA 4.0, but this is **unverified**. Non-commercial terms would restrict commercial use.

**Conclusion:** no available dataset contains real historical escalation outcomes. We therefore build **weak labels** and say so everywhere. Metrics measure agreement with the weak labels, not real-world accuracy.

## 2. Domain filter

The target domain is e-commerce support (owner's decision, 2026-12-09). We keep 15 retail, marketplace and parcel accounts: AmazonHelp, Tesco, sainsburys, UPSHelp, AskTarget, ArgosHelpers, marksandspencer, Morrisons, AskeBay, AldiUK, Walmart, NikeSupport, NeweggService, sizehelpteam and MOO.

A conversation is a connected reply thread. It is kept only if it:
- has exactly one customer and one company account,
- starts with the customer, and
- has 2–40 tweets.

This keeps **164,508 conversations**.

## 3. Weak-label strategy (`ml/escalation/labels.py`)

A conversation is labelled *escalated* if any message matches one of these rules:
- **C1**: the customer asks for a manager or supervisor
- **C2**: the customer asks for a human or real person
- **C3**: the customer says escalate or escalation
- **C4**: the customer makes a formal complaint, a legal or regulatory threat, or a chargeback
- **A1**: the agent states the case was escalated, raised, or passed to a management, specialist or complaints team

These are deliberately **not** escalations, because they are routine in TWCS:
- "DM us" (24% of threads)
- "call or chat with us"
- "passed your feedback on"
- agent questions such as "did you escalate…?"
- churn threats

**Audit:** I read random samples of the matched trigger messages myself. Precision was about 78% on the first draft of the rules (13 of 60 wrong). After fixing the errors found, a fresh sample of 50 gave about 90% (45 of 50 plausible). The errors fixed were "escalator", template feedback routing, agent questions and the phrase "chat agent". This audit was an AI-assisted review, **not** a human labelling pass.

The weak label rate is about 1.5%: 2,428 conversations.

**Human check:** `ml/escalation/human_eval.py make` creates a blind sheet of 300 test conversations for the project owner to label. `score` then reports the weak-label precision and miss rate, and the model's agreement with the human labels.

## 4. Leakage controls

- **Prediction point.** Each customer message is a prediction point. Features use only messages up to that point.
- **Label trigger never visible.** For escalated conversations, only prediction points *before* the first trigger message are used. 713 conversations whose first message is the trigger are dropped, because nothing comes before it.
- **No rule-echo features.** There are no keyword features that echo the label rules, and no company feature.
- **Time-based split by conversation start.** Train (to 19 Nov 2017), validation (19–27 Nov), test (27 Nov – 3 Dec). No conversation spans two splits.
- **Customer history uses the past only.** It counts only the same customer's conversations that ended before this one started.
- **Upstream models are out-of-sample.** Models 1–3 never saw TWCS, so their outputs here are the train/serve-consistent equivalent of out-of-fold predictions. The 400 TWCS tweets used in Model 3's reality check were unlabelled and never trained on.

## 5. Sampling

- **Validation and test:** every conversation is kept, at the natural rate. Calibration, threshold and metrics are all computed there.
- **Train:** all escalated conversations plus 30,000 random non-escalated ones. This is a compute budget for Model 1–3 scoring at about 55 messages per second on the Mac GPU. Class weights handle the imbalance, and Platt calibration on validation restores realistic probabilities.

## 6. Models and evaluation plan

- **Candidates:** Logistic Regression, Random Forest and XGBoost.
- **Tuning:** 5-fold GroupKFold on train (grouped by conversation), scored by PR-AUC.
- **Selection:** on validation, by PR-AUC. XGBoost is preferred if within 0.01 of the best.
- **Calibration and threshold:** Platt calibration on validation, then the threshold that maximises F2 (favouring recall).
- **Test:** scored once. Metrics: accuracy, precision, recall, F1, F2, ROC-AUC, PR-AUC, Brier score and the confusion matrix, at both prediction-point and conversation level, plus recall per rule.
- **Ablations:** conversation features only, Model 1–3 outputs only, and conversation length only.
- **SHAP:** TreeExplainer for global importance and for per-prediction top factors, worded as associations, not causes.
