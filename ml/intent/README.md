# Model 3 – Intent classification (Convo Intel)

Classifies a customer message into **12 intents**:

> refund_request, order_cancellation, order_tracking, payment_issue, product_complaint, technical_support, account_access, subscription_issue, delivery_issue, general_inquiry, return_replacement, other

It is a `roberta-base` checkpoint fine-tuned by us, selected over DistilBERT on validation. No pre-fine-tuned intent model was used.

```json
{"intent": "delivery_issue", "confidence": 0.9995, "all_intents": {"refund_request": 0.0001, "...": "...", "other": 0.0001}}
```

`all_intents` is a softmax over all 12 intents and sums to 1.

## 1. Datasets: why these, and how they are combined

No single public dataset covers all 12 intents. Following the brief "do not blindly combine unrelated datasets", **each source intent was mapped by hand**, and only intents with an unambiguous e-commerce support meaning were kept.

| Source | Licence | Role | Rows used (train/val/test) |
|---|---|---|---|
| **Bitext Customer Support 27K** (local file in `~/Downloads`) | CDLA-Sharing-1.0 | core e-commerce intents | 8,773 / 1,489 / 1,767 |
| **Bitext Retail eCommerce** (downloaded) | CDLA-Sharing-1.0 | returns/replacements, technical support, delivery | 14,788 / 2,026 / 2,819 |
| **Bitext Media / Streaming**, subscription intents only (downloaded) | CDLA-Sharing-1.0 | subscription_issue (no other source has it) | 2,666 / 444 / 663 |
| **BANKING77** (downloaded) | CC BY 4.0 | human-written payment, refund and account messages | 1,655 / 181 / 598 |
| **CLINC150** (downloaded) | CC BY 3.0 | human-written order status, card declined, account blocked; out-of-scope → `other` | 3,226 / 556 / 890 |
| **TWCS** Twitter customer support (local `archive/twcs`) | Kaggle; believed CC BY-NC-SA 4.0 (**unverified**) | **evaluation only**: 400 unlabelled real tweets, never trained on | – |

**Mapping rule** (`ml/intent/labels.py`, exported to `ml/artifacts/intent/intent_mapping.json`): a source intent maps to the target whose support queue would handle it. Policy or fee questions go to the matching action's intent (e.g. refund policy → refund_request). An intent is **dropped** if it is ambiguous or belongs to a domain we don't serve.

Examples:
- BANKING77 keeps 15 of its 77 intents (e.g. `transaction_charged_twice` → payment_issue, `passcode_forgotten` → account_access). It drops transfers, top-ups, ATMs and FX.
- CLINC150 maps 3 intents, uses out-of-scope plus clearly unrelated assistant intents (travel, cooking, small talk) as `other`, and **excludes** finance and shopping intents that could overlap our targets.
- Bitext Media contributes only subscription intents. Rows mentioning "account" were removed (563) so they don't collide with account_access.

Rows dropped as unmapped: BANKING77 10,253, CLINC150 6,450, Bitext eCommerce 4,959, Bitext CS 997.

## 2. Preprocessing and leakage control (`ml/intent/prepare_data.py`)

- Bitext template placeholders (`{{Order Number}}`) are filled with realistic values *before* cleaning, then the shared `clean_text()` is applied, as in Models 1–2.
- 4,452 exact duplicates and 14 rows with conflicting targets were removed (e.g. "how do i change my address" was labelled delivery in Bitext but account in BANKING77).
- **Template-aware split:** Bitext rows are generated from templates, so a random split leaks near-copies into the test set. Rows are grouped by a template *skeleton*, and whole groups are assigned to a split by hash. A further 3,389 train rows and 593 validation rows that shared a skeleton with a later split were dropped.
- **Audit:** the TF-IDF nearest-train cosine similarity per test row has a median of 0.79, with 8.4% ≥ 0.9. BANKING77 and CLINC150 test rows are much less similar (medians 0.65 and 0.61) than Bitext rows (0.79–0.83).
- Per-class caps (train 3,000 / val 500 / test 800) stop the large classes dominating. Final splits: **31,108 / 4,696 / 6,737**.
- Minority classes in train: technical_support, product_complaint and order_cancellation (about 1.5–1.8k rows each before caps). They get sqrt class weights.

## 3. Training

| | TF-IDF + LR baseline | DistilBERT | **RoBERTa** |
|---|---|---|---|
| Base checkpoint | – | `distilbert-base-uncased` | `roberta-base` |
| lr / epochs (best) | – | 5e-5 / 3 (3) | 3e-5 / 3 (3) |
| Validation macro F1, all sources | 0.994 | 0.992 | 0.994 |
| **Validation macro F1, human-written subset** | – | 0.939 | **0.950** |
| CPU latency p50 | 0.05 ms | 10.8 ms | 20.9 ms |

- Training used weighted cross-entropy (sqrt class weights), AdamW, warm-up of 6%, max length 64 and early stopping (patience 1).
- **Selection rule:** highest validation macro F1 on the **human-written subset** (BANKING77 + CLINC150), because the Bitext template scores are close to saturated. The faster model is preferred if within 0.01. RoBERTa leads by 0.011, so **RoBERTa was selected**.
- **Hardware:** both transformer candidates were trained on a **Google Colab T4 GPU** (`colab/train_intent_colab.ipynb`) with the same code and settings as the local queue. Only the train and validation splits were uploaded; **the test split never left the Mac**.
- The Colab runs were imported into MLflow experiment `model3-intent`, tagged `source=colab` (`ml/scripts/import_colab_intent.py`). Final evaluation ran locally.

## 4. Results on the independent test set (real, from `ml/artifacts/intent/metrics.json`)

| Subset | n | Accuracy | **Macro F1** |
|---|---|---|---|
| All sources | 6,737 | 0.996 | 0.996 |
| **Human-written only (BANKING77 + CLINC150)** | 1,488 | 0.990 | **0.985** * |
| Bitext Customer Support | 1,767 | 0.998 | 0.997 |
| Bitext eCommerce | 2,819 | 0.998 | 0.998 |
| Bitext Media | 663 | 0.991 | 0.996 |
| BANKING77 | 598 | 0.980 | 0.983 |
| CLINC150 | 890 | 0.997 | 0.991 |
| *TF-IDF baseline, all / human-written* | | | *0.992 / 0.946* |

\* The human-written subset only covers 5 intents (refund, order_tracking, payment, account_access, other). The other 7 intents are measured **only on Bitext template text**.

Minority intents on test: technical_support F1 1.000, product_complaint 0.997, order_cancellation 0.993.
Per-intent results and confusion matrices are in `metrics.json`, `confusion_test.png` and `ml/reports/intent/error_samples_test.json`.

### Reality check on real tweets (TWCS, unlabelled, 400 messages)

| Predicted | count |
|---|---|
| other | 158 |
| account_access | 65 |
| payment_issue | 44 |
| subscription_issue | 42 |
| general_inquiry | 40 |
| (remaining 7 intents) | 51 |

The model's **median confidence is 0.996**; only 13% of predictions fall below 0.8 confidence.
Many real tweets are about telecom, airlines or banking (out of domain), so a large `other` share is expected. But the high confidence on noisy real text shows the model is **over-confident**, so confidence alone is not a reliable signal of correctness.

### Behavioural tests (`ml/tests/test_intent.py`)

There are 9 hand-written clear cases (one per main intent), and all pass.
One **known failure is kept visible** as an `xfail` test: *"I was charged but the item was faulty, I want my money back"* → `payment_issue` (0.86) instead of `refund_request` (0.14). Messages that mix payment and refund cues lean towards payment.

## 5. Inference

```python
from ml.intent.predict import IntentPredictor
p = IntentPredictor("ml/artifacts/intent")
p.predict("Where is my parcel?")          # {"intent", "confidence", "all_intents"}
p.predict_batch([...])
```

```bash
ml/.venv/bin/python -m ml.intent.predict "Where is my parcel?"
ml/.venv/bin/python -m ml.intent.predict --jsonl messages.txt
```

Artifacts in `ml/artifacts/intent/`:
- `model/`
- `label_encoder.json`
- `intent_mapping.json`
- `inference_config.json`
- `metrics.json`
- `training_history.json`
- `confusion_*.png`
- `baseline/`
- `candidates/`

## 6. Limitations (read before quoting the numbers)

- **The ~0.99 scores do not represent real-world accuracy.** About 78% of the test set is Bitext template-generated text, which is easy and repetitive; even TF-IDF reaches 0.992. The most honest offline number is the **human-written subset, 0.985**, and that only covers 5 of the 12 intents.
- Seven intents (order_cancellation, product_complaint, technical_support, subscription_issue, delivery_issue, general_inquiry, return_replacement) have **no human-written test data**.
- The model is over-confident on real out-of-domain text (see TWCS), and mixed-intent messages get one label only.
- **Fixed 2026-12-09: @-mentions forced `account_access`.** On replayed TWCS tweets the model gave `account_access` with about 100% confidence to acknowledgements such as "@AmazonHelp Thankyou", "@Tesco yes" and "@AskTarget DMed.". The cause was not small talk: the same texts *without* the mention were classified `other` correctly. Text cleaning turns every mention into the token `@user`. That token never occurs in the training data, while the word "user" occurs in 742 `account_access` examples ("change my user name"). **Fix:** `predict.prepare()` removes mentions before classification, which matches the training data. No retraining was needed, and the test set (which has no mentions) is unaffected. On 1,281 real TWCS customer messages, `account_access` fell from 277 to 48, and 310 labels changed; checked by reading a sample. A message that is *only* a mention returns `other` with confidence 0.0. Model 4 was re-trained on the corrected outputs.
- The model is still over-confident on vague complaints. For example, "Having a frustrating problem with @shop yet again" is labelled `payment_issue` at 1.00.
- **Before production:** label 300–500 real messages from the target domain (e-commerce chat) and evaluate on them. Expect lower scores than reported here.
- English only. Messages are truncated at 64 tokens.
- Licences: CDLA-Sharing-1.0 requires sharing modified *data* under the same terms; trained models are not restricted by it. CC BY requires attribution. TWCS is believed to be non-commercial (unverified) and is used only for evaluation here.
