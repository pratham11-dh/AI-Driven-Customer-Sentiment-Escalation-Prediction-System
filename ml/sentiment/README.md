# Model 1 – Sentiment analysis (Convo Intel)

Classifies one customer message as **negative / neutral / positive**.
A `distilbert-base-uncased` checkpoint that we fine-tuned ourselves (no pre-fine-tuned sentiment model was used).

```json
{"sentiment": "negative", "confidence": 0.972}
```

## 1. Dataset

| | |
|---|---|
| Source | **TweetEval – sentiment** (`cardiffnlp/tweet_eval`, config `sentiment`; SemEval-2017 Task 4A) |
| Licence | CC BY 3.0 for the annotations; the tweet text is also subject to Twitter/X terms of use. **Check those before commercial use.** |
| Local raw copy | `data/raw/tweeteval_sentiment/` (same files as the parquet files already in `~/Downloads`, checked by MD5) |
| Inspection report | `ml/reports/sentiment/data_inspection.json` (`ml/sentiment/inspect_data.py`) |
| Not used | **"TriageIQ"** (named in the project brief) could not be identified or found, so it is documented as *not found*. The local 5k ticket parquet has no free text, so it cannot train a text model. |

Final splits after preprocessing (label counts):

| split | rows | negative | neutral | positive |
|---|---|---|---|---|
| train | 45,473 | 7,079 | 20,594 | 17,800 |
| validation | 2,000 | 312 | 869 | 819 |
| test (official TweetEval test, independent) | 12,284 | 3,972 | 5,937 | 2,375 |

The test distribution is different from train (more negative, fewer positive), which partly explains the validation → test drop below.

## 2. Preprocessing (`ml/sentiment/prepare_data.py`, `text_preprocessing.py`)

`clean_text()` is shared by all three models, and the same function runs at inference time:
- decodes HTML entities and the literal `’`-style escapes found in about 11% of TweetEval train rows
- applies NFKC normalisation and unifies quotes and dashes
- replaces URLs with `http` and @handles with `@user`
- converts emojis to words (`😡` → `enraged face`)
- collapses long character repeats (`soooooo` → `sooo`) and normalises whitespace

Leakage control uses normalised dedup keys:
- duplicate texts within a split are merged, and groups with conflicting labels are dropped
- train rows that also appear in validation or test are removed, as are validation rows that also appear in test

## 3. Training

| Step | Detail |
|---|---|
| Baseline | TF-IDF word 1–2-grams, with optional char 2–5-grams + Logistic Regression; C, class weight and char n-grams were grid-searched on validation (`train_baseline.py`) |
| Model | `distilbert-base-uncased`, max length 128, custom PyTorch loop (`train_transformer.py`) |
| Optimiser | AdamW, weight decay 0.01, linear warm-up of 6%, gradient clipping at 1.0, batch size 32 |
| Imbalance | Cross-entropy with **sqrt inverse-frequency class weights** |
| Tuning | Grid over lr ∈ {2e-5, 3e-5, 5e-5} × weighting ∈ {none, sqrt} on a 15k train subset, 2 epochs, scored by validation macro F1. Best: **lr 5e-5 + sqrt** (0.7025). |
| Final run | Full train set, up to 4 epochs, early stopping on validation macro F1 (patience 1). Best epoch **2**; epochs 3–4 overfit (val loss 0.62 → 1.02). |
| Hardware | Apple M2 (MPS), about 12 min per epoch |
| Tracking | MLflow experiment `model1-sentiment` (`ml/mlflow.db`) |

All choices were made on validation; the test set was scored once at the end (`evaluate.py`).

## 4. Results (real, from `ml/artifacts/sentiment/metrics.json`)

| Model | Split | Accuracy | Macro P | Macro R | **Macro F1** |
|---|---|---|---|---|---|
| TF-IDF + LR baseline | test | 0.630 | – | 0.637 | 0.628 |
| **DistilBERT (ours)** | validation | 0.741 | 0.719 | 0.741 | 0.727 |
| **DistilBERT (ours)** | **test** | **0.682** | **0.672** | **0.704** | **0.682** |

Per-class results on the test set:

| class | precision | recall | F1 | support |
|---|---|---|---|---|
| negative | 0.671 | 0.757 | 0.711 | 3,972 |
| neutral | 0.735 | 0.602 | 0.662 | 5,937 |
| positive | 0.610 | 0.754 | 0.674 | 2,375 |

Confusion matrix (rows = true, columns = predicted: neg, neu, pos):
`[[3005, 809, 158], [1374, 3576, 987], [102, 483, 1790]]`, also saved as `confusion_test.png`.
The main error is **neutral predicted as negative or positive**, partly due to the class weighting, which favours recall on the smaller classes.

CPU latency for a single message (M2, 4 threads): p50 is 11.8 ms and p95 is 14.0 ms.

## 5. Inference

```python
from ml.sentiment.predict import SentimentPredictor
p = SentimentPredictor("ml/artifacts/sentiment")          # device="cpu" by default
p.predict("My order is 2 weeks late")                       # {"sentiment": ..., "confidence": ...}
p.predict("...", return_scores=True)                        # adds all 3 probabilities
p.predict_batch(["...", "..."])
```

```bash
ml/.venv/bin/python -m ml.sentiment.predict "My order is 2 weeks late"
ml/.venv/bin/python -m ml.sentiment.predict --jsonl messages.txt --scores
```

Empty input is rejected: the CLI exits with code 2 and prints a JSON error on stderr.

Artifacts in `ml/artifacts/sentiment/`:
- `model/` (weights and tokenizer)
- `label_encoder.json`
- `inference_config.json`
- `metrics.json`
- `training_history.json`
- `confusion_*.png`
- `baseline/`

## 6. Limitations

- **Domain shift:** the model is trained on tweets about general topics, not customer-support chats. Accuracy on e-commerce chat messages is **unknown** and is likely lower. Evaluate on a few hundred labelled in-domain messages before relying on it.
- Test macro F1 is 0.68, so roughly 1 in 3 messages is misclassified. Use the output as a signal (e.g. a feature for Model 4), not as a final decision.
- Neutral recall is only 0.60, so many neutral messages are labelled negative or positive.
- The most confident errors (`ml/reports/sentiment/error_samples_test.json`) are neutral news and political tweets with negative *topics* (war, tax evasion, riots) predicted as negative. The model partly learned "negative topic = negative sentiment".
- English only. Messages longer than 128 tokens are truncated.
- Licence: TweetEval text is tied to Twitter/X terms, so check them before commercial use.
