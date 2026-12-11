# Model 2 – Emotion detection (Convo Intel)

Multi-label detection of **7 emotions**: anger, frustration, sadness, happiness, fear, confusion and neutral.
It is a `roberta-base` checkpoint fine-tuned by us, selected over DistilBERT on validation. No pre-fine-tuned emotion model was used.

```json
{"emotion": "frustration", "confidence": 0.8672,
 "all_emotions": {"anger": 0.7933, "frustration": 0.8672, "sadness": 0.007, "happiness": 0.0426,
                  "fear": 0.0063, "confusion": 0.0365, "neutral": 0.0623}}
```

`all_emotions` holds independent sigmoid probabilities, so they do not sum to 1. Several emotions can be present at once.

## 1. Dataset

| | |
|---|---|
| Source | **GoEmotions** (Google, `google-research-datasets/go_emotions`, "simplified" config): 58k Reddit comments with 27 emotions + neutral |
| Licence | Apache 2.0 |
| Local raw copy | `data/raw/goemotions/` (downloaded from Hugging Face) |
| Rejected | **dair-ai/emotion**: only 6 labels, distant supervision from "i feel …" phrasing, and a research-only licence. The local `TweetEval emotion` parquet has only 4 emotions. |
| Inspection report | `ml/reports/emotion/data_inspection.json` |

### Label mapping (`ml/emotion/labels.py`)

| Target | GoEmotions labels |
|---|---|
| anger | anger, disgust |
| frustration | annoyance, disappointment, disapproval |
| sadness | sadness, grief, remorse |
| happiness | joy, amusement, excitement, gratitude, relief, optimism, admiration, love, pride |
| fear | fear, nervousness |
| confusion | confusion |
| neutral | neutral |
| **dropped** | approval, caring, curiosity, desire, embarrassment, realization, surprise |

Comments whose only labels are dropped ones are removed from all splits.
There is no "frustration" label in GoEmotions, so it is a **constructed** class built from annoyance, disappointment and disapproval.

### Splits after preprocessing (positives per emotion; an example can be in several)

| split | rows | anger | frustration | sadness | happiness | fear | confusion | neutral |
|---|---|---|---|---|---|---|---|---|
| train | 36,627 | 2,273 | 5,376 | 1,842 | 13,362 | 719 | 1,353 | 14,043 |
| validation | 4,591 | 285 | 712 | 209 | 1,684 | 105 | 151 | 1,760 |
| test (official, independent) | 4,622 | 312 | 699 | 212 | 1,650 | 98 | 153 | 1,787 |

About 94% of examples have a single label. **Fear** (2%) and **confusion** (4%) are the smallest classes.

## 2. Preprocessing (`ml/emotion/prepare_data.py`)

- The same `clean_text()` as Model 1, which also runs at inference.
- Dedup by normalised key; groups with conflicting labels dropped (193 train rows).
- Leakage removal: 119 train rows overlapping validation or test were dropped, and 21 validation rows overlapping test.
- Full counts are in `ml/reports/emotion/preprocessing_log.json`.

## 3. Training (`ml/emotion/train.py`)

| | DistilBERT | RoBERTa |
|---|---|---|
| Base checkpoint | `distilbert-base-uncased` | `roberta-base` |
| Learning rate / epochs | 5e-5 / up to 4 | 3e-5 / up to 4 |
| Best epoch | 2 | 3 |
| **Validation macro F1** | 0.668 | **0.679** |
| Validation micro F1 | 0.745 | 0.753 |
| CPU latency p50 | 10.4 ms | 21.3 ms |

Shared setup:
- `BCEWithLogitsLoss` with **pos_weight = sqrt(neg/pos)** capped at 10, which handles imbalance without over-predicting rare classes
- AdamW, warm-up of 6%, gradient clipping, max length 128, early stopping on validation macro F1
- **Per-emotion decision thresholds** tuned on validation (0.42–0.80, stored in `inference_config.json`)
- The **primary emotion** is chosen by `prob / threshold` (validation macro F1 0.659, against 0.647 for the raw max probability)

Selection rule: highest validation macro F1, with the faster model preferred if within 0.01. RoBERTa leads by 0.011, so **RoBERTa was selected**.
Training ran on an Apple M2 (MPS) and was tracked in MLflow experiment `model2-emotion`.

## 4. Results on the independent test set (real, from `ml/artifacts/emotion/metrics.json`)

**Multi-label metrics** (tuned thresholds):

| metric | value |
|---|---|
| **macro F1** | **0.668** |
| micro F1 | 0.743 |
| weighted F1 | 0.750 |
| samples F1 | 0.757 |
| macro precision / recall | 0.627 / 0.724 |
| subset accuracy (exact match) | 0.654 |
| Hamming loss | 0.081 |
| macro ROC-AUC | 0.938 |
| macro average precision | 0.706 |

**Per emotion** (multi-label, test):

| emotion | precision | recall | F1 | support |
|---|---|---|---|---|
| anger | 0.559 | 0.593 | 0.575 | 312 |
| frustration | 0.499 | 0.635 | 0.559 | 699 |
| sadness | 0.689 | 0.722 | 0.705 | 212 |
| happiness | 0.893 | 0.872 | 0.882 | 1,650 |
| fear | 0.587 | 0.827 | 0.686 | 98 |
| confusion | 0.417 | 0.641 | 0.505 | 153 |
| neutral | 0.745 | 0.781 | 0.762 | 1,787 |

**Primary emotion** (single-label view, on 4,336 test examples with one gold label): accuracy **0.759** and macro F1 **0.674**.
The confusion matrix is in `confusion_test.png`. The main confusions are **frustration ↔ neutral** and **anger ↔ frustration**.

## 5. Inference

```python
from ml.emotion.predict import EmotionPredictor
p = EmotionPredictor("ml/artifacts/emotion")
p.predict("Nobody is answering me, this is ridiculous")
p.predict("...", return_detected=True)   # adds "detected": every emotion above its threshold
p.predict_batch([...]); p.predict_proba([...])
```

```bash
ml/.venv/bin/python -m ml.emotion.predict "Nobody is answering me"
ml/.venv/bin/python -m ml.emotion.predict --jsonl messages.txt --detected
```

The output keys match Model 1's style (`label` + `confidence` + all scores), so the models can be merged into one FastAPI response.

Artifacts in `ml/artifacts/emotion/`:
- `model/`
- `inference_config.json` (thresholds and primary rule)
- `label_mapping.json`
- `metrics.json`
- `training_history.json`
- `confusion_*.png`
- `candidates/`

## 6. Limitations

- **Domain shift:** the training data is Reddit comments, not support chats. Real accuracy on customer messages is **unknown**; evaluate on labelled in-domain chats.
- **Frustration and confusion are the weakest classes** (F1 0.56 and 0.51), and frustration is exactly the key escalation emotion. Frustration is a constructed class, and its boundary with neutral and anger is subjective. The GoEmotions annotators themselves disagree often.
- Fear has high recall but lower precision, because of its high pos_weight.
- The thresholds are tuned to GoEmotions validation and may need re-tuning on in-domain data.
- English only. Messages are truncated at 128 tokens.
