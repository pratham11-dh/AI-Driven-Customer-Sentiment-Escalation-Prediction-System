# SENTINEL AI: System Architecture (v0.1, draft for approval)

Status: **design only. No code has been written.** Sections marked **DECISION** need your sign-off before implementation starts.

Contents
0. What already exists locally (findings)
1. High-level architecture
2. Detailed component architecture
3. ML pipeline architecture (incl. dataset inspection & preprocessing plan)
4. Backend architecture
5. Frontend architecture
6. Database schema
7. API endpoint design
8. WebSocket event architecture
9. Authentication and authorization
10. Repository folder structure
11. Development roadmap
12. Team division (4 developers)
13. Technical challenges, dataset requirements, dependencies, bottlenecks
14. Open decisions

---

## 0. What already exists locally (findings)

I inspected `~/Downloads` before designing. These findings shape the plan.

| File | What it actually is | Rows | Usable for |
|---|---|---|---|
| `train/validation/test-00000-of-00001.parquet` | TweetEval **sentiment** (text, label 0=neg/1=neu/2=pos) | 45,615 / 2,000 / 12,284 | Model 1. Train label split: neg 7,093 · neu 20,673 · pos 17,849 (imbalanced, negative is the minority) |
| `train/validation/test-00000-of-00001-2.parquet` | TweetEval **emotion** (4 classes: anger, joy, optimism, sadness) | 3,257 / 374 / 1,421 | **Not GoEmotions.** Does not cover our 8 classes. Optional extra eval only. |
| `train-00000-of-00001-3.parquet` | Ticket table (Customer_Name="Customer_830", 8 issue types, 4 priorities, all near-uniform, 0 missing values, `Feedback` has only **10 fixed strings**) | 5,000 | **Looks synthetic.** No free text, so it can't train any NLP model. It could seed ticket metadata for demos. Is this "TriageIQ"? Needs confirming. |
| `Bitext_..._27K_responses-v11.csv` | Bitext customer support (instruction, category, intent, response) | 26,872 | Model 3, and its `response` column can serve as chatbot reply templates |
| `archive/twcs/twcs.csv` | Kaggle "Customer Support on Twitter" (real brand↔customer threads) | ~3.0M lines | Model 4 conversation source (needs weak labels), in-domain eval sets for Models 1–3 |
| `complaint-esc/complaint-esc/` | Earlier **ComplaintEsc** project (FastAPI + Postgres + XGBoost + React/Vite, synthetic simulator) | — | Reusable patterns (schema, simulator, SHAP, WebSocket). Its `config/models.yaml` loads **already fine-tuned** sentiment/toxicity models (`cardiffnlp/...`, `unitary/toxic-bert`), which the SENTINEL rules forbid. Those must not be carried over. |

Other notes:
- **GoEmotions and BANKING77 are not on disk yet.** Both come from the Hugging Face Hub (`google-research-datasets/go_emotions`, `PolyAI/banking77`).
- `~/Downloads` itself is a git repository, with unrelated personal files tracked in it. SENTINEL should get **its own repository** (see §10).

---

## 1. High-level architecture

```mermaid
flowchart LR
  subgraph Clients
    C[Customer Chat App<br/>React]
    E[Executive / Supervisor Console<br/>React]
  end

  subgraph Edge
    NGX[Nginx reverse proxy<br/>TLS, /api, /ws]
  end

  subgraph Core["Backend (FastAPI)"]
    API[REST API]
    WS[WebSocket Gateway]
    BOT[Chatbot Engine<br/>intent → response policy]
  end

  subgraph Async
    Q[(Redis Streams<br/>inference jobs)]
    INF[Inference Worker<br/>DistilBERT ×2 + RoBERTa + XGBoost + SHAP]
    PS[(Redis Pub/Sub<br/>fan-out events)]
  end

  subgraph Data
    PG[(PostgreSQL)]
    RC[(Redis cache<br/>sessions, rate limits, presence)]
    ART[(Model Registry<br/>MLflow + artifact store)]
  end

  C <-->|HTTPS + WSS| NGX
  E <-->|HTTPS + WSS| NGX
  NGX --> API
  NGX <--> WS
  API --> PG
  API --> BOT
  API -->|enqueue message| Q
  Q --> INF
  INF -->|predictions| PG
  INF -->|analysis.updated, alert.created| PS
  PS --> WS
  INF -.loads versioned weights.-> ART
  API --> RC
```

Principles:
1. **The API never runs model inference in-process.** Messages are stored, acknowledged right away, and analysed by a separate worker, so a slow model never blocks chat.
2. **Customer and staff surfaces are separated.** Customers never see sentiment, emotion, intent or risk scores about themselves.
3. **Every prediction is versioned.** Each row stores `model_version`, so scores from different model builds are never mixed silently.
4. **Training and serving share preprocessing code** (`ml/sentinel_ml/preprocessing`), so the model sees the same text cleaning at training and at serving time.

---

## 2. Detailed component architecture

| Component | Responsibility | Tech | Scales by |
|---|---|---|---|
| **Customer Chat App** | Login, live chat, history, create/track tickets, request a human, CSAT feedback | React, TS, Tailwind, shadcn/ui | Static (CDN) |
| **Executive Console** | Analytics, live monitor, per-message NLP, risk, SHAP, assignment, alerts, agent performance, admin | React, TS, Tailwind, shadcn/ui, Recharts | Static (CDN) |
| **API service** | Auth, CRUD, business rules, chatbot orchestration, enqueue inference | FastAPI, SQLAlchemy 2 (async), Pydantic v2 | Horizontally, stateless |
| **WebSocket gateway** | Authenticated sockets, room subscriptions, fan-out from Redis Pub/Sub | FastAPI WebSockets + `redis.asyncio` | Horizontally (Pub/Sub keeps instances in sync) |
| **Chatbot engine** | Pick a bot reply from the predicted intent + conversation state; trigger human handoff | Python module inside the API (rule/policy based; see DECISION D1) | With the API |
| **Inference worker** | Consume `inference:jobs`, run Models 1→2→3, update conversation features, run Model 4 + SHAP, write results, publish events | PyTorch, Transformers, XGBoost, SHAP | More worker processes (consumer group) |
| **Alert engine** | Apply threshold and hysteresis rules to risk, de-duplicate, create alerts | Inside the worker (pure function, unit tested) | With the worker |
| **Assignment service** | Manual assign plus an optional "suggest agent" (least loaded × skill) | API module | With the API |
| **Analytics aggregator** | Periodic roll-ups (hourly/daily) for dashboards | Scheduled job (APScheduler or `arq` cron) → `metrics_*` tables | Single instance |
| **PostgreSQL** | System of record | PostgreSQL 16 | Vertical + read replica later |
| **Redis** | Streams (jobs), Pub/Sub (events), cache, rate limits, presence, refresh-token denylist | Redis 7 | Single instance (Sentinel/cluster later) |
| **MLflow** | Experiment tracking + model registry | MLflow server, local artifact store (S3/MinIO later) | Single instance |

### Message lifecycle (the critical path)

```mermaid
sequenceDiagram
  participant Cu as Customer UI
  participant API
  participant PG as Postgres
  participant RS as Redis Stream
  participant W as Inference Worker
  participant PS as Redis Pub/Sub
  participant WS as WS Gateway
  participant Ex as Executive UI

  Cu->>API: POST /conversations/{id}/messages
  API->>PG: insert message (status=pending_analysis)
  API->>RS: XADD inference:jobs {message_id}
  API-->>Cu: 201 + message
  API->>WS: publish message.created (conversation room)
  W->>RS: XREADGROUP
  W->>W: sentiment → emotion → intent (batched)
  W->>PG: insert message_analysis
  W->>W: recompute conversation features → XGBoost → calibrated p → SHAP
  W->>PG: insert risk_score, maybe alert
  W->>PS: analysis.updated / risk.updated / alert.created
  PS->>WS: fan-out
  WS-->>Ex: events (staff rooms only)
  Note over API,Cu: Bot reply: API waits up to ~300 ms for intent,<br/>otherwise replies with a generic acknowledgement
```

---

## 3. ML pipeline architecture

### 3.1 Overall pipeline

```mermaid
flowchart TB
  R[Raw datasets<br/>data/raw, read-only, hashes recorded] --> INS[Inspection notebooks + reports<br/>licence, schema, missing, duplicates, class balance, lengths]
  INS --> MAP[Label mapping<br/>versioned YAML]
  MAP --> CLN[Shared text preprocessing]
  CLN --> DED[Exact + near-duplicate removal<br/>before splitting]
  DED --> SPL[Leak-safe splits<br/>group/time aware, fixed seed]
  SPL --> TR[Fine-tune / train]
  TR --> EV[Evaluate on validation<br/>threshold + calibration fitting]
  EV --> TE[Final test evaluation<br/>run ONCE per release candidate]
  TE --> REG[MLflow registry<br/>weights, tokenizer, label map, metrics, data hashes]
  REG --> SRV[Inference worker loads by stage/alias]
```

Rules that apply to all four models (from the project brief):
- Start from **base pretrained checkpoints only**: `distilbert-base-uncased`, `roberta-base`. Never from an already fine-tuned classifier.
- Test sets are never used for model selection, threshold tuning or calibration.
- Each MLflow run logs: git SHA, dataset file SHA-256s, label-map version, hyperparameters, seed, per-class metrics, confusion matrix, and the saved model and tokenizer.
- Metrics: accuracy, precision, recall and **macro F1** (plus per-class), and multi-label metrics for Model 2.
- Each model gets a **model card** (`ml/model_cards/*.md`) listing its data sources, licences, limitations and known failure modes.

### 3.2 Dataset inspection checklist (run per dataset, saved as `reports/data/<dataset>.md`)
1. Source URL, version or commit, download date, SHA-256.
2. **Licence and usage restrictions** (verified from the source page, not memory), plus whether commercial use is allowed.
3. Schema, dtypes, row counts per split.
4. Missing and empty text, whitespace-only text, non-English share (`langdetect` sample).
5. Exact duplicates within splits and **across** splits (train↔test overlap).
6. Near duplicates (normalised text + MinHash/LSH, Jaccard ≥ 0.9).
7. Class distribution per split; label co-occurrence for multi-label data.
8. Token length distribution under the target tokenizer (to choose `max_length`).
9. PII scan (emails, phone numbers, card-like numbers, @handles, URLs).
10. Fifty random examples per class read by a human, to sanity-check the labels.

### 3.3 Model 1: Sentiment (DistilBERT)

| Item | Plan |
|---|---|
| Base | `distilbert-base-uncased` |
| Data | TweetEval sentiment (on disk). "TriageIQ": **source unknown, see D3**. The local 5k ticket parquet has no free text, so it can't be used for this. |
| Classes | negative, neutral, positive (TweetEval 0/1/2 map directly) |
| Preprocessing | Replace `@user` → `@user`, URLs → `http`, normalise whitespace, keep emojis (DistilBERT uncased maps most to `[UNK]`, so test `emoji.demojize` as an ablation) |
| Imbalance | Class-weighted cross-entropy (negative is ~15% of train). Compare with plain CE. |
| Splits | Use the official TweetEval train/val/test as given. Remove any test texts that also appear in train. |
| Training | max_len 128, lr 2e-5–5e-5, 3–4 epochs, early stopping on val macro F1, 3 seeds |
| Metrics | accuracy, per-class P/R/F1, **macro F1**, confusion matrix |
| Domain gap | Tweets ≠ support chat. Build a **small hand-labelled in-domain eval set** (§3.7) and report it separately. |

### 3.4 Model 2: Emotion (RoBERTa, multi-label)

| Item | Plan |
|---|---|
| Base | `roberta-base` |
| Data | GoEmotions (simplified config: 43,410 / 5,426 / 5,427, 27 emotions + neutral, Reddit comments). Must be downloaded. |
| Head | 8 sigmoid outputs, `BCEWithLogitsLoss` with `pos_weight` per class |
| Thresholds | Tuned **per class on validation** to maximise F1; then frozen |
| Metrics | micro/macro F1, per-class P/R/F1, Hamming loss, subset accuracy, PR-AUC per class, label cardinality |

Proposed label mapping (**DECISION D4**). GoEmotions has no "frustration" label, so it has to be a proxy:

| SENTINEL | GoEmotions source labels |
|---|---|
| Anger | anger, disgust |
| Frustration | annoyance, disappointment, disapproval *(proxy; document it as a limitation)* |
| Sadness | sadness, grief, remorse |
| Fear | fear, nervousness |
| Gratitude | gratitude |
| Joy | joy, amusement, excitement, optimism, relief |
| Confusion | confusion |
| Neutral | neutral |
| *(dropped)* | admiration, approval, caring, curiosity, desire, embarrassment, love, pride, realization, surprise |

- An example is kept if **at least one** of its labels maps to a SENTINEL class. Examples whose labels are all dropped are removed, not relabelled as neutral (relabelling would inject noise).
- Expect weak recall on Fear and Confusion (small source classes), and Frustration vs Anger to be the main confusion pair.

### 3.5 Model 3: Intent (DistilBERT, single-label)

| Item | Plan |
|---|---|
| Base | `distilbert-base-uncased` |
| Data | Bitext 27K (on disk, 27 intents / 11 categories) + BANKING77 (13,083 queries, 77 intents, to download) |
| Classes | Refund, Payment Failure, Order Tracking, Cancellation, Technical Issue, Account Issue, Product Complaint, Delivery Issue, Subscription, General Inquiry |

Draft mapping (full table goes in `ml/label_maps/intent_v1.yaml` after inspection, **DECISION D5**):

| SENTINEL | Bitext intents | BANKING77 intents (examples) |
|---|---|---|
| Refund | get_refund, track_refund, check_refund_policy | Refund_not_showing_up, request_refund |
| Payment Failure | payment_issue | declined_card_payment, declined_transfer, failed_transfer, card_payment_not_recognised, transfer_not_received_by_recipient |
| Order Tracking | track_order | — |
| Cancellation | cancel_order, check_cancellation_fee | cancel_transfer |
| Technical Issue | **(none)** | card_not_working, contactless_not_working, pin_blocked, passcode_forgotten?, virtual_card_not_working |
| Account Issue | create_account, delete_account, edit_account, switch_account, recover_password, registration_problems | edit_personal_details, verify_my_identity, terminate_account, unable_to_verify_identity |
| Product Complaint | complaint, review | — |
| Delivery Issue | delivery_options, delivery_period, change_shipping_address, set_up_shipping_address | card_arrival, card_delivery_estimate |
| Subscription | newsletter_subscription | — |
| General Inquiry | contact_customer_service, contact_human_agent, check_invoice, get_invoice, check_payment_methods, place_order, change_order | exchange_rate, top_up_limits, fiat_currency_support, … |

Known problems:
- **Technical Issue** has no e-commerce source data, and **Subscription** only has newsletter sign-ups, so both are weakly covered. They need a few hundred hand-written or hand-labelled examples (from TWCS), labelled by the team and recorded as such.
- **Bitext is template-generated** (many paraphrase variants per seed). A random split puts paraphrases of the same seed in both train and test, which inflates scores. **Split by near-duplicate cluster** (group k-fold on MinHash clusters).
- **Domain mismatch**: BANKING77 is banking-only and Bitext is e-commerce. Track per-source test scores, and add a `source` column to diagnose shortcut learning.
- Class imbalance after mapping (Account Issue will dominate): cap per-class samples or use class weights.

### 3.6 Model 4: Escalation (XGBoost)

**This is the hardest data problem in the project.** No public dataset has conversation-level escalation labels.

Proposed data strategy (**DECISION D6**):

| Option | Real? | Label quality | Recommended use |
|---|---|---|---|
| A. TWCS threads + **weak label** (e.g. the brand moves the customer to DM/phone, a supervisor handle joins, the customer posts ≥ N follow-ups with negative sentiment and no resolution keyword) | Real text | Heuristic, noisy | Main training source, results reported as "against a proxy label" |
| B. Synthetic simulator (like ComplaintEsc's) | No | Known by construction | Pipeline tests and demo only, **never quoted as performance** |
| C. Our own app's logged conversations + supervisor `was_escalated` labels | Real (later) | Good | Retraining after deployment |

Leakage controls specific to Model 4:
- **Features are computed only from messages before the prediction point.** The label is defined from events after it (look-ahead window).
- The weak-label rule must not be a simple function of the input features. For example, if the label is "≥ 5 customer messages" while `message_count` is a feature, the model just learns the rule. Label-defining signals (DM handoff text, supervisor handles) are **excluded from features**.
- Split by **conversation and by time** (train on older threads, test on newer). Never split by message row, because snapshots of the same conversation would land on both sides.

Features (per conversation, at time *t*):

| Group | Features |
|---|---|
| Sentiment | last, mean, min, slope over last k messages, share of negative messages |
| Emotion | last and max probability per class (8), anger+frustration trend |
| Intent | one-hot of current intent, intent changes count |
| Timing | customer→agent response delay (last, mean, max), time since first message, time since last agent reply |
| Volume | customer message count, agent message count, ratio, message length stats |
| Repetition | repeated complaints (cosine similarity of customer messages ≥ τ using DistilBERT embeddings), same intent repeated count |
| State | unresolved flag, reopened count, bot→human handoff requested, prior tickets in last 30 days |

Training: `XGBClassifier` with `scale_pos_weight`, early stopping on validation, and hyperparameter search (Optuna, ≤ 50 trials). **Calibration**: isotonic or Platt fitted on a held-out calibration split (not the test set), with a reliability diagram and Brier score. **Explainability**: `shap.TreeExplainer` on the raw XGBoost model, then the top-k signed contributions mapped to human-readable reasons ("Response delay 42 min (+0.18)"). **Metrics**: accuracy, P/R/F1, macro F1, ROC-AUC, PR-AUC, recall at a fixed alert budget, and a threshold chosen on validation.

### 3.7 In-domain evaluation set (strongly recommended)
Sample 500 customer messages from TWCS (with PII scrubbed). Two team members label sentiment, emotions and intent using a written guideline, and Cohen's κ is reported. Use it **only** for evaluation. It is the only honest signal of how the models do on support-style text.

### 3.8 Serving
- The worker loads three transformers once, in `eval()` mode under `torch.inference_mode()`, with dynamic batching (up to 32 messages or 20 ms).
- Phase 2 optimisation: export to ONNX with INT8 dynamic quantisation, and only keep it if test macro F1 drops ≤ 1 pt.
- Model versions come from `config/models.yaml` (MLflow alias `@production`). Hot reload on a `models.reload` admin event.

---

## 4. Backend architecture

Layered, feature-sliced FastAPI app:

```
api (routers, request/response schemas)
  → services (business logic, transactions, authz checks)
    → repositories (SQLAlchemy queries only)
      → models (ORM)
core: config, security, db session, redis, logging, errors
realtime: ws manager, pub/sub bridge, event schemas
workers: inference consumer, alert engine, analytics roll-ups
```

Key choices:
- **Async SQLAlchemy 2 + asyncpg**, Alembic migrations (no hand-run SQL).
- **Redis Streams** for inference jobs (consumer groups, ack, retries, dead-letter stream `inference:dlq`). Simpler than Celery for one job type.
- **Pydantic v2** schemas shared through OpenAPI. The frontend generates TS types with `openapi-typescript`, so the types are never written by hand.
- **Idempotency**: `POST /messages` accepts `client_message_id`, so a resend after a reconnect does not duplicate the message.
- **Observability**: structured JSON logs (`structlog`), request IDs, `/healthz`, `/readyz` (checks DB, Redis, models loaded), Prometheus metrics (queue lag, inference latency p50/p95, WS connections).
- **Rate limiting** (Redis token bucket) on login and message posting.

---

## 5. Frontend architecture

**DECISION D2**: one Vite app with two route trees, or two apps. Recommendation: a **pnpm monorepo with two apps sharing packages**, so customer bundles never contain staff code.

```
apps/customer   → /chat, /tickets, /tickets/:id, /history, /feedback
apps/console    → /overview, /live, /conversations/:id, /tickets, /alerts,
                  /agents (performance), /admin (users, thresholds, models)
packages/ui        shadcn components + theme tokens
packages/api       generated OpenAPI types + typed fetch client
packages/realtime  WS client: auth ticket, reconnect with backoff, resubscribe, event typing
```

- State: **TanStack Query** for server data and a small **Zustand** store for socket/session state. WS events update the Query cache directly (`queryClient.setQueryData`).
- Routing: React Router with role-based route guards.
- Forms: react-hook-form + zod.
- Charts: Recharts (sentiment over time, emotion stacked area, risk gauge, SHAP waterfall as a horizontal bar chart, agent leaderboard).
- Accessibility: risk shown as number + label + colour, never colour alone.
- Testing: Vitest + Testing Library; Playwright for two E2E flows (customer chat → escalation alert seen by an executive).

Console screens:
1. **Overview**: KPIs (open conversations, avg sentiment, escalation rate, alerts today, avg first response), trends.
2. **Live monitor**: table of active conversations sorted by risk, live-updating.
3. **Conversation detail**: transcript with per-message sentiment, emotion chips and intent; risk timeline; SHAP reasons; assign/escalate/resolve actions.
4. **Alerts**: queue with acknowledge/resolve, filter by severity.
5. **Tickets**: list, assign, status.
6. **Agent performance**: handled count, FRT, resolution time, CSAT, escalation rate (supervisor/admin only).
7. **Admin**: users and roles, alert thresholds, active model versions.

---

## 6. Database schema (PostgreSQL)

```sql
-- identity
users(id uuid pk, email citext unique, password_hash text, full_name text,
      role text check (role in ('customer','executive','supervisor','admin')),
      is_active bool, created_at, last_login_at)
teams(id uuid pk, name text unique)
executive_profiles(user_id uuid pk fk users, team_id fk teams, skills text[],
      max_concurrent int default 5, status text check (status in ('online','away','offline')))
refresh_tokens(id uuid pk, user_id fk, token_hash text, expires_at, revoked_at, user_agent, ip inet)

-- conversations
conversations(id uuid pk, customer_id fk users, assigned_executive_id fk users null,
      status text check (status in ('bot','waiting_human','with_human','resolved','closed')),
      channel text default 'web', started_at, last_message_at, resolved_at,
      current_risk numeric(5,4), current_risk_at, current_intent text, escalated bool default false)
messages(id uuid pk, conversation_id fk, sender_type text check (sender_type in ('customer','bot','executive','system')),
      sender_id uuid null, body text, client_message_id text, created_at,
      analysis_status text check (analysis_status in ('pending','done','failed')),
      unique(conversation_id, client_message_id))
message_analysis(message_id uuid pk fk messages, sentiment_label text, sentiment_scores jsonb,
      emotion_probs jsonb, emotion_labels text[], intent_label text, intent_scores jsonb,
      model_versions jsonb, latency_ms int, created_at)
risk_scores(id bigserial pk, conversation_id fk, message_id fk, probability numeric(5,4),
      raw_score numeric, features jsonb, shap_top jsonb, model_version text, created_at)
handoff_requests(id uuid pk, conversation_id fk, requested_by text check (requested_by in ('customer','bot','system')),
      reason text, created_at, accepted_by fk users null, accepted_at)

-- tickets
tickets(id uuid pk, ticket_number text unique, conversation_id fk null, customer_id fk users,
      assignee_id fk users null, team_id fk null, intent text, subject text, description text,
      priority text check (priority in ('low','medium','high','urgent')),
      status text check (status in ('open','in_progress','waiting_customer','resolved','closed')),
      created_at, updated_at, resolved_at, sla_due_at)
ticket_events(id bigserial pk, ticket_id fk, actor_id fk users null, type text, payload jsonb, created_at)  -- audit trail
assignments(id uuid pk, conversation_id fk null, ticket_id fk null, executive_id fk users,
      assigned_by fk users null, method text check (method in ('manual','suggested','auto')), assigned_at, unassigned_at)

-- alerts & feedback
alerts(id uuid pk, conversation_id fk, risk_score_id fk, severity text check (severity in ('medium','high','critical')),
      status text check (status in ('open','acknowledged','resolved')), reason text,
      created_at, acknowledged_by fk users null, acknowledged_at, resolved_at)
customer_feedback(id uuid pk, conversation_id fk, ticket_id fk null, rating smallint check (rating between 1 and 5),
      comment text, created_at)
prediction_feedback(id uuid pk, target_type text, target_id uuid, field text,  -- e.g. 'intent','escalation'
      corrected_value text, user_id fk, created_at)   -- human corrections, future training data
escalation_outcomes(conversation_id uuid pk fk, escalated bool, labelled_by fk users, labelled_at)

-- config & analytics
settings(key text pk, value jsonb, updated_by fk users, updated_at)   -- alert thresholds etc.
model_registry_cache(name text pk, version text, mlflow_run_id text, activated_at)
metrics_hourly(bucket timestamptz, team_id uuid null, executive_id uuid null, metric text, value numeric,
      primary key (bucket, team_id, executive_id, metric))
audit_log(id bigserial pk, actor_id uuid, action text, entity text, entity_id uuid, payload jsonb, ip inet, created_at)
```

Indexes: `messages(conversation_id, created_at)`, `conversations(status, current_risk desc)`, `risk_scores(conversation_id, created_at desc)`, `alerts(status, created_at desc)`, `tickets(assignee_id, status)`, partial index `conversations where status in ('bot','waiting_human','with_human')`.

Retention: `risk_scores` grows by one row per message. Partition monthly once it passes ~10M rows.

---

## 7. API endpoint design (`/api/v1`)

| Method | Path | Roles | Purpose |
|---|---|---|---|
| POST | /auth/register | public | Customer sign-up |
| POST | /auth/login | public | Returns access token, sets refresh cookie |
| POST | /auth/refresh | cookie | Rotate refresh, new access token |
| POST | /auth/logout | any | Revoke refresh |
| GET | /auth/me | any | Current user + role |
| POST | /auth/ws-ticket | any | Short-lived (30 s) one-time WS ticket |
| **Customer** | | | |
| POST | /conversations | customer | Start conversation |
| GET | /conversations | customer: own · staff: filtered | List |
| GET | /conversations/{id} | owner / staff | Detail |
| GET | /conversations/{id}/messages?before=&limit= | owner / staff | Paginated history (cursor) |
| POST | /conversations/{id}/messages | owner / assigned staff | Send message (idempotent via `client_message_id`) |
| POST | /conversations/{id}/handoff | owner | Request a human |
| POST | /conversations/{id}/feedback | owner | CSAT rating + comment |
| POST | /tickets | customer / staff | Create ticket |
| GET | /tickets, /tickets/{id} | owner / staff | Track tickets |
| GET | /tickets/{id}/events | owner (public events) / staff | Timeline |
| **Executive** | | | |
| GET | /monitor/conversations?status=&min_risk=&sort=risk | staff | Live monitor list |
| GET | /conversations/{id}/analysis | staff | Per-message sentiment/emotion/intent |
| GET | /conversations/{id}/risk | staff | Risk timeline |
| GET | /conversations/{id}/risk/latest/explanation | staff | SHAP top-k + feature values |
| POST | /conversations/{id}/assign | supervisor/admin (executive: self-assign) | Assign |
| POST | /conversations/{id}/accept | executive | Take a waiting handoff |
| PATCH | /conversations/{id} | assigned / supervisor | Status: resolve, close, mark escalated |
| PATCH | /tickets/{id} | staff | Status, priority, assignee |
| GET | /alerts?status= | staff | Alert queue |
| POST | /alerts/{id}/acknowledge, /alerts/{id}/resolve | staff | Alert actions |
| POST | /predictions/feedback | staff | Correct a prediction |
| GET | /analytics/overview?from=&to= | staff | KPIs |
| GET | /analytics/sentiment-trend, /analytics/emotion-distribution, /analytics/intent-distribution | staff | Charts |
| GET | /analytics/executives?from=&to= | supervisor/admin | Performance |
| GET | /executives/suggest?conversation_id= | supervisor | Suggested assignee |
| **Admin** | | | |
| GET/POST/PATCH | /admin/users | admin | Manage users and roles |
| GET/PUT | /admin/settings/alerts | supervisor/admin | Thresholds, hysteresis |
| GET | /admin/models | admin | Active model versions + metrics |
| POST | /admin/models/reload | admin | Hot reload |
| GET | /healthz, /readyz, /metrics | internal | Ops |

Conventions: cursor pagination, RFC 7807 problem+json errors, ISO-8601 UTC times, UUID ids.

---

## 8. WebSocket event architecture

**Connection**: `GET /ws?ticket=<one-time ticket>`. The server validates the ticket (Redis `GETDEL`) and binds `user_id` and role. Heartbeat: server `ping` every 25 s; the socket is dropped after 2 missed pongs.

**Envelope**
```json
{ "type": "risk.updated", "id": "evt_…", "ts": "2026-12-09T10:00:00Z",
  "room": "conversation:<uuid>", "seq": 1842, "data": { … } }
```
`seq` is per room. A client that sees a gap refetches over REST, so state recovers after a reconnect.

**Rooms** (subscription checked against role on every `subscribe`)

| Room | Who may join |
|---|---|
| `user:{id}` | that user |
| `conversation:{id}` | owner customer, assigned executive, supervisors/admins |
| `staff:monitor` | executives, supervisors, admins |
| `staff:alerts` | executives, supervisors, admins |
| `team:{id}` | team members, supervisors |

**Client → server**: `subscribe`, `unsubscribe`, `typing.start`, `typing.stop`, `message.read`, `pong`.

**Server → client**

| Event | Room(s) | Customer sees? |
|---|---|---|
| `message.created` | conversation | ✅ |
| `typing` | conversation | ✅ |
| `conversation.status_changed` | conversation, staff:monitor | ✅ (status only) |
| `handoff.requested` / `handoff.accepted` | staff:monitor / conversation | ✅ accepted only |
| `ticket.updated` | user:{customer}, staff:monitor | ✅ |
| `analysis.updated` (sentiment/emotion/intent) | **staff-only mirror** `staff:conversation:{id}` | ❌ |
| `risk.updated` (p, delta, top reasons) | staff:monitor, staff:conversation:{id} | ❌ |
| `alert.created` / `alert.updated` | staff:alerts, team:{id} | ❌ |
| `assignment.changed` | user:{executive}, staff:monitor | ❌ |
| `metrics.tick` (every 10 s) | staff:monitor | ❌ |

Because staff-only analysis events go to a separate room (`staff:conversation:{id}`), customer sockets can never receive model outputs, even by mistake.

**Fan-out**: the worker and API publish to Redis channel `events:{room}`. Each gateway instance `PSUBSCRIBE`s to `events:*` and forwards to its local sockets.

---

## 9. Authentication and authorization

- **Passwords**: Argon2id (`argon2-cffi`), minimum length 10, breached-password check optional.
- **Tokens**: access JWT (15 min, `sub`, `role`, `jti`) sent as a Bearer header. Refresh token (7 days) is opaque, stored hashed in `refresh_tokens`, sent as an `HttpOnly; Secure; SameSite=Strict` cookie scoped to `/api/v1/auth`, and rotated on every use. Reuse of an old token revokes the whole token family.
- **WS**: a one-time 30-second ticket from `/auth/ws-ticket`, so JWTs never appear in URLs or logs.
- **RBAC** permission matrix (enforced by a FastAPI dependency `require(perm)`):

| Permission | Customer | Executive | Supervisor | Admin |
|---|---|---|---|---|
| chat on own conversations | ✅ | — | — | — |
| view own tickets | ✅ | — | — | — |
| view analysis / risk / SHAP | ❌ | ✅ (assigned + monitor) | ✅ | ✅ |
| reply to conversation | own | assigned | any | any |
| assign others | ❌ | self only | ✅ | ✅ |
| ack/resolve alerts | ❌ | ✅ | ✅ | ✅ |
| executive performance analytics | ❌ | own | team | all |
| settings / thresholds | ❌ | ❌ | ✅ | ✅ |
| user & model admin | ❌ | ❌ | ❌ | ✅ |

- **Row-level checks** live in the service layer (`assert_can_view_conversation(user, conv)`), not only in routes.
- Staff accounts are created by an admin only, never through public registration.
- Audit log for assignment, status, threshold and role changes.
- CORS restricted to the two app origins; CSRF covered by SameSite=Strict + Bearer access tokens.
- PII: message bodies are stored as-is (needed for support), redacted in logs, and excluded from MLflow artifacts.

---

## 10. Repository folder structure

```
sentinel-ai/
├── README.md
├── LICENSE
├── docker-compose.yml            # postgres, redis, mlflow, api, worker, nginx
├── docker-compose.dev.yml
├── .env.example
├── .github/workflows/            # ci-backend.yml, ci-frontend.yml, ci-ml.yml (lint + unit tests + small smoke train)
├── docs/
│   ├── ARCHITECTURE.md
│   ├── DATASETS.md               # sources, licences, limitations (requirement 10)
│   ├── LABEL_MAPPINGS.md
│   ├── API.md                    # generated from OpenAPI
│   ├── WEBSOCKET_EVENTS.md
│   └── adr/                      # architecture decision records (D1–D7)
├── config/
│   └── models.yaml               # active model names/versions/aliases
├── backend/
│   ├── pyproject.toml
│   ├── alembic/ (env.py, versions/)
│   ├── app/
│   │   ├── main.py
│   │   ├── core/        (config.py, security.py, db.py, redis.py, logging.py, errors.py)
│   │   ├── models/      (user.py, conversation.py, message.py, ticket.py, alert.py, …)
│   │   ├── schemas/
│   │   ├── repositories/
│   │   ├── services/    (auth, conversations, chatbot, tickets, assignment, alerts, analytics)
│   │   ├── api/v1/      (auth.py, conversations.py, tickets.py, monitor.py, alerts.py, analytics.py, admin.py)
│   │   ├── realtime/    (gateway.py, rooms.py, events.py, pubsub.py)
│   │   └── chatbot/     (policy.py, responses.yaml)
│   ├── worker/
│   │   ├── main.py              # stream consumer
│   │   ├── inference.py         # loads models, batched predict
│   │   ├── features.py          # conversation feature builder (imports sentinel_ml)
│   │   ├── alerts.py
│   │   └── rollups.py
│   └── tests/ (unit/, integration/, conftest.py)
├── ml/
│   ├── pyproject.toml           # package: sentinel_ml
│   ├── sentinel_ml/
│   │   ├── preprocessing/ (text.py, dedup.py, splits.py, pii.py)
│   │   ├── data/       (loaders per dataset, label_mapping.py)
│   │   ├── models/     (sentiment.py, emotion.py, intent.py, escalation.py)
│   │   ├── training/   (hf_trainer.py, xgb_trainer.py, calibration.py)
│   │   ├── evaluation/ (metrics.py, multilabel.py, reports.py)
│   │   ├── explain/    (shap_explainer.py, reason_text.py)
│   │   └── features/   (conversation_features.py)   # shared by training and serving
│   ├── label_maps/ (sentiment_v1.yaml, emotion_v1.yaml, intent_v1.yaml)
│   ├── configs/    (sentiment.yaml, emotion.yaml, intent.yaml, escalation.yaml)
│   ├── scripts/    (download_datasets.py, inspect_dataset.py, build_splits.py,
│   │                train_sentiment.py, train_emotion.py, train_intent.py,
│   │                build_escalation_dataset.py, train_escalation.py, evaluate.py, register_model.py)
│   ├── notebooks/  (01_inspect_tweeteval.ipynb, 02_inspect_goemotions.ipynb, 03_inspect_intent.ipynb, 04_inspect_twcs.ipynb)
│   ├── model_cards/
│   ├── reports/    (data/, eval/)   # generated, committed as markdown
│   └── tests/
├── data/                         # git-ignored except README + .gitkeep
│   ├── raw/   interim/   processed/   annotations/
├── models/                       # git-ignored; local copies of registered weights
├── frontend/
│   ├── package.json  pnpm-workspace.yaml
│   ├── apps/customer/  (src/routes, src/features/chat, tickets, feedback)
│   ├── apps/console/   (src/routes, src/features/overview, live, conversation, alerts, tickets, agents, admin)
│   └── packages/ (ui/, api/, realtime/, config/)
├── simulator/                    # synthetic traffic generator for demos/load tests
└── infra/ (nginx/, docker/Dockerfile.api, Dockerfile.worker, Dockerfile.frontend, mlflow/)
```

---

## 11. Development roadmap (≈ 12 weeks)

| Phase | Weeks | Deliverables | Exit criteria |
|---|---|---|---|
| **0. Foundations** | 1 | Repo, CI, docker-compose (PG, Redis, MLflow), coding standards, ADRs for D1–D7 | `docker compose up` gives healthy services |
| **1. Data inspection** | 1–2 | Inspection reports for all datasets, verified licences, label maps v1, leak-safe split scripts, `DATASETS.md`, annotation guideline | Reports reviewed; **your approval before any training code** |
| **2. Model training v1** | 3–5 | Models 1–3 fine-tuned, MLflow runs, model cards; TWCS escalation dataset + weak-label definition; in-domain eval set labelled | Test metrics recorded once; no train/test overlap (automated check) |
| **2b. Model 4** | 5–6 | Features, XGBoost, calibration, SHAP, reason text | Calibrated on a separate split; SHAP sanity checks pass |
| **3. Backend core** (in parallel from wk 2) | 2–6 | Auth/RBAC, conversations, messages, tickets, Alembic, WS gateway, Redis streams, chatbot policy | Integration tests green; authz tests per role |
| **4. Inference integration** | 6–7 | Worker serving all 4 models, events, alerts, feedback capture | p95 message→risk latency < 1.5 s on dev hardware (CPU) |
| **5. Frontend** (in parallel from wk 3) | 3–9 | Customer app, executive console, all screens, live updates | E2E: customer chat → alert seen in console |
| **6. Hardening** | 9–11 | Load test with simulator, ONNX/quantisation trial, security review, observability, docs | 50 concurrent conversations, no dropped events |
| **7. Release** | 12 | Demo script, final evaluation report (real vs proxy vs synthetic clearly separated) | Sign-off |

---

## 12. Team division (four developers)

| Dev | Role | Owns | Interfaces with |
|---|---|---|---|
| **Dev 1: NLP/ML engineer** | Models 1–3 | Dataset inspection for TweetEval, GoEmotions, BANKING77, Bitext; label maps; fine-tuning; multi-label thresholds; model cards; ONNX trial | Dev 2 (shared `sentinel_ml`), Dev 3 (inference contract) |
| **Dev 2: ML/data platform engineer** | Model 4 + MLOps | TWCS processing, weak-label definition, feature pipeline (shared train/serve), XGBoost, calibration, SHAP, MLflow server and registry, inference worker | Dev 1, Dev 3 |
| **Dev 3: Backend engineer** | API + realtime | Schema/Alembic, auth/RBAC, REST endpoints, WS gateway, Redis streams/pub-sub, chatbot policy, alerts, analytics roll-ups, Docker/CI | Dev 2 (worker), Dev 4 (OpenAPI + WS events) |
| **Dev 4: Frontend engineer** | Both dashboards | Monorepo, design system, customer app, executive console, charts, WS client, E2E tests | Dev 3 |

Shared duties: everyone labels part of the 500-message in-domain eval set (needed for inter-annotator agreement); PRs need one reviewer from another area; contracts (OpenAPI, WS event schemas, `inference` I/O schema) are frozen at the end of week 2 and changed only through a PR that all affected devs approve.

---

## 13. Technical challenges, dataset requirements, dependencies, bottlenecks

### Technical challenges
1. **Domain shift.** Tweets (Model 1), Reddit (Model 2) and banking/template queries (Model 3) all differ from live support chat. Public-test scores will overstate real performance. Mitigation: the in-domain eval set, reported separately.
2. **Frustration has no ground-truth label.** It is a proxy mapping; document it in the model card and UI tooltip.
3. **Escalation labels don't exist publicly.** Any number from Model 4 is "performance against a proxy/synthetic label". The final report must say so explicitly.
4. **Template leakage in Bitext.** Requires cluster-grouped splits.
5. **Train/serve skew.** Features computed differently at training and serving time. Mitigation: one shared `conversation_features.py` plus a parity test.
6. **Latency.** Three transformer passes per message on CPU take roughly 100–300 ms in total with batching (to be measured, not assumed). The bot reply path must not wait for all of them.
7. **Calibration drift.** Calibrated on proxy data, so the absolute probability means little in production. Present it as a risk score and recalibrate on real outcomes.
8. **Event ordering and reconnects** across multiple gateway instances. Handled with per-room `seq` + REST resync.
9. **Privacy.** Customers must never see inferences about themselves; staff-only rooms and endpoints enforce this.

### Dataset requirements

| Dataset | Needed for | Status | Licence (verify in Phase 1) |
|---|---|---|---|
| TweetEval sentiment | M1 | ✅ on disk | TweetEval terms + underlying SemEval / Twitter terms; research use |
| "TriageIQ" | M1 | ❓ unknown source | ❓ |
| GoEmotions | M2 | ⬇ download | Check HF card (Google Research release) |
| BANKING77 | M3 | ⬇ download | Check HF card (PolyAI) |
| Bitext Customer Support 27K | M3, bot replies | ✅ on disk | Check Bitext's licence (believed CDLA-Sharing-1.0, unverified) |
| TWCS (Kaggle) | M4, in-domain eval | ✅ on disk | Check Kaggle page (believed CC BY-NC-SA 4.0, non-commercial, unverified) |
| In-domain annotations | Eval for M1–M3 | To create | Ours |
| Synthetic conversations | Tests/demo | To generate | Ours, labelled synthetic |

Licences marked "believed" come from memory and **must be confirmed from the source pages in Phase 1**. Non-commercial terms (e.g. TWCS) would restrict any commercial use of Model 4.

### Dependencies
Python 3.11/3.12, PyTorch 2.x (MPS on Apple Silicon for dev, CUDA GPU recommended for RoBERTa), transformers, datasets, accelerate, evaluate, scikit-learn, xgboost (needs `libomp` on macOS), shap, mlflow, optuna, datasketch (MinHash), fastapi, uvicorn, sqlalchemy[asyncio], asyncpg, alembic, redis, pydantic-settings, argon2-cffi, pyjwt, structlog; Node 20+, pnpm, React 18, TypeScript, Vite, Tailwind, shadcn/ui, Recharts, TanStack Query, Zustand, zod, Playwright; Docker, Postgres 16, Redis 7.

### Potential bottlenecks
- **GPU access.** RoBERTa-base on GoEmotions takes ~40–60 min/epoch on Apple MPS (estimate) versus a few minutes on a T4/A100. Recommendation: Colab/Kaggle GPU for training runs, with MLflow tracking to a reachable server or logged runs synced back.
- **Labelling time** for the in-domain set and the Technical Issue / Subscription intent gaps (~2–3 person-days).
- **TWCS size** (3M tweets). Thread reconstruction needs chunked processing (Polars/DuckDB), not pandas in memory.
- **Inference worker CPU** under load. Scale with more consumers or quantised ONNX.
- **Contract churn** between backend and frontend. Freeze OpenAPI/WS schemas early.

---

## 14. Open decisions (need your answer)

| ID | Question | Recommendation |
|---|---|---|
| D1 | How does the chatbot reply? | Intent-driven response policy using templated replies (from Bitext responses, adapted), with a human handoff on low confidence, high risk or request. **No LLM**, unless you want one. |
| D2 | Frontend: one app or two? | Two apps in one pnpm monorepo |
| D3 | What is "TriageIQ" (link/source)? Is `train-00000-of-00001-3.parquet` it? | If it is that file, drop it from Model 1, because it has no free text. |
| D4 | Emotion label mapping (§3.4), especially Frustration | Approve as proposed |
| D5 | Intent mapping + adding hand-labelled examples for Technical Issue / Subscription | Approve, budget ~300 labelled examples |
| D6 | Escalation data: TWCS weak labels (main) + synthetic (tests/demo only) | Approve, and agree the weak-label rule in Phase 1 |
| D7 | New repo vs reuse of `complaint-esc/complaint-esc` | New `sentinel-ai` repo. Reuse simulator/schema ideas only, not its pretrained models. |
