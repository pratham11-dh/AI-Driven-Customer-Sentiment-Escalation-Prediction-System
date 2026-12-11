# Convo Intel: backend, customer chat and support console

This connects the four trained models to a working support system:

- **Customer help chat** (`/chat`): a fictional store, "Larkfield". A rule-based bot answers from Model 3's intent and hands the chat to a person when needed. Customers never see any model output.
- **Support console** (`/console`): for agents and supervisors.
  - **Queue:** a live queue sorted by status and escalation risk.
  - **Conversation view:** each customer message with Model 1–3 readings, plus Model 4's risk now, the **SHAP "Why this score" chart**, risk over time and customer history.
  - **Alerts, Trends and Team pages:** supervisor alerts; sentiment over time overall, by team and by agent; agent performance.
  - **Models page:** each model's real test metrics.

## Run it

```bash
# 1. build the three frontends (once, or after frontend changes)
cd frontend && npm install && npm run build && cd ..
# 2. create the team and replay history (about 2 minutes; needs the trained models)
ml/.venv/bin/python -m backend.seed --reset
# 3. start the server
ml/.venv/bin/python -m uvicorn backend.app.main:app --port 8000
```

Then open:
- http://127.0.0.1:8000/chat: sign in with any name and email.
- http://127.0.0.1:8000/console: sign in as a staff member from the table below.
- http://127.0.0.1:8000/coach: sign in as `tutor` to coach the assistant (see *Coaching* below).

**Demo staff accounts**, created by `backend/seed.py`. These are local demo only; the password is `larkfield-demo`.

| Username | Name | Role | Team |
|---|---|---|---|
| maya | Maya Okafor | supervisor | (all) |
| tom, priya | Tom Becker, Priya Nair | agent | Orders & Delivery |
| daniel, sofia | Daniel Reyes, Sofia Lindqvist | agent | Payments & Refunds |
| arjun, chloe | Arjun Mehta, Chloe Martin | agent | Returns & Products |
| tutor | Coach | tutor (coaching page only) | – |

**Frontend development with hot reload:** keep the server running on port 8000 and run `cd frontend && npm run dev`. Then open http://localhost:5173/chat.html or http://localhost:5173/console.html.

## How a message flows

1. `POST /api/chat/conversations/{id}/messages` stores the message, replies right away, and queues it.
2. The **inference worker**, a single background thread that holds all four models, processes it:
   - Models 1–3 run on the message: sentiment, emotion and intent.
   - Model 4 runs on the conversation so far, with SHAP. Bot replies and agent replies count as the company side, as company replies did in training.
   - **Alert rules** are checked (`pipeline.alert_decisions`). There is at most one open alert of each kind per conversation:
     - `risk`: escalation risk entered the high band, meaning the probability is at least the threshold chosen on validation.
     - `request`: the customer asked for a manager, used "escalate", or mentioned a formal complaint or legal action. These are the same rules as Model 4's weak labels.
   - While the bot is in charge, the **conversation manager** (`dialogue.py`) replies. See the next section.
3. Events go out over the WebSocket `/ws`. Customers can join only their own conversation room, which carries messages and status changes. Model outputs, risk and alerts go only to the staff room.

## How the chatbot talks (`dialogue.py`, offline, no language model)

Larkfield needs no paid API and no internet. Each reply comes from four of our own components:

1. **About 50 situation rules** recognise specific problems: "marked delivered but not received", "charged twice", "replacement also faulty", "discount code invalid", "card I closed", and so on. Each has a precise answer and a follow-up.
2. **Model 3's topic** decides which rules may apply:
   - At 90% confidence or more, Model 3 is trusted, and rules only refine the answer within that topic or a closely related one.
   - Rules may override Model 3 when it is unsure, or when it picks one of its catch-all classes ("other", "general inquiry"). Model 3 is often confidently wrong on everyday wording: it read "my toaster broke after one week" as *other* (99%) and "my discount code says it's invalid" as *account access* (100%).
   - Safety rules always apply.
   - When no rule matches, the bot gives Model 3's general answer for the topic.
   - One wording is strong enough to beat a confident Model 3: "says delivered … never/not …". Model 3 had read it as *payment* when a price was mentioned. Letting the whole not-received rule win instead cost 0.6 points, so only this narrow pattern does.
3. **Memory.** The state is rebuilt each turn from the bot's earlier reply keys:
   - the current issue and how often it has been discussed;
   - the order number (LF-20644, "order no is 123456789", or a bare number);
   - whether the bot asked for the order number, offered a person, or asked "anything else?".

   A short follow-up ("still not working", a bare order number) stays on the current issue.
4. **Tone** from Models 1 and 2. An angry, frustrated or worried customer gets one empathy line per chat. "Again" or "third time" is acknowledged.

**Flow per issue:** first answer (it asks for the order number if needed) → follow-up that offers the right team → hand-over if the issue is still not sorted. A "yes" to an offer hands over to the named team with the order number; a "no" gets "anything else?" and then a goodbye.

**It hands over straight away when:**
- the customer asks for a person or manager, or threatens a formal complaint;
- Model 4 risk is high;
- there is a safety issue, an unrecognised charge, a possibly hacked or locked account, a second faulty replacement, a cancelled order that was delivered anyway, or a charge after cancelling Larkfield Plus;
- the customer angrily says the problem has happened before;
- the bot fails to understand twice.

All replies sit in the learnable reply bank, so tutor coaching (below) can improve any of them. The original wording is refreshed from `dialogue.py` at every start; tutor-written replies are never touched. Store policies (delivery times, 30-day returns, payment methods, countries) belong to the fictional Larkfield store.

**Measured** (`ml/.venv/bin/python -m backend.evaluate_bot` → `ml/reports/bot/`). Topic agreement on Model 3's held-out test split (6,737 labelled messages; the rules were not written against it):

| | Model 3 alone | Larkfield (rules + Model 3) |
|---|---|---|
| all | 99.55% | 99.32% |
| human-written subset (BANKING77, CLINC150) | 98.99% | 98.86% |

Rules give a more specific answer for 16% of these messages. The bot disagrees with the label on 16 messages:
- 14 are "I chose the wrong size, how do I change my order?", which the data labels *general inquiry* and Larkfield answers with the exchange steps;
- 2 are genuinely wrong: off-topic messages ("cancel my reservation at Red Robin", "swap chili in the recipe").

A first version that let every rule override Model 3 scored 94.3%, which is why rules are now limited.

`scenario_replies.md` lists the first reply to all 50 coaching openings with the real models: 44 specific answers, 2 correct general answers, 3 hand-overs and 1 reply to thanks. **The scenarios and rules were written by the same developer, so this is a demo, not an accuracy figure.** The real check is tutor coaching.

**Limits.**
- Wording outside the rules relies on Model 3, which is weaker on informal, real-world text.
- The bot cannot look up real orders or take actions; it tells the customer what to do or hands over.
- It answers in English only.

## Customer chat page (`/chat`)

- **Case details panel** (right side; "Details" toggles it, and it slides over the chat on small screens). Every field copies with one click:
  - the case reference (`LFC-yymmdd-id`);
  - the order numbers, issue, team handling the chat, amounts, phone numbers and emails the customer typed;
  - the customer's name and email, and the start time.

  It also has a progress tracker (assistant → waiting for team → with a person → closed), **Copy all details**, **Copy chat**, and **Download .txt**. Data comes from `GET /api/chat/conversations/{id}/details` (`case_info.py`). It is built only from the customer's own words and the assistant's chosen replies, so no model scores are shown.
- **Suggested replies**: one-tap chips that fit the assistant's last message, for example "Yes, please / No thanks" after an offer, or "I don't have the order number" after it asks for one. Each chip leads to a tested reply (`test_suggested_replies_lead_somewhere_sensible`).
- Order numbers inside messages are copy chips, and every message has a copy button.
- Interface touches:
  - an animated welcome screen with topic cards;
  - message animations;
  - a typing indicator and presence dot;
  - a star rating with hover;
  - toasts.

  All animations respect the reduced-motion setting.
- UI components from **React Bits** (ShinyText, SpotlightCard, ClickSpark, BlurText, CountUp) are copied unchanged into `frontend/src/vendor/reactbits/` with their licence (MIT + Commons Clause: free to use inside an app, but the components themselves may not be resold). Animation uses the `motion` package (MIT). Both are bundled at build time, so the app still runs fully offline.

## Historic data on the Trends and Team pages

`backend/seed.py` replays about 700 **real** English retail conversations from the **held-out** validation and test period of the Twitter support dataset (2017). No model was trained on them. Their dates are shifted to end today.

Every sentiment, emotion, intent, risk score and alert shown for them is produced by our models on the real text, through the same pipeline as live chats.

**Not real:** the team structure, the agent names, and which agent "handled" which replayed conversation. Replayed conversations have **no customer ratings**, because the dataset has none, so ratings only come from live chats. The console says this on the Trends page and marks replayed conversations.

## Differences from the architecture draft (`docs/ARCHITECTURE.md`)

| Draft | Built | Why |
|---|---|---|
| PostgreSQL | SQLite (SQLAlchemy, so `CONVO_DB_URL` can point at Postgres) | No Postgres on this machine; one-command local run |
| Redis Streams + worker process | One in-process worker thread with a queue | Same separation (requests never wait for the models) without Redis. Scale-out would need the Redis design. |
| Refresh tokens, WS tickets | Signed bearer tokens (12 h); WS token in the query string | Enough for a local demo; not production auth |
| Two-app monorepo | One Vite project with two entry pages (`chat.html`, `console.html`) | Separate bundles, so customer pages never load console code |

## Coaching: a tutor teaches the assistant (`api_coaching.py`, `learning.py`, `coaching/scenarios.json`)

**50 written scenarios** cover the 11 topics, four customer moods (calm 20, annoyed 12, angry 10, confused 8) and three difficulties. Each gives the tutor a situation, an opening line, the customer's goal, what a good answer looks like, and whether a person should take over. They are role-play briefs written for this project, not data.

**A session:** the tutor plays the customer at `/coach`. The chat goes through the real pipeline (all four models), but it is kept out of the support queue, alerts and analytics. Under each message the tutor sees the topic the bot acted on. At the end the tutor gives four 1–5 scores (understanding, helpfulness, tone, overall), a hand-over verdict and notes. For each message the tutor can also rate a bot reply, write a better reply, or correct the topic.

**How the assistant changes.** It has no language model, so it only says replies that exist in its reply bank:

| Feedback | Effect |
|---|---|
| Better reply | Added as a new wording for that situation, and used from the next chat. Its starting score is 3.5, above the original's 3.0. If the tutor also corrected the topic, the reply is filed under the corrected topic. |
| Reply rating | Goes into that wording's average. The bot picks wordings by UCB1: rating average plus a small bonus for rarely used ones. An unrated reply gets the session's helpfulness score at half weight. |
| Poor ratings | A wording averaging under 2 after 3 ratings is retired, as long as another wording exists for that situation. |
| Topic correction | For near-identical messages (similarity ≥ 0.85), the bot uses the corrected topic. Each correction is also exported as a human label for retraining Model 3. Model 3 itself is not retrained live. |
| Notes | Stored and listed on the progress page. They are **not** applied automatically: turn them into a better reply to change the bot. |

Corrections and new replies also apply to real customer chats at `/chat`.

**Is it improving?** The `/coach#progress` page shows:
- the overall score per chat, with a 5-chat rolling average;
- first and latest scores for scenarios coached more than once, which is the fairest comparison;
- the reply bank, with uses, ratings and retired wordings.

**Dataset exports:**
- `GET /api/coach/export/sessions.jsonl`: one line per scored session, with transcript, model outputs, scores and edits.
- `GET /api/coach/export/intent_corrections.csv`

To start over, run `ml/.venv/bin/python -m backend.reset_coaching`. This deletes coaching data only.

Limits: scores come from one tutor and are subjective. Different scenarios differ in difficulty, so a rising average across *different* scenarios is weaker evidence than a repeat of the same scenario.

## Tests

```bash
ml/.venv/bin/python -m pytest backend/tests/test_api.py backend/tests/test_coaching.py backend/tests/test_dialogue.py   # API, coaching, conversation manager
ml/.venv/bin/python -m pytest backend/tests/test_real_models.py  # one live message through all four real models
```

Run the stand-in tests and the real-model test in **separate** pytest processes. The first sets `CONVO_FAKE_MODELS=1`: keyword stand-ins that check routing only and are never used for real analysis.

## Limitations

- The bot uses fixed templates. It cannot look up real orders.
- Model 4 risk is trained on public Twitter conversations with rule-based labels (see `ml/escalation/README.md`). Treat the risk level as a way to **prioritise**, not as a verdict: at the alert threshold, most flagged conversations do not end up escalated.
- Models 1–3 are English-only.
