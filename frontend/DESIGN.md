# Design plan

Two products with two jobs, so they get two looks.

## 1. Customer help chat: "Larkfield" (fictional homeware and outdoor store)

**Job:** get a shopper's problem sorted, and make the hand-over to a person feel like a clear, reassuring moment.
**Audience:** shoppers on a phone or laptop. They are often annoyed, and they never see any model output.

| Token | Value | Use |
|---|---|---|
| Fern | `#2F5D50` | store brand, customer bubbles, primary button |
| Moss ink | `#22302B` | text (the brand's own dark green, not a generic near-black) |
| Sage paper | `#EEF1EE` | page background |
| White | `#FFFFFF` | thread surface, bot bubbles |
| Butter | `#F6E7B0` | a person from the team: their bubbles and the "joined" divider |
| Stone | `#6B7A74` | secondary text, timestamps |

**Type:** Figtree throughout, in 15/22 body, 13/18 meta and 22/28 store name. Weights 400, 500 and 700. Sentence case everywhere.

**Layout:**
```
+------------------+--------------------------------------+
| Larkfield help   |  thread                              |
|                  |   bot  ...                           |
| Common questions |                    customer ...      |
|  Where's my      |   ---- Priya from our team joined -- |
|  order?          |   Priya (butter) ...                 |
|  ...             |                                      |
| Your chats       |  [ message ............ ] [Send]     |
+------------------+--------------------------------------+
```
On mobile the side panel collapses into a row above the thread. Text is left-aligned.

**The one memorable thing:** the hand-over. When a person joins, the thread changes register. A butter divider names them, and their replies stay butter-tinted, so the customer can tell at a glance whether they're talking to the bot or a human.

## 2. Support console: "Convo Intel"

**Job:** tell agents and supervisors which live conversations need a person *now*, and why. It also shows how customer mood moves over time, by team and agent.
**Audience:** staff working a queue for hours, so the screens are dense, calm and fast to scan.

| Token | Value | Use |
|---|---|---|
| Paper | `#F5F6F8` | app background |
| Ink | `#1F2933` | text |
| Rule | `#D9DEE4` | dividers and table lines (borders instead of shadows) |
| Signal blue | `#2457C5` | links, selection, primary actions |
| Risk high | `#C0392B` | high risk, negative sentiment |
| Risk medium | `#B7791F` | medium risk |
| Calm | `#8795A1` | low risk, neutral sentiment |
| Positive | `#2F855A` | positive sentiment |

**Type:** IBM Plex Sans with tabular figures for every number. 14/20 base, 12/16 table meta, 20/26 page titles. No monospace labels and no all-caps.

**Layout:** a narrow left rail with text navigation (Queue, Alerts, Trends, Team, Models). The Queue is a three-pane workspace:
```
+------+-------------------+---------------------------+------------------+
| nav  | queue (by status, | transcript with per-      | Risk now         |
|      |  then risk)       | message sentiment/emotion | Why this score   |
|      |  name  mood tape  | /intent under each        |  (SHAP bars)     |
|      |  risk  waiting    | customer line             | Risk over time   |
|      |                   | [reply ...] [Send]        | Customer history |
+------+-------------------+---------------------------+------------------+
```

**The one memorable thing:** the *mood tape*. Every queue row shows one small tick per customer message, coloured by Model 1's sentiment, so a conversation going sour is visible before you open it. Everything around it stays quiet.

**SHAP ("Why this score"):** diverging horizontal bars from a centre line. Bars that raise risk extend right in the risk colour; bars that lower it extend left in calm grey. Labels are plain language with the feature value. Under the chart: "What the model reacted to. These are associations, not causes."

**Avoided on purpose** (typical generated-UI defaults): cream with terracotta, dark with an acid accent, identical rounded cards with soft shadows, gradients, all-caps eyebrow labels, "A · B · C" meta strings, arrows appended to buttons, monospace data labels, and one radius on everything. In this design, radii carry meaning: 10px for chat bubbles, 6px for inputs and buttons, 3px for tags, and 0 for tables.
