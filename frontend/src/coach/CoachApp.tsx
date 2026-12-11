import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { makeApi, timeOf } from "../shared/api";

const api = makeApi("larkfield_coach_token");

type Scenario = {
  id: string; title: string; topic: string; difficulty: string; mood: string; situation: string; opening: string;
  customer_goal: string; good_outcome: string; should_hand_over: string; times_coached?: number; last_overall?: number | null;
};
type Variant = { id: number; key: string; source: string; uses: number; mean_rating: number | null; ratings: number; active: boolean };
type Msg = {
  id: number; sender: string; text: string; created_at: string; variant?: Variant | null;
  analysis?: { sentiment: string; intent: string; intent_confidence: number; bot_intent: string | null; emotions: string[] | null } | null;
  feedback?: { rating: number | null; better_reply: string | null; corrected_intent: string | null };
};
type Learned = {
  ratings: number; credited_from_session: number; new_replies: { key: string; text: string }[];
  topic_corrections: { text: string; from: string; to: string }[]; retired: { key: string; text: string; why: string }[];
};
type Session = {
  id: number; status: string; scenario: Scenario; chat_status: string; handoff_reason: string | null;
  risk: { probability: number | null; level: string | null }; scores: Record<string, number> | null;
  handover_verdict: string | null; notes: string | null; learned: Learned | null; bot_typing: boolean; messages: Msg[];
};

const label = (s: string) => s.replace(/_/g, " ");
const SCORE_ROWS: [string, string][] = [
  ["understanding", "Understood the problem"], ["helpfulness", "Actually helped"], ["tone", "Tone and empathy"],
  ["overall", "Overall"],
];
const VERDICT_TEXT: Record<string, string> = {
  right_time: "Handed over at the right moment", too_early: "Handed over too early", too_late: "Handed over, but too late",
  should_have: "Should have handed over and didn't", not_needed: "No hand-over needed, and none happened",
};
const SMALL_TEXT: Record<string, string> = {
  greeting: "Greeting", hello_back: "Hello back", thanks: "Reply to thanks", ack: "Reply to OK", goodbye: "Goodbye",
  declined: "Customer said no to a person", clarify: "Clarifying question", not_understood: "Didn't understand",
  order_noted: "Order number noted",
};
const KEY_TEXT = (k: string) => {
  const i = k.lastIndexOf(":");
  const head = k.slice(0, i);
  const pos = k.slice(i + 1);
  if (SMALL_TEXT[head]) return SMALL_TEXT[head];
  if (head.startsWith("handoff_")) return `Hand-over (${label(head.slice(8))})`;
  const [area, sit] = head.split(".");
  const what = sit === "general" ? `${label(area)} (general)` : `${label(area)}: ${label(sit ?? "")}`;
  return `${what} · ${pos === "0" ? "first answer" : "follow-up"}`;
};

export default function CoachApp() {
  const [me, setMe] = useState<{ name: string } | null>(null);
  const [view, setView] = useState<"coach" | "progress">(location.hash === "#progress" ? "progress" : "coach");
  useEffect(() => {
    if (api.token()) api.get<{ name: string }>("/api/coach/me").then(setMe).catch(() => api.setToken(null));
  }, []);
  useEffect(() => {
    const f = () => setView(location.hash === "#progress" ? "progress" : "coach");
    window.addEventListener("hashchange", f);
    return () => window.removeEventListener("hashchange", f);
  }, []);
  if (!me) return <Login onIn={setMe} />;
  return (
    <div className="coach">
      <header className="coach-top">
        <div className="brand">Larkfield <span>coaching</span></div>
        <nav>
          <a href="#" aria-current={view === "coach" ? "page" : undefined}>Practice</a>
          <a href="#progress" aria-current={view === "progress" ? "page" : undefined}>Is it improving?</a>
        </nav>
        <div className="who">{me.name}<button className="link" onClick={() => { api.setToken(null); setMe(null); }}>Sign out</button></div>
      </header>
      {view === "coach" ? <Practice /> : <Progress />}
    </div>
  );
}

function Login({ onIn }: { onIn: (u: { name: string }) => void }) {
  const [u, setU] = useState("tutor");
  const [p, setP] = useState("");
  const [err, setErr] = useState("");
  const go = async (e: React.FormEvent) => {
    e.preventDefault();
    setErr("");
    try {
      const r = await api.post<{ token: string }>("/api/auth/staff", { username: u, password: p });
      api.setToken(r.token);
      onIn(await api.get("/api/coach/me"));
    } catch (x) {
      api.setToken(null);
      setErr((x as Error).message);
    }
  };
  return (
    <form className="coach-login" onSubmit={go}>
      <h1>Coach the Larkfield assistant</h1>
      <p className="quiet">You play the customer. Afterwards you score the assistant, and your feedback changes how it answers next time.</p>
      <label>Username<input value={u} onChange={(e) => setU(e.target.value)} autoComplete="username" /></label>
      <label>Password<input type="password" value={p} onChange={(e) => setP(e.target.value)} autoComplete="current-password" /></label>
      {err && <p className="error">{err}</p>}
      <button className="primary wide">Sign in</button>
    </form>
  );
}

function Practice() {
  const [data, setData] = useState<{ scenarios: Scenario[]; topics: string[]; verdicts: string[] } | null>(null);
  const [pick, setPick] = useState<Scenario | null>(null);
  const [session, setSession] = useState<Session | null>(null);
  const [filter, setFilter] = useState("all");
  const load = useCallback(() => api.get<typeof data>("/api/coach/scenarios").then(setData), []);
  useEffect(() => { load(); }, [load]);
  if (!data) return <p className="pad quiet">Loading scenarios…</p>;
  const shown = data.scenarios.filter((s) => filter === "all" || (filter === "todo" ? !s.times_coached : s.topic === filter));
  const done = data.scenarios.filter((s) => s.times_coached).length;
  return (
    <div className="practice">
      <aside className="scenarios">
        <div className="scen-head">
          <strong>Scenarios</strong> <span className="quiet num">{done} of {data.scenarios.length} coached</span>
          <select value={filter} onChange={(e) => setFilter(e.target.value)} aria-label="Filter scenarios">
            <option value="all">All topics</option>
            <option value="todo">Not coached yet</option>
            {[...new Set(data.scenarios.map((s) => s.topic))].map((t) => <option key={t} value={t}>{label(t)}</option>)}
          </select>
        </div>
        <ol>
          {shown.map((s) => (
            <li key={s.id}>
              <button aria-current={pick?.id === s.id ? "true" : undefined}
                onClick={() => { if (!session || session.status === "scored" || confirm("Leave this chat unscored?")) { setPick(s); setSession(null); } }}>
                <span className="sid num">{s.id}</span>
                <span className="stitle">{s.title}</span>
                <span className="smeta"><i className={`mood ${s.mood}`}>{s.mood}</i> {s.difficulty}{s.times_coached ? <> · <b className="num">{s.last_overall}/5</b></> : null}</span>
              </button>
            </li>
          ))}
        </ol>
      </aside>
      <section className="stage">
        {!pick ? (
          <div className="empty-stage">
            <h2>Pick a scenario on the left</h2>
            <p className="quiet">Each one gives you a customer to play. Stay in character, push back the way a real customer would, then click <b>Finish and score</b>.</p>
          </div>
        ) : (
          <Run key={pick.id + (session?.id ?? "new")} scenario={pick} session={session} setSession={setSession}
            topics={data.topics} verdicts={data.verdicts} onScored={load} />
        )}
      </section>
    </div>
  );
}

function Brief({ s, onUse }: { s: Scenario; onUse?: (t: string) => void }) {
  return (
    <div className="brief">
      <div className="brief-title"><span className="num quiet">{s.id}</span> {s.title} <i className={`mood ${s.mood}`}>{s.mood}</i></div>
      <dl>
        <dt>You are</dt><dd>{s.situation}</dd>
        <dt>You want</dt><dd>{s.customer_goal}</dd>
        <dt>Open with</dt><dd>“{s.opening}”{onUse && <button className="link small" onClick={() => onUse(s.opening)}>use this</button>}</dd>
        <dt>A good answer</dt><dd>{s.good_outcome}</dd>
        <dt>Hand to a person?</dt><dd>{s.should_hand_over}</dd>
      </dl>
    </div>
  );
}

function Run({ scenario, session, setSession, topics, verdicts, onScored }: {
  scenario: Scenario; session: Session | null; setSession: (s: Session) => void; topics: string[]; verdicts: string[];
  onScored: () => void;
}) {
  const [text, setText] = useState("");
  const [err, setErr] = useState("");
  const [scoring, setScoring] = useState(false);
  const end = useRef<HTMLDivElement>(null);

  useEffect(() => { end.current?.scrollIntoView({ block: "end" }); }, [session?.messages.length, session?.bot_typing, scoring]);
  useEffect(() => {                                   // wait for the bot's reply
    if (!session?.bot_typing) return;
    const t = window.setTimeout(() => api.get<Session>(`/api/coach/sessions/${session.id}`).then(setSession), 600);
    return () => window.clearTimeout(t);
  }, [session, setSession]);

  const start = async () => {
    setErr("");
    try { setSession(await api.post<Session>("/api/coach/sessions", { scenario_id: scenario.id })); }
    catch (x) { setErr((x as Error).message); }
  };
  const send = async (e?: React.FormEvent) => {
    e?.preventDefault();
    if (!session || !text.trim()) return;
    const t = text;
    setText("");
    try { setSession(await api.post<Session>(`/api/coach/sessions/${session.id}/messages`, { text: t })); }
    catch (x) { setErr((x as Error).message); setText(t); }
  };

  if (!session) {
    return (
      <div className="run">
        <Brief s={scenario} />
        {err && <p className="error">{err}</p>}
        <button className="primary" onClick={start}>Start chat as this customer</button>
      </div>
    );
  }
  const scored = session.status === "scored";
  const handed = session.chat_status === "waiting";
  return (
    <div className="run">
      <details className="brief-fold" open={session.messages.length < 3}>
        <summary>Your role: {scenario.title}</summary>
        <Brief s={scenario} onUse={scored ? undefined : (t) => setText(t)} />
      </details>
      <div className="transcript">
        {session.messages.map((m) => <Turn key={m.id} m={m} />)}
        {session.bot_typing && <div className="turn bot"><div className="bubble typing">Larkfield is typing…</div></div>}
        {handed && <div className="handed">The assistant handed this chat to a person ({session.handoff_reason}). In real use an agent would join now — this is a good place to score.</div>}
      </div>
      {scored && session.learned ? (
        <LearnedPanel s={session} />
      ) : scoring ? (
        <ScoreForm s={session} topics={topics} verdicts={verdicts} onCancel={() => setScoring(false)}
          onDone={(s) => { setSession(s); onScored(); }} />
      ) : (
        <form className="composer" onSubmit={send}>
          <textarea value={text} rows={2} placeholder={handed ? "The chat was handed over. You can still type, or score it now." : "Type as the customer…"}
            onChange={(e) => setText(e.target.value)}
            onKeyDown={(e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); send(); } }} />
          <div className="composer-actions">
            <button className="primary" disabled={!text.trim() || session.bot_typing}>Send</button>
            <button type="button" className="plain" disabled={session.bot_typing || !session.messages.some((m) => m.sender === "customer")}
              onClick={() => setScoring(true)}>Finish and score</button>
          </div>
          {err && <p className="error">{err}</p>}
        </form>
      )}
      <div ref={end} />
    </div>
  );
}

function Turn({ m }: { m: Msg }) {
  if (m.sender === "customer") {
    const a = m.analysis;
    const fixed = a && a.bot_intent && a.bot_intent !== a.intent;
    return (
      <div className="turn you">
        <div className="bubble">{m.text}</div>
        <div className="meta">
          {timeOf(m.created_at)}
          {a ? <> · topic <b>{label(a.bot_intent ?? a.intent)}</b>{fixed ? <> (model said {label(a.intent)}; your earlier correction used)</> : <> ({Math.round(a.intent_confidence * 100)}%)</>} · {a.sentiment}{a.emotions?.length ? ` · ${a.emotions.join(", ")}` : ""}</> : " · reading…"}
        </div>
      </div>
    );
  }
  const v = m.variant;
  return (
    <div className="turn bot">
      <div className="bubble">{m.text}</div>
      {v && <div className="meta">{timeOf(m.created_at)} · {KEY_TEXT(v.key)} · {v.source === "tutor" ? "written by a tutor" : "original"}{v.mean_rating != null ? ` · rated ${v.mean_rating}/5` : ""}</div>}
    </div>
  );
}

function Stars({ value, onChange, name }: { value: number | null; onChange: (n: number) => void; name: string }) {
  return (
    <span className="seg" role="radiogroup" aria-label={name}>
      {[1, 2, 3, 4, 5].map((n) => (
        <button type="button" key={n} role="radio" aria-checked={value === n} className={value === n ? "on" : ""} onClick={() => onChange(n)}>{n}</button>
      ))}
    </span>
  );
}

type Note = { rating: number | null; better_reply: string; corrected_intent: string };
const EMPTY_NOTE: Note = { rating: null, better_reply: "", corrected_intent: "" };

function ScoreForm({ s, topics, verdicts, onCancel, onDone }: {
  s: Session; topics: string[]; verdicts: string[]; onCancel: () => void; onDone: (s: Session) => void;
}) {
  const [scores, setScores] = useState<Record<string, number | null>>({ understanding: null, helpfulness: null, tone: null, overall: null });
  const [verdict, setVerdict] = useState("");
  const [notes, setNotes] = useState("");
  const [per, setPer] = useState<Record<number, Note>>({});
  const [open, setOpen] = useState<Record<number, boolean>>({});
  const [err, setErr] = useState("");
  const [busy, setBusy] = useState(false);
  const set = (id: number, patch: Partial<Note>) =>
    setPer((p) => ({ ...p, [id]: { ...EMPTY_NOTE, ...p[id], ...patch } }));
  const ready = Object.values(scores).every((v) => v != null);

  const submit = async () => {
    setBusy(true);
    setErr("");
    try {
      const messages = Object.entries(per).map(([id, n]) => ({
        message_id: Number(id), rating: n.rating, better_reply: n.better_reply.trim() || null, corrected_intent: n.corrected_intent || null,
      }));
      onDone(await api.post<Session>(`/api/coach/sessions/${s.id}/score`, { scores, handover_verdict: verdict || null, notes, messages }));
    } catch (x) { setErr((x as Error).message); }
    setBusy(false);
  };

  return (
    <div className="score">
      <h2>Score this chat</h2>
      <div className="score-grid">
        {SCORE_ROWS.map(([k, t]) => (
          <div className="score-row" key={k}><span>{t}</span><Stars name={t} value={scores[k]} onChange={(n) => setScores({ ...scores, [k]: n })} /></div>
        ))}
        <div className="score-row">
          <span>Hand-over to a person</span>
          <select value={verdict} onChange={(e) => setVerdict(e.target.value)}>
            <option value="">Choose…</option>
            {verdicts.map((v) => <option key={v} value={v}>{VERDICT_TEXT[v] ?? label(v)}</option>)}
          </select>
        </div>
      </div>

      <h3>Message by message <span className="quiet small">optional — this is what teaches it most</span></h3>
      <ol className="per-msg">
        {s.messages.filter((m) => m.sender === "customer" || (m.variant && m.variant.key !== "greeting:0")).map((m) => (
          m.sender === "customer" ? (
            <li key={m.id} className="pm you">
              <p>“{m.text}”</p>
              <label className="small">Topic the assistant used: <b>{label(m.analysis?.bot_intent ?? m.analysis?.intent ?? "unknown")}</b>. Correct topic:
                <select value={per[m.id]?.corrected_intent ?? ""} onChange={(e) => set(m.id, { corrected_intent: e.target.value })}>
                  <option value="">it was right</option>
                  {topics.map((t) => <option key={t} value={t}>{label(t)}</option>)}
                </select>
              </label>
            </li>
          ) : (
            <li key={m.id} className="pm bot">
              <p>{m.text}</p>
              <div className="pm-row">
                <Stars name="Rate this reply" value={per[m.id]?.rating ?? null} onChange={(n) => set(m.id, { rating: n })} />
                <button type="button" className="link small" onClick={() => setOpen({ ...open, [m.id]: !open[m.id] })}>
                  {open[m.id] ? "cancel rewrite" : "write a better reply"}
                </button>
              </div>
              {open[m.id] && (
                <textarea rows={3} placeholder="Exactly what Larkfield should have said here. It will use this wording next time."
                  value={per[m.id]?.better_reply ?? ""} onChange={(e) => set(m.id, { better_reply: e.target.value })} />
              )}
            </li>
          )
        ))}
      </ol>

      <label className="notes">What should it improve? <span className="quiet small">Saved with the session; general advice is not applied automatically — turn it into a better reply above to change the bot.</span>
        <textarea rows={3} value={notes} onChange={(e) => setNotes(e.target.value)} />
      </label>
      {err && <p className="error">{err}</p>}
      <div className="composer-actions">
        <button className="primary" disabled={!ready || busy} onClick={submit}>{busy ? "Saving…" : "Save scores and teach Larkfield"}</button>
        <button className="plain" onClick={onCancel}>Back to chat</button>
        {!ready && <span className="quiet small">Give all four scores to save.</span>}
      </div>
    </div>
  );
}

function LearnedPanel({ s }: { s: Session }) {
  const l = s.learned!;
  const nothing = !l.new_replies.length && !l.topic_corrections.length && !l.retired.length;
  return (
    <div className="learned">
      <h2>Scored {s.scores!.overall}/5 — what Larkfield took from it</h2>
      <ul>
        <li><b className="num">{l.ratings}</b> reply rating{l.ratings === 1 ? "" : "s"} recorded{l.credited_from_session ? <>, and your helpfulness score was counted (at half weight) for <b className="num">{l.credited_from_session}</b> unrated repl{l.credited_from_session === 1 ? "y" : "ies"}</> : null}. Ratings decide which wording it prefers.</li>
        {l.new_replies.map((r, i) => <li key={i}>New wording for <b>{KEY_TEXT(r.key)}</b>: “{r.text}” — used from the next chat.</li>)}
        {l.topic_corrections.map((c, i) => <li key={i}>Topic fix: “{c.text}” is <b>{label(c.to)}</b>, not {label(c.from)}. Near-identical messages will use your topic; it is also saved as a training label for Model 3.</li>)}
        {l.retired.map((r, i) => <li key={i}>Stopped using “{r.text}” for {KEY_TEXT(r.key)} ({r.why}).</li>)}
      </ul>
      {nothing && <p className="quiet small">No wording or topic changes this time. To change what it says, rate replies low and write a better one.</p>}
      {s.notes && <p className="small"><b>Your notes:</b> {s.notes}</p>}
      <p className="small quiet">Pick another scenario, or repeat this one to check the change took effect.</p>
    </div>
  );
}

type ProgressData = {
  sessions: ({ n: number; title: string; scored_at: string; overall_rolling5: number } & Record<string, number | string>)[];
  replies: { key: string; variants: (Variant & { text: string; retired_reason: string | null })[] }[];
  repeats: { scenario_id: string; title: string; first: number; latest: number; times: number }[];
  notes: { session_id: number; title: string; notes: string; scored_at: string }[];
  totals: Record<string, number>;
};

async function download(path: string, name: string) {
  const res = await fetch(path, { headers: { Authorization: `Bearer ${api.token()}` } });
  const url = URL.createObjectURL(await res.blob());
  const a = Object.assign(document.createElement("a"), { href: url, download: name });
  a.click();
  URL.revokeObjectURL(url);
}

function Progress() {
  const [d, setD] = useState<ProgressData | null>(null);
  useEffect(() => { api.get<ProgressData>("/api/coach/progress").then(setD); }, []);
  const firstLast = useMemo(() => {
    if (!d || d.sessions.length < 10) return null;
    const avg = (xs: typeof d.sessions) => xs.reduce((a, x) => a + Number(x.overall), 0) / xs.length;
    return { first: avg(d.sessions.slice(0, 5)), last: avg(d.sessions.slice(-5)) };
  }, [d]);
  if (!d) return <p className="pad quiet">Loading…</p>;
  const t = d.totals;
  return (
    <div className="progress">
      <div className="stats">
        <div><b className="num">{t.sessions}</b><span>chats scored</span></div>
        <div><b className="num">{t.scenarios_covered}/{t.scenarios_total}</b><span>scenarios coached</span></div>
        <div><b className="num">{t.tutor_replies}</b><span>replies written by tutors</span></div>
        <div><b className="num">{t.topic_corrections}</b><span>topic corrections</span></div>
        <div><b className="num">{t.retired}</b><span>replies retired</span></div>
      </div>

      <section className="card">
        <h2>Overall score per chat</h2>
        {d.sessions.length < 2 ? <p className="quiet">Score at least two chats to see a trend.</p> : (
          <>
            <ResponsiveContainer width="100%" height={220}>
              <LineChart data={d.sessions} margin={{ top: 8, right: 16, left: -16, bottom: 0 }}>
                <CartesianGrid stroke="var(--rule-soft)" vertical={false} />
                <XAxis dataKey="n" tick={{ fontSize: 12 }} />
                <YAxis domain={[1, 5]} ticks={[1, 2, 3, 4, 5]} tick={{ fontSize: 12 }} />
                <Tooltip formatter={(v) => v} labelFormatter={(n) => d.sessions[Number(n) - 1]?.title ?? n} />
                <Line dataKey="overall" name="This chat" stroke="var(--calm)" strokeWidth={1} dot={{ r: 2 }} isAnimationActive={false} />
                <Line dataKey="overall_rolling5" name="Last 5 average" stroke="var(--blue)" strokeWidth={2} dot={false} isAnimationActive={false} />
              </LineChart>
            </ResponsiveContainer>
            <p className="small quiet">
              Grey: each chat. Blue: average of the last five.
              {firstLast && <> First five average {firstLast.first.toFixed(1)}, latest five {firstLast.last.toFixed(1)}.</>}
              {" "}Different chats use different scenarios, so the fairest test is the table below: the same scenario coached again.
            </p>
          </>
        )}
      </section>

      <section className="card">
        <h2>Same scenario, coached again</h2>
        {d.repeats.length === 0 ? <p className="quiet">Repeat a scenario after coaching it to see whether your changes helped.</p> : (
          <table><thead><tr><th>Scenario</th><th className="right">First</th><th className="right">Latest</th><th className="right">Times</th></tr></thead>
            <tbody>{d.repeats.map((r) => (
              <tr key={r.scenario_id}><td>{r.scenario_id} {r.title}</td><td className="right num">{r.first}</td>
                <td className={`right num ${r.latest > r.first ? "up" : r.latest < r.first ? "down" : ""}`}>{r.latest}</td><td className="right num">{r.times}</td></tr>
            ))}</tbody></table>
        )}
      </section>

      <section className="card">
        <h2>Reply bank</h2>
        <p className="small quiet">Every wording the assistant has used or been taught. It prefers higher-rated replies but still tries less-used ones now and then; a reply averaging under 2 after 3 ratings is retired if there is an alternative.</p>
        {d.replies.length === 0 ? <p className="quiet">Nothing used yet.</p> : d.replies.map((r) => (
          <div className="bank" key={r.key}>
            <h3>{KEY_TEXT(r.key)}</h3>
            <table><tbody>{r.variants.map((v) => (
              <tr key={v.id} className={v.active ? "" : "retired"}>
                <td className="bank-text">{v.text}</td>
                <td className="nowrap small">{v.source === "tutor" ? "tutor" : "original"}</td>
                <td className="right num nowrap small">{v.uses} used</td>
                <td className="right num nowrap small">{v.mean_rating != null ? `${v.mean_rating}/5 (${v.ratings})` : "unrated"}</td>
                <td className="nowrap small">{v.active ? "" : `retired: ${v.retired_reason}`}</td>
              </tr>
            ))}</tbody></table>
          </div>
        ))}
      </section>

      {d.notes.length > 0 && (
        <section className="card">
          <h2>Improvement notes</h2>
          <ul className="notes-list">{d.notes.map((n) => <li key={n.session_id}><b>{n.title}</b> — {n.notes}</li>)}</ul>
        </section>
      )}

      <section className="card">
        <h2>Dataset</h2>
        <p className="small quiet">Every scored chat with its transcript, model outputs, your scores and edits; and your topic corrections as labels for retraining Model 3.</p>
        <div className="composer-actions">
          <button className="plain" onClick={() => download("/api/coach/export/sessions.jsonl", "larkfield_coaching_sessions.jsonl")}>Download sessions (JSONL)</button>
          <button className="plain" onClick={() => download("/api/coach/export/intent_corrections.csv", "larkfield_topic_corrections.csv")}>Download topic corrections (CSV)</button>
        </div>
      </section>
    </div>
  );
}
