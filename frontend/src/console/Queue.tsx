import { useEffect, useRef, useState } from "react";
import { ago, timeOf } from "../shared/api";
import { EmotionBars, MoodTape, RiskTag, RiskTimeline, ShapChart } from "./Insights";
import { api, Detail, Me, pretty, STATUS_TEXT, Summary } from "./lib";

const VIEWS = [
  { key: "open", label: "All open", q: "status=open&source=live" },
  { key: "waiting", label: "Needs a person", q: "status=waiting&source=live" },
  { key: "mine", label: "Mine", q: "status=open&source=live&mine=true" },
  { key: "history", label: "History", q: "status=resolved&source=all&limit=150" },
];

export default function Queue({ me, tick, openId, onOpen }: { me: Me; tick: number; openId: number | null;
  onOpen: (id: number | null) => void }) {
  const [view, setView] = useState("open");
  const [rows, setRows] = useState<Summary[] | null>(null);

  useEffect(() => {
    const q = VIEWS.find((v) => v.key === view)!.q;
    api.get<Summary[]>(`/api/staff/queue?${q}`).then(setRows).catch(() => setRows([]));
  }, [view, tick]);

  const waiting = rows?.filter((r) => r.status === "waiting").length ?? 0;
  return (
    <div className="queue-layout">
      <section className="list-pane" aria-label="Conversations">
        <div className="tabs" role="tablist">
          {VIEWS.map((v) => (
            <button key={v.key} role="tab" aria-selected={view === v.key} className={view === v.key ? "on" : ""}
              onClick={() => setView(v.key)}>
              {v.label}{v.key === "open" && waiting > 0 && <span className="count">{waiting}</span>}
            </button>
          ))}
        </div>
        <ul className="conv-list">
          {rows === null && <li className="quiet pad">Loading conversations</li>}
          {rows?.length === 0 && (
            <li className="quiet pad">
              {view === "history" ? "No resolved conversations yet." :
                "No open conversations. New chats from the help page appear here as they arrive."}
            </li>
          )}
          {rows?.map((r) => (
            <li key={r.id}>
              <button className={`conv ${openId === r.id ? "sel" : ""} ${r.status}`} onClick={() => onOpen(r.id)}>
                <span className="c-top">
                  <span className="c-name">{r.customer.name}</span>
                  <RiskTag level={r.risk?.level} times={r.risk?.times_typical} />
                </span>
                <span className="c-text">{r.last_message?.text ?? "No messages yet"}</span>
                <span className="c-bottom">
                  <MoodTape mood={r.mood} />
                  <span className="c-meta">
                    {r.status === "waiting" ? `Waiting ${ago(r.waiting_since).replace(" ago", "")}` :
                      r.status === "agent" ? (r.agent?.id === me.id ? "With you" : r.agent?.name) :
                      r.status === "resolved" ? ago(r.updated_at) : STATUS_TEXT[r.status]}
                  </span>
                </span>
              </button>
            </li>
          ))}
        </ul>
      </section>
      {openId ? <Conversation id={openId} me={me} tick={tick} onClose={() => onOpen(null)} /> :
        <section className="detail-empty"><p>Choose a conversation to see the transcript, the model's reading of each
          message and why it was flagged.</p></section>}
    </div>
  );
}

function Conversation({ id, me, tick, onClose }: { id: number; me: Me; tick: number; onClose: () => void }) {
  const [d, setD] = useState<Detail | null>(null);
  const [draft, setDraft] = useState("");
  const [err, setErr] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const endRef = useRef<HTMLDivElement>(null);

  const load = () => api.get<Detail>(`/api/staff/conversations/${id}`).then(setD).catch((e) => setErr(e.message));
  useEffect(() => { setD(null); setErr(null); load(); }, [id]);
  useEffect(() => { if (d) load(); }, [tick]);
  useEffect(() => { endRef.current?.scrollIntoView({ block: "end" }); }, [d?.messages.length]);

  async function act(path: string, body?: unknown) {
    setBusy(true);
    setErr(null);
    try {
      await api.post(`/api/staff/conversations/${id}/${path}`, body);
      await load();
    } catch (e) {
      setErr((e as Error).message);
    } finally {
      setBusy(false);
    }
  }

  if (!d) return <section className="detail-empty"><p>{err ?? "Loading conversation"}</p></section>;
  const mine = d.agent?.id === me.id && d.status === "agent";
  const lastCustomer = [...d.messages].reverse().find((m) => m.analysis);
  const lr = d.latest_risk;

  return (
    <>
      <section className="detail" aria-label="Transcript">
        <header className="detail-head">
          <div>
            <h2>{d.customer.name}</h2>
            <p className="quiet">
              {STATUS_TEXT[d.status]}{d.agent ? `, ${d.agent.name}` : ""}{d.team ? `, ${d.team}` : ""}.
              Started {new Date(d.started_at).toLocaleString([], { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" })}.
              {d.source === "replay" && " Replayed public conversation (2017), dates shifted."}
            </p>
            {d.handoff_reason && d.source === "live" && <p className="handoff">Handed over: {d.handoff_reason}</p>}
          </div>
          <div className="detail-actions">
            {d.status !== "resolved" && !mine && <button className="primary" disabled={busy} onClick={() => act("accept")}>
              {d.agent ? "Take over" : "Take conversation"}</button>}
            {d.status !== "resolved" && <button className="plain" disabled={busy} onClick={() => act("resolve")}>Resolve</button>}
            <button className="plain" onClick={onClose} aria-label="Close conversation">Close</button>
          </div>
        </header>

        <ol className="transcript">
          {d.messages.map((m) => (
            <li key={m.id} className={`t-msg ${m.sender}`}>
              <div className="t-head">
                <span className="t-who">{m.sender === "customer" ? d.customer.name : m.sender === "bot" ? "Bot" :
                  m.sender_user_id === me.id ? "You" : d.agent?.name ?? "Agent"}</span>
                <span className="t-time">{timeOf(m.created_at)}</span>
              </div>
              <p className="t-text">{m.text}</p>
              {m.sender === "customer" && (m.analysis ? (
                <p className="t-analysis">
                  <span className={`sent ${m.analysis.sentiment}`}>{pretty(m.analysis.sentiment)}</span>
                  <span>{pretty(m.analysis.emotion)}</span>
                  <span>{pretty(m.analysis.intent)} <span className="num quiet">{Math.round(m.analysis.intent_confidence * 100)}%</span></span>
                </p>
              ) : <p className="t-analysis quiet">{m.analyzed ? "No text to analyse" : "Analysing"}</p>)}
            </li>
          ))}
          <div ref={endRef} />
        </ol>

        {d.status !== "resolved" && (
          <form className="reply" onSubmit={async (e) => {
            e.preventDefault();
            if (!draft.trim()) return;
            await act("messages", { text: draft });
            setDraft("");
          }}>
            {err && <p className="error" role="alert">{err}</p>}
            <textarea rows={2} value={draft} disabled={!mine} onChange={(e) => setDraft(e.target.value)}
              placeholder={mine ? "Reply to the customer" : "Take the conversation to reply"}
              onKeyDown={(e) => { if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) e.currentTarget.form?.requestSubmit(); }} />
            <button className="primary" disabled={!mine || !draft.trim() || busy}>Send</button>
          </form>
        )}
        {d.status === "resolved" && d.csat && (
          <p className="csat">Customer rated this {d.csat} out of 5{d.csat_comment ? `: "${d.csat_comment}"` : "."}</p>
        )}
      </section>

      <aside className="rail" aria-label="Model insights">
        <section>
          <h3>Escalation risk now</h3>
          {lr ? (
            <>
              <p className="risk-big"><RiskTag level={lr.level} />
                <span className="num">{(lr.probability * 100).toFixed(1)}%</span></p>
              <p className="quiet">{lr.times_typical}× the average conversation. Alert threshold {(lr.threshold * 100).toFixed(1)}%.</p>
            </>
          ) : <p className="quiet">Scored after the first customer message.</p>}
        </section>
        {lr?.shap && lr.shap.contributions.length > 0 && (
          <section>
            <h3>Why this score</h3>
            <ShapChart items={lr.shap.contributions} />
            <p className="quiet small">What the model reacted to in this conversation (SHAP values). These are
              associations learned from past conversations, not causes.</p>
          </section>
        )}
        <section>
          <h3>Risk over time</h3>
          <RiskTimeline d={d} />
        </section>
        {lastCustomer?.analysis && (
          <section>
            <h3>Emotion in the latest message</h3>
            <EmotionBars emotions={lastCustomer.analysis.emotions} />
          </section>
        )}
        <section>
          <h3>Customer</h3>
          <dl className="facts">
            <dt>Earlier conversations</dt><dd className="num">{d.customer_history.previous_conversations}</dd>
            <dt>Earlier escalations</dt><dd className="num">{d.customer_history.previous_escalations}</dd>
            <dt>First topic</dt><dd>{pretty(d.first_intent) || "n/a"}</dd>
          </dl>
        </section>
        {d.alerts.length > 0 && (
          <section>
            <h3>Alerts</h3>
            <ul className="mini-alerts">
              {d.alerts.map((a) => <li key={a.id}><span className={`dot ${a.status}`} />{a.reason}
                <span className="quiet"> {ago(a.created_at)}, {a.status}</span></li>)}
            </ul>
          </section>
        )}
      </aside>
    </>
  );
}
