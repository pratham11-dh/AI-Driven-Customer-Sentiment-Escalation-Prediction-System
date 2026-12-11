import { FormEvent, ReactNode, useCallback, useEffect, useRef, useState } from "react";
import { AnimatePresence, motion, useReducedMotion } from "motion/react";
import { connectEvents, makeApi, timeOf } from "../shared/api";
import BlurText from "../vendor/reactbits/BlurText";
import ClickSpark from "../vendor/reactbits/ClickSpark";
import ShinyText from "../vendor/reactbits/ShinyText";
import SpotlightCard from "../vendor/reactbits/SpotlightCard";

const api = makeApi("larkfield_token");

type Msg = { id: number; sender: "customer" | "bot" | "agent"; text: string; created_at: string;
  agent_name?: string | null; client_id?: string | null; pending?: boolean };
type Conv = { id: number; status: "bot" | "waiting" | "agent" | "resolved"; started_at: string;
  agent_name: string | null; csat: number | null; messages: Msg[] };
type ConvItem = { id: number; status: string; started_at: string; preview: string | null };
type Details = { case_ref: string; status: Conv["status"]; orders: string[]; issues: string[]; team: string | null;
  agent_name: string | null; emails: string[]; phones: string[]; amounts: string[]; started_at: string;
  message_count: number; suggestions: string[]; customer: { name: string; email: string } };

const TOPICS = [
  { icon: "📦", title: "Track an order", ask: "Where's my order?" },
  { icon: "↩️", title: "Return an item", ask: "I'd like to return an item" },
  { icon: "💳", title: "Refunds", ask: "When will I get my refund?" },
  { icon: "⚠️", title: "Charged twice", ask: "I was charged twice" },
  { icon: "🔐", title: "Sign-in help", ask: "I can't sign in to my account" },
  { icon: "🏷️", title: "Discount codes", ask: "My discount code says it's invalid" },
];
const REF = /\b(LF-\d{4,12}(?:-R)?|LFC-\d{6}-\d{4})\b/g;
const STEPS: { key: Conv["status"]; label: string }[] = [
  { key: "bot", label: "Assistant" }, { key: "waiting", label: "Waiting for team" },
  { key: "agent", label: "With a person" }, { key: "resolved", label: "Closed" },
];

function isNote(m: Msg) {
  return m.sender === "bot" && /(has joined\.|marked as resolved\.)$/.test(m.text);
}

async function copyText(text: string) {
  try {
    await navigator.clipboard.writeText(text);
  } catch {
    const t = document.createElement("textarea");
    t.value = text;
    t.style.position = "fixed";
    t.style.opacity = "0";
    document.body.appendChild(t);
    t.select();
    document.execCommand("copy");
    t.remove();
  }
}

function transcript(conv: Conv, d: Details | null) {
  const head = d ? [`Larkfield help, case ${d.case_ref}`, `Started ${new Date(d.started_at).toLocaleString()}`,
    d.orders.length ? `Order: ${d.orders.join(", ")}` : "", ""].filter((x, i) => x || i === 3) : [];
  const body = conv.messages.map((m) => {
    const who = m.sender === "customer" ? "You" : m.sender === "agent" ? m.agent_name ?? "Support" : "Larkfield assistant";
    return `[${timeOf(m.created_at)}] ${who}: ${m.text}`;
  });
  return [...head, ...body].join("\n");
}

function summary(d: Details) {
  const line = (k: string, v: string | string[] | null | undefined) =>
    v && (!Array.isArray(v) || v.length) ? `${k}: ${Array.isArray(v) ? v.join(", ") : v}` : null;
  return [
    "Larkfield help, case summary",
    line("Case reference", d.case_ref),
    line("Order number", d.orders),
    line("Issue", d.issues),
    line("Handled by", d.agent_name ? `${d.agent_name} (${d.team ?? "support team"})` :
      d.status !== "bot" ? d.team : "Larkfield assistant"),
    line("Status", STEPS.find((s) => s.key === d.status)?.label),
    line("Amounts mentioned", d.amounts),
    line("Phone", d.phones),
    line("Other emails", d.emails),
    line("Name", d.customer.name),
    line("Email", d.customer.email),
    line("Started", new Date(d.started_at).toLocaleString()),
  ].filter(Boolean).join("\n");
}

export default function ChatApp() {
  const [user, setUser] = useState<string | null>(api.token() ? localStorage.getItem("larkfield_name") : null);
  const [convs, setConvs] = useState<ConvItem[]>([]);
  const [conv, setConv] = useState<Conv | null>(null);
  const [details, setDetails] = useState<Details | null>(null);
  const [draft, setDraft] = useState("");
  const [waitingBot, setWaitingBot] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [online, setOnline] = useState(true);
  const [toast, setToast] = useState<string | null>(null);
  const [panelOpen, setPanelOpen] = useState(() => window.innerWidth > 1180);
  const fresh = useRef<Set<number>>(new Set());          // bot messages that arrived live (animate those only)
  const endRef = useRef<HTMLDivElement>(null);
  const inputRef = useRef<HTMLTextAreaElement>(null);

  const copy = useCallback(async (text: string, what: string) => {
    await copyText(text);
    setToast(`${what} copied`);
  }, []);

  useEffect(() => {
    if (!toast) return;
    const t = window.setTimeout(() => setToast(null), 1800);
    return () => window.clearTimeout(t);
  }, [toast]);

  const loadList = useCallback(async () => {
    try {
      setConvs(await api.get<ConvItem[]>("/api/chat/conversations"));
    } catch (e) {
      if ((e as { status?: number }).status === 401) { localStorage.removeItem("larkfield_name"); setUser(null); }
    }
  }, []);

  useEffect(() => {
    if (!user) return;
    loadList().then(async () => {
      const list = await api.get<ConvItem[]>("/api/chat/conversations").catch(() => []);
      const open = list.find((c) => c.status !== "resolved");
      if (open) setConv(await api.get<Conv>(`/api/chat/conversations/${open.id}`));
    });
  }, [user, loadList]);

  // case details for the side panel: refresh whenever the conversation moves on
  const msgCount = conv?.messages.filter((m) => !m.pending).length ?? 0;
  useEffect(() => {
    if (!conv) { setDetails(null); return; }
    const t = window.setTimeout(() => {
      api.get<Details>(`/api/chat/conversations/${conv.id}/details`).then(setDetails).catch(() => undefined);
    }, 150);
    return () => window.clearTimeout(t);
  }, [conv?.id, conv?.status, msgCount]);

  // live updates for the open conversation
  useEffect(() => {
    if (!conv || !api.token()) return;
    const id = conv.id;
    return connectEvents(`token=${api.token()}&conversation=${id}`, (e) => {
      if (e.data.conversation_id !== id) return;
      if (e.type === "message.created") {
        setWaitingBot(false);
        setConv((c) => {
          if (!c || c.messages.some((m) => m.id === e.data.message.id)) return c;
          if (e.data.message.sender !== "customer") fresh.current.add(e.data.message.id);
          return { ...c, status: e.data.status ?? c.status, messages: [...c.messages, e.data.message] };
        });
      }
      if (e.type === "conversation.updated")
        setConv((c) => (c ? { ...c, status: e.data.status, agent_name: e.data.agent_name ?? c.agent_name } : c));
    }, setOnline);
  }, [conv?.id]);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [conv?.messages.length, waitingBot, details?.suggestions.join("|")]);

  useEffect(() => {
    if (!waitingBot) return;
    const t = window.setTimeout(() => setWaitingBot(false), 12000);
    return () => window.clearTimeout(t);
  }, [waitingBot]);

  async function signIn(name: string, email: string) {
    const r = await api.post<{ token: string; user: { name: string } }>("/api/auth/customer", { name, email });
    api.setToken(r.token);
    localStorage.setItem("larkfield_name", r.user.name);
    setUser(r.user.name);
  }

  async function newChat() {
    setError(null);
    const c = await api.post<Conv>("/api/chat/conversations");
    c.messages.forEach((m) => fresh.current.add(m.id));
    setConv(c);
    loadList();
    inputRef.current?.focus();
    return c;
  }

  async function send(text: string) {
    text = text.trim();
    if (!text) return;
    if (/^talk to a person$/i.test(text) && conv?.status === "bot") return askPerson();
    setError(null);
    let c = conv;
    if (!c || c.status === "resolved") c = await newChat();
    const client_id = crypto.randomUUID();
    const temp: Msg = { id: -Date.now(), sender: "customer", text, created_at: new Date().toISOString(),
      client_id, pending: true };
    setConv({ ...c, messages: [...c.messages, temp] });
    setDetails((d) => (d ? { ...d, suggestions: [] } : d));
    setDraft("");
    if (c.status === "bot") setWaitingBot(true);
    try {
      const saved = await api.post<Msg>(`/api/chat/conversations/${c.id}/messages`, { text, client_id });
      setConv((cur) => cur && { ...cur, messages: cur.messages.map((m) => (m.client_id === client_id ? saved : m)) });
      loadList();
    } catch (e) {
      setWaitingBot(false);
      setError((e as Error).message);
      setConv((cur) => cur && { ...cur, messages: cur.messages.filter((m) => m.client_id !== client_id) });
      setDraft(text);
    }
  }

  async function askPerson() {
    if (!conv) return;
    const c = await api.post<Conv>(`/api/chat/conversations/${conv.id}/handoff`);
    c.messages.filter((m) => !conv.messages.some((o) => o.id === m.id)).forEach((m) => fresh.current.add(m.id));
    setConv(c);
  }

  async function endChat() {
    if (!conv) return;
    setConv(await api.post<Conv>(`/api/chat/conversations/${conv.id}/end`));
    loadList();
  }

  async function openConv(id: number) {
    setError(null);
    setConv(await api.get<Conv>(`/api/chat/conversations/${id}`));
  }

  function download() {
    if (!conv) return;
    const url = URL.createObjectURL(new Blob([transcript(conv, details)], { type: "text/plain" }));
    const a = document.createElement("a");
    a.href = url;
    a.download = `larkfield-${details?.case_ref ?? conv.id}.txt`;
    a.click();
    URL.revokeObjectURL(url);
  }

  function signOut() {
    api.setToken(null);
    localStorage.removeItem("larkfield_name");
    setUser(null);
    setConv(null);
    setConvs([]);
  }

  if (!user) return <SignIn onSignIn={signIn} />;

  const status = conv?.status;
  const suggestions = !waitingBot && status === "bot" ? details?.suggestions ?? [] : [];
  return (
    <div className={`shell ${panelOpen && conv ? "with-panel" : ""}`}>
      <aside className="side">
        <div className="brand">
          <span className="brand-name">Larkfield</span>
          <span className="brand-sub">Help</span>
        </div>
        <p className="side-hello">Signed in as {user}. <button className="linkish" onClick={signOut}>Sign out</button></p>

        <button className="new-chat" onClick={newChat}><span aria-hidden>＋</span> New chat</button>

        <h2 className="side-h">Common questions</h2>
        <ul className="quick">
          {TOPICS.map((q) => (
            <li key={q.ask}>
              <button onClick={() => send(q.ask)} disabled={status === "waiting"}>
                <span className="q-icon" aria-hidden>{q.icon}</span>{q.ask}
              </button>
            </li>
          ))}
        </ul>

        <h2 className="side-h">Your chats</h2>
        <ul className="history">
          {convs.length === 0 && <li className="muted">Nothing yet. Your conversations will appear here.</li>}
          {convs.map((c) => (
            <li key={c.id}>
              <button className={conv?.id === c.id ? "current" : ""} onClick={() => openConv(c.id)}>
                <span className="h-preview">{c.preview ?? "New conversation"}</span>
                <span className="h-meta">
                  <i className={`dot ${c.status === "resolved" ? "closed" : "open"}`} />
                  {new Date(c.started_at).toLocaleDateString([], { day: "numeric", month: "short" })},{" "}
                  {c.status === "resolved" ? "closed" : "open"}
                </span>
              </button>
            </li>
          ))}
        </ul>
      </aside>

      <main className="thread-wrap">
        <header className="thread-head">
          <div className="head-id">
            <div className={`avatar ${status === "agent" ? "person" : ""}`} aria-hidden>
              {status === "agent" && conv?.agent_name ? conv.agent_name[0] : "L"}
              <i className={`presence ${online ? "" : "off"}`} />
            </div>
            <div>
              <h1>
                {status === "agent" && conv?.agent_name ? `Chatting with ${conv.agent_name}` :
                 status === "waiting" ? "Waiting for our team" :
                 <ShinyText text="Larkfield assistant" color="#22302b" shineColor="#7fb7a3" speed={3} delay={2} />}
              </h1>
              <p className="sub">
                {status === "waiting" ? "Someone from support will join shortly. You can keep writing in the meantime." :
                 status === "agent" ? "You're talking to a person from our support team." :
                 status === "resolved" ? "This conversation has ended." :
                 online ? "Online · replies in seconds · ask for a person any time" : "Reconnecting…"}
              </p>
            </div>
          </div>
          <div className="head-actions">
            {status === "bot" && <button className="ghost" onClick={askPerson}>Talk to a person</button>}
            {conv && status !== "resolved" && <button className="ghost" onClick={endChat}>End chat</button>}
            {conv && (
              <button className={`ghost icon ${panelOpen ? "on" : ""}`} onClick={() => setPanelOpen((v) => !v)}
                aria-pressed={panelOpen} title="Show or hide case details">Details</button>
            )}
          </div>
        </header>

        {!online && <div className="banner">Reconnecting. Messages you send will still arrive.</div>}

        <div className="thread" aria-live="polite">
          {!conv && <Welcome name={user} onPick={send} />}
          <AnimatePresence initial={false}>
            {conv?.messages.map((m) =>
              isNote(m) ? (
                <motion.div key={m.id} layout initial={{ opacity: 0 }} animate={{ opacity: 1 }}
                  className={`note ${m.text.includes("joined") ? "joined" : ""}`}><span>{m.text}</span></motion.div>
              ) : (
                <Bubble key={m.client_id ?? m.id} m={m} fresh={fresh.current.has(m.id)} onCopy={copy} />
              ),
            )}
          </AnimatePresence>
          {waitingBot && (
            <motion.div className="row bot" initial={{ opacity: 0, y: 6 }} animate={{ opacity: 1, y: 0 }}>
              <span className="who">Larkfield assistant</span>
              <div className="bubble typing" aria-label="Assistant is typing"><i /><i /><i /></div>
            </motion.div>
          )}
          {status === "resolved" && conv && <Rating conv={conv} onRated={setConv} />}
          <div ref={endRef} />
        </div>

        <AnimatePresence>
          {suggestions.length > 0 && (
            <motion.div className="suggest" key={suggestions.join("|")} initial={{ opacity: 0, y: 8 }}
              animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, y: 4 }} transition={{ duration: 0.2 }}>
              {suggestions.map((s, i) => (
                <motion.button key={s} onClick={() => send(s)} initial={{ opacity: 0, scale: 0.92 }}
                  animate={{ opacity: 1, scale: 1 }} transition={{ delay: 0.05 * i }} whileHover={{ y: -2 }}
                  whileTap={{ scale: 0.96 }}>{s}</motion.button>
              ))}
            </motion.div>
          )}
        </AnimatePresence>

        <form className="composer" onSubmit={(e: FormEvent) => { e.preventDefault(); send(draft); }}>
          {error && <p className="error" role="alert">{error}</p>}
          <label htmlFor="msg" className="sr-only">Message</label>
          <textarea id="msg" ref={inputRef} rows={1} value={draft} maxLength={2000}
            placeholder={status === "resolved" ? "Write to start a new chat" : "Write a message… (Enter to send, Shift+Enter for a new line)"}
            onChange={(e) => setDraft(e.target.value)}
            onKeyDown={(e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); send(draft); } }} />
          <ClickSpark sparkColor={["#2f5d50", "#7fb7a3", "#e4cf80"]} sparkCount={10} sparkRadius={26}>
            <button type="submit" className="send" disabled={!draft.trim()}>Send</button>
          </ClickSpark>
          {draft.length > 1500 && <span className="count">{2000 - draft.length} characters left</span>}
        </form>
      </main>

      <AnimatePresence>
        {conv && panelOpen && details && (
          <motion.aside className="panel" initial={{ opacity: 0, x: 24 }} animate={{ opacity: 1, x: 0 }}
            exit={{ opacity: 0, x: 24 }} transition={{ type: "spring", stiffness: 260, damping: 28 }}
            aria-label="Case details">
            <button className="panel-close" onClick={() => setPanelOpen(false)} aria-label="Close case details">×</button>
            <CasePanel d={details} conv={conv} onCopy={copy} onDownload={download} />
          </motion.aside>
        )}
      </AnimatePresence>

      <AnimatePresence>
        {toast && (
          <motion.div className="toast" role="status" initial={{ opacity: 0, y: 16, scale: 0.96 }}
            animate={{ opacity: 1, y: 0, scale: 1 }} exit={{ opacity: 0, y: 8 }}>
            <span aria-hidden>✓</span> {toast}
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
}

function Welcome({ name, onPick }: { name: string; onPick: (t: string) => void }) {
  return (
    <div className="welcome">
      <BlurText text={`Hi ${name.split(" ")[0]}, how can we help today?`} className="welcome-h" delay={60}
        stepDuration={0.3} trigger="load" />
      <p className="muted">Pick a topic or type your question below. Our assistant answers straight away, and a person
        can step in whenever you need one.</p>
      <div className="topic-grid">
        {TOPICS.map((t, i) => (
          <motion.div key={t.ask} initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }}
            transition={{ delay: 0.25 + i * 0.05 }}>
            <SpotlightCard theme="light" spotlightColor="rgba(47, 93, 80, 0.22)" className="topic-card"
              role="button" tabIndex={0} onClick={() => onPick(t.ask)}
              onKeyDown={(e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); onPick(t.ask); } }}>
              <span className="t-icon" aria-hidden>{t.icon}</span>
              <span className="t-title">{t.title}</span>
              <span className="t-ask">“{t.ask}”</span>
            </SpotlightCard>
          </motion.div>
        ))}
      </div>
    </div>
  );
}

function RichText({ text, onCopy }: { text: string; onCopy: (t: string, w: string) => void }) {
  const parts: ReactNode[] = [];
  let last = 0;
  for (const m of text.matchAll(REF)) {
    const i = m.index ?? 0;
    if (i > last) parts.push(text.slice(last, i));
    const ref = m[0];
    parts.push(
      <button key={i} className="ref-chip" onClick={() => onCopy(ref, ref)} title="Copy">
        {ref}<span aria-hidden> ⧉</span>
      </button>,
    );
    last = i + ref.length;
  }
  parts.push(text.slice(last));
  return <>{parts}</>;
}

function Bubble({ m, fresh, onCopy }: { m: Msg; fresh: boolean; onCopy: (t: string, w: string) => void }) {
  const reduce = useReducedMotion();
  const [settled, setSettled] = useState(!fresh || m.sender !== "bot" || !!reduce);
  return (
    <motion.div layout="position" className={`row ${m.sender}`}
      initial={{ opacity: 0, y: 10, scale: 0.98 }} animate={{ opacity: 1, y: 0, scale: 1 }}
      transition={{ type: "spring", stiffness: 380, damping: 30 }}>
      {m.sender !== "customer" && (
        <span className="who">{m.sender === "agent" ? m.agent_name ?? "Support" : "Larkfield assistant"}</span>
      )}
      <div className={`bubble ${m.pending ? "pending" : ""}`}>
        {settled ? <RichText text={m.text} onCopy={onCopy} /> : (
          <BlurText text={m.text} delay={18} stepDuration={0.22} blur={6} distance={8} trigger="load"
            className="blur-msg" onAnimationComplete={() => setSettled(true)} />
        )}
        {!m.pending && (
          <button className="copy-msg" onClick={() => onCopy(m.text, "Message")} aria-label="Copy message"
            title="Copy message">⧉</button>
        )}
      </div>
      <span className="when">{m.pending ? "Sending" : timeOf(m.created_at)}</span>
    </motion.div>
  );
}

function Field({ label, values, onCopy, mono }: { label: string; values: string[]; mono?: boolean;
  onCopy: (t: string, w: string) => void }) {
  if (!values.length) return null;
  return (
    <div className="field">
      <span className="f-label">{label}</span>
      {values.map((v) => (
        <motion.button key={v} className={`f-value ${mono ? "mono" : ""}`} onClick={() => onCopy(v, label)}
          whileTap={{ scale: 0.97 }} initial={{ opacity: 0, x: 8 }} animate={{ opacity: 1, x: 0 }} title="Copy">
          <span>{v}</span><span className="f-copy" aria-hidden>⧉</span>
        </motion.button>
      ))}
    </div>
  );
}

function CasePanel({ d, conv, onCopy, onDownload }: { d: Details; conv: Conv; onDownload: () => void;
  onCopy: (t: string, w: string) => void }) {
  const at = STEPS.findIndex((s) => s.key === d.status);
  return (
    <div className="panel-inner">
      <SpotlightCard theme="light" spotlightColor="rgba(47, 93, 80, 0.18)" className="case-card">
        <span className="f-label">Case reference</span>
        <button className="case-ref" onClick={() => onCopy(d.case_ref, "Case reference")} title="Copy">
          {d.case_ref} <span aria-hidden>⧉</span>
        </button>
        <p className="case-hint">Quote this if you contact us again.</p>
      </SpotlightCard>

      <ol className="stepper" aria-label="Conversation progress">
        {STEPS.map((s, i) => (
          <li key={s.key} className={i < at ? "done" : i === at ? "now" : ""}>
            <i />{s.label}
          </li>
        ))}
      </ol>

      <h2 className="panel-h">Your details</h2>
      <Field label="Order number" values={d.orders} onCopy={onCopy} mono />
      {!d.orders.length && <p className="muted small">No order number yet. Share it in the chat (it starts with LF-) and it'll appear here.</p>}
      <Field label="Issue" values={d.issues} onCopy={onCopy} />
      <Field label="Handled by" values={d.agent_name ? [`${d.agent_name}, ${d.team ?? "support team"}`] :
        d.status !== "bot" && d.team ? [d.team[0].toUpperCase() + d.team.slice(1)] : []} onCopy={onCopy} />
      <Field label="Amount mentioned" values={d.amounts} onCopy={onCopy} mono />
      <Field label="Phone" values={d.phones} onCopy={onCopy} mono />
      <Field label="Other email" values={d.emails} onCopy={onCopy} />
      <Field label="Name" values={[d.customer.name]} onCopy={onCopy} />
      <Field label="Email" values={[d.customer.email]} onCopy={onCopy} />
      <Field label="Started" values={[new Date(d.started_at).toLocaleString([], { dateStyle: "medium", timeStyle: "short" })]}
        onCopy={onCopy} />

      <div className="panel-actions">
        <motion.button className="send wide" whileTap={{ scale: 0.97 }} onClick={() => onCopy(summary(d), "Case summary")}>
          Copy all details
        </motion.button>
        <div className="two">
          <button className="ghost" onClick={() => onCopy(transcript(conv, d), "Transcript")}>Copy chat</button>
          <button className="ghost" onClick={onDownload}>Download .txt</button>
        </div>
      </div>
    </div>
  );
}

function Rating({ conv, onRated }: { conv: Conv; onRated: (c: Conv) => void }) {
  const [stars, setStars] = useState(0);
  const [hover, setHover] = useState(0);
  const [comment, setComment] = useState("");
  if (conv.csat) return <motion.div className="rated" initial={{ opacity: 0, scale: 0.96 }} animate={{ opacity: 1, scale: 1 }}>
    Thanks for rating this conversation {conv.csat} out of 5.</motion.div>;
  const shown = hover || stars;
  return (
    <motion.form className="rating" initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }} onSubmit={async (e) => {
      e.preventDefault();
      onRated(await api.post<Conv>(`/api/chat/conversations/${conv.id}/feedback`, { rating: stars, comment }));
    }}>
      <p>How did we do?</p>
      <div className="stars" role="radiogroup" aria-label="Rating from 1 to 5" onMouseLeave={() => setHover(0)}>
        {[1, 2, 3, 4, 5].map((n) => (
          <motion.button type="button" key={n} role="radio" aria-checked={stars === n} aria-label={`${n} out of 5`}
            className={n <= shown ? "on" : ""} onClick={() => setStars(n)} onMouseEnter={() => setHover(n)}
            whileHover={{ scale: 1.12 }} whileTap={{ scale: 0.9 }}>★</motion.button>
        ))}
        <span className="star-word">{["", "Poor", "Fair", "Good", "Very good", "Excellent"][shown]}</span>
      </div>
      <textarea rows={2} placeholder="Anything we could have done better? (optional)" value={comment}
        onChange={(e) => setComment(e.target.value)} />
      <button className="send" disabled={!stars}>Send rating</button>
    </motion.form>
  );
}

function SignIn({ onSignIn }: { onSignIn: (n: string, e: string) => Promise<void> }) {
  const [name, setName] = useState("");
  const [email, setEmail] = useState("");
  const [err, setErr] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  return (
    <div className="signin">
      <motion.div className="signin-box" initial={{ opacity: 0, y: 16 }} animate={{ opacity: 1, y: 0 }}
        transition={{ type: "spring", stiffness: 200, damping: 24 }}>
        <SpotlightCard theme="light" spotlightColor="rgba(47, 93, 80, 0.2)" className="signin-card">
          <div className="brand big"><span className="brand-name">Larkfield</span><span className="brand-sub">Help</span></div>
          <BlurText text="Tell us who you are so we can find your orders." className="signin-sub" delay={40}
            stepDuration={0.25} trigger="load" />
          <form onSubmit={async (e) => {
            e.preventDefault();
            setErr(null);
            setBusy(true);
            try { await onSignIn(name, email); } catch (x) { setErr((x as Error).message); } finally { setBusy(false); }
          }}>
            <label>Your name<input value={name} onChange={(e) => setName(e.target.value)} required autoComplete="name" /></label>
            <label>Email<input type="email" value={email} onChange={(e) => setEmail(e.target.value)} required autoComplete="email" /></label>
            {err && <p className="error" role="alert">{err}</p>}
            <ClickSpark sparkColor={["#2f5d50", "#7fb7a3", "#e4cf80"]} sparkCount={12}>
              <button className="send wide" disabled={busy}>{busy ? "Starting…" : "Start a chat"}</button>
            </ClickSpark>
          </form>
        </SpotlightCard>
      </motion.div>
    </div>
  );
}
