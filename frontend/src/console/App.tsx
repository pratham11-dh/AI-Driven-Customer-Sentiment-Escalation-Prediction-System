import { useEffect, useRef, useState } from "react";
import { connectEvents, ServerEvent } from "../shared/api";
import { api, Me } from "./lib";
import { Alerts, Models, Team, Trends } from "./Pages";
import Queue from "./Queue";

type Page = "queue" | "alerts" | "trends" | "team" | "models";
const NAV: [Page, string][] = [["queue", "Queue"], ["alerts", "Alerts"], ["trends", "Trends"], ["team", "Team"],
  ["models", "Models"]];

function readHash(): { page: Page; id: number | null } {
  const [p, id] = location.hash.replace("#", "").split("/");
  return { page: (NAV.some(([k]) => k === p) ? p : "queue") as Page, id: id ? Number(id) : null };
}

export default function App() {
  const [me, setMe] = useState<Me | null>(null);
  const [checked, setChecked] = useState(false);
  const [{ page, id }, setRoute] = useState(readHash);
  const [tick, setTick] = useState(0);
  const [live, setLive] = useState(false);
  const [openAlerts, setOpenAlerts] = useState(0);
  const [toast, setToast] = useState<string | null>(null);
  const pending = useRef<number | undefined>(undefined);

  useEffect(() => {
    if (!api.token()) { setChecked(true); return; }
    api.get<Me>("/api/staff/me").then(setMe).catch(() => null).finally(() => setChecked(true));
  }, []);

  useEffect(() => {
    const f = () => setRoute(readHash());
    window.addEventListener("hashchange", f);
    return () => window.removeEventListener("hashchange", f);
  }, []);

  useEffect(() => {
    if (!me) return;
    const refreshAlerts = () => api.get<unknown[]>("/api/staff/alerts?status=open&source=live")
      .then((a) => setOpenAlerts(a.length)).catch(() => null);
    refreshAlerts();
    return connectEvents(`token=${api.token()}`, (e: ServerEvent) => {
      // batch bursts of events into one refresh
      window.clearTimeout(pending.current);
      pending.current = window.setTimeout(() => setTick((t) => t + 1), 250);
      if (e.type.startsWith("alert.")) refreshAlerts();
      if (e.type === "alert.created") setToast(`New alert: ${e.data.reason}`);
      if (e.type === "handoff.requested") setToast("A customer is waiting for a person");
    }, setLive);
  }, [me]);

  useEffect(() => {
    if (!toast) return;
    const t = window.setTimeout(() => setToast(null), 6000);
    return () => window.clearTimeout(t);
  }, [toast]);

  const go = (p: Page, cid: number | null = null) => { location.hash = cid ? `${p}/${cid}` : p; };

  if (!checked) return null;
  if (!me) return <Login onIn={setMe} />;

  return (
    <div className="app">
      <nav className="rail-nav" aria-label="Main">
        <div className="product">Convo Intel</div>
        <ul>
          {NAV.map(([k, label]) => (
            <li key={k}>
              <a href={`#${k}`} aria-current={page === k ? "page" : undefined}>
                {label}{k === "alerts" && openAlerts > 0 && <span className="count">{openAlerts}</span>}
              </a>
            </li>
          ))}
        </ul>
        <div className="who-am-i">
          <span className={`live ${live ? "up" : ""}`}>{live ? "Live" : "Reconnecting"}</span>
          <span>{me.name}</span>
          <span className="quiet small">{me.role === "supervisor" ? "Supervisor" : me.team}</span>
          <button className="link small" onClick={() => { api.setToken(null); setMe(null); }}>Sign out</button>
        </div>
      </nav>
      <main className="main">
        {page === "queue" && <Queue me={me} tick={tick} openId={id} onOpen={(cid) => go("queue", cid)} />}
        {page === "alerts" && <Alerts tick={tick} onOpen={(cid) => go("queue", cid)} />}
        {page === "trends" && <Trends tick={tick} />}
        {page === "team" && <Team tick={tick} />}
        {page === "models" && <Models />}
      </main>
      {toast && <div className="toast" role="status">{toast}</div>}
    </div>
  );
}

function Login({ onIn }: { onIn: (m: Me) => void }) {
  const [u, setU] = useState("");
  const [p, setP] = useState("");
  const [err, setErr] = useState<string | null>(null);
  return (
    <div className="login">
      <form onSubmit={async (e) => {
        e.preventDefault();
        setErr(null);
        try {
          const r = await api.post<{ token: string; user: Me }>("/api/auth/staff", { username: u, password: p });
          api.setToken(r.token);
          onIn(r.user);
        } catch (x) { setErr((x as Error).message); }
      }}>
        <h1>Convo Intel</h1>
        <p className="quiet">Support console for the Larkfield help desk.</p>
        <label>Username<input value={u} onChange={(e) => setU(e.target.value)} autoComplete="username" required /></label>
        <label>Password<input type="password" value={p} onChange={(e) => setP(e.target.value)} autoComplete="current-password" required /></label>
        {err && <p className="error" role="alert">{err}</p>}
        <button className="primary wide">Sign in</button>
      </form>
    </div>
  );
}
