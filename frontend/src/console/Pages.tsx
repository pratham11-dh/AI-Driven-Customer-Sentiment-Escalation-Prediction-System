import { Fragment, useEffect, useState } from "react";
import { Area, AreaChart, Bar, BarChart, CartesianGrid, Legend, Line, LineChart, ReferenceLine, ResponsiveContainer,
  Tooltip, XAxis, YAxis } from "recharts";
import { ago } from "../shared/api";
import CountUp from "../vendor/reactbits/CountUp";
import { api, AlertT, pretty } from "./lib";

const N = ({ v, d = 0, suffix = "" }: { v: number | null | undefined; d?: number; suffix?: string }) =>
  v == null ? <>n/a</> : <CountUp to={v} decimals={d} duration={0.9} separator="," suffix={suffix} trigger="load" />;

const SERIES_COLORS = ["#2457C5", "#B7791F", "#2F855A", "#7B4FA3", "#C0392B", "#1F7A8C", "#5F6B76", "#A0522D"];

function Segmented<T extends string | number>({ value, options, onChange, label }:
  { value: T; options: [T, string][]; onChange: (v: T) => void; label: string }) {
  return (
    <div className="seg" role="radiogroup" aria-label={label}>
      {options.map(([v, l]) => (
        <button key={String(v)} role="radio" aria-checked={value === v} className={value === v ? "on" : ""}
          onClick={() => onChange(v)}>{l}</button>
      ))}
    </div>
  );
}

/* ---------------- Alerts ---------------- */
export function Alerts({ tick, onOpen }: { tick: number; onOpen: (id: number) => void }) {
  const [status, setStatus] = useState<"active" | "resolved" | "all">("active");
  const [rows, setRows] = useState<AlertT[] | null>(null);
  const load = () => api.get<AlertT[]>(`/api/staff/alerts?status=${status}&source=live`).then(setRows);
  useEffect(() => { load(); }, [status, tick]);
  const act = async (id: number, a: string) => { await api.post(`/api/staff/alerts/${id}/${a}`); load(); };
  return (
    <div className="page">
      <header className="page-head">
        <div>
          <h1>Alerts</h1>
          <p className="quiet">Raised when a live conversation's escalation risk enters the high band, or when a
            customer asks for a manager, to escalate, or mentions a formal complaint.</p>
        </div>
        <Segmented label="Alert status" value={status} onChange={setStatus}
          options={[["active", "Active"], ["resolved", "Resolved"], ["all", "All"]]} />
      </header>
      <table className="grid">
        <thead><tr><th>Raised</th><th>Customer</th><th>Reason</th><th>Risk</th><th>Model's main factors</th>
          <th>Status</th><th /></tr></thead>
        <tbody>
          {rows?.length === 0 && <tr><td colSpan={7} className="quiet">No {status === "all" ? "" : status} alerts.</td></tr>}
          {rows?.map((a) => (
            <tr key={a.id} className={a.status === "open" ? "strong" : ""}>
              <td className="nowrap">{ago(a.created_at)}</td>
              <td><button className="link" onClick={() => onOpen(a.conversation_id)}>{a.customer}</button></td>
              <td>{a.reason}</td>
              <td className="num">{a.probability != null ? `${(a.probability * 100).toFixed(1)}%` : ""}</td>
              <td className="quiet">{a.factors.join("; ")}</td>
              <td>{pretty(a.status)}{a.agent ? `, ${a.agent}` : ""}</td>
              <td className="nowrap right">
                {a.status === "open" && <button className="plain small" onClick={() => act(a.id, "acknowledge")}>Acknowledge</button>}
                {a.status !== "resolved" && <button className="plain small" onClick={() => act(a.id, "resolve")}>Resolve</button>}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

/* ---------------- Trends ---------------- */
type Overview = { conversations: number; live_conversations: number; handed_to_person_pct: number | null; negative_message_pct: number | null;
  net_sentiment: number | null; median_first_response_min: number | null; csat_avg: number | null; csat_n: number;
  alerts_raised: number; now: Record<string, number> };
type Trend = { dates: string[]; series: { name: string; messages: number; points: { date: string; n: number;
  negative: number | null; neutral: number | null; positive: number | null; net: number | null }[] }[] };
type Breakdown = { emotions: [string, number][]; intents: [string, number][]; risk_levels: [string, number][] };

const day = (d: string) => new Date(d + "T00:00:00").toLocaleDateString([], { day: "numeric", month: "short" });

export function Trends({ tick }: { tick: number }) {
  const [days, setDays] = useState(14);
  const [group, setGroup] = useState<"all" | "team" | "agent">("team");
  const [source, setSource] = useState<"all" | "live" | "replay">("all");
  const [ov, setOv] = useState<Overview | null>(null);
  const [tr, setTr] = useState<Trend | null>(null);
  const [all, setAll] = useState<Trend | null>(null);
  const [bd, setBd] = useState<Breakdown | null>(null);

  useEffect(() => {
    const q = `days=${days}&source=${source}`;
    api.get<Overview>(`/api/staff/analytics/overview?${q}`).then(setOv);
    api.get<Trend>(`/api/staff/analytics/sentiment-trend?${q}&group=${group}`).then(setTr);
    api.get<Trend>(`/api/staff/analytics/sentiment-trend?${q}&group=all`).then(setAll);
    api.get<Breakdown>(`/api/staff/analytics/breakdown?${q}`).then(setBd);
  }, [days, group, source, tick]);

  const lineData = tr?.dates.map((d) => {
    const row: Record<string, number | string | null> = { date: day(d) };
    tr.series.forEach((s) => { const p = s.points.find((x) => x.date === d); row[s.name] = p?.n ? p.net : null; });
    return row;
  });
  const shareData = all?.series[0]?.points.map((p) => ({ date: day(p.date), Negative: p.negative, Neutral: p.neutral,
    Positive: p.positive, n: p.n }));

  return (
    <div className="page">
      <header className="page-head">
        <div>
          <h1>Customer sentiment trends</h1>
          <p className="quiet">Every number below comes from our models reading real customer messages. Replayed
            history is public 2017 support conversations with shifted dates; team and agent names are fictional.</p>
        </div>
        <div className="controls">
          <Segmented label="Period" value={days} onChange={setDays} options={[[7, "7 days"], [14, "14 days"], [30, "30 days"]]} />
          <Segmented label="Data" value={source} onChange={setSource}
            options={[["all", "All"], ["live", "Live chats"], ["replay", "Replayed history"]]} />
        </div>
      </header>

      {ov && (
        <dl className="stat-strip">
          <div><dt>Conversations</dt><dd className="num"><N v={ov.conversations} /></dd></div>
          <div><dt>Negative messages</dt><dd className="num"><N v={ov.negative_message_pct} d={1} suffix="%" /></dd></div>
          <div><dt>Net sentiment</dt><dd className="num">{ov.net_sentiment?.toFixed(2) ?? "n/a"}</dd></div>
          <div><dt>Bot handed to a person</dt><dd className="num"><N v={ov.handed_to_person_pct} d={1} suffix="%" /></dd>
            <span className="quiet small">{ov.live_conversations} live chats</span></div>
          <div><dt>Median first response</dt><dd className="num">{ov.median_first_response_min != null ? `${ov.median_first_response_min} min` : "n/a"}</dd></div>
          <div><dt>Alerts raised</dt><dd className="num"><N v={ov.alerts_raised} /></dd></div>
          <div><dt>Customer rating</dt><dd className="num">{ov.csat_avg != null ? `${ov.csat_avg} / 5` : "n/a"}</dd>
            <span className="quiet small">{ov.csat_n} ratings, live chats only</span></div>
        </dl>
      )}

      <section className="chart-block">
        <div className="chart-head">
          <div>
            <h2>Net sentiment by {group === "all" ? "day" : group}</h2>
            <p className="quiet">Average of P(positive) minus P(negative) per customer message, from −1 to +1.
              Days without messages are left blank.</p>
          </div>
          <Segmented label="Group by" value={group} onChange={setGroup}
            options={[["all", "Everyone"], ["team", "Team"], ["agent", "Agent"]]} />
        </div>
        <ResponsiveContainer width="100%" height={280}>
          <LineChart data={lineData} margin={{ top: 8, right: 16, bottom: 0, left: -8 }}>
            <CartesianGrid stroke="#E6EAEE" vertical={false} />
            <XAxis dataKey="date" tickLine={false} axisLine={false} fontSize={12} />
            <YAxis domain={[-1, 1]} ticks={[-1, -0.5, 0, 0.5, 1]} tickLine={false} axisLine={false} fontSize={12} />
            <ReferenceLine y={0} stroke="#9AA5B1" />
            <Tooltip formatter={(v) => (typeof v === "number" ? v.toFixed(2) : v)} />
            <Legend iconType="plainline" wrapperStyle={{ fontSize: 13 }} />
            {tr?.series.map((s, i) => (
              <Line key={s.name} dataKey={s.name} stroke={SERIES_COLORS[i % SERIES_COLORS.length]} strokeWidth={2}
                dot={false} connectNulls={false} isAnimationActive={false} />
            ))}
          </LineChart>
        </ResponsiveContainer>
      </section>

      <div className="two-col">
        <section className="chart-block">
          <h2>Share of customer messages by sentiment</h2>
          <ResponsiveContainer width="100%" height={220}>
            <AreaChart data={shareData} margin={{ top: 8, right: 8, bottom: 0, left: -8 }} stackOffset="expand">
              <CartesianGrid stroke="#E6EAEE" vertical={false} />
              <XAxis dataKey="date" tickLine={false} axisLine={false} fontSize={12} />
              <YAxis tickFormatter={(v) => `${Math.round(v * 100)}%`} tickLine={false} axisLine={false} fontSize={12} />
              <Tooltip formatter={(v) => (typeof v === "number" ? `${Math.round(v * 100)}%` : v)} />
              <Area dataKey="Negative" stackId="1" stroke="#C0392B" fill="#E9B3AD" isAnimationActive={false} />
              <Area dataKey="Neutral" stackId="1" stroke="#8795A1" fill="#DDE2E7" isAnimationActive={false} />
              <Area dataKey="Positive" stackId="1" stroke="#2F855A" fill="#B5D8C3" isAnimationActive={false} />
            </AreaChart>
          </ResponsiveContainer>
        </section>
        <section className="chart-block">
          <h2>What customers wrote about</h2>
          <HBar data={bd?.intents ?? []} color="#2457C5" />
          <p className="quiet small">Model 3's topic for each customer message. Known weakness: very short messages
            with no topic ("thanks", "DMed", a link) are often labelled account access.</p>
        </section>
        <section className="chart-block">
          <h2>Strongest emotion per message</h2>
          <HBar data={(bd?.emotions ?? []).filter(([k]) => k !== "neutral")} color="#B7791F" />
          <p className="quiet small">Neutral messages are left out.</p>
        </section>
        <section className="chart-block">
          <h2>Latest escalation risk per conversation</h2>
          <HBar data={["high", "medium", "low"].map((l) => [l, bd?.risk_levels.find(([k]) => k === l)?.[1] ?? 0] as [string, number])}
            color="#5F6B76" />
        </section>
      </div>
    </div>
  );
}

function HBar({ data, color }: { data: [string, number][]; color: string }) {
  const rows = data.map(([k, v]) => ({ name: pretty(k), v }));
  return (
    <ResponsiveContainer width="100%" height={Math.max(120, rows.length * 26 + 20)}>
      <BarChart data={rows} layout="vertical" margin={{ top: 4, right: 24, bottom: 0, left: 8 }}>
        <XAxis type="number" hide />
        <YAxis type="category" dataKey="name" width={140} tickLine={false} axisLine={false} fontSize={12} />
        <Tooltip formatter={(v) => [v, "Messages"]} />
        <Bar dataKey="v" fill={color} barSize={14} isAnimationActive={false} label={{ position: "right", fontSize: 12 }} />
      </BarChart>
    </ResponsiveContainer>
  );
}

/* ---------------- Team ---------------- */
type AgentRow = { agent_id: number; name: string; team: string | null; conversations: number;
  median_first_response_min: number | null; median_resolution_h: number | null; ended_negative_pct: number | null;
  alerts: number; csat_avg: number | null; csat_n: number };

export function Team({ tick }: { tick: number }) {
  const [days, setDays] = useState(14);
  const [source, setSource] = useState<"all" | "live" | "replay">("all");
  const [rows, setRows] = useState<AgentRow[] | null>(null);
  useEffect(() => { api.get<AgentRow[]>(`/api/staff/analytics/agents?days=${days}&source=${source}`).then(setRows); },
    [days, source, tick]);
  return (
    <div className="page">
      <header className="page-head">
        <div>
          <h1>Team</h1>
          <p className="quiet">Conversations handled by each person. Response and resolution times are medians.
            "Ended negative" means the customer's last message was read as negative.</p>
        </div>
        <div className="controls">
          <Segmented label="Period" value={days} onChange={setDays} options={[[7, "7 days"], [14, "14 days"], [30, "30 days"]]} />
          <Segmented label="Data" value={source} onChange={setSource}
            options={[["all", "All"], ["live", "Live chats"], ["replay", "Replayed history"]]} />
        </div>
      </header>
      <table className="grid">
        <thead><tr><th>Agent</th><th>Team</th><th className="right">Conversations</th><th className="right">First response</th>
          <th className="right">Resolution</th><th className="right">Ended negative</th><th className="right">Alerts</th>
          <th className="right">Rating</th></tr></thead>
        <tbody>
          {rows?.length === 0 && <tr><td colSpan={8} className="quiet">No conversations handled by a person in this period.</td></tr>}
          {rows?.map((r) => (
            <tr key={r.agent_id}>
              <td>{r.name}</td><td className="quiet">{r.team}</td>
              <td className="num right">{r.conversations}</td>
              <td className="num right">{r.median_first_response_min != null ? `${r.median_first_response_min} min` : "n/a"}</td>
              <td className="num right">{r.median_resolution_h != null ? `${r.median_resolution_h} h` : "n/a"}</td>
              <td className="num right">{r.ended_negative_pct != null ? `${r.ended_negative_pct}%` : "n/a"}</td>
              <td className="num right">{r.alerts}</td>
              <td className="num right">{r.csat_avg != null ? `${r.csat_avg} (${r.csat_n})` : "n/a"}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

/* ---------------- Models ---------------- */
type ModelRow = { model: string; architecture: string; data: string; metrics: Record<string, number>; caveat?: string };

export function Models() {
  const [rows, setRows] = useState<ModelRow[] | null>(null);
  useEffect(() => { api.get<ModelRow[]>("/api/staff/analytics/models").then(setRows); }, []);
  const fmt = (k: string, v: number) => (k === "threshold" || k === "base rate" ? `${(v * 100).toFixed(2)}%` : v.toFixed(3));
  return (
    <div className="page narrow">
      <header className="page-head">
        <div>
          <h1>The models behind this console</h1>
          <p className="quiet">Results on each model's held-out test set, read from the saved evaluation files.
            They were measured on public datasets, not on Larkfield's own chats.</p>
        </div>
      </header>
      {rows?.map((r) => (
        <section key={r.model} className="model-row">
          <h2>{r.model}</h2>
          <p className="quiet">{r.architecture}. Trained on {r.data}.</p>
          <dl className="facts wide">
            {Object.entries(r.metrics).map(([k, v]) => (<Fragment key={k}><dt>{pretty(k)}</dt><dd className="num">{fmt(k, v)}</dd></Fragment>))}
          </dl>
          {r.caveat && <p className="caveat">{r.caveat}</p>}
        </section>
      ))}
    </div>
  );
}
