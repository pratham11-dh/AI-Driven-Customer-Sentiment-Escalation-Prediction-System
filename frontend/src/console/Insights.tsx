import { CartesianGrid, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { Contribution, Detail, pretty } from "./lib";

export function MoodTape({ mood }: { mood: string[] }) {
  if (!mood.length) return <span className="tape empty" aria-label="No customer messages yet" />;
  const counts = mood.reduce<Record<string, number>>((a, m) => ({ ...a, [m]: (a[m] ?? 0) + 1 }), {});
  const label = Object.entries(counts).map(([k, v]) => `${v} ${k}`).join(", ");
  return (
    <span className="tape" role="img" aria-label={`Customer messages by sentiment: ${label}`}>
      {mood.map((m, i) => <i key={i} className={m} />)}
    </span>
  );
}

export function RiskTag({ level, times }: { level?: string | null; times?: number }) {
  if (!level) return <span className="risk-tag none">Not scored</span>;
  return (
    <span className={`risk-tag ${level}`}>
      {pretty(level)}{times != null && <span className="times"> {times}×</span>}
    </span>
  );
}

/** Diverging SHAP bar chart: right = raised the risk score, left = lowered it. */
export function ShapChart({ items }: { items: Contribution[] }) {
  const top = items.slice(0, 8);
  const max = Math.max(...top.map((c) => Math.abs(c.shap)), 1e-6);
  return (
    <div className="shap">
      <div className="shap-axis"><span>Lowered risk</span><span>Raised risk</span></div>
      {top.map((c) => {
        const w = (Math.abs(c.shap) / max) * 50;
        const up = c.shap > 0;
        return (
          <div className="shap-row" key={c.feature} title={`${c.feature} = ${c.value} (SHAP ${c.shap > 0 ? "+" : ""}${c.shap})`}>
            <span className="shap-label">{c.label}<span className="shap-val">{fmtValue(c)}</span></span>
            <span className="shap-track">
              <span className={`shap-bar ${up ? "up" : "down"}`}
                style={up ? { left: "50%", width: `${w}%` } : { right: "50%", width: `${w}%` }} />
            </span>
          </div>
        );
      })}
    </div>
  );
}

function fmtValue(c: Contribution) {
  const f = c.feature;
  if (f.startsWith("first_intent_")) return c.value === 1 ? "yes" : "no";
  if (f === "has_agent_reply" || f === "intent_changed") return c.value === 1 ? "yes" : "no";
  if (/^(sent_|emo_|caps_|intent_conf)|_share$/.test(f)) return `${Math.round(c.value * 100)}%`;
  if (f.endsWith("_min") || f.startsWith("minutes_")) return `${Math.round(c.value)} min`;
  if (f === "customer_msgs_per_hour") return `${Math.round(c.value * 10) / 10}/h`;
  if (f.startsWith("customer_chars_")) return `${Math.round(c.value)} chars`;
  return String(Math.round(c.value * 10) / 10);
}

export function RiskTimeline({ d }: { d: Detail }) {
  if (d.risk_timeline.length < 2) return <p className="quiet">The line appears after the second customer message.</p>;
  const data = d.risk_timeline.map((r, i) => ({ n: i + 1, p: +(r.probability * 100).toFixed(2) }));
  const thr = (d.latest_risk?.threshold ?? 0) * 100;
  return (
    <div className="mini-chart">
      <ResponsiveContainer width="100%" height={120}>
        <LineChart data={data} margin={{ top: 8, right: 8, bottom: 0, left: 0 }}>
          <CartesianGrid stroke="#E6EAEE" vertical={false} />
          <XAxis dataKey="n" tickLine={false} axisLine={false} fontSize={11} allowDecimals={false} />
          <YAxis domain={[0, "auto"]} tickCount={4} tickFormatter={(v: number) => `${v.toFixed(1)}%`} tickLine={false}
            axisLine={false} fontSize={11} width={48} allowDecimals />
          <ReferenceLine y={thr} stroke="#C0392B" strokeDasharray="3 3" ifOverflow="extendDomain" />
          <Tooltip formatter={(v) => [`${v}%`, "Risk"]} labelFormatter={(n) => `After customer message ${n}`} />
          <Line type="monotone" dataKey="p" stroke="#1F2933" strokeWidth={2} dot={{ r: 2.5 }} isAnimationActive={false} />
        </LineChart>
      </ResponsiveContainer>
      <p className="quiet">Dashed line: the alert threshold ({thr.toFixed(1)}%).</p>
    </div>
  );
}

export function EmotionBars({ emotions }: { emotions: Record<string, number> }) {
  const rows = Object.entries(emotions).filter(([k]) => k !== "neutral").sort((a, b) => b[1] - a[1]);
  return (
    <div className="emo">
      {rows.map(([k, v]) => (
        <div key={k} className="emo-row">
          <span>{pretty(k)}</span>
          <span className="emo-track"><span className={`emo-bar ${k}`} style={{ width: `${v * 100}%` }} /></span>
          <span className="num">{Math.round(v * 100)}%</span>
        </div>
      ))}
    </div>
  );
}
