import { makeApi } from "../shared/api";

export const api = makeApi("convo_console_token");

export type Me = { id: number; name: string; role: "agent" | "supervisor"; team: string | null };
export type Risk = { probability: number; level: "low" | "medium" | "high"; times_typical: number; top_factors: string[] };
export type Summary = {
  id: number; status: "bot" | "waiting" | "agent" | "resolved"; source: "live" | "replay";
  customer: { id: number; name: string }; agent: { id: number; name: string } | null; team: string | null;
  first_intent: string | null; started_at: string; updated_at: string; handoff_reason: string | null;
  risk: Risk | null; last_message: { sender: string; text: string; created_at: string } | null;
  mood: string[]; waiting_since: string | null; csat: number | null;
};
export type Analysis = {
  sentiment: string; sentiment_scores: Record<string, number>; emotion: string; emotions: Record<string, number>;
  detected_emotions: string[]; intent: string; intent_confidence: number;
};
export type StaffMsg = { id: number; sender: "customer" | "bot" | "agent"; text: string; created_at: string;
  sender_user_id: number | null; analyzed: boolean; analysis?: Analysis };
export type Contribution = { feature: string; label: string; value: number; shap: number };
export type LatestRisk = Risk & { message_id: number; prediction: boolean; threshold: number; model_version: string;
  shap: { base_value: number; space: string; contributions: Contribution[] } | null; created_at: string };
export type AlertT = { id: number; conversation_id: number; kind: "risk" | "request"; reason: string;
  probability: number | null; factors: string[]; status: string; created_at: string; customer: string | null;
  conversation_status: string | null; agent: string | null };
export type Detail = Summary & {
  customer_history: { previous_conversations: number; previous_escalations: number };
  messages: StaffMsg[]; risk_timeline: { message_id: number; probability: number; level: string; created_at: string }[];
  latest_risk: LatestRisk | null; alerts: AlertT[]; csat_comment: string | null;
  first_agent_reply_at: string | null; resolved_at: string | null;
};

export const STATUS_TEXT: Record<string, string> = {
  bot: "With the bot", waiting: "Needs a person", agent: "With an agent", resolved: "Resolved",
};

export function pretty(s: string | null | undefined) {
  if (!s) return "";
  return (s.charAt(0).toUpperCase() + s.slice(1)).replaceAll("_", " ");
}

export function pct(x: number | null | undefined, digits = 0) {
  return x == null ? "n/a" : `${(x * 100).toFixed(digits)}%`;
}
