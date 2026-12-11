export class ApiError extends Error {
  constructor(public status: number, message: string) {
    super(message);
  }
}

export function makeApi(storageKey: string) {
  const token = () => localStorage.getItem(storageKey);

  async function call<T>(path: string, init: RequestInit = {}): Promise<T> {
    const headers: Record<string, string> = { "Content-Type": "application/json" };
    const t = token();
    if (t) headers.Authorization = `Bearer ${t}`;
    const res = await fetch(path, { ...init, headers: { ...headers, ...(init.headers as object) } });
    if (!res.ok) {
      let msg = `Request failed (${res.status}).`;
      try {
        const body = await res.json();
        if (typeof body.detail === "string") msg = body.detail;
        else if (Array.isArray(body.detail)) msg = body.detail.map((d: { msg: string }) => d.msg).join(" ");
      } catch {
        /* not JSON */
      }
      if (res.status === 401) localStorage.removeItem(storageKey);
      throw new ApiError(res.status, msg);
    }
    return res.json() as Promise<T>;
  }

  return {
    token,
    setToken: (t: string | null) => (t ? localStorage.setItem(storageKey, t) : localStorage.removeItem(storageKey)),
    get: <T,>(p: string) => call<T>(p),
    post: <T,>(p: string, body?: unknown) =>
      call<T>(p, { method: "POST", body: body === undefined ? undefined : JSON.stringify(body) }),
  };
}

export type ServerEvent = { type: string; room: string; ts: string; data: any };

/** WebSocket with automatic reconnect. Returns a function that closes it. */
export function connectEvents(query: string, onEvent: (e: ServerEvent) => void, onState?: (up: boolean) => void) {
  let ws: WebSocket | null = null;
  let closed = false;
  let delay = 1000;
  let ping: number | undefined;

  const open = () => {
    const proto = location.protocol === "https:" ? "wss" : "ws";
    ws = new WebSocket(`${proto}://${location.host}/ws?${query}`);
    ws.onopen = () => {
      delay = 1000;
      onState?.(true);
      ping = window.setInterval(() => ws?.readyState === 1 && ws.send("ping"), 25000);
    };
    ws.onmessage = (m) => onEvent(JSON.parse(m.data));
    ws.onclose = () => {
      onState?.(false);
      window.clearInterval(ping);
      if (!closed) window.setTimeout(open, (delay = Math.min(delay * 2, 15000)));
    };
  };
  open();
  return () => {
    closed = true;
    ws?.close();
  };
}

export function timeOf(iso: string) {
  return new Date(iso).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
}

export function ago(iso: string | null | undefined) {
  if (!iso) return "";
  const s = (Date.now() - new Date(iso).getTime()) / 1000;
  if (s < 60) return "just now";
  if (s < 3600) return `${Math.floor(s / 60)} min ago`;
  if (s < 86400) return `${Math.floor(s / 3600)} h ago`;
  return new Date(iso).toLocaleDateString([], { day: "numeric", month: "short" });
}
