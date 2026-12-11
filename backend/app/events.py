"""WebSocket rooms. Customers join only their conversation room; model outputs go only to the staff room."""
from __future__ import annotations

import asyncio
import json
from collections import defaultdict

from fastapi import WebSocket

from backend.app.db import utcnow


class Hub:
    def __init__(self):
        self.rooms: dict[str, set[WebSocket]] = defaultdict(set)
        self.loop: asyncio.AbstractEventLoop | None = None

    def join(self, room: str, ws: WebSocket) -> None:
        self.rooms[room].add(ws)

    def leave(self, ws: WebSocket) -> None:
        for members in self.rooms.values():
            members.discard(ws)

    async def _send(self, room: str, payload: str) -> None:
        for ws in list(self.rooms.get(room, ())):
            try:
                await ws.send_text(payload)
            except Exception:                       # closed socket
                self.leave(ws)

    def publish(self, room: str, type_: str, data: dict) -> None:
        """Thread-safe: callable from the inference worker thread."""
        if self.loop is None:
            return
        payload = json.dumps({"type": type_, "room": room, "ts": utcnow().isoformat() + "Z", "data": data},
                             default=str)
        asyncio.run_coroutine_threadsafe(self._send(room, payload), self.loop)


hub = Hub()
STAFF = "staff"


def customer_room(conversation_id: int) -> str:
    return f"conversation:{conversation_id}"
