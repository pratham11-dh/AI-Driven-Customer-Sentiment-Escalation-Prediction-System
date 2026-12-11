"""Convo Intel API.

Run:  ml/.venv/bin/python -m uvicorn backend.app.main:app --port 8000
"""
from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager

import backend.app.ml_service  # noqa: F401  (keeps PyTorch-before-XGBoost import order explicit)
from fastapi import FastAPI, Query, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

from backend.app import analytics, api_coaching, api_customer, api_staff
from backend.app.config import FRONTEND_DIST
from backend.app import learning
from backend.app.db import Conversation, SessionLocal, User, init_db
from backend.app.events import STAFF, customer_room, hub
from backend.app.security import read_token
from backend.app.worker import worker

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    with SessionLocal() as s:                         # reply bank in step with dialogue.py
        learning.seed_bank(s)
        s.commit()
    hub.loop = asyncio.get_running_loop()
    worker.start()
    yield
    worker.stop()


app = FastAPI(title="Convo Intel API", version="1.0", lifespan=lifespan)
app.include_router(api_customer.router)
app.include_router(api_staff.router)
app.include_router(analytics.router)
app.include_router(api_coaching.router)


@app.get("/api/health")
def health():
    return {"ok": worker.error is None, "models_ready": worker.ready.is_set(), "model_error": worker.error,
            "queue": worker.q.qsize()}


@app.websocket("/ws")
async def ws(socket: WebSocket, token: str = Query(""), conversation: int | None = None):
    tok = read_token(token)
    if not tok:
        await socket.close(code=4401)
        return
    with SessionLocal() as s:
        user = s.get(User, tok["uid"])
        conv = s.get(Conversation, conversation) if conversation else None
        if user is None:
            await socket.close(code=4401)
            return
        if user.role in ("customer", "tutor"):                    # customers: only their own conversation, never staff events
            if conv is None or conv.customer_id != user.id:
                await socket.close(code=4403)
                return
            room = customer_room(conv.id)
        else:
            room = STAFF
    await socket.accept()
    hub.join(room, socket)
    try:
        while True:
            await socket.receive_text()               # keep-alive pings from the client
    except WebSocketDisconnect:
        hub.leave(socket)


NO_CACHE = {"Cache-Control": "no-cache"}     # pages always revalidate; hashed /assets files can be cached

if FRONTEND_DIST.exists():
    app.mount("/assets", StaticFiles(directory=FRONTEND_DIST / "assets"), name="assets")

    @app.get("/")
    def root():
        return RedirectResponse("/chat")

    @app.get("/chat")
    def chat_page():
        return FileResponse(FRONTEND_DIST / "chat.html", headers=NO_CACHE)

    @app.get("/coach")
    def coach_page():
        return FileResponse(FRONTEND_DIST / "coach.html", headers=NO_CACHE)

    @app.get("/console")
    def console_page():
        return FileResponse(FRONTEND_DIST / "console.html", headers=NO_CACHE)
