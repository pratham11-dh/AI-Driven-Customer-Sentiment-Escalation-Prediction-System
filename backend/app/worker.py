"""Single background thread that runs all model inference, so chat requests never wait on the models."""
from __future__ import annotations

import logging
import queue
import threading

from backend.app.db import Message, SessionLocal
from backend.app.events import STAFF, customer_room, hub
from backend.app.ml_service import get_models
from backend.app.pipeline import process_customer_message

log = logging.getLogger("convo.worker")


class Worker:
    def __init__(self):
        self.q: queue.Queue[int | None] = queue.Queue()
        self.ready = threading.Event()
        self.error: str | None = None
        self.thread = threading.Thread(target=self._run, name="inference", daemon=True)

    def start(self) -> None:
        """Idempotent; restarts after stop() (the app can be started more than once in one process, e.g. tests)."""
        if self.thread.is_alive():
            return
        if self.thread.ident is not None:
            self.thread = threading.Thread(target=self._run, name="inference", daemon=True)
        self.thread.start()

    def submit(self, message_id: int) -> None:
        self.q.put(message_id)

    def stop(self) -> None:
        self.q.put(None)

    def _run(self) -> None:
        try:
            models = get_models()                     # loads all four models on this thread
        except Exception as e:                        # surfaced by /api/health
            self.error = f"{type(e).__name__}: {e}"
            log.exception("model loading failed")
            return
        self.ready.set()
        while (mid := self.q.get()) is not None:
            try:
                with SessionLocal() as s:
                    msg = s.get(Message, mid)
                    if msg is None:
                        continue
                    ev = process_customer_message(s, models, msg)
                    cid = msg.conversation_id
                for t, d in ev["staff"]:
                    hub.publish(STAFF, t, d)
                for t, d in ev["customer"]:
                    hub.publish(customer_room(cid), t, d)
            except Exception:
                log.exception("failed to process message %s", mid)


worker = Worker()
