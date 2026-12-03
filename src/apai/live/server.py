"""Local suggestion server for the PokerNow userscript.

The userscript in the player's own browser posts what its page shows
(``POST /state``, the ``READ_JS`` dict) a few times a second and gets back
the current suggestion text to draw on the table. Solving runs on a worker
thread, so a post never waits for the solver.

Binds to 127.0.0.1 only. Suggest-only: nothing here can act on the table.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from apai.live.pokernow_dom import parse_raw
from apai.live.session import LiveSession
from apai.live.snapshot import TableSnapshot

log = logging.getLogger(__name__)


class LatestSource:
    """Holds the most recent reading; ``read`` returns it (``SnapshotSource``)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._snap: TableSnapshot | None = None
        self.posts = 0

    def put(self, raw: dict | None) -> None:
        snap = parse_raw(raw)
        with self._lock:
            self._snap = snap
            self.posts += 1

    def read(self) -> TableSnapshot | None:
        with self._lock:
            return self._snap


class _NoClicks:
    def press(self, command, legal) -> None:
        raise RuntimeError("suggest-only")


class SuggestService:
    def __init__(self, agent, poll_seconds: float = 0.15) -> None:
        self.source = LatestSource()
        self.agent = agent
        self.text = ""
        self._shown_key = None
        self._lock = threading.Lock()
        self.session = LiveSession(self.source, _NoClicks(), agent, mode="suggest", show=self._show)
        self.poll_seconds = poll_seconds
        self._last_hand: str | None = None
        self._stop = threading.Event()

    def _key(self):
        h = self.session.tracker.hand
        return None if h is None else (h.hand_id, h.street, len(h.actions))

    def _show(self, text: str) -> None:
        print(text, flush=True)
        with self._lock:
            self.text, self._shown_key = text, self._key()

    def current(self) -> str:
        with self._lock:
            return self.text

    def status(self) -> str:
        """The agent's one-line note on its read of the opponent ("" if it has none)."""
        try:
            return self.agent.status() if hasattr(self.agent, "status") else ""
        except Exception:
            log.exception("status failed")
            return ""

    def step(self) -> None:
        self.session.step()
        snap = self.source.read()
        with self._lock:
            if snap is None or snap.to_act != snap.my_seat or self.session.tracker.hand is None:
                self.text, self._shown_key = "", None
            elif self._key() != self._shown_key:
                self.text = "计算中…"
        h = self.session.tracker.hand
        if h is not None and h.over and h.hand_id != self._last_hand:
            self._last_hand = h.hand_id
            hist = self.session.tracker.history()
            if hist is not None and hasattr(self.agent, "observe"):
                self.agent.observe(hist)

    def run(self) -> None:
        while not self._stop.is_set():
            try:
                self.step()
            except Exception:
                log.exception("step failed")
            time.sleep(self.poll_seconds)

    def stop(self) -> None:
        self._stop.set()


def make_handler(service: SuggestService):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802
            if self.path != "/state":
                self.send_error(404)
                return
            n = int(self.headers.get("Content-Length", "0"))
            try:
                raw = json.loads(self.rfile.read(n) or b"null")
            except json.JSONDecodeError:
                self.send_error(400)
                return
            service.source.put(raw)
            seated = service.source.read() is not None
            body = json.dumps(
                {"text": service.current(), "seated": seated, "status": service.status()}, ensure_ascii=False
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):  # keep the console for suggestions
            pass

    return Handler


def serve(service: SuggestService, port: int = 8765) -> ThreadingHTTPServer:
    httpd = ThreadingHTTPServer(("127.0.0.1", port), make_handler(service))
    threading.Thread(target=service.run, daemon=True).start()
    return httpd
