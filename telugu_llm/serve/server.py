"""HTTP server for the Panchangam assistant: a JSON API and a chat page.

Standard library only (http.server), so it runs anywhere the model runs.

    GET  /                  the chat page
    GET  /health            {"status": "ok", "model": ..., "device": ...}
    GET  /api/cities        the cities the tool knows
    POST /api/chat          {"question": "repu rahukalam eppudu?",
                             "city": "hyderabad",        (optional default city)
                             "today": "2026-12-20"}      (optional, else today in IST)
                            -> {"answer", "tool_call", "tool_result", "seconds", "tokens"}
    POST /api/chat/stream   same request; Server-Sent Events as they happen:
                            tool_call, tool_result, token (pieces of the answer), done

The model answers one question at a time (a lock), which is plenty for a
44M model answering in under a second; a busy server answers 503 after
QUEUE_TIMEOUT seconds instead of piling up requests.
"""

from __future__ import annotations

import json
import sys
import threading
import time
from datetime import date
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from panchangam import CITIES
from panchangam.cities import get_place

STATIC = Path(__file__).parent / "static"
MAX_BODY = 4096          # bytes
MAX_QUESTION = 500       # characters
QUEUE_TIMEOUT = 30.0     # seconds to wait for the model before answering 503


class BadRequest(Exception):
    def __init__(self, message: str, status: HTTPStatus = HTTPStatus.BAD_REQUEST):
        super().__init__(message)
        self.status = status


class App:
    """Everything the handler needs: the agent, a lock, and request parsing."""

    def __init__(self, agent, name: str = "telugu-panchangam-44m") -> None:
        self.agent, self.name = agent, name
        self.lock = threading.Lock()
        self.started = time.time()
        self.served = 0

    def health(self) -> dict:
        return {"status": "ok", "model": self.name, "params": getattr(self.agent, "params", None),
                "device": getattr(self.agent, "device", None), "served": self.served,
                "uptime_s": round(time.time() - self.started)}

    @staticmethod
    def cities() -> list[dict]:
        out = []
        for key in CITIES:
            p = get_place(key)
            out.append({"key": key, "en": p.name_en, "te": p.name_te})
        return out

    @staticmethod
    def parse(body: bytes) -> dict:
        try:
            req = json.loads(body or b"{}")
        except (json.JSONDecodeError, UnicodeDecodeError):
            raise BadRequest("body must be JSON")
        if not isinstance(req, dict):
            raise BadRequest("body must be a JSON object")
        q = req.get("question")
        if not isinstance(q, str) or not q.strip():
            raise BadRequest("'question' is required")
        if len(q) > MAX_QUESTION:
            raise BadRequest(f"'question' is longer than {MAX_QUESTION} characters")
        city = str(req.get("city") or "hyderabad").lower()
        if city not in CITIES:
            raise BadRequest(f"unknown city '{city}'; see /api/cities")
        today = None
        if req.get("today"):
            try:
                today = date.fromisoformat(str(req["today"]))
            except ValueError:
                raise BadRequest("'today' must be YYYY-MM-DD")
        return {"question": q.strip(), "city": city, "today": today}

    def events(self, req: dict):
        """The agent's events, holding the model lock for the whole answer."""
        if not self.lock.acquire(timeout=QUEUE_TIMEOUT):
            raise BadRequest("the model is busy, try again", HTTPStatus.SERVICE_UNAVAILABLE)
        try:
            yield from self.agent.stream(req["question"], req["today"], req["city"])
            self.served += 1
        finally:
            self.lock.release()


def turn_json(turn) -> dict:
    return {"question": turn.question, "answer": turn.answer, "tool_call": turn.tool_call,
            "tool_call_text": turn.tool_call_text, "tool_result": turn.tool_result,
            "error": turn.error, "seconds": round(turn.seconds, 3), "tokens": turn.generated}


def make_handler(app: App):
    class Handler(BaseHTTPRequestHandler):
        server_version = "TeluguPanchangam/1.0"
        protocol_version = "HTTP/1.0"     # one request per connection: simple, and SSE ends with the connection
        head_only = False

        def log_message(self, fmt, *args):            # one short line per request
            sys.stderr.write(f"{self.log_date_time_string()} {self.address_string()} {fmt % args}\n")

        # ---- responses
        def _send(self, status: int, body: bytes, ctype: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            if not self.head_only:
                self.wfile.write(body)

        def _json(self, obj, status: int = 200) -> None:
            self._send(status, json.dumps(obj, ensure_ascii=False).encode("utf-8"),
                       "application/json; charset=utf-8")

        def _error(self, status: int, message: str) -> None:
            self._json({"error": message}, status)

        def _body(self) -> bytes:
            n = int(self.headers.get("Content-Length") or 0)
            if n > MAX_BODY:
                self.rfile.read(min(n, 65536))       # drain a little so the client sees the 413, not a reset
                raise BadRequest("request too large", HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
            return self.rfile.read(n)

        # ---- routes
        def do_GET(self):
            path = self.path.split("?")[0]
            if path in ("/", "/index.html"):
                self._send(200, (STATIC / "index.html").read_bytes(), "text/html; charset=utf-8")
            elif path == "/health":
                self._json(app.health())
            elif path == "/api/cities":
                self._json(app.cities())
            else:
                self._error(404, "not found")

        def do_HEAD(self):                              # headers only (uptime checks, link previews)
            self.head_only = True
            self.do_GET()

        def do_POST(self):
            path = self.path.split("?")[0]
            try:
                body = self._body()      # read it even for a 404: an unread body makes Windows reset the connection
                if path == "/api/chat":
                    req = app.parse(body)
                    turn = next(ev["turn"] for ev in app.events(req) if ev["type"] == "done")
                    self._json(turn_json(turn))
                elif path == "/api/chat/stream":
                    req = app.parse(body)
                    self._stream(app.events(req))
                else:
                    self._error(404, "not found")
            except BadRequest as e:
                self._error(e.status, str(e))
            except (BrokenPipeError, ConnectionResetError):
                pass                                    # the browser went away
            except Exception as e:                      # never leak a traceback to the client
                self.log_error("error: %r", e)
                self._error(500, "internal error")

        def _stream(self, events) -> None:
            first = next(events)                        # may raise BadRequest (busy) before headers
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self._event(first)
            for ev in events:
                self._event(ev)

        def _event(self, ev: dict) -> None:
            kind = ev["type"]
            data = turn_json(ev["turn"]) if kind == "done" else {k: v for k, v in ev.items() if k != "type"}
            self.wfile.write(f"event: {kind}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n".encode("utf-8"))
            self.wfile.flush()

    return Handler


def serve(app: App, host: str = "127.0.0.1", port: int = 8000) -> ThreadingHTTPServer:
    httpd = ThreadingHTTPServer((host, port), make_handler(app))
    httpd.daemon_threads = True
    return httpd
