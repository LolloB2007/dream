"""A fake oMLX HTTP server for the test suite.

Dream must never touch the real oMLX server (unloading the model that serves
the assistant would stop the assistant mid-work). Every test that needs oMLX
talks to this fake instead. It implements the endpoints Dream uses and exposes
controllable state so tests can exercise:

* quiescence waiting (``active_requests`` / ``waiting_requests``),
* unload and load (including the "unload reports success but the model stays
  loaded" case via ``stubborn_unload``),
* a server that lacks the load/unload endpoints (``no_memory_endpoints``),
* chat completions for the prompt writer.

It binds to 127.0.0.1 on an ephemeral port. Nothing here points at a real
oMLX server.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class FakeOmlx:
    """Controllable stand-in for the oMLX HTTP API."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        # Model ids oMLX reports as loaded.
        self.loaded: set[str] = set()
        # Server-wide request counters (oMLX only exposes these in aggregate).
        self.active_requests = 0
        self.waiting_requests = 0
        # Call records, for assertions.
        self.unload_calls: list[str] = []
        self.load_calls: list[str] = []
        self.chat_requests: list[dict] = []
        # Authorization header schemes seen (scheme only, never the value).
        self.auth_schemes: list[str] = []
        # Behaviour switches.
        self.chat_response = "a fake prompt written by the local model"
        # The model the fake loads when a chat request names no model, mirroring
        # the real oMLX loading its default model on the first chat request.
        self.default_chat_model = "default-chat-model"
        # If True, unload returns 200 but the model stays loaded.
        self.stubborn_unload = False
        # If True, the load/unload endpoints answer 404 (server lacks them).
        self.no_memory_endpoints = False
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.base_url = ""

    # -- lifecycle ---------------------------------------------------------

    def start(self) -> str:
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args) -> None:  # keep test output quiet
                pass

            def _send(self, code: int, body: dict) -> None:
                data = json.dumps(body).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self) -> None:  # noqa: N802 (http.server naming)
                with fake._lock:
                    auth = self.headers.get("Authorization", "")
                    if auth:
                        parts = auth.split()
                        fake.auth_schemes.append(parts[0] if parts else "")
                    if self.path == "/api/status":
                        self._send(200, {
                            "status": "ok",
                            "active_requests": fake.active_requests,
                            "waiting_requests": fake.waiting_requests,
                            "models_loaded": len(fake.loaded),
                        })
                    elif self.path == "/v1/models/status":
                        models = [
                            {"id": m, "loaded": True, "is_loading": False}
                            for m in sorted(fake.loaded)
                        ]
                        self._send(200, {"models": models})
                    else:
                        self._send(404, {"error": "not found"})

            def do_POST(self) -> None:  # noqa: N802 (http.server naming)
                length = int(self.headers.get("Content-Length", 0) or 0)
                raw = self.rfile.read(length) if length else b""
                with fake._lock:
                    auth = self.headers.get("Authorization", "")
                    if auth:
                        parts = auth.split()
                        fake.auth_schemes.append(parts[0] if parts else "")
                    path = self.path
                    if fake.no_memory_endpoints and ("/unload" in path or path.endswith("/load")):
                        self._send(404, {"error": "not found"})
                        return
                    if path.endswith("/unload"):
                        model_id = path.split("/")[-2]
                        fake.unload_calls.append(model_id)
                        if not fake.stubborn_unload:
                            fake.loaded.discard(model_id)
                        self._send(200, {"status": "ok"})
                    elif path.endswith("/load"):
                        model_id = path.split("/")[-2]
                        fake.load_calls.append(model_id)
                        fake.loaded.add(model_id)
                        self._send(200, {"status": "ok"})
                    elif path == "/v1/chat/completions":
                        try:
                            req = json.loads(raw) if raw else {}
                        except json.JSONDecodeError:
                            req = {}
                        fake.chat_requests.append(req)
                        # The real oMLX auto-loads a model on the first chat
                        # request: the one named in the request, or its default
                        # when no model is given (empty DREAM_OMLX_MODEL). The
                        # fake mirrors that so the memory tests see the same
                        # leak the real server causes.
                        model = str(req.get("model", "") or "")
                        fake.loaded.add(model or fake.default_chat_model)
                        self._send(200, {
                            "choices": [{"message": {"role": "assistant", "content": fake.chat_response}}]
                        })
                    else:
                        self._send(404, {"error": "not found"})

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.base_url = f"http://127.0.0.1:{self._server.server_address[1]}"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self.base_url

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=5)
            self._thread = None

    # -- test helpers ------------------------------------------------------

    def set_loaded(self, model_ids: list[str]) -> None:
        with self._lock:
            self.loaded = set(model_ids)

    def loaded_snapshot(self) -> list[str]:
        with self._lock:
            return sorted(self.loaded)

    def unload_count(self, model_id: str) -> int:
        with self._lock:
            return self.unload_calls.count(model_id)

    def load_count(self, model_id: str) -> int:
        with self._lock:
            return self.load_calls.count(model_id)