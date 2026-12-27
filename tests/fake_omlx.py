"""A fake oMLX HTTP server for the test suite.

Dream must never touch the real oMLX server (unloading the model that serves
the assistant would stop the assistant mid-work). Every test that needs oMLX
talks to this fake instead. It implements the endpoints Dream uses and exposes
controllable state so tests can exercise:

* quiescence waiting (``active_requests`` / ``waiting_requests``),
* unload and load (including the "unload reports success but the model stays
  loaded" case via ``stubborn_unload``),
* a server that lacks the load/unload endpoints (``no_memory_endpoints``),
* chat completions for the prompt writer, including ``reasoning_content`` and
  a 409 "still unloading" answer,
* the order of load / unload / chat calls (``call_log``), and a guard that
  refuses to load two models at once (issue #2 step 7).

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
        # Ordered log of every load / unload / chat call, as (kind, model_id),
        # so a test can assert the exact order the engine made them (issue #2
        # step 2 relies on this). ``kind`` is "load", "unload" or "chat";
        # ``model_id`` is the model the call named ("" for a chat that named
        # none).
        self.call_log: list[tuple[str, str]] = []
        # Models that are "still unloading": a chat request for one of them is
        # answered with HTTP 409 until it is removed (issue #2 step 3).
        self.unloading: set[str] = set()
        # With a number here, a model leaves ``unloading`` after that many 409s.
        self.busy_answers: int | None = None
        # Models that do not fit: loading them is answered 507.
        self.too_big: set[str] = set()
        # Answers for the next chats, before ``chat_response`` is used.
        self.chat_replies: list[str] = []
        self.finish_reason = "stop"
        # Called with the request body while the chat runs, outside the lock.
        self.on_chat = None
        # Double-load guard violations (issue #2 step 7): a load that would
        # put two different models in memory at once. Empty unless a test (or
        # the engine) trips it.
        self.double_load_violations: list[tuple[str, str]] = []
        # Authorization header schemes seen (scheme only, never the value).
        self.auth_schemes: list[str] = []
        # Behaviour switches.
        self.chat_response = "a fake prompt written by the local model"
        # The reasoning the fake model "thinks" before answering. The real
        # oMLX returns it in ``reasoning_content``; the client must ignore it
        # (issue #2 step 4). Never stored in a job prompt or logged.
        self.chat_reasoning = "a fake reasoning the model thought about"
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

            def _refuse_double_load(self, new_model: str) -> bool:
                # Issue #2 step 7: refuse to load a model while a different
                # one is in memory, so no test can silently load two models
                # together. Returns True when the load was refused. The caller
                # must hold fake._lock.
                conflict = fake._would_load_two_models(new_model)
                if conflict is None:
                    return False
                fake.double_load_violations.append((conflict, new_model))
                self._send(500, {
                    "error": (
                        f"refusing to load {new_model!r}: {conflict!r} is "
                        "already loaded (two models would be loaded together)"
                    )
                })
                return True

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
                if fake.on_chat is not None and self.path == "/v1/chat/completions":
                    fake.on_chat(json.loads(raw))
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
                        fake.call_log.append(("unload", model_id))
                        if not fake.stubborn_unload:
                            fake.loaded.discard(model_id)
                        self._send(200, {"status": "ok"})
                    elif path.endswith("/load"):
                        model_id = path.split("/")[-2]
                        fake.load_calls.append(model_id)
                        fake.call_log.append(("load", model_id))
                        if model_id in fake.too_big:
                            self._send(507, {"error": "not enough memory"})
                            return
                        if self._refuse_double_load(model_id):
                            return
                        fake.loaded.add(model_id)
                        self._send(200, {"status": "ok"})
                    elif path == "/v1/chat/completions":
                        try:
                            req = json.loads(raw) if raw else {}
                        except json.JSONDecodeError:
                            req = {}
                        fake.chat_requests.append(req)
                        model = str(req.get("model", "") or "")
                        fake.call_log.append(("chat", model))
                        effective = model or fake.default_chat_model
                        # Issue #2 step 3: a chat request for a model that is
                        # still unloading is answered 409 (oMLX is busy
                        # unloading it); the client retries until it is not.
                        if effective in fake.unloading:
                            if fake.busy_answers is not None:
                                fake.busy_answers -= 1
                                if fake.busy_answers <= 0:
                                    fake.unloading.discard(effective)
                            self._send(409, {"error": f"model {effective!r} is unloading"})
                            return
                        # The real oMLX auto-loads a model on the first chat
                        # request: the one named in the request, or its default
                        # when no model is given (empty DREAM_OMLX_MODEL). The
                        # fake mirrors that so the memory tests see the same
                        # leak the real server causes. Issue #2 step 7: the
                        # auto-load is guarded so two models never load
                        # together.
                        if self._refuse_double_load(effective):
                            return
                        fake.loaded.add(effective)
                        self._send(200, {
                            "choices": [{
                                "finish_reason": fake.finish_reason,
                                "message": {
                                    "role": "assistant",
                                    "content": (
                                        fake.chat_replies.pop(0)
                                        if fake.chat_replies else fake.chat_response
                                    ),
                                    "reasoning_content": fake.chat_reasoning,
                                }
                            }]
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

    def _would_load_two_models(self, new_model: str) -> str | None:
        # Returns the already-loaded model that conflicts with loading
        # ``new_model`` (which would put two different models in memory), or
        # None when the load is safe. The caller must hold ``_lock``.
        if new_model in self.loaded:
            return None  # already loaded; the load changes nothing
        if self.loaded:
            return next(iter(self.loaded))  # a different model is in memory
        return None
