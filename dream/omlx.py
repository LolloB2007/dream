"""HTTP client for the oMLX server.

Dream talks to oMLX over its HTTP API to:

* read which models are loaded and how many requests are active
  (``GET /api/status``, ``GET /v1/models/status``),
* unload and reload models around image generation
  (``POST /v1/models/{id}/unload`` and ``.../load``),
* write prompts through the chat endpoint (``POST /v1/chat/completions``).

The API key is sent only as a Bearer token and is never logged or echoed.

Findings that shaped this client live in ``docs/OMLX-NOTES.md``: oMLX exposes
no per-model active-request count, so quiescence is judged from the
server-wide ``active_requests``; and unloading a busy model aborts its
in-flight requests, which is why Dream waits before unloading.
"""

from __future__ import annotations

import time

import httpx

# Status codes that mean "this server does not implement the endpoint".
_MISSING = {404, 405, 501}

# oMLX answers 409 while it is still unloading the model a request names. That
# passes within seconds, so the request is repeated for a short, limited time.
BUSY_RETRY_SECONDS = 30.0
BUSY_RETRY_INTERVAL = 0.5

# Loading a large model can take minutes on a cold disk.
LOAD_TIMEOUT = 300.0


class OmlxError(Exception):
    """An oMLX request failed unexpectedly."""


class OmlxUnsupported(OmlxError):
    """The oMLX server lacks this endpoint (e.g. no load/unload support).

    Memory management degrades to a no-op in this case, but prompt writing
    (chat) still works.
    """


class OmlxUnreachable(OmlxError):
    """The oMLX server could not be reached at all (the connection failed).

    Issue #1 item 11: nothing is listening at the oMLX address, so nothing
    can be loaded and nothing needs unloading. This is distinct from a server
    that answers with an error (``OmlxError``), which may still have models
    loaded. The engine treats the two differently around image generation.
    """


class OmlxNoMemory(OmlxError):
    """oMLX has not enough free memory to load the model (HTTP 507)."""


class OmlxTruncated(OmlxError):
    """The model hit the token limit, so its answer is incomplete."""


class OmlxClient:
    """Synchronous JSON client for one oMLX server."""

    def __init__(self, base_url: str, api_key: str = "", timeout: float = 60.0):
        self.base_url = base_url.rstrip("/")
        # The credential is folded straight into the client's headers and not
        # kept as a separate attribute, so it can never be logged or echoed.
        headers: dict[str, str] = {}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        self._client = httpx.Client(base_url=self.base_url, headers=headers, timeout=timeout)
        self.busy_retry_seconds = BUSY_RETRY_SECONDS
        self.busy_retry_interval = BUSY_RETRY_INTERVAL

    def close(self) -> None:
        self._client.close()

    # -- internals ---------------------------------------------------------

    def _json(self, method: str, path: str, *, allow_missing: bool = False, **kwargs) -> object:
        try:
            resp = self._client.request(method, path, **kwargs)
            deadline = time.monotonic() + self.busy_retry_seconds
            while resp.status_code == 409 and time.monotonic() < deadline:
                time.sleep(self.busy_retry_interval)
                resp = self._client.request(method, path, **kwargs)
        except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
            # Issue #1 item 11: the connection could not be established --
            # nothing is listening at the oMLX address. Raised as
            # OmlxUnreachable so the engine can tell "nothing loaded, nothing
            # to unload" from "the server answered with an error" (a model may
            # still be loaded). The message names the path only; never the key.
            raise OmlxUnreachable(
                f"oMLX request {method} {path} failed: {exc.__class__.__name__}"
            ) from exc
        except httpx.HTTPError as exc:
            # The message names the path only; it never carries the key.
            raise OmlxError(f"oMLX request {method} {path} failed: {exc.__class__.__name__}") from exc
        if resp.status_code in _MISSING:
            if allow_missing:
                raise OmlxUnsupported(f"oMLX does not support {method} {path}")
            raise OmlxError(f"oMLX endpoint {path} is missing (HTTP {resp.status_code})")
        if resp.status_code == 507:
            raise OmlxNoMemory("oMLX has not enough free memory to load the model")
        if resp.status_code == 409:
            raise OmlxError(f"oMLX is still busy with the model ({method} {path}, HTTP 409)")
        if resp.is_error:
            raise OmlxError(f"oMLX {method} {path} failed with HTTP {resp.status_code}")
        return resp.json()

    # -- status ------------------------------------------------------------

    def get_status(self) -> dict:
        data = self._json("GET", "/api/status")
        return data if isinstance(data, dict) else {}

    def active_requests(self) -> int:
        return int(self.get_status().get("active_requests", 0) or 0)

    def waiting_requests(self) -> int:
        return int(self.get_status().get("waiting_requests", 0) or 0)

    def models_status(self) -> list[dict]:
        data = self._json("GET", "/v1/models/status")
        # oMLX returns {"models": [...]}; tolerate a bare list too.
        if isinstance(data, dict):
            models = data.get("models", [])
        else:
            models = data
        return [m for m in models if isinstance(m, dict)]

    def loaded_model_ids(self) -> list[str]:
        """Ids of models oMLX currently reports as loaded."""
        return [m["id"] for m in self.models_status() if m.get("loaded") and m.get("id")]

    def is_loaded(self, model_id: str) -> bool:
        for m in self.models_status():
            if m.get("id") == model_id:
                return bool(m.get("loaded"))
        return False

    # -- load / unload -----------------------------------------------------

    def unload(self, model_id: str) -> None:
        """Ask oMLX to unload a model.

        Raises :class:`OmlxUnsupported` if the server has no unload endpoint.
        The caller confirms the model is actually gone via :meth:`is_loaded`.
        """
        self._json("POST", f"/v1/models/{model_id}/unload", allow_missing=True)

    def load(self, model_id: str) -> None:
        """Ask oMLX to load a model.

        Raises :class:`OmlxUnsupported` if the server has no load endpoint.
        """
        self._json("POST", f"/v1/models/{model_id}/load", allow_missing=True, timeout=LOAD_TIMEOUT)

    # -- chat (used by the prompt writer) ---------------------------------

    def chat(
        self,
        messages: list[dict],
        model: str = "",
        temperature: float = 0.6,
        max_tokens: int | None = None,
        timeout: float | None = None,
    ) -> str:
        payload: dict = {"messages": messages, "temperature": temperature}
        if model:
            payload["model"] = model
        if max_tokens:
            payload["max_tokens"] = max_tokens
        request_kwargs: dict = {"json": payload}
        if timeout is not None:
            # Issue #1 item 13: per-request timeout. The client's fixed 60s
            # default is too short when the first chat request has to load a
            # large model, so the prompt writer passes its own timeout here.
            request_kwargs["timeout"] = timeout
        data = self._json("POST", "/v1/chat/completions", **request_kwargs)
        try:
            choice = data["choices"][0]  # type: ignore[index]
            content = choice["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise OmlxError("unexpected chat response shape") from exc
        if choice.get("finish_reason") == "length":
            raise OmlxTruncated("the model's answer was cut off at the token limit")
        # The model's thinking arrives separately in ``reasoning_content``. It is
        # never returned, stored or logged.
        return content or ""
