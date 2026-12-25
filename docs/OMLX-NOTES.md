# oMLX findings (version 0.8.9)

How Dream sees active requests and what unload does to a running request.
Found by reading the oMLX source bundled at
`/Applications/oMLX.app/Contents/Resources/omlx` (version from `_version.py`),
not by calling the live server. Line numbers are approximate (from greps).

## Endpoints Dream uses

| endpoint | method | purpose |
| --- | --- | --- |
| `/api/status` | GET | aggregate `active_requests`, `waiting_requests` |
| `/v1/models/status` | GET | per-model `loaded`, `is_loading`, `pinned` |
| `/v1/models/{id}/unload` | POST | unload a model |
| `/v1/models/{id}/load` | POST | load a model |
| `/v1/chat/completions` | POST | OpenAI-compatible chat (prompt writer) |

## How to see active requests

`GET /api/status` (handler `server_status`, `server.py` ~3640) returns a
**server-wide aggregate**:

- `active_requests` = sum of `engine.active_request_count()` over all loaded
  engine entries (`server.py` ~3682). `active_request_count` is defined in
  `engine/base.py` (~583, ~673) and tracks in-flight requests per engine.
- `waiting_requests` = `len(scheduler.waiting)` (requests queued behind a busy
  engine).

There is **no per-model active-request count** exposed over HTTP.
`GET /v1/models/status` (handler ~4209; built by `EnginePool.get_status`,
`engine_pool.py` ~5184) returns per-model dicts with `loaded`, `is_loading`,
`pinned`, `last_access`, sizes, etc., but **no** active-request field.

Consequence for Dream: quiescence is judged from the aggregate
`active_requests == 0`. This is conservative — Dream waits even if the active
request belongs to a model it is not about to unload. That is acceptable and
matches the brief ("wait until oMLX has had no active requests").

## What unload does to a running request

`POST /v1/models/{id}/unload` (handler `server.py` ~4277) calls
`EnginePool.request_unload(model_id, reason="manual unload")`
(`engine_pool.py` ~2867):

- If the engine entry is **quiescent** (`_entry_is_quiescent`, ~2320: no
  `in_use` leases, no active requests, no scheduler work), it unloads
  immediately and returns `200 {"status": "ok"}`.
- If the engine is **busy**, it marks a pending unload and **aborts the active
  requests** via `abort_all_requests(reason=..., error_code="model_unloading")`
  (~2900-2930, message "Request aborted because model '{id}' is being
  unloaded"), then unloads once the scheduler drains. It returns
  `202 {"status": "unloading"}`. New acquisitions are rejected while the
  pending-unload marker is set (~2979-2989).

So **unloading a busy model kills its in-flight requests.** This is exactly why
Dream waits for a quiescence window (grace period) before unloading, and why it
never unloads while `active_requests > 0`.

`POST /v1/models/{id}/load` (handler ~4308) blocks until the model is loaded;
if it is already loaded with no pending unload it reports "Already loaded".

## Auth

`verify_api_key` (`server.py` ~409): accepts a Bearer token or `x-api-key`
header; returns 401 "API key required" / "Invalid API key" otherwise. A
loopback-only server with no API key configured (or
`auth.skip_api_key_verification`) accepts requests without a key. On this Mac
`auth.api_key` is set in `~/.omlx/settings.json`, so a key is required for all
of the above. Dream reads the key from `.env` and sends it as a Bearer token;
the key is never logged or echoed.

## Other relevant behaviour

- **TTL eviction** (`EnginePool.check_ttl_expirations`, `engine_pool.py` ~5275):
  oMLX auto-unloads idle models after a timeout, skipping models with active
  requests (refreshing `last_access`). A model Dream recorded at run start could
  therefore be TTL-unloaded mid-run; Dream's restore step simply loads whatever
  was recorded, so this is harmless.
- **Phantom busy** (`engine/base.py` note #1595): a memory-enforcer immediate
  abort can leave `_active_count` non-zero; it is reset by
  `_reset_activity_tracking()` from `EnginePool._unload_engine()`. Dream does
  not depend on this, but it explains occasional stale `active_requests`.

## Where the source lives

- App bundle: `/Applications/oMLX.app/Contents/Resources/omlx`
- Key files: `server.py` (HTTP routes + auth), `engine_pool.py` (unload/load/
  status/TTL), `engine/base.py` (active_request_count), `admin/routes.py` and
  `cluster/routes.py` (admin/cluster equivalents of unload/load).
- Data dir: `~/.omlx/` (`settings.json`, `usage.sqlite3`, logs).