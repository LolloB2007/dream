# Dream — build plan

Dream is a small local service that makes images with MFlux (Qwen-Image-2.1 /
"Omni") on a Mac. It exposes an HTTP API, a command line and an MCP server. Its
core job is to free GPU/unified memory (unload the chat LLM that oMLX has
loaded), run one image at a time in its own process, then put back exactly the
models that were loaded before.

This file is the working plan and the anchor for picking work back up after a
context compaction. Keep the **Status** section current.

The brief is the approved plan; do not wait for a yes. Stop only if
something here is wrong or cannot work.

---

## 1. Hard constraints (from the brief)

- **Never** call the real oMLX load/unload endpoints, never point a test or a
  running Dream at the real oMLX server, never start a real image generation.
  Test against a fake oMLX server and a fake image worker. Read-only oMLX calls
  and reading oMLX/MFlux source are fine.
- The real run happens at the end, by the operator, via `scripts/acceptance.sh`.
- Do not change `~/src/dream-tui` (read-only reference).
- No graphical or terminal interface yet (a Mac window is a later task).
- Nothing personal in code, tests, docs or commit history: no names, home
  paths, keys, or private projects. Invented prompts in tests. (Git author
  metadata name/email is allowed — the owner confirmed.)
- No secret in logs, error messages, process arguments or API replies.
- Do not include or download model weights.
- Code licence MIT. Python 3.11+ with uv. Deps: FastAPI, uvicorn, `mcp`,
  pytest. Any other dep needs a one-sentence justification.
- Do not push, publish or create a repository.

## 2. Architecture

One long-running **service** process hosts the queue engine and the HTTP API.
The CLI and the MCP server are thin HTTP clients of the API (no logic of their
own).

```
dream/
  __init__.py        # __version__
  settings.py        # Settings: load .env (secrets/machine) + config.toml (modes, prompt writer, memory, storage)
  models.py          # JobState enum, Job dataclass, Mode dataclass
  storage.py         # JobStore: SQLite job history, draft cleanup
  omlx.py            # OmlxClient: HTTP to oMLX (status, unload, load, active_requests, chat)
  prompt_writer.py   # PromptWriter: write(description) / edit(base_prompt, instruction) via oMLX chat
  worker.py          # WorkerLauncher: spawn worker subprocess, read JSON-line progress
  mflux_worker.py    # the real worker; runs under MFlux's Python; stdlib+mlx+mflux only (NO dream imports)
  engine.py          # DreamEngine: THE one class — queue + results + state + memory orchestration
  api.py             # create_app(engine) -> FastAPI; bearer-token auth; 127.0.0.1 only
  cli.py             # `dream` command: start/stop/submit/watch/list/save/cancel (HTTP client)
  mcp_server.py      # MCP server over stdio (FastMCP), thin API client
scripts/
  acceptance.sh      # the real-run script (asks first, writes a report, restores on interrupt)
tests/
  fake_omlx.py       # fake oMLX HTTP server (threaded), configurable behaviour
  fake_worker.py     # fake image worker (JSON-line protocol), configurable via spec.simulate
  conftest.py        # fixtures: temp dirs, fake oMLX, engine factory
  test_*.py
docs/
  PLAN.md            # this file
  OMLX-NOTES.md      # oMLX findings (active requests, unload semantics) with source locations
.env.example         # every key explained, no real values
config.toml          # modes + prompt-writer + memory + storage settings (safe to commit)
LICENSE              # MIT
README.md
pyproject.toml       # uv project; deps fastapi, uvicorn, mcp, httpx; dev pytest
.gitignore           # .env, __pycache__, *.db, state dir, drafts
```

**Why httpx (the one extra dep):** async/sync JSON HTTP to oMLX and the Dream
API; it is the standard HTTP client in the FastAPI ecosystem and is already a
transitive dependency of FastAPI's TestClient used by the tests.

**Engine threading model:** the engine runs its processing loop in a dedicated
background **thread** (started on service startup). Public engine methods
(`submit`, `cancel`, `save`, `change`, `delete`, `list`, `get`, `health`) are
thread-safe and fast (enqueue / set flag / read SQLite), so the async FastAPI
endpoints can call them without blocking the event loop. Slow work (LLM prompt
writing, oMLX unload/load, worker subprocess) happens only in the engine thread.
This keeps the design synchronous and easy to test without an async test
plugin.

## 3. Data model

### SQLite (`state_dir/dream.db`), table `jobs`

| column | type | notes |
| --- | --- | --- |
| id | TEXT PK | uuid4 hex |
| created_at | REAL | epoch seconds |
| updated_at | REAL | epoch seconds |
| state | TEXT | JobState value |
| mode | TEXT | `draft` / `final` / custom |
| prompt | TEXT | finished prompt (empty until written/edited) |
| description | TEXT | original plain-language description (if any) |
| edit_base_prompt | TEXT | for change jobs: the prompt being edited |
| edit_instruction | TEXT | for change jobs: the instruction |
| negative_prompt | TEXT | |
| seed | INTEGER | |
| width | INTEGER | |
| height | INTEGER | |
| saved | INTEGER | 0 = draft, 1 = saved |
| path | TEXT | draft path, then moved to output dir on save |
| error | TEXT | failure/cancel reason |
| source_job_id | TEXT | for change jobs |
| step | INTEGER | current step (progress) |
| total_steps | INTEGER | |
| eta_seconds | REAL | estimated remaining, from recent step speed |
| content_checked | INTEGER | 1 once the content rule has passed |
| kind | TEXT | `image` / `upscale` |
| factor | INTEGER | how many times larger an upscale is; 0 for images |
| started_at | REAL | when the worker started |
| peak_memory_gb | REAL | reported by the worker |
| simulate | TEXT | test-only worker behaviour hint (None in production) |

Job history (prompts, seeds) is kept here. Saved images are never deleted by
Dream. Unsaved drafts are deleted after `draft_retention_days` (default 7,
`0` = never).

Columns added after the first release are added to older databases at start
(`_ADDED_COLUMNS` in `storage.py`).

### Runtime state file (`state_dir/state.json`)

Written **before unloading** so a killed Dream restores on next start:

```json
{"run_active": true, "recorded_models": ["<id>", "..."], "worker_pid": 12345, "worker_started_at": 0.0, "prompt_model": ""}
```

Cleared on restore/finish. On startup, if `worker_pid` is set and alive, kill it
(orphaned worker); if `recorded_models` non-empty, restore them.

### File naming

`<job-id>.png` (the job's uuid hex) — never the prompt. Drafts
live in `state_dir/drafts/`; on save the file is moved to `output_dir/`. The
prompt is never embedded in the image (worker sets metadata embedding off).

## 4. Job states

`queued` → (`writing_prompt` | straight to) `unloading` → `generating` →
`done` | `failed` | `cancelled`.

- `queued`: waiting in the queue.
- `writing_prompt`: the LLM is writing/editing the prompt (description or change
  jobs only).
- `unloading`: waiting for quiescence, then unloading recorded models, then
  confirming they are gone.
- `generating`: the worker subprocess is running.
- `done`: success (a draft until saved).
- `failed`: worker error, unload failure, quiescence timeout, prompt-write
  error, or interrupted by restart.
- `cancelled`: cancelled by the user.

`saved` is orthogonal (0/1) to state.

## 5. Memory handling (the heart) — mapping brief steps 1–9

A **run** is a consecutive batch: it starts when the queue goes empty →
non-empty, and ends when the queue is empty again.

1. **One image at a time.** The engine thread processes one job at a time; the
   rest stay queued.
2. **Record before the first image.** At run start, `recorded_models =
   omlx.loaded_model_ids()` (from `GET /v1/models/status`, `loaded == true`),
   then write `state.json` with the list.
3. **Wait for quiescence.** Poll `GET /api/status`; require `active_requests ==
   0` continuously for `grace_period_seconds` (default 5). Any active request
   resets the timer. After `max_wait_seconds` (default 120) without quiescence,
   fail the job with a clear reason. Never unload while a request is active
   (oMLX would abort it).
4. **Unload and confirm.** `POST /v1/models/{id}/unload` for each recorded
   model, then poll `GET /v1/models/status` until each is `loaded == false`.
   If a model stays loaded after a successful unload report, **do not start the
   image** — fail the job ("model did not unload").
5. **One process per image.** Spawn the worker subprocess (its own process
   group); it exits when the image is done, which frees its memory. Confirm the
   process is gone after completion, cancel and crash (poll/wait).
6. **Restore when the queue is empty.** Load again exactly `recorded_models`,
   and nothing else. Do not reload between queued images. Write prompts for
   queued jobs (description/change) **before unloading where possible** — i.e.
   the engine writes/edits prompts for jobs queued at run start while the LLM
   is still loaded.
7. **Restore after success, failure, cancel and timeout.** The recorded list is
   on disk before unloading, so a killed Dream restores them at next start.
8. **LLM reloaded by someone else during an image.** Let oMLX reload it. Do not
   unload it a second time during that image; at restore, skip any recorded
   model that is already loaded (no double load).
9. **Off switch.** `memory.enabled = false` disables all unload/restore. The
   oMLX client degrades gracefully if load/unload endpoints are missing (404/
   405): memory management becomes a no-op, but prompt writing (chat) still
   works.

### With a separate prompt model (`DREAM_PROMPT_MODEL`)

When it is set and differs from the chat model, points 4 and 6 change: record →
quiescence → unload → load the prompt model → write (and judge) prompts →
quiescence → unload → images → restore. At most one model is loaded at any
moment, and none during an image. `state.json` carries `prompt_model`, so a
restart after a crash unloads it before restoring. If it cannot be unloaded
because someone is using it, the restore waits: `state.json` stays, and the
next run or start finishes it.

oMLX answers 409 while a model is still unloading (repeated for 30 s) and 507
when a model does not fit (not repeated; the job fails).

### Restore-once invariant

Whatever happens (success, worker failure, cancel-while-waiting, cancel-during-
image, quiescence timeout), when the queue drains and a run had unloaded
models, restore happens **exactly once**. The engine tracks `run.unloaded` and
`run.recorded`; restore is guarded so it fires once per run.

### Mid-run description/change job (edge case, documented)

If a job needing prompt writing is submitted after the run has already unloaded
the LLM, the engine reloads the LLM (targeted `POST /load`), writes/edits the
prompt, then unloads it again (quiescence + confirm) before generating the
image, so memory is still freed for the image. This is an edge case; the
required tests do not cover it, and it is noted as a known limit.

## 6. Failure cases (each must restore exactly once)

| case | trigger | outcome |
| --- | --- | --- |
| success | worker emits `done` | job `done` (draft); restore on queue empty |
| worker failure | worker emits `error` / non-zero exit | job `failed` with reason; restore |
| cancel while waiting | cancel a `queued`/`unloading` job | job `cancelled`; restore if run had unloaded |
| cancel during image | cancel a `generating` job | kill worker process group, confirm gone; job `cancelled`; restore |
| timeout | quiescence `max_wait` exceeded | job `failed` ("no idle window"); restore |
| Dream killed mid-image | restart | kill orphan worker (state.json pid), restore recorded models |
| nothing loaded before | empty recorded list | nothing unloaded, nothing restored |
| three queued images | one run | one unload, one restore total |
| chat active | `active_requests > 0` | Dream waits; never unloads while it runs |
| LLM reloaded mid-image | someone chats during image | no second unload, no double load at restore |
| unload lies | model stays loaded | image does not start; job `failed` |

## 7. Worker protocol

Service writes a spec JSON file, then runs
`<worker_python> <worker_script> <spec_path>`. Worker writes JSON lines to
stdout (flushed) and exits 0 on success, non-zero on failure.

Spec fields: `prompt`, `negative_prompt`, `seed`, `width`, `height`, `steps`,
`guidance`, `turbo_adapter` (bool), `model_path`, `adapter_path` (or null),
`output_path`, `mode`, `simulate` (test-only).

Worker stdout lines:
- `{"type":"progress","step":N,"total":T,"elapsed":E,"step_seconds":S}`
- `{"type":"log","message":"..."}`
- `{"type":"done","path":"...","peak_memory_gb":X}`
- `{"type":"error","message":"..."}`

The engine reads lines, updates `step`/`total`/`eta_seconds` (ETA from recent
`step_seconds`), and handles `done`/`error`.

### Real worker (`mflux_worker.py`, runs under MFlux's Python)

1. Require MFlux >= 0.25.0 (else error, exit 1). 0.24.0 silently applies only
   192 of the adapter's 448 keys.
2. If `turbo_adapter`: **preflight key-coverage check** — load adapter keys with
   `mx.load`, build pattern mappings from `Qwen21LoRAMapping.get_mapping()` via
   `LoRALoader._build_pattern_mappings`, match each key with
   `LoRALoader._match_pattern`; fail if any key is unmatched. (Validated: all
   448 keys match under 0.25.0.) MFlux itself only *warns* on unmatched keys,
   so this check must live in the worker.
3. Build `QwenImage21` with the mode config: `sigma_shift_terminal=None`,
   `lora_paths=[adapter]`, `lora_scales=[1.0]`, `bake_lora=False`,
   `ssd_stream=True`, cache limit 2 GB, `model_path`.
4. Register an in-loop callback (`model.callbacks`) that emits a `progress` line
   per step and measures step timing (MFlux calls `ctx.in_loop(t, latents)` each
   step — qwen_image_21.py:151).
5. `generate_image(...)`, save to `output_path` with metadata embedding **off**.
6. Emit `done`, exit 0.

The engine sits behind a small interface (`WorkerLauncher`) so another model or
engine can be added without touching the queue.

### Upscale worker (`mflux_upscale_worker.py`)

Same protocol; spec fields `source_path`, `factor`, `seed`, `model_path`,
`output_path`. Checked against MFlux 0.25.0 and the int8 build:

- MFlux's loader does not know this build's file names, so the worker builds the
  transformer from `config.json` (`transformer_overrides`, `quantization`) and
  assembles `SeedVR2` itself. All 1714 transformer and 250 VAE weights must
  match by name and shape, or it stops.
- The build is float16. The worker converts it to MFlux's bfloat16, except the
  RoPE frequencies, as MFlux's loader does. In float16 the result is black.
- The result is compared with its source on a 16x16 grid; if an area is far off,
  the job fails.
- `ScaleFactor` rounds the short side down to a multiple of 16. The worker passes
  the short side as an int, which is exact, and checks the size of the result.
- Only pixels are written, so metadata of the source cannot reach the result.
- One step means no point to notice a cancel: no SIGTERM handler, and the
  launcher sends SIGKILL after 5 s.

## 8. Interfaces

### HTTP API (`api.py`) — 127.0.0.1 only, bearer token on every endpoint

- `POST /jobs` — submit. Body: `{description?, prompt?, mode?, seed?, width?,
  height?}`. Returns `{job_id}` at once (202).
- `GET /jobs` — list.
- `GET /jobs/{id}` — status/details.
- `POST /jobs/{id}/cancel`
- `POST /jobs/{id}/save`
- `POST /jobs/{id}/change` — body `{instruction}`; creates a new job reusing the
  source's seed/size/mode; returns the new `job_id`.
- `DELETE /jobs/{id}` — delete record + draft file (refuses to delete saved
  images).
- `GET /health`

Auth: `Authorization: Bearer <token>` (token from `.env`). Wrong/missing token →
401. The token and the oMLX key never appear in logs or replies.

### CLI (`cli.py`) — `dream`

`dream start` (spawn `dream serve` detached, write pid file), `dream stop`,
`dream serve` (run the service in the foreground), `dream submit`,
`dream watch <id>`, `dream list`, `dream save <id>`, `dream cancel <id>`. All
except `serve` are HTTP clients of the API. Console script `dream` in
pyproject.

### MCP server (`mcp_server.py`) — stdio, thin API client

Tools: `generate_image`, `get_job`, `list_jobs`, `cancel_job`, `save_image`,
`change_image`. `generate_image` returns the job id straight away; its
description tells the calling model to end its turn and check later (its own
model is about to be unloaded). A finished job returns the file path. Reads
`DREAM_API_URL` + `DREAM_API_TOKEN` from the environment/.env.

**mcp 2.x API note:** the installed `mcp` is 2.4.1, where `FastMCP` was renamed
to `MCPServer` (`from mcp.server.mcpserver import MCPServer`). Use
`@server.tool(name=..., description=...)` and `server.run(transport="stdio")`.
(If pinning `mcp<2` instead, the v1 `FastMCP` API applies.)

### Hook

`DREAM_HOOK` (from `.env`): a command run when a job ends, with
`DREAM_JOB_ID`, `DREAM_JOB_STATUS`, `DREAM_JOB_PATH` (and `DREAM_JOB_ERROR`) as
environment variables. Optional; not set up by default.

## 9. Settings

### `.env` (secrets / machine-specific; git-ignored; `.env.example` committed)

- `DREAM_OMLX_URL` — oMLX base URL (LLM).
- `DREAM_OMLX_API_KEY` — oMLX API key (secret).
- `DREAM_OMLX_MODEL` — LLM model id for prompt writing.
- `DREAM_API_TOKEN` — Dream's own bearer token (secret).
- `DREAM_API_PORT` — Dream API port (default e.g. 8765).
- `DREAM_MFLUX_PYTHON` — path to MFlux's Python (uv tool).
- `DREAM_MODEL_PATH` — path to the Omni/Qwen-Image model dir.
- `DREAM_TURBO_ADAPTER` — path to the turbo adapter safetensors.
- `DREAM_OUTPUT_DIR` — folder for saved images.
- `DREAM_STATE_DIR` — state dir (db, state.json, drafts); default `~/.dream`.
- `DREAM_HOOK` — optional end-of-job hook command.

### `config.toml` (safe to commit)

```toml
default_mode = "draft"
draft_retention_days = 7

[modes.draft]
steps = 8
guidance = 1.0
turbo_adapter = true
negative_prompt = ""

[modes.final]
steps = 35
guidance = 5.0
turbo_adapter = false
negative_prompt = " "

[memory]
enabled = true
grace_period_seconds = 5
max_wait_seconds = 120

[prompt_writer]
temperature = 0.6
max_words = 150
timeout_seconds = 120
# system prompts have code defaults, overridable here
```

## 10. Prompt writer

One flowing English description, concrete, up to ~150 words; lettering/text in
the image goes in quotation marks exactly as it should appear; follow the user's
request and do not add people or objects they did not ask for; always English.
System prompt is a code default, overridable in `config.toml`. Change/edit uses
a separate system prompt that revises an existing prompt per an instruction,
keeping everything else.

## 11. Research findings (with source locations)

### oMLX 0.8.9 (source: `/Applications/oMLX.app/Contents/Resources/omlx`)

- `GET /api/status` (`server.py` ~3640, `server_status`): aggregate
  `active_requests` (sum of `engine.active_request_count()` over loaded engines)
  and `waiting_requests` (`len(scheduler.waiting)`). **No per-model
  active-request count.** `engine/base.py` ~583/673 define `active_request_count`.
- `GET /v1/models/status` (`server.py` ~4209; `engine_pool.py` `get_status`
  ~5184): per-model `loaded`, `is_loading`, `pinned`, `last_access`, etc. No
  active-request field.
- `POST /v1/models/{id}/unload` (`server.py` ~4277) →
  `engine_pool.request_unload` (`engine_pool.py` ~2867). Quiescent
  (`_entry_is_quiescent`, ~2320: no `in_use`, no active requests, no scheduler
  work) → unload now, 200 `{"status":"ok"}`. Busy → mark pending unload and
  **abort active requests** (`abort_all_requests`, `error_code="model_unloading"`,
  ~2900-2930), unload when drained, 202 `{"status":"unloading"}`. **This is why
  Dream waits for quiescence before unloading.**
- `POST /v1/models/{id}/load` (`server.py` ~4308): blocks until loaded;
  "Already loaded" if loaded with no pending unload.
- Auth (`server.py` ~409 `verify_api_key`): Bearer or `x-api-key`; loopback with
  no key configured (or `skip_api_key_verification`) accepts no-auth. This Mac
  has `auth.api_key` set, so a key is required.
- TTL eviction (`engine_pool.py` ~5275): auto-unloads idle models, skips models
  with active requests.
- Chat: OpenAI-compatible `POST /v1/chat/completions`.
- This Mac: oMLX on `127.0.0.1:9140` (from `~/.omlx/settings.json`, value
  redacted). **Do not point Dream/tests at it.**

See `docs/OMLX-NOTES.md` for the full write-up.

### MFlux 0.25.0 (uv tool at `~/.local/share/uv/tools/mflux`, Python 3.13)

- `LoRALoader.load_and_apply_lora`
  (`mflux/models/common/lora/mapping/lora_loader.py:36`): `_apply_single_lora`
  computes `unmatched_keys` and only **warns**; raises only on `failed_targets`
  or zero applied. Partial matches do NOT fail → the worker must add its own
  coverage check.
- Preflight validated: all 448 adapter keys match under 0.25.0's mapping.
- Adapter: 448 keys, two naming schemes (`lora_A/lora_B.weight` and
  `lora.up/down.weight`).
- `QwenImage21.generate_image`
  (`mflux/models/qwen21/variants/txt2img/qwen_image_21.py` ~60); the loop calls
  `ctx.in_loop(t, latents)` per step (~151); `ctx = self.callbacks.start(...)`
  (~115). Register an in-loop callback for progress.
- `CallbackRegistry` (`mflux/callbacks/callback_registry.py`); `InLoopCallback`
  (`mflux/callbacks/callbacks.py`).
- `ModelConfig.qwen_image_21()` (`mflux/models/common/config/model_config.py`
  ~200); `sigma_shift_terminal` parameter.
- Init order (`qwen_image21_initializer.py`): `Qwen21W8A8.validate` (~52) →
  `prepare` (~87) → `apply_lora` (~91, uses `Qwen21LoRAMapping.get_mapping()`).
- SSD-stream guardrails: cannot combine with quantize, LoRA + `bake_lora` (use
  `bake_lora=False`), or W8A8.

### omni-image (`~/.local/bin/omni-image`)

Reference for calling MFlux on this Mac (read earlier; re-read when building the
worker for the exact `generate_image` call and image-save path).

### Old dream-tui (`~/src/dream-tui`, ~850 lines, read-only)

Keep: one class owning queue/results/state; drafts staged until saved;
date-time-seed filenames; prompt edits preserve seed; unload LLM before
generating. Drop: Draw Things/Ollama/SD1.5 specifics, curses, 7-field schema.

## 12. Test plan (fixtures + required tests)

Fixtures: `tests/fake_omlx.py` (threaded HTTP server, configurable loaded
models / active_requests / unload behaviour / call recording),
`tests/fake_worker.py` (JSON-line worker driven by `spec.simulate`:
`ok`/`fail`/`hang`/`crash`), `tests/conftest.py` (temp state/output dirs, engine
factory pointing at the fake oMLX and fake worker).

Required tests (from the brief):
- Success, worker failure, cancel-while-waiting, cancel-during-image, timeout →
  models restored exactly once each.
- Dream killed during an image, restarted → models restored, no worker left.
- Nothing loaded before → nothing loaded after.
- Three queued images → one unload, one restore total.
- Chat request active → Dream waits, never unloads while it runs.
- LLM loaded by someone else during an image → no second unload, no double load.
- Unload reports success but model stays loaded → image does not start.
- API without/wrong token refused; key and token never in logs or replies.
- MCP `generate_image` returns within one second while an image is running.

## 13. Order of work (Status)

Each step tested and committed on `feat/dream`.

1. [x] Project skeleton: pyproject, .gitignore, .env.example, config.toml,
       LICENSE, package stub. (uv env synced: mcp 2.4.1, httpx 0.29 for tests.)
2. [x] Settings (`.env` + `config.toml` loader) + tests. (8 tests pass.)
3. [x] Storage (SQLite) + queue + tests. (models.py, storage.py, engine.py queue lifecycle; 31 new tests, suite now 39 passing. Processing thread + memory orchestration land in step 4.)
4. [x] Memory handling (omlx client + engine orchestration) + fake oMLX + tests. (omlx client + FakeOmlx in cc8e121; engine processing thread, run bookkeeping, quiescence wait, unload-confirm, crash recovery + 11 memory tests. Suite now 59 passing.)
5. [x] Worker (launcher + mflux_worker + fake worker) + tests. (WorkerLauncher spawns the MFlux subprocess, reads JSON-line progress, confirms it is gone, exposes the PID; mflux_worker.py enforces MFlux>=0.25.0, full adapter-key coverage, turbo schedule, ssd_stream, no prompt metadata. 8 launcher tests; mflux_worker syntax-checked, real run pending. Suite 67.)
6. [x] Prompt writer + tests. (PromptWriter.write/.edit via oMLX chat; flowing-description + lettering-in-quotes system prompts, overridable; engine writes prompts before unloading. Fixed the _wait_for_job pop bug. 11 tests. Suite 78.)
7. [x] HTTP API + auth + tests. (create_app FastAPI, bearer token via hmac.compare_digest on every route, 401/404/409/400 mapping, job id at once on submit, token never in replies. 14 tests. Suite 92.)
8. [x] CLI + tests. (dream console script: serve/start/stop + submit/watch/list/save/cancel as thin HTTP clients; __main__.py for 'python -m dream'. 12 tests against a real uvicorn server. Suite 104.)
9. [x] MCP server + tests. (stdio MCPServer on mcp 2.4.1; six tools — generate_image/get_job/list_jobs/cancel_job/save_image/change_image — as thin ApiClient calls; generate_image returns the job id at once and its description tells the calling model to end its turn. 6 tests against a real uvicorn server, including the required "returns within a second while an image runs". Suite 110.)
10. [x] README + OMLX-NOTES + acceptance.sh. (README rewritten as the full docs: architecture, install, CLI/API/MCP usage, jobs and files, config, hook, tests, known limits — change marked experimental as required. OMLX-NOTES.md was already complete. scripts/acceptance.sh: asks first, submits one real description job, verifies the image and the model restore, writes the git-ignored acceptance-report.md (home redacted), cancels on interrupt; credentials go to curl via stdin config so they never hit argv or logs. Exercised against fake API/oMLX servers: PASS, FAIL, abort and SIGINT paths. Suite 110.)
11. [x] Fresh-clone test in a temp dir; git-history secret/personal scan. (Clone → uv sync → 110/110 tests, CLI and MCP entry points work; the clone exposed that pytest lived in an optional extra, moved to the default dev dependency group. All 19 revisions scanned — content, commit messages, file names, blob sizes: no names, home paths, keys, secret-shaped values or weights. One finding: the machine-specific oMLX port in .env.example (the plan requires "no real values" there) — replaced with a generic placeholder; it stays in PLAN.md as the documented finding and in test fixtures as invented data. A final full-suite run exposed two timing-flaky memory tests under load — their 0.5s max_wait deadline raced their own sleep-and-assert overhead; both now run with a 2.0s deadline (the timeout path keeps its own 0.3s test); 50 consecutive runs green.)
12. [x] 3D asset generation (TRELLIS.2 via trellis-silicon). (JobKind.MODEL3D, storage/schema migration, DREAM_3D_PYTHON, trellis_worker.py, engine model3d() with image-path/from-job/description-first inputs, API, CLI, MCP and README coverage. The real TRELLIS run remains operator-driven: the C0 spike and acceptance step happen only after the gated weights are on this machine.)

## 14. Known limits / decisions

- Change (edit) is **experimental**: nobody has verified the same seed keeps the
  picture similar with this model. Marked in the README.
- Mid-run description/change job requires reloading the LLM to write the prompt
  (then unloading again) — an edge case, not covered by required tests.
- `active_requests` is a server-wide aggregate, so Dream waits conservatively
  even if the active request is for a model it is not unloading.
- ETA is estimated from recent step durations (steps slow as the fanless Mac
  heats up, ~14→21 s in `final`).
- The real run has **not** happened yet; `scripts/acceptance.sh` is run by the operator.