# Dream — feature plan: 3D asset generation (TRELLIS.2)

Status: approved by Lorenzo (2026-12-31). Five decisions are locked:

- **Engine.** TRELLIS.2 (Microsoft, MIT) via the `trellis-silicon` Apple Silicon
  port. Rationale and the rejected alternatives live in
  `3d-feasibility-study.md` (repo root); do not re-litigate them here.
- **Spike division.** Lorenzo does one thing only: get the model onto the
  machine (Hugging Face login, gated DINOv3 approval, ~15 GB of weights).
  Hermes does everything else — clone, Metal Toolchain, `setup.sh`, the
  measurement run, the report.
- **Inputs.** A 3D job accepts exactly one of: an image file path, a finished
  Dream image job to chain from (`--from-job`), or a description (text → image
  → 3D, the full pipeline).
- **Content rule.** Text-only, fail-closed, exactly like reference jobs. The
  input image is never judged (no vision model is loaded); this is documented,
  not hidden.
- **Texture.** On by default (full PBR bake). `--no-texture` for fast drafts.

This file is the working plan and the anchor for picking the work back up after
a context compaction. Keep the **Checkpoints** section current. Commit at every
checkpoint; each checkpoint is tested before it is committed. Never push.

---

## 1. The idea

Dream already frees the chat LLM's memory, runs one generation in its own
process, and restores exactly what was loaded. That machinery is engine-agnostic:
`worker.py` says the engine "never imports MFlux or knows how an image is made."
A 3D asset is just another job whose worker speaks the same JSON-line protocol.

So a `MODEL3D` job is a new job kind that:

1. takes one input image (a file path, a finished Dream image, or an image the
   engine makes first from a description),
2. unloads the chat LLM exactly like every other job (no change to the memory
   orchestration),
3. runs `trellis-silicon`'s pipeline in its own subprocess under a separate
   Python environment,
4. writes a textured GLB draft, and
5. restores the recorded models when the queue drains.

The whole feature is the reference-images feature (commits f016ba3..d275153)
with a different engine, a different output extension, and an input-image path.

## 2. Hard constraints

Inherited from `docs/PLAN.md` §1 and the later features:

- Never call the real oMLX or start a real generation in tests. Test against the
  fake oMLX (`tests/fake_omlx.py`) and a fake worker only. The real TRELLIS run
  happens once, in the C0 spike and the C7 acceptance, by the operator.
- No secrets, names, home paths or private projects in code, tests, docs or
  commit history. Invented prompts and invented image paths in tests.
- No secret in logs, error messages, process arguments or API replies.
- Python 3.11+, uv. **No new dependency in the `dream` package.** The TRELLIS
  stack lives in its own venv (the worker's), never in Dream's. The worker script
  imports `trellis_silicon`; the `dream` package never does.
- Do not push, publish or create a repository.
- The memory-orchestration invariants from issue #4 (stop → re-queue, free any
  loaded model before every generation, never double-load, restore-once) must
  keep holding for 3D jobs exactly as they do for images.

New constraint specific to this feature:

- The TRELLIS worker runs under `DREAM_3D_PYTHON`, a Python environment that is
  **not** Dream's and **not** MFlux's. It is the `trellis-silicon` venv. The
  worker script must not import anything from the `dream` package (same rule as
  `mflux_reference_worker.py`).

## 3. Engine and environment (the C0 spike)

This is the risk gate. Nothing in §4 onward is written until the spike proves
the numbers hold on this exact machine.

### 3.1 What Lorenzo does (the only part)

Get the model onto the machine:

1. `hf auth login` — Hugging Face CLI login (his account).
2. Request access to the gated weight
   `facebook/dinov3-vitl16-pretrain-lvd1689m`
   (https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m — usually
   instant approval).
3. Ensure the ~15 GB of TRELLIS.2 weights are downloaded. They land in the
   Hugging Face cache (`~/.cache/huggingface`). This can be a pre-download
   (`hf download microsoft/TRELLIS.2-4B` plus the DINOv3 repo) or left to the
   first `trellis-silicon` run in §3.2 — whichever is cleaner once the login is
   in place. Either way the weights must be present before the measured run.

### 3.2 What Hermes does (everything else)

1. Clone `trellis-silicon` to a stable location (suggest `~/src/trellis-silicon`,
   consistent with the existing `~/src/dream-tui`; the location only matters
   because `DREAM_3D_PYTHON` points at its venv).
2. `xcodebuild -downloadComponent MetalToolchain` (recommended; builds the Metal
   sparse-conv / mesh / baker kernels). Without it everything still runs but in a
   degraded mode — record which mode the measurement used.
3. `bash setup.sh` — creates `.venv`, editable-installs the package (registering
   `trellis-silicon`, `trellis-silicon-web`, `trellis-silicon-patch`), clones and
   patches TRELLIS.2, builds the Metal backends (~85 s on an M5). Confirm the
   `flex_gemm` sparse-conv backend is active (the README's `[trellis-silicon]
   flex_gemm unavailable` line must NOT appear; if it does, `rm -rf deps && bash
   setup.sh`).
4. Run one real asset on an invented test image (never a personal one):
   `/usr/bin/time -l <venv>/bin/trellis-silicon <test.png> --seed 42 --output
   spike` and capture peak RSS, wall time, and the GLB.
5. Record thermals: a fanless M5 throttles on long runs. Note whether the ~2.4
   min default `512` run completed at full speed or slowed (the README already
   warns steps slow as the chassis heats).
6. Write `spike-report.md` (repo root, git-ignored like `acceptance-report.md`,
   or committed if Lorenzo prefers): peak memory, wall time, backend used,
   thermal behaviour, and a GO / NO-GO verdict.

### 3.3 The GO / NO-GO gate

- **GO** if peak memory leaves comfortable headroom on 32 GB with the LLM
  unloaded (the README's 16.9–18.5 GB for the `512` pipeline is the expectation;
  Dream unloads the LLM first, so the worker gets the machine to itself) and the
  run completes without watchdog kills.
- **NO-GO / downgrade** if it does not. The fallback is the `--steps 8` fast mode
  (~14% shorter) or shape-only (`--no-texture`). The plan below assumes GO; a
  NO-GO changes §6 (worker parameters) but not the rest.

### 3.4 What the spike must also confirm (feeds §6)

- The programmatic API surface: `trellis_silicon.core.load_pipeline(pipeline_type,
  resident=False)` and `generate_glb(pipeline, image, *, seed, pipeline_type,
  texture_size, no_texture, output_base, steps, color_match)` → a dict with
  `glb_path`, `vertices`, `triangles`, `gen_time`, `bake_time`, `backend`.
  `generate_glb` is a single blocking call (`pipeline.run`); it exposes **no
  per-denoising-step callback**. This is why §6 designs progress and cancel
  around phases, not steps.
- Whether a per-step hook can be injected into the TRELLIS sampler without
  patching internals (if yes, note it; v1 does not depend on it).
- The best peak-memory metric for a PyTorch-MPS worker: `resource.getrusage(
  RUSAGE_SELF).ru_maxrss` (peak RSS) vs `torch.mps` allocation stats. v1 uses
  `ru_maxrss`.

## 4. Data model

### 4.1 New job kind

`dream/models.py` — add to `JobKind`:

```
MODEL3D = "model3d"
```

### 4.2 New job fields

`dream/models.py` — add to the `Job` dataclass (after `reference_paths`):

```
input_image_path: str = ""      # direct image file (image-path mode); empty for
                                # chaining/description-first, which resolve from
                                # source_job_id at run time
asset_format: str = "glb"       # output format; v1 is glb only
texture: bool = True            # full PBR bake on by default; --no-texture clears
followup_model3d: bool = False  # on an IMAGE job: spawn a MODEL3D job when this
                                # image reaches DONE (description-first pipeline)
```

`followup_model3d` is the description-first mechanism (§7.4). It lives on the
image job so the 3D job is only ever created once its source image is DONE —
which is why no job-dependency logic is needed in the run loop (§7.5 explains
why the alternative was rejected).

### 4.3 Storage

`dream/storage.py`:

- `_SCHEMA` (the CREATE TABLE for fresh databases) gains four columns:
  - `input_image_path TEXT NOT NULL DEFAULT ''`
  - `asset_format TEXT NOT NULL DEFAULT 'glb'`
  - `texture INTEGER NOT NULL DEFAULT 1`
  - `followup_model3d INTEGER NOT NULL DEFAULT 0`
- `_ADDED_COLUMNS` gains the same four (the mechanism ALTERs older databases at
  start, so no migration script is needed). Note `texture` defaults to **1**
  here (True), unlike the other booleans which default to 0.
- `_COLUMNS` gains the four names, in that order, after `reference_paths`.
- `_values`: add `"texture"` and `"followup_model3d"` to the bool→int tuple
  (currently `("saved", "content_checked", "questions_asked")`).
- `_row_to_job`: read `input_image_path=row["input_image_path"]`,
  `asset_format=row["asset_format"]`, `texture=bool(row["texture"])`,
  `followup_model3d=bool(row["followup_model3d"])`.

No change to `recoverable_jobs` (a `queued` MODEL3D job is recovered and
re-queued like any queued job; its source image, if any, is already DONE).

## 5. Settings and config

`dream/settings.py`:

- `Settings` gains one field, optional like `upscale_model`:
  `trellis_python: str = ""` — the path to the `trellis-silicon` venv's Python
  (e.g. `~/src/trellis-silicon/.venv/bin/python`).
- `_env()`'s optional-key list gains `"DREAM_3D_PYTHON"`. It is **not** in
  `_REQUIRED_ENV` (3D is optional; a machine without it simply cannot submit 3D
  jobs).
- `load_settings` reads `trellis_python=env.get("DREAM_3D_PYTHON", "").strip()`.

`.env.example` documents `DREAM_3D_PYTHON` (commented, with the trellis-silicon
venv path as the example). `config.toml` is **not** touched in v1: pipeline type
(512), texture size (1024) and sampler steps (pipeline default) are constants in
the spec builder (§7.3), not knobs. Promote to a `[model3d]` config table only if
a real use case demands it.

## 6. The worker — `dream/trellis_worker.py`

A new worker script, mirroring `mflux_reference_worker.py` in structure and
safety rails. It runs under `DREAM_3D_PYTHON`, reads one spec JSON from
argv[1], writes JSON lines to stdout, exits 0/non-zero, and never imports the
`dream` package.

### 6.1 Spec fields (what the engine writes, §7.3)

```
input_image_path   the resolved source image (absolute path)
output_path        the final GLB path (drafts/<job_id>.glb)
seed               integer
steps              sampler steps override (null in v1 → pipeline JSON default)
pipeline_type      "512" (constant in v1)
texture            bool
texture_size       1024 (constant in v1)
simulate           test-only hint (ignored by the real worker)
```

### 6.2 Structure

```
main():
  parse argv[1] spec
  signal.signal(SIGTERM/SIGINT, _handle_term)   # sets module-global _cancelled
  emit log "trellis-silicon worker starting"
  from trellis_silicon.core import load_pipeline, generate_glb, WatchdogEmptyMeshError
  from trellis_silicon.image_input import open_image
  emit log "loading pipeline"
  pipeline = load_pipeline(pipeline_type, resident=False)
  image = open_image(input_image_path)
  emit log "generating and baking"            # the single blocking call
  result = generate_glb(pipeline, image, seed=..., pipeline_type=...,
                        texture_size=..., no_texture=not texture,
                        output_base=<output_path stem + ".partial">,
                        steps=steps, color_match=None)
  if _cancelled: emit error "cancelled"; return 1   # do not publish a cancelled asset
  os.replace(<partial>.glb, output_path)            # atomic publish
  peak_gb = resource.getrusage(RUSAGE_SELF).ru_maxrss / 1e9
  emit done {path: output_path, peak_memory_gb: peak_gb,
             extra: {vertices, triangles, backend, gen_time, bake_time}}
  return 0
```

Safety rails carried over from the reference worker:

- **Atomic publish.** `generate_glb` writes `<output_base>.glb`; set
  `output_base` to `<job_id>.partial` so the file lands as `<job_id>.partial.glb`,
  then `os.replace` to the final `<job_id>.glb`. The final name appears only when
  the file is complete (same rule as the reference worker's `.partial.png`).
- **No prompt in the output.** TRELLIS is image-to-3D; `generate_glb` takes no
  text prompt, so there is no prompt to embed. The GLB carries geometry and
  texture only. (The reference worker's "never embed the prompt" rail is
  satisfied by construction.)
- **Watchdog errors surface cleanly.** `WatchdogEmptyMeshError` (the macOS GPU
  watchdog killing a long Metal kernel) is caught and emitted as an `error` line
  with its help message, not a traceback.
- **Cancel between phases.** `_cancelled` is checked after `load_pipeline` and
  after `generate_glb`. It cannot interrupt the blocking `generate_glb` call
  (a Metal kernel is not interruptible from Python), so a mid-generation cancel
  is only noticed when that call returns — and the worker then refuses to publish
  the asset. See §6.4.

### 6.3 Progress

`generate_glb` is one blocking call with no per-step callback, so v1 emits
**phase `log` events** ("loading pipeline", "generating and baking") and **no
per-step `progress` events**. The job therefore shows elapsed time (via
`started_at`) but no step count or ETA — exactly like an upscale job, which
`models.py` already describes as "no steps, so this is its progress." If §3.4
finds a clean per-step hook, add `progress` events then; v1 does not wait on it.

### 6.4 Cancel

Because cancel cannot interrupt `generate_glb`, the 3D worker is wired with
`kill_after` in `cmd_serve` (§7.6), like the upscaler ("it has no step at which
it could notice a cancel"). A cancel sends SIGTERM; the worker sets `_cancelled`
and finishes the current phase; if it is still inside `generate_glb` when
`kill_after` elapses, `WorkerLauncher` SIGKILLs it. Set `kill_after=15.0` (long
enough for a phase boundary, short enough that a cancel does not hang). This is
a known limitation (§10), not a bug to fix in v1.

### 6.5 Testing the worker

The real worker needs the trellis venv, so it is exercised end-to-end by the C0
spike and the C7 acceptance, mirroring how the MFlux workers are handled. Engine
and memory tests inject the in-process `FakeWorker` as the 3D worker (§9), which
needs no change — it writes a placeholder file to whatever `output_path` the spec
carries (`.glb` included). Optionally, a lightweight protocol test can run
`trellis_worker.py` against a stub `trellis_silicon` package on `sys.path` to
check spec parsing, the JSON-line sequence, the atomic rename and the cancel
path; include it only if it stays small.

## 7. Engine — `dream/engine.py`

### 7.1 Constructor and worker scripts

- `DreamEngine.__init__` gains a `model3d_worker=None` parameter (mirroring
  `reference_worker`), stored as `self.model3d_worker`.
- `WORKER_SCRIPTS` (engine.py:76) gains `"trellis_worker"` so crash recovery
  recognises an orphaned 3D worker by its command line.

### 7.2 `model3d()` — the submit method

A new public method, built directly like `reference()` (not via `_create_job`,
which resolves a Dream mode and requires prompt/description/edit text):

```
def model3d(self, *, image_path="", from_job="", description="",
            texture=True, seed=None, simulate="") -> Job:
```

Validation, in order:

1. **Exactly one input.** Count how many of `image_path`, `from_job`,
   `description` are non-empty. Zero → `DreamError("a 3D job needs an image
   path, a source job, or a description")`. More than one →
   `DreamError("a 3D job takes exactly one input: --image, --from-job or
   --description")`.
2. **Engine configured.** If `self.settings.trellis_python` is empty →
   `DreamError("3D generation is not configured; set DREAM_3D_PYTHON in .env")`.
3. **Seed bounds.** Same `0 <= seed < 2**63` check as `reference()`. Random seed
   if None.
4. **Input-specific:**
   - `image_path`: must be an existing file (`Path(image_path).is_file()`), else
     `DreamError`. No content-rule text check is needed (there is no text); the
     job carries `content_checked=True` trivially.
   - `from_job`: look up the source. It must exist, be `DONE`, and have a `path`
     that is an existing file, else `DreamError`. The new 3D job sets
     `source_job_id=from_job` and `content_checked=True` ("its source passed the
     rule", exactly like `upscale()`).
   - `description`: this is the description-first pipeline. Create an **IMAGE**
     job (a normal description job) carrying `followup_model3d=True` and
     `texture=texture`, and return it. It goes through the whole existing
     description path — prompt writer, one-round question round, content rule,
     MFlux worker. The MODEL3D job is created only when that image reaches DONE
     (§7.4). The returned job is the image job, so the caller sees the image job
     id first.

For `image_path` and `from_job`, build the MODEL3D job directly:

```
job = Job(id=uuid4().hex, created_at=now, updated_at=now,
          state=QUEUED, mode="model3d", kind=JobKind.MODEL3D,
          seed=seed, texture=texture, asset_format="glb",
          input_image_path=<image_path or "">,
          source_job_id=<from_job or "">,
          content_checked=True, simulate=simulate)
```

`mode="model3d"` is a label only. Verified: `settings.mode()` is never called
with a job's own `mode` string (only with `None` or an explicit argument inside
`_create_job`), and `_needs_model` is False for MODEL3D, so no code path resolves
it. The content rule is checked here for `description`-free modes by virtue of
there being no text; for `image_path`/`from_job` there is nothing to judge, which
is the documented text-only policy (§2, §10).

Return via `self._enqueue(job)`.

### 7.3 `_build_model3d_spec(job) -> tuple[dict, str]`

Mirror `_build_upscale_spec` / `_build_reference_spec`. Resolve the source image
**now, not at submit** (saving the source moves its file):

```
if job.input_image_path:
    src = job.input_image_path
    if not Path(src).is_file(): return {}, f"the image {src} is gone"
else:
    src_job = self.store.get(job.source_job_id)
    if src_job is None or not src_job.path or not Path(src_job.path).is_file():
        return {}, f"the image of job {job.source_job_id} is gone"
    src = src_job.path
return {
    "input_image_path": src,
    "output_path": str(self.drafts_dir / f"{job.id}.glb"),
    "seed": job.seed,
    "steps": None,                 # pipeline JSON default (usually 12)
    "pipeline_type": "512",        # constant in v1 (§5)
    "texture": job.texture,
    "texture_size": 1024,          # constant in v1
    "simulate": job.simulate,
}, ""
```

Note the output extension is `.glb`, not `.png`. Everything downstream (save,
move, draft cleanup, hook) is path-based and needs no change.

### 7.4 Description-first: the follow-up

In `_process_job`'s completion path (engine.py:1420-1435), after the job is
persisted DONE and the hook has run, add:

```
if (current.state is JobState.DONE and current.followup_model3d
        and current.kind is JobKind.IMAGE):
    self._create_model3d_followup(current)
```

`_create_model3d_followup(image_job)`:

```
now = time.time()
job3d = Job(id=uuid4().hex, created_at=now, updated_at=now,
            state=QUEUED, mode="model3d", kind=JobKind.MODEL3D,
            seed=_random_seed(), texture=image_job.texture,
            asset_format="glb", source_job_id=image_job.id,
            content_checked=True)   # the source image passed the rule
self.store.insert(job3d)
with self._lock:
    self._queue.append(job3d.id)
    self._lock.notify()
```

The new 3D job's source is already DONE, so it is immediately eligible — the run
loop's next `_next_job()` picks it up in the **same run** (one unload/restore for
the whole description → image → 3D pipeline). If the image job fails or is
cancelled, no 3D job is ever created (correct: no source image, no asset).

### 7.5 Why not create the 3D job up front (the rejected alternative)

The other way to do description-first is to queue the MODEL3D job immediately
with `source_job_id` set and have the run loop defer it until the source is DONE.
That was rejected because the run loop is sequential (`_run_once` →
`_process_job` → `_next_job`): a deferred job that is re-queued and re-popped
while its source is still generating spins, and deferring across a run boundary
re-runs `_begin_run`/`_end_run` (a full unload/restore) on every pass. The
follow-up flag creates the 3D job only when its source is DONE, so it is never
queued early, no dependency logic is needed in `_next_job`, and there is no
spin. The one cost is a tiny crash window between the image reaching DONE and the
3D job being created; the image is saved in that window, so the loss is at most
the (auto-created) 3D job. Accepted for v1 (§10).

### 7.6 Dispatch in `_process_job`

Add a branch to the `if job.kind is ...` chain (engine.py:1355-1368), before the
`else`:

```
elif job.kind is JobKind.MODEL3D:
    worker = self.model3d_worker
    spec, problem = self._build_model3d_spec(job)
    if problem:
        self._fail_job(job.id, problem)
        return
```

The existing `if worker is None` guard (engine.py:1397) then fails the job with
"no image worker configured"; special-case the message to "no 3D worker
configured" for clarity (optional).

`_needs_model(job)` (engine.py:748) returns False for MODEL3D — add a branch
next to the UPSCALE/REFERENCE ones. A 3D job loads no prompt model.

### 7.7 `cmd_serve` wiring (`dream/cli.py`)

In `cmd_serve` (cli.py:180-216), build the 3D worker only when configured:

```
model3d_worker = None
if settings.trellis_python:
    model3d_worker = WorkerLauncher(
        settings.trellis_python,
        worker_script=Path(__file__).parent / "trellis_worker.py",
        kill_after=15.0,  # cancel cannot interrupt generate_glb (§6.4)
    )
```

and pass `model3d_worker=model3d_worker` to `DreamEngine(...)`. When it is None,
3D jobs fail at dispatch with a clear error (§7.6); submission is already refused
earlier (§7.2 step 2).

## 8. HTTP API — `dream/api.py`

- New request model:

```
class Model3dRequest(BaseModel):
    image_path: str = ""
    from_job: str = ""
    description: str = ""
    texture: bool = True
    seed: int | None = None
```

- `_job_to_dict` gains `"input_image_path"`, `"asset_format"`, `"texture"`,
  `"followup_model3d"` (never the token or key).
- New endpoint, mirroring `/reference`:

```
@app.post("/model3d", status_code=202, dependencies=auth)
def submit_model3d(req: Model3dRequest) -> dict:
    try:
        job = engine.model3d(image_path=req.image_path, from_job=req.from_job,
                             description=req.description, texture=req.texture,
                             seed=req.seed)
    except (DreamError, SettingsError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"job_id": job.id, "state": job.state.value}
```

For description-first, `job` is the **image** job (the 3D job follows when the
image is done); the endpoint returns its id. The response shape is unchanged
(`{job_id, state}`), so clients learn about the two-stage pipeline from the tool
/ command description, not a new field.

## 9. CLI — `dream/cli.py`

- `ApiClient.model3d(**fields)` → `POST /model3d` (`json=fields`).
- New subcommand `dream model3d`:
  - `--image PATH`, `--from-job ID`, `--description TEXT` (exactly one required;
    argparse `add_mutually_exclusive_group(required=True)`).
  - `--no-texture` (store_true → `texture=False`).
  - `--seed N` (optional).
  - `cmd_model3d` builds the fields, POSTs, prints the job id. For
    `--description`, print a note that an image job is created first and the 3D
    job follows when the image is done.
- `watch`, `save`, `list`, `cancel`, `answer` all work unchanged: they are
  path/state-based, and a 3D job's path is a `.glb`. `list` shows
  `kind=model3d`.
- Register `"model3d": cmd_model3d` in the dispatch table (cli.py:523).

## 10. MCP — `dream/mcp_server.py`

- New tool `generate_3d_model(image_path="", from_job="", description="",
  texture=True)` → `client.model3d(...)`, wrapped in `_call`. Reject the
  "no input" and "more than one input" cases client-side with a structured error
  (mirroring `generate_from_reference`'s empty-list guard).
- Description: explain the three modes and that `description` creates an image
  job first, with the 3D asset following when the image is done. Return the job
  id at once and end the turn (the established "return the job id, end your
  turn" pattern).
- Update the server `instructions` string to mention 3D asset generation.

## 11. Tests

All against the fake oMLX and the in-process `FakeWorker`. `conftest.build_settings`
gains a `trellis_python: str = ""` kwarg so tests can toggle configuration.

- **test_storage.py**: the four new columns round-trip (a MODEL3D job survives
  save/load; `texture` defaults True; `followup_model3d` round-trips); a legacy
  database (table without the new columns) gains them on open with `texture`
  defaulting to 1.
- **test_settings.py**: `trellis_python` defaults to `""`; `DREAM_3D_PYTHON` is
  read from the environment / `.env`.
- **test_engine.py / test_memory.py** (the core):
  - `model3d(image_path=...)` creates a MODEL3D job, enqueues it, and the memory
    test proves the LLM is unloaded before the worker and restored after (the
    FakeWorker injected as `model3d_worker`).
  - `model3d(from_job=...)` requires a DONE source with a file; a missing/failed
    source raises; a valid one sets `source_job_id` and `content_checked`.
  - `model3d(description=...)` creates an IMAGE job with `followup_model3d`;
    when that image reaches DONE (FakeWorker success), a MODEL3D job is created
    and queued in the same run; if the image fails, no 3D job appears.
  - zero inputs / two inputs / unconfigured (`trellis_python=""`) all raise
    `DreamError`.
  - `_build_model3d_spec` resolves the source at run time; a source file removed
    between submit and run fails the job with "is gone".
  - content rule: an `image_path` job (no text) is never refused; a
    `description` job is judged through the image job's normal path.
  - restart: a `queued` MODEL3D job is recovered and re-queued.
- **test_api.py**: `POST /model3d` → 202 with `{job_id, state}`; 400 on a bad
  input; the job dict carries the new fields.
- **test_cli.py**: `dream model3d` with each of the three inputs, the mutually-
  exclusive rejection, `--no-texture`, and `ApiClient.model3d` posting the right
  body.
- **test_mcp_server.py**: `generate_3d_model` calls the API and returns the job;
  the no-input / multi-input errors are structured.
- **test_worker.py** (optional, only if small): run `trellis_worker.py` against a
  stub `trellis_silicon` to check the spec parse, the JSON-line sequence, the
  atomic rename and the cancel path. The real worker is covered by the C0 spike
  and C7 acceptance.

## 12. Checkpoints (commit at each)

Branch: `feat/3d-asset-implementation` (already cut from `feat/reference-image`,
which the 3D work builds on; the study is committed there as f9adcd4).

Each checkpoint: `uv run pytest` green before `git commit`. Never push.

- **C0** — the spike (§3). Lorenzo gets the model onto the machine; Hermes
  installs, measures and writes `spike-report.md` with a GO/NO-GO verdict. No
  Dream code yet. **Gate: do not start C1 without a GO.**
- **C1** — foundation: `JobKind.MODEL3D`, the four `Job` fields, storage columns
  + migration + decode, `Settings.trellis_python` + `DREAM_3D_PYTHON` parsing,
  `.env.example`. Tests: storage + settings. Commit.
- **C2** — worker: `dream/trellis_worker.py` (§6) and the `WorkerLauncher`
  wiring in `cmd_serve` (§7.7). Tests: settings + (optional) worker protocol.
  Commit.
- **C3** — engine: `model3d()`, `_build_model3d_spec`, dispatch, `_needs_model`,
  the description-first follow-up, `WORKER_SCRIPTS`. Tests: the core, including
  the memory invariants. Commit.
- **C4** — API: `POST /model3d`, `Model3dRequest`, `_job_to_dict` fields. Tests.
  Commit.
- **C5** — CLI: `ApiClient.model3d`, `dream model3d` (+ mutual exclusion,
  `--no-texture`), dispatch table. Tests. Commit.
- **C6** — MCP: `generate_3d_model` tool, updated descriptions/instructions.
  Tests. Commit.
- **C7** — docs and acceptance: README "3D assets" section (command, API row,
  MCP tool), `docs/PLAN.md` status, extend `scripts/acceptance.sh` (or a sibling
  script) for one real 3D job. Full suite green in the working tree and a fresh
  clone (`uv sync` + tests + CLI/MCP entry points); the secret/personal-info scan
  from docs/PLAN.md step 11 is clean. Commit.

## 13. Known limits / decisions

- **The input image is never judged.** The content rule checks text only
  (description, prompt, edit fields). An `image_path` input carries no text, so
  nothing is checked; a `from_job` input inherited its source's check. This is
  the locked text-only policy, consistent with reference jobs, and it is
  documented rather than hidden. Loading a vision model to judge the image was
  rejected: it costs memory and breaks the "no prompt model for this job kind"
  invariant.
- **Cancel is phase-granular, not step-granular.** `generate_glb` is one blocking
  Metal call; a cancel during generation is noticed when it returns and is
  force-killed after `kill_after` (15 s). A mid-generation cancel therefore takes
  up to ~15 s and discards the in-flight asset. Accepted for v1; a per-step hook
  (§3.4) would fix it later.
- **No per-step progress or ETA.** The 3D job shows elapsed time, like an
  upscale. Acceptable for a ~2.4 min job.
- **Description-first has a tiny crash window** between the image reaching DONE
  and the 3D job being created (§7.5). The image is saved in that window; the
  worst loss is the auto-created 3D job. Accepted.
- **v1 parameters are constants.** Pipeline 512, texture size 1024, sampler steps
  = pipeline default. The `1024`/`1024_cascade` pipelines peak at 20.9–23.5 GB
  and are too tight for a fanless 32 GB machine; they stay out of v1. Texture
  size, pipeline type and steps promote to a `[model3d]` config table only if a
  real use case demands them.
- **One engine.** Only `trellis-silicon` is wired. The `WorkerLauncher` seam
  allows a second engine (e.g. the Hunyuan3D MLX fork) later as another worker
  selected per job or config; the study keeps that door open.
- **GLB has no native macOS Quick Look.** v1 preview is `dream save` + `open`
  with the default app. If the port's headless `tools/render_preview.py` works on
  this Mac, the worker can also emit a preview PNG so `watch`/MCP keep working
  image-style; that is a spike finding, not a v1 requirement. USDZ export (native
  Quick Look + AR) is a later option.
- **The real run is operator-driven.** As with everything else, the genuine
  TRELLIS generation is verified by the operator at the end (C0 spike, C7
  acceptance), never by the test suite.

## 14. Sources

- `3d-feasibility-study.md` (repo root) — engine rationale, measured numbers,
  rejected candidates.
- trellis-silicon (MIT, measured on M5/32GB):
  https://github.com/sanchez-kim/trellis-silicon — `core.py`
  (`load_pipeline`, `generate_glb`, `WatchdogEmptyMeshError`), `cli.py` (the
  option set), README (install, Metal Toolchain, gated DINOv3, memory table).
- TRELLIS.2 (MIT): https://github.com/microsoft/TRELLIS.2
- Dream's extension template: commits f016ba3..d275153 (reference feature),
  `questions-feature-plan.md` (house plan style), `docs/PLAN.md` §7 (worker
  protocol), `dream/worker.py` (the seam), `dream/engine.py` (`reference()`,
  `_build_reference_spec`, `_process_job`, `_run_once`).