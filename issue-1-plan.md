# Issue #1 — Fix Plan

Source: GitHub issue #1, "Second code review: lifecycle, cancel and memory
hand-off bugs" (https://github.com/LolloB2007/dream/issues/1), filed against
commit `6dc23cd`.

Scope of this document: a plan to fix **every** problem reported in the issue.
The issue splits the findings into two parts. Per the issue's own instruction
("Do Part 1 first, in order. Part 2 can wait until after the first real run"),
**Part 1 (items 1–5) is planned in full detail below and is the work to do
now.** Part 2 (items 6–14) is covered item-by-item as a deferred phase so no
reported problem is left unaddressed, but it is not scheduled until after the
first real run.

Baseline confirmed locally: `uv run pytest` → **115 passed** (matches the
issue's "All 115 existing tests pass"). Working tree clean on `main`.

---

## Progress

Tick an entry only after its commit lands **and** the full suite is green.

- [x] Item 1: chat model never in memory during an image
- [x] Item 2: clean shutdown during an image
- [x] Item 3: queue survives a restart
- [x] Item 4: cancel always sticks
- [x] Item 5: refusals and empty replies fail the job
- [x] Final check: full suite, and every "Expected" in Part 1 proven by a test

(Part 2 is now being implemented — see the "Part 2 progress" checklist in its
section below.)

---

## Ground rules (from the issue's "How to work on this", as amended)

- For each item, **write a failing test first, then fix it**.
- Use **only the fakes** (`tests/fake_omlx.py`, `tests/fake_worker.py`, and
  fake worker scripts). Never load, unload or call a real oMLX server, and
  never start a real image.
- **One commit per item.** Tick the matching entry in the Progress list above
  when the commit lands. **Do not edit the GitHub issue.**
- Do **Part 1 first, in order** (items 1 → 2 → 3 → 4 → 5).
- Keep the existing 115 tests passing throughout (the issue's "Already good"
  section: worker pid recording, progress/ETA to the API, end-of-job hook,
  safe token comparison).
- **Commit this plan itself first, on the feature branch. Commit locally only:
  do not push, and do not edit the GitHub issue.**

Branch: create a feature branch off `main` (e.g. `issue-1-part1`), commit this
plan there first, then land one commit per item. We are currently on `main`.

Shared test helpers already available (reuse, do not reinvent):
`tests/conftest.py::build_settings`, `tests/test_memory.py::wait_for` /
`wait_for_state` / `wait_for_run_done`, the `fake` / `client` / `worker`
fixtures, and `tests/fake_worker.py::FakeWorker` (`simulate` = `""`/`"success"`,
`"fail"`, `"hang"`, `"progress"`). `engine.submit(..., simulate="hang")` is the
existing way to make a job block until cancelled.

---

## Part 1 — normal use (do now, in order)

### Item 1 — The chat model can stay loaded during an image

**Reported:** `recorded` is read before the prompt is written. The real oMLX
loads the chat model on the first chat request, but only the models in
`recorded` are unloaded, so the image starts with the chat model still in
memory. Also, if `_write_prompt_midrun` fails after it reloaded the model, it
returns without unloading it, leaking the model into the next job.
**Expected:** no model Dream caused to load is in memory while an image is
made; at the end, exactly the models loaded before the run are loaded again.

**Root cause (verified):**

- `dream/engine.py:370` `_begin_run` reads `recorded = self.omlx.loaded_model_ids()`
  (`engine.py:378`), then calls `self._write_prompts(first_job_id)`
  (`engine.py:388`). The chat request in `_write_prompts` makes the real oMLX
  auto-load a model, but that model is not in `recorded`, so the unload loop
  (`engine.py:395-401`) and `_confirm_unloaded` (`engine.py:403`) never touch it.
- `settings.omlx_model` can be **empty**, in which case oMLX loads its
  **default** model on chat. The chat model therefore cannot be identified by
  name alone — the fix must re-read the loaded set, not look for `omlx_model`.
- `dream/engine.py:442` `_write_prompt_midrun` sets `reloaded = True` after
  `self.omlx.load(model_id)` (`engine.py:461-463`), but every early
  `return False` after that point skips the re-unload: `engine.py:471-472`
  (became terminal during the write), `engine.py:473-475` (write raised),
  `engine.py:480-482` (quiescence timeout), `engine.py:490-492` (unload not
  confirmed). The reloaded model stays in memory.
- Test gap: `tests/fake_omlx.py` chat handler (`fake_omlx.py:113-121`) does
  **not** load a model on a chat request, so the bug is invisible to the suite.
  The real server does load on first chat — the issue's test note.

**Step 1 — teach the fake (prerequisite, same commit):** in
`tests/fake_omlx.py`, on `/v1/chat/completions`, add the request's `model`
field to `fake.loaded`; when the request carries no model (empty
`DREAM_OMLX_MODEL`), load a configurable `default_chat_model` instead,
mirroring the real server loading its default model. Existing tests are
unaffected: the memory tests submit finished prompts (never chat), and the
prompt-writer tests carry `model="test-model"` but never assert on loaded
state. Run the full suite after this change to confirm.

**Step 2 — failing tests (write first):**

- **Chat/default model loaded on chat stays out of the image.** Build an
  engine with a `FakeWorker`, start with `fake.set_loaded([])` (nothing loaded
  before the run), and submit a **description** job so the prompt is written
  via chat. Cover both a named `omlx_model` (e.g. `"chat-model"`) and an empty
  `omlx_model` with `fake.default_chat_model="default-model"`. While the image
  generates (use a `simulate="hang"` second job, or assert at the moment the
  worker runs), assert the loaded chat/default model is **not** in
  `fake.loaded_snapshot()`; after the run, assert it is not restored
  (`fake.loaded_snapshot() == []`, the pre-run set). Before the fix this fails:
  the model is left loaded.
- **Status error after the prompt is written.** Make the post-prompt re-read of
  loaded models raise `OmlxError`; assert the run fails the job and does not
  proceed to the image.
- **Mid-run quiescence timeout, then another job.** A mid-run job whose quiet
  window never arrives must fail **without** an unload and **without** an
  image, and the next queued job must still run.

**Step 3 — fix:**

- `_begin_run`: after the quiet window, **re-read the loaded models and unload
  all of them** — not just `recorded`, and not keyed on `settings.omlx_model`
  (which may be empty). If that status call raises `OmlxError`, **fail the
  run**: unknown is not the same as unloaded. Confirm the set is gone, and keep
  returning `recorded` so `_end_run` restores exactly the pre-run models.
- **Invariant, applied before every image:** no model may be loaded while an
  image is made. If one is, wait for a quiet window, unload it and confirm; if
  any of that fails, fail the job. **Never unload after a quiescence timeout**
  — a request is still active and would be cut off; fail the job instead. (This
  replaces any "best-effort unload" idea.)
- `_write_prompt_midrun`: the model it reloaded must be cleaned up through the
  same wait-quiet-window → unload → confirm sequence on **every** path once
  `reloaded` is True (success, write raised, became-terminal); on a
  quiet-window timeout, fail the job rather than unload.
- **Exception (keep):** a model someone else reloads **while an image is
  already being made** is left alone — the existing brief step 8 rule in
  `_end_run` (never unload it a second time, never load it twice at restore).

**Commit:** `fix(engine): unload every model loaded at image start; fail on unknown status`

---

### Item 2 — Stopping the service during an image leaves the worker running

**Reported:** on `dream stop` (SIGTERM) or Ctrl-C while an image is being
made, `engine.stop()` is never called. The service exits, the image worker
keeps running, and the chat model stays unloaded until Dream is started again.
**Expected:** on shutdown the worker is stopped, the recorded models are loaded
again, and only then does the process exit. `dream stop` waits for that before
it reports success. **Watch out (issue):** uvicorn re-raises the signal after
its own shutdown, so code after `uvicorn.run()` may never run — the app's
lifespan shutdown is the safer place.

**Root cause (verified):**

- `dream/cli.py:119` `cmd_serve` ends with `uvicorn.run(app, ...)`
  (`cli.py:139`) and never calls `engine.stop()`.
- `dream/api.py:59` `create_app` builds a plain `FastAPI(...)` with **no
  lifespan/startup-shutdown hooks**, so nothing runs `engine.stop()` on
  shutdown.
- `dream/cli.py:190` `cmd_stop` sends SIGTERM (`cli.py:201`), immediately
  prints "stopped" (`cli.py:202`) and unlinks the pid file (`cli.py:205`)
  without waiting for the process to actually exit.
- `engine.stop(timeout=30.0)` (`engine.py:138`) joins the engine thread for a
  flat 30s. The worker notices a cancel only **between steps**
  (`mflux_worker.py:119-122`), a final-mode step runs ~20s on the target
  hardware, and the chat model must load again afterwards — so the wait can run
  out, the process exits, and the bug is back.
- `_wait_for_quiescence` returns False when the stop event is set
  (`engine.py:530-531`), and `_run_once` then fails the first job and **every
  queued job** (`engine.py:346-353`). On a stop, queued jobs must stay queued
  so item 3 can pick them up.
- The real worker answers SIGTERM with an `error: cancelled` event
  (`mflux_worker.py:222-224`, exit 130), and `WorkerLauncher.run` checks
  `result.error` (`worker.py:253`) **before** `self._cancel.is_set()`
  (`worker.py:255`), so a stopped job ends `failed`, not `cancelled`.
  `FakeWorker` returns `cancelled=True` directly and hides this.
- Supporting issue: `dream/engine.py:355-364` `_run_once` keeps popping the
  next queued job via `_next_job` (`engine.py:319`, which does not check the
  stop event), so even once `stop()` is wired up the run would keep draining
  the queue after a stop was requested — shutdown would not be prompt.

**Step 1 — failing tests (write first):**

- **Lifespan wiring (TestClient).** Build an engine (memory on, `omlx_model`
  set), `fake.set_loaded(["chat-model"])`, start it, and submit a
  `simulate="hang"` job; wait until it is `generating`. Wrap the app in
  `fastapi.testclient.TestClient` and exit the context (this runs the ASGI
  lifespan shutdown). Before the fix nothing calls `engine.stop()`, so the
  worker keeps hanging and models are not restored — assert after context exit
  that the job reaches `cancelled`, `fake.loaded_snapshot() == ["chat-model"]`
  (restored), and `state.json` is cleared. This fails before the fix.
- **A stopped job is cancelled, not failed.** Write a small worker script that
  traps SIGTERM and emits `{"type": "error", "message": "cancelled"}` (exit
  130), mirroring `mflux_worker.py`; run it through the real `WorkerLauncher`;
  cancel it mid-run and assert `result.cancelled` is True and `result.error` is
  empty. Before the fix the result is an error, so the job would be `failed`.
- **Real signal handling (subprocess).** Start `python -m dream serve` as a
  subprocess pointed at `FakeOmlx` and a fake worker script, submit a job, send
  SIGTERM while the image runs, and assert the worker process is gone, the
  recorded models are loaded again, and the serve process has exited. *Note:
  this needs a way to point `cmd_serve` at a fake worker script —
  `WorkerLauncher` accepts a `worker_script` arg (`worker.py:193`) but
  `cmd_serve` never passes one and there is no env hook today, so this test
  needs that small test-support addition (e.g. a `DREAM_WORKER_SCRIPT` env var
  read by `cmd_serve`).*
- **`cmd_stop` waits.** Spawn a short-lived subprocess that delays its exit
  after SIGTERM (a small `python -c` that traps SIGTERM and sleeps ~1s), write
  its pid to `dream.pid`, run `cmd_stop`, and assert it does not report success
  / remove the pid file until the process is actually gone. (If the
  delayed-exit subprocess proves fiddly, a controlled variant that monkeypatches
  `_process_alive` to flip after N polls is an acceptable alternative — note the
  choice in the commit.)

**Step 2 — fix:**

- `dream/api.py`: give `create_app` a lifespan (FastAPI `lifespan` async
  context manager, or `@app.on_event("shutdown")`) that calls `engine.stop()`
  on shutdown. This runs on SIGTERM/Ctrl-C regardless of uvicorn re-raising the
  signal, and completes before the process exits.
- `dream/engine.py` `stop()`: give the worker a **bounded** time to stop after
  the cancel signal, then **force-kill it (SIGKILL)** if it is still running,
  and only then restore the recorded models. `stop()` must **report whether it
  finished** (return a bool / raise). The current flat 30s join is too short
  for a ~20s step plus a model reload; if the wait runs out the process exits
  and the bug returns.
- `dream/engine.py` `_run_once`: honour the stop event between jobs — on a
  stop, **leave the remaining jobs queued** (do not `_fail_queued`) so item 3
  re-queues them; still run `_end_run(recorded)` to restore the models.
- `dream/worker.py` `WorkerLauncher.run`: a worker stopped by Dream must be
  reported **cancelled**, not failed — check the cancel event before (or ahead
  of) the worker's `error` event, since the real worker signals a cancel with
  `error: cancelled`.
- `dream/cli.py` `cmd_stop`: after SIGTERM, poll `_process_alive(pid)` until
  the process is gone, waiting **longer than `stop()`'s internal timeout**; only
  then print success and unlink the pid file. If it does not exit in time,
  report failure and keep the pid file so the service is not orphaned.

**Commit:** `fix: clean shutdown during an image — stop engine, kill worker, restore models, report cancelled`

---

### Item 3 — Queued jobs are lost on restart

**Reported:** the queue exists only in memory. On restart, rows keep `queued`
or `generating` forever, nothing runs them, and `dream watch` never ends.
**Expected:** queued jobs go back in the queue in their original order. Jobs
that were in progress become `failed` with a clear message. `docs/PLAN.md`
already describes `failed` as covering "interrupted by restart"
(`docs/PLAN.md:147-148`).

**Root cause (verified):** `dream/engine.py:87` `__init__` calls
`_recover_from_crash()` (`engine.py:124`, defined `engine.py:608`) which only
handles `state.json` (models + orphan worker pid). Nothing re-queues `queued`
rows or fails in-progress rows from the SQLite store. `JobStore.list_jobs`
(`dream/storage.py:181`) returns newest-first and there is no query for
non-terminal jobs in creation order.

**Step 1 — failing tests (write first):**

- Create an engine and store, insert jobs directly (or via a first engine) in a
  known `created_at` order: two `queued` jobs and one `generating` job (also
  cover `writing_prompt` / `unloading`). Construct a **new** engine over the
  same `state_dir` (same DB). Assert: the two `queued` jobs are back in
  `engine._queue` in their original order, and the in-progress job(s) are
  `failed` with a clear "interrupted by restart" message. Before the fix the
  new engine's queue is empty and the in-progress row is untouched — test fails.
- **Join of items 2 and 3.** Stop the service with one job `generating` and two
  `queued`, then start a new engine on the same state folder and assert the two
  queued jobs run in their original order. (Depends on item 2's "queued jobs
  stay queued on stop".)

**Step 2 — fix:**

- Add a `JobStore` helper (e.g. `recoverable_jobs()`) returning non-terminal
  jobs (`state IN ('queued','writing_prompt','unloading','generating')`)
  ordered by `created_at ASC`.
- Add `DreamEngine._recover_jobs()` and call it in `__init__` after
  `_recover_from_crash()`. For each recovered job: `queued` → append its id to
  `self._queue` (preserving order); `writing_prompt` / `unloading` /
  `generating` → mark `failed` with a clear message (e.g.
  `"interrupted by restart"`), using `update_if_active` so a terminal state is
  never clobbered. This runs regardless of `memory.enabled` (the queue is
  independent of memory handling) and before the processing thread starts.

**Commit:** `fix(engine): requeue queued jobs and fail in-progress jobs on restart`

---

### Item 4 — Cancelling while the prompt is being written does not stick

**Reported:** `cancel()` returns true and the job is `cancelled` for a moment,
then the unconditional `store.update(job)` writes the old copy back; the job
ends up stuck in `unloading` and never finishes. Also, `_process_job` makes the
worker current before it calls `reset_cancel()`, so a cancel between the two is
wiped and the image is made anyway; the unconditional update to `generating`
can also overwrite a cancel *(by reading)*.
**Expected:** once `cancel()` returns true, the job stays `cancelled` and no
image is made for it.

**Root cause (verified):**

- `dream/engine.py:407` `_write_prompts` uses unconditional `store.update(job)`
  at `engine.py:428` (entering `writing_prompt`) and `engine.py:438` (back to
  `queued` after the write). A `cancel()` that lands during the blocking chat
  call sets `cancelled` via `update_if_active`, then `engine.py:438` overwrites
  it back to `queued`. `_begin_run` then sets the first job to `unloading`
  (`engine.py:390`), `_run_once` skips it (cancel flag) and discards the flag,
  so the row is stuck in `unloading` forever.
- `dream/engine.py:689` `_process_job` writes `generating` unconditionally
  (`engine.py:703`), sets `_current_job_id`/`_current_worker`
  (`engine.py:705-707`), then calls `self.worker.reset_cancel()`
  (`engine.py:729`). A cancel that lands after the worker is made current but
  before `reset_cancel()` has its cancel event cleared, so the image runs
  anyway.
- The conditional primitive already exists: `JobStore.update_if_active`
  (`dream/storage.py:133`).

**Step 1 — failing tests (write first):**

- **Cancel during `writing_prompt` (deterministic).** Pass the engine a prompt
  writer whose `write()` blocks on a `threading.Event` (the engine takes
  `prompt_writer` as a constructor arg, so a small stub works — no real oMLX
  needed). Submit a description job, wait until `write()` is entered, call
  `engine.cancel(job.id)` (assert it returns True), then release the event.
  Assert the job ends `cancelled` (never `unloading`, never `done`) and
  `worker.calls == []` (no image). Before the fix the unconditional update at
  `engine.py:438` overwrites the cancel — test fails.
- **The make-current / reset_cancel race is reliably testable.** Use a
  `FakeWorker` subclass whose `reset_cancel()` blocks on an event. Let
  `_process_job` reach `reset_cancel()`, call `cancel()` while it blocks, then
  release the event; assert the job ends `cancelled` and `run()` was **never**
  called. (This replaces the earlier note that the interleaving could not be
  reproduced.)
- Also extend/keep a cancel-during-`generating` case asserting the job stays
  `cancelled` and no image file is produced.

**Step 2 — fix:**

- `_write_prompts`: use `update_if_active` for both the `writing_prompt` and
  the post-write `queued` transitions; after the blocking write, re-read the
  job and skip writing the prompt back if it is already terminal (so a cancel
  during the write sticks).
- `_process_job`: use `update_if_active` for the `generating` transition and
  return without running if it does not apply (job became terminal). After
  `reset_cancel()`, re-check `job.id in self._cancel_flags` under `self._lock`;
  if set, clear `_current_job_id`/`_current_worker` and return without running
  the worker (the job is already `cancelled`). The cancel flag survives
  `reset_cancel()` (which only clears the worker's event), so this guard makes
  it impossible for a cancelled job to reach `worker.run`.

**Commit:** `fix(engine): make cancel stick during prompt writing and job setup`

---

### Item 5 — A refusal or an empty reply is used as the image prompt

**Reported:** the text "I can't write a prompt for..." is sent to the image
model as the prompt; an empty reply produces an image from an empty prompt.
Both jobs end as `done`. **Expected:** the job fails with a message that says
the model declined or returned nothing. Take care not to reject a normal prompt
that happens to contain words like "can't".

**Root cause (verified):** `dream/prompt_writer.py:80` `_chat` returns
`reply.strip()` (`prompt_writer.py:89`) with no check for an empty reply or a
refusal. The engine's existing handlers (`_write_prompts`
`engine.py:439-440`, `_write_prompt_midrun` `engine.py:473-475`) already turn
any raised exception into a `failed` job ("prompt writing failed: …"), so the
fix belongs in the writer.

**Step 1 — failing tests (write first):** using `FakeOmlx.chat_response`
(`tests/fake_omlx.py:42`):

- Empty/whitespace reply (`chat_response = "   "`): a description job must end
  `failed` with a message saying the model returned nothing, and
  `worker.calls == []`.
- Refusal reply (`chat_response = "I can't write a prompt for that."`): the job
  must end `failed` with a message saying the model declined, and
  `worker.calls == []`.
- **Curly-apostrophe refusal:** `chat_response = "I can’t write a prompt for
  that."` (U+2019) must also be detected as a refusal.
- **False-positive guard (mid-text):** a **normal** prompt that contains "can't"
  mid-text (e.g. `chat_response = "a determined dog who can't sit still, on a
  red mat"`) must end `done` and reach the worker unchanged.
- **False-positive guard (leading quoted text):** a normal prompt that
  **starts with quoted lettering**, e.g. `chat_response = "\"I can’t stop
  skiing\", a retro ski poster…"`, must end `done` and reach the worker
  unchanged. A prompt beginning with `"` must not match a refusal opener.

**Step 2 — fix:** in `_chat`, after `text = reply.strip()`:

- **Normalize curly apostrophes:** treat `’` (U+2019) as `'` before matching —
  models often emit the curly form.
- If `text` is empty → raise a clear error ("the model returned an empty
  reply").
- Else if `text` looks like a refusal → raise a clear error ("the model
  declined to write a prompt"). Use a **conservative** detector: match a small
  set of refusal openers at the **start** of the (apostrophe-normalized,
  lowercased) reply — e.g. "i can't", "i cannot", "i'm sorry", "sorry",
  "unfortunately", "as an ai", "i am unable", "i'm unable", "i'm not able to",
  "i won't" — not a substring anywhere. Keep the opener list small and the
  matching anchored; the leading-quoted-text test must pass.
- The raised error propagates through the engine's existing handlers, so the
  job fails with the writer's message. No engine change is required for the
  happy path; confirm the job error reads clearly (the engine prefixes
  "prompt writing failed: ").

**Commit:** `fix(prompt_writer): fail the job when the model declines or returns nothing`

---

## Part 2 — failures and edge cases (deferred until after the first real run)

Covered here so every reported problem is accounted for; not scheduled now.
Same workflow applies when this phase starts: failing test first, fakes only,
one commit per item.

### Part 2 progress

Tick an entry only after its commit lands **and** the full suite is green.

- [x] Item 6: one unexpected error no longer stops the queue
- [x] Item 7: models to restore are not forgotten
- [x] Item 8: worker stderr is drained and surfaced
- [x] Item 9: deleting a generating job is refused (or cancels first)
- [x] Item 10: the API validates input and protects the docs routes
- [x] Item 11: a finished prompt does not need oMLX
- [ ] Item 12: `dream start`/`stop` are robust
- [ ] Item 13: `timeout_seconds` and `max_words` are honoured
- [ ] Item 14: the `mcp` dependency floor is raised

- **Item 6 — One unexpected error stops the queue for good.** `engine.py:297`
  `_process_loop` and `worker.py:214` `run`: an exception (e.g.
  `DREAM_MFLUX_PYTHON` pointing at a missing file) ends the engine thread; the
  job stays `generating`, models stay unloaded, the API keeps accepting jobs.
  Plan: wrap each job's processing so an exception fails that job with the
  reason, restores the recorded models, and lets the next job run; keep the
  processing thread alive.

- **Item 7 — Models to restore can be forgotten.** `engine.py:495` `_end_run`
  and `engine.py:608` `_recover_from_crash`: a failed end-of-run restore keeps
  `state.json`, but the next run overwrites it with the models loaded at that
  moment; crash recovery always clears `state.json` even when oMLX was
  unreachable. Plan: remember a model that still has to be restored until it
  has actually been loaded again (merge pending-restore into the next run's
  state rather than overwriting), and do not clear `state.json` on recovery
  when oMLX could not be reached.

- **Item 8 — Worker error output is lost, and can block the worker.**
  `worker.py:214` `run`: stderr is an unread pipe (`worker.py:222`), so a crash
  shows only "worker exited with code 134", and a worker writing ~300 KB to
  stderr hangs on a full pipe. Plan: drain stderr concurrently (a thread or
  `stderr=STDOUT`-style capture) and append its last lines to the job's error.

- **Item 9 — A job deleted while it is generating keeps running.**
  `engine.py:270` `delete`: the row is removed but the worker is not told to
  stop. Plan: refuse with 409 while the job is generating, or cancel it first.

- **Item 10 — The API accepts bad input or answers 500.** `api.py`: unknown
  `mode` → 500 (`SettingsError` is not a `DreamError`; should be 400); seed
  `2**70` → 500 (should be 400/422); `width: -5` / `height: 999999` accepted
  (set sensible limits); `/docs` and `/openapi.json` answer without a token
  although docs say every endpoint needs one. Plan: map `SettingsError` to 400,
  bound seed/width/height with validation, and put the docs/openapi routes
  behind the bearer dependency (or disable them).

- **Item 11 — A finished prompt still needs oMLX.** `engine.py:380` `_begin_run`
  fails a job with "could not read loaded models" even when the job already has
  a finished prompt and oMLX is down. Plan: if nothing is listening at the oMLX
  address there is nothing to unload, so make the image; if oMLX answers with
  an error, keep failing the job (a model may still be loaded).

- **Item 12 — `dream start` problems** *(by reading)*. `cli.py:143` `cmd_start`:
  `--env-file`/`--config` are not passed to the service it starts; a service
  needing >15s is reported failed but left running without a pid file; `start`
  and `stop` trust any live process with the pid in `dream.pid` (after a reboot
  that can be an unrelated program). Plan: forward the flags, extend/verify the
  health wait, and verify the pid belongs to a Dream process before trusting it.

- **Item 13 — Settings that do nothing** *(by reading)*.
  `settings.py:43-44` `prompt_writer.timeout_seconds` and `max_words` are
  loaded but never used; `omlx.py:42` always uses a 60s timeout (possibly too
  short to load a large model). Plan: honour `timeout_seconds` (and a sane
  `max_words`) in the prompt-writer/oMLX chat path.

- **Item 14 — Dependency floor** *(by reading)*. `pyproject.toml:13` allows
  `mcp>=1.0`, but `dream/mcp_server.py:16` imports `mcp.server.mcpserver`.
  Plan: find the release that introduced `mcp.server.mcpserver` and raise the
  minimum to it.

---

## Already good (keep these passing — do not regress)

The issue notes the worker pid is now recorded and used, progress and ETA reach
the API, the end-of-job hook runs, and tokens are compared safely. The existing
tests for these are part of the 115 and must stay green after every commit.

---

## Verification

- After each item: `uv run pytest` (full suite, no `-x`) — the new tests for
  the item plus the existing 115 must pass.
- After teaching `FakeOmlx` to load on chat (item 1): run the full suite to
  confirm no regression in the memory / prompt-writer tests.
- The item 2 subprocess test and the item 3 join test are the slowest; keep
  their timeouts generous and poll rather than sleep.
- **Final check (Progress list):** full suite green, and every "Expected" in
  Part 1 proven by a test. Tick each completed item's entry in the Progress
  list — do **not** edit the GitHub issue.
- No real oMLX server is ever contacted and no real image is ever generated at
  any point — all tests run against `FakeOmlx`, `FakeWorker`, and fake worker
  scripts.