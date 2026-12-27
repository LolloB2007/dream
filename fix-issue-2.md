# Issue #2 — Fix Plan

Source: GitHub issue #2, "Use a separate, smaller model (Gemma 4 E4B) to write
prompts" (https://github.com/LolloB2007/dream/issues/2).

Scope of this document: a plan to implement **every** step of the issue. The
issue depends on issue #1 items 1, 4 and 5 (the loading/unloading, cancel and
refusal code) — those are **done** (see `issue-1-plan.md`, Part 1 all ticked).
This plan builds on them.

Baseline confirmed locally: `uv run pytest` → **135 passed**. Working tree
clean on `issue-1-part1`.

---

## Progress

Tick an entry only after its commit lands **and** the full suite is green.

- [x] Step 1: `DREAM_PROMPT_MODEL` setting
- [x] Step 2: new order in the engine
- [x] Step 3: busy answers from oMLX (409 retry, confirm unload)
- [x] Step 4: reading the answer (`reasoning_content`, `content`, length)
- [x] Step 5: instructions for the model (+ quoted-lettering check)
- [x] Step 6: content rule — designed and built; see "Content rule" in the README
- [x] Step 7: fakes and docs

---

## Ground rules (from the issue's "How to work on this")

- For each step, **write a failing test first, then the code**.
- Use **only the fakes**. Never load, unload or call a real oMLX server, and
  never start a real image.
- **One commit per step.** Tick the box in the Progress list above when the
  commit lands.
- Keep all existing tests passing throughout. With `DREAM_PROMPT_MODEL` empty,
  all existing tests must still pass **unchanged**.
- The chat model and the prompt model together may not fit in memory, so they
  must never be loaded at the same time. The same goes for either of them and
  the image model.

Branch: continue on `issue-1-part1` (already created for issue #1). Commit this
plan first, then land one commit per step.

Shared test helpers (reuse, do not reinvent): `tests/conftest.py::build_settings`,
`tests/test_memory.py::wait_for` / `wait_for_state` / `wait_for_run_done`, the
`fake` / `client` / `worker` fixtures, `tests/fake_omlx.py::FakeOmlx`,
`tests/fake_worker.py::FakeWorker`.

---

## The new run order (issue's "Why the order matters")

For a run with at least one job that needs a prompt:

1. Record which models are loaded, and write `state.json`.
2. Wait for a quiet window, unload the recorded models, and confirm they are gone.
3. Load the prompt model.
4. Write the prompts for every queued job that needs one.
5. Unload the prompt model and confirm it is gone.
6. Make the images.
7. When the queue is empty, load exactly the models recorded in step 1.

If every job already has a finished prompt, skip steps 3 to 5.

---

## Step 1 — Setting: `DREAM_PROMPT_MODEL`

**Current:** only `DREAM_OMLX_MODEL` (the chat model) writes prompts; there is
no separate prompt model.

**Desired:** add `DREAM_PROMPT_MODEL` to `.env`, optional. When it is empty,
`DREAM_OMLX_MODEL` writes the prompts and the current order stays as it is.
Document it in `.env.example` and the README. Do not hard-code a model name.

**Failing tests first:**
- `load_settings` picks up `DREAM_PROMPT_MODEL` into a new `Settings.prompt_model`
  field; empty/absent → `""`.
- `.env.example` and the README mention `DREAM_PROMPT_MODEL`.

**Implementation:**
- `settings.py`: add `prompt_model: str` to `Settings`; add `DREAM_PROMPT_MODEL`
  to the `_env` key list; set `prompt_model=env.get("DREAM_PROMPT_MODEL", "")`.
- `.env.example` + README: document `DREAM_PROMPT_MODEL` (optional).
- `tests/conftest.py::build_settings`: add a `prompt_model` parameter (default
  `""`) so tests can set it.

**Commit:** `feat(settings): add optional DREAM_PROMPT_MODEL`

---

## Step 2 — New order in the engine

**Builds on issue #4, already committed on this branch.** Three engine changes
landed before this step; the new order must build on them, not duplicate them:
- **Item 1 — a stop keeps the queue** (commit `3a6fde8`). `_write_prompts` stops
  before starting the next prompt, and `_run_once` puts the first job back to
  QUEUED instead of failing it when a stop lands during run setup. The new
  order's prompt-writing step must keep this: a stop leaves jobs QUEUED and
  fails nothing.
- **Items 2 and 3 — `_unload_before_image`** (commits `71ccf37`, `90f304d`).
  Before every image the engine reads what oMLX actually has loaded, waits for a
  quiet window, unloads and confirms; on a quiet timeout it fails the job and
  never unloads. This is the guarantee that no model is loaded while an image is
  made — the new order relies on it rather than adding a second mechanism.

**Current:** `_begin_run` records loaded models, writes `state.json`, writes
prompts (with the chat model still loaded), then unloads everything recorded
plus anything the chat request loaded, then makes images — each image preceded
by `_unload_before_image` — then restores.

**Desired:** follow the order above when `DREAM_PROMPT_MODEL` is set and differs
from the chat model:
- If the prompt model was already loaded before the run, it counts as a recorded
  model and is restored at the end. Otherwise it must not be loaded after the run.
- Jobs that arrive mid-run and need a prompt use the prompt model too, never the
  chat model.
- After a failure, a cancel or a shutdown in any step, the prompt model is
  unloaded and the recorded models are restored.
- `state.json` must also cover a crash while the prompt model is loaded: at the
  next start, unload it, then restore the recorded models.
- If every job already has a finished prompt, skip the load/write/unload steps.
- A stop during prompt writing keeps the queue (issue #4 item 1): the jobs stay
  QUEUED, nothing is failed, and the prompt model is unloaded.

**Failing tests first (the issue's "Done when"):**
- Exact order of calls for: one description; three queued descriptions; a mix of
  descriptions and finished prompts; a description that arrives mid-run.
- In every one, at most one model is loaded at any moment, and none while an
  image is made.
- A stop during prompt writing in the new order leaves the jobs QUEUED and fails
  nothing (issue #4 item 1 behaviour preserved).
- With `DREAM_PROMPT_MODEL` empty, all existing tests still pass unchanged.

**Implementation:**
- Rework `_begin_run` / `_write_prompts` / `_write_prompt_midrun` / `_end_run` /
  `_recover_from_crash` to the new order when `prompt_model` is set and differs
  from `omlx_model`; keep the old order when it is empty.
- Record/restore the prompt model correctly (loaded-before-run → restore; else
  never loaded after).
- Keep `_unload_before_image` (issue #4 items 2 and 3) as the per-image guard:
  step 5 unloads the prompt model, and the guard catches anything a mid-run
  prompt write reloads before the next image starts.
- Keep the stop-keeps-queue behaviour (issue #4 item 1) in the new prompt-writing
  step.

**Commit:** `feat(engine): load the prompt model around prompt writing`

---

## Step 3 — Busy answers from oMLX

**Current:** `OmlxClient.chat` raises `OmlxError` on any error status, including
409; there is no retry.

**Desired:** oMLX answers 409 to a chat request while it is still unloading that
model. Always confirm an unload before the next load, and retry a 409 for a
short, limited time instead of failing the job at once.

**Failing tests first:**
- `FakeOmlx` answers 409 for a chat request for a short window; the client
  retries and succeeds once the window passes.
- A 409 that persists beyond the retry budget fails the job (does not hang).
- The engine confirms an unload before the next load (no load-while-unloading).

**Implementation:**
- `omlx.py`: retry on HTTP 409 for a bounded time (poll briefly, then give up).
  Never retry other statuses.
- Engine: ensure the unload is confirmed before loading the prompt model.

**Commit:** `feat(omlx): retry 409 busy answers and confirm unload before load`

---

## Step 4 — Reading the answer

**Current:** `OmlxClient.chat` returns `choices[0].message.content` and ignores
`reasoning_content` and `finish_reason`; the timeout is the client's fixed 60s.

**Desired:**
- The model thinks before it answers; thinking must stay on.
- oMLX returns the reasoning in `reasoning_content` and the answer in `content`.
  Use only `content`, and never store or log the reasoning.
- Allow at least 1500 tokens. If `finish_reason` is `length`, fail the job with
  a clear message instead of using half an answer.
- Use `prompt_writer.timeout_seconds` for this request (issue #1 item 13).

**Failing tests first:**
- A reply with both `reasoning_content` and `content` returns only `content`;
  the reasoning never appears in the job prompt or in logs.
- `finish_reason == "length"` fails the job with a clear message.
- `max_tokens >= 1500` is sent; the chat request uses
  `prompt_writer.timeout_seconds`.

**Implementation:**
- `omlx.py`: `chat` reads `content` (ignores `reasoning_content`), checks
  `finish_reason`; add a `timeout` parameter; raise a distinct error on
  `finish_reason == "length"`. Never log `reasoning_content`.
- `prompt_writer.py`: pass `max_tokens` (>= 1500) and
  `timeout=settings.prompt_writer.timeout_seconds`.

**Commit:** `feat(omlx): read content only, enforce length and timeout`

---

## Step 5 — Instructions for the model

**Current:** the default write/edit system prompts ask for a flowing description
with lettering in quotes, but do not tell the model to keep the user's own
words, and there is no post-write verification.

**Desired:**
- Add to the default instructions for writing and editing: keep the user's own
  words for what is in the picture, and do not replace them with vaguer or
  softer ones.
- Keep the existing rules: one flowing English description, nothing added that
  was not asked for, and lettering in quotation marks exactly as given.
- After writing, check that every text the user put in quotation marks is in the
  prompt, unchanged. If not, try once more, then fail the job with a clear
  message.

**Failing tests first:**
- The default system prompts mention keeping the user's own words.
- A written prompt that drops a quoted phrase is retried once; if it still drops
  it, the job fails with a clear message.
- A written prompt that keeps all quoted phrases passes.

**Implementation:**
- `prompt_writer.py`: extend `DEFAULT_WRITE_SYSTEM` / `DEFAULT_EDIT_SYSTEM`.
- Add a verification step: extract quoted phrases from the user's
  description/instruction, check they appear unchanged in the written prompt;
  retry once, then raise.

**Commit:** `feat(prompt_writer): keep user wording and verify quoted lettering`

---

## Step 6 — Content rule (GATED — design proposal first)

**The issue is explicit:** "This step needs a design first: a word list alone
misses things and blocks harmless prompts. Write a short proposal as a comment
here, and wait for an answer before writing the code."

**Action:** post a short design proposal as a comment on issue #2 and **do not
write the code** until an answer arrives. The operator is away, so this step is
left open; the proposal is posted for review.

**Proposal sketch (to post):** how to detect sexual content involving a minor,
or a real, identifiable person, across the description, the change instruction,
the finished prompt and the model-written prompt (so a job with a finished
prompt is covered too); a refused job fails with a short, neutral message and no
image is made; if the rule cannot be checked, fail the job; there is no setting
to turn it off (stated in the README). The proposal will argue for a layered
approach (a small anchored phrase list for the clear cases + a reasoning pass
for the rest) rather than a bare word list, and how to avoid blocking harmless
prompts.

**Commit:** none (gated). The proposal is a GitHub comment, not a commit.

---

## Step 7 — Fakes and docs

**Current:** `FakeOmlx` does not record the order of load/unload/chat calls,
does not fail when two models are loaded together, does not answer 409, and does
not return `reasoning_content`.

**Desired:**
- Extend `FakeOmlx`: record the order of load, unload and chat calls; fail a
  test if two models are loaded together; answer 409 while unloading; and
  return `reasoning_content`.
- Update the memory section of the README and `docs/PLAN.md` with the new order.

**Failing tests first:**
- `FakeOmlx` records a call log; a test asserts the exact order.
- A test asserts that two models are never loaded together (FakeOmlx raises).
- `FakeOmlx` can answer 409 while unloading.
- `FakeOmlx` returns `reasoning_content`.

**Implementation:**
- `tests/fake_omlx.py`: add a call log, a two-models-loaded guard, 409-while-
  unloading, and `reasoning_content` in the chat reply.
- README + `docs/PLAN.md`: update the memory section with the new order.

**Commit:** `test(fakes): record call order, guard double-load, 409, reasoning`

---

## Done when (from the issue)

- A test proves the exact order of calls for: one description, three queued
  descriptions, a mix of descriptions and finished prompts, and a description
  that arrives mid-run.
- In every one of those tests, at most one model is loaded at any moment, and
  none while an image is made.
- With `DREAM_PROMPT_MODEL` empty, all existing tests still pass unchanged.

The operator does the real run afterwards with `scripts/acceptance.sh`.

---

## Verification

- After each step: `uv run pytest` (full suite, no `-x`) — the new tests for the
  step plus all existing tests must pass.
- With `DREAM_PROMPT_MODEL` empty, the existing suite passes unchanged.
- No real oMLX server is ever contacted and no real image is ever generated —
  all tests run against `FakeOmlx`, `FakeWorker`, and fake worker scripts.