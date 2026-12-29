# Dream — feature plan: one round of preference questions

Status: approved by Lorenzo (2026-12-28). Two decisions are locked:

- **Forced by default.** Every description job asks, unless `config.toml` sets
  `[prompt_writer] ask_questions = false`. One config line turns it off.
- **Description jobs only.** A `change`/edit job keeps its instruction as-is and
  never asks. Upscale jobs never ask.

This file is the working plan and the anchor for picking the work back up after
a context compaction. Keep the **Checkpoints** section current. Commit at every
checkpoint; each checkpoint is tested before it is committed.

---

## 1. The idea

Before the prompt model writes an image prompt from a plain-language
description, it asks the user **one round of 3–5 preference questions** (style,
mood, palette, lighting, composition, detail level — only what the description
leaves open). The user answers once. The prompt is then written from the
description **plus** the answers. One round, never a second.

The question round is just another chat call the prompt model makes while it is
already legitimately loaded for a run, so it rides the existing memory
orchestration instead of fighting it. A job that asks parks in a new
`waiting_input` state, leaves the queue, and is re-queued when the user answers.
Parked jobs hold no model in memory and block nothing.

## 2. Hard constraints (inherited from docs/PLAN.md §1)

- Never call the real oMLX; test against the fake oMLX and fake worker only.
- No secrets, names, home paths or private projects in code, tests, docs or
  commit history. Invented prompts in tests.
- No secret in logs, error messages, process arguments or API replies.
- Python 3.11+, uv. No new dependency (the feature uses `json`, `re`, and the
  existing httpx/oMLX chat path — nothing else).
- Do not push, publish or create a repository.
- The memory-orchestration invariants from issue #4 (stop → re-queue, free any
  loaded model before every image, never double-load) must keep holding.

## 3. Data model

### 3.1 New job state

`dream/models.py` — add to `JobState`:

```
WAITING_INPUT = "waiting_input"
```

It is **non-terminal** (a job can still change state: answered → queued, or
cancelled). It is **not** in `_ACTIVE_JOB_STATES` (the engine is not actively
working on it), so `delete` stays allowed and `cancel` works like on a queued
job.

### 3.2 New job fields

`dream/models.py` — add to the `Job` dataclass (needs `field` from dataclasses):

```
questions: list[str] = field(default_factory=list)   # the questions asked
answers: list[str] = field(default_factory=list)     # the user's answers
questions_asked: bool = False                        # one-round gate
```

`questions_asked` is the authoritative one-round gate: it is set the moment the
ask round completes, **whether it produced questions or failed**. `questions`
holds the content. They encode different things (asked vs. got-questions), so
there is no redundancy.

### 3.3 Storage

`dream/storage.py`:

- `_SCHEMA` and `_ADDED_COLUMNS` gain three columns (the `_ADDED_COLUMNS`
  mechanism ALTERs older databases at start, so no migration script is needed):
  - `questions TEXT NOT NULL DEFAULT ''` — a JSON array of strings.
  - `answers TEXT NOT NULL DEFAULT ''` — a JSON array of strings.
  - `questions_asked INTEGER NOT NULL DEFAULT 0`.
- `_COLUMNS` gains the three names (order: after `peak_memory_gb`).
- `_values` JSON-encodes `questions`/`answers` (the attribute is a list);
  `questions_asked` goes through the existing bool→int branch (add it to the
  `("saved", "content_checked")` tuple).
- `_row_to_job` JSON-decodes `questions`/`answers` with a `try/except
  json.JSONDecodeError` fallback to `[]` (a corrupt or legacy row must never
  crash the store), and `questions_asked=bool(...)`.

## 4. Settings and config

`dream/settings.py`:

- `PromptWriterSettings` gains:
  - `ask_questions: bool = True` (forced by default).
  - `ask_system_prompt: str | None = None` (override, mirroring
    `write_system_prompt`).
- `load_settings` reads `ask_questions` and `ask_system_prompt` from the
  `[prompt_writer]` table of `config.toml`.

`config.toml` (repo root, the committed one): add a commented
`ask_questions = true` under `[prompt_writer]` so the knob is discoverable. Do
**not** add machine-specific values.

Question count is **not** configurable: `MIN_QUESTIONS = 3`, `MAX_QUESTIONS = 5`
are module constants in `prompt_writer.py`. Lorenzo asked for "3-5 questions in
total"; keeping it a constant avoids a knob nobody needs. (If a future use case
demands it, promote to config then.)

## 5. PromptWriter — the ask round and answers-aware write

`dream/prompt_writer.py`:

### 5.1 Default ask system prompt

```
DEFAULT_ASK_SYSTEM = (
    "You are preparing to write a prompt for a text-to-image model. The user "
    "gave you a description. Before writing the prompt, ask "
    "{min_questions} to {max_questions} short questions about the user's "
    "preferences — only about things the description leaves open that would "
    "materially change the image: style or medium, mood, palette, lighting, "
    "composition, level of detail, era, or anything else that matters. Ask "
    "nothing about what the description already settles. Reply with ONLY the "
    "numbered questions, one per line, like '1. <question>'. No preamble, no "
    "explanations, no follow-up questions."
)
```

Formatted with `min_questions`/`max_questions`. Overridable via
`ask_system_prompt`.

### 5.2 `ask(description) -> list[str]`

- Reject an empty description (same guard as `write`).
- Build messages: the ask system prompt + the description as the user turn.
- Chat through the existing `_chat` (so the empty-reply and refusal checks
  apply). **Catch every exception and return `[]` on any failure** — the ask
  round is fail-open; a broken question round must never brick image generation.
- Parse the reply with `_parse_questions` (below).

### 5.3 `_parse_questions(text) -> list[str]`

- Split into non-empty lines.
- Strip a leading enumerator from each line: `1.` / `1)` / `1:` / `-` / `*` /
  `•` (regex `^\s*(\d+[\.\):]|[-*•])\s*`).
- Drop empties.
- If more than `MAX_QUESTIONS`, keep the first `MAX_QUESTIONS`.
- If fewer than `MIN_QUESTIONS`: **one retry** — re-chat with the same system
  prompt plus a corrective user turn ("That was N questions; ask between
  {min} and {max}. Reply with only the numbered questions."). Parse again.
- If still fewer than `MIN_QUESTIONS`, return `[]` (fail-open). Never raise.

### 5.4 Answers-aware `write`

Change the signature to `write(self, description, questions=None, answers=None)`.
When `answers` is non-empty, append a block to the **user** message (not the
system prompt, so the "do not add what they did not mention" constraint still
governs the description):

```
The user answered your preference questions:
1. <question>
   Answer: <answer>
...
Weave these preferences into the prompt.
```

Pair questions with answers by index; if the counts differ, pair what overlaps
and list any extra answers plainly. The existing lettering-keeping
(`_chat_keeping`) path is unchanged.

`edit` is untouched (edit jobs never ask).

## 6. Engine — where the question round lives

`dream/engine.py`. Two paths write prompts; both must run the ask round.

### 6.1 `_needs_ask(job) -> bool`

```
return (
    self.settings.prompt_writer.ask_questions
    and self.prompt_writer is not None
    and job.kind is JobKind.IMAGE
    and not job.edit_base_prompt      # edit/change jobs never ask
    and not job.prompt                # a finished prompt skips the LLM
    and bool(job.description)
    and not job.questions_asked       # one round, strictly
)
```

### 6.2 Run-start path — `_write_prompts`

For each job that `_needs_model`, **before** writing its prompt:

- If `_needs_ask(job)`: call `prompt_writer.ask(job.description)`.
  - Questions returned: set `job.questions`, `job.questions_asked = True`,
    `job.state = WAITING_INPUT`, `updated_at`; persist with
    `update_if_active`; **remove the job id from `self._queue`** (under the
    lock) so the run loop never picks it up; `continue` to the next job. Do not
    write a prompt.
  - `[]` returned (fail-open): set `job.questions_asked = True` and fall
    through to the normal prompt write.
- Otherwise: write the prompt as today.

A parked job holds no model: `_free_models` (called right after `_write_prompts`
in `_begin_run`) unloads the prompt model as usual. If the parked job was the
only job, the run ends and the recorded models are restored normally; the
questions live in SQLite, so nothing is lost across a restart.

### 6.3 Run-loop skip — `_process_job`

Add at the top:

```
if job.state is JobState.WAITING_INPUT:
    return   # parked, waiting for the user's answers
```

A parked job is non-terminal, so the loop would otherwise reach it; this early
return makes the loop move on via `_next_job()`. (Parked jobs are already out of
`self._queue`, so `_next_job` never returns them.)

### 6.4 Mid-run path — `_write_prompt_midrun`

A job submitted mid-run (after the LLM was unloaded) that needs the ask round
must reload the model, ask, park, and unload — same cost as a mid-run write.
Integrate by treating "ask" as the LLM operation in place of "write":

- After the model is loaded (the existing `reloaded` logic), if `_needs_ask(job)`:
  run `ask`. If questions: set `questions`/`questions_asked`/`WAITING_INPUT`,
  persist, then run the **same cleanup** the write path runs (quiescence →
  unload → confirm) and return `False` (the job is parked, not generated this
  run). If `[]`: set `questions_asked = True` and fall through to the write.
- The cleanup-on-every-path invariant (issue #4) must hold on the parked path
  exactly as it does on the write path: once a model was reloaded, it is freed
  before any image, on success, failure, park and stop alike. On a stop, the job
  goes back to `QUEUED` (issue #4 item 1), not failed.

This is the delicate part. `test_memory.py` and the new tests in §9 must prove
the parked mid-run path still frees the model and still re-queues on a stop.

### 6.5 `answer(job_id, answers) -> Job`

A new public engine method (thread-safe, callable from the API event loop):

```
job = self._require(job_id)
if job.state is not JobState.WAITING_INPUT:
    raise DreamError(f"job {job_id} is not waiting for answers "
                     f"(state: {job.state.value})")
job.answers = [a for a in answers]        # may be empty: the user skipped
job.state = JobState.QUEUED
job.updated_at = time.time()
if not self.store.update_if_active(job):
    raise DreamError(f"job {job_id} became terminal before it was answered")
with self._lock:
    self._queue.append(job.id)
    self._lock.notify()
return job
```

- An empty `answers` list is legal: it is the **skip** path — the job proceeds
  and the prompt is written from the description alone.
- If the job was cancelled while parked, it is terminal, `update_if_active`
  does not apply, and `answer` raises (the cancel sticks).
- Re-queueing wakes the processing thread. If a run is active the job is handled
  mid-run (§6.4, now with answers, so `_needs_ask` is false and it writes); if
  the queue was empty a fresh run starts and `_write_prompts` writes the prompt
  with the answers.

### 6.6 Answers reach the write

`_write_and_check` passes the job's questions and answers into the write:

```
prompt = self.prompt_writer.write(
    job.description, questions=job.questions, answers=job.answers
)
```

(`edit` branch unchanged.)

### 6.7 Content rule

Unchanged and sufficient. The final prompt is checked by
`content_rule.check(description, prompt, ...)` in `_write_and_check`, and the
answers flow into that prompt, so anything the answers introduce is judged. The
questions are derived from a description that already passed the rule at submit,
so they need no separate check. No new content-rule surface.

### 6.8 Restart recovery

`storage.recoverable_jobs` filters `('queued','writing_prompt','unloading',
'generating')`. `waiting_input` is **not** in that list, so a parked job is
left exactly as it is across a restart — questions and all — and is neither
re-queued nor failed. No change needed; §9 proves it.

## 7. HTTP API

`dream/api.py`:

- `_job_to_dict` gains `"questions": job.questions`, `"answers": job.answers`,
  `"questions_asked": job.questions_asked` (so MCP/CLI clients can see the
  questions and ask the user). Never includes a token or key.
- New request model `AnswerRequest(BaseModel): answers: list[str] = []`.
- New endpoint:

```
@app.post("/jobs/{job_id}/answers", dependencies=auth)
def answer_job(job_id, req: AnswerRequest) -> dict:
    try:
        job = engine.answer(job_id, req.answers)
    except JobNotFound: 404
    except DreamError:  409   # not waiting / became terminal
    return _job_to_dict(job)
```

A job that is not `waiting_input` is a **409** (it exists but is in the wrong
state), mirroring how `cancel` answers 409.

## 8. CLI and MCP

### 8.1 CLI (`dream/cli.py`)

- `ApiClient.answer(job_id, answers)` → `POST /jobs/{id}/answers`
  (`json={"answers": answers}`).
- New subcommand `dream answer <job_id> [answer ...]`:
  - With answer arguments: POST them.
  - With `--skip`: POST an empty list (proceed without answers).
  - With neither and stdin is a TTY: `GET` the job, print each question, read
    one answer per question with `input()`, POST the list.
  - With neither and stdin is not a TTY: print a usage error, return 2.
- `dream watch <job_id>`: when the job's state is `waiting_input`, print the
  questions once. If stdin is a TTY, prompt inline (read answers, POST, keep
  watching until terminal). If not a TTY, print
  `answer with: dream answer <id> (or --skip to proceed without)` and keep
  polling — the job stays parked until answered or cancelled from anywhere.
- `dream list`: the `waiting_input` state prints as-is (the state column already
  shows it); no special casing required.

### 8.2 MCP (`dream/mcp_server.py`)

- New tool `answer_job(job_id, answers: list[str])` → `client.answer(...)`,
  wrapped in `_call`. Description: "Answer the preference questions a waiting
  job asked. Pass one answer per question, in order. An empty list skips."
- `get_job` description updated to say: a description job may enter
  `waiting_input` with a `questions` list; the calling model should ask the user
  those questions and then call `answer_job`.
- `GENERATE_DESCRIPTION` gains a sentence: a description job may come back
  `waiting_input` with questions to ask the user before the image is made.
- The server `instructions` string mentions the question round briefly.

This is the path where Hermes (or any MCP model) asks Lorenzo directly in chat:
`generate_image` returns a job id, the job parks with questions, the model sees
`waiting_input` + `questions` on `get_job`, asks the user, and calls
`answer_job`.

## 9. Tests

All against the fake oMLX (`tests/fake_omlx.py`) and fake worker. The fake's
`chat_replies` queue already lets a test script the ask reply and then the write
reply; no fake change is required (add a small helper only if it earns its
keep). `conftest.build_settings` gains an `ask_questions` kwarg (default True)
so tests can toggle it.

- **test_storage.py**: `questions`/`answers`/`questions_asked` round-trip
  (lists survive a save/load; empty list → `[]`); a legacy database (table
  without the new columns) gains them on open; a corrupt JSON value decodes to
  `[]` without raising.
- **test_settings.py**: `ask_questions` defaults True; `config.toml`
  `ask_questions = false` and `ask_system_prompt` are read.
- **test_prompt_writer.py**:
  - `ask` parses numbered lines into questions; strips `1.`/`-`/`*`.
  - clamps to 5; retries once when fewer than 3, then fails open (`[]`).
  - returns `[]` on refusal, empty reply, or an oMLX error (fail-open).
  - `write` with answers includes the Q/A block; without answers is unchanged.
- **test_engine.py / test_memory.py** (the core):
  - a description job with ask on parks in `waiting_input` with questions and
    generates nothing; the prompt model is unloaded afterwards (memory test).
  - **one round**: after `answer`, the job writes from description+answers and
    never asks again (assert exactly one ask chat call).
  - `answer` with an empty list (skip) re-queues and writes from the
    description alone.
  - fail-open: a fake that returns garbage questions → the job writes the prompt
    from the description, never parks, `questions_asked` is True.
  - mid-run ask: a job submitted while an image generates parks, and the
    reloaded prompt model is freed before any later image (issue #4 invariant).
  - stop during a parked mid-run ask re-queues the job (issue #4 item 1).
  - cancel a parked job; delete a parked job (both allowed).
  - restart: a `waiting_input` job survives with its questions (not re-queued,
    not failed).
  - `ask_questions = false` → no questions, normal write (one chat call).
  - an edit/change job never asks even with ask on.
- **test_api.py**: `POST /jobs/{id}/answers` → 200 with the job dict; 404 on an
  unknown id; 409 when the job is not waiting; the job dict carries
  `questions`/`answers`.
- **test_cli.py**: `dream answer` with arguments, with `--skip`, with TTY
  prompting (monkeypatch `input`), and the non-TTY usage error; `ApiClient
  .answer` posts the right body.
- **test_mcp_server.py**: `answer_job` tool calls the API and returns the job;
  the error path is structured.

## 10. Checkpoints (commit at each)

Branch: `feat/questions-round` (cut from `main` before C0).

All checkpoints **C0–C7 complete**. Full suite 306 green in the working tree and
in a fresh clone (`uv sync` + tests + CLI/MCP entry points); the secret/personal
scan is clean — no home paths, secrets or weights in file content, commit
messages or blob sizes.

- **C0** ✓ — this plan file. Commit.
- **C1** ✓ — foundation: `JobState.WAITING_INPUT`, `Job` fields, storage columns +
  migration + decode, `PromptWriterSettings.ask_questions`/`ask_system_prompt`,
  config.toml parsing. Tests: storage + settings. Commit.
- **C2** ✓ — `PromptWriter.ask`, `_parse_questions`, answers-aware `write`.
  Tests. Commit.
- **C3** ✓ — engine: `_needs_ask`, ask round in `_write_prompts` and
  `_write_prompt_midrun`, `_process_job` skip, `answer`, answers into
  `_write_and_check`. Tests (the core, including the memory invariants). Commit.
- **C4** ✓ — API: `POST /jobs/{id}/answers`, `_job_to_dict` fields. Tests. Commit.
- **C5** ✓ — CLI: `ApiClient.answer`, `dream answer` (+`--skip`, TTY), watch
  integration. Tests. Commit.
- **C6** ✓ — MCP: `answer_job` tool, updated descriptions/instructions. Tests.
  Commit.
- **C7** ✓ — README section, full suite green, fresh-clone sanity + the
  secret/personal-info scan from docs/PLAN.md step 11. Commit.

Each checkpoint: `uv run pytest` green before `git commit`. Never push.

## 11. Known limits / decisions

- **Fail-open by design.** If the local model cannot produce 3–5 parseable
  questions, the job proceeds from the description alone. "Forced" means the
  round is always attempted and never skipped by the model's choice — not that a
  broken question round bricks image generation.
- **One round is strict.** `questions_asked` is set on every ask attempt, so a
  job never asks twice, even after a fail-open.
- **Cost.** A job that asks pays two prompt-model load/unload cycles (load →
  ask → unload, then load → write → unload after the answer). Unavoidable
  without holding the model in memory while the user deliberates, which the
  memory rule forbids.
- **No timeout.** A parked job waits indefinitely; it blocks nothing (it is out
  of the queue) and `cancel` works. A timeout was considered and rejected as
  premature.
- The real-run acceptance (`scripts/acceptance.sh`) does not cover the question
  round yet; it is exercised by the test suite against the fakes. A real
  question round is verified by the operator at the end, as with everything else.
