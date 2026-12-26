# Dream — Fix Plan

Source: code review (request-changes verdict). User decisions: M2 implement hook, M3 implement reload-write-unload, m2 implement state transitions, m1 docs match code.

## Checkpoints (commit after each)

### CP1: fix-plan.md
- This file.

### CP2: Critical + Major engine fixes (C1, M1, M2, M3, m2)
- **C1**: `_write_state` called before worker spawn → pid always 0. Fix: write state again after Popen with live pid + `worker_started_at`.
- **M1**: progress/ETA never persisted. Fix: engine writes `job.step`, `job.total_steps`, `job.eta_seconds` to store on each progress event.
- **M2**: DREAM_HOOK configured but never run. Fix: engine runs hook command on job end with `DREAM_JOB_ID`, `DREAM_JOB_STATUS`, `DREAM_JOB_PATH`, `DREAM_JOB_ERROR` env vars.
- **M3**: mid-run description/change jobs fail with wrong error. Fix: implement reload-LLM → write prompt → unload → confirm → generate.
- **m2**: WRITING_PROMPT and UNLOADING states never set. Fix: engine sets them during the appropriate phases.

### CP3: Minor engine fixes (m6, m7, m8, m9, m10, m11)
- **m6**: `save()` unhandled FileNotFoundError on deleted draft. Fix: catch and raise DreamError (400).
- **m7**: `cancel()`/`save()`/`delete()` read-check-write race outside lock. Fix: hold lock during the full read-modify-write.
- **m8**: `_wait_for_quiescence` treats OmlxError as quiet. Fix: treat as "cannot tell" → keep waiting (never unload on error).
- **m9**: `_end_run` swallows restore error with false "logged" comment. Fix: collect restore failures, surface in job error or state.
- **m10**: `_recover_from_crash` ignores `settings.memory.enabled`. Fix: skip recovery when memory disabled.
- **m11**: `_kill_worker` kills any pid without verifying it's a Dream worker. Fix: verify process cmdline contains the worker script before killing.

### CP4: API + CLI fixes (m12, m16)
- **m12**: `hmac.compare_digest` TypeError on non-ASCII bearer. Fix: encode both sides to bytes.
- **m16**: `cmd_start` writes pid file without verifying service came up. Fix: poll `/health` after spawn; remove pid file on failure.

### CP5: Docs fixes (M4, m1)
- **M4**: Remove the personal name from docs/PLAN.md and scripts/acceptance.sh (public repo, plan forbids names in docs).
- **m1**: Update README.md and PLAN.md file-naming section to say `<job-id>.png` (code is source of truth per user).

### CP6: Test + gitignore fixes (m3, m5, m13)
- **m3**: Create `tests/conftest.py` with shared fixtures; deduplicate per-file fixtures.
- **m5**: Remove `uv.lock` from `.gitignore`; commit the lockfile.
- **m13**: Fix tautological assertion in `test_api.py:109`; add oMLX key absence check.

## Verification
- `uv run pytest` after each checkpoint (full suite, no -x).
- Final: `git diff dee7ecb..HEAD --stat` to show total progress.
