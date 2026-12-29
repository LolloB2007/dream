"""Memory-handling tests — the heart of Dream.

Every test here runs against ``FakeOmlx`` (a fake oMLX HTTP server) and
``FakeWorker`` (an in-process stand-in for the MFlux subprocess). Nothing ever
touches a real oMLX server and no real image is generated (brief: never unload
the model that serves the assistant, never start a real generation during the
build).

The cases covered are exactly the ones the brief requires:

* success, worker failure, cancel while waiting, cancel during the image and
  timeout each restore the recorded models exactly once;
* Dream killed during an image and started again restores the models and leaves
  no worker running;
* nothing loaded before means nothing loaded after;
* three queued images cause one unload and one restore in total;
* an active chat request makes Dream wait — it never unloads while it runs;
* a model someone else reloads during an image is not unloaded twice nor
  loaded twice afterwards;
* an unload that reports success but leaves the model loaded blocks the image.
"""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from dream.engine import DreamEngine, DreamError
from dream.models import JobState
from dream.omlx import OmlxClient, OmlxError, OmlxUnreachable
from dream.prompt_writer import PromptWriter
from dream.settings import Settings
from conftest import build_settings
from fake_omlx import FakeOmlx
from fake_worker import FakeWorker


# -- helpers ---------------------------------------------------------------


def make_mem_settings(
    tmp_path: Path, grace: float = 0.05, max_wait: float = 0.5, ask_questions: bool = False
) -> Settings:
    """Settings with short memory timings so the tests run fast.

    The question round is off by default here: these tests pin the memory
    orchestration, not the question round (which has its own tests below and
    in test_engine.py). Pass ``ask_questions=True`` to exercise the round.
    """
    return build_settings(
        tmp_path, grace=grace, max_wait=max_wait, ask_questions=ask_questions
    )


def wait_for(predicate, timeout: float = 5.0) -> bool:
    """Poll ``predicate`` until it is true or the timeout expires."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return predicate()


def wait_for_state(engine: DreamEngine, job_id: str, state: JobState, timeout: float = 5.0) -> JobState:
    """Wait until the job reaches ``state``; return whatever state it ends in."""
    wait_for(lambda: (engine.get(job_id) or _NO_JOB).state == state, timeout)
    job = engine.get(job_id)
    return job.state if job is not None else _NO_JOB.state


class _NoJob:
    state = JobState.QUEUED


_NO_JOB = _NoJob()


def wait_for_run_done(engine: DreamEngine, timeout: float = 5.0) -> bool:
    """Wait until the run finished and state.json was cleared."""
    return wait_for(lambda: not engine._state_file.exists(), timeout)


# -- fixtures --------------------------------------------------------------


@pytest.fixture
def fake():
    f = FakeOmlx()
    f.start()
    yield f
    f.stop()


@pytest.fixture
def client(fake):
    c = OmlxClient(fake.base_url)
    yield c
    c.close()


@pytest.fixture
def worker():
    return FakeWorker(hang_timeout=10.0)


@pytest.fixture
def factory(fake, client, worker):
    """Build engines wired to the fake oMLX client and the fake worker."""
    created: list[DreamEngine] = []

    def make(tmp_path: Path, *, grace: float = 0.05, max_wait: float = 0.5, with_worker: bool = True):
        settings = make_mem_settings(tmp_path, grace=grace, max_wait=max_wait)
        eng = DreamEngine(settings, omlx=client, worker=worker if with_worker else None)
        created.append(eng)
        return eng

    yield make
    for eng in created:
        eng.stop()
        eng.store.close()


# -- the required cases ----------------------------------------------------


def test_success_restores_once(factory, fake, tmp_path):
    fake.set_loaded(["qwen"])
    engine = factory(tmp_path)
    job = engine.submit(prompt="a quiet harbour at dawn, oil on canvas")
    engine.start()

    assert wait_for_state(engine, job.id, JobState.DONE) == JobState.DONE
    assert wait_for_run_done(engine)
    assert fake.loaded_snapshot() == ["qwen"]
    assert fake.unload_count("qwen") == 1
    assert fake.load_count("qwen") == 1


def test_worker_failure_restores_once(factory, fake, tmp_path):
    fake.set_loaded(["qwen"])
    engine = factory(tmp_path)
    job = engine.submit(prompt="a broken test prompt", simulate="fail")
    engine.start()

    assert wait_for_state(engine, job.id, JobState.FAILED) == JobState.FAILED
    assert wait_for_run_done(engine)
    assert fake.loaded_snapshot() == ["qwen"]
    assert fake.unload_count("qwen") == 1
    assert fake.load_count("qwen") == 1


def test_cancel_while_waiting_restores_once(factory, fake, tmp_path):
    # oMLX is busy, so Dream waits for quiescence before unloading.
    fake.set_loaded(["qwen"])
    fake.active_requests = 1
    # Same headroom reasoning as test_chat_active_never_unloads_while_running:
    # max_wait is the give-up deadline, and the default 0.5s is too tight for
    # quiescence detection under load (this test flaked 1-in-30 runs otherwise).
    engine = factory(tmp_path, grace=0.05, max_wait=2.0)
    job = engine.submit(prompt="a prompt cancelled while waiting")
    engine.start()

    # Wait until the run has begun (state.json written) and Dream is waiting.
    assert wait_for(lambda: engine._state_file.exists())
    assert engine.cancel(job.id) is True
    # Let the chat finish; Dream may now proceed.
    fake.active_requests = 0

    assert wait_for_state(engine, job.id, JobState.CANCELLED) == JobState.CANCELLED
    assert wait_for_run_done(engine)
    # The run had already unloaded, so it must restore exactly once.
    assert fake.loaded_snapshot() == ["qwen"]
    assert fake.unload_count("qwen") == 1
    assert fake.load_count("qwen") == 1


def test_cancel_during_image_restores_once(factory, fake, tmp_path):
    fake.set_loaded(["qwen"])
    engine = factory(tmp_path)
    job = engine.submit(prompt="a prompt cancelled mid-image", simulate="hang")
    engine.start()

    # Wait until the worker is actually generating, then cancel it.
    assert wait_for_state(engine, job.id, JobState.GENERATING) == JobState.GENERATING
    assert engine.cancel(job.id) is True

    assert wait_for_state(engine, job.id, JobState.CANCELLED) == JobState.CANCELLED
    assert wait_for_run_done(engine)
    assert fake.loaded_snapshot() == ["qwen"]
    assert fake.unload_count("qwen") == 1
    assert fake.load_count("qwen") == 1
    # A cancelled job produces no image file (issue #1 item 4).
    assert not (engine.drafts_dir / f"{job.id}.png").exists()


def test_timeout_restores_and_leaves_models_loaded(factory, fake, tmp_path):
    # oMLX never goes quiet: Dream must fail the job and not unload anything.
    fake.set_loaded(["qwen"])
    fake.active_requests = 1
    engine = factory(tmp_path, grace=0.05, max_wait=0.3)
    job = engine.submit(prompt="a prompt that times out")
    engine.start()

    assert wait_for_state(engine, job.id, JobState.FAILED) == JobState.FAILED
    assert wait_for_run_done(engine)
    got = engine.get(job.id)
    assert got is not None and "idle window" in (got.error or "")
    # Nothing was ever unloaded, so the model is still loaded (restored trivially).
    assert fake.loaded_snapshot() == ["qwen"]
    assert fake.unload_count("qwen") == 0


def test_nothing_loaded_before_nothing_after(factory, fake, tmp_path):
    fake.set_loaded([])
    engine = factory(tmp_path)
    job = engine.submit(prompt="a prompt with nothing loaded before")
    engine.start()

    assert wait_for_state(engine, job.id, JobState.DONE) == JobState.DONE
    assert wait_for_run_done(engine)
    assert fake.loaded_snapshot() == []
    assert fake.unload_count("qwen") == 0
    assert fake.load_count("qwen") == 0


def test_three_queued_images_one_unload_one_restore(factory, fake, tmp_path):
    fake.set_loaded(["qwen"])
    engine = factory(tmp_path)
    jobs = [engine.submit(prompt=f"a queued test prompt number {i}") for i in range(3)]
    engine.start()

    for j in jobs:
        assert wait_for_state(engine, j.id, JobState.DONE) == JobState.DONE
    assert wait_for_run_done(engine)
    assert fake.loaded_snapshot() == ["qwen"]
    # One unload and one restore for the whole run, not one per image.
    assert fake.unload_count("qwen") == 1
    assert fake.load_count("qwen") == 1


def test_chat_active_never_unloads_while_running(factory, fake, tmp_path):
    fake.set_loaded(["qwen"])
    fake.active_requests = 1
    # max_wait is the engine's give-up deadline, not a wait time: once the chat
    # ends, quiescence is detected in ~0.1s regardless. The default 0.5s leaves
    # no headroom for this test's own sleep + lock-contended assertions under
    # load (the job would fail with "no idle window" — a test bug, not an
    # engine one; the timeout path has its own test below).
    engine = factory(tmp_path, grace=0.05, max_wait=2.0)
    job = engine.submit(prompt="a prompt behind an active chat")
    engine.start()

    # Dream is waiting for quiescence; it must not unload while the chat runs.
    assert wait_for(lambda: engine._state_file.exists())
    time.sleep(0.15)
    assert fake.unload_count("qwen") == 0
    assert fake.loaded_snapshot() == ["qwen"]

    # Now the chat finishes; Dream may unload and proceed.
    fake.active_requests = 0
    assert wait_for_state(engine, job.id, JobState.DONE) == JobState.DONE
    assert wait_for_run_done(engine)
    assert fake.unload_count("qwen") == 1


def test_llm_reloaded_during_image_no_double_load(factory, fake, tmp_path):
    fake.set_loaded(["qwen"])
    engine = factory(tmp_path)
    job = engine.submit(prompt="a prompt while someone reloads the LLM", simulate="hang")
    engine.start()

    # Wait until the image is generating (qwen unloaded), then simulate someone
    # reloading the LLM mid-image.
    assert wait_for_state(engine, job.id, JobState.GENERATING) == JobState.GENERATING
    fake.loaded.add("qwen")

    # Finish the image by cancelling; the restore must not load qwen twice.
    assert engine.cancel(job.id) is True
    assert wait_for_state(engine, job.id, JobState.CANCELLED) == JobState.CANCELLED
    assert wait_for_run_done(engine)
    # No second unload, and no double load (qwen was already loaded again).
    assert fake.unload_count("qwen") == 1
    assert fake.load_count("qwen") == 0
    assert fake.loaded_snapshot() == ["qwen"]


def test_unload_lies_image_does_not_start(factory, fake, tmp_path):
    # Unload reports success but the model stays loaded: the image must not run.
    fake.set_loaded(["qwen"])
    fake.stubborn_unload = True
    engine = factory(tmp_path)
    engine.unload_confirm_timeout = 0.3  # shorten the confirm poll for the test
    job = engine.submit(prompt="a prompt blocked by a lying unload")
    engine.start()

    assert wait_for_state(engine, job.id, JobState.FAILED) == JobState.FAILED
    assert wait_for_run_done(engine)
    got = engine.get(job.id)
    assert got is not None and "did not unload" in (got.error or "")
    # The worker was never called.
    assert engine.worker.calls == []


def test_crash_recovery_restores_and_kills_worker(fake, client, tmp_path):
    # Simulate a Dream that was killed mid-image: state.json records the models
    # and the worker PID, and the recorded model is NOT loaded (it was unloaded
    # before the crash).
    settings = make_mem_settings(tmp_path)
    settings.state_dir.mkdir(parents=True, exist_ok=True)
    fake.set_loaded([])  # qwen was unloaded before the crash

    # The orphan must look like a real Dream worker so the pid verification in
    # _kill_worker recognises it (m11): spawn a script named mflux_worker.py.
    worker_script = tmp_path / "mflux_worker.py"
    worker_script.write_text("import time\n\ntime.sleep(100)\n")
    orphan = subprocess.Popen([sys.executable, str(worker_script)])
    state = {"run_active": True, "recorded_models": ["qwen"], "worker_pid": orphan.pid}
    (settings.state_dir / "state.json").write_text(json.dumps(state))

    # Constructing the engine runs crash recovery in __init__.
    engine = DreamEngine(settings, omlx=client)
    try:
        # The recorded model is restored.
        assert wait_for(lambda: "qwen" in fake.loaded)
        assert fake.load_count("qwen") == 1
        # The orphaned worker is gone.
        try:
            orphan.wait(timeout=5)
            dead = True
        except subprocess.TimeoutExpired:
            dead = False
        assert dead, "orphaned worker was not killed"
        # state.json is cleared so the next start does not recover again.
        assert not (settings.state_dir / "state.json").exists()
    finally:
        engine.store.close()


def test_crash_recovery_does_not_kill_unrelated_process(fake, client, tmp_path):
    # m11: a recycled pid must not be killed. A process that is not a Dream
    # worker (here: sleep) must be left alone by crash recovery.
    settings = make_mem_settings(tmp_path)
    settings.state_dir.mkdir(parents=True, exist_ok=True)
    fake.set_loaded([])

    bystander = subprocess.Popen(["sleep", "30"])
    state = {"run_active": True, "recorded_models": [], "worker_pid": bystander.pid}
    (settings.state_dir / "state.json").write_text(json.dumps(state))

    engine = DreamEngine(settings, omlx=client)
    try:
        time.sleep(0.2)  # recovery is synchronous; small margin for safety
        assert bystander.poll() is None, "unrelated process was killed"
    finally:
        bystander.kill()
        engine.store.close()


# -- newly implemented behaviour (M1 progress, M2 hook, M3 mid-run, m2 states) --


def test_progress_is_persisted(factory, fake, tmp_path):
    # M1: the worker's progress events are persisted to the job (step,
    # total_steps, eta), not thrown away. Before the fix these stayed 0.
    fake.set_loaded(["qwen"])
    engine = factory(tmp_path)
    job = engine.submit(prompt="a prompt with progress events", simulate="progress")
    engine.start()

    assert wait_for_state(engine, job.id, JobState.DONE) == JobState.DONE
    got = engine.get(job.id)
    assert got is not None
    assert got.step == 3
    assert got.total_steps == 3
    assert got.eta_seconds > 0


def test_hook_runs_when_job_ends(fake, client, worker, tmp_path):
    # M2: DREAM_HOOK runs when a job ends, with the job's id, status and path
    # in its environment. Before the fix the hook was never executed.
    settings = make_mem_settings(tmp_path)
    hook_file = tmp_path / "hook_env.txt"
    settings.hook = f"echo $DREAM_JOB_ID $DREAM_JOB_STATUS $DREAM_JOB_PATH > {hook_file}"
    engine = DreamEngine(settings, omlx=client, worker=worker)
    try:
        fake.set_loaded(["qwen"])
        job = engine.submit(prompt="a prompt that triggers the hook")
        engine.start()

        assert wait_for_state(engine, job.id, JobState.DONE) == JobState.DONE
        # The hook is fire-and-forget; wait for it to write its file.
        assert wait_for(lambda: hook_file.exists(), timeout=5.0)
        job_id, status, path = hook_file.read_text().split()
        assert job_id == job.id
        assert status == "done"
        assert path  # the draft path is set for a finished job
    finally:
        engine.stop()
        engine.store.close()


def test_midrun_description_job_gets_prompt_written(fake, client, worker, tmp_path):
    # M3: a description job submitted after the run already unloaded the LLM
    # gets its prompt written mid-run (reload the LLM, write, unload again)
    # instead of failing. Before the fix it failed with a false error.
    settings = make_mem_settings(tmp_path)
    settings.omlx_model = "qwen"  # the model the mid-run path reloads
    prompt_writer = PromptWriter(client, settings)
    engine = DreamEngine(
        settings, omlx=client, worker=worker, prompt_writer=prompt_writer
    )
    try:
        fake.set_loaded(["qwen"])
        # Job A holds the run open while generating, so the LLM is unloaded.
        job_a = engine.submit(prompt="a prompt that holds the run open", simulate="hang")
        engine.start()
        assert wait_for_state(engine, job_a.id, JobState.GENERATING) == JobState.GENERATING

        # Job B arrives mid-run (the LLM is already unloaded).
        job_b = engine.submit(description="a fox crossing a snowy forest")
        # Let job A finish so job B is processed.
        assert engine.cancel(job_a.id) is True

        # Job B's prompt is written mid-run and the job completes.
        assert wait_for_state(engine, job_b.id, JobState.DONE) == JobState.DONE
        got_b = engine.get(job_b.id)
        assert got_b is not None
        assert got_b.prompt  # written by the LLM mid-run, not empty
        # The prompt was written through the chat endpoint.
        assert fake.chat_requests
    finally:
        engine.stop()
        engine.store.close()


def test_first_job_is_unloading_while_waiting(factory, fake, tmp_path):
    # m2: the first job of a run is marked UNLOADING while Dream waits for an
    # idle window, before the models are actually unloaded.
    fake.set_loaded(["qwen"])
    fake.active_requests = 1  # oMLX is busy; Dream must wait for quiescence
    engine = factory(tmp_path, grace=0.05, max_wait=2.0)
    job = engine.submit(prompt="a prompt that waits for an idle window")
    engine.start()

    # The job reaches UNLOADING and stays there while Dream waits.
    assert wait_for(lambda: (engine.get(job.id) or _NO_JOB).state == JobState.UNLOADING)
    assert fake.unload_count("qwen") == 0  # nothing has been unloaded yet
    # Let the chat finish; Dream may now proceed.
    fake.active_requests = 0
    assert wait_for_state(engine, job.id, JobState.DONE) == JobState.DONE


# -- issue #1 item 1: the chat model must never be in memory during an image --


def _make_engine_with_writer(tmp_path, client, worker, omlx_model="", grace=0.05, max_wait=0.5):
    """An engine wired to a real prompt writer (so description jobs chat)."""
    settings = make_mem_settings(tmp_path, grace=grace, max_wait=max_wait)
    settings.omlx_model = omlx_model
    pw = PromptWriter(client, settings)
    return DreamEngine(settings, omlx=client, worker=worker, prompt_writer=pw)


def test_chat_model_loaded_on_chat_stays_out_of_image_named(fake, client, worker, tmp_path):
    # The real oMLX auto-loads the named chat model on the first chat request.
    # That model must not be in memory while an image is made, and must not be
    # restored at the end (it was not loaded before the run).
    fake.set_loaded([])
    engine = _make_engine_with_writer(tmp_path, client, worker, omlx_model="chat-model")
    try:
        job_a = engine.submit(description="a fox in the snow")  # prompt via chat
        job_b = engine.submit(prompt="a hanging test prompt", simulate="hang")
        engine.start()
        # Job B holds the run open; while it generates, the chat model is out.
        assert wait_for_state(engine, job_b.id, JobState.GENERATING) == JobState.GENERATING
        assert "chat-model" not in fake.loaded_snapshot()
        assert engine.cancel(job_b.id) is True
        assert wait_for_state(engine, job_b.id, JobState.CANCELLED) == JobState.CANCELLED
        assert wait_for_run_done(engine)
        # Nothing was loaded before the run, so nothing is restored.
        assert fake.loaded_snapshot() == []
    finally:
        engine.stop()
        engine.store.close()


def test_chat_default_model_loaded_on_chat_stays_out_of_image(fake, client, worker, tmp_path):
    # With an empty DREAM_OMLX_MODEL, oMLX loads its DEFAULT model on chat.
    # That default must also stay out of the image and not be restored.
    fake.set_loaded([])
    fake.default_chat_model = "default-model"
    engine = _make_engine_with_writer(tmp_path, client, worker, omlx_model="")
    try:
        job_a = engine.submit(description="a fox in the snow")
        job_b = engine.submit(prompt="a hanging test prompt", simulate="hang")
        engine.start()
        assert wait_for_state(engine, job_b.id, JobState.GENERATING) == JobState.GENERATING
        assert "default-model" not in fake.loaded_snapshot()
        assert engine.cancel(job_b.id) is True
        assert wait_for_state(engine, job_b.id, JobState.CANCELLED) == JobState.CANCELLED
        assert wait_for_run_done(engine)
        assert fake.loaded_snapshot() == []
    finally:
        engine.stop()
        engine.store.close()


class _ReReadFailsOmlx:
    """Wraps a real oMLX client; the second loaded_model_ids() read fails.

    The first read (before the prompt write) succeeds; the post-prompt re-read
    raises, so the run must fail instead of proceeding with an unknown state.
    """

    def __init__(self, inner):
        self._inner = inner
        self._reads = 0

    def loaded_model_ids(self):
        self._reads += 1
        if self._reads >= 2:
            raise OmlxError("status endpoint is down")
        return self._inner.loaded_model_ids()

    def __getattr__(self, name):
        return getattr(self._inner, name)


def test_status_error_after_prompt_write_fails_the_run(fake, client, worker, tmp_path):
    # If the post-prompt re-read of loaded models raises, the run must fail the
    # job and never reach the image: unknown is not the same as unloaded.
    fake.set_loaded([])
    stub = _ReReadFailsOmlx(client)
    settings = make_mem_settings(tmp_path)
    settings.omlx_model = "chat-model"
    pw = PromptWriter(client, settings)  # chat still works; only the re-read fails
    engine = DreamEngine(settings, omlx=stub, worker=worker, prompt_writer=pw)
    try:
        job = engine.submit(description="a fox in the snow")
        engine.start()
        assert wait_for_state(engine, job.id, JobState.FAILED) == JobState.FAILED
        got = engine.get(job.id)
        assert got is not None and "could not read loaded models" in (got.error or "")
        # The image was never started.
        assert worker.calls == []
    finally:
        engine.stop()
        engine.store.close()


def test_midrun_quiescence_timeout_fails_job_and_blocks_next_image(fake, client, worker, tmp_path):
    # Issue #4 item 2: a mid-run job whose quiet window never arrives must
    # fail WITHOUT an unload and WITHOUT an image. The next job must not start
    # its image with the reloaded model still in memory: its pre-image check
    # finds the model loaded, waits for a quiet window that never arrives, and
    # fails it too instead of generating.
    fake.set_loaded(["qwen"])
    engine = _make_engine_with_writer(
        tmp_path, client, worker, omlx_model="qwen", grace=0.05, max_wait=0.3
    )
    try:
        job_a = engine.submit(prompt="a prompt that holds the run open", simulate="hang")
        engine.start()
        assert wait_for_state(engine, job_a.id, JobState.GENERATING) == JobState.GENERATING
        # B arrives mid-run (description -> mid-run prompt write); C behind it.
        job_b = engine.submit(description="a fox crossing a snowy forest")
        job_c = engine.submit(prompt="a prompt that runs after the timeout")
        # oMLX never goes quiet, so B's mid-run unload can never proceed.
        fake.active_requests = 1
        # Finish A so B is processed.
        assert engine.cancel(job_a.id) is True
        # B fails on the quiescence timeout.
        assert wait_for_state(engine, job_b.id, JobState.FAILED) == JobState.FAILED
        got_b = engine.get(job_b.id)
        assert got_b is not None and "idle window" in (got_b.error or "")
        # B never reached the worker (no image for it).
        assert all(f"{job_b.id}.png" not in c["output_path"] for c in worker.calls)
        # Issue #4 item 2: C must not start its image with B's reloaded model
        # still loaded. Its pre-image check waits for a quiet window that never
        # arrives, so C fails too -- no image is generated for it.
        assert wait_for_state(engine, job_c.id, JobState.FAILED) == JobState.FAILED
        got_c = engine.get(job_c.id)
        assert got_c is not None and "idle window" in (got_c.error or "")
        assert all(f"{job_c.id}.png" not in c["output_path"] for c in worker.calls)
        # B's reloaded model was never unloaded: only the run-start unload ran.
        assert fake.unload_count("qwen") == 1
    finally:
        engine.stop()
        engine.store.close()


# -- issue #1 item 3 (join with item 2): queue survives a stop + restart ---


def test_stop_then_restart_runs_queued_jobs_in_order(factory, fake, worker, tmp_path):
    # Stop the service with one job generating and two queued; a new engine on
    # the same state folder re-queues the two queued jobs (item 3) and runs
    # them in their original order. The two queued jobs stayed queued on stop
    # because of item 2's "leave the queue intact on a stop".
    fake.set_loaded(["qwen"])
    engine1 = factory(tmp_path)
    job_a = engine1.submit(prompt="a prompt that hangs", simulate="hang")
    job_b = engine1.submit(prompt="the second queued prompt")
    job_c = engine1.submit(prompt="the third queued prompt")
    engine1.start()
    assert wait_for_state(engine1, job_a.id, JobState.GENERATING) == JobState.GENERATING
    # Stop the service: A is cancelled; B and C stay queued (item 2).
    engine1.stop()
    assert wait_for_state(engine1, job_a.id, JobState.CANCELLED) == JobState.CANCELLED

    # A new engine on the same state folder recovers B and C (item 3).
    engine2 = factory(tmp_path)
    engine2.start()
    assert wait_for_state(engine2, job_b.id, JobState.DONE) == JobState.DONE
    assert wait_for_state(engine2, job_c.id, JobState.DONE) == JobState.DONE
    # B ran before C: the original order is preserved.
    prompts = [c["prompt"] for c in worker.calls]
    assert prompts.index("the second queued prompt") < prompts.index("the third queued prompt")


# -- issue #1 item 4: cancel always sticks ---------------------------------


class _BlockingWriter:
    """A prompt writer whose write()/edit() block on an event (race control).

    Stands in for the real PromptWriter so a cancel can land while the LLM is
    mid-write, with no real oMLX involved.
    """

    def __init__(self) -> None:
        self.entered = threading.Event()
        self.release = threading.Event()
        self.written: list = []

    def write(self, description: str, questions=None, answers=None) -> str:
        self.written.append(description)
        self.entered.set()
        self.release.wait(timeout=10)
        return "a written prompt"

    def ask(self, description: str) -> list[str]:
        # No question round for this double: the write blocks as before, and
        # the question round is covered by its own tests with a real writer.
        return []

    def edit(self, base_prompt: str, instruction: str) -> str:
        self.written.append((base_prompt, instruction))
        self.entered.set()
        self.release.wait(timeout=10)
        return "an edited prompt"


class _BlockingResetWorker(FakeWorker):
    """A FakeWorker whose reset_cancel() blocks on an event (race control).

    Lets a cancel land after the worker is made current but before/during
    reset_cancel(), which is the make-current / reset_cancel race.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.reset_entered = threading.Event()
        self.reset_release = threading.Event()

    def reset_cancel(self) -> None:
        self.reset_entered.set()
        self.reset_release.wait(timeout=10)
        super().reset_cancel()


def test_cancel_during_prompt_write_sticks(fake, client, worker, tmp_path):
    # A cancel that lands while the prompt is being written must stick. Before
    # the fix the unconditional update after the blocking write overwrote the
    # cancel back to queued, and the job got stuck in unloading.
    writer = _BlockingWriter()
    settings = make_mem_settings(tmp_path)
    engine = DreamEngine(settings, omlx=client, worker=worker, prompt_writer=writer)
    try:
        job = engine.submit(description="a fox in the snow")
        engine.start()
        # Wait until write() is entered (the job is in writing_prompt).
        assert writer.entered.wait(timeout=5)
        # Cancel while the write is blocking.
        assert engine.cancel(job.id) is True
        # Release the write.
        writer.release.set()
        # Wait for the run to complete, then check the final state. Checking
        # before the run completes would race the post-write update.
        assert wait_for_run_done(engine)
        # The job ends cancelled: never stuck in unloading, never done.
        assert engine.get(job.id).state == JobState.CANCELLED
        # No image was made for it.
        assert worker.calls == []
    finally:
        engine.stop()
        engine.store.close()


def test_cancel_during_reset_cancel_race_sticks(fake, client, tmp_path):
    # The make-current / reset_cancel race: a cancel that lands after the
    # worker is made current but before/during reset_cancel() must not be wiped
    # by reset_cancel() (which only clears the worker's event). The job ends
    # cancelled and run() is never called.
    worker = _BlockingResetWorker(hang_timeout=10.0)
    settings = make_mem_settings(tmp_path)
    engine = DreamEngine(settings, omlx=client, worker=worker)
    try:
        fake.set_loaded([])
        job = engine.submit(prompt="a prompt", simulate="success")
        engine.start()
        # Wait until reset_cancel() is entered.
        assert worker.reset_entered.wait(timeout=5)
        # Cancel while reset_cancel() is blocking.
        assert engine.cancel(job.id) is True
        # Release reset_cancel().
        worker.reset_release.set()
        # Wait for the run to complete, then check the final state. Checking
        # before the run completes would race worker.run().
        assert wait_for_run_done(engine)
        # The job ends cancelled and run() was never called.
        assert engine.get(job.id).state == JobState.CANCELLED
        assert worker.calls == []
    finally:
        engine.stop()
        engine.store.close()


def test_unexpected_worker_error_fails_job_and_keeps_queue(factory, fake, tmp_path):
    # Issue #1 item 6: an unexpected error inside worker.run (e.g. the
    # configured python is missing, so the subprocess cannot start) must fail
    # that one job with the reason, restore the recorded models, and keep the
    # processing thread alive so the next job still runs.
    fake.set_loaded(["qwen"])
    engine = factory(tmp_path)
    bad = engine.submit(prompt="a prompt that crashes the worker", simulate="crash")
    good = engine.submit(prompt="a prompt that still runs", simulate="success")
    engine.start()
    # The crashing job is failed with the reason, not left generating.
    assert wait_for_state(engine, bad.id, JobState.FAILED) == JobState.FAILED
    assert "unexpected error" in engine.get(bad.id).error
    # The thread survived: the next job still ran.
    assert wait_for_state(engine, good.id, JobState.DONE) == JobState.DONE
    # The recorded model is restored exactly once.
    assert wait_for_run_done(engine)
    assert fake.loaded_snapshot() == ["qwen"]


# -- issue #1 item 7: models to restore are not forgotten -------------------


class _RestoreFailsOmlx:
    """Wraps a real oMLX client; the restore load() fails once.

    The first load of ``fail_model`` raises OmlxError (the end-of-run restore
    fails); later loads succeed. Everything else delegates to the real client.
    """

    def __init__(self, inner, fail_model: str):
        self._inner = inner
        self._fail_model = fail_model
        self._failed = False

    def load(self, model_id):
        if model_id == self._fail_model and not self._failed:
            self._failed = True
            raise OmlxError("restore failed: model server busy")
        return self._inner.load(model_id)

    def __getattr__(self, name):
        return getattr(self._inner, name)


def test_failed_restore_is_not_forgotten_by_next_run(fake, client, worker, tmp_path):
    # Issue #1 item 7: when the end-of-run restore fails, state.json is kept,
    # but the next run must not overwrite it with the models loaded at that
    # moment — the pending model has to be restored before it is forgotten.
    fake.set_loaded(["qwen"])
    stub = _RestoreFailsOmlx(client, "qwen")
    settings = make_mem_settings(tmp_path)
    engine = DreamEngine(settings, omlx=stub, worker=worker)
    try:
        job = engine.submit(prompt="a prompt whose restore fails")
        engine.start()
        assert wait_for_state(engine, job.id, JobState.DONE) == JobState.DONE
        # The restore failed, so state.json is kept with the pending model.
        assert wait_for(lambda: engine._state_file.exists())
        state = json.loads(engine._state_file.read_text())
        assert state["recorded_models"] == ["qwen"]

        # The next run on the same engine: nothing is loaded at its start
        # (the restore failed), so a plain recorded list would be empty and
        # state.json would be overwritten — forgetting qwen. The pending
        # model must be merged into the recorded list and restored. The stub
        # fails only the first load, so this second restore succeeds.
        job2 = engine.submit(prompt="a prompt in the second run")
        assert wait_for_state(engine, job2.id, JobState.DONE) == JobState.DONE
        assert wait_for_run_done(engine)
        assert fake.loaded_snapshot() == ["qwen"]
    finally:
        engine.stop()
        engine.store.close()


def test_crash_recovery_keeps_state_when_omlx_unreachable(fake, client, tmp_path):
    # Issue #1 item 7: crash recovery must not clear state.json when oMLX
    # could not be reached — the recorded models are still owed a restore.
    settings = make_mem_settings(tmp_path)
    settings.state_dir.mkdir(parents=True, exist_ok=True)

    class _UnreachableOmlx:
        def loaded_model_ids(self):
            raise OmlxError("connection refused")

        def is_loaded(self, model_id):
            raise OmlxError("connection refused")

        def load(self, model_id):
            raise OmlxError("connection refused")

        def unload(self, model_id):
            raise OmlxError("connection refused")

        def active_requests(self):
            raise OmlxError("connection refused")

    state = {"run_active": True, "recorded_models": ["qwen"], "worker_pid": 0}
    (settings.state_dir / "state.json").write_text(json.dumps(state))

    engine = DreamEngine(settings, omlx=_UnreachableOmlx())
    try:
        time.sleep(0.1)  # recovery is synchronous; small margin for safety
        # The models were never restored, so state.json must survive.
        assert (settings.state_dir / "state.json").exists(), (
            "state.json was cleared although oMLX was unreachable"
        )
    finally:
        engine.store.close()


def test_delete_generating_job_is_refused(factory, fake, tmp_path):
    # Issue #1 item 9: deleting a job while it is generating must be refused.
    # The row would vanish but the worker would keep running and make an image
    # nobody asked for any more. Cancel first: a cancelled job is terminal, so
    # it can be deleted afterwards.
    fake.set_loaded(["qwen"])
    engine = factory(tmp_path)
    job = engine.submit(
        prompt="a prompt that must not be deleted mid-image", simulate="hang"
    )
    engine.start()

    assert wait_for_state(engine, job.id, JobState.GENERATING) == JobState.GENERATING
    with pytest.raises(DreamError):
        engine.delete(job.id)
    # The job is untouched: still there, still generating.
    assert engine.get(job.id).state == JobState.GENERATING

    # Cancel first, let the run finish, then the delete goes through.
    assert engine.cancel(job.id) is True
    assert wait_for_state(engine, job.id, JobState.CANCELLED) == JobState.CANCELLED
    assert wait_for_run_done(engine)
    engine.delete(job.id)
    assert engine.get(job.id) is None


class _NotListeningOmlx:
    """oMLX that is not listening: every request fails to connect.

    Issue #1 item 11: nothing is listening at the oMLX address, so nothing
    is loaded and there is nothing to unload. Mirrors what the real
    OmlxClient raises for a connection that could not be established.
    """

    def loaded_model_ids(self):
        raise OmlxUnreachable("oMLX request GET /v1/models/status failed: ConnectError")

    def active_requests(self):
        raise OmlxUnreachable("oMLX request GET /api/status failed: ConnectError")

    def is_loaded(self, model_id):
        raise OmlxUnreachable("oMLX request GET /v1/models/status failed: ConnectError")

    def unload(self, model_id):
        raise OmlxUnreachable("oMLX request POST unload failed: ConnectError")

    def load(self, model_id):
        raise OmlxUnreachable("oMLX request POST load failed: ConnectError")


class _AnsweringErrorOmlx:
    """oMLX that answers with an error: a model may still be loaded.

    Issue #1 item 11: the server is up but the status call fails, so Dream
    cannot rule out a loaded model and must keep failing the run.
    """

    def loaded_model_ids(self):
        raise OmlxError("oMLX GET /v1/models/status failed with HTTP 500")


def test_finished_prompt_proceeds_when_omlx_not_listening(worker, tmp_path):
    # Issue #1 item 11: a job that already carries a finished prompt does not
    # need oMLX. When nothing is listening at the oMLX address there is
    # nothing to unload, so the image is made anyway.
    settings = make_mem_settings(tmp_path, grace=0.05, max_wait=0.5)
    engine = DreamEngine(settings, omlx=_NotListeningOmlx(), worker=worker)
    try:
        job = engine.submit(prompt="a finished prompt, no oMLX needed")
        engine.start()
        assert wait_for_state(engine, job.id, JobState.DONE) == JobState.DONE
        assert wait_for_run_done(engine)
        got = engine.get(job.id)
        assert got is not None and got.path  # an image was made
    finally:
        engine.stop()
        engine.store.close()


def test_omlx_error_answer_still_fails_the_run(worker, tmp_path):
    # Issue #1 item 11: the contrast case. If oMLX answers with an error (it
    # is up, and a model may still be loaded), the run keeps failing the job
    # -- even when the prompt is already finished.
    settings = make_mem_settings(tmp_path, grace=0.05, max_wait=0.5)
    engine = DreamEngine(settings, omlx=_AnsweringErrorOmlx(), worker=worker)
    try:
        job = engine.submit(prompt="a finished prompt")
        engine.start()
        assert wait_for_state(engine, job.id, JobState.FAILED) == JobState.FAILED
        got = engine.get(job.id)
        assert got is not None and "could not read loaded models" in (got.error or "")
        assert worker.calls == []  # the image was never started
    finally:
        engine.stop()
        engine.store.close()


# -- issue #4 item 1: a stop keeps the queue, it does not fail it ---------


def test_stop_during_quiet_wait_keeps_queue(factory, fake, tmp_path):
    # Issue #4 item 1: a stop while Dream waits for oMLX to go quiet must not
    # fail the run's jobs. The job stays queued so the next start picks it up,
    # and the recorded models are restored (they were never unloaded).
    fake.set_loaded(["qwen"])
    fake.active_requests = 1  # oMLX never goes quiet
    # max_wait is long so the stop lands well before the quiescence timeout.
    engine = factory(tmp_path, grace=0.05, max_wait=5.0)
    job = engine.submit(prompt="a prompt that waits for a quiet window")
    engine.start()
    # The run reaches the quiet wait: the first job is UNLOADING.
    assert wait_for_state(engine, job.id, JobState.UNLOADING) == JobState.UNLOADING
    engine.stop()
    # The job stayed queued instead of being failed with "no idle window".
    assert engine.get(job.id).state == JobState.QUEUED
    # Nothing was unloaded (the quiet wait never completed), so the model is
    # still loaded -- the restore is trivially satisfied.
    assert fake.loaded_snapshot() == ["qwen"]
    assert fake.unload_count("qwen") == 0


def test_stop_during_prompt_writing_keeps_queue(fake, client, worker, tmp_path):
    # Issue #4 item 1: a stop while a prompt is being written must not write
    # the remaining prompts, and every unfinished job stays queued.
    writer = _BlockingWriter()
    settings = make_mem_settings(tmp_path)
    engine = DreamEngine(settings, omlx=client, worker=worker, prompt_writer=writer)
    try:
        jobs = [
            engine.submit(description=f"a fox in the snow number {i}")
            for i in range(4)
        ]
        engine.start()
        # The first prompt write is in progress (blocked inside the writer).
        assert writer.entered.wait(timeout=5)
        # Stop while the write is blocking. stop() joins the processing
        # thread, which is parked inside the writer, so run it in a thread and
        # release the write once the stop event is up.
        stopper = threading.Thread(target=engine.stop)
        stopper.start()
        assert wait_for(lambda: engine._stop_event.is_set(), timeout=5)
        writer.release.set()
        stopper.join(timeout=10)
        assert not stopper.is_alive()
        # Only the first prompt was written; the loop stopped before the rest.
        assert len(writer.written) == 1
        # Every job stayed queued -- none was failed by the stop.
        for j in jobs:
            assert engine.get(j.id).state == JobState.QUEUED
    finally:
        engine.stop()
        engine.store.close()


# -- issue #4 item 1 (leftover): a stop during the cleanup waits keeps the
#    job queued, it does not fail it -----------------------------------------


def test_stop_during_midrun_cleanup_keeps_job_queued(fake, client, worker, tmp_path):
    # Issue #4 item 1 (leftover): a stop that lands while the mid-run prompt
    # write waits for a quiet window (after the model was reloaded) must not
    # fail the job. The job goes back to QUEUED with its written prompt, so
    # the next start re-queues it and runs the image without a second chat.
    fake.set_loaded(["qwen"])
    engine = _make_engine_with_writer(
        tmp_path, client, worker, omlx_model="qwen", grace=0.05, max_wait=5.0
    )
    try:
        # A holds the run open while generating (the LLM is unloaded).
        job_a = engine.submit(prompt="a prompt that holds the run open", simulate="hang")
        engine.start()
        assert wait_for_state(engine, job_a.id, JobState.GENERATING) == JobState.GENERATING
        # B arrives mid-run: its prompt is written by a reload of qwen.
        job_b = engine.submit(description="a fox crossing a snowy forest")
        # oMLX never goes quiet, so B's post-write cleanup waits.
        fake.active_requests = 1
        # Finish A so B is processed.
        assert engine.cancel(job_a.id) is True
        # B reaches the cleanup quiet wait (UNLOADING after the write).
        assert wait_for_state(engine, job_b.id, JobState.UNLOADING) == JobState.UNLOADING
        # Stop while the quiet wait is still waiting.
        engine.stop()
        # B stayed queued with its written prompt instead of being failed.
        got_b = engine.get(job_b.id)
        assert got_b is not None
        assert got_b.state == JobState.QUEUED
        assert got_b.prompt  # the mid-run write is kept
        # No image was made for B.
        assert all(f"{job_b.id}.png" not in c["output_path"] for c in worker.calls)
        # The next start re-queues B and runs it with the kept prompt: no
        # second chat request is made for it.
        fake.active_requests = 0
        chats_before = len(fake.chat_requests)
        engine2 = _make_engine_with_writer(
            tmp_path, client, worker, omlx_model="qwen", grace=0.05, max_wait=5.0
        )
        try:
            engine2.start()
            assert wait_for_state(engine2, job_b.id, JobState.DONE) == JobState.DONE
            assert len(fake.chat_requests) == chats_before
        finally:
            engine2.stop()
            engine2.store.close()
    finally:
        engine.stop()
        engine.store.close()


def test_stop_during_preimage_quiet_wait_keeps_job_queued(fake, client, worker, tmp_path):
    # Issue #4 item 1 (leftover): a stop that lands while the pre-image check
    # waits for a quiet window must not fail the job either. The job goes back
    # to QUEUED with its prompt. The loaded model here is oMLX's default,
    # loaded by B's mid-run chat (omlx_model is empty, so the mid-run path
    # does not clean it up -- the issue #4 item 3 scenario).
    fake.set_loaded([])
    fake.default_chat_model = "default-model"
    engine = _make_engine_with_writer(
        tmp_path, client, worker, omlx_model="", grace=0.05, max_wait=5.0
    )
    try:
        # A holds the run open while generating.
        job_a = engine.submit(prompt="a prompt that holds the run open", simulate="hang")
        engine.start()
        assert wait_for_state(engine, job_a.id, JobState.GENERATING) == JobState.GENERATING
        # B arrives mid-run: its prompt is written by chat, which makes oMLX
        # load its default model.
        job_b = engine.submit(description="a fox crossing a snowy forest")
        # oMLX never goes quiet, so B's pre-image check waits.
        fake.active_requests = 1
        # Finish A so B is processed.
        assert engine.cancel(job_a.id) is True
        # B's chat is done; the pre-image check now waits for a quiet window.
        assert wait_for(lambda: len(fake.chat_requests) >= 1)
        # Stop while the pre-image quiet wait is still waiting.
        engine.stop()
        # B stayed queued with its written prompt instead of being failed.
        got_b = engine.get(job_b.id)
        assert got_b is not None
        assert got_b.state == JobState.QUEUED
        assert got_b.prompt  # the mid-run write is kept
        # No image was made for B.
        assert all(f"{job_b.id}.png" not in c["output_path"] for c in worker.calls)
    finally:
        engine.stop()
        engine.store.close()


# -- issue #4 item 3: a mid-run default model is freed before the image ----


def test_midrun_default_model_is_unloaded_before_image(fake, client, worker, tmp_path):
    # Issue #4 item 3: with an empty omlx_model, a mid-run prompt makes oMLX
    # load its DEFAULT model. The mid-run path does not clean it up (Dream did
    # not name a model to reload, so `reloaded` stays False), so the pre-image
    # check must free it: the image must never start with it in memory.
    fake.set_loaded([])
    fake.default_chat_model = "default-model"
    engine = _make_engine_with_writer(tmp_path, client, worker, omlx_model="")
    try:
        # A holds the run open so B arrives mid-run (after the run-start unload).
        job_a = engine.submit(prompt="a prompt that holds the run open", simulate="hang")
        engine.start()
        assert wait_for_state(engine, job_a.id, JobState.GENERATING) == JobState.GENERATING
        # B arrives mid-run: chat writes its prompt and oMLX loads its default
        # model (omlx_model is empty, so Dream never named it).
        job_b = engine.submit(description="a fox in the snow")
        # Finish A so B is processed.
        assert engine.cancel(job_a.id) is True
        # B's image is made ...
        assert wait_for_state(engine, job_b.id, JobState.DONE) == JobState.DONE
        # ... and the default model was freed before it by the pre-image check.
        assert fake.unload_count("default-model") >= 1
        assert "default-model" not in fake.loaded_snapshot()
    finally:
        engine.stop()
        engine.store.close()


# -- the question round (questions-feature-plan.md §6) ----------------------


def _chat_kinds(fake) -> list[str]:
    """Classify the fake's chat calls by system prompt: ask / write / edit.

    Relies on the default system prompts of PromptWriter (these tests do not
    override them), so a test can assert which round ran and how often.
    """
    kinds = []
    for req in fake.chat_requests:
        system = req["messages"][0]["content"]
        if system.startswith("You are preparing"):
            kinds.append("ask")
        elif system.startswith("You write prompts"):
            kinds.append("write")
        elif system.startswith("You edit"):
            kinds.append("edit")
        else:
            kinds.append("other")
    return kinds


def _make_ask_engine(tmp_path, client, worker, omlx_model="qwen",
                     ask_questions=True, **mem_kw):
    """An engine with a real prompt writer and the question round configured."""
    settings = make_mem_settings(tmp_path, ask_questions=ask_questions, **mem_kw)
    settings.omlx_model = omlx_model
    pw = PromptWriter(client, settings)
    return DreamEngine(settings, omlx=client, worker=worker, prompt_writer=pw)


def test_description_job_parks_with_questions(fake, client, worker, tmp_path):
    # A description job with the question round on asks 3-5 preference
    # questions, parks in waiting_input, and generates nothing. The prompt
    # model rode the run's memory orchestration and is unloaded afterwards.
    fake.set_loaded([])  # the ask chat auto-loads the model, then it is freed
    fake.chat_replies = ["1. Style or medium?\n2. Mood?\n3. Palette?"]
    engine = _make_ask_engine(tmp_path, client, worker)
    try:
        job = engine.submit(description="a fox in the snow")
        engine.start()
        assert wait_for_state(engine, job.id, JobState.WAITING_INPUT) == JobState.WAITING_INPUT
        got = engine.get(job.id)
        assert got.questions == ["Style or medium?", "Mood?", "Palette?"]
        assert got.questions_asked is True
        assert got.prompt == ""          # parked before any prompt was written
        assert worker.calls == []        # no image was made
        assert wait_for_run_done(engine)
        # The ask chat loaded qwen; the run freed it before ending.
        assert fake.unload_count("qwen") == 1
        assert fake.loaded_snapshot() == []
    finally:
        engine.stop()
        engine.store.close()


def test_answer_writes_from_description_and_answers(fake, client, worker, tmp_path):
    # One round, strictly: after the answer the job writes from the
    # description plus the answers and never asks again (exactly one ask chat).
    fake.set_loaded([])
    fake.chat_replies = ["1. Style?\n2. Mood?\n3. Palette?"]   # the ask reply
    fake.chat_response = "a prompt written with the answers"   # the write reply
    engine = _make_ask_engine(tmp_path, client, worker)
    try:
        job = engine.submit(description="a fox in the snow")
        engine.start()
        assert wait_for_state(engine, job.id, JobState.WAITING_INPUT) == JobState.WAITING_INPUT
        assert wait_for_run_done(engine)
        answered = engine.answer(job.id, ["watercolor", "calm", "cool tones"])
        assert answered.state == JobState.QUEUED
        assert wait_for_state(engine, job.id, JobState.DONE) == JobState.DONE
        got = engine.get(job.id)
        assert got.prompt == "a prompt written with the answers"
        assert got.questions_asked is True       # one round only
        kinds = _chat_kinds(fake)
        assert kinds.count("ask") == 1           # asked once, never twice
        assert kinds.count("write") == 1
        # The answers reached the write as the user's preferences.
        write_chat = next(r for r in fake.chat_requests
                          if r["messages"][0]["content"].startswith("You write prompts"))
        assert "watercolor" in write_chat["messages"][-1]["content"]
    finally:
        engine.stop()
        engine.store.close()


def test_answer_skip_writes_from_description_alone(fake, client, worker, tmp_path):
    # An empty answers list is the skip path: the job proceeds and the prompt
    # is written from the description alone (no Q/A block in the write).
    fake.set_loaded([])
    fake.chat_replies = ["1. Style?\n2. Mood?\n3. Palette?"]
    fake.chat_response = "a prompt written from the description"
    engine = _make_ask_engine(tmp_path, client, worker)
    try:
        job = engine.submit(description="a fox in the snow")
        engine.start()
        assert wait_for_state(engine, job.id, JobState.WAITING_INPUT) == JobState.WAITING_INPUT
        assert wait_for_run_done(engine)
        answered = engine.answer(job.id, [])
        assert answered.answers == []
        assert wait_for_state(engine, job.id, JobState.DONE) == JobState.DONE
        got = engine.get(job.id)
        assert got.prompt == "a prompt written from the description"
        write_chat = next(r for r in fake.chat_requests
                          if r["messages"][0]["content"].startswith("You write prompts"))
        # No answers block: the user turn is just the description.
        assert write_chat["messages"][-1]["content"] == "a fox in the snow"
    finally:
        engine.stop()
        engine.store.close()


def test_fail_open_writes_without_parking(fake, client, worker, tmp_path):
    # A broken question round fails open: a reply that never parses to 3-5
    # questions yields [], the job writes from the description and never
    # parks, and questions_asked is still True (the round was attempted).
    fake.set_loaded([])
    fake.chat_response = "just one question: what style?"   # parses to 1 question
    engine = _make_ask_engine(tmp_path, client, worker)
    try:
        job = engine.submit(description="a fox in the snow")
        engine.start()
        assert wait_for_state(engine, job.id, JobState.DONE) == JobState.DONE
        got = engine.get(job.id)
        assert got.questions == []            # no questions stored
        assert got.questions_asked is True    # the round was attempted
        assert got.prompt                     # written from the description
        kinds = _chat_kinds(fake)
        assert kinds.count("ask") == 2       # the ask + its one retry
        assert kinds.count("write") == 1
    finally:
        engine.stop()
        engine.store.close()


def test_midrun_ask_parks_and_frees_model(fake, client, worker, tmp_path):
    # Issue #4 invariant on the parked mid-run path: a job that asks while an
    # image generates reloads the prompt model, parks, and the reloaded model
    # is freed before the run ends (nothing is left in memory).
    fake.set_loaded([])  # recorded=[] so the end-of-run restore is trivial
    fake.chat_replies = ["1. Style?\n2. Mood?\n3. Palette?"]
    engine = _make_ask_engine(tmp_path, client, worker)
    try:
        # A holds the run open while generating (the LLM is unloaded).
        job_a = engine.submit(prompt="a prompt that holds the run open", simulate="hang")
        engine.start()
        assert wait_for_state(engine, job_a.id, JobState.GENERATING) == JobState.GENERATING
        # B arrives mid-run and needs the question round.
        job_b = engine.submit(description="a fox crossing a snowy forest")
        # Finish A so B is processed mid-run.
        assert engine.cancel(job_a.id) is True
        # B asks mid-run and parks.
        assert wait_for_state(engine, job_b.id, JobState.WAITING_INPUT) == JobState.WAITING_INPUT
        got_b = engine.get(job_b.id)
        assert got_b.questions == ["Style?", "Mood?", "Palette?"]
        assert got_b.questions_asked is True
        assert got_b.prompt == ""             # parked before any prompt was written
        assert wait_for_run_done(engine)
        # The model the mid-run ask reloaded is freed (issue #4 invariant).
        assert fake.unload_count("qwen") == 1
        assert "qwen" not in fake.loaded_snapshot()
    finally:
        engine.stop()
        engine.store.close()


def test_stop_during_parked_midrun_ask_requeues(fake, client, worker, tmp_path):
    # Issue #4 item 1: a stop that lands while the parked mid-run ask waits
    # for a quiet window does not fail the job. It goes back to QUEUED with
    # its questions kept, so the next start writes from the description.
    fake.set_loaded(["qwen"])
    fake.chat_replies = ["1. Style?\n2. Mood?\n3. Palette?"]
    engine = _make_ask_engine(tmp_path, client, worker, max_wait=5.0)
    try:
        job_a = engine.submit(prompt="a prompt that holds the run open", simulate="hang")
        engine.start()
        assert wait_for_state(engine, job_a.id, JobState.GENERATING) == JobState.GENERATING
        job_b = engine.submit(description="a fox crossing a snowy forest")
        # oMLX never goes quiet, so B's post-ask cleanup waits.
        fake.active_requests = 1
        assert engine.cancel(job_a.id) is True
        # B asks mid-run and parks (WAITING_INPUT) before the cleanup wait.
        assert wait_for_state(engine, job_b.id, JobState.WAITING_INPUT) == JobState.WAITING_INPUT
        # Stop while the cleanup quiet wait is still waiting.
        stopper = threading.Thread(target=engine.stop)
        stopper.start()
        assert wait_for(lambda: engine._stop_event.is_set(), timeout=5)
        stopper.join(timeout=10)
        # B went back to QUEUED: not failed, not left parked.
        assert wait_for_state(engine, job_b.id, JobState.QUEUED) == JobState.QUEUED
        got = engine.get(job_b.id)
        assert got.questions_asked is True    # the round is not repeated
        assert got.questions                  # the questions are kept
    finally:
        engine.stop()
        fake.active_requests = 0
        engine.store.close()


def test_cancel_parked_job(fake, client, worker, tmp_path):
    # A parked job is non-terminal: cancel works on it like on a queued job.
    fake.set_loaded([])
    fake.chat_replies = ["1. Style?\n2. Mood?\n3. Palette?"]
    engine = _make_ask_engine(tmp_path, client, worker)
    try:
        job = engine.submit(description="a fox in the snow")
        engine.start()
        assert wait_for_state(engine, job.id, JobState.WAITING_INPUT) == JobState.WAITING_INPUT
        assert wait_for_run_done(engine)
        assert engine.cancel(job.id) is True
        assert engine.get(job.id).state == JobState.CANCELLED
    finally:
        engine.stop()
        engine.store.close()


def test_delete_parked_job(fake, client, worker, tmp_path):
    # A parked job is not saved, so delete is allowed on it.
    fake.set_loaded([])
    fake.chat_replies = ["1. Style?\n2. Mood?\n3. Palette?"]
    engine = _make_ask_engine(tmp_path, client, worker)
    try:
        job = engine.submit(description="a fox in the snow")
        engine.start()
        assert wait_for_state(engine, job.id, JobState.WAITING_INPUT) == JobState.WAITING_INPUT
        assert wait_for_run_done(engine)
        engine.delete(job.id)
        assert engine.get(job.id) is None
    finally:
        engine.stop()
        engine.store.close()


def test_ask_disabled_writes_without_asking(fake, client, worker, tmp_path):
    # ask_questions = false: no question round, a normal single write.
    fake.set_loaded([])
    fake.chat_response = "a prompt written without questions"
    engine = _make_ask_engine(tmp_path, client, worker, ask_questions=False)
    try:
        job = engine.submit(description="a fox in the snow")
        engine.start()
        assert wait_for_state(engine, job.id, JobState.DONE) == JobState.DONE
        got = engine.get(job.id)
        assert got.questions == []
        assert got.questions_asked is False
        assert got.prompt == "a prompt written without questions"
        assert _chat_kinds(fake) == ["write"]   # exactly one chat, no ask
    finally:
        engine.stop()
        engine.store.close()


def test_edit_job_never_asks(fake, client, worker, tmp_path):
    # A change/edit job keeps its instruction and never asks, even with the
    # question round on (edit jobs are excluded by _needs_ask).
    fake.set_loaded([])
    fake.chat_response = "an edited prompt"
    engine = _make_ask_engine(tmp_path, client, worker)
    try:
        source = engine.submit(prompt="a base prompt")
        edit_job = engine.change(source.id, "make it colder")
        engine.start()
        assert wait_for_state(engine, edit_job.id, JobState.DONE) == JobState.DONE
        got = engine.get(edit_job.id)
        assert got.questions == []
        assert got.questions_asked is False
        assert _chat_kinds(fake) == ["edit"]    # edited, never asked
    finally:
        engine.stop()
        engine.store.close()


def test_parked_job_survives_restart(fake, client, worker, tmp_path):
    # waiting_input is not recoverable: a parked job is left exactly as it is
    # across a restart -- questions and all -- neither re-queued nor failed.
    fake.set_loaded([])
    fake.chat_replies = ["1. Style?\n2. Mood?\n3. Palette?"]
    engine = _make_ask_engine(tmp_path, client, worker)
    job = engine.submit(description="a fox in the snow")
    engine.start()
    assert wait_for_state(engine, job.id, JobState.WAITING_INPUT) == JobState.WAITING_INPUT
    assert wait_for_run_done(engine)
    engine.stop()
    engine.store.close()

    engine2 = _make_ask_engine(tmp_path, client, worker)
    try:
        assert list(engine2._queue) == []      # not re-queued
        got = engine2.get(job.id)
        assert got is not None
        assert got.state == JobState.WAITING_INPUT   # not failed
        assert got.questions == ["Style?", "Mood?", "Palette?"]
        assert got.questions_asked is True
    finally:
        engine2.stop()
        engine2.store.close()