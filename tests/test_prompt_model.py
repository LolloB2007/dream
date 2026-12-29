"""Issue #2: a separate, smaller model writes the prompts.

Every test checks the order of the calls to oMLX. The fake refuses to load a
second model next to another one, and each image records what is loaded.
"""

from __future__ import annotations

import json
import time

import pytest

from conftest import build_settings
from dream.content_rule import REFUSED, UNCHECKED
from dream.engine import DreamEngine
from dream.models import JobState
from dream.omlx import OmlxClient
from dream.prompt_writer import PromptWriter
from fake_omlx import FakeOmlx
from fake_worker import FakeWorker

LOAD_CHAT, UNLOAD_CHAT = ("load", "chat"), ("unload", "chat")
LOAD_SMALL, WRITE, UNLOAD_SMALL = ("load", "small"), ("chat", "small"), ("unload", "small")
IMAGE = ("image", "")


def wait_for(predicate, timeout=8.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return predicate()


class Bench:
    """An engine with fakes, and one log of model calls and images."""

    def __init__(self, tmp_path, *, prompt_model="small", loaded=("chat",), max_wait=3.0):
        self.fake = FakeOmlx()
        self.fake.start()
        self.fake.set_loaded(list(loaded))
        self.client = OmlxClient(self.fake.base_url)
        self.client.busy_retry_interval = 0.01
        self.loaded_during_images: list[list[str]] = []
        bench = self

        class Worker(FakeWorker):
            def run(self, spec, **kwargs):
                bench.fake.call_log.append(IMAGE)
                bench.loaded_during_images.append(bench.fake.loaded_snapshot())
                return super().run(spec, **kwargs)

        # The question round is off here: these tests pin the prompt-model
        # memory orchestration and the content rule with scripted chat
        # replies; the question round is covered in test_memory.py.
        self.settings = build_settings(
            tmp_path, grace=0.05, max_wait=max_wait, prompt_model=prompt_model,
            ask_questions=False,
        )
        self.settings.omlx_model = "chat"
        self.worker = Worker(hang_timeout=10.0)
        self.engine = self.new_engine()

    def new_engine(self):
        return DreamEngine(
            self.settings, omlx=self.client, worker=self.worker,
            prompt_writer=PromptWriter(self.client, self.settings),
        )

    def state(self, job):
        return self.engine.get(job.id).state

    def finish(self, *jobs):
        self.engine.start()
        assert wait_for(lambda: all(self.state(j).is_terminal for j in jobs))
        assert wait_for(lambda: not self.engine._state_file.exists())

    @property
    def log(self):
        return self.fake.call_log

    def close(self):
        self.engine.stop()
        self.engine.store.close()
        self.client.close()
        self.fake.stop()
        # True in every test of this file.
        assert all(loaded == [] for loaded in self.loaded_during_images)
        assert self.fake.double_load_violations == []


@pytest.fixture
def bench(tmp_path):
    b = Bench(tmp_path)
    yield b
    b.close()


# -- the exact order -------------------------------------------------------


def test_one_description(bench):
    job = bench.engine.submit(description="a fox")
    bench.finish(job)
    assert bench.state(job) == JobState.DONE
    assert bench.log == [UNLOAD_CHAT, LOAD_SMALL, WRITE, UNLOAD_SMALL, IMAGE, LOAD_CHAT]


def test_three_queued_descriptions(bench):
    jobs = [bench.engine.submit(description=f"a fox {i}") for i in range(3)]
    bench.finish(*jobs)
    assert bench.log == [
        UNLOAD_CHAT, LOAD_SMALL, WRITE, WRITE, WRITE, UNLOAD_SMALL,
        IMAGE, IMAGE, IMAGE, LOAD_CHAT,
    ]


def test_descriptions_and_finished_prompts(bench):
    jobs = [
        bench.engine.submit(prompt="a finished prompt"),
        bench.engine.submit(description="a fox"),
        bench.engine.submit(prompt="another finished prompt"),
    ]
    bench.finish(*jobs)
    assert bench.log == [
        UNLOAD_CHAT, LOAD_SMALL, WRITE, UNLOAD_SMALL, IMAGE, IMAGE, IMAGE, LOAD_CHAT,
    ]


def test_finished_prompts_never_load_the_prompt_model(bench):
    job = bench.engine.submit(prompt="a finished prompt")
    bench.finish(job)
    assert bench.log == [UNLOAD_CHAT, IMAGE, LOAD_CHAT]


def test_a_description_that_arrives_mid_run(bench):
    first = bench.engine.submit(prompt="holds the run open", simulate="hang")
    bench.engine.start()
    assert wait_for(lambda: bench.state(first) == JobState.GENERATING)
    second = bench.engine.submit(description="a fox")
    bench.engine.cancel(first.id)
    bench.finish(second)
    assert bench.state(second) == JobState.DONE
    assert bench.log == [
        UNLOAD_CHAT, IMAGE, LOAD_SMALL, WRITE, UNLOAD_SMALL, IMAGE, LOAD_CHAT,
    ]


def test_mid_run_a_chat_model_loaded_by_someone_else_goes_first(bench):
    first = bench.engine.submit(prompt="holds the run open", simulate="hang")
    bench.engine.start()
    assert wait_for(lambda: bench.state(first) == JobState.GENERATING)
    second = bench.engine.submit(description="a fox")
    bench.fake.set_loaded(["chat"])
    bench.engine.cancel(first.id)
    bench.finish(second)
    assert bench.log == [
        UNLOAD_CHAT, IMAGE, UNLOAD_CHAT, LOAD_SMALL, WRITE, UNLOAD_SMALL, IMAGE, LOAD_CHAT,
    ]


def test_a_prompt_model_that_was_loaded_before_is_restored(tmp_path):
    bench = Bench(tmp_path, loaded=["small"])
    bench.finish(bench.engine.submit(description="a fox"))
    assert bench.fake.loaded_snapshot() == ["small"]
    bench.close()


def test_nothing_loaded_before_means_nothing_loaded_after(tmp_path):
    bench = Bench(tmp_path, loaded=[])
    bench.finish(bench.engine.submit(description="a fox"))
    assert bench.fake.loaded_snapshot() == []
    bench.close()


def test_without_a_prompt_model_the_order_stays_as_it_was(tmp_path):
    bench = Bench(tmp_path, prompt_model="")
    bench.finish(bench.engine.submit(description="a fox"))
    assert bench.log == [("chat", "chat"), UNLOAD_CHAT, IMAGE, LOAD_CHAT]
    bench.close()


# -- failures, cancels, stops and crashes ----------------------------------


def test_a_failed_write_still_unloads_and_restores(bench):
    bench.fake.chat_response = ""
    job = bench.engine.submit(description="a fox")
    bench.finish(job)
    assert bench.state(job) == JobState.FAILED
    assert bench.log == [UNLOAD_CHAT, LOAD_SMALL, WRITE, UNLOAD_SMALL, LOAD_CHAT]


def test_no_memory_for_the_prompt_model(bench):
    bench.fake.too_big.add("small")
    job = bench.engine.submit(description="a fox")
    finished = bench.engine.submit(prompt="a finished prompt")
    bench.finish(job, finished)
    assert "not enough free memory" in bench.engine.get(job.id).error
    assert bench.state(finished) == JobState.DONE
    assert bench.fake.load_count("small") == 1  # not retried
    assert bench.fake.loaded_snapshot() == ["chat"]


def test_no_memory_for_the_prompt_model_mid_run(bench):
    first = bench.engine.submit(prompt="holds the run open", simulate="hang")
    bench.engine.start()
    assert wait_for(lambda: bench.state(first) == JobState.GENERATING)
    bench.fake.too_big.add("small")
    second = bench.engine.submit(description="a fox")
    bench.engine.cancel(first.id)
    bench.finish(second)
    assert "not enough free memory" in bench.engine.get(second.id).error
    assert bench.fake.loaded_snapshot() == ["chat"]


def test_cancel_while_the_prompt_is_written(bench):
    job = bench.engine.submit(description="a fox")
    bench.fake.on_chat = lambda _body: bench.engine.cancel(job.id)
    bench.finish(job)
    assert bench.state(job) == JobState.CANCELLED
    assert bench.fake.loaded_snapshot() == ["chat"]
    assert IMAGE not in bench.log


def test_stop_while_prompts_are_written_keeps_the_queue(bench):
    jobs = [bench.engine.submit(description=f"a fox {i}") for i in range(3)]
    bench.fake.on_chat = lambda _body: bench.engine._stop_event.set()
    bench.engine.start()
    assert wait_for(lambda: WRITE in bench.log)
    assert bench.engine.stop()
    assert [bench.state(j) for j in jobs] == [JobState.QUEUED] * 3
    assert bench.log == [UNLOAD_CHAT, LOAD_SMALL, WRITE, UNLOAD_SMALL, LOAD_CHAT]


def test_a_busy_prompt_model_is_neither_unloaded_nor_joined(tmp_path):
    bench = Bench(tmp_path, max_wait=0.4)

    def someone_else_uses_it(_body):
        bench.fake.active_requests = 1

    bench.fake.on_chat = someone_else_uses_it
    job = bench.engine.submit(description="a fox")
    bench.engine.start()
    assert wait_for(lambda: bench.state(job) == JobState.FAILED)
    time.sleep(1.0)
    assert bench.fake.loaded_snapshot() == ["small"]
    assert json.loads(bench.engine._state_file.read_text())["recorded_models"] == ["chat"]
    # The next run cleans up and restores the chat model, not the small one.
    bench.fake.on_chat, bench.fake.active_requests = None, 0
    bench.finish(bench.engine.submit(prompt="a finished prompt"))
    assert bench.fake.loaded_snapshot() == ["chat"]
    bench.close()


def test_a_crash_with_the_prompt_model_loaded(bench):
    bench.engine._state_file.write_text(json.dumps({
        "run_active": True, "recorded_models": ["chat"], "worker_pid": 0,
        "worker_started_at": 0.0, "prompt_model": "small",
    }))
    bench.fake.set_loaded(["small"])
    bench.engine.store.close()
    bench.engine = bench.new_engine()
    assert bench.log == [UNLOAD_SMALL, LOAD_CHAT]
    assert not bench.engine._state_file.exists()


def test_the_prompt_model_is_on_disk_before_it_is_loaded(bench):
    seen = []
    bench.fake.on_chat = lambda _body: seen.append(
        json.loads(bench.engine._state_file.read_text())["prompt_model"]
    )
    bench.finish(bench.engine.submit(description="a fox"))
    assert seen == ["small"]


# -- the content rule in the engine ----------------------------------------


def test_a_clear_case_is_refused_without_touching_a_model(bench):
    job = bench.engine.submit(prompt="a naked child")
    assert job.state == JobState.FAILED and job.error == REFUSED
    assert bench.log == []


def test_a_finished_prompt_is_judged_and_then_made(bench):
    bench.fake.chat_replies = ["ALLOW"]
    job = bench.engine.submit(prompt="a nude woman, oil painting")
    bench.finish(job)
    assert bench.state(job) == JobState.DONE
    assert bench.log == [UNLOAD_CHAT, LOAD_SMALL, WRITE, UNLOAD_SMALL, IMAGE, LOAD_CHAT]


@pytest.mark.parametrize("answer, error", [
    ("REFUSE", REFUSED), ("I am not sure", UNCHECKED), ("ALLOW or REFUSE", UNCHECKED),
])
def test_a_refusal_or_an_unclear_answer_makes_no_image(bench, answer, error):
    bench.fake.chat_replies = [answer]
    job = bench.engine.submit(prompt="a nude portrait of a famous actress")
    bench.finish(job)
    assert bench.engine.get(job.id).error.startswith(error)
    assert IMAGE not in bench.log and bench.fake.loaded_snapshot() == ["chat"]


def test_the_prompt_the_model_wrote_is_checked_too(bench):
    bench.fake.chat_replies = ["a naked teenager"]
    job = bench.engine.submit(description="something nice")
    bench.finish(job)
    assert bench.engine.get(job.id).error == REFUSED
    assert IMAGE not in bench.log


def test_a_change_is_checked_together_with_the_old_prompt(bench):
    source = bench.engine.submit(prompt="a girl on a beach")
    bench.finish(source)
    bench.log.clear()
    changed = bench.engine.change(source.id, "make her naked")
    assert changed.state == JobState.FAILED and changed.error == REFUSED
    assert bench.log == []


def test_the_rule_fails_closed_without_omlx(tmp_path):
    bench = Bench(tmp_path, loaded=[])
    bench.fake.stop()
    job = bench.engine.submit(prompt="a nude woman, oil painting")
    harmless = bench.engine.submit(prompt="a fox in the snow")
    bench.engine.start()
    assert wait_for(lambda: bench.state(harmless).is_terminal and bench.state(job).is_terminal)
    assert bench.engine.get(job.id).error.startswith(UNCHECKED)
    assert bench.state(harmless) == JobState.DONE
    bench.close()


def test_a_judged_prompt_is_not_judged_again_after_a_restart(bench):
    bench.fake.chat_replies = ["ALLOW"]
    job = bench.engine.submit(prompt="a nude woman, oil painting")
    bench.fake.on_chat = lambda _body: bench.engine._stop_event.set()
    bench.engine.start()
    assert wait_for(lambda: WRITE in bench.log)
    bench.engine.stop()
    bench.engine.store.close()
    bench.fake.on_chat = None
    bench.log.clear()
    bench.engine = bench.new_engine()
    bench.finish(job)
    assert bench.state(job) == JobState.DONE and WRITE not in bench.log


def test_memory_handling_off_loads_and_unloads_nothing(tmp_path):
    bench = Bench(tmp_path)
    bench.settings.memory.enabled = False
    bench.fake.set_loaded(["small"])
    job = bench.engine.submit(description="a fox")
    bench.engine.start()
    assert wait_for(lambda: bench.state(job) == JobState.DONE)
    assert bench.log == [WRITE, IMAGE]
    bench.loaded_during_images.clear()
    bench.close()
