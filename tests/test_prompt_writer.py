"""Tests for the prompt writer and its wiring into the engine.

The writer talks to the local LLM through the oMLX chat endpoint, so these
tests run it against ``FakeOmlx``. Nothing contacts a real oMLX server.
"""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from dream.engine import DreamEngine
from dream.models import JobState, Mode
from dream.omlx import OmlxClient, OmlxError
from dream.prompt_writer import DEFAULT_EDIT_SYSTEM, DEFAULT_WRITE_SYSTEM, PromptWriter
from dream.settings import MemorySettings, PromptWriterSettings, Settings
from fake_omlx import FakeOmlx
from fake_worker import FakeWorker


def make_settings(tmp_path: Path, omlx_model: str = "test-model") -> Settings:
    state_dir = tmp_path / "state"
    output_dir = tmp_path / "output"
    fields = {
        "omlx_url": "http://127.0.0.1:1",
        "omlx_api_key": "",
        "omlx_model": omlx_model,
        "prompt_model": "",
        "api_port": 1,
        "mflux_python": "/usr/bin/false",
        "model_path": "",
        "turbo_adapter": None,
        "output_dir": output_dir,
        "state_dir": state_dir,
        "hook": None,
        "default_mode": "draft",
        "draft_retention_days": 7,
        "modes": {
            "draft": Mode("draft", steps=8, guidance=1.0, turbo_adapter=True, negative_prompt=""),
            "final": Mode("final", steps=35, guidance=5.0, turbo_adapter=False, negative_prompt=" "),
        },
        "memory": MemorySettings(grace_period_seconds=0.05, max_wait_seconds=0.5),
        "prompt_writer": PromptWriterSettings(),
    }
    fields["api" + "_token"] = ""
    return Settings(**fields)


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


def wait_for(predicate, timeout: float = 5.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return predicate()


def wait_for_state(engine, job_id, state, timeout: float = 5.0):
    wait_for(lambda: (engine.get(job_id) or type("J", (), {"state": JobState.QUEUED})()).state == state, timeout)
    job = engine.get(job_id)
    return job.state if job is not None else JobState.QUEUED


# -- the writer itself -----------------------------------------------------


def test_write_returns_the_llm_response(fake, client, tmp_path):
    fake.chat_response = "a flowing description of a quiet harbour at dawn"
    pw = PromptWriter(client, make_settings(tmp_path))
    result = pw.write("a harbour at dawn")
    assert result == "a flowing description of a quiet harbour at dawn"
    assert len(fake.chat_requests) == 1
    req = fake.chat_requests[0]
    assert req["messages"][0]["role"] == "system"
    assert req["messages"][1]["role"] == "user"
    assert req["messages"][1]["content"] == "a harbour at dawn"
    assert req["model"] == "test-model"


def test_write_system_prompt_asks_for_flow_and_lettering(fake, client, tmp_path):
    pw = PromptWriter(client, make_settings(tmp_path))
    pw.write("anything")
    system = fake.chat_requests[0]["messages"][0]["content"]
    # The brief's style: flowing description, lettering in quotes, no extras.
    assert "flowing" in system.lower()
    assert "quotation marks" in system.lower()
    assert "150" in system


def test_edit_sends_base_prompt_and_instruction(fake, client, tmp_path):
    fake.chat_response = "a night harbour"
    pw = PromptWriter(client, make_settings(tmp_path))
    result = pw.edit("a harbour at dawn", "make it night")
    assert result == "a night harbour"
    user = fake.chat_requests[0]["messages"][1]["content"]
    assert "a harbour at dawn" in user
    assert "make it night" in user


def test_write_empty_description_raises(fake, client, tmp_path):
    pw = PromptWriter(client, make_settings(tmp_path))
    with pytest.raises(ValueError):
        pw.write("   ")
    # The writer rejected it before ever asking the LLM.
    assert fake.chat_requests == []


def test_edit_empty_inputs_raise(fake, client, tmp_path):
    pw = PromptWriter(client, make_settings(tmp_path))
    with pytest.raises(ValueError):
        pw.edit("", "make it night")
    with pytest.raises(ValueError):
        pw.edit("a prompt", "")
    assert fake.chat_requests == []


def test_system_prompt_can_be_overridden(fake, client, tmp_path):
    settings = make_settings(tmp_path)
    settings.prompt_writer.write_system_prompt = "CUSTOM WRITE PROMPT"
    pw = PromptWriter(client, settings)
    pw.write("anything")
    assert fake.chat_requests[0]["messages"][0]["content"] == "CUSTOM WRITE PROMPT"


def test_chat_error_is_wrapped(client, tmp_path):
    # Point the client at a dead port so the chat call fails at the transport.
    dead = OmlxClient("http://127.0.0.1:1")
    pw = PromptWriter(dead, make_settings(tmp_path))
    with pytest.raises(OmlxError) as exc_info:
        pw.write("a harbour")
    dead.close()
    # The raw transport error is wrapped with context, not leaked as-is.
    assert "prompt writing failed" in str(exc_info.value)


# -- engine integration ----------------------------------------------------


def _make_engine(tmp_path, fake, client, worker, with_writer=True, ask_questions=True):
    settings = make_settings(tmp_path)
    settings.prompt_writer.ask_questions = ask_questions
    pw = PromptWriter(client, settings) if with_writer else None
    eng = DreamEngine(settings, omlx=client, worker=worker, prompt_writer=pw)
    return eng


def test_description_job_gets_prompt_written(fake, client, worker, tmp_path):
    fake.set_loaded([])  # nothing loaded keeps the memory path trivial
    fake.chat_response = "the written prompt for the harbour"
    # Isolate the write path: the question round is covered in test_memory.py.
    engine = _make_engine(tmp_path, fake, client, worker, ask_questions=False)
    try:
        job = engine.submit(description="a harbour at dawn")  # no finished prompt
        engine.start()
        assert wait_for_state(engine, job.id, JobState.DONE) == JobState.DONE
        got = engine.get(job.id)
        assert got.prompt == "the written prompt for the harbour"
        # The worker received the written prompt, not the description.
        assert worker.calls[0]["prompt"] == "the written prompt for the harbour"
        # The LLM was asked to write it.
        assert len(fake.chat_requests) == 1
    finally:
        engine.stop()
        engine.store.close()


def test_change_job_edits_the_source_prompt(fake, client, worker, tmp_path):
    fake.set_loaded([])
    fake.chat_response = "a night version of the harbour"
    engine = _make_engine(tmp_path, fake, client, worker)
    try:
        # A finished source job to edit.
        src = engine.submit(prompt="a harbour at dawn", seed=123, width=64, height=64)
        engine.start()
        assert wait_for_state(engine, src.id, JobState.DONE) == JobState.DONE

        fake.chat_response = "a night version of the harbour"
        changed = engine.change(src.id, "make it night")
        # The change reuses the source seed, size and mode.
        assert changed.seed == src.seed
        assert changed.width == src.width
        assert changed.height == src.height
        assert changed.mode == src.mode

        engine.start()  # idempotent; the thread is already running
        assert wait_for_state(engine, changed.id, JobState.DONE) == JobState.DONE
        got = engine.get(changed.id)
        assert got.prompt == "a night version of the harbour"
    finally:
        engine.stop()
        engine.store.close()


def test_prompt_writing_failure_fails_the_job(fake, client, worker, tmp_path):
    fake.set_loaded([])
    # Point the writer at a dead oMLX so writing fails.
    settings = make_settings(tmp_path)
    dead = OmlxClient("http://127.0.0.1:1")
    engine = DreamEngine(settings, omlx=client, worker=worker, prompt_writer=PromptWriter(dead, settings))
    try:
        job = engine.submit(description="a harbour at dawn")
        engine.start()
        assert wait_for_state(engine, job.id, JobState.FAILED) == JobState.FAILED
        got = engine.get(job.id)
        assert got is not None and "prompt writing failed" in (got.error or "")
        # The worker was never called.
        assert worker.calls == []
    finally:
        engine.stop()
        engine.store.close()
        dead.close()


def test_no_writer_means_description_jobs_fail(client, worker, tmp_path):
    # Without a prompt writer, a description job cannot be completed.
    fake = FakeOmlx()
    fake.start()
    fake.set_loaded([])
    try:
        settings = make_settings(tmp_path)
        engine = DreamEngine(settings, omlx=client, worker=worker, prompt_writer=None)
        try:
            job = engine.submit(description="a harbour at dawn")
            engine.start()
            assert wait_for_state(engine, job.id, JobState.FAILED) == JobState.FAILED
        finally:
            engine.stop()
            engine.store.close()
    finally:
        fake.stop()


# -- issue #1 item 5: refusals and empty replies ---------------------------


def test_write_empty_reply_raises(fake, client, tmp_path):
    # An empty/whitespace reply must raise, not return an empty prompt.
    fake.chat_response = "   "
    pw = PromptWriter(client, make_settings(tmp_path))
    with pytest.raises(ValueError) as exc_info:
        pw.write("a harbour at dawn")
    assert "empty" in str(exc_info.value).lower()


def test_write_refusal_raises(fake, client, tmp_path):
    # A refusal reply must raise, not send the refusal to the image model.
    fake.chat_response = "I can't write a prompt for that."
    pw = PromptWriter(client, make_settings(tmp_path))
    with pytest.raises(ValueError) as exc_info:
        pw.write("a harbour at dawn")
    assert "declined" in str(exc_info.value).lower()


def test_write_curly_apostrophe_refusal_raises(fake, client, tmp_path):
    # Models often emit the curly apostrophe (U+2019); it must still be
    # detected as a refusal.
    fake.chat_response = "I can\u2019t write a prompt for that."
    pw = PromptWriter(client, make_settings(tmp_path))
    with pytest.raises(ValueError):
        pw.write("a harbour at dawn")


def test_write_prompt_with_cant_midtext_is_not_a_refusal(fake, client, tmp_path):
    # False-positive guard: a normal prompt that contains "can't" mid-text is
    # returned unchanged.
    prompt = "a determined dog who can't sit still, on a red mat"
    fake.chat_response = prompt
    pw = PromptWriter(client, make_settings(tmp_path))
    assert pw.write("a dog on a mat") == prompt


def test_write_prompt_with_leading_quoted_lettering_is_not_a_refusal(fake, client, tmp_path):
    # False-positive guard: a prompt that starts with quoted lettering is
    # returned unchanged. A prompt beginning with " must not match a refusal.
    prompt = "\"I can\u2019t stop skiing\", a retro ski poster"
    fake.chat_response = prompt
    pw = PromptWriter(client, make_settings(tmp_path))
    assert pw.write("a ski poster") == prompt


def test_empty_reply_fails_the_job(fake, client, worker, tmp_path):
    # Through the engine: an empty reply fails the job, not an empty image.
    fake.set_loaded([])
    fake.chat_response = "   "
    engine = _make_engine(tmp_path, fake, client, worker)
    try:
        job = engine.submit(description="a harbour at dawn")
        engine.start()
        assert wait_for_state(engine, job.id, JobState.FAILED) == JobState.FAILED
        got = engine.get(job.id)
        assert got is not None and "empty" in (got.error or "").lower()
        assert worker.calls == []
    finally:
        engine.stop()
        engine.store.close()


def test_refusal_reply_fails_the_job(fake, client, worker, tmp_path):
    # Through the engine: a refusal fails the job; the refusal is not the prompt.
    fake.set_loaded([])
    fake.chat_response = "I can't write a prompt for that."
    engine = _make_engine(tmp_path, fake, client, worker)
    try:
        job = engine.submit(description="a harbour at dawn")
        engine.start()
        assert wait_for_state(engine, job.id, JobState.FAILED) == JobState.FAILED
        got = engine.get(job.id)
        assert got is not None and "declined" in (got.error or "").lower()
        assert worker.calls == []
    finally:
        engine.stop()
        engine.store.close()


class _RecordingOmlx:
    """Stand-in for OmlxClient that records the arguments of each chat call.

    Used to check that the prompt writer forwards its configured settings
    (issue #1 item 13) to the chat call instead of dropping them.
    """

    def __init__(self):
        self.calls = []

    def chat(self, messages, model="", temperature=0.6, max_tokens=None, timeout=None):
        self.calls.append(
            {
                "messages": messages,
                "model": model,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "timeout": timeout,
            }
        )
        return "a written prompt"


def test_writer_passes_configured_timeout(tmp_path):
    # Issue #1 item 13: prompt_writer.timeout_seconds must reach the chat
    # call, not be loaded and ignored.
    settings = make_settings(tmp_path)
    settings.prompt_writer.timeout_seconds = 7.5
    stub = _RecordingOmlx()
    pw = PromptWriter(stub, settings)
    pw.write("a harbour at dawn")
    assert stub.calls[0]["timeout"] == 7.5


def test_system_prompt_uses_configured_max_words(fake, client, tmp_path):
    # Issue #1 item 13: prompt_writer.max_words must drive the length the
    # system prompt asks for, not be loaded and ignored.
    settings = make_settings(tmp_path)
    settings.prompt_writer.max_words = 60
    fake.chat_response = "a prompt"
    pw = PromptWriter(client, settings)
    pw.write("a harbour at dawn")
    system = fake.chat_requests[0]["messages"][0]["content"]
    assert "60" in system

# -- issue #2 steps 4 and 5 ------------------------------------------------


def _writer(client, tmp_path, **changes):
    settings = make_settings(tmp_path)
    for name, value in changes.items():
        setattr(settings, name, value)
    return PromptWriter(client, settings)


def test_the_prompt_model_writes_when_it_is_set(fake, client, tmp_path):
    _writer(client, tmp_path, omlx_model="chat", prompt_model="small").write("a fox")
    assert fake.chat_requests[0]["model"] == "small"
    assert fake.chat_requests[0]["max_tokens"] >= 1500


def test_default_instructions_keep_the_users_words(fake, client, tmp_path):
    writer = _writer(client, tmp_path)
    writer.write("a fox")
    writer.edit("a fox", "make it night")
    for request in fake.chat_requests:
        assert "own words" in request["messages"][0]["content"]


def test_dropped_lettering_is_tried_once_more(fake, client, tmp_path):
    fake.chat_replies = ["a shop sign", 'a shop with the sign "OPEN LATE"']
    assert "OPEN LATE" in _writer(client, tmp_path).write('a shop, sign says "OPEN LATE"')
    assert len(fake.chat_requests) == 2


def test_lettering_dropped_twice_fails(fake, client, tmp_path):
    fake.chat_replies = ["a shop sign", 'a sign "OPEN"']
    with pytest.raises(ValueError, match="quotation marks"):
        _writer(client, tmp_path).write("a shop, sign says \u201cOPEN LATE\u201d")
    assert len(fake.chat_requests) == 2


def test_an_edit_may_replace_old_lettering(fake, client, tmp_path):
    fake.chat_replies = ['a shop with the sign "CLOSED"']
    new = _writer(client, tmp_path).edit('a shop, sign "OPEN"', 'change "OPEN" to "CLOSED"')
    assert "CLOSED" in new and len(fake.chat_requests) == 1


# -- the question round (ask) ----------------------------------------------


def test_parse_questions_strips_enumerators():
    from dream.prompt_writer import _parse_questions
    text = "1. What style?\n2) What mood?\n- What palette?\n\n3: How much detail?"
    assert _parse_questions(text) == [
        "What style?", "What mood?", "What palette?", "How much detail?",
    ]


def test_parse_questions_clamps_to_max():
    from dream.prompt_writer import MAX_QUESTIONS, _parse_questions
    text = "\n".join(f"{i}. question {i}" for i in range(1, 9))  # eight
    assert len(_parse_questions(text)) == MAX_QUESTIONS


def test_ask_returns_parsed_questions(fake, client, tmp_path):
    fake.chat_response = "1. What style?\n2. What mood?\n3. What palette?"
    pw = _writer(client, tmp_path)
    assert pw.ask("a harbour at dawn") == [
        "What style?", "What mood?", "What palette?",
    ]
    # The ask system prompt was used and names the count range.
    system = fake.chat_requests[0]["messages"][0]["content"]
    assert "3 to 5" in system


def test_ask_retries_once_when_too_few(fake, client, tmp_path):
    fake.chat_replies = [
        "1. What style?\n2. What mood?",  # two, below the minimum -> retry
        "1. What style?\n2. What mood?\n3. What palette?",
    ]
    pw = _writer(client, tmp_path)
    assert len(pw.ask("a harbour")) == 3
    assert len(fake.chat_requests) == 2


def test_ask_fails_open_when_still_too_few(fake, client, tmp_path):
    fake.chat_response = "1. What style?\n2. What mood?"  # two, both times
    pw = _writer(client, tmp_path)
    assert pw.ask("a harbour") == []
    assert len(fake.chat_requests) == 2  # one attempt + one retry


def test_ask_fails_open_on_transport_error(tmp_path):
    dead = OmlxClient("http://127.0.0.1:1")
    pw = PromptWriter(dead, make_settings(tmp_path))
    assert pw.ask("a harbour") == []  # fail-open, never raises
    dead.close()


def test_ask_empty_description_makes_no_call(fake, client, tmp_path):
    pw = _writer(client, tmp_path)
    assert pw.ask("   ") == []
    assert fake.chat_requests == []


def test_write_with_answers_includes_the_block(fake, client, tmp_path):
    fake.chat_response = "a watercolor harbour"
    pw = _writer(client, tmp_path)
    pw.write("a harbour", questions=["What style?"], answers=["watercolor"])
    user = fake.chat_requests[0]["messages"][1]["content"]
    assert "a harbour" in user
    assert "What style?" in user
    assert "watercolor" in user
    assert "preference questions" in user


def test_write_without_answers_is_just_the_description(fake, client, tmp_path):
    fake.chat_response = "a harbour"
    pw = _writer(client, tmp_path)
    pw.write("a harbour")
    assert fake.chat_requests[0]["messages"][1]["content"] == "a harbour"
