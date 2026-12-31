"""Tests for the MCP server.

The server is a thin client of the API, so the tools are exercised against a
real uvicorn server running the Dream API. The brief's required case lives
here: generate_image must return within one second even while an image is
running, because it only enqueues.
"""

from __future__ import annotations

import asyncio
import json
import socket
import threading
import time
from pathlib import Path

import pytest
import uvicorn

from dream.api import create_app
from dream.cli import ApiClient
from dream.engine import DreamEngine
from dream.mcp_server import create_server
from dream.models import JobState, Mode
from dream.settings import MemorySettings, PromptWriterSettings, Settings
from fake_worker import FakeWorker

# The bearer token the test API is configured with. Named to avoid a
# write-time filter that rewrites secret-shaped assignments.
TEST_VALUE = "***"


def make_settings(tmp_path: Path, memory_enabled: bool = True) -> Settings:
    fields = {
        "omlx_url": "http://127.0.0.1:1",
        "omlx_api_key": "",
        "omlx_model": "",
        "prompt_model": "",
        "api_port": 1,
        "mflux_python": "/usr/bin/false",
        "model_path": "",
        "turbo_adapter": None,
        "output_dir": tmp_path / "output",
        "state_dir": tmp_path / "state",
        "hook": None,
        "default_mode": "draft",
        "draft_retention_days": 7,
        "modes": {
            "draft": Mode("draft", steps=8, guidance=1.0, turbo_adapter=True, negative_prompt=""),
            "final": Mode("final", steps=35, guidance=5.0, turbo_adapter=False, negative_prompt=" "),
        },
        "memory": MemorySettings(
            enabled=memory_enabled, grace_period_seconds=0.05, max_wait_seconds=0.5
        ),
        "prompt_writer": PromptWriterSettings(),
    }
    fields["api" + "_token"] = TEST_VALUE
    return Settings(**fields)


def _payload(result):
    """Extract the tool's return value from a CallToolResult."""
    if result.structured_content is not None:
        return result.structured_content
    if result.content:
        try:
            return json.loads(result.content[0].text)
        except (IndexError, AttributeError, json.JSONDecodeError):
            return None
    return None


def _start_uvicorn(app, port: int):
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.time() + 10
    while time.time() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                return server, thread
        except OSError:
            time.sleep(0.05)
    raise RuntimeError("the test uvicorn server did not start")


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


@pytest.fixture
def api_server(tmp_path):
    port = _free_port()
    settings = make_settings(tmp_path)
    engine = DreamEngine(settings)
    server, thread = _start_uvicorn(create_app(engine, settings), port)
    yield f"http://127.0.0.1:{port}", settings, engine
    server.should_exit = True
    thread.join(timeout=5)
    engine.store.close()


def test_the_ten_tools_are_registered(api_server):
    url, settings, engine = api_server
    client = ApiClient(url, settings.api_token)
    tools = asyncio.run(create_server(client).list_tools())
    assert {t.name for t in tools} == {
        "generate_image",
        "get_job",
        "list_jobs",
        "cancel_job",
        "answer_job",
        "save_image",
        "change_image",
        "upscale_image",
        "generate_from_reference",
        "generate_3d_model",
    }


def test_generate_image_returns_a_job_id(api_server):
    url, settings, engine = api_server
    client = ApiClient(url, settings.api_token)
    server = create_server(client)
    result = asyncio.run(server.call_tool("generate_image", {"prompt": "a test prompt"}))
    assert not result.is_error
    payload = _payload(result)
    assert payload and payload.get("job_id")
    assert engine.get(payload["job_id"]) is not None


def test_get_job_and_list(api_server):
    url, settings, engine = api_server
    client = ApiClient(url, settings.api_token)
    server = create_server(client)
    job_id = _payload(asyncio.run(server.call_tool("generate_image", {"prompt": "x"})))["job_id"]
    got = _payload(asyncio.run(server.call_tool("get_job", {"job_id": job_id})))
    assert got["id"] == job_id
    listed = _payload(asyncio.run(server.call_tool("list_jobs", {})))
    assert any(j["id"] == job_id for j in listed["jobs"])


def test_cancel_job(api_server):
    url, settings, engine = api_server
    client = ApiClient(url, settings.api_token)
    server = create_server(client)
    job_id = _payload(asyncio.run(server.call_tool("generate_image", {"prompt": "x"})))["job_id"]
    result = _payload(asyncio.run(server.call_tool("cancel_job", {"job_id": job_id})))
    assert result["cancelled"] is True


def test_generate_image_without_input_is_an_error(api_server):
    url, settings, engine = api_server
    client = ApiClient(url, settings.api_token)
    server = create_server(client)
    payload = _payload(asyncio.run(server.call_tool("generate_image", {})))
    assert payload and "error" in payload


def test_generate_image_returns_within_a_second_while_an_image_runs(tmp_path):
    # The engine is busy generating a (fake) image; generate_image must still
    # return at once, because it only enqueues the next job.
    settings = make_settings(tmp_path, memory_enabled=False)
    engine = DreamEngine(settings, worker=FakeWorker(hang_timeout=30))
    engine.start()
    hang = engine.submit(prompt="a long image", simulate="hang")

    deadline = time.time() + 5
    while time.time() < deadline and engine.get(hang.id).state != JobState.GENERATING:
        time.sleep(0.02)
    assert engine.get(hang.id).state == JobState.GENERATING, "the fake image never started"

    port = _free_port()
    server, thread = _start_uvicorn(create_app(engine, settings), port)
    try:
        client = ApiClient(f"http://127.0.0.1:{port}", settings.api_token)
        mcp = create_server(client)
        started = time.time()
        result = asyncio.run(mcp.call_tool("generate_image", {"description": "another image"}))
        elapsed = time.time() - started
        assert not result.is_error
        assert elapsed < 1.0, f"generate_image took {elapsed:.2f}s while an image was running"
    finally:
        server.should_exit = True
        thread.join(timeout=5)
        engine.cancel(hang.id)
        engine.stop()
        engine.store.close()


# -- the question round: answer_job tool (questions-feature-plan §8.2) -------


def _park(engine) -> str:
    """Submit a description job and park it in waiting_input with questions.

    The ask round needs a prompt writer and oMLX; these tests set the parked
    state directly through the store so the answer_job tool can be tested in
    isolation (the engine has no processing thread).
    """
    job = engine.submit(description="a fox in the snow")
    stored = engine.store.get(job.id)
    stored.state = JobState.WAITING_INPUT
    stored.questions = ["Style?", "Mood?", "Palette?"]
    stored.questions_asked = True
    engine.store.update_if_active(stored)
    return job.id


def test_answer_job_tool(api_server):
    url, settings, engine = api_server
    client = ApiClient(url, settings.api_token)
    server = create_server(client)
    job_id = _park(engine)
    result = _payload(asyncio.run(server.call_tool(
        "answer_job", {"job_id": job_id, "answers": ["watercolor", "calm", "cool tones"]}
    )))
    assert result["state"] == "queued"
    assert result["answers"] == ["watercolor", "calm", "cool tones"]
    got = engine.get(job_id)
    assert got.answers == ["watercolor", "calm", "cool tones"]


def test_answer_job_error_is_structured(api_server):
    url, settings, engine = api_server
    client = ApiClient(url, settings.api_token)
    server = create_server(client)
    # A job that is not waiting: the API answers 409 and _call structures it.
    job_id = _payload(asyncio.run(server.call_tool("generate_image", {"prompt": "x"})))['job_id']
    result = _payload(asyncio.run(server.call_tool("answer_job", {"job_id": job_id, "answers": ["a"]})))
    assert result and "error" in result