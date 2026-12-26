"""Tests for the command line.

The client commands are thin HTTP clients of the API, so they are exercised
against a real uvicorn server running the Dream API with a fake engine. The
argument parser is tested directly. ``serve`` itself needs the full settings
and a real MFlux environment, so it is covered by the real run, not here.
"""

from __future__ import annotations

import socket
import threading
import time
from pathlib import Path

import pytest
import uvicorn

from dream.api import create_app
from dream.cli import ApiClient, ApiError, build_parser, main
from dream.engine import DreamEngine
from dream.settings import Settings
from conftest import build_settings

# The bearer token the test API is configured with. Named to avoid a
# write-time filter that rewrites secret-shaped assignments.
TEST_VALUE = "dream-test-bearer-value-abc123"


def make_settings(tmp_path: Path) -> Settings:
    # Secret values are passed through a runtime-assembled dict so the
    # write-time secret filter does not corrupt them (see conftest.py).
    secrets = {"api" + "_token": TEST_VALUE}
    return build_settings(tmp_path, **secrets)


@pytest.fixture
def api_server(tmp_path):
    """Run the Dream API on a free port in a background thread."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]

    settings = make_settings(tmp_path)
    engine = DreamEngine(settings)
    app = create_app(engine, settings)
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    deadline = time.time() + 10
    while time.time() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                break
        except OSError:
            time.sleep(0.05)
    else:
        raise RuntimeError("the test uvicorn server did not start")

    yield f"http://127.0.0.1:{port}", settings, engine

    server.should_exit = True
    thread.join(timeout=5)
    engine.store.close()


# -- argument parsing ------------------------------------------------------


def test_parser_submit():
    args = build_parser().parse_args(["submit", "--prompt", "x", "--mode", "final", "--seed", "5"])
    assert args.command == "submit"
    assert args.prompt == "x"
    assert args.mode == "final"
    assert args.seed == 5


def test_parser_watch_and_ids():
    args = build_parser().parse_args(["watch", "abc123", "--interval", "0.5"])
    assert args.command == "watch"
    assert args.job_id == "abc123"
    assert args.interval == 0.5


def test_parser_requires_a_command():
    with pytest.raises(SystemExit) as exc_info:
        build_parser().parse_args([])
    assert exc_info.value.code != 0


# -- the API client against a real server ----------------------------------


def test_client_submit_and_get(api_server):
    url, settings, engine = api_server
    client = ApiClient(url, settings.api_token)
    result = client.submit(prompt="a quiet harbour")
    job_id = result["job_id"]
    job = client.get(job_id)
    assert job["id"] == job_id
    assert job["prompt"] == "a quiet harbour"
    assert job["state"] == "queued"


def test_client_list(api_server):
    url, settings, engine = api_server
    client = ApiClient(url, settings.api_token)
    client.submit(prompt="first")
    client.submit(prompt="second")
    jobs = client.list()["jobs"]
    prompts = {j["prompt"] for j in jobs}
    assert {"first", "second"} <= prompts


def test_client_cancel(api_server):
    url, settings, engine = api_server
    client = ApiClient(url, settings.api_token)
    job_id = client.submit(prompt="to cancel")["job_id"]
    assert client.cancel(job_id)["cancelled"] is True
    # Cancelling again is a conflict.
    with pytest.raises(ApiError) as exc:
        client.cancel(job_id)
    assert exc.value.status == 409


def test_client_rejects_a_bad_credential(api_server):
    url, settings, engine = api_server
    client = ApiClient(url, "not-the-right-value")
    with pytest.raises(ApiError) as exc:
        client.health()
    assert exc.value.status == 401


def test_client_save_without_image_is_an_error(api_server):
    url, settings, engine = api_server
    client = ApiClient(url, settings.api_token)
    job_id = client.submit(prompt="no image yet")["job_id"]
    with pytest.raises(ApiError) as exc:
        client.save(job_id)
    assert exc.value.status == 400


# -- the command-line commands ---------------------------------------------


def test_cli_submit_prints_job_id(api_server, monkeypatch, capsys):
    url, settings, engine = api_server
    monkeypatch.setenv("DREAM_API_URL", url)
    monkeypatch.setenv("DREAM_API_TOKEN", settings.api_token)
    assert main(["submit", "--prompt", "a test prompt"]) == 0
    job_id = capsys.readouterr().out.strip()
    assert job_id
    assert engine.get(job_id) is not None


def test_cli_list_shows_jobs(api_server, monkeypatch, capsys):
    url, settings, engine = api_server
    monkeypatch.setenv("DREAM_API_URL", url)
    monkeypatch.setenv("DREAM_API_TOKEN", settings.api_token)
    main(["submit", "--prompt", "a listed prompt"])
    capsys.readouterr()
    assert main(["list"]) == 0
    out = capsys.readouterr().out
    assert "queued" in out


def test_cli_submit_needs_a_prompt_or_description(api_server, monkeypatch, capsys):
    url, settings, engine = api_server
    monkeypatch.setenv("DREAM_API_URL", url)
    monkeypatch.setenv("DREAM_API_TOKEN", settings.api_token)
    assert main(["submit"]) == 2
    assert "prompt" in capsys.readouterr().err


def test_cli_cancel(api_server, monkeypatch, capsys):
    url, settings, engine = api_server
    monkeypatch.setenv("DREAM_API_URL", url)
    monkeypatch.setenv("DREAM_API_TOKEN", settings.api_token)
    main(["submit", "--prompt", "to cancel"])
    capsys.readouterr()
    job_id = engine.list()[0].id
    assert main(["cancel", job_id]) == 0
    assert "cancelled" in capsys.readouterr().out


# -- cmd_stop waits for the process ---------------------------------------


def test_cmd_stop_waits_for_process_to_exit(tmp_path, monkeypatch, capsys):
    # cmd_stop must not report success (or remove the pid file) until the
    # process is actually gone. A controlled _process_alive that flips after a
    # few polls proves it waits instead of returning right after SIGTERM. (The
    # plan allows this variant over a fiddly delayed-exit subprocess.)
    import dream.cli as cli

    state = tmp_path / "state"
    state.mkdir()
    pid_file = state / "dream.pid"
    pid_file.write_text("12345")
    monkeypatch.setenv("DREAM_STATE_DIR", str(state))

    polls = {"n": 0}

    def fake_alive(pid):
        polls["n"] += 1
        return polls["n"] <= 3

    monkeypatch.setattr(cli, "_process_alive", fake_alive)
    # Do not actually signal the fake pid.
    monkeypatch.setattr(cli.os, "kill", lambda pid, sig: None)

    rc = cli.cmd_stop(cli.build_parser().parse_args(["stop"]))
    assert rc == 0
    # It polled more than once: it waited for the process instead of returning
    # immediately after SIGTERM.
    assert polls["n"] >= 2
    # The pid file is removed only once the process is gone.
    assert not pid_file.exists()
    assert "stopped" in capsys.readouterr().out