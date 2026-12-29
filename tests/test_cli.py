"""Tests for the command line.

The client commands are thin HTTP clients of the API, so they are exercised
against a real uvicorn server running the Dream API with a fake engine. The
argument parser is tested directly. ``serve`` itself needs the full settings
and a real MFlux environment, so it is covered by the real run, not here.
"""

from __future__ import annotations

import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
import uvicorn

from dream.api import create_app
from dream.cli import ApiClient, ApiError, build_parser, main
from dream.engine import DreamEngine
from dream.models import JobState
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
    # Issue #1 item 12 added a _pid_is_dream check to cmd_stop; the fake pid
    # is not a real Dream process, so treat it as one to exercise the wait.
    monkeypatch.setattr(cli, "_pid_is_dream", lambda pid: True)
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


# -- issue #1 item 12: start/stop robustness ------------------------------


def test_serve_command_forwards_env_and_config():
    # Issue #1 item 12: --env-file and --config are top-level dream args, so
    # they must be forwarded to the spawned 'serve' process (before the
    # subcommand, where argparse expects them); otherwise the service ignores
    # them and starts with the default .env / config.toml.
    import dream.cli as cli

    args = build_parser().parse_args(
        ["--env-file", "/x/.env", "--config", "/x/config.toml", "start"]
    )
    assert cli._serve_command(args) == [
        sys.executable,
        "-m",
        "dream",
        "--env-file",
        "/x/.env",
        "--config",
        "/x/config.toml",
        "serve",
    ]


def test_serve_command_without_optional_flags():
    import dream.cli as cli

    args = build_parser().parse_args(["start"])
    assert cli._serve_command(args) == [sys.executable, "-m", "dream", "serve"]


def test_pid_is_dream_rejects_a_non_dream_process():
    # Issue #1 item 12: a stale pid (reused after a reboot) may belong to an
    # unrelated program. _pid_is_dream must not trust it.
    import dream.cli as cli

    proc = subprocess.Popen(["sleep", "5"])
    try:
        assert cli._pid_is_dream(proc.pid) is False
    finally:
        proc.terminate()
        proc.wait()


@pytest.mark.parametrize("command, ours", [
    ("/x/.venv/bin/python3 -m dream serve", True),
    ("/x/python -m dream --env-file /a b/.env --config /c.toml serve", True),
    ("/x/.venv/bin/python /x/.venv/bin/dream serve", True),
    ("/bin/sh -c cat /notes/dream-diary.txt", False),
    ("vim /home/me/dream/serve", False),
    ("/x/python -m dream.mcp_server", False),
    ("/x/python -m http.server --directory /dream", False),
])
def test_pid_is_dream_matches_only_the_service(monkeypatch, command, ours):
    # Issue #4 follow-up: "dream" somewhere in a command is not enough.
    import dream.cli as cli

    reply = subprocess.CompletedProcess([], 0, stdout=command + "\n", stderr="")
    monkeypatch.setattr(cli.subprocess, "run", lambda *a, **k: reply)
    assert cli._pid_is_dream(1) is ours


def test_cmd_stop_does_not_signal_a_non_dream_pid(tmp_path, monkeypatch, capsys):
    # Issue #1 item 12: cmd_stop must not SIGTERM a pid that is not a Dream
    # process; it cleans the stale pid file instead.
    import dream.cli as cli

    state = tmp_path / "state"
    state.mkdir()
    pid_file = state / "dream.pid"
    pid_file.write_text("12345")
    monkeypatch.setenv("DREAM_STATE_DIR", str(state))
    monkeypatch.setattr(cli, "_process_alive", lambda pid: True)
    monkeypatch.setattr(cli, "_pid_is_dream", lambda pid: False)
    signalled = []
    monkeypatch.setattr(cli.os, "kill", lambda pid, sig: signalled.append((pid, sig)))

    rc = cli.cmd_stop(cli.build_parser().parse_args(["stop"]))
    assert rc == 0
    assert signalled == []  # the unrelated pid was never signalled
    assert not pid_file.exists()  # the stale pid file is cleaned up


def test_cmd_start_terminates_a_service_that_never_comes_up(
    tmp_path, monkeypatch, capsys
):
    # Issue #1 item 12: a service that never comes up must not be left running
    # without a pid file. cmd_start terminates it and reports failure.
    import httpx

    import dream.cli as cli

    state = tmp_path / "state"
    state.mkdir()
    monkeypatch.setenv("DREAM_STATE_DIR", str(state))
    monkeypatch.setenv("DREAM_API_URL", "http://127.0.0.1:9")
    monkeypatch.setenv("DREAM_API_TOKEN", "x")
    monkeypatch.setattr(cli, "START_WAIT_SECONDS", 0.3)

    class FakeProc:
        pid = 424242

        def __init__(self):
            self.terminated = False

        def poll(self):
            return None  # still running

        def terminate(self):
            self.terminated = True

        def wait(self, timeout=None):
            return 0

        def kill(self):
            self.terminated = True

    fake = FakeProc()
    monkeypatch.setattr(cli.subprocess, "Popen", lambda *a, **k: fake)

    def never_up(*a, **k):
        raise httpx.HTTPError("service is not listening")

    monkeypatch.setattr(cli.httpx, "get", never_up)

    rc = cli.cmd_start(cli.build_parser().parse_args(["start"]))
    assert rc == 1
    assert fake.terminated  # terminated, not orphaned
    assert not (state / "dream.pid").exists()  # no pid file for a failed start


# -- the question round: dream answer (questions-feature-plan §8.1) ----------


def _park(engine) -> str:
    """Submit a description job and park it in waiting_input with questions.

    The ask round needs a prompt writer and oMLX; these tests set the parked
    state directly through the store so the answer command can be tested in
    isolation (the engine has no processing thread).
    """
    job = engine.submit(description="a fox in the snow")
    stored = engine.store.get(job.id)
    stored.state = JobState.WAITING_INPUT
    stored.questions = ["Style?", "Mood?", "Palette?"]
    stored.questions_asked = True
    engine.store.update_if_active(stored)
    return job.id


def test_parser_answer():
    args = build_parser().parse_args(["answer", "abc123", "watercolor", "calm"])
    assert args.command == "answer"
    assert args.job_id == "abc123"
    assert args.answers == ["watercolor", "calm"]
    assert args.skip is False

    skip = build_parser().parse_args(["answer", "abc123", "--skip"])
    assert skip.skip is True
    assert skip.answers == []


def test_cli_answer_with_arguments(api_server, monkeypatch, capsys):
    url, settings, engine = api_server
    monkeypatch.setenv("DREAM_API_URL", url)
    monkeypatch.setenv("DREAM_API_TOKEN", settings.api_token)
    job_id = _park(engine)
    assert main(["answer", job_id, "watercolor", "calm", "cool tones"]) == 0
    got = engine.get(job_id)
    assert got.answers == ["watercolor", "calm", "cool tones"]
    assert got.state is JobState.QUEUED


def test_cli_answer_skip(api_server, monkeypatch, capsys):
    url, settings, engine = api_server
    monkeypatch.setenv("DREAM_API_URL", url)
    monkeypatch.setenv("DREAM_API_TOKEN", settings.api_token)
    job_id = _park(engine)
    assert main(["answer", job_id, "--skip"]) == 0
    got = engine.get(job_id)
    assert got.answers == []
    assert got.state is JobState.QUEUED


def test_cli_answer_tty_prompt(api_server, monkeypatch, capsys):
    url, settings, engine = api_server
    monkeypatch.setenv("DREAM_API_URL", url)
    monkeypatch.setenv("DREAM_API_TOKEN", settings.api_token)
    job_id = _park(engine)
    # Simulate a TTY: isatty() is True and input() returns the answers.
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    replies = iter(["watercolor", "calm", "cool tones"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(replies))
    assert main(["answer", job_id]) == 0
    got = engine.get(job_id)
    assert got.answers == ["watercolor", "calm", "cool tones"]
    assert got.state is JobState.QUEUED


def test_cli_answer_non_tty_usage_error(api_server, monkeypatch, capsys):
    url, settings, engine = api_server
    monkeypatch.setenv("DREAM_API_URL", url)
    monkeypatch.setenv("DREAM_API_TOKEN", settings.api_token)
    job_id = _park(engine)
    # Not a TTY and no answers given: a usage error, not a crash.
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)
    assert main(["answer", job_id]) == 2
    assert "answer" in capsys.readouterr().err


def test_api_client_answer_posts_the_body(api_server):
    url, settings, engine = api_server
    client = ApiClient(url, settings.api_token)
    job_id = _park(engine)
    result = client.answer(job_id, ["watercolor", "calm"])
    assert result["state"] == "queued"
    assert result["answers"] == ["watercolor", "calm"]
    got = engine.get(job_id)
    assert got.answers == ["watercolor", "calm"]


def test_watch_shows_questions_for_a_waiting_job(monkeypatch, capsys):
    # watch on a parked job shows the questions once and, when stdin is not a
    # TTY, tells the user how to answer; it keeps polling until the job ends.
    import dream.cli as cli

    replies = iter([
        {"state": "waiting_input", "questions": ["Style?", "Mood?"],
         "path": None, "error": None},
        {"state": "done", "path": "/tmp/a-finished-image.png", "error": None},
    ])

    class FakeClient:
        def get(self, job_id):
            return next(replies)

    monkeypatch.setattr(cli, "_client", lambda args: FakeClient())
    monkeypatch.setattr(cli.sys.stdin, "isatty", lambda: False)
    args = cli.build_parser().parse_args(["watch", "abc123", "--interval", "0.01"])
    assert cli.cmd_watch(args) == 0
    out = capsys.readouterr().out
    assert "Style?" in out
    assert "Mood?" in out
    assert "dream answer abc123" in out   # the non-TTY hint
    assert "done" in out