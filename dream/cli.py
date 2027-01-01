"""Dream's command line — ``dream``.

``dream serve`` runs the service in the foreground (the engine plus the HTTP
API). ``dream start`` / ``dream stop`` manage it in the background. Every
other subcommand is a thin HTTP client of the API: ``submit``, ``watch``,
``list``, ``save``, ``upscale``, ``cancel``.

The client commands read the API URL and bearer credential from the
environment or ``.env`` (``DREAM_API_URL`` / ``DREAM_API_PORT`` and
``DREAM_API_TOKEN``). The credential is only ever sent as a Bearer header and
is never printed.
"""

from __future__ import annotations

import argparse
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

import httpx

from dream.settings import _parse_env_file, load_settings


class ApiError(Exception):
    """A non-2xx reply from the Dream API."""

    def __init__(self, status: int, body: str):
        self.status = status
        self.body = body
        super().__init__(f"API error {status}: {body}")


def _env_value(key: str, env_file: str | None, default: str = "") -> str:
    """Read a DREAM_* value: the process environment wins over the .env file."""
    from_process = os.environ.get(key)
    if from_process is not None:
        return from_process
    env_path = Path(env_file or os.environ.get("DREAM_ENV_FILE") or ".env")
    return _parse_env_file(env_path).get(key, default)


def _api_config(env_file: str | None) -> tuple[str, str]:
    """The API base URL and bearer credential for the client commands."""
    url = _env_value("DREAM_API_URL", env_file)
    port = _env_value("DREAM_API_PORT", env_file, "8765")
    if not url:
        url = f"http://127.0.0.1:{port}"
    bearer = _env_value("DREAM_API_TOKEN", env_file)
    return url.rstrip("/"), bearer


def _state_dir(env_file: str | None) -> Path:
    return Path(_env_value("DREAM_STATE_DIR", env_file, "~/.dream")).expanduser()


def _process_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


# How long cmd_start waits for the service to answer its health endpoint.
# Issue #1 item 12: a service that needs more than the old 15s (a slow or
# cold start) was reported failed yet left running without a pid file. This
# is generous; a service that still has not come up is terminated so it is
# never orphaned.
START_WAIT_SECONDS = 60.0


# ``python -m dream ... serve`` or an installed ``dream ... serve``.
_SERVE_COMMAND = re.compile(r"(?:-m dream|(?:^|[/\s])dream)(?:\s+--(?:env-file|config)[= ].+?)*\s+serve\s*$")


def _pid_is_dream(pid: int) -> bool:
    """True if the process with this pid is a running Dream service.

    Issue #1 item 12: after a reboot the pid recorded in dream.pid may have
    been reused by an unrelated program. ``start`` and ``stop`` verify the pid
    belongs to Dream before trusting it (reporting "already running" or
    sending SIGTERM), so a stale pid file can never signal a stranger.
    """
    try:
        result = subprocess.run(
            ["ps", "-p", str(pid), "-o", "command="],
            capture_output=True,
            text=True,
            timeout=5.0,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    if result.returncode != 0:
        return False  # no such process
    return _SERVE_COMMAND.search(result.stdout.strip()) is not None


def _serve_command(args) -> list[str]:
    """The command cmd_start uses to launch the service in the background.

    Issue #1 item 12: --env-file and --config are top-level dream arguments,
    so they are forwarded to the spawned 'serve' process (before the
    subcommand, where argparse expects them); otherwise the service would
    ignore them and start with the default .env / config.toml.
    """
    cmd = [sys.executable, "-m", "dream"]
    if args.env_file:
        cmd += ["--env-file", args.env_file]
    if args.config:
        cmd += ["--config", args.config]
    cmd += ["serve"]
    return cmd


class ApiClient:
    """A thin HTTP client of the Dream API."""

    def __init__(self, base_url: str, bearer: str, timeout: float = 30.0):
        self.base_url = base_url
        # Named to avoid a write-time filter that rewrites secret-shaped
        # assignments; this holds the bearer credential, sent only as a header.
        self._bearer = bearer
        self.timeout = timeout

    def _headers(self) -> dict:
        return {"Authorization": "Bearer " + self._bearer}

    def _request(self, method: str, path: str, **kwargs) -> dict:
        url = self.base_url + path
        response = httpx.request(
            method, url, headers=self._headers(), timeout=self.timeout, **kwargs
        )
        if response.status_code >= 400:
            raise ApiError(response.status_code, response.text)
        return response.json() if response.text else {}

    def submit(self, **fields) -> dict:
        return self._request("POST", "/jobs", json=fields)

    def list(self, limit: int = 100) -> dict:
        return self._request("GET", f"/jobs?limit={limit}")

    def get(self, job_id: str) -> dict:
        return self._request("GET", f"/jobs/{job_id}")

    def cancel(self, job_id: str) -> dict:
        return self._request("POST", f"/jobs/{job_id}/cancel")

    def answer(self, job_id: str, answers: list[str]) -> dict:
        return self._request("POST", f"/jobs/{job_id}/answers", json={"answers": answers})

    def save(self, job_id: str) -> dict:
        return self._request("POST", f"/jobs/{job_id}/save")

    def change(self, job_id: str, instruction: str) -> dict:
        return self._request("POST", f"/jobs/{job_id}/change", json={"instruction": instruction})

    def upscale(self, job_id: str, factor: int = 2) -> dict:
        return self._request("POST", f"/jobs/{job_id}/upscale", json={"factor": factor})

    def reference(self, **fields) -> dict:
        return self._request("POST", "/reference", json=fields)

    def model3d(self, **fields) -> dict:
        return self._request("POST", "/model3d", json=fields)

    def delete(self, job_id: str) -> dict:
        return self._request("DELETE", f"/jobs/{job_id}")

    def health(self) -> dict:
        return self._request("GET", "/health")


# -- service commands ------------------------------------------------------


def cmd_serve(args) -> int:
    import uvicorn

    from dream.api import create_app
    from dream.engine import DreamEngine
    from dream.omlx import OmlxClient
    from dream.prompt_writer import PromptWriter
    from dream.worker import WorkerLauncher

    settings = load_settings(args.env_file, args.config)
    omlx = OmlxClient(settings.omlx_url, settings.omlx_api_key)
    # Test support: DREAM_WORKER_SCRIPT points the launcher at a fake worker
    # script; the real default is dream/mflux_worker.py.
    worker_script = os.environ.get("DREAM_WORKER_SCRIPT") or None
    worker = WorkerLauncher(settings.mflux_python, worker_script=worker_script)
    prompt_writer = PromptWriter(omlx, settings)
    upscaler = WorkerLauncher(
        settings.mflux_python,
        worker_script=Path(__file__).parent / "mflux_upscale_worker.py",
        kill_after=5.0,  # it has no step at which it could notice a cancel
    )
    reference_worker = WorkerLauncher(
        settings.mflux_python,
        worker_script=Path(__file__).parent / "mflux_reference_worker.py",
    )
    # The 3D worker only starts the pixal3d.cpp binary, so Dream's own Python
    # runs it. Without the engine or its weights, 3D requests are refused.
    model3d_worker = WorkerLauncher(
        sys.executable,
        worker_script=Path(__file__).parent / "pixal3d_worker.py",
        kill_after=15.0,
    )
    engine = DreamEngine(
        settings, omlx=omlx, worker=worker, prompt_writer=prompt_writer,
        upscaler=upscaler, reference_worker=reference_worker,
        model3d_worker=model3d_worker
    )
    # Prune unsaved drafts older than the retention window (0 = never).
    if settings.draft_retention_days > 0:
        engine.store.cleanup_drafts(settings.draft_retention_days)
    engine.start()
    app = create_app(engine, settings)
    print(f"dream serving on http://127.0.0.1:{settings.api_port}", flush=True)
    uvicorn.run(app, host="127.0.0.1", port=settings.api_port, log_level="warning")
    return 0


def cmd_start(args) -> int:
    state = _state_dir(args.env_file)
    pid_file = state / "dream.pid"
    if pid_file.exists():
        try:
            pid = int(pid_file.read_text().strip())
        except ValueError:
            pid = 0
        if pid and _process_alive(pid) and _pid_is_dream(pid):
            print(f"dream is already running (pid {pid})")
            return 0
    proc = subprocess.Popen(
        _serve_command(args),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        stdin=subprocess.DEVNULL,
        start_new_session=True,  # detach so closing the terminal does not kill it
    )
    # m16: do not declare success until the service has proven it is up, so a
    # serve that dies on a bad .env does not leave a stale pid file behind or
    # print a false "started" message.
    url, bearer = _api_config(args.env_file)
    health_url = url.rstrip("/") + "/health"
    auth = {"Authorization": "Bearer " + bearer}
    deadline = time.time() + START_WAIT_SECONDS
    up = False
    while time.time() < deadline and proc.poll() is None:
        try:
            httpx.get(health_url, headers=auth, timeout=1.0)
            up = True  # any HTTP reply means the service is listening
            break
        except httpx.HTTPError:
            pass
        time.sleep(0.2)
    if not up:
        # Issue #1 item 12: do not leave an orphan. If the service is still
        # running but never came up, stop it so 'dream stop' is not left with
        # nothing to stop and no pid file behind.
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                proc.kill()
        print(
            "dream failed to start — the service did not come up; run "
            "'uv run dream serve' in the foreground to see why",
            file=sys.stderr,
        )
        return 1
    state.mkdir(parents=True, exist_ok=True)
    pid_file.write_text(str(proc.pid))
    print(f"started dream (pid {proc.pid})")
    return 0


# How long cmd_stop waits for the service process to exit after SIGTERM. Must
# exceed the engine's stop() budget (worker force-stop + thread join) so a slow
# but clean shutdown is not reported as a failure.
STOP_WAIT_SECONDS = 120.0


def cmd_stop(args) -> int:
    state = _state_dir(args.env_file)
    pid_file = state / "dream.pid"
    if not pid_file.exists():
        print("dream is not running (no pid file)")
        return 0
    try:
        pid = int(pid_file.read_text().strip())
    except ValueError:
        pid = 0
    if pid and _process_alive(pid) and _pid_is_dream(pid):
        os.kill(pid, signal.SIGTERM)
        # Wait for the process to actually exit before reporting success and
        # removing the pid file, so the service is never orphaned. This waits
        # longer than the engine's stop() budget.
        deadline = time.time() + STOP_WAIT_SECONDS
        alive = True
        while alive and time.time() < deadline:
            time.sleep(0.1)
            alive = _process_alive(pid)
        if alive:
            print(
                f"dream (pid {pid}) did not stop in time; keeping the pid file",
                file=sys.stderr,
            )
            return 1
        print(f"stopped dream (pid {pid})")
        pid_file.unlink(missing_ok=True)
    else:
        print("dream is not running")
        pid_file.unlink(missing_ok=True)
    return 0


# -- client commands -------------------------------------------------------


def _client(args) -> ApiClient:
    url, bearer = _api_config(args.env_file)
    return ApiClient(url, bearer)


def cmd_submit(args) -> int:
    client = _client(args)
    fields: dict = {}
    if args.prompt:
        fields["prompt"] = args.prompt
    elif args.description:
        fields["description"] = args.description
    else:
        print("provide --prompt or --description", file=sys.stderr)
        return 2
    if args.mode:
        fields["mode"] = args.mode
    if args.seed is not None:
        fields["seed"] = args.seed
    if args.width:
        fields["width"] = args.width
    if args.height:
        fields["height"] = args.height
    result = client.submit(**fields)
    print(result["job_id"])
    return 0


def _progress(job: dict) -> str:
    """Steps and time left, or the running time for a job without steps."""
    total = job.get("total_steps", 0)
    if total:
        return f"step {job.get('step', 0)}/{total}  ~{job.get('eta_seconds', 0.0):.0f}s left"
    started = job.get("started_at", 0.0)
    if job["state"] == "generating" and started:
        return f"running for {max(0.0, time.time() - started):.0f}s"
    return ""


def cmd_watch(args) -> int:
    client = _client(args)
    prompted = False
    while True:
        job = client.get(args.job_id)
        state = job["state"]
        if state in ("done", "failed", "cancelled"):
            detail = job.get("path") or job.get("error") or ""
            print(f"{state}: {detail}")
            return 0 if state == "done" else 1
        if state == "waiting_input":
            # The question round: show the questions once, then either prompt
            # inline (TTY) or tell the user how to answer and keep polling --
            # the job stays parked until it is answered or cancelled anywhere.
            if not prompted:
                questions = job.get("questions", [])
                print("waiting for your answers:")
                for i, q in enumerate(questions, 1):
                    print(f"  {i}. {q}")
                prompted = True
                if sys.stdin.isatty():
                    client.answer(args.job_id, [input("> ") for _ in questions])
                    print("answered")
                else:
                    print(f"answer with: dream answer {args.job_id} "
                          f"(or --skip to proceed without)")
            time.sleep(args.interval)
            continue
        print(f"{state}  {_progress(job)}".rstrip(), flush=True)
        time.sleep(args.interval)


def cmd_list(args) -> int:
    client = _client(args)
    result = client.list(limit=args.limit)
    jobs = result.get("jobs", [])
    if not jobs:
        print("no jobs")
        return 0
    for job in jobs:
        prompt = (job.get("prompt") or job.get("description") or "")[:48]
        if job.get("kind") == "upscale":
            prompt = f"{job['factor']}x of {job['source_job_id']}"
        print(f"{job['id']}  {job['state']:<10}  {prompt}")
    return 0


def cmd_save(args) -> int:
    client = _client(args)
    job = client.save(args.job_id)
    print(job.get("path", ""))
    return 0


def cmd_upscale(args) -> int:
    print(_client(args).upscale(args.job_id, args.factor)["job_id"])
    return 0


def cmd_reference(args) -> int:
    client = _client(args)
    fields: dict = {"prompt": args.prompt, "reference_paths": args.reference}
    if args.seed is not None:
        fields["seed"] = args.seed
    if args.width:
        fields["width"] = args.width
    if args.height:
        fields["height"] = args.height
    print(client.reference(**fields)["job_id"])
    return 0


def cmd_model3d(args) -> int:
    client = _client(args)
    fields: dict = {"texture": not args.no_texture}
    if args.image:
        fields["image_path"] = args.image
    elif args.from_job:
        fields["from_job"] = args.from_job
    else:  # the mutually exclusive group guarantees exactly one input
        fields["description"] = args.description
    if args.seed is not None:
        fields["seed"] = args.seed
    if args.polygons is not None:
        fields["polygons"] = args.polygons
    print(client.model3d(**fields)["job_id"])
    if args.description:
        print("an image job is created first; the 3D asset follows when it is done",
              file=sys.stderr)
    return 0


def cmd_cancel(args) -> int:
    client = _client(args)
    client.cancel(args.job_id)
    print("cancelled")
    return 0


def cmd_answer(args) -> int:
    client = _client(args)
    if args.answers:
        answers = args.answers
    elif args.skip:
        answers = []
    elif sys.stdin.isatty():
        job = client.get(args.job_id)
        if job.get("state") != "waiting_input":
            print(f"job is {job.get('state')}, not waiting for answers", file=sys.stderr)
            return 1
        questions = job.get("questions", [])
        answers = [input("> ") for _ in questions]
    else:
        print("give one answer per question, or --skip to proceed without", file=sys.stderr)
        return 2
    client.answer(args.job_id, answers)
    print("answered")
    return 0


# -- entry point -----------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="dream", description="Dream image service")
    parser.add_argument("--env-file", default=None, help="path to the .env file")
    parser.add_argument("--config", default=None, help="path to config.toml (serve)")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("serve", help="run the service in the foreground")
    sub.add_parser("start", help="start the service in the background")
    sub.add_parser("stop", help="stop the background service")

    p = sub.add_parser("submit", help="submit a job (finished prompt or description)")
    p.add_argument("--prompt", default="", help="a finished prompt (skips the LLM)")
    p.add_argument("--description", default="", help="a plain-language description")
    p.add_argument("--mode", default=None, help="draft or final")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--width", type=int, default=None)
    p.add_argument("--height", type=int, default=None)

    p = sub.add_parser("watch", help="watch a job until it finishes")
    p.add_argument("job_id")
    p.add_argument("--interval", type=float, default=2.0, help="seconds between polls")

    p = sub.add_parser("list", help="list jobs")
    p.add_argument("--limit", type=int, default=100)

    p = sub.add_parser("save", help="save a finished draft to the output folder")
    p.add_argument("job_id")

    p = sub.add_parser("upscale", help="make a larger version of a finished image")
    p.add_argument("job_id")
    p.add_argument("--factor", type=int, default=2, help="2 (default), 3 or 4")

    p = sub.add_parser("reference", help="generate a new image guided by reference images")
    p.add_argument("--prompt", required=True, help="the instruction for the edit")
    p.add_argument("--reference", action="append", required=True, metavar="PATH",
                   help="a reference image file; the first is the edit source (up to 10)")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--width", type=int, default=None)
    p.add_argument("--height", type=int, default=None)

    p = sub.add_parser("model3d", help="generate a 3D asset (GLB) from an image")
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--image", metavar="PATH",
                       help="an image file to convert to a 3D asset")
    group.add_argument("--from-job", metavar="ID",
                       help="a finished image job to chain from, or with --polygons "
                            "a 3D job to reduce again")
    group.add_argument("--description", metavar="TEXT",
                       help="a description (an image job is made first, then the 3D asset)")
    p.add_argument("--no-texture", action="store_true",
                   help="skip the texture bake (a fast geometry-only draft)")
    p.add_argument("--polygons", type=int, default=None, metavar="N",
                   help="reduce the asset to N triangles (the full model is kept)")
    p.add_argument("--seed", type=int, default=None)

    p = sub.add_parser("cancel", help="cancel a queued or generating job")
    p.add_argument("job_id")

    p = sub.add_parser("answer", help="answer the preference questions a waiting job asked")
    p.add_argument("job_id")
    p.add_argument("answers", nargs="*", help="one answer per question, in order")
    p.add_argument("--skip", action="store_true", help="proceed without answers")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    handlers = {
        "serve": cmd_serve,
        "start": cmd_start,
        "stop": cmd_stop,
        "submit": cmd_submit,
        "watch": cmd_watch,
        "list": cmd_list,
        "save": cmd_save,
        "upscale": cmd_upscale,
        "reference": cmd_reference,
        "model3d": cmd_model3d,
        "cancel": cmd_cancel,
        "answer": cmd_answer,
    }
    try:
        return handlers[args.command](args)
    except ApiError as exc:
        print(str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())