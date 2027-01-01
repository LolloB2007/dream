#!/usr/bin/env python
"""Dream's Pixal3D 3D-asset worker — the real thing, run as its own process.

Spawned by :class:`dream.worker.WorkerLauncher`. It runs the ``pixal3d.cpp``
command-line engine (one native binary, no Python packages), so the service's
own Python is enough and only the standard library is used here. It must NOT
import anything from the ``dream`` package: it talks to the service only
through the spec file (argv[1]) and the JSON lines it writes to stdout.

Protocol (docs/PLAN.md §7, mirrored in dream/worker.py):

* reads one JSON spec file: ``engine_path``, ``model_path``, ``swift_path``,
  ``input_image_path``, ``output_path``, ``seed``, ``resolution``,
  ``texture``, ``texture_size``;
* writes JSON lines to stdout: ``progress``, ``log``, ``done``, ``error``;
* exits 0 on success, non-zero on failure.

Two steps make one asset: the object is cut out of its background, then
Pixal3D's single-view pipeline makes the textured mesh. macOS's own Vision
framework does the cutting in about a second (cutout.swift). When it finds no
object, the engine's BiRefNet takes over; part of that runs on the processor
on a Mac, so it needs a minute or two.

Safety rails:

* The final name appears only when the file is complete: everything is made in
  a scratch folder next to it, checked, and moved into place.
* The engine holds the memory, not this process, so it must never outlive it.
  A cancel kills it at once, and a guard process kills it if this worker is
  killed outright.
"""

from __future__ import annotations

import ctypes
import json
import os
import re
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import threading
import time
from collections import deque
from pathlib import Path

# One line per sampler step: "[flow] [####....]  3/12   41.2s  ~98s left".
STEP_LINE = re.compile(r"\[flow\]\s+\[[#.]+\]\s+(\d+)/(\d+)")

# Sampler passes of one asset: structure, coarse shape, fine shape, texture.
SHAPE_PASSES = 3
TEXTURE_PASSES = 1

# How many of the engine's last lines explain a failure.
TAIL_LINES = 12

# The guard: waits for the pipe from the worker to close, then kills the engine.
GUARD = "read _; kill -9 {pid} 2>/dev/null"

_cancelled = False
_engine: subprocess.Popen | None = None


def emit(event: dict) -> None:
    """Write one JSON-line event to stdout (flushed so the service sees it)."""
    sys.stdout.write(json.dumps(event) + "\n")
    sys.stdout.flush()


def _handle_term(signum, frame) -> None:  # noqa: ANN001
    global _cancelled
    _cancelled = True
    if _engine is not None and _engine.poll() is None:
        _engine.kill()


def peak_footprint(pid: int) -> int:
    """Peak memory of a live process in bytes, GPU memory included; 0 if unknown.

    macOS keeps it in ``rusage_info_v4.ri_lifetime_max_phys_footprint``. The
    usual ``ru_maxrss`` leaves out memory that only the GPU touches.
    """
    try:
        buffer = ctypes.create_string_buffer(512)
        lib = ctypes.CDLL("/usr/lib/libproc.dylib")
        if lib.proc_pid_rusage(pid, 4, buffer) != 0:
            return 0
        # A 16-byte id, then 64-bit counters; the peak is the 29th of them.
        return struct.unpack_from("<Q", buffer, 16 + 28 * 8)[0]
    except (OSError, AttributeError):
        return 0


class Progress:
    """Turns the engine's per-pass step lines into one count for the whole asset."""

    def __init__(self, passes: int):
        self.passes = passes
        self.current = 0
        self.last = 0.0

    def feed(self, line: str) -> None:
        match = STEP_LINE.search(line)
        if not match:
            return
        step, steps = int(match.group(1)), int(match.group(2))
        now = time.time()
        if step == 0:  # every pass announces itself with "0/N"
            self.current += 1
            self.last = now
            return
        emit({
            "type": "progress",
            "step": min(self.current, self.passes) * steps - steps + step,
            "total": self.passes * steps,
            "step_seconds": round(now - self.last, 2),
        })
        self.last = now


def run_engine(command: list[str], progress: Progress | None = None) -> int:
    """Run one tool to its end. Returns its peak memory in bytes; raises on failure."""
    global _engine
    if _cancelled:
        raise InterruptedError
    tail: deque[str] = deque(maxlen=TAIL_LINES)
    peak = 0
    engine = subprocess.Popen(
        command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, text=True, errors="replace",
    )
    _engine = engine
    guard = subprocess.Popen(
        ["/bin/sh", "-c", GUARD.format(pid=engine.pid)],
        stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL, start_new_session=True,
    )
    finished = threading.Event()

    def watch_memory() -> None:
        nonlocal peak
        while not finished.is_set():
            peak = max(peak, peak_footprint(engine.pid))
            finished.wait(0.5)

    watcher = threading.Thread(target=watch_memory, daemon=True)
    watcher.start()
    try:
        if _cancelled:  # the cancel came while the engine was starting
            engine.kill()
        for line in engine.stdout:  # type: ignore[union-attr]
            if line.strip():
                tail.append(line.strip())
            if progress is not None:
                progress.feed(line)
    finally:
        # Stop the guard before the engine is reaped: afterwards its pid could
        # belong to another program.
        guard.kill()
        guard.wait()
        finished.set()
        watcher.join()
        code = engine.wait()
        _engine = None
    if _cancelled:
        raise InterruptedError
    if code != 0:
        raise RuntimeError(
            f"{Path(command[0]).name} exited with code {code}:\n" + "\n".join(tail)
        )
    return peak


def cut_out(base: list[str], swift: str, image: str, scratch: Path) -> tuple[Path, int]:
    """Cut the object out of its background. Returns the cutout and the peak memory."""
    emit({"type": "log", "message": "cutting the object out of its background"})
    cutout = scratch / "cutout.png"
    if swift:
        script = Path(__file__).with_name("cutout.swift")
        try:
            peak = run_engine([swift, str(script), image, str(cutout)])
            if cutout.is_file():
                return cutout, peak
        except (RuntimeError, OSError) as exc:
            emit({"type": "log", "message": f"trying BiRefNet instead: {exc}"})
    # The engine derives the name input_cutout.png from its output name.
    peak = run_engine(
        [*base, "--image", image, "--output", str(scratch / "input.glb"), "--bg-only"]
    )
    cutout = scratch / "input_cutout.png"
    if not cutout.is_file():
        raise RuntimeError("the background could not be removed from the image")
    return cutout, peak


def check_glb(path: Path, texture: bool) -> tuple[int, int]:
    """Vertices and triangles of a finished GLB; raises if it is not usable."""
    if not path.is_file():
        raise RuntimeError("the 3D engine finished without writing a GLB")
    with path.open("rb") as f:
        header = f.read(20)
        if len(header) < 20 or header[:4] != b"glTF":
            raise RuntimeError("the 3D engine wrote something that is not a GLB")
        length = struct.unpack_from("<I", header, 8)[0]
        if length != path.stat().st_size:
            raise RuntimeError("the 3D engine wrote an incomplete GLB")
        data = json.loads(f.read(struct.unpack_from("<I", header, 12)[0]))
    vertices = triangles = 0
    for mesh in data.get("meshes", []):
        for part in mesh.get("primitives", []):
            count = data["accessors"][part["attributes"]["POSITION"]]["count"]
            vertices += count
            indices = part.get("indices")
            triangles += (
                count if indices is None else data["accessors"][indices]["count"]
            ) // 3
    if not triangles:
        raise RuntimeError("the 3D engine made an empty mesh")
    if texture and not data.get("images"):
        raise RuntimeError("the 3D engine made a mesh without its texture")
    return vertices, triangles


def main() -> int:
    if len(sys.argv) != 2:
        emit({"type": "error", "message": "usage: pixal3d_worker.py <spec.json>"})
        return 2
    signal.signal(signal.SIGTERM, _handle_term)
    signal.signal(signal.SIGINT, _handle_term)

    started = time.time()
    scratch: Path | None = None
    try:
        spec = json.loads(Path(sys.argv[1]).read_text())
        for key in ("engine_path", "model_path", "input_image_path", "output_path"):
            if not spec.get(key):
                raise RuntimeError(f"no {key} in the spec")
        texture = bool(spec.get("texture", True))
        output = Path(spec["output_path"])
        output.parent.mkdir(parents=True, exist_ok=True)
        scratch = Path(tempfile.mkdtemp(prefix=f".{output.stem}-", dir=output.parent))
        base = [spec["engine_path"], "--models", spec["model_path"], "--require-gpu"]

        cutout, peak = cut_out(
            base, spec.get("swift_path", ""), spec["input_image_path"], scratch
        )

        emit({"type": "log", "message": "making the 3D asset"})
        made = scratch / "asset.glb"
        command = [
            *base, "--sv-image", str(cutout), "--output", str(made),
            "--seed", str(int(spec.get("seed", 0)) % 2**31),
            "--res", str(int(spec.get("resolution", 1024))),
            "--atlas", str(int(spec.get("texture_size", 2048))),
            "--webp", "off",  # PNG textures: lossless and readable everywhere
        ]
        if not texture:
            command.append("--no-texture")
        passes = SHAPE_PASSES + (TEXTURE_PASSES if texture else 0)
        peak = max(peak, run_engine(command, Progress(passes)))

        vertices, triangles = check_glb(made, texture)
        os.replace(made, output)
        emit({
            "type": "log",
            "message": f"mesh {vertices:,} vertices, {triangles:,} triangles",
        })
        emit({
            "type": "done",
            "path": str(output),
            "peak_memory_gb": round(peak / 1e9, 2),
            "elapsed": round(time.time() - started, 2),
        })
        return 0
    except InterruptedError:
        emit({"type": "error", "message": "cancelled"})
        return 130
    except Exception as exc:  # noqa: BLE001 - report any failure as an event
        emit({"type": "error", "message": f"{type(exc).__name__}: {exc}"})
        return 1
    finally:
        if scratch is not None:
            shutil.rmtree(scratch, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
