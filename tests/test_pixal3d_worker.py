"""Tests for the Pixal3D 3D worker (dream/pixal3d_worker.py).

The worker runs as a real process against a small fake engine: a script with
the command-line options of pixal3d.cpp that writes a tiny GLB. No model is
loaded and nothing is generated.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parent.parent / "dream" / "pixal3d_worker.py"

FAKE_ENGINE = '''#!{python}
import json, os, pathlib, struct, sys, time

args = sys.argv[1:]
here = pathlib.Path(__file__).parent
with open(here / "calls.jsonl", "a") as f:
    f.write(json.dumps(args) + "\\n")
(here / "engine.pid").write_text(str(os.getpid()))
mode = (here / "mode").read_text()
out = pathlib.Path(args[args.index("--output") + 1])

if "--bg-only" in args:
    if mode != "no-cutout":
        (out.parent / (out.stem + "_cutout.png")).write_bytes(b"cutout")
    sys.exit(0)

if mode == "crash":
    print("out of GPU memory", file=sys.stderr)
    sys.exit(3)
textured = "--no-texture" not in args
for _ in range(4 if textured else 3):
    for step in range(3):
        print(f"      [flow] [##########..........]  {{step}}/2    1.0s  ~1s left", flush=True)
if mode == "hang":
    time.sleep(60)

doc = {{
    "accessors": [{{"count": 4}}, {{"count": 6 if mode != "empty" else 0}}],
    "meshes": [{{"primitives": [{{"attributes": {{"POSITION": 0}}, "indices": 1}}]}}],
}}
if textured and mode != "untextured":
    doc["images"] = [{{}}]
body = json.dumps(doc).encode()
body += b" " * (-len(body) % 4)
total = 20 + len(body) + (100 if mode == "cut-short" else 0)
out.write_bytes(
    struct.pack("<4sIIII", b"glTF", 2, total, len(body), 0x4E4F534A) + body
)
'''


@pytest.fixture
def engine(tmp_path):
    """The fake engine; write its ``mode`` file to make it misbehave."""
    folder = tmp_path / "engine"
    folder.mkdir()
    path = folder / "trellis-cli"
    path.write_text(FAKE_ENGINE.format(python=sys.executable))
    path.chmod(0o755)
    (folder / "mode").write_text("ok")
    return path


def fake_swift(engine: Path, code: int) -> str:
    """A stand-in for swift that cuts out the object, or finds none."""
    path = engine.parent / "swift"
    path.write_text(
        f'#!/bin/sh\n[ {code} = 0 ] && echo cut > "$3"\necho "$1" > "$0.ran"\n'
        f'echo "no object was found" >&2\nexit {code}\n'
    )
    path.chmod(0o755)
    return str(path)


def spec_for(engine: Path, tmp_path: Path, **overrides) -> Path:
    spec = {
        "engine_path": str(engine),
        "model_path": str(tmp_path / "weights"),
        "input_image_path": str(tmp_path / "photo.png"),
        "output_path": str(tmp_path / "out" / "asset.glb"),
        "seed": 7,
        "resolution": 1024,
        "texture": True,
        "texture_size": 2048,
    }
    spec.update(overrides)
    path = tmp_path / "spec.json"
    path.write_text(json.dumps(spec))
    return path


def start(spec: Path) -> subprocess.Popen:
    return subprocess.Popen(
        [sys.executable, str(SCRIPT), str(spec)], stdout=subprocess.PIPE, text=True
    )


def run(spec: Path) -> tuple[int, list[dict]]:
    proc = start(spec)
    out, _ = proc.communicate(timeout=30)
    return proc.returncode, [json.loads(line) for line in out.splitlines()]


def calls(engine: Path) -> list[list[str]]:
    lines = (engine.parent / "calls.jsonl").read_text().splitlines()
    return [json.loads(line) for line in lines]


def leftovers(tmp_path: Path) -> list[str]:
    return sorted(p.name for p in (tmp_path / "out").iterdir())


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def wait_for(predicate, timeout=10.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return predicate()


def test_an_image_becomes_a_textured_glb(engine, tmp_path):
    code, events = run(spec_for(engine, tmp_path))

    assert code == 0
    assert events[-1]["type"] == "done"
    assert events[-1]["path"] == str(tmp_path / "out" / "asset.glb")
    assert any("4 vertices, 2 triangles" in e.get("message", "") for e in events)
    # Only the finished file is left; the scratch folder is gone.
    assert leftovers(tmp_path) == ["asset.glb"]


def test_the_background_is_removed_first(engine, tmp_path):
    run(spec_for(engine, tmp_path))
    cut, make = calls(engine)
    assert "--bg-only" in cut
    assert cut[cut.index("--image") + 1] == str(tmp_path / "photo.png")
    assert make[make.index("--sv-image") + 1].endswith("input_cutout.png")
    assert make[make.index("--seed") + 1] == "7"
    assert make[make.index("--res") + 1] == "1024"
    assert make[make.index("--atlas") + 1] == "2048"
    assert "--no-texture" not in make
    # A silent fall back to the processor would take hours.
    assert "--require-gpu" in cut and "--require-gpu" in make


def test_macos_cuts_the_object_out_when_it_can(engine, tmp_path):
    code, _ = run(spec_for(engine, tmp_path, swift_path=fake_swift(engine, 0)))
    assert code == 0
    (make,) = calls(engine)  # BiRefNet was not needed
    assert make[make.index("--sv-image") + 1].endswith("/cutout.png")
    script = (engine.parent / "swift.ran").read_text().strip()
    assert Path(script) == SCRIPT.with_name("cutout.swift") and Path(script).is_file()


@pytest.mark.parametrize("missing", [False, True])
def test_birefnet_takes_over_when_macos_cannot(engine, tmp_path, missing):
    swift = "/nowhere/swift" if missing else fake_swift(engine, 3)
    code, events = run(spec_for(engine, tmp_path, swift_path=swift))
    assert code == 0
    assert "--bg-only" in calls(engine)[0]
    assert any("BiRefNet" in e.get("message", "") for e in events)


def test_progress_counts_over_all_passes(engine, tmp_path):
    _, events = run(spec_for(engine, tmp_path))
    seen = [(e["step"], e["total"]) for e in events if e["type"] == "progress"]
    assert seen == [(n, 8) for n in range(1, 9)]


def test_without_texture(engine, tmp_path):
    code, events = run(spec_for(engine, tmp_path, texture=False))
    assert code == 0
    assert "--no-texture" in calls(engine)[1]
    seen = [(e["step"], e["total"]) for e in events if e["type"] == "progress"]
    assert seen[-1] == (6, 6)


@pytest.mark.parametrize(
    ("mode", "reason"),
    [
        ("crash", "out of GPU memory"),
        ("no-cutout", "background could not be removed"),
        ("empty", "empty mesh"),
        ("untextured", "without its texture"),
        ("cut-short", "incomplete GLB"),
    ],
)
def test_a_bad_run_fails_with_its_reason(engine, tmp_path, mode, reason):
    (engine.parent / "mode").write_text(mode)
    code, events = run(spec_for(engine, tmp_path))
    assert code == 1
    assert events[-1]["type"] == "error" and reason in events[-1]["message"]
    assert leftovers(tmp_path) == []


@pytest.mark.parametrize(
    "key", ["engine_path", "model_path", "input_image_path", "output_path"]
)
def test_an_incomplete_spec_is_an_error(engine, tmp_path, key):
    code, events = run(spec_for(engine, tmp_path, **{key: ""}))
    assert code == 1
    assert key in events[-1]["message"]


def hanging(engine: Path, tmp_path: Path) -> tuple[subprocess.Popen, int]:
    """A worker whose engine is in the middle of an asset, and the engine's pid."""
    (engine.parent / "mode").write_text("hang")
    proc = start(spec_for(engine, tmp_path))
    for line in proc.stdout:
        if json.loads(line)["type"] == "progress":
            break
    return proc, int((engine.parent / "engine.pid").read_text())


def test_a_cancel_stops_the_engine_at_once(engine, tmp_path):
    proc, pid = hanging(engine, tmp_path)
    proc.send_signal(signal.SIGTERM)
    out, _ = proc.communicate(timeout=10)
    assert proc.returncode == 130
    assert json.loads(out.splitlines()[-1])["message"] == "cancelled"
    assert not alive(pid)
    assert leftovers(tmp_path) == []


def test_the_engine_does_not_outlive_a_killed_worker(engine, tmp_path):
    # Dream force-kills a stuck worker. The engine holds the memory, so it must
    # go too, or the next job starts with the model still loaded.
    proc, pid = hanging(engine, tmp_path)
    assert alive(pid)
    proc.kill()
    proc.wait(timeout=10)
    assert wait_for(lambda: not alive(pid))
