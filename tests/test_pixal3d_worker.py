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


# -- a number of polygons ------------------------------------------------------

FAKE_REDUCER = '''#!{python}
import json, pathlib, re, struct, sys

args = sys.argv[1:]
here = pathlib.Path(__file__).parent
with open(here / "reducer.jsonl", "a") as f:
    f.write(json.dumps(args) + "\\n")
mode = (here / "mode").read_text()
if mode == "reducer-crash":
    print("reducer went wrong", file=sys.stderr)
    sys.exit(1)
recipe = args[args.index("-e") + 1]
count = int(re.search(r"tris=(\\d+)", recipe).group(1)) * (2 if mode == "too-many" else 1)
doc = {{
    "accessors": [{{"count": 4}}, {{"count": count * 3}}],
    "meshes": [{{"primitives": [{{"attributes": {{"POSITION": 0}}, "indices": 1}}]}}],
}}
if "bake_maps" in recipe:
    doc["images"] = [{{}}]
    pbr = {{}} if mode == "unpatched" else {{"metallicRoughnessTexture": {{"index": 1}}}}
    doc["materials"] = [{{"pbrMetallicRoughness": pbr}}]
body = json.dumps(doc).encode()
body += b" " * (-len(body) % 4)
pathlib.Path(args[args.index("--glb") + 1]).write_bytes(
    struct.pack("<4sIIII", b"glTF", 2, 20 + len(body), len(body), 0x4E4F534A) + body
)
'''


@pytest.fixture
def reducer(engine):
    path = engine.parent / "hullyeah"
    path.write_text(FAKE_REDUCER.format(python=sys.executable))
    path.chmod(0o755)
    return str(path)


def reduced_spec(engine, reducer, tmp_path, **overrides) -> Path:
    (tmp_path / "out").mkdir(exist_ok=True)
    return spec_for(engine, tmp_path, **{
        "reducer_path": reducer, "polygons": 12000,
        "full_path": str(tmp_path / "out" / "asset-full.glb"), **overrides,
    })


def reductions(engine: Path) -> list[list[str]]:
    lines = (engine.parent / "reducer.jsonl").read_text().splitlines()
    return [json.loads(line) for line in lines]


def test_the_asset_has_the_polygons_asked_for(engine, reducer, tmp_path):
    code, events = run(reduced_spec(engine, reducer, tmp_path))
    assert code == 0
    assert any("12,000 triangles" in e.get("message", "") for e in events)
    assert leftovers(tmp_path) == ["asset-full.glb", "asset.glb"]
    (call,) = reductions(engine)
    assert call[call.index("--in") + 1] == str(tmp_path / "out" / "asset-full.glb")
    recipe = call[call.index("-e") + 1]
    # The outer skin is rebuilt before the triangles are counted down.
    assert recipe.index("voxel_remesh") < recipe.index("decimate(tris=12000)")
    assert "bake_maps" in recipe


@pytest.mark.parametrize(
    ("polygons", "skin"), [(400, 24), (799, 24), (800, 64), (2000, 256), (12000, 256)]
)
def test_fewer_polygons_get_a_coarser_skin(engine, reducer, tmp_path, polygons, skin):
    run(reduced_spec(engine, reducer, tmp_path, polygons=polygons))
    assert f"voxel_remesh(res={skin}," in " ".join(reductions(engine)[0])


def test_an_untextured_asset_is_reduced_without_baking(engine, reducer, tmp_path):
    code, _ = run(reduced_spec(engine, reducer, tmp_path, texture=False))
    assert code == 0
    assert "bake_maps" not in " ".join(reductions(engine)[0])


def test_a_full_model_is_reduced_without_generating(engine, reducer, tmp_path):
    run(reduced_spec(engine, reducer, tmp_path))
    full = tmp_path / "out" / "asset-full.glb"
    before, generated = full.read_bytes(), len(calls(engine))
    code, _ = run(reduced_spec(
        engine, reducer, tmp_path, source_model_path=str(full), polygons=600,
        input_image_path="", full_path="",
    ))
    assert code == 0
    assert len(calls(engine)) == generated
    assert full.read_bytes() == before


def test_a_full_model_is_never_moved_without_polygons(engine, reducer, tmp_path):
    full = tmp_path / "full.glb"
    full.write_bytes(b"precious")
    code, events = run(reduced_spec(
        engine, reducer, tmp_path, source_model_path=str(full), polygons=0))
    assert code == 1 and "polygons" in events[-1]["message"]
    assert full.read_bytes() == b"precious"


@pytest.mark.parametrize(
    ("mode", "reason"),
    [
        ("reducer-crash", "reducer went wrong"),
        ("too-many", "only be reduced to 24,000"),
        ("unpatched", "patch in Dream's patches folder"),
    ],
)
def test_the_full_model_survives_a_failed_reduction(
    engine, reducer, tmp_path, mode, reason
):
    (engine.parent / "mode").write_text(mode)
    code, events = run(reduced_spec(engine, reducer, tmp_path))
    assert code == 1 and reason in events[-1]["message"]
    assert leftovers(tmp_path) == ["asset-full.glb"]
