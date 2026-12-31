"""Tests for the TRELLIS.2 3D worker's protocol (dream/trellis_worker.py).

The real worker needs the trellis-silicon venv, so it is exercised end to end
by the spike and the acceptance run. These tests run the worker in-process
against a stub ``trellis_silicon`` package and check the parts that are the
worker's own logic: spec parsing, the JSON-line event sequence, the atomic
``.partial`` rename, the cancel path and the error path. No real generation.
"""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import pytest

import dream.trellis_worker as tw


class _Watchdog(Exception):
    pass


@pytest.fixture
def stub_trellis(monkeypatch):
    """Install a stub trellis_silicon package and reset the worker's state."""
    monkeypatch.setattr(tw, "_cancelled", False, raising=False)

    core = types.ModuleType("trellis_silicon.core")
    image_input = types.ModuleType("trellis_silicon.image_input")
    pkg = types.ModuleType("trellis_silicon")
    pkg.core = core
    pkg.image_input = image_input

    state: dict = {"calls": [], "fail_gen": None}

    def load_pipeline(pipeline_type, resident=False):
        state["calls"].append(("load", pipeline_type, resident))
        return object()  # a fake pipeline

    def open_image(path):
        state["calls"].append(("open", path))
        return "fake-image"

    def generate_glb(pipeline, image, *, seed, pipeline_type, texture_size,
                     no_texture, output_base, steps, color_match):
        state["calls"].append(("gen", output_base, seed, no_texture, steps))
        if state["fail_gen"] is not None:
            raise state["fail_gen"]
        glb = output_base + ".glb"
        Path(glb).write_bytes(b"fake glb bytes")
        return {
            "glb_path": glb,
            "vertices": 1000,
            "triangles": 2000,
            "backend": "metal",
            "gen_time": 1.0,
            "bake_time": 0.5,
        }

    core.load_pipeline = load_pipeline
    core.generate_glb = generate_glb
    core.WatchdogEmptyMeshError = _Watchdog
    image_input.open_image = open_image

    monkeypatch.setitem(sys.modules, "trellis_silicon", pkg)
    monkeypatch.setitem(sys.modules, "trellis_silicon.core", core)
    monkeypatch.setitem(sys.modules, "trellis_silicon.image_input", image_input)
    return state


def _run(tw_mod, spec: dict, tmp_path: Path, monkeypatch, capsys):
    """Write the spec, run the worker's main(), and return (rc, events)."""
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(json.dumps(spec))
    monkeypatch.setattr(sys, "argv", ["trellis_worker.py", str(spec_path)])
    rc = tw_mod.main()
    out = capsys.readouterr().out
    events = [json.loads(ln) for ln in out.splitlines() if ln.strip()]
    return rc, events


def _base_spec(tmp_path: Path, **overrides) -> dict:
    spec = {
        "input_image_path": str(tmp_path / "photo.png"),
        "output_path": str(tmp_path / "out" / "asset.glb"),
        "seed": 7,
        "steps": None,
        "pipeline_type": "512",
        "texture": True,
        "texture_size": 1024,
    }
    spec.update(overrides)
    return spec


def test_success_writes_glb_atomically(stub_trellis, tmp_path, monkeypatch, capsys):
    spec = _base_spec(tmp_path)
    rc, events = _run(tw, spec, tmp_path, monkeypatch, capsys)

    assert rc == 0
    types_seen = [e["type"] for e in events]
    assert types_seen[0] == "log"                 # "loading pipeline (...)"
    assert "log" in types_seen
    done = [e for e in events if e["type"] == "done"]
    assert len(done) == 1
    assert done[0]["path"] == spec["output_path"]
    assert done[0]["peak_memory_gb"] >= 0

    # The GLB was published at the final name and the .partial is gone.
    out = Path(spec["output_path"])
    assert out.is_file()
    assert out.read_bytes() == b"fake glb bytes"
    partial = out.with_name(out.stem + ".partial.glb")
    assert not partial.exists()

    # The pipeline was called with the spec's parameters.
    gen = [c for c in stub_trellis["calls"] if c[0] == "gen"][0]
    assert gen[1].endswith(".partial")            # output_base is the partial
    assert gen[2] == 7                            # seed
    assert gen[3] is False                        # no_texture (texture=True)


def test_no_texture_flag_passed_through(stub_trellis, tmp_path, monkeypatch, capsys):
    spec = _base_spec(tmp_path, texture=False)
    rc, _ = _run(tw, spec, tmp_path, monkeypatch, capsys)
    assert rc == 0
    gen = [c for c in stub_trellis["calls"] if c[0] == "gen"][0]
    assert gen[3] is True                         # no_texture because texture=False


def test_cancelled_before_load_emits_cancelled(stub_trellis, tmp_path, monkeypatch, capsys):
    tw._cancelled = True
    spec = _base_spec(tmp_path)
    rc, events = _run(tw, spec, tmp_path, monkeypatch, capsys)
    assert rc == 130
    assert any(e["type"] == "error" and e["message"] == "cancelled" for e in events)
    # No asset was published.
    assert not Path(spec["output_path"]).exists()


def test_generation_error_is_reported(stub_trellis, tmp_path, monkeypatch, capsys):
    stub_trellis["fail_gen"] = RuntimeError("boom")
    spec = _base_spec(tmp_path)
    rc, events = _run(tw, spec, tmp_path, monkeypatch, capsys)
    assert rc == 1
    errors = [e for e in events if e["type"] == "error"]
    assert errors and "boom" in errors[0]["message"]
    assert not Path(spec["output_path"]).exists()


def test_missing_input_image_is_an_error(stub_trellis, tmp_path, monkeypatch, capsys):
    spec = _base_spec(tmp_path, input_image_path="")
    rc, events = _run(tw, spec, tmp_path, monkeypatch, capsys)
    assert rc == 1
    assert any(e["type"] == "error" for e in events)


def test_missing_output_path_is_an_error(stub_trellis, tmp_path, monkeypatch, capsys):
    spec = _base_spec(tmp_path, output_path="")
    rc, events = _run(tw, spec, tmp_path, monkeypatch, capsys)
    assert rc == 1
    assert any(e["type"] == "error" for e in events)