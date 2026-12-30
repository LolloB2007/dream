#!/usr/bin/env python
"""Dream's MFlux reference-image worker — the real thing, run as its own process.

This script is spawned by :class:`dream.worker.WorkerLauncher` with the MFlux
Python from ``.env`` (a separate environment from the service's), so it may
import ``mflux`` and ``mlx``. It must NOT import anything from the ``dream``
package — it talks to the service only through the spec file (argv[1]) and the
JSON lines it writes to stdout.

Protocol (docs/PLAN.md §7, mirrored in dream/worker.py):

* reads one JSON spec file: ``prompt``, ``negative_prompt``, ``seed``,
  ``width``, ``height``, ``steps``, ``guidance``, ``model_path``,
  ``image_paths`` (the reference images, first is the edit source),
  ``output_path``, ``simulate``;
* writes JSON lines to stdout: ``progress``, ``log``, ``done``, ``error``;
* exits 0 on success, non-zero on failure.

The job runs MFlux's Qwen-Image-2.1 EDIT pipeline (``QwenImage21Edit``), not
the txt2img pipeline: the first reference image is the edit source and up to
10 references are allowed (MFlux's MAX_REFERENCES). The edit variant loads a
vision tower, so it uses more memory than txt2img; that is expected and the
worker just runs it.

Safety rails carried over from ``mflux_worker.py``:

* MFlux must be >= 0.25.0, checked up front.
* Weights stream from the SSD with a 2 GB cache limit.
* The prompt is never embedded in the image, and only the pixels are written,
  so no metadata of the references (they may hold a prompt) can end up in the
  result. The final name appears only when the file is complete.
"""

from __future__ import annotations

import json
import os
import signal
import sys
import time
from pathlib import Path

MIN_MFLUX = (0, 25, 0)

# Set by the SIGTERM handler so a mid-image cancel stops the sampling loop.
_cancelled = False


def emit(event: dict) -> None:
    """Write one JSON-line event to stdout (flushed so the service sees it)."""
    sys.stdout.write(json.dumps(event) + "\n")
    sys.stdout.flush()


def _handle_term(signum, frame) -> None:  # noqa: ANN001
    global _cancelled
    _cancelled = True


def check_mflux_version() -> str:
    """Return the MFlux version, raising if it is older than MIN_MFLUX."""
    try:
        from importlib.metadata import version as pkg_version

        raw = pkg_version("mflux")
    except Exception:
        import mflux

        raw = getattr(mflux, "__version__", "0")
    parts = []
    for chunk in raw.split(".")[:3]:
        digits = "".join(ch for ch in chunk if ch.isdigit())
        parts.append(int(digits) if digits else 0)
    while len(parts) < 3:
        parts.append(0)
    if tuple(parts) < MIN_MFLUX:
        raise RuntimeError(
            f"MFlux {'.'.join(map(str, parts))} is too old; Dream requires "
            f">= {'.'.join(map(str, MIN_MFLUX))} for the Qwen-Image-2.1 edit "
            "pipeline."
        )
    return raw


class ProgressReporter:
    """An InLoopCallback that emits a progress JSON line per sampling step.

    Time-left is based on the most recent step's duration (the brief: steps
    slow down as the fanless Mac heats up, so an average would mislead).
    """

    def __init__(self, total_steps: int) -> None:
        self.total = total_steps
        self.start = time.time()
        self.last_step = self.start

    def call_in_loop(self, t, seed, prompt, latents, config, time_steps) -> None:  # noqa: ANN001
        global _cancelled
        if _cancelled:
            raise InterruptedError("cancelled by Dream")
        now = time.time()
        step_seconds = now - self.last_step
        self.last_step = now
        emit(
            {
                "type": "progress",
                "step": int(t) + 1,
                "total": self.total,
                "elapsed": round(now - self.start, 2),
                "step_seconds": round(step_seconds, 2),
            }
        )


def main() -> int:
    if len(sys.argv) != 2:
        emit({"type": "error", "message": "usage: mflux_reference_worker.py <spec.json>"})
        return 2
    spec = json.loads(Path(sys.argv[1]).read_text())

    signal.signal(signal.SIGTERM, _handle_term)
    signal.signal(signal.SIGINT, _handle_term)

    try:
        version = check_mflux_version()
        emit({"type": "log", "message": f"mflux {version}"})

        import mlx.core as mx
        from mflux.models.common.config import ModelConfig
        from mflux.models.qwen21.variants.edit.qwen_image_21_edit import QwenImage21Edit
        from mflux.utils.image_util import ImageUtil

        # Never embed the prompt in the image (brief).
        ImageUtil.embed_metadata_enabled = False

        # Stream weights from the SSD with a bounded cache (brief: ~10 GB peak).
        mx.set_cache_limit(2 * 1000**3)

        model_path = spec.get("model_path", "")
        if not model_path:
            raise RuntimeError("no model_path in the spec")
        image_paths = [str(p) for p in (spec.get("image_paths") or [])]
        if not image_paths:
            raise RuntimeError("no image_paths in the spec")
        emit({"type": "log", "message": "loading model"})
        model = QwenImage21Edit(
            model_path=model_path,
            model_config=ModelConfig.qwen_image_21(),
        )

        steps = int(spec.get("steps", 8))
        model.callbacks.register(ProgressReporter(steps))

        mx.reset_peak_memory()
        started = time.time()
        extra: dict = dict(num_inference_steps=steps, guidance=float(spec.get("guidance", 1.0)))
        negative = spec.get("negative_prompt")
        if negative:  # " " is meaningful; "" is skipped
            extra["negative_prompt"] = negative
        image = model.generate_image(
            seed=int(spec.get("seed", 0)),
            prompt=spec.get("prompt", ""),
            width=int(spec.get("width", 1024)),
            height=int(spec.get("height", 1024)),
            image_paths=image_paths,
            **extra,
        )

        output_path = spec.get("output_path", "")
        if not output_path:
            raise RuntimeError("no output_path in the spec")
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        # Only the pixels are written, so no metadata of the references can end
        # up in the result. The final name appears only when the file is complete.
        partial = output.with_name(output.stem + ".partial.png")
        image.image.save(partial)
        os.replace(partial, output)

        peak_gb = mx.get_peak_memory() / 1e9
        emit(
            {
                "type": "done",
                "path": str(output),
                "peak_memory_gb": round(peak_gb, 2),
                "elapsed": round(time.time() - started, 2),
            }
        )
        return 0
    except InterruptedError:
        emit({"type": "error", "message": "cancelled"})
        return 130
    except Exception as exc:  # noqa: BLE001 - report any failure as an event
        emit({"type": "error", "message": f"{type(exc).__name__}: {exc}"})
        return 1


if __name__ == "__main__":
    sys.exit(main())