#!/usr/bin/env python
"""Dream's TRELLIS.2 3D-asset worker — the real thing, run as its own process.

This script is spawned by :class:`dream.worker.WorkerLauncher` with the
trellis-silicon venv Python from ``.env`` (``DREAM_3D_PYTHON``, a separate
environment from the service's and MFlux's), so it may import
``trellis_silicon``. It must NOT import anything from the ``dream`` package —
it talks to the service only through the spec file (argv[1]) and the JSON
lines it writes to stdout.

Protocol (docs/PLAN.md §7, mirrored in dream/worker.py):

* reads one JSON spec file: ``input_image_path``, ``output_path``, ``seed``,
  ``steps``, ``pipeline_type``, ``texture``, ``texture_size``, ``simulate``;
* writes JSON lines to stdout: ``progress``, ``log``, ``done``, ``error``;
* exits 0 on success, non-zero on failure.

The job runs TRELLIS.2 image-to-3D through trellis-silicon's shared core
(``load_pipeline`` + ``generate_glb``), the same code path as the
``trellis-silicon`` CLI. ``generate_glb`` is a single blocking Metal call, so
this worker reports phase ``log`` events rather than per-step ``progress``
events, and a cancel is noticed between phases (it cannot interrupt the call
while it runs); the engine force-kills a stuck worker after ``kill_after``.

Safety rails carried over from the MFlux workers:

* The final name appears only when the file is complete: the GLB is written to
  a ``.partial`` base and atomically renamed into place.
* TRELLIS is image-to-3D and takes no text prompt, so there is no prompt to
  embed in the output; only the geometry and baked texture are written.
"""

from __future__ import annotations

import json
import os
import resource
import signal
import sys
import time
from pathlib import Path

# Set by the SIGTERM handler so a cancel between phases stops the worker.
_cancelled = False


def emit(event: dict) -> None:
    """Write one JSON-line event to stdout (flushed so the service sees it)."""
    sys.stdout.write(json.dumps(event) + "\n")
    sys.stdout.flush()


def _handle_term(signum, frame) -> None:  # noqa: ANN001
    global _cancelled
    _cancelled = True


def main() -> int:
    if len(sys.argv) != 2:
        emit({"type": "error", "message": "usage: trellis_worker.py <spec.json>"})
        return 2
    spec = json.loads(Path(sys.argv[1]).read_text())

    signal.signal(signal.SIGTERM, _handle_term)
    signal.signal(signal.SIGINT, _handle_term)

    started = time.time()
    try:
        input_image_path = spec.get("input_image_path", "")
        if not input_image_path:
            raise RuntimeError("no input_image_path in the spec")
        output_path = spec.get("output_path", "")
        if not output_path:
            raise RuntimeError("no output_path in the spec")
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)

        # Importing trellis_silicon.core runs the backend/environment setup,
        # which must happen before torch is imported anywhere. This worker
        # never imports torch itself, so importing here is safe.
        from trellis_silicon.core import (
            WatchdogEmptyMeshError,
            generate_glb,
            load_pipeline,
        )
        from trellis_silicon.image_input import open_image

        pipeline_type = str(spec.get("pipeline_type", "512"))
        emit({"type": "log", "message": f"loading pipeline ({pipeline_type})"})
        pipeline = load_pipeline(pipeline_type, resident=False)
        if _cancelled:
            raise InterruptedError("cancelled by Dream")

        image = open_image(input_image_path)
        emit({"type": "log", "message": "generating and baking"})

        # generate_glb is one blocking call; a cancel cannot interrupt it and
        # is noticed when it returns. Write to a .partial base so the final
        # name appears only when the file is complete.
        partial_base = output.with_name(output.stem + ".partial")
        result = generate_glb(
            pipeline,
            image,
            seed=int(spec.get("seed", 0)),
            pipeline_type=pipeline_type,
            texture_size=int(spec.get("texture_size", 1024)),
            no_texture=not bool(spec.get("texture", True)),
            output_base=str(partial_base),
            steps=spec.get("steps"),
            color_match=None,
        )
        if _cancelled:
            raise InterruptedError("cancelled by Dream")

        glb_path = result.get("glb_path") or (str(partial_base) + ".glb")
        # Atomic publish: rename the completed file into its final name.
        os.replace(glb_path, output)

        emit({
            "type": "log",
            "message": (
                f"mesh {int(result.get('vertices', 0)):,} vertices, "
                f"{int(result.get('triangles', 0)):,} triangles "
                f"(backend: {result.get('backend', '?')})"
            ),
        })
        # Peak resident memory of this process (bytes on macOS) as the peak.
        peak_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9
        emit({
            "type": "done",
            "path": str(output),
            "peak_memory_gb": round(peak_gb, 2),
            "elapsed": round(time.time() - started, 2),
        })
        return 0
    except InterruptedError:
        emit({"type": "error", "message": "cancelled"})
        return 130
    except Exception as exc:  # noqa: BLE001 - report any failure as an event
        # WatchdogEmptyMeshError (the macOS GPU watchdog killing a long Metal
        # kernel) carries a full help message in str(exc); surface it as-is.
        emit({"type": "error", "message": f"{type(exc).__name__}: {exc}"})
        return 1


if __name__ == "__main__":
    sys.exit(main())