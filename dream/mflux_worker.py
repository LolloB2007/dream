#!/usr/bin/env python
"""Dream's MFlux image worker — the real thing, run as its own process.

This script is spawned by :class:`dream.worker.WorkerLauncher` with the MFlux
Python from ``.env`` (a separate environment from the service's), so it may
import ``mflux`` and ``mlx``. It must NOT import anything from the ``dream``
package — it talks to the service only through the spec file (argv[1]) and the
JSON lines it writes to stdout.

Protocol (docs/PLAN.md §7, mirrored in dream/worker.py):

* reads one JSON spec file: ``prompt``, ``negative_prompt``, ``seed``,
  ``width``, ``height``, ``steps``, ``guidance``, ``turbo_adapter``,
  ``model_path``, ``adapter_path``, ``output_path``, ``mode``;
* writes JSON lines to stdout: ``progress``, ``log``, ``done``, ``error``;
* exits 0 on success, non-zero on failure.

Safety rails the brief demands (measured facts, not rediscovered):

* MFlux must be >= 0.25.0. On 0.24.0 this adapter applies only 192 of its 448
  keys and still reports success, so the version is checked up front.
* Every adapter key must match the model's LoRA mapping. MFlux only *warns*
  on unmatched keys, so the worker counts them itself and fails on any miss.
* The turbo adapter needs ``sigma_shift_terminal = None``, ``bake_lora=False``
  and strength 1.0.
* Weights stream from the SSD with a 2 GB cache limit (peak ~10 GB).
* The prompt is never embedded in the image.
"""

from __future__ import annotations

import json
import signal
import sys
import time
from pathlib import Path

# MFlux 0.24.0 silently applies only 192 of this adapter's 448 keys.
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
            f">= {'.'.join(map(str, MIN_MFLUX))} because older releases apply "
            "only some of this adapter's keys and still report success."
        )
    return raw


def check_adapter_keys(adapter_path: str) -> tuple[int, int, list[str]]:
    """Count adapter keys and fail if any do not match the model's mapping.

    MFlux's LoRALoader only prints a warning for unmatched keys, so a partial
    application would pass silently. This replicates its matching against the
    Qwen-Image-2.1 mapping and returns ``(total, matched, unmatched_keys)``.
    """
    import mlx.core as mx

    from mflux.models.common.lora.mapping.lora_loader import LoRALoader
    from mflux.models.qwen21.weights.qwen21_lora_mapping import Qwen21LoRAMapping

    loaded, _metadata = mx.load(adapter_path, return_metadata=True)
    weights = dict(loaded.items())
    pattern_mappings = LoRALoader._build_pattern_mappings(Qwen21LoRAMapping.get_mapping())

    matched: set[str] = set()
    for key in weights:
        for mapping in pattern_mappings:
            if LoRALoader._match_pattern(key, mapping.source_pattern) is not None:
                matched.add(key)
                break
    unmatched = sorted(set(weights.keys()) - matched)
    return len(weights), len(matched), unmatched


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
        emit({"type": "error", "message": "usage: mflux_worker.py <spec.json>"})
        return 2
    spec = json.loads(Path(sys.argv[1]).read_text())

    signal.signal(signal.SIGTERM, _handle_term)
    signal.signal(signal.SIGINT, _handle_term)

    try:
        version = check_mflux_version()
        emit({"type": "log", "message": f"mflux {version}"})

        import mlx.core as mx
        from mflux.models.common.config import ModelConfig
        from mflux.models.qwen21.variants.txt2img.qwen_image_21 import QwenImage21
        from mflux.utils.image_util import ImageUtil

        # Never embed the prompt in the image (brief).
        ImageUtil.embed_metadata_enabled = False

        turbo = bool(spec.get("turbo_adapter"))
        adapter_path = spec.get("adapter_path", "")
        if turbo:
            if not adapter_path:
                raise RuntimeError("mode wants the turbo adapter but no adapter_path was given")
            total, matched, unmatched = check_adapter_keys(adapter_path)
            if unmatched:
                shown = ", ".join(unmatched[:5])
                more = f" and {len(unmatched) - 5} more" if len(unmatched) > 5 else ""
                raise RuntimeError(
                    f"{len(unmatched)} of {total} adapter keys do not match the model's "
                    f"mapping ({shown}{more}); refusing to generate a half-applied image."
                )
            emit({"type": "log", "message": f"adapter keys {matched}/{total} matched"})

        config = ModelConfig.qwen_image_21()
        lora: dict = {}
        if turbo:
            # The turbo adapter's own schedule; do not bake (brief).
            config.sigma_shift_terminal = None
            lora = dict(lora_paths=[adapter_path], lora_scales=[1.0], bake_lora=False)

        # Stream weights from the SSD with a bounded cache (brief: ~10 GB peak).
        mx.set_cache_limit(2 * 1000**3)

        model_path = spec.get("model_path", "")
        if not model_path:
            raise RuntimeError("no model_path in the spec")
        emit({"type": "log", "message": "loading model"})
        model = QwenImage21(model_path=model_path, model_config=config, ssd_stream=True, **lora)

        steps = int(spec.get("steps", 8))
        model.callbacks.register(ProgressReporter(steps))

        mx.reset_peak_memory()
        started = time.time()
        extra: dict = dict(num_inference_steps=steps, guidance=float(spec.get("guidance", 1.0)))
        negative = spec.get("negative_prompt")
        if negative:  # " " is meaningful for final mode; "" is skipped
            extra["negative_prompt"] = negative
        image = model.generate_image(
            seed=int(spec.get("seed", 0)),
            prompt=spec.get("prompt", ""),
            width=int(spec.get("width", 1024)),
            height=int(spec.get("height", 1024)),
            **extra,
        )

        output_path = spec.get("output_path", "")
        if not output_path:
            raise RuntimeError("no output_path in the spec")
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        image.save(output_path)

        peak_gb = mx.get_peak_memory() / 1e9
        emit(
            {
                "type": "done",
                "path": output_path,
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