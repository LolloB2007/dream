#!/usr/bin/env python
"""Dream's upscale worker: SeedVR2 7B on MFlux, run as its own process.

Same rules as ``mflux_worker.py``: started with the MFlux Python from ``.env``,
imports nothing from ``dream``, reads one JSON spec file (argv[1]) and writes
JSON lines to stdout.

Spec fields: ``source_path``, ``factor``, ``seed``, ``model_path``,
``output_path``.

MFlux's own loader does not read the ``mlx-int8`` builds of SeedVR2. This one
builds the transformer from the build's ``config.json``, and it compares every
weight name and shape with the model first: MLX's ``update()`` would leave a
missing weight at its random starting value without an error. It also converts
the float16 weights to MFlux's own precision (bfloat16), as MFlux does when it
loads a model: in float16 the transformer overflows and the image comes out
black.

There is no SIGTERM handler, on purpose. SeedVR2 makes the image in one long
step, so there is no point where a flag could be checked. The default action
ends the process at once.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

MIN_MFLUX = (0, 25, 0)

# See check_result. On a 16x16 grid an area rarely moves by more than 20.
CHECK_GRID = (16, 16)
MAX_AREA_DIFFERENCE = 80


def emit(event: dict) -> None:
    """Write one JSON-line event to stdout (flushed so the service sees it)."""
    sys.stdout.write(json.dumps(event) + "\n")
    sys.stdout.flush()


def check_mflux_version(raw: str) -> None:
    digits = ["".join(ch for ch in part if ch.isdigit()) or "0" for part in raw.split(".")[:3]]
    if tuple(int(d) for d in (digits + ["0", "0"])[:3]) < MIN_MFLUX:
        raise RuntimeError(f"MFlux {raw} is too old; Dream needs 0.25.0 or newer")


def read_config(folder: Path) -> dict:
    """The build's config.json, with the fields the loader needs."""
    path = folder / "config.json"
    if not path.is_file():
        raise RuntimeError("the upscale model folder has no config.json")
    config = json.loads(path.read_text())
    if config.get("model_type") != "seedvr2" or "transformer_overrides" not in config:
        raise RuntimeError("the upscale model folder does not hold a SeedVR2 MLX build")
    return config


def check_weights(name: str, file_shapes: dict, model_shapes: dict) -> int:
    """Fail unless both sides have exactly the same names and shapes."""
    missing = sorted(set(model_shapes) - set(file_shapes))
    unknown = sorted(set(file_shapes) - set(model_shapes))
    different = sorted(
        k for k in set(file_shapes) & set(model_shapes)
        if tuple(file_shapes[k]) != tuple(model_shapes[k])
    )
    problems = [
        f"{len(keys)} {what} ({', '.join(keys[:3])})"
        for keys, what in ((missing, "missing"), (unknown, "unknown"), (different, "of another shape"))
        if keys
    ]
    if problems:
        raise RuntimeError(f"the {name} weights do not fit the model: " + "; ".join(problems))
    return len(file_shapes)


def target_size(width: int, height: int, factor: int) -> tuple[int, int]:
    """The exact result size. MFlux rounds odd sizes down, so refuse those."""
    size = width * factor, height * factor
    if size[0] % 2 or size[1] % 2:
        raise RuntimeError(f"cannot upscale {width}x{height} by {factor}: the result has an odd size")
    return size


def check_result(source: list, result: list) -> None:
    """Fail unless the result looks like its source.

    Both are the pixels of the images shrunk to the same small size. An upscale
    changes detail, never what a whole area looks like, so one area that is far
    off (black, for example) means that the calculation went wrong.
    """
    worst = max(
        max(abs(a - b) for a, b in zip(before, after)) for before, after in zip(source, result)
    )
    if worst > MAX_AREA_DIFFERENCE:
        raise RuntimeError(
            f"the result does not look like the original (an area is off by {worst} of 255)"
        )


def load_model(folder: Path):
    """SeedVR2 with the build's weights. Nothing is computed yet (MLX is lazy)."""
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_flatten, tree_unflatten

    from mflux.models.common.config import ModelConfig
    from mflux.models.seedvr2.model.seedvr2_transformer.transformer import SeedVR2Transformer
    from mflux.models.seedvr2.model.seedvr2_vae.vae import SeedVR2VAE
    from mflux.models.seedvr2.seedvr2_initializer import SeedVR2Initializer
    from mflux.models.seedvr2.variants.upscale.seedvr2 import SeedVR2
    from mflux.models.seedvr2.weights.seedvr2_weight_definition import SeedVR2WeightDefinition

    config = read_config(folder)
    transformer = SeedVR2Transformer(**config["transformer_overrides"])
    quantization = config.get("quantization")
    if quantization:
        nn.quantize(
            transformer,
            group_size=int(quantization["group_size"]),
            bits=int(quantization["bits"]),
            class_predicate=SeedVR2WeightDefinition.quantization_predicate,
        )
    vae = SeedVR2VAE()
    for name, module in (("transformer", transformer), ("vae", vae)):
        weights = mx.load(str(folder / f"{name}.safetensors"))
        count = check_weights(
            name,
            {k: v.shape for k, v in weights.items()},
            {k: v.shape for k, v in tree_flatten(module.parameters())},
        )
        module.update(tree_unflatten([
            (k, v.astype(ModelConfig.precision) if v.dtype == mx.float16 and not k.endswith(".rope.freqs") else v)
            for k, v in weights.items()
        ]))
        emit({"type": "log", "message": f"{name}: all {count} weights match"})

    is_7b = config.get("variant") == "seedvr2-7b"
    model = SeedVR2.__new__(SeedVR2)  # its __init__ would run MFlux's own loader
    nn.Module.__init__(model)
    SeedVR2Initializer._init_config(
        model, ModelConfig.seedvr2_7b() if is_7b else ModelConfig.seedvr2_3b()
    )
    model.transformer, model.vae = transformer, vae
    model.bits = int(quantization["bits"]) if quantization else None
    return model


def main() -> int:
    if len(sys.argv) != 2:
        emit({"type": "error", "message": "usage: mflux_upscale_worker.py <spec.json>"})
        return 2
    try:
        spec = json.loads(Path(sys.argv[1]).read_text())
        folder = Path(spec["model_path"]).expanduser()
        source, output = Path(spec["source_path"]), Path(spec["output_path"])
        factor = int(spec["factor"])
        read_config(folder)

        from importlib.metadata import version

        raw = version("mflux")
        check_mflux_version(raw)
        emit({"type": "log", "message": f"mflux {raw}"})

        import mlx.core as mx
        from PIL import Image

        from mflux.utils.image_util import ImageUtil

        with Image.open(source) as image:
            width, height = image.size
        size = target_size(width, height, factor)

        ImageUtil.embed_metadata_enabled = False
        mx.set_cache_limit(2 * 1000**3)
        model = load_model(folder)

        mx.reset_peak_memory()
        started = time.time()
        # An int is the length of the short side. It is exact, unlike MFlux's
        # ScaleFactor, which rounds down to a multiple of 16.
        result = model.generate_image(
            seed=int(spec.get("seed", 0)), image_path=source, resolution=min(size)
        ).image
        if result.size != size:
            raise RuntimeError(f"the result is {result.size}, not {size}")
        with Image.open(source) as image:
            small = [
                list(i.convert("RGB").resize(CHECK_GRID, Image.Resampling.BOX).getdata())
                for i in (image, result)
            ]
        check_result(*small)

        # Only the pixels are written, so no metadata of the source (it may
        # hold a prompt) can end up in the result. The final name appears only
        # when the file is complete.
        output.parent.mkdir(parents=True, exist_ok=True)
        partial = output.with_name(output.stem + ".partial.png")
        clean = Image.new("RGB", result.size)
        clean.paste(result)
        clean.save(partial)
        os.replace(partial, output)
        emit({
            "type": "done",
            "path": str(output),
            "peak_memory_gb": round(mx.get_peak_memory() / 1e9, 2),
            "elapsed": round(time.time() - started, 2),
        })
        return 0
    except Exception as exc:  # noqa: BLE001 - report any failure as an event
        emit({"type": "error", "message": f"{type(exc).__name__}: {exc}"})
        return 1


if __name__ == "__main__":
    sys.exit(main())
