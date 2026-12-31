# 3D asset generation — doability study

Study, not a plan. It answers three questions: can Dream grow a 3D-asset job
kind, what would need extending, and which specialised 3D engine to embed.
Written 2026-12-31 against the reference-images feature (commits f016ba3..d275153)
as the extension template.

## 1. Verdict

**Doable, and the codebase is unusually well prepared for it.** The two hard
parts of Dream — the oMLX memory hand-off and the worker seam — are both
engine-agnostic by design. `worker.py` says it outright: "The engine never
imports MFlux or knows how an image is made." A 3D worker is just another
subprocess that speaks the same JSON-line protocol, so the entire unload /
quiescence / restore / crash-recovery machinery transfers untouched.

What is genuinely new: one worker script, a second Python environment, a
GLB output story, and an input-image path. Scope is comparable to the
reference feature (7 commits + tests).

**Recommended engine: TRELLIS.2 (Microsoft, MIT) via the `trellis-silicon`
port** — it has been measured on exactly this machine (M5 / 32 GB), runs the
default pipeline in ~2.4 min at a 16.9–18.5 GB peak, and its licence is clean.
**Alternative: Hunyuan3D-2.1 via the `Hunyuan3D-2.1-mlx` fork** — native MLX,
lighter (~10 GB FP16 peak, ~6 GB INT8), but its Tencent licence is void in the
EU/UK/South Korea and the fork is a single-maintainer community project.

The one cheap, decisive step before any code: a spike (C0 below) that installs
the chosen engine and measures peak memory, wall time and thermals on this
exact Mac. Everything else is mechanical.

## 2. Hardware reality check

This Mac: MacBook Air, Apple M5, 32 GB unified memory, fanless. The README
already notes steps slow down as the fanless chassis heats up. 3D generation
is heavier than image generation, so memory and thermals are the binding
constraints, not code.

Measured numbers for the candidates (from the projects' own READMEs, all on
Apple Silicon):

| Engine / port | Runtime | Peak memory | Wall time | Output |
| --- | --- | --- | --- | --- |
| TRELLIS.2 512 pipeline (`trellis-silicon`, **M5/32GB measured**) | PyTorch MPS + Metal kernels | 16.9–18.5 GB | ~2.4 min (20 s load + 1.6–2.0 min gen + 22 s export) | GLB, baked PBR, ~187K faces after decimation |
| TRELLIS.2 1024 / 1024_cascade (same port, M5/32GB) | PyTorch MPS | 20.9 / 23.5 GB | ~8 min each | same, higher res |
| Hunyuan3D-2.1 stage 1 shape (`Hunyuan3D-2.1-mlx`) | MLX | ~10 GB FP16, ~6 GB INT8, ~4 GB INT4 | minutes (50 steps default) | mesh (GLB/OBJ) |
| Hunyuan3D-2.1 stage 2 PBR texture (same fork) | MLX | "a few GB" more (UNet + VAE + DINOv2, fp16) | ~9 min for 6 views @512 on M2 Pro | textured GLB, 2048² PBR albedo + metallic-roughness |

Budget on 32 GB with the chat LLM unloaded (which Dream always does first):
macOS + oMLX overhead is roughly 4–6 GB, so TRELLIS-512 at ~17–18.5 GB fits
with headroom; TRELLIS-1024 at 21–23.5 GB is too tight for a fanless 32 GB
machine (swap risk, throttling) and should be excluded from v1. Hunyuan FP16
at ~10 GB has the most headroom of all.

Disk: TRELLIS.2 needs ~15 GB of weights (first run downloads them); the
Hunyuan MLX weights auto-download from Hugging Face (`dgrauet/hunyuan3d-2.1-mlx`)
or can be converted/quantised locally with `mlx-forge`.

## 3. Engine candidates

### 3.1 TRELLIS.2 via `trellis-silicon` — recommended

- Repo: https://github.com/sanchez-kim/trellis-silicon (MIT, 20 stars, last
  push 2026-12-26 — active). Builds on `shivampkumar/trellis-mac`.
- Model: https://github.com/microsoft/TRELLIS.2 — 4B-parameter image-to-3D,
  MIT licence, "native and compact structured latents", arbitrary topology
  (open surfaces, non-manifold), PBR materials (base color, roughness,
  metallic, opacity).
- Runs on Apple Silicon through PyTorch MPS with Metal sparse-conv / mesh /
  baker kernels (`flex_gemm`, `mtldiffrast`, `mtlmesh`, `mtlbvh`). The Metal
  build needs the Xcode Metal Toolchain
  (`xcodebuild -downloadComponent MetalToolchain`); without it everything
  still runs but decode is slower and the GLB keeps open boundaries.
- Engineering quality is the best of the ports: pinned upstream commit, locked
  dependencies, deterministic verification gate (fixed seed → exact mesh
  counts), unit tests, CI on Apple Silicon runners, and a measured
  optimisation write-up including the dead ends.
- Input: one image. Output: GLB with baked PBR textures; `--obj` also writes
  the raw mesh. Quality is tunable (`--pipeline-type`, `--steps`,
  `--texture-size`).
- One gated dependency: `facebook/dinov3-vitl16-pretrain-lvd1689m` (Meta
  DINOv3 License — commercial-OK, gated download on Hugging Face, usually
  instant approval). Requires a free HF account.
- Weaknesses: PyTorch MPS rather than MLX (heavier runtime than the Hunyuan
  path); 17–18.5 GB peak is the highest of the viable options; young
  single-maintainer port (mitigated by the pinning/CI story).

### 3.2 Hunyuan3D-2.1 via `dgrauet/Hunyuan3D-2.1-mlx` — alternative

- Repo: https://github.com/dgrauet/Hunyuan3D-2.1-mlx — native MLX inference
  for the full Hunyuan3D-2.1 pipeline: stage 1 shape (image → mesh) and
  stage 2 PBR texture synthesis (mesh + reference image → textured GLB).
  Numerically validated against the PyTorch reference (1e-5 stage 1,
  1.17e-5 stage 2 UNet).
- MLX-native, i.e. the same framework family as MFlux — consistent toolchain,
  and the lightest memory profile (~10 GB FP16 / ~6 GB INT8 / ~4 GB INT4).
- Weights auto-download from Hugging Face; `mlx-forge` can convert from the
  original PyTorch checkpoints, including 8/4-bit quantisation for 16 GB Macs.
- Dependencies for the MLX path: `mlx`, `mlx-arsenal`, `safetensors`, Pillow,
  `trimesh`, `scikit-image`, PyMCubes, scipy, plus stage 2: `xatlas`,
  `opencv-python`, `pymeshlab`, `omegaconf`, `huggingface_hub`. (The repo's
  `requirements.txt` is the original PyTorch/CUDA list — the MLX path needs a
  trimmed environment, not that file.)
- **Licence is the problem.** Tencent Hunyuan 3D 2.1 Community License:
  the grant "DOES NOT APPLY IN THE EUROPEAN UNION, UNITED KINGDOM AND SOUTH
  KOREA". Also: 1M-MAU commercial cap, no training other models on outputs,
  attribution on redistribution. For personal local use in the EU this is a
  grey area at best — strictly, there is no licence grant there. Tencent
  claims no rights in Outputs, but the *use of the weights* is what is
  unlicensed. If Lorenzo ever ships anything with this, it is a legal review,
  not a formality.
- Weaknesses: community fork, single maintainer; stage 2 is slow (~9 min on
  an M2 Pro); the dependency stack is heavier to tame under uv than
  trellis-silicon's locked environment.

### 3.3 Considered and rejected

- **TripoSR** — fast and image-to-3D, but 2024-era, shape-only, no texture.
  Quality is dated; not worth the integration.
- **Shap-E (OpenAI)** — old, low quality, effectively unmaintained.
- **Stable Fast 3D (Stability)** — Stability Community License is
  research/non-commercial; same trap as Hunyuan but stricter.
- **ComfyUI as the embedded engine** — wrong shape. ComfyUI is a server with
  its own graph runtime; Dream's pattern is a subprocess worker with a spec
  file and JSON lines. Embedding ComfyUI would mean running a second server
  and translating its protocol, for no gain — it would just wrap the same
  models with extra layers.
- **Apple Object Capture / RealityKit** — photogrammetry from real photos,
  not generative. Different tool, different input.
- **`pedronaugusto/trellis2-apple`** — a TRELLIS.2 MLX-backend fork. Exists
  and is interesting (MLX + TRELLIS.2 would be the best of both), but it is
  younger than trellis-silicon, has no measured M5 numbers or CI story yet.
  Worth watching; not the v1 bet.
- **Hunyuan3D-2mini** — 5 GB VRAM class, lighter but lower quality. Could be
  a future "draft mode" for 3D (fast shape previews), not the main engine.

### 3.4 Both are possible at once

The `WorkerLauncher` seam means Dream could ship both workers and pick per
job or per config (`DREAM_3D_ENGINE = trellis | hunyuan`). The engine does
not care which script the launcher spawns. v1 should pick one; the seam keeps
the door open.

## 4. What would need extending

The reference feature is the template — it touched exactly these layers. A
`MODEL3D` job kind follows the same path.

### 4.1 Data model

- `dream/models.py` — add `JobKind.MODEL3D`. New `Job` fields:
  `input_image_path` (the source image; could reuse the `reference_paths`
  pattern), `asset_format` (`"glb"` for v1), `texture` (bool — shape-only vs
  full PBR).
- `dream/storage.py` — new columns via the existing `_ADDED_COLUMNS`
  migration list (`input_image_path`, `asset_format`, `texture`). The save /
  move / draft-cleanup logic is path-based and needs no change.

### 4.2 Engine

- `dream/engine.py`:
  - a `model3d()` submit method, mirroring `reference()` (engine.py:308):
    validate the input image exists, run the content rule on the texts,
    enqueue. Optional chaining: `--from-job <image_job_id>` reuses a
    finished Dream image as the source (sets `source_job_id`, like upscale).
  - `_build_model3d_spec()` (mirror `_build_reference_spec`, engine.py:1472)
    producing the worker spec: `input_image_path`, `output_path`, `steps`,
    `seed`, `pipeline_type`, `texture`.
  - dispatch in `_process_job` (the `elif job.kind is ...` chain,
    engine.py:1361) and the new script in `WORKER_SCRIPTS` (engine.py:76).
  - `_needs_model(job)` (engine.py:748) → False for image-first 3D jobs: no
    prompt model is loaded, same as reference jobs.
  - content rule: text-only check as today. The input image cannot be judged
    without loading a vision model — document the same fail-closed policy
    reference jobs use (engine.py:376-386): an ASK verdict fails the job
    because no prompt model is loaded to answer it.
  - output extension: the draft/output naming is `<job-id>.png` for images;
    generalise to the kind's format (`.glb`). Everything downstream (save,
    watch, cleanup, hook) is path-based and unaffected.

### 4.3 Worker

- New `dream/trellis_worker.py` (or `hunyuan3d_worker.py`), same contract as
  `mflux_reference_worker.py`: runs under its own Python, never imports
  `dream`, reads one spec JSON from argv[1], writes JSON lines
  (`progress` / `log` / `done` / `error`), exits 0/non-zero.
  - SIGTERM handler for mid-job cancel (the reference worker's pattern).
  - progress events from the denoising steps; the texture stage (if Hunyuan)
    emits a second phase — the protocol already carries arbitrary progress,
    or add a `stage` field.
  - atomic output write (`.partial` → rename), as the reference worker does.
  - report `peak_memory_gb` from the framework's peak-memory API.
  - optional: a preview render. `trellis-silicon` ships
    `tools/render_preview.py` (headless turntable renders); if it works on
    this Mac, the worker can emit a `preview.png` next to the GLB and the
    existing watch/MCP "return the file path" flow keeps working image-style.
    This is the cleanest answer to "GLB has no native preview" — see §5.3.

### 4.4 Settings

- `.env.example` + `dream/settings.py`: `DREAM_3D_PYTHON` (the path to the
  3D engine's venv — same pattern as `DREAM_MFLUX_PYTHON`), optionally
  `DREAM_3D_WEIGHTS_DIR` (override the auto-download location), and if both
  engines are supported, `DREAM_3D_ENGINE`.

### 4.5 Interfaces

- `dream/api.py` — `POST /jobs/3d` (or extend `POST /jobs` with a kind).
  Bearer auth and the 202-at-once pattern unchanged.
- `dream/cli.py` — `dream model3d --image <path>` /
  `dream model3d --from-job <id> [--no-texture] [--format glb]`.
- `dream/mcp_server.py` — a `generate_3d_model` tool, thin API client, same
  "return the job id at once, end your turn" description as
  `generate_image`.

### 4.6 Tests and docs

- Mirror the reference feature's test set (its commit 0cb4ff7 covers engine,
  api, cli, mcp, storage, worker): a fake 3D worker driven by `spec.simulate`,
  the memory-handling tests reuse the existing fake oMLX unchanged, plus
  spec-builder and dispatch tests.
- README section, PLAN.md status, and an extension of `scripts/acceptance.sh`
  (the real run is operator-driven, as always).

### 4.7 What does NOT need changing

- The whole memory orchestration: record → quiescence → unload → confirm →
  generate → restore-once, `state.json` crash recovery, orphan-worker kill.
  All worker-agnostic.
- `worker.py` (`WorkerLauncher`), `omlx.py`, `content_rule.py`,
  `prompt_writer.py` (unless description-first 3D is wanted), storage save /
  cleanup, hooks, API auth.

This is the point of the study: the expensive, delicate 80% of Dream already
works for any engine that speaks the worker protocol.

## 5. Design decisions (need Lorenzo's call)

1. **Engine**: TRELLIS.2/trellis-silicon (MIT, measured on this machine,
   ~2.4 min, 17–18.5 GB peak) vs Hunyuan3D-2.1-mlx (MLX, ~10 GB peak, but
   licence void in the EU and a slower stage 2). Recommendation: TRELLIS.2
   for v1; the seam allows Hunyuan later.
2. **Input**: file path only, or also chaining from a finished Dream image
   job (`--from-job`)? Recommendation: both — the image→3D chain is the
   feature that makes Dream more than the sum of its parts, and the engine
   already stores the image path and `source_job_id`.
3. **Preview**: GLB has no native macOS Quick Look. Options: (a) `open` the
   file with the default app; (b) export USDZ (native Quick Look + AR Quick
   Look on iPhone) as an extra format; (c) worker-rendered preview PNG (see
   §4.3). Recommendation: (c) if the headless renderer works on this Mac,
   (a) as the fallback; (b) later.
4. **Content rule for input images**: text-only fail-closed check (cheap,
   consistent with reference jobs) vs loading a vision model to judge the
   image (memory cost, breaks the "no prompt model for this job kind"
   invariant). Recommendation: text-only for v1, documented.
5. **Texture on by default?** TRELLIS-512 with baked PBR costs little extra
   wall time; shape-only is the fast path. Recommendation: texture on, with
   `--no-texture` for drafts.

## 6. Risks and unknowns

- **Thermals**: fanless M5 on a ~2.4 min run is fine; the 8-min 1024
  pipelines would throttle. v1 stays on the 512 pipeline. Untested on this
  exact machine beyond the port's own measurements — the C0 spike settles it.
- **Port maturity**: trellis-silicon is young (20 stars, one maintainer).
  Mitigations: pinned upstream commit, locked deps, CI, deterministic gate.
  Still a bus-factor risk; the Hunyuan fork has the same issue plus a
  licence problem.
- **Gated weights**: TRELLIS.2 needs an HF account and DINOv3 approval
  (usually instant). Hunyuan MLX weights are ungated but auto-download ~6–12 GB.
- **Metal Toolchain build step**: without it, trellis-silicon runs in a
  degraded mode (slower decode, no remesh, KDTree baker). The spike should
  build it properly.
- **Mesh quality at 512**: ~187K faces after decimation — fine for props and
  stylised assets, not hero assets. Hero quality means the 1024 pipelines,
  which do not fit comfortably on a fanless 32 GB.
- **Content rule blind spot**: the input image is not judged (no vision
  model loaded). Same class of gap as reference jobs; document it.
- **License posture** (Hunyuan path only): EU/UK/KR void, 1M MAU cap,
  no-train-on-outputs. Personal use is a grey area; anything shipped is a
  legal review. TRELLIS.2 (MIT) + DINOv3 (commercial-OK Meta license) has no
  such issue.

## 7. Proposed phasing (if green-lit)

- **C0 — spike (operator, ~half a day)**: install trellis-silicon per its
  README (Metal Toolchain, setup.sh, HF auth), run one real image, record
  peak memory, wall time and thermal behaviour on this machine. This is the
  risk gate: if memory or thermals misbehave, the plan changes before any
  Dream code is written. (~15 GB download.)
- **C1 — models + storage**: `JobKind.MODEL3D`, fields, `_ADDED_COLUMNS`,
  tests.
- **C2 — engine**: `model3d()`, spec builder, dispatch, `_needs_model`,
  content-rule policy, output-extension generalisation, tests.
- **C3 — worker**: `trellis_worker.py` under a new venv (`DREAM_3D_PYTHON`),
  protocol, cancel, atomic write, preview render, fake-worker tests.
- **C4 — API + CLI**: `POST /jobs/3d`, `dream model3d`, tests against a real
  uvicorn server (the established pattern).
- **C5 — MCP**: `generate_3d_model` tool, tests.
- **C6 — docs + acceptance**: README, PLAN.md, `scripts/acceptance.sh`
  extension.

Each step committed on a feature branch, tested, as the reference feature was.

## 8. Sources

- trellis-silicon README (measured M5/32GB numbers, requirements, Metal
  Toolchain, gated DINOv3): https://github.com/sanchez-kim/trellis-silicon
- TRELLIS.2 (MIT, 4B, PBR, official 24 GB NVIDIA requirement):
  https://github.com/microsoft/TRELLIS.2 , https://huggingface.co/microsoft/TRELLIS.2-4B
- Hunyuan3D-2.1-mlx README (MLX port, memory table, stage 2, validation):
  https://github.com/dgrauet/Hunyuan3D-2.1-mlx
- Tencent Hunyuan 3D 2.1 Community License (EU/UK/KR exclusion, MAU cap):
  https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1/blob/main/LICENSE
- Meta DINOv3 License (gated, commercial-OK):
  https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m
- trellis2-apple (TRELLIS.2 MLX fork, to watch):
  https://github.com/pedronaugusto/trellis2-apple
- Dream's own extension template: commits f016ba3..d275153 (reference
  feature), docs/PLAN.md §7 (worker protocol), dream/worker.py (the seam).