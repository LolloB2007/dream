# Dream

Local images and 3D models on macOS: pictures with MFlux (Qwen-Image-2.1 /
"Omni"), textured 3D assets with Pixal3D.

| You want | Command |
| --- | --- |
| an image from a description or a finished prompt | `dream submit` |
| an image made from your own pictures | [`dream reference`](#reference-images) |
| a larger version, 2x to 4x | [`dream upscale`](#upscaling) |
| a textured 3D model (GLB) from a picture or a description | [`dream model3d`](#3d-assets) |
| that model with exactly the number of polygons you choose | [`dream model3d --polygons N`](#choosing-the-number-of-polygons) |

Dream runs one job at a time. On a Mac the chat LLM (served by oMLX) and the
image or 3D model compete for the same unified memory, so Dream unloads the
LLM, does the job in its own process, then loads exactly the models that were
there before.

It exposes an HTTP API, a command line and an MCP server.

## How it works

One long-running **service** process hosts the queue engine and the HTTP API.
The CLI and the MCP server are thin HTTP clients of the API — no logic of
their own.

For every run (a consecutive batch of queued jobs):

1. Record which models oMLX currently has loaded.
2. Wait for quiescence — no active oMLX requests for a grace period — so a
   chat request is never aborted.
3. Unload the recorded models and confirm through the status endpoint that
   they are really gone. If a model stays loaded, the image does not start.
4. Run one image in its own worker subprocess (MFlux), one job at a time.
5. When the queue is empty, load again exactly the recorded models, and
   nothing else.

### A separate prompt model

A large chat model is slow to share the memory with. Set `DREAM_PROMPT_MODEL`
to a small model and it writes the prompts instead. Dream then never loads two
models at once:

1. Record the loaded models, wait for quiescence, unload them and confirm.
2. Load the prompt model, write every prompt that is waiting, unload it and
   confirm.
3. Make the images.
4. Load the recorded models again.

Step 2 is skipped when every job already has a finished prompt. A description
that arrives while images are being made also uses the prompt model, never the
chat model. After a failure, a cancel, a stop or a crash the prompt model is
unloaded before the recorded models come back.

The recorded list is written to disk *before* unloading, so a Dream that is
killed mid-image restores the models on its next start and kills the
orphaned worker.

## Content rule

Dream refuses sexual content that involves a minor, or a real, identifiable
person. **There is no setting to turn this off.**

- It reads the description, the change instruction, the finished prompt and the
  prompt the model wrote, together, before anything is generated.
- A word check comes first and needs no model. Text with nothing sexual in it
  passes. Sexual content with any sign of a minor is refused at once. "Girl"
  and "boy" count as minors there, so call adults adults.
- Everything else that is sexual or suggestive is judged by the prompt model
  (`DREAM_PROMPT_MODEL`, or the chat model). This also applies to finished
  prompts, so those need oMLX.
- If there is no clear answer, the job fails and no image is made.

The word lists are mostly English and the judgement is only as good as the
model that makes it. The rule reduces the risk; it does not remove your
responsibility for what you make.

## Preference questions

Before the prompt model writes an image prompt from a plain-language
`--description`, it asks **one round of 3–5 short preference questions** —
style, mood, palette, lighting, composition — about only what the description
leaves open. You answer once; the prompt is then written from the description
plus your answers. One round, never a second.

A job that asks pauses in the `waiting_input` state and leaves the queue: it
holds no model in memory and blocks nothing. Answer it with
`dream answer <job_id> <answer> ...` (or `--skip` to proceed without), or let
`dream watch <job_id>` prompt you inline; over MCP, `get_job` shows the
questions and `answer_job` submits the answers. Change/edit and upscale jobs
never ask.

The round is **on by default**; set `ask_questions = false` under
`[prompt_writer]` in `config.toml` to turn it off. A broken question round
fails open: the job proceeds from the description alone.

## Requirements

- macOS, Python 3.11+, [uv](https://docs.astral.sh/uv/).
- An oMLX server running locally (for prompt writing and memory management).
- The MFlux image engine as a uv tool, **version 0.25.0 or newer** (0.24.0
  silently applies only part of the turbo adapter).
- Model weights: the Omni / Qwen-Image model directory and the turbo adapter
  safetensors. Dream does not include or download weights.
- Optional, each for one feature:
  - upscaling: the SeedVR2 7B weights ([Upscaling](#upscaling));
  - 3D assets: the `pixal3d.cpp` engine and the Pixal3D weights
    ([docs/3D.md](docs/3D.md));
  - choosing the number of polygons: the `hullyeah` binary with Dream's patch
    ([docs/3D.md](docs/3D.md#reducing-polygons-optional)).

## Install

```sh
uv sync
cp .env.example .env   # then fill in real values; .env is git-ignored
```

Secrets and machine-specific paths live in `.env` (see `.env.example` — every
key is explained there). Modes, memory handling and prompt-writer settings
live in `config.toml`, which is safe to commit.

## Run the service

```sh
uv run dream start          # start in the background
uv run dream stop           # stop it
uv run dream serve          # or run in the foreground
```

The API binds to `127.0.0.1` only and requires a bearer token
(`DREAM_API_TOKEN`) on every endpoint.

## Command line

```sh
uv run dream submit --description "a red fox crossing a snowy forest at dawn"
uv run dream submit --prompt "a finished prompt, skips the LLM" --mode final --seed 42
uv run dream watch <job_id>        # poll until the job finishes
uv run dream list                  # recent jobs
uv run dream upscale <job_id>      # a 2x larger version, as a new job (--factor 2-4)
uv run dream reference --prompt "..." --reference <path> [--reference <path> ...]  # a new image guided by reference images (first is the edit source)
uv run dream model3d --image <path>      # a 3D asset (GLB) from an image; also --from-job <id> or --description "..." (--polygons N for N triangles, --no-texture for a fast draft)
uv run dream save <job_id>         # move a finished draft to the output folder
uv run dream cancel <job_id>
uv run dream answer <job_id> <answer> ...  # answer a waiting job's questions
uv run dream answer <job_id> --skip       # proceed without answering
```

A `--description` is turned into a prompt by the local LLM (oMLX); a
`--prompt` is used as-is. Text in double quotation marks is lettering: it must
appear in the prompt unchanged, or the job fails.

## HTTP API

All endpoints require `Authorization: Bearer <DREAM_API_TOKEN>`.

| endpoint | method | purpose |
| --- | --- | --- |
| `/jobs` | POST | submit (`description` or `prompt`, optional `mode`, `seed`, `width`, `height`); returns the job id at once (202) |
| `/jobs` | GET | list jobs (`?limit=`) |
| `/jobs/{id}` | GET | status/details |
| `/jobs/{id}/cancel` | POST | cancel a queued or generating job |
| `/jobs/{id}/answers` | POST | answer a waiting job's preference questions (an empty list skips) |
| `/jobs/{id}/save` | POST | move a finished draft to the output folder |
| `/jobs/{id}/change` | POST | edit an earlier job's prompt with an instruction; the new job reuses its seed, size and mode (**experimental**, see below) |
| `/jobs/{id}/upscale` | POST | make a larger version of a finished image (optional `factor`, 2 to 4); returns a new job id (202) |
| `/reference` | POST | a new image guided by reference images (`prompt`, `reference_paths`, optional `seed`, `width`, `height`); returns a new job id (202) |
| `/model3d` | POST | a 3D asset (GLB) from exactly one of `image_path`, `from_job` or `description` (optional `polygons`, `texture`, `seed`); returns a job id (202) |
| `/jobs/{id}` | DELETE | delete the record and the draft file (refuses to delete saved images) |
| `/health` | GET | liveness |

## MCP server

```sh
uv run python -m dream.mcp_server
```

A stdio MCP server exposing ten tools: `generate_image`, `get_job`,
`list_jobs`, `cancel_job`, `save_image`, `change_image`, `upscale_image`, `answer_job`, `generate_from_reference`, `generate_3d_model`. It reads
`DREAM_API_URL` (or `DREAM_API_PORT`) and `DREAM_API_TOKEN` from the
environment or `.env`.

`generate_image` returns the job id straight away — its description tells the
calling model to end its turn and check later, because Dream is about to
unload the model that serves it in order to free memory for the image. A
finished job returns the file path.

## Jobs and files

States: `queued` → (`waiting_input` for a description job that asked) →
(`writing_prompt`) → `unloading` → `generating` → `done` | `failed` | `cancelled`. `saved` (0/1) is orthogonal to the state.

Images are named `<job-id>.png` (the job's uuid hex) — never the prompt. Unsaved
drafts live in the state directory (`DREAM_STATE_DIR`, default `~/.dream`)
and are deleted after `draft_retention_days` (default 7, `0` = never). On
save the file moves to `DREAM_OUTPUT_DIR`. Saved images are never deleted by
Dream. The prompt is never embedded in the image (metadata embedding is off).

## Upscaling

`dream upscale <job_id>` enlarges a finished image with SeedVR2 7B, which runs
on MFlux. Set `DREAM_UPSCALE_MODEL` to the folder of
[`benc0/SeedVR2-7B-mlx-int8`](https://huggingface.co/benc0/SeedVR2-7B-mlx-int8)
(9.3 GB, Apache 2.0); without it, upscale requests are refused.

- The original never changes. The result is a new draft with its own id;
  `source_job_id` points to the original.
- Only images that Dream made can be upscaled, by job id.
- The factor is 2, 3 or 4, and the long side of the result is at most 4096
  pixels.
- It waits in the same queue as images, with the same memory hand-off.
- SeedVR2 works in one step, so there is no step count: `watch` shows how long
  it has been running. A cancel ends the process at once.
- To change an upscaled image, change the original and upscale again.

## Reference images

`dream reference --prompt "..." --reference <path>` generates a new image
guided by reference images, using MFlux's Qwen-Image-2.1 edit pipeline. The
first reference image is the edit source; up to 10 are allowed. The prompt is
your own instruction for the edit.

- Reference images are file paths on disk; they must exist and are only read.
  A file that disappears before the job runs fails the job.
- The content rule checks the prompt. A clear violation fails the job; a merely
  suggestive prompt fails closed, because reference jobs load no prompt model
  to judge it.
- No prompt model is loaded; steps and guidance come from the default mode.
- It waits in the same queue as images, with the same memory hand-off. The
  edit pipeline loads a vision tower, so it uses more memory than txt2img.
- Width and height must be multiples of 32 and at most 4096 pixels.

## 3D assets

`dream model3d` turns one image into a textured 3D asset (a GLB) with
[Pixal3D](https://github.com/TencentARC/Pixal3D), run by the `pixal3d.cpp`
engine. Set `DREAM_3D_ENGINE` and `DREAM_3D_MODEL`; without them, 3D requests
are refused. [docs/3D.md](docs/3D.md) explains the installation, good input
pictures and the limits. Exactly one input is required:

- `--image <path>` — an image file on disk. It must exist and is only read.
- `--from-job <id>` — a finished Dream image job to chain from.
- `--description "..."` — a plain-language description. Dream makes an image
  first (the normal description pipeline), and the 3D asset follows when that
  image is done; the job id returned is the image job's.

`--no-texture` skips the texture bake for a fast geometry-only draft. The
asset is written as `<job-id>.glb` and saved like any other draft.

- The input image is never judged by the content rule (it carries no text); a
  `--description` is judged through the image job's normal path. This is the
  same text-only policy as reference jobs, documented rather than hidden.
- No prompt model is loaded for a 3D job; the chat LLM is freed for the asset
  and restored afterwards, exactly like an image.
- `watch` counts the steps of all passes together. After the last step the
  engine still cleans the mesh and bakes the texture.
- It is slow: a detailed building took 17 minutes on a base M5.
- A cancel stops the engine at once.
- The engine's resolution (1024) and texture size (2048) are fixed.

### Choosing the number of polygons

The engine makes very dense models: a cathedral came out at 995,060 triangles.
`--polygons N` gives you the asset with N triangles instead (100 to 200,000),
with the colours, roughness and metalness baked onto the smaller model:

```sh
dream model3d --image house.png --polygons 600       # the asset, with 600 triangles
dream model3d --from-job <that job> --polygons 150   # the same model, smaller
```

- The full model is kept next to the small one, so another number takes
  seconds, not a new generation. The cathedral took 24 seconds for 12,000
  triangles and 7 for 400, on a base M5.
- The outer surface is rebuilt before it is simplified, so the result is one
  clean shell. Parts inside the model that nobody can see are lost.
- Fine detail goes first. At a few hundred triangles a building keeps its
  outline, and the texture does the rest.
- Over HTTP and MCP the same option is called `polygons`.
- It needs `DREAM_3D_REDUCER`, the `hullyeah` binary
  ([docs/3D.md](docs/3D.md#reducing-polygons-optional)).

## Configuration

`config.toml` (safe to commit):

- `default_mode`, `draft_retention_days`
- `[modes.draft]` / `[modes.final]` — steps, guidance, turbo adapter,
  negative prompt. Add new modes by copying a block.
- `[memory]` — `enabled` (false disables all unload/restore),
  `grace_period_seconds`, `max_wait_seconds`
- `[prompt_writer]` — temperature, max words, timeout, `ask_questions` (the
  preference-question round, on by default); system prompts have code defaults
  and can be overridden

`.env` (secrets / machine-specific): `DREAM_OMLX_URL`, `DREAM_OMLX_API_KEY`,
`DREAM_OMLX_MODEL`, `DREAM_PROMPT_MODEL` (optional: a separate, smaller model
that writes prompts; when empty, `DREAM_OMLX_MODEL` writes them),
`DREAM_API_TOKEN`, `DREAM_API_PORT`, `DREAM_MFLUX_PYTHON`,
`DREAM_MODEL_PATH`, `DREAM_TURBO_ADAPTER`, `DREAM_UPSCALE_MODEL` (optional),
`DREAM_3D_ENGINE` and `DREAM_3D_MODEL` (optional: the pixal3d.cpp binary and its
weights folder, for 3D assets), `DREAM_3D_REDUCER` (optional: the hullyeah
binary, for `--polygons`),
`DREAM_OUTPUT_DIR`,
`DREAM_STATE_DIR`, `DREAM_HOOK`.

### Hook

`DREAM_HOOK` is an optional command run when a job ends, with
`DREAM_JOB_ID`, `DREAM_JOB_STATUS`, `DREAM_JOB_PATH` (and `DREAM_JOB_ERROR`)
in its environment.

## Tests

```sh
uv run pytest
```

The suite never touches a real oMLX server or starts a real image
generation: it runs against a fake oMLX HTTP server and a fake image worker.

## Acceptance run

The real end-to-end run on real hardware is `scripts/acceptance.sh` — it asks
before touching anything, submits one real image job, verifies the image and
the model restore, writes `acceptance-report.md` (git-ignored), and cancels
the job on interrupt so the models are restored. With `DREAM_UPSCALE_MODEL`
set, it then offers to upscale that image and checks the result.

## Known limits

- **Change (edit) is experimental**: nobody has verified that the same seed
  keeps the picture similar with this model.
- A description/change job submitted mid-run (after the LLM was already
  unloaded) requires Dream to load the LLM to write the prompt, then unload
  it again before generating.
- oMLX exposes one server-wide `active_requests` aggregate, so Dream waits
  conservatively even if the active request belongs to a model it is not
  unloading.
- ETA is estimated from recent step durations; steps slow down as the fanless
  Mac heats up.

## Documentation

- `docs/3D.md` — 3D assets: installing the engine and the polygon reducer, good
  input pictures, limits.
- `docs/PLAN.md` — the build plan and its status.
- `docs/OMLX-NOTES.md` — oMLX findings (active requests, unload semantics)
  with source locations.

## License

MIT — see `LICENSE`.