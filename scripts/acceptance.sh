#!/usr/bin/env bash
#
# Dream acceptance run — the real end-to-end run, by the operator.
#
# Asks before touching anything real, submits one real image job through the
# Dream API, watches it to completion, verifies the image exists and that the
# oMLX models recorded before the run are loaded again afterwards, and writes
# a Markdown report (acceptance-report.md, git-ignored).
#
# On interrupt (Ctrl-C) it cancels the job so the engine kills the worker and
# restores the recorded models when its queue drains, writes a partial report
# and exits. A Dream service killed hard is covered by state.json on its next
# start.
#
# Credentials come from .env and are never printed. They are handed to curl
# through a stdin config, so they never appear in process arguments (ps) or
# in logs either.
#
# Usage: scripts/acceptance.sh
#   DREAM_ACCEPTANCE_TIMEOUT  seconds to wait for the job (default 1800)

set -u -o pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

REPORT_FILE="$REPO_ROOT/acceptance-report.md"
JOB_TIMEOUT="${DREAM_ACCEPTANCE_TIMEOUT:-1800}"
RESTORE_TIMEOUT=300
POLL_SECONDS=5

# A fixed, invented description. Submitted as a description so the run
# exercises the whole pipeline: prompt writer, quiescence wait, unload,
# worker, restore.
DESCRIPTION="a red fox crossing a snowy forest at dawn, soft golden light, photorealistic"

# State used by the report and the interrupt handler.
JOB_ID=""
MODELS_BEFORE=""
MODELS_AFTER=""
MISSING_MODELS=""
J_STATE="" J_PATH="" J_PROMPT="" J_SEED="" J_MODE="" J_ERROR="" J_STEP="" J_TOTAL="" J_ETA=""
IMAGE_OK=0
IMAGE_SIZE=""
RESTORED=1
DURATION=0
REASONS=""
STARTED_AT="$(date '+%Y-%m-%d %H:%M:%S %Z')"
T0=$SECONDS
EXTRA_NOTES=""
VERSION="$(uv run python -c 'import dream; print(dream.__version__)' 2>/dev/null || echo unknown)"
GIT_HASH="$(git -C "$REPO_ROOT" rev-parse --short HEAD 2>/dev/null || echo unknown)"

# --- helpers ---------------------------------------------------------------

say() { printf '%s\n' "$*"; }

ask() { # ask "prompt" — succeeds only on y / yes; anything else aborts
  local reply=""
  printf '%s ' "$1"
  read -r reply || reply=""
  case "$reply" in
    [Yy] | [Yy][Ee][Ss]) return 0 ;;
    *) return 1 ;;
  esac
}

add_note() { EXTRA_NOTES="${EXTRA_NOTES}$1\n"; }

json_get() { # json_get KEY — reads JSON from stdin, prints one top-level value
  uv run python -c '
import json, sys
try:
    d = json.load(sys.stdin)
except Exception:
    sys.exit(1)
v = d.get(sys.argv[1]) if isinstance(d, dict) else None
if isinstance(v, (dict, list)):
    print(json.dumps(v))
elif v is not None:
    print(v)
' "$1"
}

job_fields() { # reads a job JSON from stdin; prints \037-separated fields
  # \037 (unit separator) is not IFS whitespace, so empty fields survive;
  # newlines inside a field are flattened so the herestring read stays intact.
  uv run python -c '
import json, sys
try:
    d = json.load(sys.stdin)
except Exception:
    sys.exit(1)
def g(k):
    v = d.get(k)
    if v is None:
        return ""
    return str(v).replace("\n", " ").replace("\r", " ")
print("\037".join(g(k) for k in
      ("state", "path", "prompt", "seed", "mode", "error",
       "step", "total_steps", "eta_seconds")))
'
}

list_or_none() { # list_or_none "<newline-separated list>"
  if [ -n "$1" ]; then
    printf '%s\n' "$1" | while IFS= read -r line; do
      [ -n "$line" ] && printf '  - %s\n' "$line"
    done
  else
    printf '  (none)\n'
  fi
}

dream_api() { # dream_api METHOD PATH [JSON_BODY] — prints the response body.
  # The bearer token goes through curl's stdin config, never through argv.
  local method="$1" path="$2" body="${3:-}"
  local -a args=(-sS -X "$method" -H "Content-Type: application/json")
  if [ -n "$body" ]; then
    args+=(-d "$body")
  fi
  printf 'header = "Authorization: Bearer %s"\n' "${DREAM_API_TOKEN:-}" |
    curl -sS -K - "${args[@]}" "${DREAM_API_BASE}${path}"
}

omlx_api() { # omlx_api PATH — read-only GET against oMLX; key never in argv
  local path="$1"
  if [ -n "${DREAM_OMLX_API_KEY:-}" ]; then
    printf 'header = "Authorization: Bearer %s"\n' "$DREAM_OMLX_API_KEY" |
      curl -sS -K - "${DREAM_OMLX_URL}${path}"
  else
    curl -sS "${DREAM_OMLX_URL}${path}"
  fi
}

loaded_models() { # prints one loaded oMLX model id per line
  omlx_api /v1/models/status | uv run python -c '
import json, sys
try:
    d = json.load(sys.stdin)
except Exception:
    sys.exit(1)
models = d.get("models", []) if isinstance(d, dict) else d
for m in models:
    if isinstance(m, dict) and m.get("loaded") and m.get("id"):
        print(m["id"])
'
}

write_report() { # write_report VERDICT
  local verdict="$1"
  local home="${HOME:-}"
  local red_path="$J_PATH"
  if [ -n "$home" ]; then
    red_path="${red_path/#$HOME/~}"
  fi
  {
    printf '# Dream acceptance report\n\n'
    printf -- '- Date: %s\n' "$STARTED_AT"
    printf -- '- Dream version: %s (git %s)\n' "$VERSION" "$GIT_HASH"
    printf -- '- Outcome: **%s**\n' "$verdict"
    if [ -n "$REASONS" ]; then
      printf -- '- Reasons:\n'
      printf '%b' "$REASONS" | while IFS= read -r line; do
        [ -n "$line" ] && printf '  - %s\n' "$line"
      done
    fi
    printf '\n## Run\n\n'
    printf -- '- Description submitted: "%s"\n' "$DESCRIPTION"
    printf -- '- Job id: %s\n' "${JOB_ID:-<none>}"
    printf -- '- Mode: %s\n' "${J_MODE:-<unknown>}"
    printf -- '- Seed: %s\n' "${J_SEED:-<unknown>}"
    printf -- '- Final state: %s\n' "${J_STATE:-<unknown>}"
    if [ -n "$J_ERROR" ]; then
      printf -- '- Error: %s\n' "$J_ERROR"
    fi
    printf -- '- Duration: %ss\n' "$DURATION"
    printf '\n## Prompt\n\n'
    if [ -n "$J_PROMPT" ]; then
      printf '%s\n' "$J_PROMPT"
    else
      printf '(no prompt recorded)\n'
    fi
    printf '\n## Image\n\n'
    printf -- '- Path: %s\n' "${red_path:-<none>}"
    if [ "$IMAGE_OK" -eq 1 ]; then
      printf -- '- Exists: yes (%s bytes)\n' "$IMAGE_SIZE"
    else
      printf -- '- Exists: no\n'
    fi
    if [ -n "${UP_RESULT:-}" ]; then
      printf '\n## Upscale\n\n- Job id: %s\n- Result: %s\n' "${UP_ID:-<none>}" "$UP_RESULT"
    fi
    if [ -n "${M3D_RESULT:-}" ]; then
      printf '\n## 3D asset\n\n- Job id: %s\n- Result: %s\n' "${M3D_ID:-<none>}" "$M3D_RESULT"
    fi
    printf '\n## Memory hand-off\n\n'
    printf 'Models loaded before the run:\n'
    list_or_none "$MODELS_BEFORE"
    printf '\nModels loaded after the run:\n'
    list_or_none "$MODELS_AFTER"
    printf '\n'
    if [ -z "$MODELS_BEFORE" ]; then
      printf -- '- Restored: nothing was loaded before, nothing to restore\n'
    elif [ "$RESTORED" -eq 1 ]; then
      printf -- '- Restored: yes, every recorded model is loaded again\n'
    else
      printf -- '- Restored: NO — still missing:\n'
      list_or_none "$MISSING_MODELS"
    fi
    printf '\n## Notes\n\n'
    if [ -n "$EXTRA_NOTES" ]; then
      printf '%b' "$EXTRA_NOTES" | while IFS= read -r line; do
        [ -n "$line" ] && printf -- '- %s\n' "$line"
      done
    fi
    printf -- '- This report is git-ignored; the home directory is redacted to ~.\n'
    if [ "$J_STATE" = "done" ] && [ "$IMAGE_OK" -eq 1 ]; then
      printf -- '- The image is a draft until saved: uv run dream save %s\n' "${JOB_ID:-<id>}"
    fi
  } >"$REPORT_FILE"
}

on_interrupt() {
  trap - INT TERM
  printf '\ninterrupted — cancelling job %s so Dream can restore the models...\n' \
    "${JOB_ID:-<none>}"
  if [ -n "$JOB_ID" ]; then
    dream_api POST "/jobs/$JOB_ID/cancel" >/dev/null 2>&1 || true
    local i=0 st=""
    while [ "$i" -lt 60 ]; do
      st="$(dream_api GET "/jobs/$JOB_ID" 2>/dev/null | json_get state 2>/dev/null || true)"
      case "$st" in
        cancelled | failed | done) break ;;
      esac
      sleep 1
      i=$((i + 1))
    done
  fi
  add_note "interrupted by the user; the job was cancelled so the engine could restore the recorded models."
  DURATION=$((SECONDS - T0))
  write_report "INTERRUPTED"
  printf 'partial report: %s\n' "$REPORT_FILE"
  printf 'Dream restores the recorded models when its queue drains; a hard kill\nof the service is covered by state.json on its next start.\n'
  exit 130
}

# --- preflight (nothing real is touched before this point) -----------------

if ! command -v uv >/dev/null 2>&1; then
  say "uv is not installed — see https://docs.astral.sh/uv/."
  exit 1
fi
if [ ! -f .env ]; then
  say "no .env file in $REPO_ROOT — copy .env.example to .env and fill it in."
  exit 1
fi
set -a
# shellcheck disable=SC1091
. ./.env
set +a

DREAM_API_BASE="${DREAM_API_URL:-http://127.0.0.1:${DREAM_API_PORT:-8765}}"
DREAM_API_BASE="${DREAM_API_BASE%/}"

MISSING=""
for var in DREAM_API_TOKEN DREAM_OMLX_URL DREAM_OMLX_MODEL DREAM_MFLUX_PYTHON DREAM_MODEL_PATH; do
  if [ -z "${!var:-}" ]; then
    MISSING="${MISSING}  - $var is not set in .env\n"
  fi
done
if [ -n "${DREAM_MFLUX_PYTHON:-}" ] && [ ! -x "$DREAM_MFLUX_PYTHON" ]; then
  MISSING="${MISSING}  - DREAM_MFLUX_PYTHON is not executable: $DREAM_MFLUX_PYTHON\n"
fi
if [ -n "${DREAM_MODEL_PATH:-}" ] && [ ! -d "$DREAM_MODEL_PATH" ]; then
  MISSING="${MISSING}  - DREAM_MODEL_PATH is not a directory: $DREAM_MODEL_PATH\n"
fi
if [ -n "$MISSING" ]; then
  say ".env is incomplete:"
  printf '%b' "$MISSING"
  exit 1
fi
if [ -z "${DREAM_TURBO_ADAPTER:-}" ] || [ ! -f "${DREAM_TURBO_ADAPTER:-}" ]; then
  say "warning: DREAM_TURBO_ADAPTER is unset or missing — draft-mode jobs will"
  say "warning: fail without it (final mode does not need it)."
fi

trap on_interrupt INT TERM

# --- service and oMLX reachability (read-only) -----------------------------

if ! dream_api GET /health >/dev/null 2>&1; then
  say "the Dream service is not responding at $DREAM_API_BASE."
  if ask "start it now (dream start)? [y/N]"; then
    uv run dream start || { say "could not start the service"; exit 1; }
    i=0
    while [ "$i" -lt 30 ]; do
      dream_api GET /health >/dev/null 2>&1 && break
      sleep 1
      i=$((i + 1))
    done
    if ! dream_api GET /health >/dev/null 2>&1; then
      say "the service did not come up — run 'uv run dream serve' and watch its output."
      exit 1
    fi
  else
    say "aborted — nothing touched."
    exit 1
  fi
fi

QUEUED="$(dream_api GET /health | json_get queued 2>/dev/null || echo 0)"
if [ "${QUEUED:-0}" != "0" ]; then
  say "note: the queue already holds $QUEUED job(s); the restore check waits for the queue to drain."
fi

if ! omlx_api /api/status >/dev/null 2>&1; then
  say "oMLX is not responding at $DREAM_OMLX_URL — aborted, nothing touched."
  exit 1
fi

# --- confirm ----------------------------------------------------------------

MODELS_BEFORE="$(loaded_models)"

say ""
say "This acceptance run will:"
if [ -n "$MODELS_BEFORE" ]; then
  say "  1. unload these oMLX model(s):"
  list_or_none "$MODELS_BEFORE"
else
  say "  1. (no models are loaded — nothing to unload)"
fi
say "  2. generate ONE real image: \"$DESCRIPTION\""
say "  3. restore exactly the models listed above when the queue is empty"
say ""
if ! ask "continue? [y/N]"; then
  say "aborted — nothing touched."
  exit 1
fi

# --- submit and watch -------------------------------------------------------

SUBMIT_RESP="$(dream_api POST /jobs "$(printf '{"description": "%s"}' "$DESCRIPTION")")"
JOB_ID="$(printf '%s' "$SUBMIT_RESP" | json_get job_id)"
if [ -z "$JOB_ID" ]; then
  say "submitting the job failed:"
  say "$SUBMIT_RESP"
  add_note "the job submission failed; no image was generated."
  REASONS="submission failed\n"
  write_report "FAIL"
  exit 1
fi
say "job submitted: $JOB_ID"

deadline=$((T0 + JOB_TIMEOUT))
while :; do
  JOB_JSON="$(dream_api GET "/jobs/$JOB_ID")"
  if [ -z "$JOB_JSON" ]; then
    say "lost contact with the Dream API."
    add_note "lost contact with the Dream API while watching the job."
    REASONS="lost contact with the Dream API\n"
    DURATION=$((SECONDS - T0))
    write_report "FAIL"
    exit 1
  fi
  IFS=$'\037' read -r J_STATE J_PATH J_PROMPT J_SEED J_MODE J_ERROR J_STEP J_TOTAL J_ETA \
    <<<"$(printf '%s' "$JOB_JSON" | job_fields)"
  case "$J_STATE" in
    done | failed | cancelled) break ;;
  esac
  say "  $J_STATE  step ${J_STEP:-?}/${J_TOTAL:-?}"
  if [ "$SECONDS" -ge "$deadline" ]; then
    say "timed out after ${JOB_TIMEOUT}s — cancelling the job."
    dream_api POST "/jobs/$JOB_ID/cancel" >/dev/null 2>&1 || true
    J_STATE="timeout"
    break
  fi
  sleep "$POLL_SECONDS"
done
DURATION=$((SECONDS - T0))
say "job finished: $J_STATE (${DURATION}s)"

# --- optional upscale -------------------------------------------------------

png_size() { # png_size FILE — prints WIDTHxHEIGHT from the PNG header
  uv run python -c '
import struct, sys
with open(sys.argv[1], "rb") as f:
    print("%dx%d" % struct.unpack(">II", f.read(24)[16:24]))
' "$1" 2>/dev/null
}

upscale_failed() { UP_RESULT="FAIL — $1"; say "upscale: $1"; }

run_upscale() {
  local source_id="$JOB_ID" source_sum before after up_json started path peak
  source_sum="$(shasum -a 256 "$J_PATH" | cut -d' ' -f1)"
  before="$(png_size "$J_PATH")"
  started=$SECONDS
  up_json="$(dream_api POST "/jobs/$source_id/upscale" '{"factor": 2}')"
  UP_ID="$(printf '%s' "$up_json" | json_get job_id)"
  if [ -z "$UP_ID" ]; then
    upscale_failed "the request was refused: $up_json"
    return
  fi
  say "upscale submitted: $UP_ID"
  JOB_ID="$UP_ID" # an interrupt cancels this job now
  local state="" udeadline=$((SECONDS + JOB_TIMEOUT))
  while :; do
    up_json="$(dream_api GET "/jobs/$UP_ID")"
    state="$(printf '%s' "$up_json" | json_get state)"
    case "$state" in done | failed | cancelled) break ;; esac
    if [ "$SECONDS" -ge "$udeadline" ]; then
      dream_api POST "/jobs/$UP_ID/cancel" >/dev/null 2>&1 || true
      state="timeout"
      break
    fi
    say "  ${state:-no answer}  $((SECONDS - started))s"
    sleep "$POLL_SECONDS"
  done
  JOB_ID="$source_id"
  if [ "$state" != "done" ]; then
    upscale_failed "$state: $(printf '%s' "$up_json" | json_get error)"
    return
  fi
  path="$(printf '%s' "$up_json" | json_get path)"
  peak="$(printf '%s' "$up_json" | json_get peak_memory_gb)"
  after="$(png_size "$path")"
  if [ "$after" != "$((${before%x*} * 2))x$((${before#*x} * 2))" ]; then
    upscale_failed "$before became ${after:-unreadable}, not twice as large"
  elif [ "$(shasum -a 256 "$J_PATH" | cut -d' ' -f1)" != "$source_sum" ]; then
    upscale_failed "the original image changed"
  else
    UP_RESULT="$before to $after in $((SECONDS - started))s, peak memory ${peak} GB; original unchanged"
    say "upscale: $UP_RESULT"
  fi
}

model3d_failed() { M3D_RESULT="FAIL — $1"; say "3d: $1"; }

run_model3d() {
  local source_id="$JOB_ID" m3d_json started path size
  started=$SECONDS
  m3d_json="$(dream_api POST /model3d "$(printf '{"from_job": "%s"}' "$source_id")")"
  M3D_ID="$(printf '%s' "$m3d_json" | json_get job_id)"
  if [ -z "$M3D_ID" ]; then
    model3d_failed "the request was refused: $m3d_json"
    return
  fi
  say "3D asset submitted: $M3D_ID"
  JOB_ID="$M3D_ID" # an interrupt cancels this job now
  local state="" m3deadline=$((SECONDS + JOB_TIMEOUT))
  while :; do
    m3d_json="$(dream_api GET "/jobs/$M3D_ID")"
    state="$(printf '%s' "$m3d_json" | json_get state)"
    case "$state" in done | failed | cancelled) break ;; esac
    if [ "$SECONDS" -ge "$m3deadline" ]; then
      dream_api POST "/jobs/$M3D_ID/cancel" >/dev/null 2>&1 || true
      state="timeout"
      break
    fi
    say "  ${state:-no answer}  $((SECONDS - started))s"
    sleep "$POLL_SECONDS"
  done
  JOB_ID="$source_id"
  if [ "$state" != "done" ]; then
    model3d_failed "$state: $(printf '%s' "$m3d_json" | json_get error)"
    return
  fi
  path="$(printf '%s' "$m3d_json" | json_get path)"
  size="$(printf '%s' "$m3d_json" | json_get peak_memory_gb)"
  if [ ! -f "$path" ]; then
    model3d_failed "the GLB is missing: ${path:-<none>}"
  else
    M3D_RESULT="a $(wc -c <"$path" | tr -d ' ') byte GLB in $((SECONDS - started))s, peak memory ${size} GB"
    say "3D: $M3D_RESULT"
  fi
}

UP_ID="" UP_RESULT=""
M3D_ID="" M3D_RESULT=""
if [ "$J_STATE" = "done" ] && [ -f "$J_PATH" ] && [ -n "${DREAM_UPSCALE_MODEL:-}" ]; then
  if ask "upscale this image by 2 as well (loads the 9.3 GB SeedVR2 model)? [y/N]"; then
    run_upscale
  fi
fi

if [ "$J_STATE" = "done" ] && [ -f "$J_PATH" ] && [ -n "${DREAM_3D_PYTHON:-}" ]; then
  if ask "make a 3D asset from this image too (TRELLIS.2, a few minutes)? [y/N]"; then
    run_model3d
  fi
fi

# --- verify the image -------------------------------------------------------

if [ "$J_STATE" = "done" ] && [ -n "$J_PATH" ] && [ -f "$J_PATH" ]; then
  IMAGE_OK=1
  IMAGE_SIZE="$(wc -c <"$J_PATH" | tr -d ' ')"
fi

# --- verify the restore -----------------------------------------------------

MODELS_AFTER="$MODELS_BEFORE"
if [ -n "$MODELS_BEFORE" ]; then
  rdeadline=$((SECONDS + RESTORE_TIMEOUT))
  while :; do
    MODELS_AFTER="$(loaded_models)"
    RESTORED=1
    MISSING_MODELS=""
    while IFS= read -r m; do
      [ -z "$m" ] && continue
      if ! printf '%s\n' "$MODELS_AFTER" | grep -Fqx -- "$m"; then
        RESTORED=0
        MISSING_MODELS="${MISSING_MODELS}${m}"$'\n'
      fi
    done <<<"$MODELS_BEFORE"
    [ "$RESTORED" -eq 1 ] && break
    [ "$SECONDS" -ge "$rdeadline" ] && break
    sleep 3
  done
fi

# --- verdict and report -----------------------------------------------------

REASONS=""
if [ "$J_STATE" != "done" ]; then
  REASONS="${REASONS}job state: $J_STATE\n"
fi
if [ "$IMAGE_OK" -ne 1 ]; then
  REASONS="${REASONS}image file missing or unreadable: ${J_PATH:-<none>}\n"
fi
case "$UP_RESULT" in
  FAIL*) REASONS="${REASONS}upscale: ${UP_RESULT#FAIL — }\n" ;;
esac
case "$M3D_RESULT" in
  FAIL*) REASONS="${REASONS}3d: ${M3D_RESULT#FAIL — }\n" ;;
esac
if [ -n "$MODELS_BEFORE" ] && [ "$RESTORED" -ne 1 ]; then
  REASONS="${REASONS}models not restored\n"
fi

if [ -z "$REASONS" ]; then
  write_report "PASS"
  say ""
  say "PASS — image generated, models restored. Report: $REPORT_FILE"
  exit 0
else
  write_report "FAIL"
  say ""
  say "FAIL — see the report: $REPORT_FILE"
  exit 1
fi