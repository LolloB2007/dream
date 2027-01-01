"""Settings loading.

Two sources, by design:

* ``.env`` — everything secret or specific to one machine (oMLX URL/key/model,
  Dream's API token and port, Python and model paths, output folder, hook).
  Git-ignored; ``.env.example`` documents every key.
* ``config.toml`` — modes and prompt-writer / memory / storage settings. Safe
  to commit (no secrets, no machine paths).

Environment variables override values from ``.env`` (12-factor style), so a
test or a systemd unit can override anything without editing the file.
"""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass
from pathlib import Path

from dream.models import Mode


class SettingsError(Exception):
    """Raised when required settings are missing or invalid.

    Messages name the missing keys but never their values, so secrets cannot
    leak through an error message.
    """


@dataclass
class MemorySettings:
    enabled: bool = True
    grace_period_seconds: float = 5.0
    max_wait_seconds: float = 120.0


@dataclass
class PromptWriterSettings:
    temperature: float = 0.6
    max_words: int = 150
    timeout_seconds: float = 120.0
    write_system_prompt: str | None = None
    edit_system_prompt: str | None = None
    ask_questions: bool = True
    ask_system_prompt: str | None = None


@dataclass
class Settings:
    # --- from .env (secrets / machine-specific) ---
    omlx_url: str
    omlx_api_key: str
    omlx_model: str
    prompt_model: str
    api_token: str
    api_port: int
    mflux_python: str
    model_path: str
    turbo_adapter: str | None
    output_dir: Path
    state_dir: Path
    hook: str | None

    # --- from config.toml (safe to commit) ---
    default_mode: str
    draft_retention_days: int
    modes: dict[str, Mode]
    memory: MemorySettings
    prompt_writer: PromptWriterSettings

    # Folder of the SeedVR2 build (.env, optional). Empty: no upscaling.
    upscale_model: str = ""
    # The pixal3d.cpp binary and its weights folder (.env, optional). Either
    # one empty: no 3D.
    model3d_engine: str = ""
    model3d_model: str = ""
    # The hullyeah binary, which reduces the polygons (.env, optional).
    model3d_reducer: str = ""

    def mode(self, name: str | None) -> Mode:
        """Return the named mode, or the default mode when ``name`` is None."""
        key = name or self.default_mode
        if key not in self.modes:
            raise SettingsError(f"unknown mode: {key!r}")
        return self.modes[key]


# Keys that must be present (and non-empty) in the environment / .env.
_REQUIRED_ENV = (
    "DREAM_OMLX_URL",
    "DREAM_API_TOKEN",
    "DREAM_MFLUX_PYTHON",
    "DREAM_MODEL_PATH",
    "DREAM_OUTPUT_DIR",
)


def _parse_env_file(path: Path) -> dict[str, str]:
    """Minimal ``.env`` parser: KEY=*** lines, ``#`` comments, optional quotes."""
    values: dict[str, str] = {}
    if not path.exists():
        return values
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :]
        if "=" not in line:
            continue
        key, _, val = line.partition("=")
        key = key.strip()
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        values[key] = val
    return values


def _env(env_file: Path | None) -> dict[str, str]:
    """Merge ``.env`` with the process environment (process env wins)."""
    merged = _parse_env_file(env_file) if env_file else {}
    for key in list(_REQUIRED_ENV) + [
        "DREAM_OMLX_API_KEY",
        "DREAM_OMLX_MODEL",
        "DREAM_PROMPT_MODEL",
        "DREAM_UPSCALE_MODEL",
        "DREAM_3D_ENGINE",
        "DREAM_3D_MODEL",
        "DREAM_3D_REDUCER",
        "DREAM_API_PORT",
        "DREAM_TURBO_ADAPTER",
        "DREAM_STATE_DIR",
        "DREAM_HOOK",
        "DREAM_CONFIG",
        "DREAM_ENV_FILE",
    ]:
        if key in os.environ:
            merged[key] = os.environ[key]
    return merged


def _load_config(path: Path) -> dict:
    if not path.exists():
        raise SettingsError(f"config file not found: {path}")
    with path.open("rb") as fh:
        return tomllib.load(fh)


def _parse_modes(cfg: dict) -> dict[str, Mode]:
    raw = cfg.get("modes", {})
    if not raw:
        raise SettingsError("config.toml defines no [modes.*]")
    modes: dict[str, Mode] = {}
    for name, body in raw.items():
        try:
            modes[name] = Mode(
                name=name,
                steps=int(body["steps"]),
                guidance=float(body["guidance"]),
                turbo_adapter=bool(body.get("turbo_adapter", False)),
                negative_prompt=str(body.get("negative_prompt", "")),
            )
        except KeyError as exc:
            raise SettingsError(f"mode {name!r} missing key: {exc}") from exc
        except (TypeError, ValueError) as exc:
            raise SettingsError(f"mode {name!r} has an invalid value: {exc}") from exc
    return modes


def load_settings(
    env_file: str | Path | None = None,
    config_file: str | Path | None = None,
) -> Settings:
    """Load settings from ``.env`` and ``config.toml`.

    ``env_file`` defaults to ``$DREAM_ENV_FILE`` or ``./.env``.
    ``config_file`` defaults to ``$DREAM_CONFIG`` or ``./config.toml``.
    """
    env_path = Path(env_file or os.environ.get("DREAM_ENV_FILE") or ".env")
    env = _env(env_path)

    missing = [k for k in _REQUIRED_ENV if not env.get(k, "").strip()]
    if missing:
        raise SettingsError(
            "missing required settings (set them in .env or the environment): "
            + ", ".join(missing)
        )

    # Precedence: explicit arg > $DREAM_CONFIG > config.toml next to the .env
    # file (which is the cwd when no env_file is given).
    cfg_path = Path(
        config_file or env.get("DREAM_CONFIG") or (env_path.parent / "config.toml")
    )
    cfg = _load_config(cfg_path)

    modes = _parse_modes(cfg)
    default_mode = cfg.get("default_mode", "draft")
    if default_mode not in modes:
        raise SettingsError(
            f"default_mode {default_mode!r} is not a defined mode"
        )

    mem_raw = cfg.get("memory", {})
    memory = MemorySettings(
        enabled=bool(mem_raw.get("enabled", True)),
        grace_period_seconds=float(mem_raw.get("grace_period_seconds", 5.0)),
        max_wait_seconds=float(mem_raw.get("max_wait_seconds", 120.0)),
    )

    pw_raw = cfg.get("prompt_writer", {})
    prompt_writer = PromptWriterSettings(
        temperature=float(pw_raw.get("temperature", 0.6)),
        max_words=int(pw_raw.get("max_words", 150)),
        timeout_seconds=float(pw_raw.get("timeout_seconds", 120.0)),
        write_system_prompt=pw_raw.get("write_system_prompt"),
        edit_system_prompt=pw_raw.get("edit_system_prompt"),
        ask_questions=bool(pw_raw.get("ask_questions", True)),
        ask_system_prompt=pw_raw.get("ask_system_prompt"),
    )

    state_dir = Path(env.get("DREAM_STATE_DIR") or "~/.dream").expanduser()
    turbo = env.get("DREAM_TURBO_ADAPTER", "").strip()
    hook = env.get("DREAM_HOOK", "").strip()

    return Settings(
        omlx_url=env["DREAM_OMLX_URL"].rstrip("/"),
        omlx_api_key=env.get("DREAM_OMLX_API_KEY", ""),
        omlx_model=env.get("DREAM_OMLX_MODEL", ""),
        prompt_model=env.get("DREAM_PROMPT_MODEL", ""),
        api_token=env["DREAM_API_TOKEN"],
        api_port=int(env.get("DREAM_API_PORT") or 8765),
        mflux_python=env["DREAM_MFLUX_PYTHON"],
        model_path=env["DREAM_MODEL_PATH"],
        turbo_adapter=turbo or None,
        output_dir=Path(env["DREAM_OUTPUT_DIR"]).expanduser(),
        state_dir=state_dir,
        hook=hook or None,
        default_mode=default_mode,
        draft_retention_days=int(cfg.get("draft_retention_days", 7)),
        modes=modes,
        memory=memory,
        prompt_writer=prompt_writer,
        upscale_model=env.get("DREAM_UPSCALE_MODEL", "").strip(),
        model3d_engine=env.get("DREAM_3D_ENGINE", "").strip(),
        model3d_model=env.get("DREAM_3D_MODEL", "").strip(),
        model3d_reducer=env.get("DREAM_3D_REDUCER", "").strip(),
    )