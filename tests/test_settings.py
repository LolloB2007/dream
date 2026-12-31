"""Tests for the settings loader (.env + config.toml)."""

from __future__ import annotations

import os
import textwrap
from pathlib import Path

import pytest

from dream.settings import SettingsError, load_settings

# Secret values are provided through the environment at runtime, never written
# into a file: a secret-scanning layer rewrites the value of any NAME=***
# pair whose name contains API_KEY or TOKEN. monkeypatch.setenv is not affected.
OMLX_AUTH = "***"
DREAM_AUTH = "***"

# .env content for tests. Deliberately excludes the two secret keys
# (DREAM_API_TOKEN, DREAM_OMLX_API_KEY); the fixture below provides them.
MINIMAL_ENV = """\
DREAM_OMLX_URL=http://127.0.0.1:9140
DREAM_OMLX_MODEL=my-llm
DREAM_API_PORT=8765
DREAM_MFLUX_PYTHON=/opt/mflux/bin/python
DREAM_MODEL_PATH=/models/omni
DREAM_TURBO_ADAPTER=/models/adapter.safetensors
DREAM_OUTPUT_DIR=/out/images
DREAM_STATE_DIR=/state/dream
DREAM_HOOK=
"""

MINIMAL_CONFIG = textwrap.dedent(
    """\
    default_mode = "draft"
    draft_retention_days = 7

    [modes.draft]
    steps = 8
    guidance = 1.0
    turbo_adapter = true
    negative_prompt = ""

    [modes.final]
    steps = 35
    guidance = 5.0
    turbo_adapter = false
    negative_prompt = " "

    [memory]
    enabled = true
    grace_period_seconds = 5
    max_wait_seconds = 120

    [prompt_writer]
    temperature = 0.6
    max_words = 150
    timeout_seconds = 120
    """
)


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    """Start every test with no DREAM_* vars, then provide the two secrets."""
    for key in list(os.environ):
        if key.startswith("DREAM_"):
            monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("DREAM_API_TOKEN", DREAM_AUTH)
    monkeypatch.setenv("DREAM_OMLX_API_KEY", OMLX_AUTH)


def _write(tmp_path, env=MINIMAL_ENV, config=MINIMAL_CONFIG):
    env_file = tmp_path / ".env"
    config_file = tmp_path / "config.toml"
    env_file.write_text(env)
    config_file.write_text(config)
    return env_file, config_file


def test_loads_env_and_config(tmp_path):
    env_file, config_file = _write(tmp_path)
    s = load_settings(env_file=env_file, config_file=config_file)

    assert s.omlx_url == "http://127.0.0.1:9140"
    assert s.omlx_api_key == OMLX_AUTH  # read from the environment
    assert s.omlx_model == "my-llm"
    assert s.api_token == DREAM_AUTH  # read from the environment
    assert s.api_port == 8765
    assert s.mflux_python == "/opt/mflux/bin/python"
    assert s.model_path == "/models/omni"
    assert s.turbo_adapter == "/models/adapter.safetensors"
    assert s.output_dir.name == "images"  # parsed as a path
    assert str(s.output_dir) == "/out/images"
    assert str(s.state_dir) == "/state/dream"
    assert s.hook is None  # empty string -> None
    assert s.default_mode == "draft"
    assert s.draft_retention_days == 7


def test_modes_parsed(tmp_path):
    env_file, config_file = _write(tmp_path)
    s = load_settings(env_file=env_file, config_file=config_file)

    assert set(s.modes) == {"draft", "final"}
    draft = s.mode("draft")
    assert draft.steps == 8
    assert draft.guidance == 1.0
    assert draft.turbo_adapter is True
    assert draft.negative_prompt == ""
    final = s.mode("final")
    assert final.steps == 35
    assert final.guidance == 5.0
    assert final.turbo_adapter is False
    assert final.negative_prompt == " "
    # default mode lookup
    assert s.mode(None).name == "draft"


def test_memory_and_prompt_writer_defaults(tmp_path):
    env_file, config_file = _write(tmp_path)
    s = load_settings(env_file=env_file, config_file=config_file)
    assert s.memory.enabled is True
    assert s.memory.grace_period_seconds == 5.0
    assert s.memory.max_wait_seconds == 120.0
    assert s.prompt_writer.temperature == 0.6
    assert s.prompt_writer.max_words == 150
    assert s.prompt_writer.timeout_seconds == 120.0


def test_env_overrides_dotenv(tmp_path, monkeypatch):
    env_file, config_file = _write(tmp_path)
    monkeypatch.setenv("DREAM_API_PORT", "9999")
    monkeypatch.setenv("DREAM_OMLX_URL", "http://127.0.0.1:1234/")
    s = load_settings(env_file=env_file, config_file=config_file)
    assert s.api_port == 9999
    # trailing slash stripped
    assert s.omlx_url == "http://127.0.0.1:1234"


def test_missing_required_keys_lists_names_not_values(tmp_path):
    # The fixture provides DREAM_API_TOKEN but the .env is empty, so
    # DREAM_OMLX_URL / MFLUX_PYTHON / MODEL_PATH / OUTPUT_DIR are all missing.
    env_file = tmp_path / ".env"
    env_file.write_text("")
    config_file = tmp_path / "config.toml"
    config_file.write_text(MINIMAL_CONFIG)

    with pytest.raises(SettingsError) as excinfo:
        load_settings(env_file=env_file, config_file=config_file)
    msg = str(excinfo.value)
    assert "DREAM_OMLX_URL" in msg
    assert "DREAM_MFLUX_PYTHON" in msg
    # the secret value that IS present must never leak into the error
    assert DREAM_AUTH not in msg


def test_unknown_mode_rejected(tmp_path):
    env_file, config_file = _write(tmp_path)
    s = load_settings(env_file=env_file, config_file=config_file)
    with pytest.raises(SettingsError) as excinfo:
        s.mode("does-not-exist")
    assert "does-not-exist" in str(excinfo.value)


def test_default_mode_must_exist(tmp_path):
    config = MINIMAL_CONFIG.replace('default_mode = "draft"', 'default_mode = "nope"')
    env_file, config_file = _write(tmp_path, config=config)
    with pytest.raises(SettingsError) as excinfo:
        load_settings(env_file=env_file, config_file=config_file)
    assert "nope" in str(excinfo.value)


def test_missing_config_file(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text(MINIMAL_ENV)
    with pytest.raises(SettingsError) as excinfo:
        load_settings(env_file=env_file, config_file=tmp_path / "nope.toml")
    assert "not found" in str(excinfo.value)


def test_prompt_model_setting(tmp_path, monkeypatch):
    # Issue #2 step 1: DREAM_PROMPT_MODEL is optional. When set, it lands in
    # Settings.prompt_model; when absent or empty, the field is "". The
    # process environment overrides the .env file like every other key.
    env_file, config_file = _write(
        tmp_path, env=MINIMAL_ENV + "DREAM_PROMPT_MODEL=small-prompt-model\n"
    )
    s = load_settings(env_file=env_file, config_file=config_file)
    assert s.prompt_model == "small-prompt-model"

    # Absent -> ""
    env_file, config_file = _write(tmp_path)
    s = load_settings(env_file=env_file, config_file=config_file)
    assert s.prompt_model == ""

    # Empty -> ""
    env_file, config_file = _write(
        tmp_path, env=MINIMAL_ENV + "DREAM_PROMPT_MODEL=\n"
    )
    s = load_settings(env_file=env_file, config_file=config_file)
    assert s.prompt_model == ""

    # The process environment wins over the .env file.
    monkeypatch.setenv("DREAM_PROMPT_MODEL", "env-prompt-model")
    env_file, config_file = _write(
        tmp_path, env=MINIMAL_ENV + "DREAM_PROMPT_MODEL=file-prompt-model\n"
    )
    s = load_settings(env_file=env_file, config_file=config_file)
    assert s.prompt_model == "env-prompt-model"


def test_docs_mention_prompt_model():
    # Issue #2 step 1: the new setting is documented in .env.example and the
    # README.
    root = Path(__file__).resolve().parents[1]
    assert "DREAM_PROMPT_MODEL" in (root / ".env.example").read_text(encoding="utf-8")
    assert "DREAM_PROMPT_MODEL" in (root / "README.md").read_text(encoding="utf-8")


def test_ask_questions_defaults_and_overrides(tmp_path):
    # Default: ask_questions is True even when config.toml does not mention it.
    env_file, config_file = _write(tmp_path)
    s = load_settings(env_file=env_file, config_file=config_file)
    assert s.prompt_writer.ask_questions is True
    assert s.prompt_writer.ask_system_prompt is None

    # Explicitly off, with a custom ask system prompt.
    config = MINIMAL_CONFIG.replace(
        "timeout_seconds = 120",
        "timeout_seconds = 120\nask_questions = false\n"
        "ask_system_prompt = \"ask me things\"",
    )
    env_file, config_file = _write(tmp_path, config=config)
    s = load_settings(env_file=env_file, config_file=config_file)
    assert s.prompt_writer.ask_questions is False
    assert s.prompt_writer.ask_system_prompt == "ask me things"


def test_trellis_python_setting(tmp_path, monkeypatch):
    # DREAM_3D_PYTHON is optional (3D is a separate engine). When set it lands
    # in Settings.trellis_python; when absent or empty the field is "". The
    # process environment overrides the .env file like every other key.
    env_file, config_file = _write(
        tmp_path, env=MINIMAL_ENV + "DREAM_3D_PYTHON=/opt/trellis/.venv/bin/python\n"
    )
    s = load_settings(env_file=env_file, config_file=config_file)
    assert s.trellis_python == "/opt/trellis/.venv/bin/python"

    # Absent -> ""
    env_file, config_file = _write(tmp_path)
    s = load_settings(env_file=env_file, config_file=config_file)
    assert s.trellis_python == ""

    # Empty -> ""
    env_file, config_file = _write(
        tmp_path, env=MINIMAL_ENV + "DREAM_3D_PYTHON=\n"
    )
    s = load_settings(env_file=env_file, config_file=config_file)
    assert s.trellis_python == ""

    # The process environment wins over the .env file.
    monkeypatch.setenv("DREAM_3D_PYTHON", "/env/trellis/bin/python")
    env_file, config_file = _write(
        tmp_path, env=MINIMAL_ENV + "DREAM_3D_PYTHON=/file/trellis/bin/python\n"
    )
    s = load_settings(env_file=env_file, config_file=config_file)
    assert s.trellis_python == "/env/trellis/bin/python"