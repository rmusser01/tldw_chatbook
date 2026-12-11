"""Regression coverage for profile-owned UI Kokoro blend state."""

import json
import os
import stat
from pathlib import Path
from unittest.mock import Mock

import pytest

from tldw_chatbook.TTS import voice_blend_paths
from tldw_chatbook.TTS.voice_blend_paths import (
    kokoro_ui_blend_file,
    write_kokoro_ui_blends,
)


def test_ui_blend_path_retargets_after_module_import(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """The active profile selects the blend path at each helper call."""
    first = tmp_path / "first" / "config.toml"
    second = tmp_path / "second" / "config.toml"

    monkeypatch.setenv("TLDW_CONFIG_PATH", str(first))
    assert kokoro_ui_blend_file() == first.parent / "kokoro_voice_blends.json"

    monkeypatch.setenv("TLDW_CONFIG_PATH", str(second))
    assert kokoro_ui_blend_file() == second.parent / "kokoro_voice_blends.json"


def test_ui_blend_write_is_private_and_atomic(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Saving UI state uses the private atomic writer rather than a plain file write."""
    config_path = tmp_path / "profile" / "config.toml"
    config_path.parent.mkdir(mode=0o700)
    monkeypatch.setenv("TLDW_CONFIG_PATH", str(config_path))

    result = write_kokoro_ui_blends({"warm": {"voices": [["af_bella", 1.0]]}})

    assert result.lexical_path == kokoro_ui_blend_file()
    assert json.loads(result.lexical_path.read_text()) == {
        "warm": {"voices": [["af_bella", 1.0]]}
    }
    if os.name == "posix":
        assert stat.S_IMODE(result.lexical_path.stat().st_mode) == 0o600


def test_serialization_failure_preserves_existing_ui_blends(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A non-serializable blend cannot truncate the currently saved UI state."""
    config_path = tmp_path / "profile" / "config.toml"
    config_path.parent.mkdir(mode=0o700)
    monkeypatch.setenv("TLDW_CONFIG_PATH", str(config_path))
    target = kokoro_ui_blend_file()
    target.write_text('{"existing": true}\n', encoding="utf-8")
    target.chmod(0o600)
    monkeypatch.setattr(voice_blend_paths.json, "dumps", Mock(side_effect=TypeError))

    with pytest.raises(TypeError):
        write_kokoro_ui_blends({"broken": object()})

    assert target.read_text(encoding="utf-8") == '{"existing": true}\n'
