"""Regression coverage for profile-owned Kokoro backend blend state."""

from __future__ import annotations

import os
import stat
import subprocess
import sys
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from Tests.private_profile import private_profile_test
from tldw_chatbook.TTS.backends import kokoro
from tldw_chatbook.TTS.backends.kokoro import KokoroTTSBackend
from tldw_chatbook.TTS.TTS_Backends import TTSBackendManager
from tldw_chatbook.Utils.private_paths import (
    PrivatePathError,
    PrivatePathResult,
    PrivatePathStatus,
)


def _seed_backend_blend_file(directory: Path) -> tuple[Path, str]:
    """Create a non-empty backend-format blend file without default presets."""
    directory.mkdir(mode=0o755, exist_ok=True)
    blend_file = directory / "voice_blends.json"
    original_text = (
        "{\n"
        '  "saved": {\n'
        '    "voices": [["af_bella", 1.0]],\n'
        '    "description": "Saved blend",\n'
        '    "created_at": "2026-01-01T00:00:00",\n'
        '    "metadata": {}\n'
        "  }\n"
        "}\n"
    )
    blend_file.write_text(original_text, encoding="utf-8")
    return blend_file, original_text


def _cli_setting_for_blend_directory(blend_directory: Path | str):
    """Return a CLI-setting double with one explicit Kokoro blend value."""

    def get_cli_setting(section: str, key: str, default: object) -> object:
        if (section, key) == ("app_tts", "KOKORO_VOICE_BLENDS_DIR"):
            return blend_directory
        return default

    return get_cli_setting


async def _check_manager_blend_directory() -> None:
    manager = TTSBackendManager({})
    try:
        with patch.object(KokoroTTSBackend, "initialize", new_callable=AsyncMock):
            backend = await manager.get_backend("local_kokoro_onnx")
        assert isinstance(backend, KokoroTTSBackend)
        profile = Path(os.environ["TLDW_CONFIG_PATH"]).parent
        assert backend.voice_blends_dir == profile / "kokoro_voice_blends"
    finally:
        await manager.close_all_backends()


def test_manager_backends_keep_default_blends_in_their_profile(tmp_path: Path) -> None:
    """Start an actual manager in each separately admitted process."""
    for name in ("first", "second"):
        profile = tmp_path / name
        profile.mkdir(mode=0o700)
        env = {
            **os.environ,
            "HOME": str(profile),
            "USERPROFILE": str(profile),
            "XDG_CONFIG_HOME": str(profile),
            "XDG_DATA_HOME": str(profile / "data"),
            "TLDW_CONFIG_PATH": str(profile / "config.toml"),
        }
        subprocess.run(
            [
                sys.executable,
                "-c",
                "import asyncio; from Tests.TTS.test_kokoro_backend_profile_paths "
                "import _check_manager_blend_directory; asyncio.run(_check_manager_blend_directory())",
            ],
            env=env,
            check=True,
            timeout=30,
        )


@pytest.mark.asyncio
@private_profile_test
def test_explicit_backend_blend_directory_is_preserved(request, tmp_path: Path) -> None:
    """A configured backend blend directory remains unchanged."""
    explicit = tmp_path / "configured-blends"

    backend = KokoroTTSBackend(config={"KOKORO_VOICE_BLENDS_DIR": explicit})

    assert backend.voice_blends_dir == explicit


@pytest.mark.asyncio
@private_profile_test
async def test_configured_blend_directory_rejects_dangerous_path_syntax(
    request,
    tmp_path: Path,
) -> None:
    """Configured blend paths pass through the shared boundary validator.

    TASK-38227: dev pinned this with ``unsafe|blends``; ``|`` is a legal
    file-name character this PR admits, so the kept double-parent refusal
    carries the pin now.
    """
    unsafe = tmp_path / "a" / "b" / ".." / ".." / "unsafe-blends"

    with pytest.raises(ValueError, match="dangerous pattern"):
        KokoroTTSBackend(
            config={
                "KOKORO_MODEL_PATH": str(tmp_path / "model.onnx"),
                "KOKORO_VOICES_JSON_PATH": str(tmp_path / "voices.bin"),
                "KOKORO_VOICE_BLENDS_DIR": unsafe,
            }
        )

    assert not unsafe.exists()


@pytest.mark.skipif(os.name != "posix", reason="POSIX mode regression")
@pytest.mark.asyncio
@private_profile_test
def test_missing_configured_blend_directory_is_private_under_permissive_umask(
    request,
    tmp_path: Path,
) -> None:
    """A newly created configured directory remains writable by private JSON."""
    configured = tmp_path / "outer" / "blends"
    previous_umask = os.umask(0o002)
    try:
        backend = KokoroTTSBackend(config={"KOKORO_VOICE_BLENDS_DIR": configured})
    finally:
        os.umask(previous_umask)

    assert backend.voice_blends_dir == configured
    assert stat.S_IMODE((tmp_path / "outer").stat().st_mode) == 0o700
    assert stat.S_IMODE(configured.stat().st_mode) == 0o700
    assert (configured / "voice_blends.json").is_file()
    assert backend._save_blends() is True


@pytest.mark.skipif(os.name != "posix", reason="POSIX mode regression")
@pytest.mark.asyncio
@private_profile_test
def test_existing_shared_writable_configured_blend_directory_is_rejected(
    request,
    tmp_path: Path,
) -> None:
    """An unsafe existing configured directory fails before blend loading."""
    configured = tmp_path / "shared-blends"
    configured.mkdir()
    configured.chmod(0o775)

    with pytest.raises(PrivatePathError, match="shared_writable_parent"):
        KokoroTTSBackend(config={"KOKORO_VOICE_BLENDS_DIR": configured})


def test_backend_config_blend_directory_overrides_cli_directory(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A backend-configured blend directory wins over a CLI configured path."""
    cli_directory = tmp_path / "cli-blends"
    configured_directory = tmp_path / "backend-blends"
    blend_file, _ = _seed_backend_blend_file(configured_directory)
    monkeypatch.setattr(
        kokoro,
        "get_cli_setting",
        _cli_setting_for_blend_directory(cli_directory),
    )

    backend = KokoroTTSBackend({"KOKORO_VOICE_BLENDS_DIR": configured_directory})

    assert backend.voice_blends_dir == configured_directory
    assert not cli_directory.exists()
    assert backend._save_blends() is True
    assert stat.S_IMODE(configured_directory.stat().st_mode) == 0o755
    assert blend_file.exists()


def test_cli_only_blend_directory_preserves_historical_untrusted_treatment(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A CLI-only directory is used without application-owned hardening."""
    cli_directory = tmp_path / "cli-blends"
    blend_file, _ = _seed_backend_blend_file(cli_directory)
    monkeypatch.setattr(
        kokoro,
        "get_cli_setting",
        _cli_setting_for_blend_directory(cli_directory),
    )

    backend = KokoroTTSBackend({})

    assert backend.voice_blends_dir == cli_directory
    assert backend._save_blends() is True
    assert stat.S_IMODE(cli_directory.stat().st_mode) == 0o755
    assert blend_file.exists()


def test_empty_configured_blend_directory_preserves_legacy_current_directory(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """An explicit empty string retains the historical current-directory path."""
    tmp_path.chmod(0o755)
    monkeypatch.chdir(tmp_path)
    blend_file, _ = _seed_backend_blend_file(tmp_path)
    monkeypatch.setattr(
        kokoro,
        "get_cli_setting",
        _cli_setting_for_blend_directory(tmp_path / "cli-blends"),
    )

    backend = KokoroTTSBackend({"KOKORO_VOICE_BLENDS_DIR": ""})

    assert backend.voice_blends_dir == Path("")
    assert backend._save_blends() is True
    assert stat.S_IMODE(tmp_path.stat().st_mode) == 0o755
    assert blend_file.exists()


@pytest.mark.asyncio
@private_profile_test
def test_path_configured_blend_directory_is_preserved_without_hardening(
    request,
    tmp_path: Path,
) -> None:
    """A Path-valued directory keeps its historical mkdir and writer behavior."""
    explicit = tmp_path / "path-blends"
    blend_file, _ = _seed_backend_blend_file(explicit)

    backend = KokoroTTSBackend({"KOKORO_VOICE_BLENDS_DIR": explicit})

    assert backend.voice_blends_dir == explicit
    assert backend._save_blends() is True
    assert stat.S_IMODE(explicit.stat().st_mode) == 0o755
    assert blend_file.exists()


@pytest.mark.asyncio
@private_profile_test
async def test_save_voice_blend_restores_memory_when_private_write_fails(
    request,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A failed atomic save preserves both existing disk data and memory state."""
    blend_directory = tmp_path / "blends"
    blend_directory.mkdir()
    blend_file = blend_directory / "voice_blends.json"
    original_text = (
        "{\n"
        '  "existing": {\n'
        '    "voices": [["af_sarah", 1.0]],\n'
        '    "description": "Existing blend",\n'
        '    "created_at": "2026-01-01T00:00:00",\n'
        '    "metadata": {}\n'
        "  }\n"
        "}\n"
    )
    blend_file.write_text(original_text, encoding="utf-8")
    backend = KokoroTTSBackend({"KOKORO_VOICE_BLENDS_DIR": blend_directory})
    backend.saved_blends = {
        "existing": {
            "voices": [("af_sarah", 1.0)],
            "description": "Existing blend",
            "created_at": "2026-01-01T00:00:00",
            "metadata": {},
        }
    }

    def fail_private_write(*args: object, **kwargs: object) -> object:
        raise PrivatePathError(
            PrivatePathResult(blend_file, PrivatePathStatus.OPERATION_FAILED)
        )

    monkeypatch.setattr(kokoro, "write_private_json", fail_private_write)

    assert backend.save_voice_blend("new", [("af_bella", 1.0)]) is False
    assert "new" not in backend.saved_blends
    assert blend_file.read_text(encoding="utf-8") == original_text


@pytest.mark.asyncio
@private_profile_test
def test_delete_voice_blend_restores_memory_when_private_write_fails(
    request,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A failed atomic deletion restores the removed in-memory blend."""
    blend_directory = tmp_path / "blends"
    blend_directory.mkdir()
    blend_file = blend_directory / "voice_blends.json"
    original_text = (
        "{\n"
        '  "saved": {\n'
        '    "voices": [["af_bella", 1.0]],\n'
        '    "description": "Saved blend",\n'
        '    "created_at": "2026-01-01T00:00:00",\n'
        '    "metadata": {}\n'
        "  }\n"
        "}\n"
    )
    blend_file.write_text(original_text, encoding="utf-8")
    backend = KokoroTTSBackend({"KOKORO_VOICE_BLENDS_DIR": blend_directory})
    original_blend = {
        "voices": [("af_bella", 1.0)],
        "description": "Saved blend",
        "created_at": "2026-01-01T00:00:00",
        "metadata": {},
    }
    backend.saved_blends = {"saved": original_blend}

    def fail_private_write(*args: object, **kwargs: object) -> object:
        raise PrivatePathError(
            PrivatePathResult(blend_file, PrivatePathStatus.OPERATION_FAILED)
        )

    monkeypatch.setattr(kokoro, "write_private_json", fail_private_write)

    assert backend.delete_voice_blend("saved") is False
    assert backend.saved_blends["saved"] == original_blend
    assert blend_file.read_text(encoding="utf-8") == original_text


@pytest.mark.asyncio
@private_profile_test
def test_save_voice_blend_restores_memory_when_save_method_raises(
    request,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """An unexpected persistence exception rolls back a newly added blend."""
    blend_directory = tmp_path / "blends"
    blend_file, original_text = _seed_backend_blend_file(blend_directory)
    backend = KokoroTTSBackend({"KOKORO_VOICE_BLENDS_DIR": blend_directory})
    original_blends = backend.saved_blends.copy()

    def raise_from_save() -> bool:
        raise RuntimeError("unexpected persistence failure")

    monkeypatch.setattr(backend, "_save_blends", raise_from_save)

    assert backend.save_voice_blend("new", [("af_bella", 1.0)]) is False
    assert backend.saved_blends == original_blends
    assert blend_file.read_text(encoding="utf-8") == original_text


@pytest.mark.asyncio
@private_profile_test
def test_delete_voice_blend_restores_memory_when_save_method_raises(
    request,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """An unexpected persistence exception restores the removed blend."""
    blend_directory = tmp_path / "blends"
    blend_file, original_text = _seed_backend_blend_file(blend_directory)
    backend = KokoroTTSBackend({"KOKORO_VOICE_BLENDS_DIR": blend_directory})
    original_blends = backend.saved_blends.copy()

    def raise_from_save() -> bool:
        raise RuntimeError("unexpected persistence failure")

    monkeypatch.setattr(backend, "_save_blends", raise_from_save)

    assert backend.delete_voice_blend("saved") is False
    assert backend.saved_blends == original_blends
    assert blend_file.read_text(encoding="utf-8") == original_text
