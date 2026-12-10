"""Audio history edits leave an empty lock that is not missing backup content."""

import asyncio
import os

import pytest

from tldw_chatbook.Audio_Services_Interop.local_audio_services_service import (
    LocalAudioServicesService,
)
from tldw_chatbook.Backup_Recovery import owner_registry, profile_paths
from tldw_chatbook.Backup_Recovery.inventory import BLOCKING, discover


def _profile(tmp_path, monkeypatch):
    """A profile whose speech history the real writer has edited once."""
    monkeypatch.setattr(owner_registry, "_adapters", {})
    owner_registry.install_adapters()
    config = tmp_path / "config.toml"
    config.write_text(
        f'[general]\nusers_name = "test"\n[paths]\ndata_dir = "{tmp_path / "data"}"\n'
    )
    monkeypatch.setenv("TLDW_CONFIG_PATH", str(config))
    monkeypatch.setattr(profile_paths, "default_config_path", lambda: config)
    history = tmp_path / "data" / "test" / "tldw_chatbook_audio_history.json"
    writer = LocalAudioServicesService(
        history_store_path=history,
        tts_audio_generator=lambda **kwargs: kwargs["text"].encode(),
    )
    asyncio.run(writer.create_audio_speech({"input": "kept"}))
    lock = history.with_name(history.name + ".lock")
    assert lock.is_file() and lock.stat().st_size == 0
    return config, lock


@pytest.mark.parametrize("mode", [None, 0o644])
def test_the_lock_the_writer_leaves_is_explicitly_excluded(tmp_path, monkeypatch, mode):
    """TASK-45610: capture skips it, also when a copied profile widened its mode."""
    config, lock = _profile(tmp_path, monkeypatch)
    if mode is not None:
        lock.chmod(mode)
    result = discover((config,))
    entries = [item for item in result.items if item.path == lock]
    assert entries and all(
        item.owner == "audio.history" and item.status == "intentionally_excluded"
        for item in entries
    )
    # Nothing the writer leaves beside the history is an unclaimed file.
    assert not [
        item.path
        for item in result.items
        if item.owner == "unknown" and item.path and item.path.parent == lock.parent
    ]


@pytest.mark.parametrize("kind", ["content", "directory", "symlink", "hardlink"])
def test_audio_history_lock_lookalikes_are_not_excluded(tmp_path, monkeypatch, kind):
    config, lock = _profile(tmp_path, monkeypatch)
    lock.unlink()
    if kind == "directory":
        lock.mkdir()
    elif kind in {"symlink", "hardlink"}:
        other = tmp_path / "other"
        other.touch(mode=0o600)
        if kind == "symlink":
            lock.symlink_to(other)
        else:
            os.link(other, lock)
    else:
        lock.write_bytes(b"not an audio history lock")
    result = discover((config,))
    entries = [item for item in result.items if item.path == lock]
    # A lookalike blocks capture; it is neither skipped nor captured.
    assert entries and all(item.status in BLOCKING for item in entries)
