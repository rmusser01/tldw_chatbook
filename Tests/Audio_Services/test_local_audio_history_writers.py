"""Multiple local Audio windows and processes share the profile's speech history."""

import asyncio
import json
import multiprocessing
import os

import pytest

from tldw_chatbook.Audio_Services_Interop.local_audio_services_service import (
    LocalAudioServicesService,
)


def owner(path):
    return LocalAudioServicesService(
        history_store_path=path,
        tts_audio_generator=lambda **kwargs: kwargs["text"].encode(),
    )


def process_create(path, name, ready, results):
    service = owner(path)
    ready.wait(timeout=20)
    result = asyncio.run(service.create_audio_speech({"input": name}))
    results.put(result["history_id"])


@pytest.mark.bootstrap_profile
def test_two_app_processes_keep_both_audio_records(tmp_path):
    path = tmp_path / "history.json"
    ctx = multiprocessing.get_context("spawn")
    ready, results = ctx.Barrier(2), ctx.Queue()
    workers = [
        ctx.Process(target=process_create, args=(path, name, ready, results))
        for name in ("first", "second")
    ]
    for worker in workers:
        worker.start()
    try:
        for worker in workers:
            worker.join(30)
            assert worker.exitcode == 0
        assert sorted(results.get(timeout=3) for _ in workers) == [1, 2]
    finally:
        for worker in workers:
            if worker.is_alive():
                worker.terminate()
            worker.join()
        results.close()
    service = owner(path)
    details = [asyncio.run(service.get_tts_history_entry(i)) for i in (1, 2)]
    assert {(row["text"], row["content"]) for row in details} == {
        ("first", b"first"),
        ("second", b"second"),
    }


@pytest.mark.asyncio
async def test_legacy_history_favorite_and_delete_survive_other_owners_creates(
    tmp_path,
):
    path = tmp_path / "history.json"
    seed = owner(path)
    await seed.create_audio_speech({"input": "existing"})
    path.write_text(json.dumps(json.loads(path.read_text())["items"]))
    first, second = owner(path), owner(path)
    await first.update_tts_history_favorite(1, {"favorite": True})
    created = await second.create_audio_speech({"input": "new"})
    assert (await first.get_tts_history_entry(created["history_id"]))[
        "content"
    ] == b"new"
    assert (await second.get_tts_history_entry(1))["favorite"]
    await first.delete_tts_history_entry(1)
    await second.create_audio_speech({"input": "latest"})
    reopened = owner(path)
    assert [r["id"] for r in (await reopened.list_tts_history())["items"]] == [3, 2]
    assert (await reopened.get_tts_history_entry(created["history_id"]))[
        "content"
    ] == b"new"


@pytest.mark.asyncio
async def test_failed_publication_keeps_previous_file_and_allows_same_owner_retry(
    tmp_path, monkeypatch
):
    path = tmp_path / "history.json"
    service = owner(path)
    await service.create_audio_speech({"input": "persisted"})
    before = path.read_bytes()
    replace = os.replace

    def interrupt(source, destination, *args, **kwargs):
        if os.fspath(destination) == os.fspath(path):
            raise OSError("interrupted write")
        return replace(source, destination, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", interrupt)
        with pytest.raises(OSError, match="interrupted write"):
            await service.create_audio_speech({"input": "interrupted"})
    assert path.read_bytes() == before
    retry = await service.create_audio_speech({"input": "retried"})
    assert retry["history_id"] == 2
    assert [
        r["text_preview"] for r in (await owner(path).list_tts_history())["items"]
    ] == ["retried", "persisted"]


@pytest.mark.asyncio
@pytest.mark.parametrize("damage", ["none", "bytes", "mode", "link"])
async def test_backup_excludes_only_the_lock_these_edits_leave(tmp_path, damage):
    """TASK-45610: capture skips this writer's own lock; a lookalike still blocks."""
    from tldw_chatbook.Backup_Recovery.config_adapter import recovery_adapters
    from tldw_chatbook.Backup_Recovery.models import (
        DISCOVERY_CONTEXT_KEY,
        DiscoveryContext,
    )

    path = tmp_path / "Ada" / "tldw_chatbook_audio_history.json"
    await owner(path).create_audio_speech({"input": "kept"})
    lock = path.with_name(path.name + ".lock")
    if damage == "bytes":
        lock.write_bytes(b"not a lock")
    elif damage == "mode":
        lock.chmod(0o644)
    elif damage == "link":
        lock.unlink()
        lock.symlink_to(path)
    selector = tmp_path / "config.toml"
    selector.write_text("")
    config = {
        "paths": {"data_dir": str(tmp_path)},
        "general": {"users_name": "Ada"},
        DISCOVERY_CONTEXT_KEY: DiscoveryContext(selector, "p"),
    }
    adapter = next(a for a in recovery_adapters() if a.owner_id == "audio.history")
    status = {item.path: item.status for item in adapter.discover(config)}
    assert status[path] == "included"
    assert status[lock] == (
        "intentionally_excluded" if damage == "none" else "unsupported"
    )
