"""The ordinary Reading List exchange lock belongs to the selected Collections store."""

import os

import pytest


def _profile(tmp_path, monkeypatch):
    from tldw_chatbook.Backup_Recovery import owner_registry, profile_paths
    from tldw_chatbook.DB.Library_Collections_DB import LibraryCollectionsDB
    from tldw_chatbook.Sync_Interop.reading_control import reading_run_lock

    monkeypatch.setattr(owner_registry, "_adapters", {})
    owner_registry.install_adapters()
    config = tmp_path / "config.toml"
    data = tmp_path / "data"
    path = data / "test" / "selected-collections.db"
    path.parent.mkdir(mode=0o700, parents=True)
    config.write_text(
        f'[general]\nusers_name="test"\n[paths]\ndata_dir="{data}"\n'
        f'[database]\nlibrary_collections_db_path="{path}"\n'
    )
    monkeypatch.setenv("TLDW_CONFIG_PATH", str(config))
    monkeypatch.setattr(profile_paths, "default_config_path", lambda: config)
    store = LibraryCollectionsDB(path, "reading-inventory")
    store.close()
    with reading_run_lock(path):
        pass
    lock = path.with_name(path.name + ".reading-sync.lock")
    assert lock.is_file() and lock.stat().st_size == 0
    return config, lock


@pytest.mark.parametrize(
    "kind", ["empty", "content", "symlink", "hardlink", "directory"]
)
def test_reading_lock_after_bookmark_exchange_is_owned_only_when_empty(
    tmp_path, monkeypatch, kind
):
    from tldw_chatbook.Backup_Recovery.inventory import BLOCKING, discover

    config, lock = _profile(tmp_path, monkeypatch)
    if kind == "content":
        lock.write_bytes(b"durable data")
    elif kind in {"symlink", "hardlink", "directory"}:
        lock.unlink()
        if kind == "directory":
            lock.mkdir()
        else:
            other = tmp_path / "other"
            other.touch(mode=0o600)
            if kind == "symlink":
                lock.symlink_to(other)
            else:
                os.link(other, lock)
    entries = [item for item in discover((config,)).items if item.path == lock]
    assert entries
    if kind == "empty":
        assert all(
            item.owner == "db.library_collections"
            and item.status == "intentionally_excluded"
            for item in entries
        )
    else:
        assert all(item.status in BLOCKING for item in entries)


def test_replace_preserves_the_reading_lock_when_its_database_is_replaced(tmp_path):
    from Tests.Backup_Recovery.test_archive_reader import sealed
    from Tests.Backup_Recovery.test_restore_plan import producer
    from tldw_chatbook.Backup_Recovery.inventory import _sqlite_sidecars
    from tldw_chatbook.Backup_Recovery.models import Inventory, StorageItem
    from tldw_chatbook.Backup_Recovery.restore_plan import plan_restore
    from tldw_chatbook.DB.Library_Collections_DB import LibraryCollectionsDB
    from tldw_chatbook.DB.recovery_core import core_adapters
    from tldw_chatbook.Sync_Interop.reading_control import reading_run_lock

    owner = "db.library_collections"

    def archive_collections(doc):
        producer(doc)
        doc["directories"][0]["synthetic"] = True
        doc["owners"][0].update(owner_id=owner, schema_version=6)
        doc["files"][0]["owner_id"] = owner
        for row in doc["producer_inventory"]:
            row["owner_id"] = owner

    archive = sealed(tmp_path, mutate=archive_collections)
    destination = tmp_path / "live"
    destination.mkdir()
    database = destination / "note.txt"
    LibraryCollectionsDB(database, "reading-restore").close()
    main = StorageItem(owner, "file", database, "included", ())
    lock = database.with_name(database.name + ".reading-sync.lock")
    with reading_run_lock(database):
        original = lock.stat()
        sidecars = _sqlite_sidecars((main,), core_adapters())
        target = Inventory((main, *sidecars), True, "local", ())
        plan = plan_restore(
            archive, mode="replace", destinations={"root": destination}, target=target
        )
        assert dict(plan.preserve)["file:reading-sync.lock"] == lock
        assert lock not in dict(plan.retire).values()
        assert "file:reading-sync.lock" not in plan.safety_scope
        assert original.st_ino == lock.stat().st_ino


@pytest.mark.parametrize("state", ["empty", "interrupted", "unexpected"])
def test_media_download_inventory_preserves_only_known_partial_files(
    tmp_path, monkeypatch, state
):
    from tldw_chatbook.Backup_Recovery.inventory import BLOCKING, discover
    from tldw_chatbook.Backup_Recovery.profile_paths import database_leaf
    from tldw_chatbook.DB.Client_Media_DB_v2 import MediaDatabase
    from tldw_chatbook.Sync_Interop.media_originals import _stage

    config, reading_lock = _profile(tmp_path, monkeypatch)
    path = reading_lock.parent / database_leaf("media_db_path")
    media = MediaDatabase(path, "backup")
    root = path.with_name(path.name + ".original-downloads")
    record = {
        "media_uuid": "fixture",
        "original": {"payload_hash": "sha256:" + "a" * 64},
    }
    try:
        if state == "empty":
            with _stage(media, "home", record):
                pass
        else:
            with pytest.raises(OSError, match="interrupted transfer"):
                with _stage(media, "home", record) as stream:
                    stream.write(b"downloaded prefix")
                    raise OSError("interrupted transfer")
        if state == "unexpected":
            (root / "my-file").write_bytes(b"retain")
    finally:
        media.close()
    rows = {
        item.path: item
        for item in discover((config,)).items
        if item.path and item.path.is_relative_to(root)
    }
    assert rows[root].status == "intentionally_excluded"
    for path in root.iterdir():
        if path.name == "my-file":
            assert rows[path].status in BLOCKING
        else:
            assert rows[path].status == "intentionally_excluded"
            assert path.read_bytes() == b"downloaded prefix"
