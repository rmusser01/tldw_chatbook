"""Installation registry provisioning and existing-only recovery boundaries."""

from __future__ import annotations

import importlib
import os
import shutil
import sqlite3
import stat
from dataclasses import replace

import keyring
import pytest

from Tests.Personal_Context.test_purge_journal import binding, journal, receipt
from Tests.Personal_Context.test_purge_key_durability import InsecureKeyring
from tldw_chatbook.Personal_Context.key_protector import ProfileLockedError
from tldw_chatbook.Utils import private_paths

SYNC_FILE = "tldw_chatbook_sync_state.db"
RECEIPT_DIR = "personal_context_purge_receipts"


def registry_module():
    return importlib.import_module("tldw_chatbook.Personal_Context.purge_registry")


@pytest.fixture
def installation(tmp_path, monkeypatch):
    # Bootstrap the real private-file admission before injecting durability faults.
    private_paths.create_private_text(tmp_path / "admission-probe", "probe")
    monkeypatch.setattr(keyring, "get_keyring", lambda: InsecureKeyring())
    canonical = tmp_path / "canonical.db"
    options = {
        "data_dir": tmp_path,
        "canonical_db_path": canonical,
        "passphrase_provider": lambda: "registry-passphrase",
    }
    return options


def provision(options):
    return registry_module().provision_purge_registry(**options)


def reopen(options):
    return registry_module().open_purge_registry(**options)


def test_fresh_provisioning_returns_durable_registry_without_profile_keys(installation):
    registry = provision(installation)
    assert registry.state_repository.is_durable
    assert registry.state_repository.db_path == installation["data_dir"] / SYNC_FILE
    assert not installation["canonical_db_path"].exists()
    assert list((installation["data_dir"] / RECEIPT_DIR).iterdir()) == []
    with sqlite3.connect(registry.state_repository.db_path) as connection:
        assert connection.execute("SELECT version FROM schema_version").fetchall() == [
            (11,)
        ]


def test_unavailable_startup_keyring_does_not_consume_first_install(installation, monkeypatch):
    from Tests.Personal_Context.test_purge_key_durability import SecureKeyring

    root = installation["data_dir"]
    canonical = installation["canonical_db_path"]
    options = {"data_dir": root, "canonical_db_path": canonical, "client_id": "app"}
    initialize = registry_module().open_or_provision_installation_purge_registry

    with pytest.raises(ProfileLockedError):
        initialize(**options)
    assert not (root / SYNC_FILE).exists()
    assert not (root / RECEIPT_DIR).exists()
    assert not list(root.glob(".personal-context-lifecycle-*.lock"))

    backend = SecureKeyring()
    monkeypatch.setattr(keyring, "get_keyring", lambda: backend)
    assert initialize(**options).state_repository.is_durable


def test_existing_registry_reopens_without_lazy_initialization(
    installation, monkeypatch
):
    provision(installation)
    from tldw_chatbook.Sync_Interop.sync_state_repository import SyncStateRepository

    def forbidden(*args, **kwargs):
        pytest.fail("existing-only registry attempted lazy schema initialization")

    monkeypatch.setattr(SyncStateRepository, "_ensure_schema", forbidden)
    registry = reopen(installation)
    registry.lifecycle.assert_admissible(
        binding(installation["canonical_db_path"]).owner
    )


@pytest.mark.parametrize("missing", ["root", "registry", "custody"])
def test_missing_registry_components_are_not_recreated(installation, missing):
    root = installation["data_dir"]
    if missing != "root":
        provision(installation)
        if missing == "registry":
            (root / SYNC_FILE).unlink()
        else:
            (root / RECEIPT_DIR).rmdir()
    else:
        installation = {**installation, "data_dir": root / "absent"}
        root = installation["data_dir"]
    with pytest.raises(ProfileLockedError):
        reopen(installation)
    if missing == "root":
        assert not root.exists()
    elif missing == "registry":
        assert not (root / SYNC_FILE).exists()
    else:
        assert not (root / RECEIPT_DIR).exists()


@pytest.mark.parametrize("artifact", ["canonical", "registry", "custody"])
def test_fresh_provisioning_cannot_repair_existing_installation(installation, artifact):
    root = installation["data_dir"]
    if artifact == "custody":
        (root / RECEIPT_DIR).mkdir(mode=0o700)
    else:
        path = (
            installation["canonical_db_path"]
            if artifact == "canonical"
            else root / SYNC_FILE
        )
        private_paths.create_private_text(path, "sentinel")
    with pytest.raises(ProfileLockedError):
        provision(installation)
    if artifact != "custody":
        assert path.read_text() == "sentinel"


@pytest.mark.parametrize("phase", ["received", "acknowledged"])
def test_fixed_registry_discovers_fence_after_peer_and_profile_switch(
    installation, phase
):
    registry = provision(installation)
    value = journal(receipt(binding(installation["canonical_db_path"])))
    registry.state_repository.begin_personal_context_purge(
        value.receipt,
        sealed_journal=registry.receipt_protector.seal(value, create=True),
    )
    value = journal(value.receipt, complete=True)
    registry.state_repository.complete_personal_context_purge_inventory(
        receipt=value.receipt, sealed_journal=registry.receipt_protector.seal(value)
    )
    if phase == "acknowledged":
        for next_phase in (
            "canonical_removed",
            "drafts_removed",
            "sync_removed",
            "keys_removed",
            "acknowledged",
        ):
            prior = value.phase
            value = replace(
                value,
                phase=next_phase,
                custody_targets=tuple(
                    replace(target, deleted=True) for target in value.custody_targets
                ),
            )
            registry.state_repository.advance_personal_context_purge(
                receipt=value.receipt,
                expected_phase=prior,
                phase=next_phase,
                sealed_journal=registry.receipt_protector.seal(value),
            )
    recovered = reopen(installation)
    switched = replace(value.receipt.binding.owner, profile_id="other-selected-profile")
    with pytest.raises(ProfileLockedError):
        recovered.lifecycle.assert_admissible(switched, generation=999)
    assert (
        recovered.lifecycle.committed_records(switched)[0].binding
        == value.receipt.binding
    )


@pytest.mark.parametrize(
    "damage", ["corrupt", "old_schema", "removed_guard", "lost_receipt"]
)
def test_existing_registry_damage_cannot_be_repaired_or_admitted(installation, damage):
    registry = provision(installation)
    path = registry.state_repository.db_path
    if damage == "lost_receipt":
        value = journal(receipt(binding(installation["canonical_db_path"])))
        registry.state_repository.begin_personal_context_purge(
            value.receipt,
            sealed_journal=registry.receipt_protector.seal(value, create=True),
        )
        for bundle in (installation["data_dir"] / RECEIPT_DIR).iterdir():
            bundle.unlink()
    elif damage == "corrupt":
        private_paths.atomic_private_write_bytes(path, b"not a SQLite database")
    else:
        with sqlite3.connect(path) as connection:
            if damage == "old_schema":
                connection.execute("DELETE FROM schema_version")
                connection.execute("INSERT INTO schema_version VALUES (9)")
            else:
                name = connection.execute(
                    "SELECT name FROM sqlite_master WHERE type='trigger' LIMIT 1"
                ).fetchone()[0]
                connection.execute(f'DROP TRIGGER "{name}"')
    with pytest.raises(ProfileLockedError):
        reopen(installation)
    if damage == "lost_receipt":
        assert list((installation["data_dir"] / RECEIPT_DIR).iterdir()) == []
    if damage == "old_schema":
        with sqlite3.connect(path) as connection:
            assert connection.execute(
                "SELECT version FROM schema_version"
            ).fetchall() == [(9,)]


def test_custody_unavailable_never_returns_memory_proof(installation):
    provision(installation)
    with pytest.raises(ProfileLockedError):
        reopen({**installation, "passphrase_provider": None})


def test_existing_only_registry_does_not_harden_public_custody_directory(installation):
    provision(installation)
    directory = installation["data_dir"] / RECEIPT_DIR
    directory.chmod(0o755)
    with pytest.raises(ProfileLockedError):
        reopen(installation)
    assert stat.S_IMODE(directory.stat().st_mode) == 0o755


def test_existing_namespace_cannot_hide_directory_sync_failure(
    installation, monkeypatch
):
    provision(installation)

    def fail(fd):
        raise OSError("directory synchronization still unavailable")

    monkeypatch.setattr(private_paths.os, "fsync", fail)
    with pytest.raises(ProfileLockedError):
        reopen(installation)


def test_existing_registry_refuses_unverified_directory_walk(installation, monkeypatch):
    provision(installation)
    module = registry_module()

    def unverified(path, **kwargs):
        return private_paths.PrivatePathResult(
            path, private_paths.PrivatePathStatus.UNVERIFIED_PLATFORM
        )

    monkeypatch.setattr(module, "verify_trusted_directory", unverified)
    with pytest.raises(ProfileLockedError):
        reopen(installation)


def test_same_canonical_owner_cannot_select_another_empty_registry(installation):
    registry = provision(installation)
    value = journal(receipt(binding(installation["canonical_db_path"])))
    registry.state_repository.begin_personal_context_purge(
        value.receipt,
        sealed_journal=registry.receipt_protector.seal(value, create=True),
    )
    alternate = installation["data_dir"] / "another-data-root"
    alternate.mkdir(mode=0o700)
    with pytest.raises(ProfileLockedError):
        provision({**installation, "data_dir": alternate})
    assert not (alternate / SYNC_FILE).exists()


def test_existing_empty_registry_from_another_installation_cannot_hide_fence(
    installation,
):
    registry = provision(installation)
    value = journal(receipt(binding(installation["canonical_db_path"])))
    registry.state_repository.begin_personal_context_purge(
        value.receipt,
        sealed_journal=registry.receipt_protector.seal(value, create=True),
    )
    alternate = installation["data_dir"] / "another-data-root"
    alternate.mkdir(mode=0o700)
    provision(
        {
            **installation,
            "data_dir": alternate,
            "canonical_db_path": alternate / "canonical.db",
        }
    )
    with pytest.raises(ProfileLockedError):
        reopen({**installation, "data_dir": alternate})


def test_directory_publication_is_synced_before_sql_provisioning(
    installation, monkeypatch
):
    events = []
    real_sync = private_paths.os.fsync
    from tldw_chatbook.Sync_Interop.sync_state_repository import SyncStateRepository

    original = getattr(
        SyncStateRepository, "provision_personal_context_purge_registry", None
    )

    def synchronize(fd):
        metadata = private_paths.os.fstat(fd)
        if stat.S_ISDIR(metadata.st_mode):
            events.append(("directory", metadata.st_dev, metadata.st_ino))
        real_sync(fd)

    def sql_provision(self):
        parent = os.stat(installation["data_dir"])
        custody = os.stat(installation["data_dir"] / RECEIPT_DIR)
        assert ("directory", parent.st_dev, parent.st_ino) in events
        assert ("directory", custody.st_dev, custody.st_ino) in events
        events.append(("sql",))
        return original(self)

    monkeypatch.setattr(private_paths.os, "fsync", synchronize)
    monkeypatch.setattr(
        SyncStateRepository,
        "provision_personal_context_purge_registry",
        sql_provision,
        raising=False,
    )
    provision(installation)
    assert ("sql",) in events


def test_directory_sync_failure_blocks_registry_and_receipt_creation(
    installation, monkeypatch
):
    def fail(fd):
        raise OSError("directory synchronization unavailable")

    monkeypatch.setattr(private_paths.os, "fsync", fail)
    with pytest.raises(ProfileLockedError):
        provision(installation)
    assert not (installation["data_dir"] / SYNC_FILE).exists()
    assert not installation["canonical_db_path"].exists()


def test_sql_provisioning_checks_full_before_begin(installation, monkeypatch):
    from tldw_chatbook.Sync_Interop.sync_state_repository import SyncStateRepository

    original = SyncStateRepository._set_full_durability
    calls = []

    def full(connection):
        assert not connection.in_transaction
        original(connection)
        assert connection.execute("PRAGMA synchronous").fetchone()[0] == 2
        calls.append("full")

    monkeypatch.setattr(SyncStateRepository, "_set_full_durability", staticmethod(full))
    provision(installation)
    assert len(calls) >= 2  # migration plus explicit provisioning commit


def test_failed_full_requirement_never_returns_admission(installation, monkeypatch):
    from tldw_chatbook.Sync_Interop.sync_state_repository import SyncStateRepository

    def fail(connection):
        raise sqlite3.OperationalError("FULL unavailable")

    monkeypatch.setattr(SyncStateRepository, "_set_full_durability", staticmethod(fail))
    with pytest.raises(ProfileLockedError):
        provision(installation)


@pytest.mark.parametrize("operation", [provision, reopen])
def test_registry_never_accepts_memory_root(installation, operation):
    with pytest.raises(ProfileLockedError):
        operation({**installation, "data_dir": ":memory:"})


@pytest.mark.parametrize("owner", ["canonical", "registry"])
@pytest.mark.parametrize("suffix", ["-wal", "-shm", "-journal"])
def test_fresh_registry_refuses_orphaned_sqlite_sidecars(installation, owner, suffix):
    path = (
        installation["canonical_db_path"]
        if owner == "canonical"
        else installation["data_dir"] / SYNC_FILE
    )
    sidecar = path.with_name(path.name + suffix)
    private_paths.create_private_text(sidecar, "old recovery evidence")
    with pytest.raises(ProfileLockedError):
        provision(installation)
    assert sidecar.read_text() == "old recovery evidence"
    assert not (installation["data_dir"] / SYNC_FILE).exists()


def test_real_legacy_wal_is_preserved_when_provisioning_refused(installation):
    root = installation["data_dir"]
    source = root / "legacy-source.db"
    sidecar = root / (SYNC_FILE + "-wal")
    with sqlite3.connect(source) as connection:
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("PRAGMA wal_autocheckpoint=0")
        connection.execute("CREATE TABLE legacy_marker (data TEXT)")
        connection.execute("INSERT INTO legacy_marker VALUES ('prior-installation')")
        connection.commit()
        shutil.copy2(str(source) + "-wal", sidecar)
        sidecar.chmod(0o600)
        original = sidecar.read_bytes()
        with pytest.raises(ProfileLockedError):
            provision(installation)
        assert sidecar.read_bytes() == original
        assert not (root / SYNC_FILE).exists()


@pytest.mark.parametrize(
    "boundary", ["verification", "custody_construction", "discovery"]
)
def test_reopen_rejects_unsynchronized_replacement_custody(
    installation, monkeypatch, boundary
):
    registry = provision(installation)
    value = journal(receipt(binding(installation["canonical_db_path"])))
    registry.state_repository.begin_personal_context_purge(
        value.receipt,
        sealed_journal=registry.receipt_protector.seal(value, create=True),
    )
    module = registry_module()
    directory = installation["data_dir"] / RECEIPT_DIR
    replacement_identity = None
    synchronized = set()
    original_sync = private_paths.os.fsync

    def synchronize(fd):
        metadata = os.fstat(fd)
        if stat.S_ISDIR(metadata.st_mode):
            synchronized.add((metadata.st_dev, metadata.st_ino))
        original_sync(fd)

    def replace_directory():
        nonlocal replacement_identity
        displaced = directory.with_name("displaced-receipts")
        directory.rename(displaced)
        directory.mkdir(mode=0o700)
        for bundle in displaced.iterdir():
            shutil.copy2(bundle, directory / bundle.name)
        metadata = directory.stat()
        replacement_identity = (metadata.st_dev, metadata.st_ino)

    monkeypatch.setattr(private_paths.os, "fsync", synchronize)
    if boundary == "verification":
        original = module.verify_trusted_directory

        def verify(path, **kwargs):
            result = original(path, **kwargs)
            if path == directory:
                replace_directory()
            return result

        monkeypatch.setattr(module, "verify_trusted_directory", verify)
    elif boundary == "custody_construction":
        original = module.build_purge_receipt_key_protector

        def build(**kwargs):
            result = original(**kwargs)
            replace_directory()
            return result

        monkeypatch.setattr(module, "build_purge_receipt_key_protector", build)
    else:
        original = module.PersonalContextLifecycle.committed_records

        def discover(self, owner):
            records = original(self, owner)
            replace_directory()
            return records

        monkeypatch.setattr(
            module.PersonalContextLifecycle, "committed_records", discover
        )
    with pytest.raises(ProfileLockedError):
        reopen(installation)
    assert replacement_identity is not None
    assert replacement_identity not in synchronized
