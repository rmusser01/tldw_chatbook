"""Production construction must fence content keys before opening an owner."""

from __future__ import annotations

import multiprocessing
import sqlite3
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import replace
from types import SimpleNamespace

import keyring
import pytest

from Tests.Personal_Context.test_purge_journal import binding, journal, receipt
from Tests.Personal_Context.test_purge_key_durability import SecureKeyring
from tldw_chatbook.Personal_Context import repository as repository_module
from tldw_chatbook.Personal_Context.bootstrap import bootstrap_personal_context_service
from tldw_chatbook.Personal_Context.key_protector import (
    InMemoryProfileKeyProtector,
    ProfileLockedError,
)
from tldw_chatbook.Personal_Context.lifecycle import (
    PersonalContextLifecycle,
    PersonalContextLifecycleBusy,
)
from tldw_chatbook.Personal_Context.purge_registry import provision_purge_registry
from tldw_chatbook.Personal_Context.repository import PersonalContextRepository
from tldw_chatbook.Utils.private_paths import create_private_text


@pytest.mark.parametrize("entrypoint", ["personal_context", "sync", "app"])
def test_cold_process_import_orders_do_not_cycle(entrypoint):
    statements = {
        "personal_context": "from tldw_chatbook.Personal_Context.repository import PersonalContextRepository",
        "sync": "from tldw_chatbook.Sync_Interop.sync_state_repository import SyncStateRepository",
        "app": "from tldw_chatbook.app import TldwCli",
    }
    result = subprocess.run(
        [sys.executable, "-c", statements[entrypoint]],
        capture_output=True,
        text=True,
        timeout=40,
        check=False,
    )
    assert result.returncode == 0, result.stderr[-4000:]


class TrackingProtector(InMemoryProfileKeyProtector):
    def __init__(self):
        super().__init__()
        self.calls = []
        self.before = lambda operation: None

    def create(self, reference):
        self.calls.append("create")
        self.before("create")
        return super().create(reference)

    def load(self, reference):
        self.calls.append("load")
        self.before("load")
        return super().load(reference)

    def replace(self, reference, material):
        self.calls.append("replace")
        self.before("replace")
        return super().replace(reference, material)


@pytest.fixture
def installation(tmp_path, monkeypatch):
    create_private_text(tmp_path / "admission-probe", "probe")
    backend = SecureKeyring()
    monkeypatch.setattr(keyring, "get_keyring", lambda: backend)
    path = tmp_path / "profile.db"
    registry = provision_purge_registry(data_dir=tmp_path, canonical_db_path=path)
    return path, registry, TrackingProtector()


def commit_barrier(path, registry, *, terminal=False):
    value = journal(receipt(binding(path)))
    with registry.lifecycle.mutation(value.receipt.binding.owner):
        registry.state_repository.begin_personal_context_purge(
            value.receipt,
            sealed_journal=registry.receipt_protector.seal(value, create=True),
        )
        if terminal:
            value = journal(value.receipt, complete=True)
            registry.state_repository.complete_personal_context_purge_inventory(
                receipt=value.receipt,
                sealed_journal=registry.receipt_protector.seal(value),
            )
            for phase in (
                "canonical_removed",
                "drafts_removed",
                "sync_removed",
                "keys_removed",
                "acknowledged",
            ):
                previous = value.phase
                value = replace(
                    value,
                    phase=phase,
                    custody_targets=tuple(
                        replace(t, deleted=True) for t in value.custody_targets
                    ),
                )
                registry.state_repository.advance_personal_context_purge(
                    receipt=value.receipt,
                    expected_phase=previous,
                    phase=phase,
                    sealed_journal=registry.receipt_protector.seal(value),
                )


@pytest.mark.parametrize("entrypoint", ["direct", "bootstrap"])
def test_missing_registry_does_not_open_canonical_or_create_keys(tmp_path, entrypoint):
    path = tmp_path / "profile.db"
    protector = TrackingProtector()
    if entrypoint == "direct":
        with pytest.raises(ProfileLockedError):
            PersonalContextRepository(path, key_protector=protector)
    else:
        service = bootstrap_personal_context_service(
            db_path=path, key_protector=protector
        )
        assert service.status().locked
    assert protector.calls == []
    assert not path.exists()


@pytest.mark.bootstrap_profile
def test_app_bootstrap_does_not_use_available_memory_sync_fallback(
    tmp_path, monkeypatch
):
    from tldw_chatbook.app import TldwCli
    from tldw_chatbook.Sync_Interop.sync_state_repository import SyncStateRepository

    path = tmp_path / "profile.db"
    monkeypatch.setattr(
        "tldw_chatbook.Personal_Context.bootstrap.get_personal_context_db_path",
        lambda: path,
    )
    fallback = SyncStateRepository(":memory:")
    app = SimpleNamespace(sync_state_repository=fallback)
    try:
        service = TldwCli.get_personal_context_service(app)
        assert service.status().locked
        assert app._personal_context_service is service
        assert not path.exists()
    finally:
        fallback.close()


@pytest.mark.parametrize("terminal", [False, True])
@pytest.mark.parametrize("existing", [False, True])
@pytest.mark.parametrize("entrypoint", ["direct", "bootstrap"])
def test_offline_pending_and_terminal_barriers_block_content_activation(
    installation, terminal, existing, entrypoint
):
    path, registry, protector = installation
    if existing:
        PersonalContextRepository(
            path, key_protector=protector
        ).create_provisional_profile()
    protector.calls.clear()
    before = path.read_bytes() if existing else None
    commit_barrier(path, registry, terminal=terminal)
    if entrypoint == "direct":
        with pytest.raises(ProfileLockedError):
            PersonalContextRepository(path, key_protector=protector)
    else:
        service = bootstrap_personal_context_service(
            db_path=path, key_protector=protector
        )
        assert service.status().locked
    assert protector.calls == []
    assert (path.read_bytes() if path.exists() else None) == before


@pytest.mark.parametrize("operation", ["create", "load", "replace"])
def test_profile_custody_never_holds_a_sqlite_transaction(installation, operation):
    path, _registry, protector = installation
    manifest = None
    if operation != "create":
        manifest = PersonalContextRepository(
            path, key_protector=protector
        ).create_provisional_profile()
    checked = []

    def before(actual):
        if actual != operation:
            return
        with sqlite3.connect(path, timeout=0, isolation_level=None) as competitor:
            competitor.execute("BEGIN IMMEDIATE")
            competitor.rollback()
        checked.append(actual)

    protector.before = before
    options = {}
    if operation == "replace":
        options = {
            "recovery_integrity_key": protector._materials[
                next(iter(protector._materials))
            ].integrity_key,
            "expected_recovery_profile_id": manifest.profile_id,
        }
    reopened = PersonalContextRepository(path, key_protector=protector, **options)
    if operation == "create":
        assert checked == []
        reopened.create_provisional_profile()
    assert checked == [operation]
    if manifest is not None:
        assert reopened.get_manifest() == manifest


def test_recovery_guard_spans_post_commit_key_replacement(installation):
    path, registry, protector = installation
    first = PersonalContextRepository(path, key_protector=protector)
    manifest = first.create_provisional_profile()
    entered, release = threading.Event(), threading.Event()

    def before(operation):
        if operation == "replace":
            entered.set()
            assert release.wait(10)

    protector.before = before
    owner = binding(path).owner
    competitor = type(registry.lifecycle)(
        state_repository=registry.state_repository, timeout=0
    )
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(
            PersonalContextRepository,
            path,
            key_protector=protector,
            recovery_integrity_key=first._keys.integrity_key,
            expected_recovery_profile_id=manifest.profile_id,
        )
        try:
            assert entered.wait(10)
            with (
                pytest.raises(PersonalContextLifecycleBusy),
                competitor.mutation(owner),
            ):
                pass
        finally:
            release.set()
        assert future.result(10).get_manifest() == manifest


def test_key_loading_rechecks_trusted_canonical_generation_before_activation(
    installation,
):
    path, _registry, protector = installation
    first = PersonalContextRepository(path, key_protector=protector)
    first.create_provisional_profile()

    def before(operation):
        if operation == "load":
            with sqlite3.connect(path, timeout=0) as competitor:
                competitor.execute("UPDATE profile_meta SET purge_generation = 99")

    protector.before = before
    with pytest.raises(ProfileLockedError):
        PersonalContextRepository(path, key_protector=protector)
    assert "replace" not in protector.calls


def _probe_process_guard(path, registry_path, result):
    from tldw_chatbook.Personal_Context.purge_models import PersonalContextOwner
    from tldw_chatbook.Sync_Interop.sync_state_repository import SyncStateRepository

    lifecycle = PersonalContextLifecycle(
        state_repository=SyncStateRepository(registry_path), timeout=0
    )
    try:
        with lifecycle.mutation(PersonalContextOwner(str(path), "other-process")):
            result.put("entered")
    except PersonalContextLifecycleBusy:
        result.put("busy")


def test_cross_process_recovery_activation_holds_the_os_guard(installation):
    path, registry, protector = installation
    first = PersonalContextRepository(path, key_protector=protector)
    manifest = first.create_provisional_profile()
    entered, release = threading.Event(), threading.Event()

    def before(operation):
        if operation == "replace":
            entered.set()
            assert release.wait(30)

    protector.before = before
    context = multiprocessing.get_context("spawn")
    result = context.Queue()
    process = context.Process(
        target=_probe_process_guard,
        args=(path, registry.state_repository.db_path, result),
    )
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(
            PersonalContextRepository,
            path,
            key_protector=protector,
            recovery_integrity_key=first._keys.integrity_key,
            expected_recovery_profile_id=manifest.profile_id,
        )
        try:
            assert entered.wait(10)
            process.start()
            assert result.get(timeout=20) == "busy"
            process.join(10)
            assert process.exitcode == 0
        finally:
            release.set()
            if process.is_alive():
                process.terminate()
                process.join(10)
            result.close()
            result.join_thread()
        assert future.result(10).get_manifest() == manifest


def test_delayed_bootstrap_replace_cannot_restore_purged_keys(
    installation, monkeypatch
):
    path, registry, protector = installation
    first = PersonalContextRepository(path, key_protector=protector)
    manifest = first.create_provisional_profile()
    protector.calls.clear()
    entered, release = threading.Event(), threading.Event()
    main_thread = threading.get_ident()
    original = PersonalContextLifecycle.mutation

    @contextmanager
    def paused(self, owner):
        if threading.get_ident() != main_thread:
            entered.set()
            assert release.wait(10)
        with original(self, owner):
            yield

    monkeypatch.setattr(PersonalContextLifecycle, "mutation", paused)
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(
            PersonalContextRepository,
            path,
            key_protector=protector,
            recovery_integrity_key=first._keys.integrity_key,
            expected_recovery_profile_id=manifest.profile_id,
        )
        try:
            assert entered.wait(10)
            commit_barrier(path, registry)
        finally:
            release.set()
        with pytest.raises(ProfileLockedError):
            future.result(10)
    assert protector.calls == []


@pytest.mark.parametrize("damage", ["registry", "custody", "legacy", "corrupt", "key"])
def test_damaged_required_registry_blocks_existing_profile_keys(installation, damage):
    path, registry, protector = installation
    PersonalContextRepository(
        path, key_protector=protector
    ).create_provisional_profile()
    protector.calls.clear()
    before = path.read_bytes()
    if damage == "registry":
        registry.state_repository.db_path.unlink()
    elif damage == "custody":
        (path.parent / "personal_context_purge_receipts").rmdir()
    elif damage == "legacy":
        with sqlite3.connect(registry.state_repository.db_path) as connection:
            connection.execute("UPDATE schema_version SET version = 9")
    elif damage == "corrupt":
        registry.state_repository.db_path.write_bytes(b"unavailable-registry")
    else:
        commit_barrier(path, registry)
        keyring.get_keyring().values.clear()
    with pytest.raises(ProfileLockedError):
        PersonalContextRepository(path, key_protector=protector)
    assert protector.calls == []
    assert path.read_bytes() == before


@pytest.mark.parametrize(
    "admission_failure", ["missing", "pending", "terminal", "busy"]
)
def test_locked_bootstrap_never_probes_canonical_after_failed_admission(
    installation, monkeypatch, admission_failure
):
    path, registry, protector = installation
    PersonalContextRepository(
        path, key_protector=protector
    ).create_provisional_profile()
    if admission_failure == "missing":
        registry.state_repository.db_path.unlink()
    elif admission_failure in {"pending", "terminal"}:
        commit_barrier(path, registry, terminal=admission_failure == "terminal")
    else:

        @contextmanager
        def busy(self, owner):
            raise PersonalContextLifecycleBusy()
            yield

        monkeypatch.setattr(PersonalContextLifecycle, "mutation", busy)
    opened = []
    original = repository_module.connect_private_sqlite

    def tracked(owner, database, **options):
        opened.append(database)
        return original(owner, database, **options)

    monkeypatch.setattr(repository_module, "connect_private_sqlite", tracked)
    service = bootstrap_personal_context_service(db_path=path, key_protector=protector)
    assert service.status().locked
    assert opened == []


@pytest.mark.parametrize(
    "options",
    [
        {
            "recovery_integrity_key": b"invalid",
            "expected_recovery_profile_id": "profile",
        },
        {"expected_recovery_profile_id": "profile"},
    ],
)
def test_invalid_recovery_input_never_probes_a_required_missing_registry(
    installation, monkeypatch, options
):
    path, registry, protector = installation
    PersonalContextRepository(
        path, key_protector=protector
    ).create_provisional_profile()
    registry.state_repository.db_path.unlink()
    opened = []
    original = repository_module.connect_private_sqlite

    def tracked(owner, database, **kwargs):
        opened.append(database)
        return original(owner, database, **kwargs)

    monkeypatch.setattr(repository_module, "connect_private_sqlite", tracked)
    service = bootstrap_personal_context_service(
        db_path=path, key_protector=protector, **options
    )
    assert service.status().locked
    assert opened == []


def test_missing_content_key_does_not_commit_schema_upgrade(installation):
    path, _registry, protector = installation
    PersonalContextRepository(
        path, key_protector=protector
    ).create_provisional_profile()
    with sqlite3.connect(path) as connection:
        connection.execute("DROP TABLE local_unlinked_scopes")
        connection.execute("UPDATE personal_context_schema SET version = 5")
    protector.clear_without_authorization()
    with pytest.raises(ProfileLockedError):
        PersonalContextRepository(path, key_protector=protector)
    with sqlite3.connect(path) as connection:
        assert connection.execute(
            "SELECT version FROM personal_context_schema"
        ).fetchall() == [(5,)]
        assert (
            connection.execute(
                "SELECT name FROM sqlite_master WHERE name = 'local_unlinked_scopes'"
            ).fetchall()
            == []
        )
