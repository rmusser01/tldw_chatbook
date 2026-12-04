"""Cached canonical owners must join durable admission through custody."""

from __future__ import annotations

import asyncio
import multiprocessing
import os
import sqlite3
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager

import keyring
import pytest
from keyring.backends.fail import Keyring
from tldw_profile_core import ProfileScope, ScopeKind

from Tests.Personal_Context.installation import prepare_installation, receipt_passphrase
from Tests.Personal_Context.test_profile_reconciliation import _snapshot
from Tests.Personal_Context.test_purge_bootstrap import (
    _probe_process_guard,
    commit_barrier,
)
from Tests.Personal_Context.test_purge_bootstrap import (
    installation as _installation_fixture,
)
from tldw_chatbook.Personal_Context import repository as repository_module
from tldw_chatbook.Personal_Context.key_protector import (
    InMemoryProfileKeyProtector,
    ProfileLockedError,
)
from tldw_chatbook.Personal_Context.lifecycle import (
    PersonalContextLifecycle,
    PersonalContextLifecycleBusy,
)
from tldw_chatbook.Personal_Context.purge_models import PersonalContextOwner
from tldw_chatbook.Personal_Context.reconciliation import build_reconciliation_plan
from tldw_chatbook.Personal_Context.repository import PersonalContextRepository
from tldw_chatbook.Personal_Context.service import (
    PersonalContextService,
    ProfileOperationalState,
)

installation = _installation_fixture


@pytest.fixture
def canonical(installation, record_factory):
    path, registry, protector = installation
    repository = PersonalContextRepository(path, key_protector=protector)
    service = PersonalContextService(repository)
    manifest = service.create_profile()
    record = record_factory(manifest.profile_id).model_copy(
        update={"scope_id": service.list_scopes()[0].scope_id}
    )
    repository.commit_record_version(record, expected_version_id=None)
    return repository, service, registry, protector, record


def _operations(repository, record):
    return {
        "manifest": repository.get_manifest,
        "records": repository.list_records,
        "record": lambda: repository.get_record(record.record_id),
        "scopes": repository.list_scopes,
        "proposals": repository.list_proposals,
        "export": repository.read_export_snapshot,
        "runtime": lambda: repository.get_runtime_policy("global"),
        "bindings": repository.list_validated_scope_bindings,
        "outbox": repository.list_pending_outbox,
        "quarantine": repository.list_quarantine,
        "heads": repository.first_link_head_rows,
        "destroyed": repository.is_destroyed,
        "key_version": repository.current_key_version,
        "integrity_key": lambda: repository.active_integrity_key_matches(b"x" * 32),
        "write_runtime": lambda: repository.commit_runtime_policy("global", {"v": 1}),
        "write_outbox": lambda: repository.commit_outbox_body(
            object_type="record", object_id="held", version_id="v1", body={"v": 1}
        ),
        "quarantine_write": lambda: repository.quarantine_object(
            "record", record.record_id, record.version_id, "integrity_failure"
        ),
        "create": repository.create_provisional_profile,
        "local_remove": repository.destroy_profile_content,
        "release_freeze": lambda: repository.release_first_link_freeze(
            plan_id="review"
        ),
    }


@pytest.mark.parametrize("terminal", [False, True])
@pytest.mark.parametrize(
    "operation",
    [
        "manifest",
        "records",
        "record",
        "scopes",
        "proposals",
        "export",
        "runtime",
        "bindings",
        "outbox",
        "quarantine",
        "heads",
        "destroyed",
        "key_version",
        "integrity_key",
        "write_runtime",
        "write_outbox",
        "quarantine_write",
        "create",
        "local_remove",
        "release_freeze",
    ],
)
def test_cached_owner_rejects_fence_before_sql_or_keys(
    canonical, monkeypatch, operation, terminal
):
    repository, _, registry, protector, record = canonical
    commit_barrier(repository.db_path, registry, terminal=terminal)
    opened = []
    original = repository._connect

    def tracked():
        opened.append(True)
        return original()

    monkeypatch.setattr(repository, "_connect", tracked)
    protector.calls.clear()
    with pytest.raises(ProfileLockedError, match="personal_context_purge_fenced"):
        _operations(repository, record)[operation]()
    assert (opened, protector.calls) == ([], [])


@pytest.mark.parametrize("damage", ["missing", "corrupt", "legacy"])
def test_cached_owner_cannot_use_unavailable_registry(canonical, damage):
    repository, _, registry, _, _ = canonical
    path = registry.state_repository.db_path
    if damage == "missing":
        path.unlink()
    elif damage == "corrupt":
        path.write_bytes(b"not-a-registry")
    else:
        with closing(sqlite3.connect(path)) as connection:
            connection.execute("UPDATE schema_version SET version = 9")
            connection.commit()
    with pytest.raises(ProfileLockedError):
        repository.list_records()


def test_service_status_becomes_locked_without_canonical_probe(canonical, monkeypatch):
    repository, service, registry, _, _ = canonical
    commit_barrier(repository.db_path, registry)
    opened = []
    original = repository._connect

    def tracked():
        opened.append(True)
        return original()

    monkeypatch.setattr(repository, "_connect", tracked)
    assert service.status().locked
    assert opened == []


def test_cached_absent_status_still_requires_the_durable_registry(installation):
    path, registry, protector = installation
    service = PersonalContextService(
        PersonalContextRepository(path, key_protector=protector)
    )
    assert service.status().state is ProfileOperationalState.ABSENT
    assert service._absent_storage_signature is not None

    registry.state_repository.db_path.unlink()

    status = service.status()
    assert status.state is ProfileOperationalState.LOCKED
    assert not status.runtime_enabled


def test_read_guard_spans_decryption_after_connection_close(canonical, monkeypatch):
    repository, _, registry, _, record = canonical
    entered, release = threading.Event(), threading.Event()
    decrypt = repository._decrypt_row

    def paused(row):
        entered.set()
        assert release.wait(15)
        return decrypt(row)

    monkeypatch.setattr(repository, "_decrypt_row", paused)
    contender = PersonalContextLifecycle(
        state_repository=registry.state_repository, timeout=0
    )
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(repository.get_record, record.record_id)
        try:
            assert entered.wait(10)
            with (
                pytest.raises(PersonalContextLifecycleBusy),
                contender.mutation(
                    PersonalContextOwner(str(repository.db_path), "reader")
                ),
            ):
                pass
        finally:
            release.set()
        assert future.result(10) == record


def test_writer_delayed_before_admission_cannot_enqueue_after_barrier(
    canonical, monkeypatch
):
    repository, _, registry, _, record = canonical
    entered, release = threading.Event(), threading.Event()
    main_thread = threading.get_ident()
    mutation = PersonalContextLifecycle.mutation

    @contextmanager
    def paused(self, owner):
        if threading.get_ident() != main_thread:
            entered.set()
            assert release.wait(15)
        with mutation(self, owner):
            yield

    monkeypatch.setattr(PersonalContextLifecycle, "mutation", paused)
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(_operations(repository, record)["write_outbox"])
        try:
            assert entered.wait(2)
            commit_barrier(repository.db_path, registry)
        finally:
            release.set()
        with pytest.raises(ProfileLockedError):
            future.result(10)


def _fresh_values(repository, manifest):
    fresh = manifest.model_copy(
        update={"profile_id": "profile-fresh", "current_version_id": "manifest-fresh"}
    )
    scope = ProfileScope(
        scope_id="scope-fresh",
        profile_id=fresh.profile_id,
        kind=ScopeKind.GLOBAL,
        version_id="scope-version-fresh",
        created_at=fresh.created_at,
        updated_at=fresh.updated_at,
    )
    return fresh, scope


def test_start_fresh_key_access_is_outside_sql(canonical):
    repository, _, _, protector, _ = canonical
    manifest = repository.get_manifest()
    repository.destroy_profile_content()
    fresh, scope = _fresh_values(repository, manifest)

    def before(operation):
        if operation == "create":
            with closing(sqlite3.connect(repository.db_path, timeout=0)) as connection:
                connection.execute("BEGIN IMMEDIATE")
                connection.rollback()

    protector.before = before
    repository.reinitialize_destroyed_profile(fresh, scope)
    assert repository.get_manifest() == fresh


def test_local_delete_holds_guard_after_commit_through_key_deletion(
    canonical, monkeypatch
):
    repository, _, registry, protector, _ = canonical
    entered, release = threading.Event(), threading.Event()
    delete = protector.delete

    def paused(reference):
        with closing(sqlite3.connect(repository.db_path, timeout=0)) as connection:
            connection.execute("BEGIN IMMEDIATE")
            connection.rollback()
        entered.set()
        assert release.wait(15)
        delete(reference)

    monkeypatch.setattr(protector, "delete", paused)
    contender = PersonalContextLifecycle(
        state_repository=registry.state_repository, timeout=0
    )
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(repository.destroy_profile_content)
        try:
            assert entered.wait(10)
            with (
                pytest.raises(PersonalContextLifecycleBusy),
                contender.mutation(
                    PersonalContextOwner(str(repository.db_path), "delete")
                ),
            ):
                pass
        finally:
            release.set()
        future.result(10)


def test_fenced_removed_installation_cannot_start_fresh(canonical):
    repository, service, registry, protector, _ = canonical
    service.remove_local_profile(confirm_only_copy=True)
    commit_barrier(repository.db_path, registry)
    protector.calls.clear()
    with pytest.raises(ProfileLockedError, match="personal_context_purge_fenced"):
        service.start_fresh_profile()
    assert protector.calls == []


@pytest.mark.parametrize("terminal", [False, True, None])
@pytest.mark.parametrize("operation", ["presence", "release"])
def test_standalone_recovery_helpers_do_not_open_fenced_canonical_sql(
    canonical, monkeypatch, operation, terminal
):
    repository, _, registry, _, _ = canonical
    if terminal is None:
        registry.state_repository.db_path.unlink()
    else:
        commit_barrier(repository.db_path, registry, terminal=terminal)
    opened = []
    connect = repository_module.connect_private_sqlite

    def tracked(*args, **kwargs):
        opened.append(True)
        return connect(*args, **kwargs)

    monkeypatch.setattr(repository_module, "connect_private_sqlite", tracked)
    if operation == "presence":
        assert not repository_module.profile_presence_hint(repository.db_path)
    else:
        with pytest.raises(ProfileLockedError):
            repository_module.release_first_link_freeze_for_recovery(
                repository.db_path, plan_id="review"
            )
    assert opened == []


def test_recovery_freeze_release_reads_inside_immediate_transaction(
    canonical, monkeypatch
):
    repository, _, _, _, _ = canonical
    opened, reads = [], []
    connect = repository_module.connect_private_sqlite

    def tracked(*args, **kwargs):
        connection = connect(*args, **kwargs)
        opened.append(connection)

        def authorize(action, *unused):
            if action == sqlite3.SQLITE_READ:
                reads.append(connection.in_transaction)
            return sqlite3.SQLITE_OK

        connection.set_authorizer(authorize)
        return connection

    monkeypatch.setattr(repository_module, "connect_private_sqlite", tracked)
    assert not repository_module.release_first_link_freeze_for_recovery(
        repository.db_path, plan_id="not-frozen"
    )
    assert reads and all(reads)
    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
        opened[0].execute("SELECT 1")


def test_failed_fresh_rollback_reports_incomplete_key_cleanup(canonical, monkeypatch):
    repository, service, _, protector, _ = canonical
    manifest = repository.get_manifest()
    repository.destroy_profile_content()
    fresh, scope = _fresh_values(repository, manifest)

    def fail_insert(*args, **kwargs):
        raise ValueError("injected persistence failure")

    def fail_delete(reference):
        raise ProfileLockedError("injected custody failure")

    with monkeypatch.context() as patch:
        patch.setattr(repository, "_insert_encrypted", fail_insert)
        patch.setattr(protector, "delete", fail_delete)
        with pytest.raises(ProfileLockedError, match="cleanup is incomplete"):
            repository.reinitialize_destroyed_profile(fresh, scope)
    assert repository.is_destroyed()
    assert repository._keys is None
    failed_keys = protector.load(repository._profile_ref)
    service.finish_secure_removal()
    assert protector.is_empty
    repaired = service.start_fresh_profile()
    assert repository.get_manifest() == repaired
    assert protector.load(repository._profile_ref) != failed_keys


@pytest.mark.parametrize("operation", ["delete", "link"])
def test_post_commit_custody_keeps_native_process_guard(
    canonical, monkeypatch, operation
):
    repository, _, registry, protector, _ = canonical
    if operation == "link":
        remote = _snapshot(
            scopes=(
                repository.list_scopes()[0].model_copy(
                    update={"profile_id": "profile-server", "scope_id": "scope-server"}
                ),
            ),
            records=(),
        )
        plan = build_reconciliation_plan(
            local_manifest=repository.get_manifest(),
            local_scopes=repository.list_scopes(),
            local_records=repository.list_records(),
            local_proposals=(),
            remote=remote,
            local_workspace_bindings={},
        )
        assert not plan.required_decision_ids
        repository.acquire_first_link_freeze(
            plan_id=plan.plan_id, snapshot_token=plan.local_snapshot_token
        )
        call = lambda: repository.apply_reviewed_link(
            plan=plan, remote=remote, decisions={}, integrity_key=b"s" * 32
        )
        custody_method = "replace"
    else:
        call = repository.destroy_profile_content
        custody_method = "delete"
    entered, release = threading.Event(), threading.Event()
    custody = getattr(protector, custody_method)

    def paused(*args):
        with closing(sqlite3.connect(repository.db_path, timeout=0)) as connection:
            connection.execute("BEGIN IMMEDIATE")
            connection.rollback()
        entered.set()
        assert release.wait(30)
        custody(*args)

    monkeypatch.setattr(protector, custody_method, paused)
    context = multiprocessing.get_context("spawn")
    result = context.Queue()
    process = context.Process(
        target=_probe_process_guard,
        args=(repository.db_path, registry.state_repository.db_path, result),
    )
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(call)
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
        future.result(10)


def test_start_fresh_holds_shared_guard_between_verification_and_deletion(
    canonical, monkeypatch
):
    repository, service, registry, protector, _ = canonical
    service.remove_local_profile(confirm_only_copy=True)
    other = PersonalContextRepository(repository.db_path, key_protector=protector)
    entered, release = threading.Event(), threading.Event()
    is_destroyed = repository.is_destroyed

    def paused():
        destroyed = is_destroyed()
        entered.set()
        assert release.wait(15)
        return destroyed

    monkeypatch.setattr(repository, "is_destroyed", paused)
    other._lifecycle = PersonalContextLifecycle(
        state_repository=registry.state_repository, timeout=0
    )
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(service.start_fresh_profile)
        try:
            assert entered.wait(10)
            with pytest.raises(PersonalContextLifecycleBusy):
                PersonalContextService(other).start_fresh_profile()
        finally:
            release.set()
        assert future.result(10) == repository.get_manifest()


@pytest.mark.parametrize("operation", ["presence", "release"])
def test_standalone_helpers_accept_independent_receipt_passphrase(
    tmp_path, monkeypatch, operation
):
    monkeypatch.setattr(keyring, "get_keyring", Keyring)
    path = tmp_path / "profile.db"
    prepare_installation(path)
    repository = PersonalContextRepository(
        path,
        key_protector=InMemoryProfileKeyProtector(),
        receipt_passphrase_provider=receipt_passphrase,
    )
    repository.create_provisional_profile()
    if operation == "presence":
        assert repository_module.profile_presence_hint(
            path, receipt_passphrase_provider=receipt_passphrase
        )
    else:
        assert not repository_module.release_first_link_freeze_for_recovery(
            path,
            plan_id="not-frozen",
            receipt_passphrase_provider=receipt_passphrase,
        )


@pytest.mark.skipif(not hasattr(os, "fork"), reason="native fork is unavailable")
@pytest.mark.parametrize("terminal", [False, True])
def test_forked_cached_owner_refuses_after_new_fence(tmp_path, terminal):
    # Bound the native fork without altering the parent test's execution context.
    code = """
import os
import sys
from pathlib import Path
import keyring
from Tests.Personal_Context.test_purge_bootstrap import TrackingProtector, commit_barrier
from Tests.Personal_Context.test_purge_key_durability import SecureKeyring
from Tests.Personal_Context.test_purge_journal import binding, journal, receipt
from tldw_chatbook.Personal_Context.key_protector import ProfileLockedError
from tldw_chatbook.Personal_Context.purge_registry import provision_purge_registry
from tldw_chatbook.Personal_Context.repository import PersonalContextRepository
from tldw_chatbook.Utils.private_paths import create_private_text

backend = SecureKeyring()
keyring.get_keyring = lambda: backend
path = Path(sys.argv[1])
create_private_text(path.parent / 'probe', 'probe')
registry = provision_purge_registry(data_dir=path.parent, canonical_db_path=path)
repository = PersonalContextRepository(path, key_protector=TrackingProtector())
repository.create_provisional_profile()
registry.receipt_protector.seal(journal(receipt(binding(path))), create=True)
resume_read, resume_write = os.pipe()
result_read, result_write = os.pipe()
with repository._operation():
    pid = os.fork()
    if pid == 0:
        os.close(resume_write)
        os.close(result_read)
        os.read(resume_read, 1)
        opened = []
        connect = repository._connect
        def tracked():
            opened.append(True)
            return connect()
        repository._connect = tracked
        try:
            repository.get_manifest()
        except ProfileLockedError as exc:
            outcome = str(exc)
        else:
            outcome = 'read'
        os.write(result_write, (outcome + ':' + str(len(opened))).encode())
        os._exit(0)
os.close(resume_read)
os.close(result_write)
commit_barrier(path, registry, terminal=sys.argv[2] == 'terminal')
os.write(resume_write, b'1')
os.close(resume_write)
outcome = os.read(result_read, 1000).decode()
os.close(result_read)
_, status = os.waitpid(pid, 0)
assert status == 0, status
assert outcome in {
    'personal_context_purge_fenced:0',
    'personal_context_lifecycle_unavailable:0',
}, outcome
"""
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            code,
            str(tmp_path / "profile.db"),
            "terminal" if terminal else "pending",
        ],
        capture_output=True,
        text=True,
        timeout=40,
        check=False,
    )
    assert result.returncode == 0, result.stderr[-4000:]


@pytest.mark.parametrize("terminal", [False, True])
def test_copied_foreign_process_depth_requires_new_authentication(
    canonical, monkeypatch, terminal
):
    repository, _, registry, _, _ = canonical
    repository._operation_local.depth = 1
    repository._operation_local.pid = os.getpid() - 1
    commit_barrier(repository.db_path, registry, terminal=terminal)
    opened = []
    connect = repository._connect

    def tracked():
        opened.append(True)
        return connect()

    monkeypatch.setattr(repository, "_connect", tracked)
    with pytest.raises(ProfileLockedError, match="personal_context_purge_fenced"):
        repository.get_manifest()
    assert opened == []


def test_nested_sql_reentry_skips_custody_and_unwinds_after_exception(
    canonical, monkeypatch
):
    repository, _, registry, _, _ = canonical
    admit = repository._lifecycle.assert_admissible

    def outside_sql(owner, **kwargs):
        with closing(sqlite3.connect(repository.db_path, timeout=0)) as connection:
            connection.execute("BEGIN IMMEDIATE")
            connection.rollback()
        return admit(owner, **kwargs)

    monkeypatch.setattr(repository._lifecycle, "assert_admissible", outside_sql)
    with (
        pytest.raises(ValueError, match="injected"),
        repository._operation(),
        repository._transaction(),
    ):
        assert repository.current_key_version() == 1
        raise ValueError("injected nested rollback")
    commit_barrier(repository.db_path, registry)
    with pytest.raises(ProfileLockedError):
        repository.current_key_version()


@pytest.mark.asyncio
async def test_other_async_task_cannot_borrow_cached_admission(canonical):
    repository, _, _, _, _ = canonical

    async def borrowed():
        return repository.current_key_version()

    with repository._operation(), pytest.raises(PersonalContextLifecycleBusy):
        await asyncio.create_task(borrowed())


def test_busy_status_is_locked_and_recovers_after_release(canonical):
    repository, service, registry, _, _ = canonical
    lifecycle = PersonalContextLifecycle(
        state_repository=registry.state_repository, timeout=0
    )
    repository._lifecycle = lifecycle
    entered, release = threading.Event(), threading.Event()

    def held():
        with registry.lifecycle.mutation(repository._owner):
            entered.set()
            assert release.wait(15)

    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(held)
        try:
            assert entered.wait(10)
            status = service.status()
            assert status.locked
            assert status.reason_code == "personal_context_lifecycle_busy"
            assert not status.profile_present
        finally:
            release.set()
        future.result(10)
    assert service.status().state == "disabled"


@pytest.mark.parametrize("cleanup_fails", [False, True])
def test_start_fresh_cleans_keys_published_before_custody_raises(
    canonical, monkeypatch, cleanup_fails
):
    repository, service, _, protector, _ = canonical
    manifest = repository.get_manifest()
    service.remove_local_profile(confirm_only_copy=True)
    fresh, scope = _fresh_values(repository, manifest)
    create = protector.load_or_create

    def published_then_failed(reference):
        create(reference)
        raise ProfileLockedError("injected publication failure")

    def failed_cleanup(reference):
        raise ProfileLockedError("injected cleanup failure")

    monkeypatch.setattr(protector, "load_or_create", published_then_failed)
    if cleanup_fails:
        monkeypatch.setattr(protector, "delete", failed_cleanup)
    with closing(repository._connect()) as connection:
        state = repository._bootstrap_state(connection, is_new=False)
    reason = "cleanup is incomplete" if cleanup_fails else "publication failure"
    with pytest.raises(ProfileLockedError, match=reason):
        repository.reinitialize_destroyed_profile(fresh, scope)
    assert protector.is_empty is not cleanup_fails
    with closing(repository._connect()) as connection:
        assert repository._bootstrap_state(connection, is_new=False) == state
    assert repository._keys is None
