"""Real installation locks and fail-closed durable control admission."""

from __future__ import annotations

import asyncio
import importlib
import os
import selectors
import sqlite3
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest

from Tests.Personal_Context.test_purge_journal import (
    binding,
    journal,
    protector,
    receipt,
)
from tldw_chatbook.Personal_Context.key_protector import (
    InMemoryProfileKeyProtector,
    ProfileLockedError,
)
from tldw_chatbook.Personal_Context.purge_models import PersonalContextOwner
from tldw_chatbook.Sync_Interop.sync_state_repository import SyncStateRepository


def lifecycle(store, *, timeout=1):
    module = importlib.import_module("tldw_chatbook.Personal_Context.lifecycle")
    return module.PersonalContextLifecycle(state_repository=store, timeout=timeout)


@pytest.fixture
def control(tmp_path):
    keys = InMemoryProfileKeyProtector()
    custody = protector(keys)
    value = journal(receipt(binding(tmp_path / "canonical.db")))
    store = SyncStateRepository(tmp_path / "sync.db", purge_receipt_protector=custody)
    store.list_sync_v2_profile_states()
    return store, custody, value, keys


def admit(control, *, complete=False):
    store, custody, value, _keys = control
    store.begin_personal_context_purge(
        value.receipt, sealed_journal=custody.seal(value, create=True)
    )
    if complete:
        value = journal(value.receipt, complete=True)
        store.complete_personal_context_purge_inventory(
            receipt=value.receipt, sealed_journal=custody.seal(value)
        )
    return value


def test_empty_durable_registry_admits_without_creating_profile(control):
    store, _custody, value, _keys = control
    guard = lifecycle(store)
    with guard.mutation(value.receipt.binding.owner):
        guard.assert_admissible(value.receipt.binding.owner, generation=1)
    assert not (store.db_path.parent / "canonical.db").exists()


def test_existing_only_registry_read_returns_real_empty_snapshot(control):
    store, _custody, value, _keys = control
    assert (
        store.list_personal_context_purge_journals(
            owner=value.receipt.binding.owner, existing_only=True
        )
        == ()
    )


@pytest.mark.parametrize("profile", ["profile-1", "new-profile", "stale-profile"])
def test_pending_journal_closes_path_first_admission(control, profile):
    store, _custody, value, _keys = control
    admit(control)
    owner = PersonalContextOwner(value.receipt.binding.owner.canonical_db_path, profile)
    with pytest.raises(ProfileLockedError):
        lifecycle(store).assert_admissible(owner, generation=999)


def test_terminal_journal_stays_closed_after_registry_restart(control):
    store, custody, value, _keys = control
    value = admit(control, complete=True)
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
                replace(target, deleted=True) for target in value.custody_targets
            ),
        )
        store.advance_personal_context_purge(
            receipt=value.receipt,
            expected_phase=previous,
            phase=phase,
            sealed_journal=custody.seal(value),
        )
    reopened = SyncStateRepository(store.db_path, purge_receipt_protector=custody)
    with pytest.raises(ProfileLockedError):
        lifecycle(reopened).assert_admissible(value.receipt.binding.owner)


def test_other_installation_journal_does_not_close_this_owner(control):
    store, _custody, _value, _keys = control
    admit(control)
    other = PersonalContextOwner(str(store.db_path.parent / "other.db"), "profile-1")
    lifecycle(store).assert_admissible(other)


@pytest.mark.parametrize(
    "damage",
    [
        "missing_file",
        "empty_file",
        "uninitialized",
        "legacy_version",
        "memory",
        "missing_custody",
        "missing_key",
        "bad_blob",
        "orphan_fence",
        "missing_fence",
        "future_schema",
    ],
)
def test_unavailable_or_inauthentic_registry_never_becomes_empty(control, damage):
    store, custody, value, keys = control
    if damage == "memory":
        store = SyncStateRepository(":memory:", purge_receipt_protector=custody)
    elif damage == "missing_custody":
        store = SyncStateRepository(store.db_path)
    elif damage == "missing_file":
        store.db_path.unlink()
    elif damage in {"empty_file", "uninitialized", "legacy_version"}:
        if damage == "empty_file":
            store.db_path.write_bytes(b"")
        elif damage == "uninitialized":
            store = SyncStateRepository(
                store.db_path.parent / "absent.db", purge_receipt_protector=custody
            )
        else:
            with sqlite3.connect(store.db_path) as conn:
                conn.execute("UPDATE schema_version SET version = 9")
        store = SyncStateRepository(store.db_path, purge_receipt_protector=custody)
    else:
        admit(control)
        if damage == "missing_key":
            keys.delete(custody.key_reference(value.receipt.binding))
        else:
            with sqlite3.connect(store.db_path) as conn:
                if damage == "bad_blob":
                    conn.execute(
                        "UPDATE personal_context_purge_journals SET sealed_journal = ?",
                        (b"bad",),
                    )
                elif damage == "orphan_fence":
                    conn.execute("DELETE FROM personal_context_purge_journals")
                elif damage == "missing_fence":
                    conn.execute("DELETE FROM personal_context_purge_owner_fences")
                else:
                    conn.execute("UPDATE schema_version SET version = 999")
    with pytest.raises(ProfileLockedError):
        lifecycle(store).assert_admissible(value.receipt.binding.owner)
    if damage in {"missing_file", "uninitialized"}:
        assert not store.db_path.exists()
    if damage == "empty_file":
        assert store.db_path.stat().st_size == 0


@pytest.mark.parametrize("generation", [True, -1, 1.5, "1"])
def test_invalid_captured_generation_cannot_admit(control, generation):
    store, _custody, value, _keys = control
    with pytest.raises(ProfileLockedError):
        lifecycle(store).assert_admissible(
            value.receipt.binding.owner, generation=generation
        )


def test_missing_owner_directory_is_not_provisioned_by_lock(control):
    store, _custody, _value, _keys = control
    path = store.db_path.parent / "missing" / "canonical.db"
    with (
        pytest.raises(ProfileLockedError),
        lifecycle(store).mutation(PersonalContextOwner(str(path), "profile-1")),
    ):
        pytest.fail("missing namespace admitted")
    assert not path.parent.exists()


def test_discovery_failure_is_bounded_and_locked(control, monkeypatch):
    store, _custody, value, _keys = control

    def broken(**_kwargs):
        raise OSError("sensitive-canary")

    monkeypatch.setattr(store, "list_personal_context_purge_journals", broken)
    with pytest.raises(ProfileLockedError) as failure:
        lifecycle(store).assert_admissible(value.receipt.binding.owner)
    assert "sensitive-canary" not in str(failure.value)


def test_cross_instance_reentry_reuses_exclusive_owner_guard(control):
    store, _custody, value, _keys = control
    first, second = lifecycle(store), lifecycle(store, timeout=0)
    with (
        first.mutation(value.receipt.binding.owner),
        second.mutation(value.receipt.binding.owner),
    ):
        second.assert_admissible(value.receipt.binding.owner)


def test_same_path_different_profiles_serialize_threads(control):
    store, _custody, value, _keys = control
    entered = threading.Event()
    attempting = threading.Event()
    first, second = lifecycle(store), lifecycle(store, timeout=2)
    owner = replace(value.receipt.binding.owner, profile_id="different")

    def competing():
        attempting.set()
        with second.mutation(owner):
            entered.set()

    with ThreadPoolExecutor(max_workers=1) as pool:
        with first.mutation(value.receipt.binding.owner):
            future = pool.submit(competing)
            assert attempting.wait(2)
            assert not entered.wait(0.1)
        future.result(timeout=3)
    assert entered.is_set()


def test_lock_timeout_never_enters_body_and_does_not_poison_next_acquisition(control):
    store, _custody, value, _keys = control
    first, second = lifecycle(store), lifecycle(store, timeout=0)

    def competing():
        with (
            pytest.raises(ProfileLockedError),
            second.mutation(value.receipt.binding.owner),
        ):
            pytest.fail("entered contended mutation")

    with (
        ThreadPoolExecutor(max_workers=1) as pool,
        first.mutation(value.receipt.binding.owner),
    ):
        pool.submit(competing).result(timeout=2)
    second.assert_admissible(value.receipt.binding.owner)


def test_body_exception_releases_lock_and_preserves_original_error(control):
    store, _custody, value, _keys = control
    guard = lifecycle(store)
    with (
        pytest.raises(ValueError, match="body failure"),
        guard.mutation(value.receipt.binding.owner),
    ):
        raise ValueError("body failure")
    guard.assert_admissible(value.receipt.binding.owner)


@pytest.mark.parametrize("timeout", [True, -1, float("inf"), float("nan"), "1", 61])
def test_invalid_lock_budget_fails_closed(control, timeout):
    store, _custody, _value, _keys = control
    with pytest.raises(ProfileLockedError):
        lifecycle(store, timeout=timeout)


def test_os_lock_failure_never_enters_mutation_and_retry_is_usable(
    control, monkeypatch
):
    module = importlib.import_module("tldw_chatbook.Personal_Context.lifecycle")
    store, _custody, value, _keys = control

    def unavailable(*_args):
        raise module.portalocker.exceptions.LockException("secret-canary")

    with monkeypatch.context() as fault:
        fault.setattr(module.portalocker, "lock", unavailable)
        with (
            pytest.raises(ProfileLockedError) as failure,
            lifecycle(store).mutation(value.receipt.binding.owner),
        ):
            pytest.fail("failed lock admitted")
        assert "secret-canary" not in str(failure.value)
    lifecycle(store).assert_admissible(value.receipt.binding.owner)


def test_unverified_lock_file_never_admits(control, monkeypatch):
    from contextlib import contextmanager

    from tldw_chatbook.Utils.private_paths import PrivatePathStatus

    module = importlib.import_module("tldw_chatbook.Personal_Context.lifecycle")
    store, _custody, value, _keys = control
    real_open = module.open_private_binary

    @contextmanager
    def unverified(path):
        with real_open(path) as opened:
            opened.result = replace(
                opened.result, status=PrivatePathStatus.UNVERIFIED_PLATFORM
            )
            yield opened

    monkeypatch.setattr(module, "open_private_binary", unverified)
    with (
        pytest.raises(ProfileLockedError),
        lifecycle(store).mutation(value.receipt.binding.owner),
    ):
        pytest.fail("unverified platform lock admitted")


def test_stale_worker_after_purge_admission_cannot_run_mutation_body(control):
    store, _custody, value, _keys = control
    ready, resume = threading.Event(), threading.Event()

    def stale_worker():
        ready.set()
        assert resume.wait(3)
        guard = lifecycle(store)
        with (
            pytest.raises(ProfileLockedError),
            guard.mutation(value.receipt.binding.owner),
        ):
            guard.assert_admissible(value.receipt.binding.owner, generation=1)
            pytest.fail("stale activation ran")

    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(stale_worker)
        try:
            assert ready.wait(2)
            with lifecycle(store).mutation(value.receipt.binding.owner):
                admit(control)
        finally:
            resume.set()
        future.result(timeout=3)


def test_registry_namespace_replacement_during_discovery_never_admits(
    control, monkeypatch
):
    store, _custody, value, _keys = control
    original = store.list_personal_context_purge_journals

    def replaced(**kwargs):
        result = original(**kwargs)
        store.db_path.rename(store.db_path.with_suffix(".old"))
        store.db_path.write_bytes(b"")
        store.db_path.chmod(0o600)
        return result

    monkeypatch.setattr(store, "list_personal_context_purge_journals", replaced)
    with pytest.raises(ProfileLockedError):
        lifecycle(store).assert_admissible(value.receipt.binding.owner)


@pytest.mark.asyncio
async def test_different_async_task_cannot_inherit_thread_reentrancy(control):
    store, _custody, value, _keys = control
    first, second = lifecycle(store), lifecycle(store, timeout=0)

    async def competing():
        with (
            pytest.raises(ProfileLockedError),
            second.mutation(value.receipt.binding.owner),
        ):
            pytest.fail("another task borrowed held guard")

    with first.mutation(value.receipt.binding.owner):
        await asyncio.create_task(competing())
        first.assert_admissible(value.receipt.binding.owner)


def test_persistent_os_lock_serializes_a_real_process(control):
    store, _custody, value, _keys = control
    code = """
import sys
from tldw_chatbook.Personal_Context.lifecycle import PersonalContextLifecycle
from tldw_chatbook.Personal_Context.purge_models import PersonalContextOwner
from tldw_chatbook.Sync_Interop.sync_state_repository import SyncStateRepository
guard = PersonalContextLifecycle(state_repository=SyncStateRepository(sys.argv[1]), timeout=5)
print('attempting', flush=True)
with guard.mutation(PersonalContextOwner(sys.argv[2], 'other-profile')):
    print('entered', flush=True)
"""
    child = None
    try:
        with lifecycle(store).mutation(value.receipt.binding.owner):
            child = subprocess.Popen(
                [
                    sys.executable,
                    "-c",
                    code,
                    str(store.db_path),
                    value.receipt.binding.owner.canonical_db_path,
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            with selectors.DefaultSelector() as selected:
                selected.register(child.stdout, selectors.EVENT_READ)
                assert selected.select(4)
                assert child.stdout.readline().strip() == "attempting"
                assert not selected.select(0.1)
        output, error = child.communicate(timeout=10)
        assert child.returncode == 0, error
        assert output.splitlines() == ["entered"]
    finally:
        if child is not None:
            if child.poll() is None:
                child.kill()
            child.communicate()
    locks = tuple(store.db_path.parent.glob(".personal-context-lifecycle-*.lock"))
    assert len(locks) == 1
    inode = locks[0].stat().st_ino
    lifecycle(store).assert_admissible(value.receipt.binding.owner)
    assert locks[0].stat().st_ino == inode


@pytest.mark.skipif(not hasattr(os, "fork"), reason="native fork is unavailable")
def test_fork_child_teardown_does_not_release_parent_lock(control):
    store, _custody, value, _keys = control
    code = """
import os, subprocess, sys
from tldw_chatbook.Personal_Context.lifecycle import PersonalContextLifecycle
from tldw_chatbook.Personal_Context.key_protector import ProfileLockedError
from tldw_chatbook.Personal_Context.purge_models import PersonalContextOwner
from tldw_chatbook.Sync_Interop.sync_state_repository import SyncStateRepository
guard = PersonalContextLifecycle(state_repository=SyncStateRepository(sys.argv[1]), timeout=0)
owner = PersonalContextOwner(sys.argv[2], 'profile-1')
competitor = '''
import sys
from tldw_chatbook.Personal_Context.lifecycle import PersonalContextLifecycle
from tldw_chatbook.Personal_Context.key_protector import ProfileLockedError
from tldw_chatbook.Personal_Context.purge_models import PersonalContextOwner
from tldw_chatbook.Sync_Interop.sync_state_repository import SyncStateRepository
guard = PersonalContextLifecycle(state_repository=SyncStateRepository(sys.argv[1]), timeout=0)
try:
    with guard.mutation(PersonalContextOwner(sys.argv[2], 'other')):
        print('entered')
except ProfileLockedError:
    print('blocked')
'''
context = guard.mutation(owner)
context.__enter__()
pid = os.fork()
if pid == 0:
    try:
        context.__exit__(None, None, None)
    finally:
        os._exit(0)
try:
    os.waitpid(pid, 0)
    result = subprocess.run([sys.executable, '-c', competitor, *sys.argv[1:]], capture_output=True, text=True, timeout=5)
    assert result.returncode == 0, result.stderr
    print('held:' + result.stdout.strip())
finally:
    context.__exit__(None, None, None)
result = subprocess.run([sys.executable, '-c', competitor, *sys.argv[1:]], capture_output=True, text=True, timeout=5)
assert result.returncode == 0, result.stderr
print('released:' + result.stdout.strip())
"""
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            code,
            str(store.db_path),
            value.receipt.binding.owner.canonical_db_path,
        ],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == ["held:blocked", "released:entered"]


def test_replaced_then_restored_registry_cannot_hide_committed_fence(
    control, monkeypatch
):
    store, custody, value, _keys = control
    admit(control)
    empty = SyncStateRepository(
        store.db_path.parent / "empty.db", purge_receipt_protector=custody
    )
    empty.list_sync_v2_profile_states()
    backup = store.db_path.with_suffix(".original")
    original = store.list_personal_context_purge_journals

    def substituted(**kwargs):
        store.db_path.rename(backup)
        empty.db_path.rename(store.db_path)
        try:
            return original(**kwargs)
        finally:
            store.db_path.rename(empty.db_path)
            backup.rename(store.db_path)

    inode = store.db_path.stat().st_ino
    with monkeypatch.context() as fault:
        fault.setattr(store, "list_personal_context_purge_journals", substituted)
        with pytest.raises(ProfileLockedError):
            lifecycle(store).assert_admissible(value.receipt.binding.owner)
    assert store.db_path.stat().st_ino == inode
    assert len(original(owner=value.receipt.binding.owner)) == 1
