"""Cached staging owners must retain authenticated installation admission."""

from __future__ import annotations

import sqlite3
import subprocess  # nosec B404
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
from types import SimpleNamespace

import pytest

from Tests.Personal_Context.test_purge_journal import binding, journal, receipt
from Tests.Personal_Context.test_purge_lifecycle import lifecycle
from Tests.Sync_Interop.test_personal_context_dispatcher import (
    SCOPE,
    STORAGE_KEY,
    _dependencies,
    _dispatcher,
)
from Tests.Sync_Interop.test_personal_context_purge_cleanup import commit
from tldw_chatbook.Personal_Context.key_protector import ProfileLockedError
from tldw_chatbook.Sync_Interop.personal_context_adapter import (
    PersonalContextSyncAdapter,
)
from tldw_chatbook.Sync_Interop.sync_state_repository import SyncStateRepository


def dispatch(dispatcher, *, first_link=False, **changes):
    arguments = {**SCOPE, "device_id": "device-1", "storage_key": STORAGE_KEY}
    arguments.update(changes)
    if first_link:
        state = dispatcher.state_repository.get_personal_context_link_state(
            server_profile_id=SCOPE["server_profile_id"],
            authenticated_principal_id=SCOPE["authenticated_principal_id"],
        )
        arguments.update(
            {
                key: state[key]
                for key in (
                    "profile_id",
                    "integrity_key_id",
                    "key_record_id",
                    "purge_generation",
                    "bootstrap_cursor",
                )
            }
        )
        return dispatcher.dispatch_first_link_reconciliation(**arguments)
    return dispatcher.dispatch_pending(**arguments)


@pytest.mark.parametrize("destination", ["other_file", "memory"])
def test_staging_refuses_a_destination_outside_the_fixed_registry(
    tmp_path, destination
):
    outbox, state, adapter, _service = _dependencies(tmp_path)
    other = SyncStateRepository(
        ":memory:" if destination == "memory" else tmp_path / "other-sync.db"
    )
    other.list_sync_v2_profile_states()
    with closing(sqlite3.connect(state.db_path)) as source:
        source.backup(other._get_connection())
    pending = outbox.list_pending()
    try:
        with pytest.raises(ProfileLockedError):
            dispatch(_dispatcher(outbox, other, adapter))
        assert outbox.list_pending() == pending
        assert other.list_pending_sync_v2_outbox_envelopes(**SCOPE) == []
    finally:
        other.close()


@pytest.mark.parametrize("refresh_adapter", [False, True])
def test_cached_dispatcher_does_not_adopt_its_repository_successor(
    tmp_path, refresh_adapter
):
    outbox, state, adapter, service = _dependencies(tmp_path)
    dispatcher = _dispatcher(outbox, state, adapter)
    old_profile = service.get_manifest().profile_id
    service.remove_local_profile(confirm_only_copy=True)
    replacement = service.start_fresh_profile()
    assert replacement.profile_id != old_profile
    if refresh_adapter:
        dispatcher.adapter = service.build_personal_context_sync_adapter("pc-key-1")
        with sqlite3.connect(state.db_path) as connection:
            connection.execute(
                "UPDATE personal_context_link_state SET profile_id=?, purge_generation=0",
                (replacement.profile_id,),
            )
    pending = outbox.list_pending()
    with pytest.raises(ProfileLockedError):
        dispatch(dispatcher)
    assert outbox.list_pending() == pending
    assert state.list_pending_sync_v2_outbox_envelopes(**SCOPE) == []


@pytest.mark.parametrize("entry", ["construct", "cached"])
@pytest.mark.parametrize("damage", ["missing", "pending", "terminal", "corrupt"])
def test_dispatcher_rejects_unavailable_path_first_registry(tmp_path, entry, damage):
    outbox, state, adapter, service = _dependencies(tmp_path)
    dispatcher = _dispatcher(outbox, state, adapter)
    if damage == "missing":
        state.close()
        state.db_path.unlink()
    else:
        link = replace(
            binding(
                outbox.repository.db_path,
                profile=service.get_manifest().profile_id,
                server=SCOPE["server_profile_id"],
            ),
            authenticated_principal_id=SCOPE["authenticated_principal_id"],
            integrity_key_id="pc-key-1",
            linked_generation=0,
        )
        custody = state._purge_receipt_protector
        guard, _verifier, value = commit((state, custody, journal(receipt(link)), None))
        if damage == "corrupt":
            with sqlite3.connect(state.db_path) as connection:
                connection.execute(
                    "UPDATE personal_context_purge_journals SET sealed_journal=?",
                    (b"broken",),
                )
        elif damage == "terminal":
            with guard.mutation(link.owner):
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
                            replace(target, deleted=True)
                            for target in value.custody_targets
                        ),
                    )
                    state.advance_personal_context_purge(
                        receipt=value.receipt,
                        expected_phase=previous,
                        phase=phase,
                        sealed_journal=custody.seal(value),
                    )
    with pytest.raises(ProfileLockedError):
        if entry == "construct":
            _dispatcher(outbox, state, adapter)
        else:
            dispatch(dispatcher)
    if damage == "missing":
        assert not state.db_path.exists()


def test_retargeted_outbox_cannot_borrow_the_original_owners_admission(tmp_path):
    outbox, state, adapter, _service = _dependencies(tmp_path)
    dispatcher = _dispatcher(outbox, state, adapter)
    other, _other_state, _other_adapter, _other_service = _dependencies(
        tmp_path / "other"
    )
    pending = other.list_pending()
    outbox.repository = other.repository
    with pytest.raises(ProfileLockedError):
        dispatch(dispatcher)
    assert other.list_pending() == pending
    assert state.list_pending_sync_v2_outbox_envelopes(**SCOPE) == []


@pytest.mark.parametrize("first_link", [False, True])
def test_cached_dispatcher_refuses_an_unowned_forwarding_outbox(tmp_path, first_link):
    outbox, state, adapter, _service = _dependencies(tmp_path)
    dispatcher = _dispatcher(outbox, state, adapter)
    if first_link:
        with sqlite3.connect(state.db_path) as connection:
            connection.execute(
                "UPDATE personal_context_link_state SET state='reconciling'"
            )
    pending = outbox.list_pending()
    dispatcher.profile_outbox = SimpleNamespace(
        repository=outbox.repository,
        **{
            name: getattr(outbox, name)
            for name in (
                "list_dispatchable",
                "list_pending",
                "read_body",
                "quarantine",
                "acknowledge",
            )
        },
    )
    with pytest.raises(ProfileLockedError):
        dispatch(dispatcher, first_link=first_link)
    assert outbox.list_pending() == pending
    assert state.list_pending_sync_v2_outbox_envelopes(**SCOPE) == []


@pytest.mark.parametrize("invalid", ["outbox", "repository", "destination", "adapter"])
def test_unowned_collaborators_cannot_construct_staging_authority(tmp_path, invalid):
    outbox, state, adapter, _service = _dependencies(tmp_path)
    if invalid == "repository":
        outbox.repository = object()
    with pytest.raises(ProfileLockedError):
        _dispatcher(
            object() if invalid == "outbox" else outbox,
            object() if invalid == "destination" else state,
            object() if invalid == "adapter" else adapter,
        )


@pytest.mark.parametrize("first_link", [False, True])
@pytest.mark.parametrize(
    "changed", ["profile", "generation", "adapter_key", "adapter_id"]
)
def test_staging_reauthenticates_canonical_binding_before_cached_key_use(
    tmp_path, first_link, changed
):
    outbox, state, adapter, _service = _dependencies(tmp_path)
    dispatcher = _dispatcher(outbox, state, adapter)
    with sqlite3.connect(state.db_path) as connection:
        if first_link:
            connection.execute(
                "UPDATE personal_context_link_state SET state='reconciling'"
            )
        if changed == "profile":
            connection.execute(
                "UPDATE personal_context_link_state SET profile_id='other-profile'"
            )
        elif changed == "generation":
            connection.execute(
                "UPDATE personal_context_link_state SET purge_generation=7"
            )
    if changed.startswith("adapter"):
        dispatcher.adapter = PersonalContextSyncAdapter(
            integrity_key=b"x" * 32 if changed == "adapter_key" else adapter._key,
            integrity_key_id="other-key" if changed == "adapter_id" else "pc-key-1",
        )
    pending = outbox.list_pending()
    with pytest.raises(ProfileLockedError):
        dispatch(dispatcher, first_link=first_link)
    assert outbox.list_pending() == pending
    assert state.list_pending_sync_v2_outbox_envelopes(**SCOPE) == []


@pytest.mark.parametrize("boundary", ["read_body", "protect", "destination", "receipt"])
def test_purge_cannot_enter_an_admitted_cross_database_staging_batch(
    tmp_path, monkeypatch, boundary
):
    outbox, state, adapter, _service = _dependencies(tmp_path)
    dispatcher = _dispatcher(outbox, state, adapter)
    owner = outbox.repository._owner
    paused, release = threading.Event(), threading.Event()
    target, name = {
        "read_body": (outbox, "read_body"),
        "protect": (adapter, "protect_for_storage"),
        "destination": (dispatcher, "_after_destination_enqueue"),
        "receipt": (outbox, "acknowledge"),
    }[boundary]
    original = getattr(target, name)

    def held(*args, **kwargs):
        result = original(*args, **kwargs)
        paused.set()
        if not release.wait(30):
            raise RuntimeError("staging test release timed out")
        return result

    monkeypatch.setattr(target, name, held)
    with ThreadPoolExecutor(max_workers=1) as pool:
        worker = pool.submit(dispatch, dispatcher, limit=1)
        try:
            assert paused.wait(30)
            with (
                pytest.raises(ProfileLockedError),
                lifecycle(state, timeout=0).mutation(owner),
            ):
                pytest.fail("purge entered an admitted staging batch")
        finally:
            release.set()
        assert worker.result(timeout=30) == {"dispatched": 1, "quarantined": 0}
    with lifecycle(state, timeout=0).mutation(owner):
        assert len(state.list_pending_sync_v2_outbox_envelopes(**SCOPE)) == 1


def test_staging_guard_serializes_an_independent_native_process(tmp_path, monkeypatch):
    outbox, state, adapter, _service = _dependencies(tmp_path)
    dispatcher = _dispatcher(outbox, state, adapter)
    paused, release = threading.Event(), threading.Event()
    original = outbox.read_body

    def held(outbox_id):
        result = original(outbox_id)
        paused.set()
        if not release.wait(30):
            raise RuntimeError("staging test release timed out")
        return result

    monkeypatch.setattr(outbox, "read_body", held)
    code = """
import sys
from tldw_chatbook.Personal_Context.lifecycle import PersonalContextLifecycle
from tldw_chatbook.Personal_Context.key_protector import ProfileLockedError
from tldw_chatbook.Personal_Context.purge_models import PersonalContextOwner
from tldw_chatbook.Sync_Interop.sync_state_repository import SyncStateRepository
guard = PersonalContextLifecycle(state_repository=SyncStateRepository(sys.argv[1]), timeout=0)
try:
    with guard.mutation(PersonalContextOwner(sys.argv[2], 'another-profile')):
        print('entered')
except ProfileLockedError:
    print('blocked')
"""
    with ThreadPoolExecutor(max_workers=1) as pool:
        worker = pool.submit(dispatch, dispatcher, limit=1)
        try:
            assert paused.wait(30)
            # Fixed local lock probe; no shell or user-controlled command.
            child = subprocess.run(  # nosec B603
                [
                    sys.executable,
                    "-c",
                    code,
                    str(state.db_path),
                    str(outbox.repository.db_path),
                ],
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
            assert child.returncode == 0, child.stderr
            assert child.stdout.splitlines() == ["blocked"]
        finally:
            release.set()
        worker.result(timeout=30)


def test_staging_exception_releases_admission_for_another_instance(
    tmp_path, monkeypatch
):
    outbox, state, adapter, _service = _dependencies(tmp_path)
    dispatcher = _dispatcher(outbox, state, adapter)

    def failed(*_args, **_kwargs):
        raise RuntimeError("injected staging failure")

    monkeypatch.setattr(adapter, "protect_for_storage", failed)
    with pytest.raises(RuntimeError, match="injected staging failure"):
        dispatch(dispatcher)

    def competing():
        with lifecycle(state, timeout=0).mutation(outbox.repository._owner):
            return state.list_pending_sync_v2_outbox_envelopes(**SCOPE)

    with ThreadPoolExecutor(max_workers=1) as pool:
        assert pool.submit(competing).result(timeout=15) == []
    assert outbox.list_pending()
