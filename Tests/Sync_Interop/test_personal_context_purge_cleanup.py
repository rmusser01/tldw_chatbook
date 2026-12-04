"""Retained Sync copies are erased only with committed, complete owner proof."""

from __future__ import annotations

import json
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import replace

import pytest

from Tests.Personal_Context.test_purge_journal import journal
from Tests.Personal_Context.test_purge_lifecycle import lifecycle
from Tests.Sync_Interop.test_personal_context_purge_state import (
    control as _control,
)
from Tests.Sync_Interop.test_personal_context_purge_state import (
    insert_raw,
    raw_row,
)
from tldw_chatbook.Personal_Context.key_protector import ProfileLockedError
from tldw_chatbook.Personal_Context.purge_journal import PurgeJournalVerifier
from tldw_chatbook.Personal_Context.purge_models import (
    PersonalContextPurgeCustodyTarget,
)

TABLES = (
    "sync_v2_local_outbox",
    "sync_v2_remote_heads",
    "sync_v2_conflict_reviews",
    "sync_v2_source_projection_receipts",
    "personal_context_link_state",
)
control = _control


def commit(control, *, links=(), complete=True, custodian=None):
    store, custody, original, _keys = control
    guard = lifecycle(store)
    value = journal(original.receipt, complete=True)
    value = replace(
        value,
        custody_targets=value.custody_targets
        + tuple(
            PersonalContextPurgeCustodyTarget(
                owner_kind=kind, owner=link.owner, binding=link
            )
            for link in links
            for kind in ("link_integrity", "link_storage")
        ),
    )
    if custodian is not None:
        from tldw_chatbook.Personal_Context.link_key_custody import (
            link_key_custodian_id,
            link_key_reference,
        )

        value = replace(
            value,
            custody_targets=tuple(
                replace(
                    target,
                    custody_reference="",
                    key_reference=link_key_reference(
                        target.owner_kind,
                        **{
                            key: getattr(target.binding, key)
                            for key in (
                                "server_profile_id",
                                "dataset_id",
                                "device_id",
                                "profile_id",
                                "integrity_key_id",
                                "key_record_id",
                            )
                        },
                    ),
                    key_protector_id=link_key_custodian_id(custodian),
                )
                if target.binding is not None
                else target
                for target in value.custody_targets
            ),
        )
    with guard.mutation(value.receipt.binding.owner):
        store.begin_personal_context_purge(
            value.receipt, sealed_journal=custody.seal(original, create=True)
        )
        if complete:
            store.complete_personal_context_purge_inventory(
                receipt=value.receipt, sealed_journal=custody.seal(value)
            )
    verifier = PurgeJournalVerifier(lifecycle=guard, receipt_protector=custody)
    return guard, verifier, value


def cleanup(control, authority):
    store = control[0]
    guard, verifier, value = authority
    store.remove_personal_context_sync_content(
        receipt=value.receipt, lifecycle=guard, journal_verifier=verifier
    )


def seed(
    control,
    *,
    server="server-1",
    principal="principal-1",
    dataset="dataset-1",
    domain="personal_context.record",
    profile="profile-1",
    label="target",
    status="pending",
    device="device-1",
):
    store = control[0]
    with sqlite3.connect(store.db_path) as conn:
        for table in TABLES:
            row = raw_row(conn, table)
            row.update(
                {
                    key: value
                    for key, value in {
                        "server_profile_id": server,
                        "authenticated_principal_id": principal,
                        "dataset_id": dataset,
                        "domain": domain,
                        "profile_id": profile,
                        "source_scope_key": f"server:{server}:{principal}:{label}:sync_v2:outbox",
                        "client_envelope_id": label,
                        "source_conflict_key": label,
                        "source_entity_id": label,
                        "status": status,
                        "details": "{}",
                        "plan_id": label,
                        "state": "complete",
                        "device_id": device,
                        "authority_id": "authority-1",
                        "integrity_key_id": "integrity-1",
                        "key_record_id": "key-record-1",
                        "purge_generation": 1,
                    }.items()
                    if key in row
                    or key
                    in {c[1] for c in conn.execute(f"PRAGMA table_info({table})")}
                }
            )
            if table == "sync_v2_local_outbox":
                body = json.loads(row["envelope"])
                body["routing_metadata"]["profile_id"] = profile
                body.update(
                    domain=domain,
                    dataset_id=dataset,
                    device_id=device,
                    client_envelope_id=label,
                )
                row["envelope"] = json.dumps(body)
            if (
                table == "personal_context_link_state"
                and domain != "personal_context.record"
            ):
                continue
            if table == "personal_context_link_state":
                conn.execute(
                    "DELETE FROM personal_context_link_state WHERE server_profile_id=? AND authenticated_principal_id=?",
                    (server, principal),
                )
            insert_raw(conn, table, row)


def content(control):
    with sqlite3.connect(control[0].db_path) as conn:
        return {
            table: conn.execute(f"SELECT * FROM {table} ORDER BY rowid").fetchall()
            for table in TABLES
        }


@pytest.mark.parametrize("status", ["pending", "dispatched", "conflict", "retry"])
def test_all_retained_personal_context_states_removed_only_for_bound_profile(
    control, status
):
    seed(control, status=status)
    seed(control, domain="notes.note", label="notes")
    seed(control, domain="chat.message", label="chat")
    seed(control, server="other-server", label="other-server", profile="other-profile")
    seed(
        control,
        principal="other-account",
        label="other-account",
        profile="other-profile",
        device="other-device",
    )
    seed(
        control,
        dataset="other-dataset",
        server="other-dataset-server",
        label="other-dataset",
        profile="other-profile",
    )
    store = control[0]
    store.set_sync_v2_profile_state(
        server_profile_id="server-1",
        authenticated_principal_id="principal-1",
        workspace_scope=None,
        profile_mode="local_first_sync",
        device_id="device-1",
        dataset_id="dataset-1",
        dataset_cursors={"sync_v2": "cursor-unchanged"},
    )
    cursor_before = store.list_sync_v2_profile_states()
    authority = commit(control)
    sealed = store.get_personal_context_purge_journal(
        binding=authority[2].receipt.binding
    )
    cleanup(control, authority)
    cleanup(control, authority)
    with sqlite3.connect(store.db_path) as conn:
        for table in TABLES[:-1]:
            assert conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone() == (5,)
            assert conn.execute(
                f"SELECT COUNT(*) FROM {table} WHERE domain GLOB 'personal_context.*' AND server_profile_id='server-1' AND authenticated_principal_id='principal-1' AND dataset_id='dataset-1'"
            ).fetchone() == (0,)
        assert conn.execute(
            "SELECT COUNT(*) FROM personal_context_link_state"
        ).fetchone() == (3,)
        assert conn.execute(
            "SELECT purge_generation FROM personal_context_purge_owner_fences"
        ).fetchall() == [(9,)]
    assert store.list_sync_v2_profile_states() == cursor_before
    assert (
        store.get_personal_context_purge_journal(binding=authority[2].receipt.binding)
        == sealed
    )


@pytest.mark.parametrize(
    "proof", ["uncommitted", "incomplete", "wrong_receipt", "tampered", "missing_key"]
)
def test_invalid_proof_cannot_erase_retained_sync(control, proof):
    seed(control)
    before = content(control)
    store, custody, value, keys = control
    if proof == "uncommitted":
        guard = lifecycle(store)
        authority = (
            guard,
            PurgeJournalVerifier(lifecycle=guard, receipt_protector=custody),
            value,
        )
    else:
        authority = commit(control, complete=proof != "incomplete")
    if proof == "wrong_receipt":
        authority = (
            *authority[:2],
            replace(
                authority[2], receipt=replace(value.receipt, envelope_id="different")
            ),
        )
    if proof == "tampered":
        with sqlite3.connect(store.db_path) as conn:
            conn.execute(
                "UPDATE personal_context_purge_journals SET sealed_journal=X'00'"
            )
    if proof == "missing_key":
        keys.delete(custody.key_reference(value.receipt.binding))
    with pytest.raises(ProfileLockedError):
        cleanup(control, authority)
    assert content(control) == before


@pytest.mark.parametrize(
    "ambiguity", ["legacy_head", "shared_outbox", "shared_link", "malformed_outbox"]
)
def test_ambiguous_or_shared_scope_cannot_delete_any_owner(control, ambiguity):
    seed(control)
    store = control[0]
    with sqlite3.connect(store.db_path) as conn:
        if ambiguity == "legacy_head":
            conn.execute("UPDATE sync_v2_remote_heads SET server_profile_id=NULL")
        elif ambiguity == "shared_link":
            row = raw_row(conn, "personal_context_link_state")
            row.update(
                authenticated_principal_id="other-account",
                profile_id="other-profile",
                device_id="device-1",
            )
            insert_raw(conn, "personal_context_link_state", row)
        else:
            row = raw_row(conn, "sync_v2_local_outbox")
            row["client_envelope_id"] = "shared"
            body = json.loads(row["envelope"])
            body["routing_metadata"]["profile_id"] = "other-profile"
            row["envelope"] = (
                "broken" if ambiguity == "malformed_outbox" else json.dumps(body)
            )
            insert_raw(conn, "sync_v2_local_outbox", row)
    before = content(control)
    authority = commit(control)
    with pytest.raises(ProfileLockedError):
        cleanup(control, authority)
    assert content(control) == before


def test_two_retained_bindings_survive_link_sweep_as_cleanup_inventory(control):
    original = control[2].receipt.binding
    retained = replace(
        original, server_profile_id="retained-server", dataset_id="retained-dataset"
    )
    seed(control)
    seed(
        control,
        server=retained.server_profile_id,
        dataset=retained.dataset_id,
        label="retained",
    )
    authority = commit(control, links=(retained,))
    cleanup(control, authority)
    assert all(not rows for rows in content(control).values())
    reopened = PurgeJournalVerifier(
        lifecycle=lifecycle(control[0]), receipt_protector=control[1]
    ).require_committed(authority[2].receipt, allowed_phases=("received",))
    assert {
        target.binding for target in reopened.custody_targets if target.binding
    } == {original, retained}


@pytest.mark.parametrize("failure", ["synchronous", "delete", "commit"])
def test_failed_destructive_transaction_keeps_all_sync_rows(
    control, monkeypatch, failure
):
    seed(control)
    authority = commit(control)
    before = content(control)
    original_get = control[0]._get_connection
    checked_full = []

    def connection():
        conn = original_get()

        def trace(sql):
            if sql == "BEGIN IMMEDIATE":
                checked_full.append(conn.execute("PRAGMA synchronous").fetchone()[0])

        def authorize(action, first, second, *_rest):
            if (
                (
                    failure == "synchronous"
                    and action == sqlite3.SQLITE_PRAGMA
                    and first == "synchronous"
                    and second is not None
                )
                or (
                    failure == "delete"
                    and action == sqlite3.SQLITE_DELETE
                    and first == "personal_context_link_state"
                )
                or (
                    failure == "commit"
                    and action == sqlite3.SQLITE_TRANSACTION
                    and first == "COMMIT"
                )
            ):
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK

        conn.set_trace_callback(trace)
        conn.set_authorizer(authorize)
        return conn

    monkeypatch.setattr(control[0], "_get_connection", connection)
    with pytest.raises((ProfileLockedError, sqlite3.Error)):
        cleanup(control, authority)
    assert content(control) == before
    if failure != "synchronous":
        assert checked_full == [2]


@pytest.mark.parametrize("changed", ["journal", "scope"])
def test_destination_rechecks_proof_after_snapshot_before_begin(
    control, monkeypatch, changed
):
    seed(control)
    authority = commit(control)
    before = content(control)
    original = control[0]._purge_control_transaction

    @contextmanager
    def raced():
        with sqlite3.connect(control[0].db_path) as conn:
            if changed == "journal":
                conn.execute(
                    "UPDATE personal_context_purge_journals SET applied_at='changed'"
                )
            else:
                conn.execute("DELETE FROM personal_context_purge_bound_scopes")
        with original() as conn:
            yield conn

    monkeypatch.setattr(control[0], "_purge_control_transaction", raced)
    with pytest.raises(ProfileLockedError):
        cleanup(control, authority)
    assert content(control) == before


def test_held_dispatcher_cannot_commit_after_purge(tmp_path, monkeypatch):
    from Tests.Personal_Context.test_purge_journal import binding, receipt
    from Tests.Sync_Interop.test_personal_context_dispatcher import (
        SCOPE,
        STORAGE_KEY,
        _dependencies,
        _dispatcher,
    )

    outbox, store, adapter, service = _dependencies(tmp_path)
    custody = store._purge_receipt_protector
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
    case = store, custody, journal(receipt(link)), None
    dispatcher = _dispatcher(outbox, store, adapter)
    pending = len(outbox.list_pending())
    paused, release = threading.Event(), threading.Event()
    original = outbox.repository._operation

    @contextmanager
    def held():
        paused.set()
        if not release.wait(30):
            raise RuntimeError("staging test release timed out")
        with original():
            yield

    monkeypatch.setattr(outbox.repository, "_operation", held)
    with ThreadPoolExecutor(max_workers=1) as pool:
        worker = pool.submit(
            dispatcher.dispatch_pending,
            device_id="device-1",
            storage_key=STORAGE_KEY,
            **SCOPE,
        )
        try:
            assert paused.wait(30)
            authority = commit(case)
            cleanup(case, authority)
        finally:
            release.set()
        with pytest.raises(ProfileLockedError):
            worker.result(timeout=30)
    assert store.list_pending_sync_v2_outbox_envelopes(**SCOPE) == []
    with sqlite3.connect(outbox.repository.db_path) as connection:
        assert (
            connection.execute(
                "SELECT count(*) FROM encrypted_outbox WHERE status='pending'"
            ).fetchone()[0]
            == pending
        )


@pytest.mark.parametrize("operation", ["sync", "storage", "integrity"])
def test_unlisted_old_device_storage_cannot_be_lost_during_sweep(control, operation):
    from Tests.Personal_Context.test_purge_link_key_cleanup import destroy, key_binding
    from Tests.Sync_Interop.test_personal_context_purge_state import enqueue, envelope
    from tldw_chatbook.Personal_Context.link_key_custody import (
        InMemoryPersonalContextLinkKeyCustodian,
    )
    from tldw_chatbook.Sync_Interop.personal_context_adapter import (
        PersonalContextSyncAdapter,
    )

    seed(control)
    old = replace(control[2].receipt.binding, device_id="old-device-2")
    keys = InMemoryPersonalContextLinkKeyCustodian()
    current_binding = key_binding(control[2].receipt.binding)
    keys.stage(**current_binding, integrity_key=b"i" * 32)
    current_key = keys.load_or_create_storage_key(**current_binding)
    old_key = keys.load_or_create_storage_key(**key_binding(old))
    source = envelope(client="old-device-copy").model_copy(
        update={"device_id": old.device_id}
    )
    stored = PersonalContextSyncAdapter.protect_for_storage(source, storage_key=old_key)
    enqueue(control[0], stored)
    before = content(control)
    authority = commit(control, custodian=keys)
    with pytest.raises(ProfileLockedError):
        if operation == "sync":
            cleanup(control, authority)
        else:
            target = next(
                t
                for t in authority[2].custody_targets
                if t.owner_kind == "link_" + operation
            )
            destroy(authority, keys, target)
    assert content(control) == before
    assert keys.load(**current_binding) == b"i" * 32
    assert keys.load_storage_key(**current_binding) == current_key
    assert PersonalContextSyncAdapter.restore_from_storage(
        stored, storage_key=keys.load_storage_key(**key_binding(old))
    ).payload == {"profile_id": "profile-1", "purge_generation": 1}


def test_explicit_old_device_inventory_covers_both_storage_names(control):
    from Tests.Sync_Interop.test_personal_context_purge_state import enqueue, envelope

    seed(control)
    old = replace(control[2].receipt.binding, device_id="old-device-2")
    enqueue(
        control[0],
        envelope(client="old-device-copy").model_copy(
            update={"device_id": old.device_id}
        ),
    )
    authority = commit(control, links=(old,))
    cleanup(control, authority)
    assert all(not rows for rows in content(control).values())


@pytest.mark.parametrize("artifact", ["head", "review", "projection"])
@pytest.mark.parametrize("operation", ["sync", "storage"])
def test_unrelated_manifest_provenance_survives_missing_link_and_outbox(
    control, artifact, operation
):
    from Tests.Personal_Context.test_purge_link_key_cleanup import destroy, key_binding
    from tldw_chatbook.Personal_Context.link_key_custody import (
        InMemoryPersonalContextLinkKeyCustodian,
    )

    seed(control)
    store = control[0]
    scope = {
        "server_profile_id": "server-1",
        "authenticated_principal_id": "principal-1",
        "workspace_scope": "old-workspace",
        "dataset_id": "dataset-1",
        "domain": "personal_context.manifest",
    }
    if artifact == "head":
        store.record_sync_v2_remote_head(
            **scope,
            object_id="unrelated-profile",
            server_cursor=8,
            object_revision=1,
            payload_hash="other-head",
        )
    elif artifact == "review":
        store.record_sync_v2_conflict_review(
            **scope,
            item_label="other manifest",
            cause="review",
            local_summary="local",
            remote_summary="remote",
            source_conflict_key="old-conflict",
            conflict_kind="push_conflict",
            recovery_options={},
            details={
                "object_id": "unrelated-profile",
                "profile_id": "unrelated-profile",
            },
        )
    else:
        with sqlite3.connect(store.db_path) as conn:
            row = raw_row(conn, "sync_v2_source_projection_receipts")
            row.update(
                domain="personal_context.manifest",
                source_entity_id="unrelated-profile",
                client_envelope_id="target",
            )
            insert_raw(conn, "sync_v2_source_projection_receipts", row)
    before = content(control)
    keys = InMemoryPersonalContextLinkKeyCustodian()
    binding = key_binding(control[2].receipt.binding)
    storage = keys.load_or_create_storage_key(**binding)
    authority = commit(control, custodian=keys)
    with pytest.raises(ProfileLockedError):
        if operation == "sync":
            cleanup(control, authority)
        else:
            target = next(
                t
                for t in authority[2].custody_targets
                if t.owner_kind == "link_storage"
            )
            destroy(authority, keys, target)
    assert content(control) == before
    assert keys.load_storage_key(**binding) == storage


def test_target_manifest_head_and_review_remain_cleanable(control):
    seed(control)
    scope = {
        "server_profile_id": "server-1",
        "authenticated_principal_id": "principal-1",
        "workspace_scope": "old-workspace",
        "dataset_id": "dataset-1",
        "domain": "personal_context.manifest",
    }
    control[0].record_sync_v2_remote_head(
        **scope,
        object_id="profile-1",
        server_cursor=8,
        object_revision=1,
        payload_hash="target-head",
    )
    control[0].record_sync_v2_conflict_review(
        **scope,
        item_label="target manifest",
        cause="review",
        local_summary="local",
        remote_summary="remote",
        source_conflict_key="old-conflict",
        conflict_kind="push_conflict",
        recovery_options={},
        details={"object_id": "profile-1"},
    )
    authority = commit(control)
    cleanup(control, authority)
    assert all(not rows for rows in content(control).values())


@pytest.mark.parametrize("device", [None, "", False, ["device-1"]])
def test_missing_or_untyped_device_custody_never_authorizes_cleanup(control, device):
    seed(control)
    with sqlite3.connect(control[0].db_path) as conn:
        raw = conn.execute("SELECT envelope FROM sync_v2_local_outbox").fetchone()[0]
        body = json.loads(raw)
        body["device_id"] = device
        conn.execute("UPDATE sync_v2_local_outbox SET envelope=?", (json.dumps(body),))
    authority = commit(control)
    before = content(control)
    with pytest.raises(ProfileLockedError):
        cleanup(control, authority)
    assert content(control) == before


@pytest.mark.parametrize(
    "details",
    [
        "{}",
        "[]",
        "broken",
        '{"routing_metadata":{"profile_id":"other-profile"}}',
        '{"profile_id":"other-profile"}',
        '{"entity_id":"other-profile"}',
    ],
)
def test_missing_or_contradicting_review_owner_stays_fenced(control, details):
    seed(control)
    with sqlite3.connect(control[0].db_path) as conn:
        conn.execute(
            "UPDATE sync_v2_conflict_reviews SET domain='personal_context.manifest', details=?",
            (details,),
        )
    authority = commit(control)
    before = content(control)
    with pytest.raises(ProfileLockedError):
        cleanup(control, authority)
    assert content(control) == before
