"""Real SQLite control commits, restart discovery and baseline-writer fences."""

from __future__ import annotations

import json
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
from tldw_chatbook.Personal_Context.purge_models import (
    PersonalContextOwner,
    PersonalContextPurgeCustodyTarget,
)
from tldw_chatbook.Sync_Interop.envelope_builder import SyncEnvelopeBuilder
from tldw_chatbook.Sync_Interop.sync_state_repository import (
    SYNC_STATE_SCHEMA_VERSION,
    SyncStateRepository,
)


@pytest.fixture
def control(tmp_path):
    keys = InMemoryProfileKeyProtector()
    custody = protector(keys)
    value = journal(receipt(binding(tmp_path / "canonical.db")))
    store = SyncStateRepository(tmp_path / "sync.db", purge_receipt_protector=custody)
    store.list_sync_v2_profile_states()
    return store, custody, value, keys


def admit(control):
    store, custody, value, _keys = control
    sealed = custody.seal(value, create=True)
    store.begin_personal_context_purge(value.receipt, sealed_journal=sealed)
    return sealed


def complete(control):
    store, custody, value, _keys = control
    admit(control)
    value = journal(value.receipt, complete=True)
    store.complete_personal_context_purge_inventory(
        receipt=value.receipt, sealed_journal=custody.seal(value)
    )
    return value


def envelope(
    *,
    profile="profile-1",
    dataset="dataset-1",
    client="stale-1",
    domain="personal_context.record",
):
    return SyncEnvelopeBuilder.build_personal_context_whole_object(
        client_envelope_id=client,
        dataset_id=dataset,
        domain=domain,
        object_id="record-1",
        parent_id=None,
        operation="upsert",
        device_id="device-1",
        payload={"profile_id": profile, "purge_generation": 1},
        payload_hash="hmac-sha256-v1:" + "a" * 64,
        payload_size_bytes=48,
        integrity_key_id="integrity-1",
        profile_id=profile,
        purge_generation=1,
        base_version=None,
        entity_version="version-1",
        object_revision=1,
    )


def enqueue(
    store, value, *, server="server-1", principal="principal-1", workspace="workspace-1"
):
    return store.enqueue_sync_v2_outbox_envelope(
        server_profile_id=server,
        authenticated_principal_id=principal,
        workspace_scope=workspace,
        dataset_id=value.dataset_id,
        envelope=value,
    )


def test_exact_journal_and_owner_fence_survive_restart(control):
    store, custody, value, _keys = control
    sealed = admit(control)
    reopened = SyncStateRepository(store.db_path, purge_receipt_protector=custody)
    records = reopened.list_personal_context_purge_journals(
        owner=value.receipt.binding.owner
    )
    assert len(records) == 1
    assert records[0].binding == value.receipt.binding
    assert custody.open(records[0].sealed_journal, binding=records[0].binding) == value
    assert (
        reopened.get_personal_context_purge_journal(binding=value.receipt.binding)
        == sealed
    )
    with sqlite3.connect(store.db_path) as conn:
        assert conn.execute(
            "SELECT purge_generation FROM personal_context_purge_owner_fences"
        ).fetchall() == [(9,)]
        assert conn.execute("SELECT MAX(version) FROM schema_version").fetchone() == (
            11,
        )
        assert conn.execute(
            "SELECT version FROM schema_version ORDER BY version"
        ).fetchall() == [(11,)]


def test_duplicate_admission_preserves_original_time_and_sealed_bytes(control):
    store, custody, value, _keys = control
    original = admit(control)
    repeated = replace(value, applied_at="2026-09-26T13:00:00+00:00")
    store.begin_personal_context_purge(
        value.receipt, sealed_journal=custody.seal(repeated)
    )
    assert (
        store.get_personal_context_purge_journal(binding=value.receipt.binding)
        == original
    )


def test_mismatched_decision_cannot_close_or_advance_owner(control):
    store, custody, value, _keys = control
    wrong = replace(value, receipt=replace(value.receipt, envelope_id="other"))
    with pytest.raises(ProfileLockedError):
        store.begin_personal_context_purge(
            value.receipt, sealed_journal=custody.seal(wrong, create=True)
        )
    assert (
        store.list_personal_context_purge_journals(owner=value.receipt.binding.owner)
        == ()
    )


def test_memory_or_missing_custody_cannot_be_privacy_registry(control):
    store, custody, value, _keys = control
    sealed = custody.seal(value, create=True)
    memory = SyncStateRepository(":memory:", purge_receipt_protector=custody)
    with pytest.raises(ProfileLockedError):
        memory.begin_personal_context_purge(value.receipt, sealed_journal=sealed)
    unconfigured = SyncStateRepository(store.db_path)
    with pytest.raises(ProfileLockedError):
        unconfigured.begin_personal_context_purge(value.receipt, sealed_journal=sealed)


@pytest.mark.parametrize("failure", ["setting", "commit"])
def test_control_failure_rolls_back_both_journal_and_fence(
    control, monkeypatch, failure
):
    store, custody, value, _keys = control
    original_get = store._get_connection

    def failing_connection():
        conn = original_get()

        def authorize(action, first, second, *_rest):
            if (
                failure == "setting"
                and action == sqlite3.SQLITE_PRAGMA
                and first == "synchronous"
                and second is not None
            ):
                return sqlite3.SQLITE_DENY
            if (
                failure == "commit"
                and action == sqlite3.SQLITE_TRANSACTION
                and first == "COMMIT"
            ):
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK

        conn.set_authorizer(authorize)
        return conn

    monkeypatch.setattr(store, "_get_connection", failing_connection)
    with pytest.raises((ProfileLockedError, sqlite3.DatabaseError)):
        store.begin_personal_context_purge(
            value.receipt, sealed_journal=custody.seal(value, create=True)
        )
    with sqlite3.connect(store.db_path) as conn:
        assert conn.execute(
            "SELECT COUNT(*) FROM personal_context_purge_journals"
        ).fetchone() == (0,)
        assert conn.execute(
            "SELECT COUNT(*) FROM personal_context_purge_owner_fences"
        ).fetchone() == (0,)


def test_every_control_begin_checks_full_and_custody_io_stays_outside_sql(
    control, monkeypatch
):
    store, custody, value, keys = control
    connections = []
    full_at_begin = []
    original_get = store._get_connection
    original_load = keys.load

    def connection():
        conn = original_get()
        connections.append(conn)

        def trace(sql):
            if sql == "BEGIN IMMEDIATE":
                full_at_begin.append(conn.execute("PRAGMA synchronous").fetchone()[0])

        conn.set_trace_callback(trace)
        return conn

    def load(ref):
        for conn in connections:
            try:
                assert not conn.in_transaction
            except sqlite3.ProgrammingError:
                pass
        return original_load(ref)

    monkeypatch.setattr(store, "_get_connection", connection)
    monkeypatch.setattr(keys, "load", load)
    value = complete(control)
    changed = replace(value, attention_code="custody_pending")
    store.advance_personal_context_purge(
        receipt=value.receipt,
        expected_phase="received",
        phase="received",
        sealed_journal=custody.seal(changed),
    )
    assert full_at_begin == [2, 2, 2]


def test_inventory_and_phase_cas_are_monotonic_and_exact(control):
    store, custody, _value, _keys = control
    value = complete(control)
    confirmed = replace(value.custody_targets[0], deleted=True)
    changed = replace(value, custody_targets=(confirmed, *value.custody_targets[1:]))
    store.advance_personal_context_purge(
        receipt=value.receipt,
        expected_phase="received",
        phase="received",
        sealed_journal=custody.seal(changed),
    )
    for invalid in (value, replace(changed, applied_at="2026-09-26T13:00:00+00:00")):
        with pytest.raises(ProfileLockedError):
            store.advance_personal_context_purge(
                receipt=value.receipt,
                expected_phase="received",
                phase="received",
                sealed_journal=custody.seal(invalid),
            )
    next_value = replace(changed, phase="canonical_removed")
    store.advance_personal_context_purge(
        receipt=value.receipt,
        expected_phase="received",
        phase="canonical_removed",
        sealed_journal=custody.seal(next_value),
    )
    with pytest.raises(ProfileLockedError):
        store.advance_personal_context_purge(
            receipt=value.receipt,
            expected_phase="received",
            phase="canonical_removed",
            sealed_journal=custody.seal(next_value),
        )


def test_phase_jump_and_inventory_replacement_cannot_authorize_cleanup(control):
    store, custody, _value, _keys = control
    value = complete(control)
    for phase in ("drafts_removed", "sync_removed"):
        with pytest.raises(ProfileLockedError):
            store.advance_personal_context_purge(
                receipt=value.receipt,
                expected_phase="received",
                phase=phase,
                sealed_journal=custody.seal(replace(value, phase=phase)),
            )
    replacement = replace(value, custody_targets=tuple(reversed(value.custody_targets)))
    with pytest.raises(ProfileLockedError):
        store.advance_personal_context_purge(
            receipt=value.receipt,
            expected_phase="received",
            phase="received",
            sealed_journal=custody.seal(replacement),
        )


def test_discovery_is_path_first_across_profiles_bindings_and_terminal_receipts(
    control,
):
    store, custody, initial, _keys = control
    value = complete(control)
    for phase in (
        "canonical_removed",
        "drafts_removed",
        "sync_removed",
        "keys_removed",
        "acknowledged",
    ):
        next_value = replace(
            value,
            phase=phase,
            custody_targets=tuple(
                replace(target, deleted=True) for target in value.custody_targets
            ),
        )
        store.advance_personal_context_purge(
            receipt=value.receipt,
            expected_phase=value.phase,
            phase=phase,
            sealed_journal=custody.seal(next_value),
        )
        value = next_value
    other = journal(
        receipt(
            binding(
                initial.receipt.binding.owner.canonical_db_path,
                profile="older-profile",
                server="other-server",
            )
        )
    )
    store.begin_personal_context_purge(
        other.receipt, sealed_journal=custody.seal(other, create=True)
    )
    caller = PersonalContextOwner(
        initial.receipt.binding.owner.canonical_db_path, "new-profile"
    )
    records = store.list_personal_context_purge_journals(owner=caller)
    assert {item.binding.profile_id for item in records} == {
        "profile-1",
        "older-profile",
    }
    assert {
        custody.open(item.sealed_journal, binding=item.binding).phase
        for item in records
    } == {"received", "acknowledged"}


@pytest.mark.parametrize(
    "corruption",
    ["blob", "missing_key", "path_index", "missing_fence", "missing_journal"],
)
def test_corrupt_or_missing_registry_proof_never_becomes_empty_safe_state(
    control, corruption
):
    store, _custody, value, keys = control
    admit(control)
    if corruption == "missing_key":
        keys.clear_without_authorization()
    else:
        with sqlite3.connect(store.db_path) as conn:
            if corruption == "blob":
                conn.execute(
                    "UPDATE personal_context_purge_journals SET sealed_journal = ?",
                    (b"bad",),
                )
            elif corruption == "path_index":
                conn.execute(
                    "UPDATE personal_context_purge_journals SET canonical_db_path = '/private/tmp/other.db'"
                )
            elif corruption == "missing_fence":
                conn.execute("DELETE FROM personal_context_purge_owner_fences")
            else:
                conn.execute("DELETE FROM personal_context_purge_journals")
    with pytest.raises(ProfileLockedError):
        store.list_personal_context_purge_journals(owner=value.receipt.binding.owner)


def test_schema_newer_than_runtime_is_rejected_without_ddl(tmp_path):
    path = tmp_path / "future.db"
    future_version = SYNC_STATE_SCHEMA_VERSION + 1
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE TABLE schema_version(version INTEGER PRIMARY KEY)")
        conn.execute("INSERT INTO schema_version VALUES(?)", (future_version,))
    repo = SyncStateRepository(path)
    with pytest.raises((ProfileLockedError, RuntimeError)):
        repo.list_sync_v2_profile_states()
    with sqlite3.connect(path) as conn:
        assert conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall() == [("schema_version",)]
        assert conn.execute("SELECT version FROM schema_version").fetchall() == [
            (future_version,)
        ]


def test_warm_repository_rejects_a_newer_schema_before_new_connection_writes(control):
    store, _custody, _value, _keys = control
    with sqlite3.connect(store.db_path) as conn:
        conn.execute(
            "UPDATE schema_version SET version = ?", (SYNC_STATE_SCHEMA_VERSION + 1,)
        )
    with pytest.raises(ProfileLockedError):
        enqueue(store, envelope(domain="notes.note", client="future-notes"))
    with sqlite3.connect(store.db_path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM sync_v2_local_outbox").fetchone() == (
            0,
        )


def test_complete_inventory_requires_exact_retained_key_bindings_not_coarse_scopes(
    control,
):
    store, custody, initial, _keys = control
    admit(control)
    other_binding = replace(
        initial.receipt.binding,
        device_id="device-2",
        integrity_key_id="integrity-2",
        key_record_id="record-2",
    )
    other = journal(
        replace(initial.receipt, binding=other_binding, envelope_id="other-envelope")
    )
    store.begin_personal_context_purge(
        other.receipt, sealed_journal=custody.seal(other, create=True)
    )
    incomplete = journal(initial.receipt, complete=True)
    with pytest.raises(ProfileLockedError):
        store.complete_personal_context_purge_inventory(
            receipt=initial.receipt, sealed_journal=custody.seal(incomplete)
        )
    expanded = replace(
        incomplete,
        custody_targets=incomplete.custody_targets
        + tuple(
            PersonalContextPurgeCustodyTarget(
                kind, other_binding.owner, binding=other_binding
            )
            for kind in ("link_integrity", "link_storage")
        ),
    )
    store.complete_personal_context_purge_inventory(
        receipt=initial.receipt, sealed_journal=custody.seal(expanded)
    )


@pytest.mark.parametrize("damage", ["missing", "disabled"])
@pytest.mark.parametrize("warm", [True, False])
def test_missing_or_disabled_guard_closes_control_admission(control, damage, warm):
    store, custody, value, _keys = control
    with sqlite3.connect(store.db_path) as conn:
        conn.execute("DROP TRIGGER purge_guard_sync_v2_local_outbox_insert")
        if damage == "disabled":
            conn.execute(
                "CREATE TRIGGER purge_guard_sync_v2_local_outbox_insert BEFORE INSERT ON sync_v2_local_outbox WHEN 0 BEGIN SELECT RAISE(ABORT, 'personal_context_purge_fenced'); END"
            )
    if not warm:
        store = SyncStateRepository(store.db_path, purge_receipt_protector=custody)
    with pytest.raises(ProfileLockedError):
        store.begin_personal_context_purge(
            value.receipt, sealed_journal=custody.seal(value, create=True)
        )
    with sqlite3.connect(store.db_path) as conn:
        assert conn.execute(
            "SELECT COUNT(*) FROM personal_context_purge_owner_fences"
        ).fetchone() == (0,)


def test_remote_head_preserves_exact_account_with_delimiter_in_principal(control):
    store, _custody, _value, _keys = control
    admit(control)
    store.record_sync_v2_remote_head(
        server_profile_id="server-1",
        authenticated_principal_id="principal-1:other-account",
        workspace_scope="workspace-1",
        dataset_id="dataset-1",
        domain="personal_context.record",
        object_id="other-account",
        server_cursor=1,
        object_revision=1,
        payload_hash="other-hash",
    )
    head = store.get_sync_v2_remote_head(
        server_profile_id="server-1",
        authenticated_principal_id="principal-1:other-account",
        workspace_scope="workspace-1",
        dataset_id="dataset-1",
        domain="personal_context.record",
        object_id="other-account",
    )
    assert head["payload_hash"] == "other-hash"


def test_concurrent_schema_migration_rechecks_version_under_write_lock(
    control, monkeypatch
):
    store, _custody, _value, _keys = control
    with sqlite3.connect(store.db_path) as conn:
        for (name,) in conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'trigger' AND name GLOB 'purge_guard_*'"
        ).fetchall():
            conn.execute(f"DROP TRIGGER {name}")
        for table in (
            "personal_context_link_custody",
            "personal_context_purge_journals",
            "personal_context_purge_owner_fences",
            "personal_context_purge_bound_scopes",
        ):
            conn.execute(f"DROP TABLE {table}")
        conn.execute("UPDATE schema_version SET version = 9")
    rendezvous = threading.Barrier(2)
    original = SyncStateRepository._set_full_durability

    def synchronized(conn):
        original(conn)
        rendezvous.wait(timeout=10)

    monkeypatch.setattr(
        SyncStateRepository, "_set_full_durability", staticmethod(synchronized)
    )
    repos = [SyncStateRepository(store.db_path) for _ in range(2)]
    with ThreadPoolExecutor(max_workers=2) as workers:
        futures = [workers.submit(repo.list_sync_v2_profile_states) for repo in repos]
        assert [future.result(timeout=20) for future in futures] == [[], []]


@pytest.mark.parametrize("workspace", ["workspace-1", "another-workspace"])
def test_separate_connection_enqueue_cannot_commit_after_fence(control, workspace):
    store, _custody, _value, _keys = control
    admit(control)
    other = SyncStateRepository(store.db_path)
    with pytest.raises(sqlite3.IntegrityError, match="personal_context_purge_fenced"):
        enqueue(other, envelope(), workspace=workspace)
    enqueue(other, envelope(profile="other-profile", client="other-profile"))
    enqueue(
        other,
        envelope(
            dataset="unrelated-dataset",
            profile="unrelated-profile",
            client="other-dataset",
        ),
    )
    enqueue(other, envelope(domain="notes.note", profile="ignored", client="notes"))


def test_fence_blocks_moves_of_old_content_into_unfenced_destinations(control):
    store, _custody, _value, _keys = control
    old = enqueue(store, envelope())
    admit(control)
    with sqlite3.connect(store.db_path) as conn:
        with pytest.raises(
            sqlite3.IntegrityError, match="personal_context_purge_fenced"
        ):
            conn.execute(
                "UPDATE sync_v2_local_outbox SET domain='notes.note', dataset_id='other' WHERE outbox_id=?",
                (old["outbox_id"],),
            )
        conn.execute(
            "DELETE FROM sync_v2_local_outbox WHERE outbox_id=?", (old["outbox_id"],)
        )


def test_current_content_transaction_begins_before_duplicate_lookup(
    control, monkeypatch
):
    store, _custody, _value, _keys = control
    events = []
    original_get = store._get_connection

    def traced():
        conn = original_get()
        conn.set_trace_callback(events.append)
        return conn

    monkeypatch.setattr(store, "_get_connection", traced)
    enqueue(store, envelope())
    lookup = next(
        index
        for index, sql in enumerate(events)
        if "SELECT * FROM sync_v2_local_outbox" in sql
    )
    assert events.index("BEGIN IMMEDIATE") < lookup


def raw_row(conn, table, *, unrelated=False):
    """Build content sentinels for database guards, independent of writer APIs."""

    row = {
        column[1]: (1 if column[2] == "INTEGER" else "sentinel")
        for column in conn.execute(f"PRAGMA table_info({table})")
        if column[3] and column[4] is None
    }
    row.update(
        server_profile_id="server-1",
        authenticated_principal_id="principal-1",
        dataset_id="other-dataset" if unrelated else "dataset-1",
        source_scope_key="server:server-1:principal-1:new-workspace:sync_v2:outbox",
        domain="notes.note" if unrelated else "personal_context.record",
        profile_id="other-profile" if unrelated else "profile-1",
        envelope=envelope(
            profile="other-profile" if unrelated else "profile-1"
        ).model_dump_json(),
    )
    columns = {column[1] for column in conn.execute(f"PRAGMA table_info({table})")}
    return {key: value for key, value in row.items() if key in columns}


def insert_raw(conn, table, row):
    conn.execute(
        f"INSERT INTO {table} ({', '.join(row)}) VALUES ({', '.join('?' for _ in row)})",
        tuple(row.values()),
    )


@pytest.mark.parametrize(
    "table",
    [
        "sync_v2_local_outbox",
        "sync_v2_remote_heads",
        "sync_v2_source_projection_receipts",
        "sync_v2_conflict_reviews",
        "personal_context_link_state",
    ],
)
@pytest.mark.parametrize("operation", ["insert", "update_old", "update_new"])
def test_all_content_tables_guard_insert_and_both_update_destinations(
    control, table, operation
):
    store, _custody, _value, _keys = control
    with sqlite3.connect(store.db_path) as conn:
        if table == "sync_v2_source_projection_receipts":
            insert_raw(
                conn, "sync_v2_local_outbox", raw_row(conn, "sync_v2_local_outbox")
            )
            insert_raw(
                conn,
                "sync_v2_local_outbox",
                raw_row(conn, "sync_v2_local_outbox", unrelated=True),
            )
        before = raw_row(conn, table, unrelated=operation == "update_new")
        if operation != "insert":
            insert_raw(conn, table, before)
    admit(control)
    with sqlite3.connect(store.db_path) as conn:
        after = raw_row(conn, table, unrelated=operation == "update_old")
        with pytest.raises(
            sqlite3.IntegrityError, match="personal_context_purge_fenced"
        ):
            if operation == "insert":
                insert_raw(conn, table, after)
            else:
                conn.execute(
                    f"UPDATE {table} SET {', '.join(key + ' = ?' for key in after)}",
                    tuple(after.values()),
                )
        conn.execute(f"DELETE FROM {table}")


@pytest.mark.parametrize("routing", [None, "", 0, {"ambiguous": True}])
def test_untyped_or_absent_outbox_profile_cannot_escape_binding_fence(control, routing):
    store, _custody, _value, _keys = control
    admit(control)
    with sqlite3.connect(store.db_path) as conn:
        row = raw_row(conn, "sync_v2_local_outbox")
        body = json.loads(row["envelope"])
        body["routing_metadata"]["profile_id"] = routing
        row["envelope"] = json.dumps(body)
        with pytest.raises(
            sqlite3.IntegrityError, match="personal_context_purge_fenced"
        ):
            insert_raw(conn, "sync_v2_local_outbox", row)


@pytest.mark.parametrize("legacy", [False, True])
def test_existing_retained_link_closes_another_server_and_dataset(control, legacy):
    store, _custody, _value, _keys = control
    with sqlite3.connect(store.db_path) as conn:
        row = raw_row(conn, "personal_context_link_state")
        row.update(server_profile_id="retained-server", dataset_id="retained-dataset")
        insert_raw(conn, "personal_context_link_state", row)
    admit(control)
    with sqlite3.connect(store.db_path) as conn:
        row = raw_row(conn, "sync_v2_remote_heads")
        row.update(
            source_scope_key="server:retained-server:principal-1:any-workspace:sync_v2:outbox",
            dataset_id="retained-dataset",
            server_profile_id=None if legacy else "retained-server",
            authenticated_principal_id=None if legacy else "principal-1",
        )
        with pytest.raises(
            sqlite3.IntegrityError, match="personal_context_purge_fenced"
        ):
            insert_raw(conn, "sync_v2_remote_heads", row)
    value = journal(control[2].receipt, complete=True)
    with pytest.raises(ProfileLockedError):
        store.complete_personal_context_purge_inventory(
            receipt=value.receipt, sealed_journal=control[1].seal(value)
        )


def test_schema_ten_missing_guard_does_not_silently_repair(control):
    store, _custody, _value, _keys = control
    with sqlite3.connect(store.db_path) as conn:
        conn.execute("DROP TRIGGER purge_guard_sync_v2_local_outbox_insert")
    with pytest.raises(ProfileLockedError):
        SyncStateRepository(store.db_path).list_sync_v2_profile_states()


def test_stale_authenticated_snapshot_cannot_overwrite_new_journal(
    control, monkeypatch
):
    store, custody, _value, _keys = control
    value = complete(control)
    competing = SyncStateRepository(store.db_path, purge_receipt_protector=custody)
    original = store._purge_snapshot

    def interleaved():
        captured = original()
        other = replace(value, attention_code="another_writer")
        competing.advance_personal_context_purge(
            receipt=value.receipt,
            expected_phase="received",
            phase="received",
            sealed_journal=custody.seal(other),
        )
        return captured

    monkeypatch.setattr(store, "_purge_snapshot", interleaved)
    with pytest.raises(ProfileLockedError):
        store.advance_personal_context_purge(
            receipt=value.receipt,
            expected_phase="received",
            phase="received",
            sealed_journal=custody.seal(value),
        )
    committed = competing.get_personal_context_purge_journal(
        binding=value.receipt.binding
    )
    assert (
        custody.open(committed, binding=value.receipt.binding).attention_code
        == "another_writer"
    )


def test_actual_baseline_reopen_and_already_open_connection_are_guarded(
    control, tmp_path
):
    _store, custody, value, keys = control
    store = SyncStateRepository(
        tmp_path / "baseline-nine.db", purge_receipt_protector=custody
    )
    control = store, custody, value, keys
    source = subprocess.check_output(
        [
            "git",
            "show",
            "36024a5289:tldw_chatbook/Sync_Interop/sync_state_repository.py",
        ],
        text=True,
    )
    baseline = tmp_path / "baseline.py"
    baseline.write_text(source)
    script = r"""
import json, sqlite3, sys
from pathlib import Path
from tldw_chatbook.Sync_Interop import sync_state_repository as module
exec(compile(Path(sys.argv[2]).read_text(), sys.argv[2], "exec"), module.__dict__)
repo = module.SyncStateRepository(sys.argv[1])
held = repo._get_connection()
notes = json.loads(sys.argv[3])
notes.update(domain="notes.note", client_envelope_id="baseline-notes")
repo.enqueue_sync_v2_outbox_envelope(server_profile_id="server-1", authenticated_principal_id="principal-1", workspace_scope="workspace-1", dataset_id="dataset-1", envelope=notes)
print("ready", flush=True)
sys.stdin.readline()
body = json.loads(sys.argv[3])
results = []
for connection in (None, held):
    try:
        values = dict(server_profile_id="server-1", authenticated_principal_id="principal-1", workspace_scope="workspace-1", dataset_id="dataset-1")
        if connection is None:
            repo.enqueue_sync_v2_outbox_envelope(envelope=body, **values)
        else:
            scope = module._sync_v2_outbox_scope_key(**{key:value for key,value in values.items() if key != "dataset_id"})
            repo._enqueue_sync_v2_outbox_in_transaction(connection, source_scope_key=scope, parsed=repo._parse_outbox_envelope(body), **values)
            connection.commit()
    except sqlite3.IntegrityError as error:
        assert str(error) == "personal_context_purge_fenced", str(error)
        results.append("fenced")
        if connection is not None:
            connection.rollback()
    else:
        results.append("UNSAFE")
held.close()
print(json.dumps(results), flush=True)
"""
    # Startup logs must not fill an undrained pipe before the ready handshake.
    stderr_path = tmp_path / "baseline-stderr.log"
    with stderr_path.open("w") as stderr_file:
        process = subprocess.Popen(
            [
                sys.executable,
                "-c",
                script,
                str(store.db_path),
                str(baseline),
                envelope().model_dump_json(),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=stderr_file,
            text=True,
        )
    try:
        with selectors.DefaultSelector() as selector:
            selector.register(process.stdout, selectors.EVENT_READ)
            assert selector.select(timeout=20), (
                "baseline startup timed out\n" + stderr_path.read_text()
            )
        assert process.stdout.readline().strip() == "ready"
        with sqlite3.connect(store.db_path) as conn:
            assert conn.execute(
                "SELECT MAX(version) FROM schema_version"
            ).fetchone() == (9,)
        admit(control)
        stdout, _stderr = process.communicate("continue\n", timeout=20)
        assert process.returncode == 0, stderr_path.read_text()
        assert json.loads(stdout.strip()) == ["fenced", "fenced"]
        with sqlite3.connect(store.db_path) as conn:
            assert conn.execute(
                "SELECT MAX(version) FROM schema_version"
            ).fetchone() == (11,)
            assert conn.execute(
                "SELECT domain FROM sync_v2_local_outbox"
            ).fetchall() == [("notes.note",)]
    finally:
        if process.poll() is None:
            process.kill()
            process.communicate(timeout=5)
