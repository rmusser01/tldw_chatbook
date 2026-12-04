"""Canonical cleanup requires committed control authority, never content keys."""

from __future__ import annotations

import selectors
import sqlite3
import subprocess
import sys
from contextlib import closing
from dataclasses import replace

import pytest

from Tests.Personal_Context.test_purge_bootstrap import (
    installation as _installation_fixture,
)
from Tests.Personal_Context.test_purge_canonical_admission import (
    canonical as _canonical_fixture,
)
from Tests.Personal_Context.test_purge_journal import binding, journal, receipt
from tldw_chatbook.Personal_Context.key_protector import ProfileLockedError
from tldw_chatbook.Personal_Context.purge_journal import PurgeJournalVerifier
from tldw_chatbook.Personal_Context.purge_models import (
    PersonalContextPurgeCustodyTarget,
)
from tldw_chatbook.Personal_Context.repository import (
    SCHEMA_VERSION,
    PersonalContextRepository,
)
from tldw_chatbook.Personal_Context.service import PersonalContextService

installation = _installation_fixture
canonical = _canonical_fixture

CONTENT_TABLES = (
    "encrypted_outbox",
    "local_runtime_policy",
    "local_scope_bindings",
    "local_unlinked_scopes",
    "local_undo",
    "local_record_links",
    "object_heads",
    "encrypted_objects",
    "quarantine",
    "first_link_freeze",
    "first_link_rebaseline_commit",
)


@pytest.fixture
def cleanup(canonical):
    repository, service, registry, keys, record = canonical
    manifest = repository.get_manifest()
    link = replace(
        binding(repository.db_path, profile=manifest.profile_id),
        linked_generation=manifest.purge_generation,
    )
    value = journal(
        receipt(link), complete=True, canonical_custody=repository._key_custody
    )
    verifier = PurgeJournalVerifier(
        lifecycle=registry.lifecycle, receipt_protector=registry.receipt_protector
    )
    return repository, service, registry, keys, record, value, verifier


def _commit(case, *, complete=True):
    _repository, _service, registry, _keys, _record, value, _verifier = case
    initial = journal(value.receipt)
    with registry.lifecycle.mutation(value.receipt.binding.owner):
        registry.state_repository.begin_personal_context_purge(
            value.receipt,
            sealed_journal=registry.receipt_protector.seal(initial, create=True),
        )
        if complete:
            registry.state_repository.complete_personal_context_purge_inventory(
                receipt=value.receipt,
                sealed_journal=registry.receipt_protector.seal(value),
            )


def _recovery(case, *, value=None):
    _repository, _service, registry, _keys, _record, committed, verifier = case
    owner = (value or committed).receipt.binding.owner
    return PersonalContextService.for_server_purge(
        owner=owner, lifecycle=registry.lifecycle, journal_verifier=verifier
    )


def _rows(path):
    with closing(sqlite3.connect(path)) as connection:
        return {
            name: connection.execute(f"SELECT * FROM {name}").fetchall()
            for name in (*CONTENT_TABLES, "profile_meta")
        }


def _prior_canonical_layout(repository, keys, *, version: int):
    """Build the old physical catalog and its historical fixed test key."""

    from tldw_chatbook.Personal_Context.recovery import _REBASELINE, canonical_storage_catalogs

    def recreate(connection, table, statement):
        connection.execute(f"ALTER TABLE {table} RENAME TO fixture_current_table")
        connection.execute(statement)
        columns = ", ".join(
            column[1] for column in connection.execute(f"PRAGMA table_info({table})")
        )
        connection.execute(
            f"INSERT INTO {table} ({columns}) SELECT {columns} FROM fixture_current_table"
        )
        connection.execute("DROP TABLE fixture_current_table")

    reference, _protector_id = repository._key_custody
    if reference != repository._profile_ref:
        keys.install(repository._profile_ref, keys.load(reference))
        keys.delete(reference)
    with closing(sqlite3.connect(repository.db_path)) as connection, connection:
        for (name,) in connection.execute(
            "SELECT name FROM sqlite_master WHERE type='trigger' "
            "AND name GLOB 'canonical_purge_*'"
        ).fetchall():
            connection.execute(f"DROP TRIGGER {name}")
        connection.execute("DROP TABLE canonical_purge_fence")
        connection.execute("DROP TABLE canonical_key_custody")
        profile_meta, = {
            sql
            for catalog_version, catalog in canonical_storage_catalogs()
            if catalog_version == 8
            for sql in catalog
            if sql.startswith("CREATE TABLE profile_meta ")
        }
        recreate(connection, "profile_meta", profile_meta)
        if version == 7:
            recreate(
                connection,
                "first_link_rebaseline_commit",
                _REBASELINE.replace("        target_key_record_id TEXT NOT NULL,\n", ""),
            )
        connection.execute("UPDATE personal_context_schema SET version = ?", (version,))


def _seed_all_owners(path, value):
    """Seed opaque retained rows; recovery must not need their decrypting keys."""
    with sqlite3.connect(path) as connection:
        for table in CONTENT_TABLES:
            if connection.execute(f"SELECT 1 FROM {table} LIMIT 1").fetchone():
                continue
            columns = connection.execute(f"PRAGMA table_info({table})").fetchall()
            values = tuple(
                1
                if name == "singleton"
                else 97
                if kind == "INTEGER"
                else b"PRIVATE-CONTENT-CANARY"
                if kind == "BLOB"
                else "PRIVATE-CONTENT-CANARY"
                for _cid, name, kind, *_rest in columns
            )
            connection.execute(
                f"INSERT INTO {table} VALUES ({','.join('?' for _ in values)})",
                values,
            )
        link = value.receipt.binding
        connection.execute(
            "UPDATE first_link_rebaseline_commit SET target_profile_id = ?, "
            "target_purge_generation = ?, target_integrity_key_id = ?, "
            "target_key_record_id = ?",
            (
                link.profile_id,
                link.linked_generation,
                link.integrity_key_id,
                link.key_record_id,
            ),
        )


def test_target_generation_jump_is_not_local_increment(cleanup):
    repository, _service, _registry, _keys, _record, value, _verifier = cleanup
    _commit(cleanup)
    _recovery(cleanup).apply_confirmed_server_purge(value.receipt)
    with closing(sqlite3.connect(repository.db_path)) as connection:
        assert connection.execute(
            "SELECT purge_generation, destroyed FROM profile_meta"
        ).fetchone() == (9, 1)


def test_canonical_sweep_removes_every_retained_owner_and_preserves_keys(cleanup):
    repository, _service, registry, keys, _record, value, _verifier = cleanup
    _seed_all_owners(repository.db_path, value)
    assert all(_rows(repository.db_path)[name] for name in CONTENT_TABLES)
    sentinel = repository.db_path.parent / "unrelated-notes.db"
    with sqlite3.connect(sentinel) as connection:
        connection.execute("CREATE TABLE notes(body TEXT)")
        connection.execute("INSERT INTO notes VALUES ('KEEP-NOTES-CANARY')")
    reference, _protector_id = repository._key_custody
    protected = keys.load(reference)
    _commit(cleanup)
    keys.calls.clear()
    _recovery(cleanup).apply_confirmed_server_purge(value.receipt)
    assert all(not _rows(repository.db_path)[name] for name in CONTENT_TABLES)
    assert keys.calls == []
    assert keys.load(reference) == protected
    with closing(sqlite3.connect(sentinel)) as connection:
        assert connection.execute("SELECT body FROM notes").fetchone() == (
            "KEEP-NOTES-CANARY",
        )
    assert (
        registry.receipt_protector.open(
            registry.state_repository.get_personal_context_purge_journal(
                binding=value.receipt.binding
            ),
            binding=value.receipt.binding,
        )
        == value
    )


def test_crash_after_fence_restarts_without_loading_or_recreating_keys(cleanup):
    repository, _service, registry, keys, _record, value, verifier = cleanup
    _commit(cleanup)
    owner = PersonalContextRepository.for_server_purge(
        owner=value.receipt.binding.owner,
        lifecycle=registry.lifecycle,
        journal_verifier=verifier,
    )
    before = _rows(repository.db_path)
    owner.fence_server_purge(journal=value)
    assert _rows(repository.db_path) == before
    reference, _protector_id = repository._key_custody
    keys.delete(reference)
    keys.calls.clear()
    _recovery(cleanup).apply_confirmed_server_purge(value.receipt)
    _recovery(cleanup).apply_confirmed_server_purge(value.receipt)
    assert keys.calls == []
    assert all(not _rows(repository.db_path)[name] for name in CONTENT_TABLES)
    with pytest.raises(ProfileLockedError):
        PersonalContextRepository(repository.db_path, key_protector=keys)


@pytest.mark.parametrize(
    "damage",
    [
        "uncommitted",
        "incomplete",
        "missing_custody",
        "corrupt_journal",
        "cursor",
        "generation",
        "barrier_identity",
        "profile",
        "missing_canonical",
    ],
)
def test_fabricated_uncommitted_or_mismatched_receipt_cannot_destroy(cleanup, damage):
    repository, _service, registry, _keys, _record, value, _verifier = cleanup
    before = _rows(repository.db_path)
    if damage != "uncommitted":
        _commit(cleanup, complete=damage != "incomplete")
    changed = value.receipt
    if damage == "missing_custody":
        registry.receipt_protector._protector.delete(
            registry.receipt_protector.key_reference(value.receipt.binding)
        )
    elif damage == "corrupt_journal":
        with sqlite3.connect(registry.state_repository.db_path) as connection:
            connection.execute(
                "UPDATE personal_context_purge_journals SET sealed_journal = ?",
                (b"PRIVATE-INVALID-JOURNAL",),
            )
    elif damage == "cursor":
        changed = replace(changed, server_cursor=13)
    elif damage == "generation":
        changed = replace(changed, purge_generation=10)
    elif damage == "barrier_identity":
        changed = replace(changed, envelope_id="forged-envelope")
    elif damage == "profile":
        changed = replace(
            changed,
            binding=binding(repository.db_path, profile="wrong-profile"),
        )
    elif damage == "missing_canonical":
        repository.db_path.unlink()
    with pytest.raises((ProfileLockedError, OSError)):
        _recovery(cleanup).apply_confirmed_server_purge(changed)
    if damage == "missing_canonical":
        assert not repository.db_path.exists()
    else:
        assert _rows(repository.db_path) == before


def test_bare_journal_dto_cannot_authorize_ordinary_repository(cleanup):
    repository, _service, _registry, _keys, _record, value, _verifier = cleanup
    before = _rows(repository.db_path)
    with pytest.raises(ProfileLockedError):
        repository.fence_server_purge(journal=value)
    assert _rows(repository.db_path) == before


def test_unconfigured_service_cannot_authorize_purge(cleanup):
    repository, service, _registry, _keys, _record, value, _verifier = cleanup
    before = _rows(repository.db_path)
    _commit(cleanup)
    with pytest.raises(ProfileLockedError):
        service.apply_confirmed_server_purge(value.receipt)
    assert _rows(repository.db_path) == before


@pytest.mark.parametrize("phase", ["canonical_removed", "keys_removed", "acknowledged"])
def test_committed_later_phase_replay_remains_keyless(cleanup, phase):
    repository, _service, registry, keys, _record, value, _verifier = cleanup
    _commit(cleanup)
    _recovery(cleanup).apply_confirmed_server_purge(value.receipt)
    for next_phase in (
        "canonical_removed",
        "drafts_removed",
        "sync_removed",
        "keys_removed",
        "acknowledged",
    ):
        previous = value.phase
        value = replace(
            value,
            phase=next_phase,
            custody_targets=tuple(
                replace(t, deleted=True) for t in value.custody_targets
            ),
        )
        registry.state_repository.advance_personal_context_purge(
            receipt=value.receipt,
            expected_phase=previous,
            phase=next_phase,
            sealed_journal=registry.receipt_protector.seal(value),
        )
        if next_phase == phase:
            break
    reference, _protector_id = repository._key_custody
    keys.delete(reference)
    keys.calls.clear()
    _recovery(cleanup).apply_confirmed_server_purge(value.receipt)
    assert keys.calls == []
    assert all(not _rows(repository.db_path)[name] for name in CONTENT_TABLES)


def test_forward_schema8_migration_retains_ordinary_content(cleanup):
    repository, _service, _registry, keys, _record, _value, _verifier = cleanup
    before = _rows(repository.db_path)
    manifest = repository.get_manifest()
    _prior_canonical_layout(repository, keys, version=8)
    with closing(PersonalContextRepository(repository.db_path, key_protector=keys)) as reopened:
        assert reopened.get_manifest() == manifest
        assert reopened._key_custody[0] == repository._profile_ref
    after = _rows(repository.db_path)
    assert {name: after[name] for name in CONTENT_TABLES} == {
        name: before[name] for name in CONTENT_TABLES
    }
    with closing(sqlite3.connect(repository.db_path)) as connection:
        assert connection.execute(
            "SELECT version FROM personal_context_schema"
        ).fetchone() == (SCHEMA_VERSION,)


@pytest.mark.parametrize("operation", ["insert", "update"])
def test_already_open_sql_writer_cannot_resurrect_any_canonical_owner(
    cleanup, operation
):
    repository, _service, registry, _keys, _record, value, verifier = cleanup
    _seed_all_owners(repository.db_path, value)
    _commit(cleanup)
    owner = PersonalContextRepository.for_server_purge(
        owner=value.receipt.binding.owner,
        lifecycle=registry.lifecycle,
        journal_verifier=verifier,
    )
    with closing(sqlite3.connect(repository.db_path, isolation_level=None)) as stale:
        prior = _rows(repository.db_path)
        owner.fence_server_purge(journal=value)
        if operation == "insert":
            owner.destroy_server_purge_content(journal=value)
        for table in (*CONTENT_TABLES, "profile_meta"):
            if operation == "insert":
                row = prior[table][0]
                sql = f"INSERT INTO {table} VALUES ({','.join('?' for _ in row)})"
                args = row
            else:
                column = stale.execute(f"PRAGMA table_info({table})").fetchone()[1]
                sql = f"UPDATE {table} SET {column} = {column}"
                args = ()
            with pytest.raises(sqlite3.IntegrityError, match="purge_fenced"):
                stale.execute(sql, args)
        with pytest.raises(sqlite3.IntegrityError, match="purge_fenced"):
            stale.execute("DELETE FROM profile_meta")
        with pytest.raises(sqlite3.IntegrityError, match="purge_fenced"):
            stale.execute("DELETE FROM canonical_purge_fence")


class FaultConnection:
    def __init__(self, connection, state, *, failure):
        self.connection = connection
        self.state = state
        self.failure = failure

    def __getattr__(self, name):
        return getattr(self.connection, name)

    def execute(self, sql, *args):
        if sql == "BEGIN IMMEDIATE":
            assert not self.connection.in_transaction
            assert tuple(self.connection.execute("PRAGMA synchronous").fetchone()) == (
                2,
            )
            self.state["begins"] += 1
        if sql == "PRAGMA synchronous" and self.failure == "full":
            return self.connection.execute("SELECT 1")
        return self.connection.execute(sql, *args)

    def commit(self):
        self.state["commits"] += 1
        if self.state["commits"] == self.failure:
            raise sqlite3.OperationalError("injected control commit failure")
        return self.connection.commit()


@pytest.mark.parametrize("failure", [1, 2, "full"])
def test_control_full_and_commit_failures_leave_content_and_retryable_fence(
    cleanup, monkeypatch, failure
):
    repository, _service, _registry, keys, _record, value, _verifier = cleanup
    before = _rows(repository.db_path)
    _commit(cleanup)
    recovery = _recovery(cleanup)
    owner = recovery._repository
    original = owner._connect
    state = {"commits": 0, "begins": 0}
    monkeypatch.setattr(
        owner,
        "_connect",
        lambda: FaultConnection(original(), state, failure=failure),
    )
    keys.calls.clear()
    with pytest.raises((ProfileLockedError, sqlite3.OperationalError)):
        recovery.apply_confirmed_server_purge(value.receipt)
    assert _rows(repository.db_path) == before
    assert keys.calls == []
    with closing(sqlite3.connect(repository.db_path)) as connection:
        assert connection.execute(
            "SELECT count(*) FROM canonical_purge_fence"
        ).fetchone() == (1 if failure == 2 else 0,)
    assert state["begins"] == (0 if failure == "full" else failure)
    monkeypatch.setattr(owner, "_connect", original)
    recovery.apply_confirmed_server_purge(value.receipt)
    assert all(not _rows(repository.db_path)[name] for name in CONTENT_TABLES)


@pytest.mark.parametrize("damage", ["profile", "generation", "removed", "guard"])
def test_committed_barrier_cannot_erase_mismatched_canonical_state(cleanup, damage):
    repository, _service, _registry, _keys, _record, value, _verifier = cleanup
    _commit(cleanup)
    with sqlite3.connect(repository.db_path) as connection:
        if damage == "profile":
            connection.execute("UPDATE profile_meta SET profile_id = 'other-profile'")
        elif damage == "generation":
            connection.execute("UPDATE profile_meta SET purge_generation = 3")
        elif damage == "removed":
            connection.execute("UPDATE profile_meta SET destroyed = 1")
        else:
            connection.execute("DROP TRIGGER canonical_purge_encrypted_outbox_insert")
    before = _rows(repository.db_path)
    with pytest.raises(ProfileLockedError):
        _recovery(cleanup).apply_confirmed_server_purge(value.receipt)
    assert _rows(repository.db_path) == before


def test_direct_recovery_sweep_rechecks_committed_journal_and_requires_fence(cleanup):
    repository, _service, registry, _keys, _record, value, verifier = cleanup
    _commit(cleanup)
    owner = PersonalContextRepository.for_server_purge(
        owner=value.receipt.binding.owner,
        lifecycle=registry.lifecycle,
        journal_verifier=verifier,
    )
    before = _rows(repository.db_path)
    with pytest.raises(ProfileLockedError):
        owner.destroy_server_purge_content(journal=value)
    owner.fence_server_purge(journal=value)
    changed = replace(value, applied_at="2026-09-26T13:00:00+00:00")
    with pytest.raises(ProfileLockedError):
        owner.destroy_server_purge_content(journal=changed)
    registry.receipt_protector._protector.delete(
        registry.receipt_protector.key_reference(value.receipt.binding)
    )
    with pytest.raises(ProfileLockedError):
        owner.destroy_server_purge_content(journal=value)
    assert _rows(repository.db_path) == before


def test_actual_schema8_owner_rejects_migration_and_held_sql_cannot_restore(cleanup):
    repository, _service, registry, keys, _record, value, verifier = cleanup
    source = subprocess.check_output(
        [
            "git",
            "show",
            "c06c12268a:tldw_chatbook/Personal_Context/repository.py",
        ],
        text=True,
    )
    baseline = repository.db_path.parent / "baseline_repository.py"
    baseline.write_text(source)
    _prior_canonical_layout(repository, keys, version=8)
    script = r"""
import sqlite3, sys
from pathlib import Path
from tldw_chatbook.Personal_Context import repository as module
exec(compile(Path(sys.argv[2]).read_text(), sys.argv[2], "exec"), module.__dict__)
# Exercise the actual baseline SQL owner without loading any content keys.
repo = module.PersonalContextRepository.__new__(module.PersonalContextRepository)
repo.db_path = Path(sys.argv[1])
held = repo._connect()
assert repo._inspect_schema(held, migrate=False) is False
print("ready", flush=True)
sys.stdin.readline()
try:
    repo._inspect_schema(held, migrate=False)
except module.RepositorySchemaError:
    pass
else:
    raise AssertionError("baseline accepted newer canonical schema")
try:
    held.execute("INSERT INTO local_runtime_policy VALUES ('held', 'old-version')")
except sqlite3.IntegrityError as error:
    assert str(error) == "personal_context_purge_fenced"
else:
    raise AssertionError("baseline held SQL resurrected content")
held.close()
print("fenced", flush=True)
"""
    process = subprocess.Popen(
        [sys.executable, "-c", script, str(repository.db_path), str(baseline)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        with selectors.DefaultSelector() as selector:
            selector.register(process.stdout, selectors.EVENT_READ)
            assert selector.select(timeout=30), "baseline SQL startup timed out"
        assert process.stdout.readline().strip() == "ready"
        # Ordinary admission authenticates custody before destructive recovery.
        with closing(PersonalContextRepository(repository.db_path, key_protector=keys)) as reopened:
            value = journal(value.receipt, complete=True, canonical_custody=reopened._key_custody)
        _commit((*cleanup[:5], value, verifier))
        owner = PersonalContextRepository.for_server_purge(
            owner=value.receipt.binding.owner,
            lifecycle=registry.lifecycle,
            journal_verifier=verifier,
        )
        owner.fence_server_purge(journal=value)
        owner.destroy_server_purge_content(journal=value)
        stdout, stderr = process.communicate("continue\n", timeout=30)
        assert process.returncode == 0, stderr[-4000:]
        assert stdout.strip() == "fenced"
    finally:
        if process.poll() is None:
            process.kill()
            process.communicate(timeout=5)


@pytest.mark.parametrize("command", ["REPLACE", "INSERT OR REPLACE"])
@pytest.mark.parametrize("recursive", [False, True])
def test_sql_replacement_cannot_substitute_a_committed_fence(
    cleanup, command, recursive
):
    repository, _service, registry, _keys, _record, value, verifier = cleanup
    _commit(cleanup)
    owner = PersonalContextRepository.for_server_purge(
        owner=value.receipt.binding.owner,
        lifecycle=registry.lifecycle,
        journal_verifier=verifier,
    )
    owner.fence_server_purge(journal=value)
    with closing(sqlite3.connect(repository.db_path, isolation_level=None)) as stale:
        stale.execute(f"PRAGMA recursive_triggers = {int(recursive)}")
        before = stale.execute("SELECT * FROM canonical_purge_fence").fetchone()
        changed = (*before[:3], 12, "forged-receipt-identity")
        with pytest.raises(sqlite3.IntegrityError, match="purge_fenced"):
            stale.execute(
                f"{command} INTO canonical_purge_fence VALUES (?, ?, ?, ?, ?)",
                changed,
            )
        assert stale.execute("SELECT * FROM canonical_purge_fence").fetchone() == before
    _recovery(cleanup).apply_confirmed_server_purge(value.receipt)
    assert all(not _rows(repository.db_path)[name] for name in CONTENT_TABLES)


@pytest.mark.parametrize(
    "column, changed",
    [
        ("target_key_record_id", "uncovered-key-record"),
        ("target_key_record_id", None),
        ("target_integrity_key_id", "uncovered-integrity"),
        ("target_purge_generation", 3),
        ("target_profile_id", "other-profile"),
    ],
)
def test_complete_inventory_must_cover_canonical_recovery_key_references(
    cleanup, column, changed
):
    repository, _service, _registry, keys, _record, value, _verifier = cleanup
    _seed_all_owners(repository.db_path, value)
    if changed is None:
        _prior_canonical_layout(repository, keys, version=7)
        # Real v7->8 migration adds the historically nullable recovery reference.
        with closing(PersonalContextRepository(repository.db_path, key_protector=keys)) as reopened:
            value = journal(value.receipt, complete=True, canonical_custody=reopened._key_custody)
        cleanup = (*cleanup[:5], value, cleanup[6])
    else:
        with closing(sqlite3.connect(repository.db_path)) as connection, connection:
            connection.execute(
                f"UPDATE first_link_rebaseline_commit SET {column} = ?", (changed,)
            )
    before = _rows(repository.db_path)
    _commit(cleanup)
    keys.calls.clear()
    with pytest.raises(ProfileLockedError):
        _recovery(cleanup).apply_confirmed_server_purge(value.receipt)
    assert _rows(repository.db_path) == before
    assert keys.calls == []


def test_retained_link_reference_in_sealed_inventory_permits_canonical_sweep(cleanup):
    repository, service, registry, keys, record, value, verifier = cleanup
    retained = replace(
        value.receipt.binding,
        server_profile_id="retained-server",
        integrity_key_id="retained-integrity",
        key_record_id="retained-key-record",
    )
    value = replace(
        value,
        custody_targets=value.custody_targets
        + tuple(
            PersonalContextPurgeCustodyTarget(kind, retained.owner, binding=retained)
            for kind in ("link_integrity", "link_storage")
        ),
    )
    case = repository, service, registry, keys, record, value, verifier
    _seed_all_owners(repository.db_path, value)
    with sqlite3.connect(repository.db_path) as connection:
        connection.execute(
            "UPDATE first_link_rebaseline_commit SET target_key_record_id = ?, "
            "target_integrity_key_id = ?",
            (retained.key_record_id, retained.integrity_key_id),
        )
    _commit(case)
    _recovery(case).apply_confirmed_server_purge(value.receipt)
    assert all(not _rows(repository.db_path)[name] for name in CONTENT_TABLES)
