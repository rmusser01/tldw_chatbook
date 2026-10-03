"""Session cleanup must use the protector recorded before key activation."""

from __future__ import annotations

import shutil
import sqlite3
from dataclasses import replace
from datetime import timedelta

import pytest
from hypothesis import given
from hypothesis import strategies as st
from tldw_profile_core.canonical import canonical_json_bytes

from Tests.Personal_Context.test_purge_interview_cleanup import (
    NOW,
    _case,
    _commit,
    _recovery,
)
from Tests.Personal_Context.test_purge_interview_cleanup import (
    canonical as _canonical,
)
from Tests.Personal_Context.test_purge_interview_cleanup import (
    installation as _installation,
)
from tldw_chatbook.Personal_Context.crypto import EnvelopeCipher
from tldw_chatbook.Personal_Context.interview_draft_repository import (
    _FENCE_TRIGGERS,
    InterviewDraftRepository,
)
from tldw_chatbook.Personal_Context.key_protector import (
    InMemoryProfileKeyProtector,
    InterviewPassphraseKeyProtector,
    ProfileLockedError,
)
from tldw_chatbook.Personal_Context.purge_journal import PurgeJournalError
from tldw_chatbook.Utils.private_paths import secure_private_directory

canonical = _canonical
installation = _installation


def _save(case):
    case[0].save("session-1", {"answer": "private"}, expires_at=NOW + timedelta(days=1))


def _rows(drafts):
    with sqlite3.connect(drafts._path) as connection:
        return connection.execute("SELECT * FROM interview_drafts").fetchall()


def test_inventory_records_original_session_reference_and_memory_instance(canonical):
    case = _case(canonical)
    drafts, keys, _registry, owner, _verifier, _barrier = case
    _save(case)
    (target,) = drafts.purge_custody_targets(owner=owner)
    assert target.key_reference == drafts._key_ref("session-1")
    assert target.key_protector_id == "profile-key-memory-v1:" + keys._custody_id
    with sqlite3.connect(drafts._path) as connection:
        assert connection.execute(
            "SELECT key_reference, key_protector_id FROM interview_drafts"
        ).fetchone() == (target.key_reference, target.key_protector_id)


@pytest.mark.parametrize("boundary", ["inventory", "fence", "sweep", "rowless_retry"])
def test_copied_memory_keys_do_not_transfer_cleanup_ownership(canonical, boundary):
    case = _case(canonical)
    drafts, keys, _registry, owner, _verifier, _barrier = case
    _save(case)
    original = dict(keys._materials)
    before = _rows(drafts)
    targets = drafts.purge_custody_targets(owner=owner)
    replacement = InMemoryProfileKeyProtector()
    replacement._materials.update(original)
    if boundary == "inventory":
        drafts._protector = replacement
        with pytest.raises((ProfileLockedError, PurgeJournalError)):
            drafts.purge_custody_targets(owner=owner)
    else:
        committed = _commit(case, targets=targets)
        recovery = _recovery(case)
        if boundary in ("sweep", "rowless_retry"):
            recovery.fence_server_purge(journal=committed)
        if boundary == "rowless_retry":
            with sqlite3.connect(drafts._path) as connection:
                connection.execute("DELETE FROM interview_drafts")
            before = []
        recovery._protector = replacement
        with pytest.raises((ProfileLockedError, PurgeJournalError)):
            if boundary == "fence":
                recovery.fence_server_purge(journal=committed)
            else:
                recovery.destroy_server_purge_drafts(journal=committed)
    assert _rows(drafts) == before
    assert keys._materials == original
    assert replacement._materials == original


@pytest.mark.parametrize("rowless", [False, True])
def test_unbound_old_inventory_cannot_authorize_session_cleanup(canonical, rowless):
    case = _case(canonical)
    drafts, keys, _registry, owner, _verifier, _barrier = case
    _save(case)
    (target,) = drafts.purge_custody_targets(owner=owner)
    unbound = replace(
        target, key_reference=None, key_protector_id=None, custody_reference=""
    )
    committed = _commit(case, targets=(unbound,))
    recovery = _recovery(case)
    if rowless:
        with sqlite3.connect(drafts._path) as connection:
            connection.execute("DELETE FROM interview_drafts")
    before = _rows(drafts)
    material = dict(keys._materials)
    with pytest.raises((ProfileLockedError, PurgeJournalError)):
        recovery.fence_server_purge(journal=committed)
    assert _rows(drafts) == before
    assert keys._materials == material


@pytest.mark.parametrize("rowless", [False, True])
def test_copied_passphrase_bundle_does_not_transfer_cleanup_ownership(
    canonical, rowless
):
    case = _case(canonical)
    drafts, _memory, registry, owner, verifier, barrier = case
    directory = drafts._path.parent / "interview-keys"
    secure_private_directory(
        directory, create=True, application_owned=True, synchronize_parents=True
    )
    keys = InterviewPassphraseKeyProtector(directory, lambda: "test-passphrase")
    drafts._protector = keys
    case = drafts, keys, registry, owner, verifier, barrier
    _save(case)
    ref = drafts._key_ref("session-1")
    original_path = keys._protector(ref)._path
    original_bytes = original_path.read_bytes()
    targets = drafts.purge_custody_targets(owner=owner)
    committed = _commit(case, targets=targets)
    recovery = _recovery(case)
    recovery.fence_server_purge(journal=committed)
    other_directory = drafts._path.parent / "other-keys"
    secure_private_directory(
        other_directory, create=True, application_owned=True, synchronize_parents=True
    )
    other = InterviewPassphraseKeyProtector(other_directory, lambda: "test-passphrase")
    shutil.copyfile(original_path, other._protector(ref)._path)
    other._protector(ref)._path.chmod(0o600)
    assert other.load(ref) == keys.load(ref)
    if rowless:
        with sqlite3.connect(drafts._path) as connection:
            connection.execute("DELETE FROM interview_drafts")
    before = _rows(drafts)
    recovery._protector = other
    with pytest.raises((ProfileLockedError, PurgeJournalError)):
        recovery.destroy_server_purge_drafts(journal=committed)
    assert _rows(drafts) == before
    assert original_path.read_bytes() == original_bytes
    assert other._protector(ref)._path.read_bytes() == original_bytes


def test_activation_route_drift_leaves_durable_unconfirmed_reservation(
    canonical, monkeypatch
):
    case = _case(canonical)
    drafts, keys, _registry, _owner, _verifier, _barrier = case
    real_replace = keys.replace

    def drift(ref, material):
        real_replace(ref, material)
        keys._custody_id = "a" * 64

    monkeypatch.setattr(keys, "replace", drift)
    with pytest.raises(ProfileLockedError):
        _save(case)
    with sqlite3.connect(drafts._path) as connection:
        assert connection.execute(
            "SELECT cleanup_pending FROM interview_drafts"
        ).fetchone() == (1,)
    assert not keys.is_empty


@pytest.mark.parametrize("field", ["key_reference", "key_protector_id"])
def test_source_custody_is_immutable_after_activation(canonical, field):
    case = _case(canonical)
    drafts = case[0]
    _save(case)
    before = _rows(drafts)
    with (
        sqlite3.connect(drafts._path) as connection,
        pytest.raises(sqlite3.IntegrityError),
    ):
        connection.execute(
            {
                "key_reference": "UPDATE interview_drafts SET key_reference = NULL",
                "key_protector_id": "UPDATE interview_drafts SET key_protector_id = NULL",
            }[field]
        )
    assert _rows(drafts) == before


def _legacy_store(case):
    """Install the actual v1/v3 shape with valid ciphertext, not NULL corruption."""
    drafts, keys, _registry, owner, _verifier, _barrier = case
    _save(case)
    with sqlite3.connect(drafts._path) as connection:
        connection.row_factory = sqlite3.Row
        row = dict(connection.execute("SELECT * FROM interview_drafts").fetchone())
        material = keys.load(drafts._key_ref("session-1"))
        aad = canonical_json_bytes(
            {
                "format": "tldw-chatbook:interview-draft:v3",
                "session_id": "session-1",
                "expires_at": row["expires_at"],
                "revision": 1,
                "owner": {
                    "canonical_db_path": owner.canonical_db_path,
                    "profile_id": owner.profile_id,
                },
                "generation": 0,
                "key_reference": drafts._key_ref("session-1"),
            }
        )
        plaintext = canonical_json_bytes(
            {
                "version": 1,
                "expires_at": row["expires_at"],
                "revision": 1,
                "payload": {"answer": "private"},
            }
        )
        envelope = EnvelopeCipher(material.encryption_key).encrypt(plaintext, aad)
        row.update(
            nonce=envelope.nonce,
            ciphertext=envelope.ciphertext,
            wrapped_dek=envelope.wrap_nonce + envelope.wrapped_dek,
        )
        for (name,) in connection.execute(
            "SELECT name FROM sqlite_master WHERE type = 'trigger'"
        ).fetchall():
            connection.execute(f'DROP TRIGGER "{name}"')
        connection.execute("DROP TABLE interview_drafts")
        connection.execute("DROP TABLE interview_draft_schema")
        connection.execute(
            "CREATE TABLE interview_draft_schema (singleton INTEGER PRIMARY KEY CHECK(singleton = 1), version INTEGER NOT NULL CHECK(version = 1))"
        )
        connection.execute("INSERT INTO interview_draft_schema VALUES (1, 1)")
        connection.execute(
            "CREATE TABLE interview_drafts (session_id TEXT PRIMARY KEY, expires_at TEXT NOT NULL, algorithm TEXT NOT NULL, nonce BLOB NOT NULL, ciphertext BLOB NOT NULL, wrapped_dek BLOB NOT NULL, key_version INTEGER NOT NULL, revision INTEGER NOT NULL DEFAULT 1, cleanup_pending INTEGER NOT NULL DEFAULT 0 CHECK(cleanup_pending IN (0, 1)), owner_db_path TEXT, owner_profile_id TEXT, owner_generation INTEGER)"
        )
        names = (
            "session_id",
            "expires_at",
            "algorithm",
            "nonce",
            "ciphertext",
            "wrapped_dek",
            "key_version",
            "revision",
            "cleanup_pending",
            "owner_db_path",
            "owner_profile_id",
            "owner_generation",
        )
        connection.execute(
            "INSERT INTO interview_drafts VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            tuple(row[name] for name in names),
        )
        for name, sql in _FENCE_TRIGGERS.items():
            if name.startswith("interview_purge_"):
                connection.execute(sql)


def test_forward_migration_keeps_valid_legacy_custody_unknown(canonical):
    case = _case(canonical)
    drafts, keys, registry, owner, _verifier, _barrier = case
    _legacy_store(case)
    migrated = InterviewDraftRepository(
        drafts._path,
        key_protector=keys,
        clock=lambda: NOW,
        owner=owner,
        generation=0,
        lifecycle=registry.lifecycle,
        identity_provider=drafts._identity_provider,
    )
    assert migrated.load("session-1").payload == {"answer": "private"}
    migrated.save(
        "session-1",
        {"answer": "edited"},
        expires_at=NOW + timedelta(days=1),
        expected_revision=1,
    )
    with sqlite3.connect(drafts._path) as connection:
        assert connection.execute(
            "SELECT version FROM interview_draft_schema"
        ).fetchone() == (2,)
        assert connection.execute(
            "SELECT key_reference, key_protector_id FROM interview_drafts"
        ).fetchone() == (None, None)
    with pytest.raises((ProfileLockedError, PurgeJournalError)):
        migrated.purge_custody_targets(owner=owner)


def test_recovery_does_not_migrate_legacy_source_or_guess_its_custody(canonical):
    case = _case(canonical)
    drafts, keys, _registry, _owner, _verifier, _barrier = case
    _legacy_store(case)
    committed = _commit(case)
    before = _rows(drafts)
    material = dict(keys._materials)
    with pytest.raises((ProfileLockedError, PurgeJournalError)):
        _recovery(case).fence_server_purge(journal=committed)
    assert _rows(drafts) == before
    with sqlite3.connect(drafts._path) as connection:
        assert connection.execute(
            "SELECT version FROM interview_draft_schema"
        ).fetchone() == (1,)
        assert (
            connection.execute("SELECT * FROM interview_draft_purge_fence").fetchall()
            == []
        )
    assert keys._materials == material


def test_valid_legacy_read_does_not_authorize_deletion_in_an_unrecorded_store(
    canonical,
):
    case = _case(canonical)
    drafts, keys, registry, owner, _verifier, _barrier = case
    _legacy_store(case)
    replacement = InMemoryProfileKeyProtector()
    replacement._materials.update(keys._materials)
    migrated = InterviewDraftRepository(
        drafts._path,
        key_protector=replacement,
        clock=lambda: NOW,
        owner=owner,
        generation=0,
        lifecycle=registry.lifecycle,
        identity_provider=drafts._identity_provider,
    )
    assert migrated.load("session-1").payload == {"answer": "private"}
    before = _rows(drafts)
    material = dict(keys._materials)
    with pytest.raises(ProfileLockedError):
        migrated.delete("session-1")
    assert _rows(drafts) == before
    assert keys._materials == material
    assert replacement._materials == material


def test_ordinary_delete_cannot_discard_a_different_custodian_source(canonical):
    case = _case(canonical)
    drafts, keys, _registry, _owner, _verifier, _barrier = case
    _save(case)
    material = dict(keys._materials)
    before = _rows(drafts)
    replacement = InMemoryProfileKeyProtector()
    replacement._materials.update(material)
    drafts._protector = replacement
    with pytest.raises(ProfileLockedError):
        drafts.delete("session-1")
    assert _rows(drafts) == before
    assert keys._materials == material
    assert replacement._materials == material


@pytest.mark.parametrize("boundary", ["inventory", "load", "delete", "pending_delete"])
def test_custody_metadata_is_authenticated_not_just_a_sql_guard(canonical, boundary):
    from tldw_chatbook.Personal_Context.interview_draft_repository import (
        _CUSTODY_TRIGGERS,
    )

    case = _case(canonical)
    drafts, keys, _registry, owner, _verifier, _barrier = case
    _save(case)
    replacement = InMemoryProfileKeyProtector()
    replacement._materials.update(keys._materials)
    with sqlite3.connect(drafts._path) as connection:
        connection.execute("DROP TRIGGER interview_custody_update")
        connection.execute(
            "UPDATE interview_drafts SET key_protector_id = ?",
            ("profile-key-memory-v1:" + replacement._custody_id,),
        )
        connection.execute(_CUSTODY_TRIGGERS["interview_custody_update"])
        if boundary == "pending_delete":
            connection.execute("UPDATE interview_drafts SET cleanup_pending = 1")
    drafts._protector = replacement
    before = _rows(drafts)
    with pytest.raises(ProfileLockedError):
        if boundary == "inventory":
            drafts.purge_custody_targets(owner=owner)
        elif boundary == "load":
            drafts.load("session-1")
        else:
            drafts.delete("session-1")
    assert _rows(drafts) == before
    assert replacement._materials == keys._materials


def test_keyless_ordinary_retry_preserves_source_until_independent_purge_proof(
    canonical, monkeypatch
):
    case = _case(canonical)
    drafts, keys, _registry, owner, _verifier, _barrier = case
    _save(case)
    targets = drafts.purge_custody_targets(owner=owner)
    with monkeypatch.context() as failed:
        failed.setattr(
            drafts,
            "_delete_row",
            lambda _session: (_ for _ in ()).throw(
                sqlite3.OperationalError("lost row commit")
            ),
        )
        with pytest.raises(sqlite3.OperationalError):
            drafts.delete("session-1")
    assert keys.is_empty
    before = _rows(drafts)
    with pytest.raises(ProfileLockedError):
        drafts.delete("session-1")
    assert _rows(drafts) == before
    committed = _commit(case, targets=targets)
    recovery = _recovery(case)
    recovery.fence_server_purge(journal=committed)
    recovery.destroy_server_purge_drafts(journal=committed)
    assert _rows(drafts) == []


@pytest.mark.parametrize("recursive", [0, 1])
@pytest.mark.parametrize("command", ["REPLACE", "INSERT OR REPLACE"])
def test_replacement_sql_cannot_reassign_recorded_custody(
    canonical, recursive, command
):
    case = _case(canonical)
    drafts = case[0]
    _save(case)
    before = _rows(drafts)
    with sqlite3.connect(drafts._path) as connection:
        connection.execute(f"PRAGMA recursive_triggers = {recursive}")
        with pytest.raises(
            sqlite3.IntegrityError, match="interview_key_custody_immutable"
        ):
            connection.execute(
                {
                    "REPLACE": "REPLACE INTO interview_drafts SELECT * FROM interview_drafts",
                    "INSERT OR REPLACE": "INSERT OR REPLACE INTO interview_drafts SELECT * FROM interview_drafts",
                }[command]
            )
    assert _rows(drafts) == before


def test_same_passphrase_route_restarts_without_source_rows_or_content_key_reads(
    canonical, monkeypatch
):
    case = _case(canonical)
    drafts, _memory, registry, owner, verifier, barrier = case
    directory = drafts._path.parent / "interview-keys"
    secure_private_directory(
        directory, create=True, application_owned=True, synchronize_parents=True
    )
    keys = InterviewPassphraseKeyProtector(directory, lambda: "test-passphrase")
    drafts._protector = keys
    case = drafts, keys, registry, owner, verifier, barrier
    _save(case)
    ref = drafts._key_ref("session-1")
    unrelated = keys.load_or_create("unrelated-session")
    committed = _commit(case, targets=drafts.purge_custody_targets(owner=owner))
    recovery = _recovery(case)
    recovery.fence_server_purge(journal=committed)
    with sqlite3.connect(drafts._path) as connection:
        connection.execute("DELETE FROM interview_drafts")
    replacement = InterviewPassphraseKeyProtector(directory, lambda: "test-passphrase")
    recovery._protector = replacement
    for operation in ("load", "load_or_create", "replace"):
        monkeypatch.setattr(
            replacement,
            operation,
            lambda *_args: pytest.fail("content key read/creation during recovery"),
        )
    recovery.destroy_server_purge_drafts(journal=committed)
    recovery.destroy_server_purge_drafts(journal=committed)
    assert not keys._protector(ref)._path.exists()
    assert keys.load("unrelated-session") == unrelated
    assert (
        registry.receipt_protector.open(
            registry.state_repository.get_personal_context_purge_journal(
                binding=barrier.binding
            ),
            binding=barrier.binding,
        )
        == committed
    )


@pytest.mark.parametrize("boundary", ["inventory", "fence", "rowless_retry"])
def test_recorded_native_custody_cannot_be_disguised_as_memory(
    canonical, monkeypatch, boundary
):
    from Tests.Personal_Context.test_key_protector import SecureKeyring
    from tldw_chatbook.Personal_Context.key_protector import KeyringProfileKeyProtector
    from tldw_chatbook.Personal_Context.purge_models import (
        PersonalContextPurgeCustodyTarget,
    )

    case = _case(canonical)
    drafts, _memory, registry, owner, verifier, barrier = case
    backend = SecureKeyring()
    keys = KeyringProfileKeyProtector(backend)
    drafts._protector = keys
    case = drafts, keys, registry, owner, verifier, barrier
    _save(case)
    ref = drafts._key_ref("session-1")
    original = dict(backend.values)
    material = keys.load(ref)
    with sqlite3.connect(drafts._path) as connection:
        protector_id = connection.execute(
            "SELECT key_protector_id FROM interview_drafts"
        ).fetchone()[0]
    target = PersonalContextPurgeCustodyTarget(
        "interview",
        owner,
        session_id="session-1",
        key_reference=ref,
        key_protector_id=protector_id,
    )
    replacement = InMemoryProfileKeyProtector()
    replacement.replace(ref, material)
    if boundary == "inventory":
        drafts._protector = replacement
        with pytest.raises(PurgeJournalError):
            drafts.purge_custody_targets(owner=owner)
    else:
        committed = _commit(case, targets=(target,))
        recovery = _recovery(case)
        recovery._protector = replacement
        if boundary == "rowless_retry":
            with sqlite3.connect(drafts._path) as connection:
                connection.execute("DELETE FROM interview_drafts")
        with pytest.raises(ProfileLockedError, match="interview_key_custody_unproven"):
            recovery.fence_server_purge(journal=committed)
    assert backend.values == original
    assert replacement.load(ref) == material


@pytest.mark.parametrize("failure", [1, "full"])
def test_forward_custody_migration_rolls_back_on_durability_failure(
    canonical, monkeypatch, failure
):
    from Tests.Personal_Context.test_purge_cleanup import FaultConnection

    case = _case(canonical)
    drafts, keys, registry, owner, _verifier, _barrier = case
    _legacy_store(case)
    before = _rows(drafts)
    real_connect = InterviewDraftRepository._connect
    state = {"begins": 0, "commits": 0}
    with monkeypatch.context() as failed:
        failed.setattr(
            InterviewDraftRepository,
            "_connect",
            lambda self: FaultConnection(real_connect(self), state, failure=failure),
        )
        with pytest.raises((sqlite3.OperationalError, PurgeJournalError)):
            InterviewDraftRepository(
                drafts._path,
                key_protector=keys,
                clock=lambda: NOW,
                owner=owner,
                generation=0,
                lifecycle=registry.lifecycle,
                identity_provider=drafts._identity_provider,
            )
    assert _rows(drafts) == before
    with sqlite3.connect(drafts._path) as connection:
        assert connection.execute(
            "SELECT version FROM interview_draft_schema"
        ).fetchone() == (1,)
        assert "key_reference" not in {
            row[1] for row in connection.execute("PRAGMA table_info(interview_drafts)")
        }
    reopened = InterviewDraftRepository(
        drafts._path,
        key_protector=keys,
        clock=lambda: NOW,
        owner=owner,
        generation=0,
        lifecycle=registry.lifecycle,
        identity_provider=drafts._identity_provider,
    )
    assert reopened.load("session-1").payload == {"answer": "private"}


@given(
    session=st.text(
        alphabet="abcdefghijklmnopqrstuvwxyz0123456789-_", min_size=1, max_size=128
    ),
    identity=st.binary(min_size=32, max_size=32),
)
def test_session_custody_target_roundtrips_and_rejects_arbitrary_addresses(
    session, identity
):
    from tldw_chatbook.Personal_Context.purge_models import (
        PersonalContextOwner,
        PersonalContextPurgeCustodyTarget,
        interview_session_key_reference,
    )

    owner = PersonalContextOwner(
        "/private/tmp/disposable-interview-owner/profile.db", "profile"
    )
    target = PersonalContextPurgeCustodyTarget(
        "interview",
        owner,
        session_id=session,
        key_reference=interview_session_key_reference(owner, session),
        key_protector_id="profile-key-memory-v1:" + identity.hex(),
    )
    assert replace(target) == target
    with pytest.raises(ValueError):
        replace(
            target,
            key_reference="personal-context-interview:" + "f" * 64,
            custody_reference="",
        )
