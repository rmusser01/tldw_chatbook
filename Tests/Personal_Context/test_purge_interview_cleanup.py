"""Interview draft cleanup uses the committed owner, not a session-id guess."""

from __future__ import annotations

import sqlite3
import subprocess
import sys
import threading
import types
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from contextlib import contextmanager
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest

from Tests.Personal_Context.test_purge_bootstrap import installation as _installation
from Tests.Personal_Context.test_purge_cleanup import FaultConnection
from Tests.Personal_Context.test_purge_cleanup import canonical as _canonical
from Tests.Personal_Context.test_purge_journal import binding, journal, receipt
from tldw_chatbook.Personal_Context import interview_launch
from tldw_chatbook.Personal_Context.interview_draft_repository import (
    InterviewDraftRepository,
)
from tldw_chatbook.Personal_Context.key_protector import (
    InMemoryProfileKeyProtector,
    InterviewPassphraseKeyProtector,
    KeyringProfileKeyProtector,
    ProfileLockedError,
)
from tldw_chatbook.Personal_Context.lifecycle import (
    PersonalContextLifecycle,
    PersonalContextLifecycleBusy,
)
from tldw_chatbook.Personal_Context.purge_inventory import complete_purge_inventory
from tldw_chatbook.Personal_Context.purge_journal import (
    PurgeJournalError,
    PurgeJournalVerifier,
)
from tldw_chatbook.Personal_Context.purge_models import (
    PersonalContextOwner,
    PersonalContextPurgeCustodyTarget,
)
from tldw_chatbook.Personal_Context.repository import PersonalContextRepository

canonical = _canonical
installation = _installation
NOW = datetime(2026, 9, 26, 12, tzinfo=UTC)


def _case(canonical):
    profile, service, registry, _keys, _record = canonical
    manifest = service.get_manifest()
    owner = PersonalContextOwner(str(profile.db_path), manifest.profile_id)
    path = profile.db_path.with_name("tldw_chatbook_personal_context_interviews.db")
    keys = InMemoryProfileKeyProtector()
    drafts = InterviewDraftRepository(
        path,
        key_protector=keys,
        clock=lambda: NOW,
        owner=owner,
        generation=manifest.purge_generation,
        lifecycle=registry.lifecycle,
        identity_provider=lambda: (
            service.get_manifest().profile_id,
            service.get_manifest().purge_generation,
        ),
    )
    link = replace(
        binding(profile.db_path, profile=owner.profile_id),
        linked_generation=manifest.purge_generation,
    )
    verifier = PurgeJournalVerifier(
        lifecycle=registry.lifecycle, receipt_protector=registry.receipt_protector
    )
    return drafts, keys, registry, owner, verifier, receipt(link)


def _commit(case, *, targets=(), complete=True):
    _drafts, _keys, registry, owner, _verifier, barrier = case
    base = journal(barrier, complete=True)
    value = replace(base, custody_targets=base.custody_targets + targets)
    with registry.lifecycle.mutation(owner):
        registry.state_repository.begin_personal_context_purge(
            barrier,
            sealed_journal=registry.receipt_protector.seal(
                journal(barrier), create=True
            ),
        )
        if complete:
            registry.state_repository.complete_personal_context_purge_inventory(
                receipt=barrier,
                sealed_journal=registry.receipt_protector.seal(value),
            )
    return value


def _recovery(case):
    drafts, keys, registry, owner, verifier, _barrier = case
    return InterviewDraftRepository.for_server_purge(
        drafts._path,
        key_protector=keys,
        owner=owner,
        lifecycle=registry.lifecycle,
        journal_verifier=verifier,
    )


def test_native_interview_ordinary_save_load_and_delete_still_work(canonical):
    from Tests.Personal_Context.test_key_protector import SecureKeyring

    original, _memory, registry, owner, _verifier, _barrier = _case(canonical)
    keys = KeyringProfileKeyProtector(SecureKeyring())
    drafts = InterviewDraftRepository(
        original._path,
        key_protector=keys,
        clock=lambda: NOW,
        owner=owner,
        generation=0,
        lifecycle=registry.lifecycle,
        identity_provider=original._identity_provider,
    )
    for session in ("removed", "kept"):
        drafts.save(session, {"answer": session}, expires_at=NOW + timedelta(days=1))
    kept = keys.load(drafts._key_ref("kept"))
    assert drafts.load("removed").payload == {"answer": "removed"}
    drafts.delete("removed")
    assert drafts.load("removed") is None
    assert drafts.load("kept").payload == {"answer": "kept"}
    assert keys.load(drafts._key_ref("kept")) == kept


@pytest.mark.parametrize("route", ["original", "same_config_store", "default_alias"])
@pytest.mark.parametrize(
    "boundary", ["inventory", "composed_inventory", "fence", "sweep"]
)
def test_native_interview_custody_refuses_before_io_or_source_loss(
    canonical, monkeypatch, route, boundary
):
    from Tests.Personal_Context.test_key_protector import SecureKeyring
    from tldw_chatbook.Personal_Context import key_protector as keys_module

    case = _case(canonical)
    drafts, _memory, registry, owner, verifier, barrier = case
    monkeypatch.setattr(keys_module, "is_secure_keyring_backend", lambda _backend: True)
    backend = SecureKeyring()
    keys = KeyringProfileKeyProtector(backend)
    drafts._protector = keys
    case = drafts, keys, registry, owner, verifier, barrier
    drafts.save(
        "native-session", {"answer": "keep"}, expires_at=NOW + timedelta(days=1)
    )
    values = backend.values
    original_keys = dict(values)
    targets = (
        PersonalContextPurgeCustodyTarget(
            owner_kind="interview", owner=owner, session_id="native-session"
        ),
    )
    committed = _commit(
        case,
        targets=targets,
        complete=boundary not in ("inventory", "composed_inventory"),
    )
    recovery = _recovery(case)
    if boundary == "sweep":
        # Old committed inventories/fences must not bypass the new refusal.
        with sqlite3.connect(drafts._path) as connection:
            connection.execute(
                "INSERT INTO interview_draft_purge_fence VALUES (1, ?, ?, ?, ?, ?)",
                recovery._purge_identity(committed),
            )
    with sqlite3.connect(drafts._path) as connection:
        original_rows = connection.execute(
            "SELECT * FROM interview_drafts ORDER BY session_id"
        ).fetchall()
        original_fence = connection.execute(
            "SELECT * FROM interview_draft_purge_fence"
        ).fetchall()
    sealed = registry.state_repository.get_personal_context_purge_journal(
        binding=barrier.binding
    )
    if route == "same_config_store":
        keys._keyring = SecureKeyring()
    elif route == "default_alias":
        backend.values = {}
    with monkeypatch.context() as blocked:
        for operation in ("get_password", "set_password", "delete_password"):
            blocked.setattr(
                keys._keyring,
                operation,
                lambda *_args: pytest.fail("native custody I/O"),
            )
        with pytest.raises(ProfileLockedError, match="interview_key_custody_unproven"):
            if boundary == "inventory":
                recovery.purge_custody_targets(owner=owner, generation=0)
            elif boundary == "composed_inventory":
                canonical_recovery = PersonalContextRepository.for_server_purge(
                    owner=owner, lifecycle=registry.lifecycle, journal_verifier=verifier
                )
                complete_purge_inventory(
                    barrier, canonical=canonical_recovery, interviews=recovery
                )
            elif boundary == "fence":
                recovery.fence_server_purge(journal=committed)
            else:
                recovery.destroy_server_purge_drafts(journal=committed)
    with sqlite3.connect(drafts._path) as connection:
        assert (
            connection.execute(
                "SELECT * FROM interview_drafts ORDER BY session_id"
            ).fetchall()
            == original_rows
        )
        assert (
            connection.execute("SELECT * FROM interview_draft_purge_fence").fetchall()
            == original_fence
        )
    assert values == original_keys
    assert (
        registry.state_repository.get_personal_context_purge_journal(
            binding=barrier.binding
        )
        == sealed
    )


def test_held_interview_save_cannot_recreate_draft(canonical):
    case = _case(canonical)
    drafts, keys, _registry, owner, _verifier, _barrier = case
    generation = 0
    drafts.save(
        "session-1",
        {"answer": "secret"},
        expires_at=NOW + timedelta(days=1),
        owner=owner,
        generation=generation,
    )
    targets = drafts.purge_custody_targets(owner=owner)
    committed = _commit(case, targets=targets)
    recovery = _recovery(case)
    recovery.fence_server_purge(journal=committed)
    recovery.destroy_server_purge_drafts(journal=committed)

    with pytest.raises(ProfileLockedError):
        drafts.save(
            "session-1",
            {"answer": "stale"},
            expires_at=NOW + timedelta(days=1),
            owner=owner,
            generation=generation,
        )
    with (
        pytest.raises(sqlite3.DatabaseError),
        sqlite3.connect(drafts._path) as connection,
    ):
        connection.execute(
            "INSERT INTO interview_drafts(session_id, expires_at, algorithm, nonce, ciphertext, wrapped_dek, key_version) VALUES ('baseline', 'tomorrow', 'x', X'00', X'00', X'00', 1)"
        )
    assert keys.is_empty


def test_interview_session_keys_deleted_before_cleanup_returns(canonical):
    case = _case(canonical)
    drafts, keys, _registry, owner, _verifier, _barrier = case
    drafts.save(
        "session-1",
        {"answer": "secret"},
        expires_at=NOW + timedelta(days=1),
        owner=owner,
        generation=0,
    )
    committed = _commit(case, targets=drafts.purge_custody_targets(owner=owner))
    recovery = _recovery(case)
    recovery.fence_server_purge(journal=committed)
    recovery.destroy_server_purge_drafts(journal=committed)
    recovery.destroy_server_purge_drafts(journal=committed)
    assert keys.is_empty
    with sqlite3.connect(drafts._path) as connection:
        assert (
            connection.execute("SELECT COUNT(*) FROM interview_drafts").fetchone()[0]
            == 0
        )


def test_journal_key_is_deleted_when_its_row_was_already_removed(canonical):
    case = _case(canonical)
    drafts, keys, _registry, owner, _verifier, _barrier = case
    drafts.save(
        "session-1",
        {"answer": "secret"},
        expires_at=NOW + timedelta(days=1),
        owner=owner,
        generation=0,
    )
    committed = _commit(case, targets=drafts.purge_custody_targets(owner=owner))
    recovery = _recovery(case)
    recovery.fence_server_purge(journal=committed)
    with sqlite3.connect(drafts._path) as connection:
        connection.execute(
            "DELETE FROM interview_drafts WHERE session_id = 'session-1'"
        )
    assert keys.is_empty is False
    recovery.destroy_server_purge_drafts(journal=committed)
    assert keys.is_empty


def test_legacy_draft_without_owner_proof_blocks_cleanup(canonical):
    case = _case(canonical)
    drafts, _keys, _registry, _owner, _verifier, _barrier = case
    with sqlite3.connect(drafts._path) as connection:
        connection.execute(
            "INSERT INTO interview_drafts(session_id, expires_at, algorithm, nonce, ciphertext, wrapped_dek, key_version) VALUES ('legacy', 'tomorrow', 'x', X'00', X'00', X'00', 1)"
        )
    committed = _commit(case)
    recovery = _recovery(case)
    with pytest.raises(ProfileLockedError):
        recovery.fence_server_purge(journal=committed)
    with pytest.raises(ProfileLockedError):
        recovery.destroy_server_purge_drafts(journal=committed)
    with sqlite3.connect(drafts._path) as connection:
        assert (
            connection.execute("SELECT * FROM interview_draft_purge_fence").fetchall()
            == []
        )
        assert (
            connection.execute("SELECT COUNT(*) FROM interview_drafts").fetchone()[0]
            == 1
        )


def test_other_profile_drafts_survive_purge(canonical):
    case = _case(canonical)
    drafts, _keys, _registry, owner, _verifier, _barrier = case
    drafts.save(
        "mine",
        {"answer": "remove"},
        expires_at=NOW + timedelta(days=1),
        owner=owner,
        generation=0,
    )
    other = PersonalContextOwner(owner.canonical_db_path, "other-profile")
    other_drafts = InterviewDraftRepository(
        drafts._path,
        key_protector=_keys,
        clock=lambda: NOW,
        owner=other,
        generation=0,
        lifecycle=_registry.lifecycle,
        identity_provider=lambda: (other.profile_id, 0),
    )
    other_drafts.save("other", {"answer": "keep"}, expires_at=NOW + timedelta(days=1))
    other_keys = _keys.load(other_drafts._key_ref("other"))
    committed = _commit(case, targets=drafts.purge_custody_targets(owner=owner))
    recovery = _recovery(case)
    recovery.fence_server_purge(journal=committed)
    recovery.destroy_server_purge_drafts(journal=committed)
    with sqlite3.connect(drafts._path) as connection:
        assert connection.execute(
            "SELECT session_id FROM interview_drafts"
        ).fetchall() == [("other",)]
    assert _keys.load(other_drafts._key_ref("other")) == other_keys


def test_cleanup_pending_key_deletion_failure_is_retryable(canonical, monkeypatch):
    case = _case(canonical)
    drafts, keys, _registry, owner, _verifier, _barrier = case
    drafts.save(
        "session-1",
        {"answer": "secret"},
        expires_at=NOW + timedelta(days=1),
        owner=owner,
        generation=0,
    )
    with sqlite3.connect(drafts._path) as connection:
        connection.execute(
            "UPDATE interview_drafts SET cleanup_pending = 1 WHERE session_id = ?",
            ("session-1",),
        )
    committed = _commit(case, targets=drafts.purge_custody_targets(owner=owner))
    recovery = _recovery(case)
    recovery.fence_server_purge(journal=committed)
    real_delete = keys.delete

    def unavailable(_ref):
        raise RuntimeError("custody unavailable")

    monkeypatch.setattr(keys, "delete", unavailable)
    with pytest.raises(RuntimeError, match="custody unavailable"):
        recovery.destroy_server_purge_drafts(journal=committed)
    with sqlite3.connect(drafts._path) as connection:
        assert connection.execute(
            "SELECT cleanup_pending FROM interview_drafts WHERE session_id = ?",
            ("session-1",),
        ).fetchone() == (1,)
    monkeypatch.setattr(keys, "delete", real_delete)
    recovery.destroy_server_purge_drafts(journal=committed)
    assert keys.is_empty


def test_bound_memory_draft_is_cleared_by_recovery(canonical):
    case = _case(canonical)
    _drafts, _keys, registry, owner, _verifier, _barrier = case
    memory = InterviewDraftRepository.memory_only(
        clock=lambda: NOW,
        owner=owner,
        generation=0,
        lifecycle=registry.lifecycle,
        identity_provider=lambda: (owner.profile_id, 0),
    )
    memory.save(
        "volatile",
        {"answer": "private"},
        expires_at=NOW + timedelta(days=1),
        owner=owner,
        generation=0,
    )
    committed = _commit(case)
    recovery = _recovery(case)
    recovery.fence_server_purge(journal=committed)
    recovery.destroy_server_purge_drafts(journal=committed)
    assert memory._memory == {}


def test_held_key_activation_completes_before_purge_cleanup(canonical, monkeypatch):
    case = _case(canonical)
    drafts, keys, _registry, owner, _verifier, _barrier = case
    entered = threading.Event()
    release = threading.Event()
    real_replace = keys.replace

    def held_replace(ref, material):
        if ref.startswith("personal-context-interview:"):
            entered.set()
            assert release.wait(timeout=5)
        return real_replace(ref, material)

    monkeypatch.setattr(keys, "replace", held_replace)
    with ThreadPoolExecutor(max_workers=2) as pool:
        saving = pool.submit(
            drafts.save,
            "session-1",
            {"answer": "secret"},
            expires_at=NOW + timedelta(days=1),
            owner=owner,
            generation=0,
        )
        assert entered.wait(timeout=5)
        committing = pool.submit(
            lambda: _commit(case, targets=drafts.purge_custody_targets(owner=owner))
        )
        with pytest.raises(TimeoutError):
            committing.result(timeout=0.1)
        release.set()
        saving.result(timeout=5)
        committed = committing.result(timeout=5)
    recovery = _recovery(case)
    recovery.fence_server_purge(journal=committed)
    recovery.destroy_server_purge_drafts(journal=committed)
    assert keys.is_empty


def test_direct_durable_construction_requires_owner_binding(tmp_path):
    path = tmp_path / "unbound.db"
    with pytest.raises((ValueError, ProfileLockedError)):
        InterviewDraftRepository(path, key_protector=InMemoryProfileKeyProtector())
    assert not path.exists()


def test_session_reference_is_durable_before_key_activation(canonical, monkeypatch):
    case = _case(canonical)
    drafts, keys, _registry, owner, _verifier, _barrier = case
    real_create = keys.load_or_create
    real_replace = keys.replace
    activated = []

    def check_reference():
        with sqlite3.connect(drafts._path) as connection:
            row = connection.execute(
                "SELECT owner_profile_id, cleanup_pending FROM interview_drafts "
                "WHERE session_id = 'reserved'"
            ).fetchone()
            assert row == (owner.profile_id, 1)
            assert connection.execute("PRAGMA integrity_check").fetchone() == ("ok",)
        activated.append(True)

    def create(ref):
        check_reference()
        return real_create(ref)

    def replace_key(ref, material):
        check_reference()
        real_replace(ref, material)

    monkeypatch.setattr(keys, "load_or_create", create)
    monkeypatch.setattr(keys, "replace", replace_key)
    drafts.save("reserved", {"answer": "private"}, expires_at=NOW + timedelta(days=1))
    assert activated == [True]


def test_tampered_owner_metadata_cannot_hide_a_draft_from_inventory(canonical):
    case = _case(canonical)
    drafts, _keys, _registry, owner, _verifier, _barrier = case
    drafts.save("session-1", {"answer": "secret"}, expires_at=NOW + timedelta(days=1))
    with sqlite3.connect(drafts._path) as connection:
        connection.execute(
            "UPDATE interview_drafts SET owner_profile_id = 'other-profile'"
        )
    with pytest.raises(ProfileLockedError):
        drafts.purge_custody_targets(owner=owner)


def test_missing_current_schema_guard_is_not_silently_repaired(canonical):
    case = _case(canonical)
    drafts, _keys, _registry, _owner, _verifier, _barrier = case
    with sqlite3.connect(drafts._path) as connection:
        connection.execute("DROP TRIGGER interview_purge_drafts_insert")
    with pytest.raises(ProfileLockedError):
        drafts.save(
            "session-1", {"answer": "secret"}, expires_at=NOW + timedelta(days=1)
        )


def test_launch_probe_and_construction_keep_owner_admission(canonical, monkeypatch):
    case = _case(canonical)
    _profile, service, _registry, _keys, _record = canonical
    owner = case[3]
    entered = threading.Event()
    release = threading.Event()

    class HeldProtector(InMemoryProfileKeyProtector):
        def load_or_create(self, ref):
            entered.set()
            assert release.wait(timeout=30)
            return super().load_or_create(ref)

    monkeypatch.setattr(interview_launch, "KeyringProfileKeyProtector", HeldProtector)
    with ThreadPoolExecutor(max_workers=2) as pool:
        constructing = pool.submit(interview_launch._draft_repository, service)
        assert entered.wait(timeout=30)
        try:
            contender = PersonalContextLifecycle(
                state_repository=_registry.state_repository, timeout=0
            )
            with pytest.raises(PersonalContextLifecycleBusy), contender.mutation(owner):
                pass
        finally:
            release.set()
        assert constructing.result(timeout=30).is_memory_only is False


def test_real_passphrase_session_publication_and_cleanup(canonical):
    case = list(_case(canonical))
    drafts, _keys, registry, owner, _verifier, _barrier = case
    from tldw_chatbook.Utils.private_paths import secure_private_directory

    directory = drafts._path.parent / "interview-keys"
    secure_private_directory(
        directory, create=True, application_owned=True, synchronize_parents=True
    )
    keys = InterviewPassphraseKeyProtector(
        directory, lambda: "disposable-draft-passphrase"
    )
    drafts._protector = keys
    case[1] = keys
    drafts.save("session-1", {"answer": "private"}, expires_at=NOW + timedelta(days=1))
    assert drafts.load("session-1").payload == {"answer": "private"}
    committed = _commit(case, targets=drafts.purge_custody_targets(owner=owner))
    recovery = _recovery(case)
    recovery.fence_server_purge(journal=committed)
    recovery.destroy_server_purge_drafts(journal=committed)
    assert list(directory.iterdir()) == []
    assert (
        registry.receipt_protector.open(
            registry.state_repository.get_personal_context_purge_journal(
                binding=committed.receipt.binding
            ),
            binding=committed.receipt.binding,
        )
        == committed
    )


@pytest.mark.parametrize("failure", [1, 2, 3, "full"])
def test_control_commit_failure_is_retryable_without_losing_key_inventory(
    canonical, monkeypatch, failure
):
    case = _case(canonical)
    drafts, keys, _registry, owner, _verifier, _barrier = case
    drafts.save("session-1", {"answer": "private"}, expires_at=NOW + timedelta(days=1))
    committed = _commit(case, targets=drafts.purge_custody_targets(owner=owner))
    recovery = _recovery(case)
    original = recovery._connect
    state = {"commits": 0, "begins": 0}
    monkeypatch.setattr(
        recovery,
        "_connect",
        lambda **kwargs: FaultConnection(original(**kwargs), state, failure=failure),
    )
    with pytest.raises((ProfileLockedError, sqlite3.OperationalError)):
        recovery.fence_server_purge(journal=committed)
        recovery.destroy_server_purge_drafts(journal=committed)
    with sqlite3.connect(drafts._path) as connection:
        assert connection.execute(
            "SELECT COUNT(*) FROM interview_drafts"
        ).fetchone() == (1,)
    assert keys.is_empty is (failure == 3)
    monkeypatch.setattr(recovery, "_connect", original)
    recovery.fence_server_purge(journal=committed)
    recovery.destroy_server_purge_drafts(journal=committed)
    assert keys.is_empty


@pytest.mark.parametrize("published", [False, True])
def test_failed_session_key_publication_keeps_pending_owner_reference(
    canonical, monkeypatch, published
):
    case = _case(canonical)
    drafts, keys, _registry, owner, _verifier, _barrier = case
    real_replace = keys.replace

    def failing_replace(ref, material):
        if published:
            real_replace(ref, material)
        raise RuntimeError("injected publication failure")

    monkeypatch.setattr(keys, "replace", failing_replace)
    with pytest.raises(RuntimeError, match="publication failure"):
        drafts.save(
            "session-1", {"answer": "private"}, expires_at=NOW + timedelta(days=1)
        )
    with sqlite3.connect(drafts._path) as connection:
        assert connection.execute(
            "SELECT owner_profile_id, cleanup_pending FROM interview_drafts"
        ).fetchone() == (owner.profile_id, 1)
    assert drafts.load("session-1") is None
    if not published:
        with pytest.raises(ProfileLockedError):
            drafts.purge_custody_targets(owner=owner)
        assert keys.is_empty
        return
    committed = _commit(case, targets=drafts.purge_custody_targets(owner=owner))
    recovery = _recovery(case)
    recovery.fence_server_purge(journal=committed)
    recovery.destroy_server_purge_drafts(journal=committed)
    assert keys.is_empty


@pytest.mark.parametrize("damage", ["uncommitted", "incomplete", "receipt", "custody"])
def test_unproven_journal_cannot_fence_or_delete_drafts(canonical, damage):
    case = _case(canonical)
    drafts, keys, registry, owner, _verifier, barrier = case
    drafts.save("session-1", {"answer": "private"}, expires_at=NOW + timedelta(days=1))
    targets = drafts.purge_custody_targets(owner=owner)
    value = replace(
        journal(barrier, complete=True),
        custody_targets=journal(barrier, complete=True).custody_targets + targets,
    )
    if damage != "uncommitted":
        value = _commit(case, targets=targets, complete=damage != "incomplete")
    if damage == "receipt":
        value = replace(value, receipt=replace(value.receipt, server_cursor=99))
    elif damage == "custody":
        registry.receipt_protector._protector.delete(
            registry.receipt_protector.key_reference(barrier.binding)
        )
    before = keys.load(drafts._key_ref("session-1"))
    with pytest.raises(ProfileLockedError):
        _recovery(case).fence_server_purge(journal=value)
    with sqlite3.connect(drafts._path) as connection:
        assert connection.execute(
            "SELECT COUNT(*) FROM interview_drafts"
        ).fetchone() == (1,)
        assert connection.execute(
            "SELECT COUNT(*) FROM interview_draft_purge_fence"
        ).fetchone() == (0,)
    assert keys.load(drafts._key_ref("session-1")) == before


@pytest.mark.parametrize("memory", [False, True])
def test_worker_held_before_admission_cannot_save_after_purge(
    canonical, monkeypatch, memory
):
    case = _case(canonical)
    drafts, keys, registry, owner, _verifier, _barrier = case
    if memory:
        drafts = InterviewDraftRepository.memory_only(
            clock=lambda: NOW,
            owner=owner,
            generation=0,
            lifecycle=registry.lifecycle,
            identity_provider=lambda: (owner.profile_id, 0),
        )
    drafts.save("session-1", {"answer": "private"}, expires_at=NOW + timedelta(days=1))
    targets = drafts.purge_custody_targets(owner=owner)
    entered, release = threading.Event(), threading.Event()
    original = drafts._operation

    @contextmanager
    def held(**binding):
        entered.set()
        assert release.wait(timeout=30)
        with original(**binding):
            yield

    monkeypatch.setattr(drafts, "_operation", held)
    with ThreadPoolExecutor(max_workers=1) as pool:
        saving = pool.submit(
            drafts.save,
            "session-1",
            {"answer": "stale"},
            expires_at=NOW + timedelta(days=1),
            expected_revision=1,
        )
        try:
            assert entered.wait(timeout=30)
            committed = _commit(case, targets=targets)
            recovery = _recovery(case)
            recovery.fence_server_purge(journal=committed)
            recovery.destroy_server_purge_drafts(journal=committed)
        finally:
            release.set()
        with pytest.raises(ProfileLockedError):
            saving.result(timeout=30)
    assert keys.is_empty
    assert drafts._memory == {}


@pytest.mark.parametrize("recursive", [False, True])
def test_sql_replacement_cannot_substitute_draft_purge_fence(canonical, recursive):
    case = _case(canonical)
    committed = _commit(case)
    recovery = _recovery(case)
    recovery.fence_server_purge(journal=committed)
    with sqlite3.connect(recovery._path) as connection:
        connection.execute(f"PRAGMA recursive_triggers = {int(recursive)}")
        before = connection.execute(
            "SELECT * FROM interview_draft_purge_fence"
        ).fetchone()
        with pytest.raises(sqlite3.DatabaseError, match="purge_fenced"):
            connection.execute(
                "INSERT OR REPLACE INTO interview_draft_purge_fence VALUES (1, ?, ?, ?, ?, ?)",
                before[1:],
            )


def test_actual_baseline_draft_writer_is_refused_by_persistent_fence(
    canonical, monkeypatch
):
    case = _case(canonical)
    drafts = case[0]
    source = subprocess.run(
        [
            "git",
            "show",
            "fa272a9cc897801ec179d92ac71756207ec5a21d:tldw_chatbook/Personal_Context/interview_draft_repository.py",
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    module = types.ModuleType("tldw_chatbook.Personal_Context._baseline_drafts")
    monkeypatch.setitem(sys.modules, module.__name__, module)
    # Execute only the fixed local BASE blob to test the actual old SQL writer.
    exec(compile(source, "<baseline interview drafts>", "exec"), module.__dict__)  # noqa: S102
    stale = module.InterviewDraftRepository(
        drafts._path, key_protector=InMemoryProfileKeyProtector(), clock=lambda: NOW
    )
    committed = _commit(case)
    recovery = _recovery(case)
    recovery.fence_server_purge(journal=committed)
    recovery.destroy_server_purge_drafts(journal=committed)
    with pytest.raises(sqlite3.DatabaseError, match="purge_fenced"):
        stale.save("baseline", {"answer": "stale"}, expires_at=NOW + timedelta(days=1))
    with sqlite3.connect(drafts._path) as connection:
        assert connection.execute(
            "SELECT COUNT(*) FROM interview_drafts"
        ).fetchone() == (0,)


def test_key_deletion_runs_after_durable_fence_outside_sql(canonical, monkeypatch):
    case = _case(canonical)
    drafts, keys, _registry, owner, _verifier, _barrier = case
    drafts.save("session-1", {"answer": "private"}, expires_at=NOW + timedelta(days=1))
    committed = _commit(case, targets=drafts.purge_custody_targets(owner=owner))
    real_delete = keys.delete

    def checked_delete(ref):
        with sqlite3.connect(drafts._path, timeout=0) as connection:
            connection.execute("BEGIN IMMEDIATE")
            assert connection.execute(
                "SELECT target_generation FROM interview_draft_purge_fence"
            ).fetchone() == (committed.receipt.purge_generation,)
        real_delete(ref)

    monkeypatch.setattr(keys, "delete", checked_delete)
    recovery = _recovery(case)
    recovery.fence_server_purge(journal=committed)
    recovery.destroy_server_purge_drafts(journal=committed)
    assert keys.is_empty


def test_recovery_can_inventory_after_pending_journal_admission(canonical):
    case = _case(canonical)
    drafts, _keys, _registry, owner, _verifier, _barrier = case
    drafts.save("session-1", {"answer": "private"}, expires_at=NOW + timedelta(days=1))
    expected = drafts.purge_custody_targets(owner=owner)
    _commit(case, complete=False)
    assert _recovery(case).purge_custody_targets(owner=owner, generation=0) == expected
    with pytest.raises(ProfileLockedError):
        drafts.load("session-1")


def test_recovery_inventory_without_a_durable_draft_store_does_not_create_it(canonical):
    case = _case(canonical)
    drafts, _keys, _registry, owner, _verifier, _barrier = case
    # This disposable installation has never saved a durable session or key.
    drafts._path.unlink()
    recovery = _recovery(case)
    assert recovery.purge_custody_targets(owner=owner, generation=0) == ()
    assert not drafts._path.exists()


@pytest.mark.parametrize("suffix", ["-wal", "-shm", "-journal"])
def test_missing_draft_store_with_sidecar_is_not_an_empty_inventory(canonical, suffix):
    case = _case(canonical)
    drafts, _keys, _registry, owner, _verifier, _barrier = case
    drafts._path.unlink()
    sidecar = drafts._path.with_name(drafts._path.name + suffix)
    sidecar.write_bytes(b"unresolved durable session state")
    with pytest.raises(PurgeJournalError):
        _recovery(case).purge_custody_targets(owner=owner, generation=0)
    assert not drafts._path.exists()
    assert sidecar.read_bytes() == b"unresolved durable session state"


@pytest.mark.parametrize("alias_kind", ["symlink", "dotdot"])
def test_recovery_path_alias_cannot_change_session_key_reference(canonical, alias_kind):
    case = _case(canonical)
    drafts, keys, registry, owner, verifier, _barrier = case
    drafts.save("session-1", {"answer": "private"}, expires_at=NOW + timedelta(days=1))
    committed = _commit(case, targets=drafts.purge_custody_targets(owner=owner))
    if alias_kind == "symlink":
        alias = drafts._path.parent / "draft-recovery-alias"
        alias.symlink_to(drafts._path.parent, target_is_directory=True)
    else:
        alias = drafts._path.parent / "unused-component" / ".."
    recovery = InterviewDraftRepository.for_server_purge(
        alias / drafts._path.name,
        key_protector=keys,
        owner=owner,
        lifecycle=registry.lifecycle,
        journal_verifier=verifier,
    )
    assert recovery._key_ref("session-1") == drafts._key_ref("session-1")
    recovery.fence_server_purge(journal=committed)
    recovery.destroy_server_purge_drafts(journal=committed)
    assert keys.is_empty


def test_local_draft_deletion_verifies_full_before_destroying_key(
    canonical, monkeypatch
):
    drafts, keys, _registry, _owner, _verifier, _barrier = _case(canonical)
    drafts.save("session-1", {"answer": "private"}, expires_at=NOW + timedelta(days=1))
    original = drafts._connect
    state = {"commits": 0, "begins": 0}
    monkeypatch.setattr(
        drafts, "_connect", lambda: FaultConnection(original(), state, failure="full")
    )
    with pytest.raises(ProfileLockedError):
        drafts.delete("session-1")
    assert not keys.is_empty
    assert state["begins"] == 0


def test_save_cannot_reauthenticate_another_profiles_relabelled_draft(canonical):
    case = _case(canonical)
    drafts, keys, registry, owner, _verifier, _barrier = case
    drafts.save("owned", {"answer": "profile A"}, expires_at=NOW + timedelta(days=1))
    original_key = keys.load(drafts._key_ref("owned"))
    service = canonical[1]
    service.remove_local_profile(confirm_only_copy=True)
    manifest = service.start_fresh_profile()
    successor = PersonalContextOwner(owner.canonical_db_path, manifest.profile_id)
    successor_drafts = InterviewDraftRepository(
        drafts._path,
        key_protector=keys,
        clock=lambda: NOW,
        owner=successor,
        generation=manifest.purge_generation,
        lifecycle=registry.lifecycle,
        identity_provider=lambda: (manifest.profile_id, manifest.purge_generation),
    )
    with sqlite3.connect(drafts._path) as connection:
        connection.execute(
            "UPDATE interview_drafts SET owner_profile_id = ?, owner_generation = ? "
            "WHERE session_id = 'owned'",
            (successor.profile_id, manifest.purge_generation),
        )
        before = connection.execute("SELECT * FROM interview_drafts").fetchone()
    with pytest.raises(ProfileLockedError):
        successor_drafts.save(
            "owned",
            {"answer": "profile B"},
            expires_at=NOW + timedelta(days=1),
            expected_revision=1,
        )
    with sqlite3.connect(drafts._path) as connection:
        assert connection.execute("SELECT * FROM interview_drafts").fetchone() == before
    assert keys.load(drafts._key_ref("owned")) == original_key
    with pytest.raises(PurgeJournalError):
        _recovery(case).purge_custody_targets(owner=owner, generation=0)
