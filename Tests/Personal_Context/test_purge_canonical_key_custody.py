"""Canonical purge must retire the recorded custody, never a guessed address."""

from __future__ import annotations

import hashlib
import os
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace

import pytest

from Tests.Personal_Context.test_key_protector import SecureKeyring
from Tests.Personal_Context.test_purge_bootstrap import (
    installation as _installation_fixture,
)
from Tests.Personal_Context.test_purge_journal import binding, journal, receipt
from tldw_chatbook.Personal_Context import repository as repository_module
from tldw_chatbook.Personal_Context.interview_draft_repository import (
    InterviewDraftRepository,
)
from tldw_chatbook.Personal_Context.key_protector import (
    InMemoryProfileKeyProtector,
    KeyringProfileKeyProtector,
    PassphraseProfileKeyProtector,
    ProfileKeyMaterial,
    ProfileLockedError,
)
from tldw_chatbook.Personal_Context.lifecycle import (
    PersonalContextLifecycle,
    PersonalContextLifecycleBusy,
)
from tldw_chatbook.Personal_Context.purge_inventory import complete_purge_inventory
from tldw_chatbook.Personal_Context.purge_journal import PurgeJournalVerifier
from tldw_chatbook.Personal_Context.recovery import recovery_adapters
from tldw_chatbook.Personal_Context.repository import (
    SCHEMA_VERSION,
    PersonalContextRepository,
    RepositorySchemaError,
)
from tldw_chatbook.Personal_Context.service import PersonalContextService

installation = _installation_fixture


@pytest.fixture
def source(installation):
    path, registry, keys = installation
    repository = PersonalContextRepository(path, key_protector=keys)
    service = PersonalContextService(repository)
    manifest = service.create_profile()
    return repository, service, registry, keys, manifest


def _metadata(path):
    with closing(sqlite3.connect(path)) as connection:
        return connection.execute(
            "SELECT key_reference, key_protector_id FROM canonical_key_custody"
        ).fetchone()


def _v9(path):
    with sqlite3.connect(path) as connection:
        connection.execute("DROP TABLE IF EXISTS canonical_key_custody")
        connection.execute("UPDATE personal_context_schema SET version = 9")


def _version(path):
    with closing(sqlite3.connect(path)) as connection:
        return connection.execute(
            "SELECT version FROM personal_context_schema"
        ).fetchone()[0]


def _pending(source, *, complete=True):
    repository, _service, registry, _keys, manifest = source
    barrier = receipt(
        replace(
            binding(repository.db_path, profile=manifest.profile_id),
            linked_generation=manifest.purge_generation,
        )
    )
    verifier = PurgeJournalVerifier(
        lifecycle=registry.lifecycle, receipt_protector=registry.receipt_protector
    )
    recovery = PersonalContextRepository.for_server_purge(
        owner=barrier.binding.owner,
        lifecycle=registry.lifecycle,
        journal_verifier=verifier,
    )
    service = PersonalContextService(recovery)
    with registry.lifecycle.mutation(barrier.binding.owner):
        registry.state_repository.begin_personal_context_purge(
            barrier,
            sealed_journal=registry.receipt_protector.seal(
                journal(barrier), create=True
            ),
        )
    value = None
    if complete:
        drafts = InterviewDraftRepository.for_server_purge(
            repository.db_path.with_name(
                "tldw_chatbook_personal_context_interviews.db"
            ),
            owner=barrier.binding.owner,
            lifecycle=registry.lifecycle,
            journal_verifier=verifier,
            key_protector=InMemoryProfileKeyProtector(),
        )
        value = complete_purge_inventory(barrier, canonical=recovery, interviews=drafts)
    return barrier, value, recovery, service


def test_fresh_lexical_alias_uses_the_canonical_custody_address(installation):
    path, _registry, keys = installation
    (path.parent / "alias").mkdir(mode=0o700)
    alias = path.parent / "alias" / ".." / path.name
    original = PersonalContextRepository(alias, key_protector=keys)
    manifest = PersonalContextService(original).create_profile()
    reopened = PersonalContextRepository(path, key_protector=keys)
    assert reopened.get_manifest() == manifest
    address = _metadata(path)[0]
    for owner in (original, reopened):
        with owner._operation():
            assert owner._checked_key_account(owner._require_keys()) == address


def test_canonical_custody_is_recorded_without_key_material(source):
    repository, _service, _registry, keys, _manifest = source
    reference, protector_id = _metadata(repository.db_path)
    with repository._operation():
        assert reference == repository._checked_key_account(repository._require_keys())
    assert protector_id.startswith("profile-key-memory-v1:")
    stored = (reference + protector_id).encode()
    material = keys.load(reference)
    assert (
        material.encryption_key not in stored and material.integrity_key not in stored
    )


def test_purge_cannot_erase_an_account_substituted_for_recorded_custody(source):
    repository, _service, _registry, keys, _manifest = source
    barrier, _journal, recovery, _purge_service = _pending(source, complete=False)
    original_custody = recovery.canonical_purge_custody_target(barrier)
    named_account = "personal-context:profile_unsafe_transition"
    named_key = keys.create(named_account)
    original_key = keys.load(original_custody.key_reference)
    with closing(sqlite3.connect(repository.db_path)) as connection, connection:
        connection.execute(
            "UPDATE profile_meta SET key_account = ? WHERE singleton = 1",
            (named_account,),
        )

    with pytest.raises(ProfileLockedError, match="canonical_key_custody_unproven"):
        recovery.canonical_purge_custody_target(barrier)
    assert keys.load(named_account) == named_key
    assert keys.load(original_custody.key_reference) == original_key
    with closing(sqlite3.connect(repository.db_path)) as connection:
        assert connection.execute("SELECT destroyed FROM profile_meta").fetchone() == (0,)
        assert connection.execute("SELECT 1 FROM encrypted_objects LIMIT 1").fetchone()
        assert not connection.execute("SELECT 1 FROM canonical_purge_fence").fetchone()


def _project_incoming_catalog(path, *, version, named, fence, custody):
    with closing(sqlite3.connect(path)) as connection, connection:
        if not custody:
            connection.execute("DROP TABLE canonical_key_custody")
        if not fence:
            for name in repository_module._canonical_purge_triggers():
                connection.execute(f"DROP TRIGGER {name}")  # fixed internal names
            connection.execute("DROP TABLE canonical_purge_fence")
        if not named:
            # DROP COLUMN rewrites the closing whitespace; reproduce the release DDL.
            saved = connection.execute(
                "SELECT singleton, profile_id, purge_generation, destroyed, "
                "current_manifest_version, created_at FROM profile_meta"
            ).fetchone()
            triggers = repository_module._canonical_purge_triggers() if fence else {}
            for name in triggers:
                connection.execute(f"DROP TRIGGER {name}")  # fixed internal names
            connection.execute("DROP TABLE profile_meta")
            connection.execute("""
                CREATE TABLE profile_meta (
        singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
        profile_id TEXT NOT NULL,
        purge_generation INTEGER NOT NULL,
        destroyed INTEGER NOT NULL DEFAULT 0,
        current_manifest_version TEXT NOT NULL,
        created_at TEXT NOT NULL
    )
                """)
            connection.execute("INSERT INTO profile_meta VALUES (1, ?, ?, ?, ?, ?)", saved[1:])
            for sql in triggers.values():
                connection.execute(sql)
        connection.execute(
            "UPDATE personal_context_schema SET version = ?", (version,)
        )


@pytest.mark.parametrize(
    ("version", "named", "fence", "custody"),
    [
        (8, False, False, False),
        (9, True, False, False),
        (9, False, True, False),
        (10, False, True, True),
    ],
    ids=["v8", "dev-v9", "purge-v9", "purge-v10"],
)
def test_canonical_forward_migration_preserves_the_original_key(
    installation, version, named, fence, custody
):
    path, _registry, memory = installation
    protector = memory if named else PassphraseProfileKeyProtector(
        path.with_suffix(".keys"), lambda: "disposable-canonical-key"
    )
    source = PersonalContextRepository(path, key_protector=protector)
    manifest = source.create_provisional_profile()
    address, descriptor = _metadata(path)
    material = protector.load(address)
    _project_incoming_catalog(
        path, version=version, named=named, fence=fence, custody=custody
    )

    reopened = PersonalContextRepository(path, key_protector=protector)
    assert reopened.get_manifest() == manifest
    assert _version(path) == SCHEMA_VERSION
    assert _metadata(path) == (address, descriptor)
    assert protector.load(address) == material
    with closing(sqlite3.connect(path)) as connection:
        assert connection.execute("SELECT key_account FROM profile_meta").fetchone() == (address,)
        with pytest.raises(sqlite3.IntegrityError, match="canonical_key_custody_invalid"):
            connection.execute("DELETE FROM canonical_key_custody")


def test_existing_purge_v10_fence_recovers_without_ordinary_migration(installation):
    path, registry, _ = installation
    protector = PassphraseProfileKeyProtector(
        path.with_suffix(".keys"), lambda: "disposable-canonical-key"
    )
    original = PersonalContextRepository(path, key_protector=protector)
    manifest = original.create_provisional_profile()
    address, _ = _metadata(path)
    _project_incoming_catalog(path, version=10, named=False, fence=True, custody=True)
    barrier, committed, recovery, service = _pending(
        (original, None, registry, protector, manifest)
    )
    recovery.fence_server_purge(journal=committed)

    with pytest.raises(ProfileLockedError, match="personal_context_purge_fenced"):
        PersonalContextRepository(path, key_protector=protector)
    recovery.verify_server_purge_key_custody(journal=committed, key_protector=protector)
    service.apply_confirmed_server_purge(barrier)
    service.delete_confirmed_server_purge_key(barrier, key_protector=protector)

    assert _version(path) == 10
    assert not protector.exists(address)
    with closing(sqlite3.connect(path)) as connection:
        assert connection.execute(
            "SELECT profile_id, target_generation FROM canonical_purge_fence"
        ).fetchone() == (manifest.profile_id, barrier.purge_generation)


def test_ambiguous_v9_catalog_refuses_before_accessing_protected_keys(source):
    repository, _service, _registry, keys, _manifest = source
    path = repository.db_path
    _v9(path)  # Dev key_account plus the P fence is neither released v9.
    before = path.read_bytes()
    keys.calls.clear()
    with pytest.raises(RepositorySchemaError, match="storage catalog"):
        PersonalContextRepository(path, key_protector=keys)
    assert keys.calls == []
    assert path.read_bytes() == before


def test_backup_catalog_accepts_combined_storage_without_discarding_a_fence(source):
    repository, _service, _registry, _keys, _manifest = source
    adapter, = recovery_adapters()
    assert adapter.validate(repository.db_path) == ()
    _barrier, committed, recovery, _service = _pending(source)
    recovery.fence_server_purge(journal=committed)
    assert adapter.validate(repository.db_path) == ("personal_context_purge_fenced",)


def test_exact_named_custody_is_verified_and_deleted_without_key_load(source, monkeypatch):
    repository, _service, _registry, keys, _manifest = source
    address, _ = _metadata(repository.db_path)
    assert address != repository._profile_ref
    foreign = keys.create("personal-context:profile_other_fixture")
    barrier, committed, recovery, service = _pending(source)
    target = next(item for item in committed.custody_targets if item.owner_kind == "canonical")
    assert target.key_reference == address

    with monkeypatch.context() as patch:
        patch.setattr(keys, "load", lambda ref: pytest.fail(f"Unexpected key read: {ref}"))
        recovery.verify_server_purge_key_custody(journal=committed, key_protector=keys)
        service.apply_confirmed_server_purge(barrier)
        service.delete_confirmed_server_purge_key(barrier, key_protector=keys)

    assert not keys.exists(address)
    assert keys.load("personal-context:profile_other_fixture") == foreign


def _make_fixed_legacy_source(repository, keys, *, version=9):
    path = repository.db_path
    current, descriptor = _metadata(path)
    address = repository._profile_ref
    if current != address:
        keys.replace(address, keys.load(current))
        keys.delete(current)
    _project_incoming_catalog(
        path, version=version, named=False, fence=True, custody=False
    )
    if version == 10:
        with closing(sqlite3.connect(path)) as connection, connection:
            connection.execute(repository_module._CANONICAL_KEY_CUSTODY_SCHEMA)
            for sql in repository_module._canonical_key_custody_triggers().values():
                connection.execute(sql)
            connection.execute(
                "INSERT INTO canonical_key_custody VALUES (1, ?, ?)",
                (address, descriptor),
            )


def test_v9_upgrade_authenticates_existing_keys_before_binding(source):
    repository, _service, _registry, keys, manifest = source
    _make_fixed_legacy_source(repository, keys)
    reopened = PersonalContextRepository(repository.db_path, key_protector=keys)
    assert reopened.get_manifest() == manifest
    assert _version(repository.db_path) == SCHEMA_VERSION
    assert _metadata(repository.db_path)[0] == repository._profile_ref


def test_v9_wrong_material_does_not_create_provenance(source):
    repository, _service, _registry, keys, _manifest = source
    _make_fixed_legacy_source(repository, keys)
    keys.replace(repository._profile_ref, ProfileKeyMaterial(b"a" * 32, b"b" * 32))
    with pytest.raises(ProfileLockedError):
        PersonalContextRepository(repository.db_path, key_protector=keys)
    assert _version(repository.db_path) == 9
    with closing(sqlite3.connect(repository.db_path)) as connection:
        assert not connection.execute(
            "SELECT 1 FROM sqlite_master WHERE name = 'canonical_key_custody'"
        ).fetchone()


def test_legacy_alias_custody_is_not_silently_readdressed(source):
    repository, _service, _registry, keys, _manifest = source
    _make_fixed_legacy_source(repository, keys)
    (repository.db_path.parent / "alias").mkdir(mode=0o700)
    alias = repository.db_path.parent / "alias" / ".." / repository.db_path.name
    old_reference = (
        "personal-context:"
        + hashlib.sha256(os.fsencode(str(alias.absolute()))).hexdigest()
    )
    material = keys.load(repository._profile_ref)
    keys.replace(old_reference, material)
    keys.delete(repository._profile_ref)
    with pytest.raises(ProfileLockedError):
        PersonalContextRepository(alias, key_protector=keys)
    assert keys.load(old_reference) == material and _version(repository.db_path) == 9


def test_legacy_removed_owner_cannot_guess_former_backend(source):
    repository, _service, _registry, keys, _manifest = source
    repository.destroy_profile_content()
    _project_incoming_catalog(
        repository.db_path, version=9, named=False, fence=True, custody=False
    )
    with pytest.raises(ProfileLockedError):
        PersonalContextRepository(repository.db_path, key_protector=keys)
    assert _version(repository.db_path) == 9


def test_changed_protector_refuses_before_loading_or_creating(source):
    repository, _service, _registry, _keys, _manifest = source
    replacement = InMemoryProfileKeyProtector()
    replacement.load_or_create = replacement.load = lambda _ref: pytest.fail("key I/O")
    with pytest.raises(ProfileLockedError):
        PersonalContextRepository(repository.db_path, key_protector=replacement)


@pytest.mark.parametrize(
    "statement",
    [
        "UPDATE canonical_key_custody SET key_protector_id = 'other'",
        "DELETE FROM canonical_key_custody",
        "INSERT OR REPLACE INTO canonical_key_custody VALUES (1, 'other', 'other')",
    ],
)
def test_custody_binding_cannot_be_replaced_by_sql(source, statement):
    repository = source[0]
    before = _metadata(repository.db_path)
    with (
        sqlite3.connect(repository.db_path) as connection,
        pytest.raises(sqlite3.IntegrityError),
    ):
        connection.execute(statement)
    assert _metadata(repository.db_path) == before


def test_inventory_binds_recorded_custody_without_content_key_io(source, monkeypatch):
    repository, _service, registry, keys, _manifest = source
    for method in ("load", "load_or_create", "replace", "delete"):
        monkeypatch.setattr(keys, method, lambda *_args: pytest.fail("content key I/O"))
    barrier, value, _recovery, _service = _pending(source)
    target = next(t for t in value.custody_targets if t.owner_kind == "canonical")
    assert (target.key_reference, target.key_protector_id) == _metadata(
        repository.db_path
    )
    assert (
        registry.receipt_protector.open(
            registry.state_repository.get_personal_context_purge_journal(
                binding=barrier.binding
            ),
            binding=barrier.binding,
        )
        == value
    )


@pytest.mark.parametrize("backend", ["memory", "passphrase"])
def test_keyless_cleanup_deletes_only_recorded_custody(
    installation, backend, monkeypatch
):
    path, registry, memory = installation
    keys = (
        memory
        if backend == "memory"
        else PassphraseProfileKeyProtector(
            path.with_suffix(".keys"), lambda: "content-passphrase"
        )
    )
    repository = PersonalContextRepository(path, key_protector=keys)
    original = PersonalContextService(repository)
    manifest = original.create_profile()
    barrier, value, recovery, service = _pending(
        (repository, original, registry, keys, manifest)
    )
    target = next(t for t in value.custody_targets if t.owner_kind == "canonical")
    material = keys.load(target.key_reference)
    if backend != "passphrase":
        keys.replace("keep-unrelated", material)
    for method in ("load", "load_or_create", "replace"):
        monkeypatch.setattr(keys, method, lambda *_args: pytest.fail("content key I/O"))
    service.apply_confirmed_server_purge(barrier)
    service.delete_confirmed_server_purge_key(barrier, key_protector=keys)
    service.delete_confirmed_server_purge_key(barrier, key_protector=keys)
    assert recovery._keys is None and _metadata(path)[0] == target.key_reference
    assert (
        registry.receipt_protector.open(
            registry.state_repository.get_personal_context_purge_journal(
                binding=barrier.binding
            ),
            binding=barrier.binding,
        )
        == value
    )
    monkeypatch.undo()
    with pytest.raises(ProfileLockedError):
        keys.load(target.key_reference)
    if backend != "passphrase":
        assert keys.load("keep-unrelated") == material
    else:
        assert not path.with_suffix(".keys").exists()


def test_key_deletion_requires_canonical_sweep_first(source):
    barrier, _value, _recovery, service = _pending(source)
    with pytest.raises(ProfileLockedError):
        service.delete_confirmed_server_purge_key(barrier, key_protector=source[3])
    assert not source[3].is_empty


@pytest.mark.parametrize("complete", [False, True])
def test_wrong_protector_never_confirms_canonical_key_deletion(source, complete):
    barrier, _value, _recovery, service = _pending(source, complete=complete)
    if complete:
        service.apply_confirmed_server_purge(barrier)
    replacement = InMemoryProfileKeyProtector()
    with pytest.raises(ProfileLockedError):
        service.delete_confirmed_server_purge_key(barrier, key_protector=replacement)
    assert not source[3].is_empty and replacement.is_empty


def test_uncommitted_receipt_does_not_delete_keys(source):
    repository, _service, registry, _keys, manifest = source
    barrier = receipt(
        replace(
            binding(repository.db_path, profile=manifest.profile_id),
            linked_generation=0,
        )
    )
    service = PersonalContextService.for_server_purge(
        owner=barrier.binding.owner,
        lifecycle=registry.lifecycle,
        journal_verifier=PurgeJournalVerifier(
            lifecycle=registry.lifecycle, receipt_protector=registry.receipt_protector
        ),
    )
    with pytest.raises(ProfileLockedError):
        service.delete_confirmed_server_purge_key(barrier, key_protector=source[3])
    assert not source[3].is_empty


def test_key_deletion_failure_keeps_original_receipt_retryable(source, monkeypatch):
    barrier, value, _recovery, service = _pending(source)
    service.apply_confirmed_server_purge(barrier)
    keys, registry = source[3], source[2]
    delete = keys.delete
    monkeypatch.setattr(
        keys,
        "delete",
        lambda _ref: (_ for _ in ()).throw(ProfileLockedError("unavailable")),
    )
    with pytest.raises(ProfileLockedError):
        service.delete_confirmed_server_purge_key(barrier, key_protector=keys)
    assert not keys.is_empty
    monkeypatch.setattr(keys, "delete", delete)
    service.delete_confirmed_server_purge_key(barrier, key_protector=keys)
    assert keys.is_empty
    assert (
        registry.receipt_protector.open(
            registry.state_repository.get_personal_context_purge_journal(
                binding=barrier.binding
            ),
            binding=barrier.binding,
        )
        == value
    )


@pytest.mark.parametrize("operation", ["read", "remove"])
def test_cached_backend_drift_refuses_before_keys_or_content(
    installation, monkeypatch, operation
):
    path, _registry, _memory = installation
    store = SecureKeyring()
    store.keychain = "original-test-store"
    keys = KeyringProfileKeyProtector(store)
    repository = PersonalContextRepository(path, key_protector=keys)
    PersonalContextService(repository).create_profile()
    before = _metadata(path)
    store.keychain = "different-test-store"
    monkeypatch.setattr(store, "get_password", lambda *_args: pytest.fail("key I/O"))
    with pytest.raises(ProfileLockedError):
        (
            repository.get_manifest
            if operation == "read"
            else repository.destroy_profile_content
        )()
    assert _metadata(path) == before
    with closing(sqlite3.connect(path)) as connection:
        assert connection.execute("SELECT destroyed FROM profile_meta").fetchone() == (
            0,
        )


def test_unowned_passphrase_route_refuses_before_sql_or_key_io(
    installation, monkeypatch
):
    path, _registry, _memory = installation
    foreign = path.parent / "unrelated.keys"
    keys = PassphraseProfileKeyProtector(foreign, lambda: "unrelated-passphrase")
    kept = keys.load_or_create("keep-unrelated")
    original = foreign.read_bytes()
    monkeypatch.setattr(keys, "load_or_create", lambda *_args: pytest.fail("key I/O"))
    with pytest.raises(ProfileLockedError):
        PersonalContextRepository(path, key_protector=keys)
    assert not path.exists() and foreign.read_bytes() == original
    assert keys.load("keep-unrelated") == kept


@pytest.mark.parametrize("proof", ["legacy", "different_backend"])
def test_wrong_canonical_inventory_cannot_even_fence_content(source, proof):
    barrier, _value, recovery, service = _pending(source, complete=False)
    target = recovery.canonical_purge_custody_target(barrier)
    changed = replace(
        target,
        custody_reference="",
        key_reference=None if proof == "legacy" else target.key_reference,
        key_protector_id=None
        if proof == "legacy"
        else "profile-key-memory-v1:" + "0" * 64,
    )
    value = journal(barrier, complete=True)
    value = replace(value, custody_targets=(changed,) + value.custody_targets[1:])
    registry = source[2]
    with registry.lifecycle.mutation(barrier.binding.owner):
        registry.state_repository.complete_personal_context_purge_inventory(
            receipt=barrier, sealed_journal=registry.receipt_protector.seal(value)
        )
    with pytest.raises(ProfileLockedError):
        service.apply_confirmed_server_purge(barrier)
    assert not source[3].is_empty
    with closing(sqlite3.connect(source[0].db_path)) as connection:
        assert connection.execute("SELECT destroyed FROM profile_meta").fetchone() == (
            0,
        )
        assert not connection.execute("SELECT 1 FROM canonical_purge_fence").fetchone()


@pytest.mark.parametrize("damage", ["table", "guard"])
def test_invalid_custody_source_cannot_be_repaired_during_inventory(source, damage):
    barrier, _value, recovery, _service = _pending(source, complete=False)
    path, registry = source[0].db_path, source[2]
    with sqlite3.connect(path) as connection:
        connection.execute(
            "DROP TABLE canonical_key_custody"
            if damage == "table"
            else "DROP TRIGGER canonical_key_custody_insert"
        )
    with pytest.raises(ProfileLockedError):
        recovery.canonical_purge_custody_target(barrier)
    assert not source[3].is_empty
    assert not registry.receipt_protector.open(
        registry.state_repository.get_personal_context_purge_journal(
            binding=barrier.binding
        ),
        binding=barrier.binding,
    ).inventory_complete


@pytest.mark.parametrize("route", ["original", "same_config_store", "default_alias"])
@pytest.mark.parametrize("boundary", ["inventory", "sweep"])
def test_unproved_keyring_store_refuses_before_source_loss(
    installation, monkeypatch, route, boundary
):
    path, registry, _memory = installation
    store = SecureKeyring()
    keys = KeyringProfileKeyProtector(store)
    repository = PersonalContextRepository(path, key_protector=keys)
    original = PersonalContextService(repository)
    manifest = original.create_profile()
    if boundary == "sweep":
        _make_fixed_legacy_source(repository, keys, version=10)
    address = _metadata(path)[0]
    material = keys.load(address)
    values = store.values
    source = repository, original, registry, keys, manifest
    barrier, _value, recovery, service = _pending(source, complete=False)
    if route == "same_config_store":
        keys._keyring = SecureKeyring()
    elif route == "default_alias":
        store.values = {}
    monkeypatch.setattr(keys, "delete", lambda *_args: pytest.fail("key deletion"))
    if boundary == "inventory":
        drafts = InterviewDraftRepository.for_server_purge(
            path.with_name("tldw_chatbook_personal_context_interviews.db"),
            owner=barrier.binding.owner,
            lifecycle=registry.lifecycle,
            journal_verifier=recovery._purge_verifier,
            key_protector=InMemoryProfileKeyProtector(),
        )
        with pytest.raises(ProfileLockedError):
            complete_purge_inventory(barrier, canonical=recovery, interviews=drafts)
    else:
        # Also refuse already committed inventories produced before this guard.
        value = journal(barrier, complete=True, canonical_custody=_metadata(path))
        with registry.lifecycle.mutation(barrier.binding.owner):
            registry.state_repository.complete_personal_context_purge_inventory(
                receipt=barrier, sealed_journal=registry.receipt_protector.seal(value)
            )
        with pytest.raises(ProfileLockedError):
            service.apply_confirmed_server_purge(barrier)
    with closing(sqlite3.connect(path)) as connection:
        assert connection.execute("SELECT destroyed FROM profile_meta").fetchone() == (
            0,
        )
        assert not connection.execute("SELECT 1 FROM canonical_purge_fence").fetchone()
    store.values = values
    assert KeyringProfileKeyProtector(store).load(address) == material


@pytest.mark.parametrize("schema", ["fresh", "legacy", "current"])
def test_bootstrap_route_drift_does_not_bind_custody(installation, monkeypatch, schema):
    path, _registry, _memory = installation
    store = SecureKeyring()
    store.keychain = "before-load"
    keys = KeyringProfileKeyProtector(store)
    repository = PersonalContextRepository(path, key_protector=keys)
    if schema != "fresh":
        PersonalContextService(repository).create_profile()
        if schema == "legacy":
            _make_fixed_legacy_source(repository, keys)
    get_password = store.get_password

    def changing_store(service, reference):
        result = get_password(service, reference)
        store.keychain = "after-load"
        return result

    monkeypatch.setattr(store, "get_password", changing_store)
    with pytest.raises(ProfileLockedError):
        if schema == "fresh":
            repository.create_provisional_profile()
        else:
            PersonalContextRepository(path, key_protector=keys)
    assert _version(path) == (9 if schema == "legacy" else SCHEMA_VERSION)
    with closing(sqlite3.connect(path)) as connection:
        if schema == "legacy":
            assert not connection.execute(
                "SELECT 1 FROM sqlite_master WHERE name = 'canonical_key_custody'"
            ).fetchone()
        elif schema == "fresh":
            assert not connection.execute("SELECT 1 FROM canonical_key_custody").fetchone()
            assert not connection.execute("SELECT 1 FROM profile_meta").fetchone()


def test_custody_upgrade_commit_failure_rolls_back_without_losing_keys(
    source, monkeypatch
):
    repository, _service, _registry, keys, _manifest = source
    path = repository.db_path
    _make_fixed_legacy_source(repository, keys)
    material = keys.load(repository._profile_ref)
    connect = PersonalContextRepository._connect

    class FailedBindingCommit:
        def __init__(self, connection):
            self.connection = connection

        def __getattr__(self, name):
            return getattr(self.connection, name)

        def commit(self):
            if self.connection.execute(
                "SELECT 1 FROM sqlite_master WHERE name = 'canonical_key_custody'"
            ).fetchone():
                assert self.connection.execute("PRAGMA synchronous").fetchone()[0] == 2
                assert (
                    self.connection.execute(
                        "SELECT COUNT(*) FROM canonical_key_custody"
                    ).fetchone()[0]
                    == 1
                )
                raise sqlite3.OperationalError("injected custody commit failure")
            return self.connection.commit()

    def load_without_sql(_operation):
        with closing(
            sqlite3.connect(path, timeout=0, isolation_level=None)
        ) as connection:
            connection.execute("BEGIN IMMEDIATE")
            connection.rollback()

    keys.before = load_without_sql
    monkeypatch.setattr(
        PersonalContextRepository,
        "_connect",
        lambda self: FailedBindingCommit(connect(self)),
    )
    with pytest.raises(
        sqlite3.OperationalError, match="injected custody commit failure"
    ):
        PersonalContextRepository(path, key_protector=keys)
    assert _version(path) == 9
    with closing(sqlite3.connect(path)) as connection:
        assert not connection.execute(
            "SELECT 1 FROM sqlite_master WHERE name = 'canonical_key_custody'"
        ).fetchone()
    assert keys.load(repository._profile_ref) == material


def test_key_deletion_keeps_lifecycle_after_destination_sql_closes(source, monkeypatch):
    barrier, _value, _recovery, service = _pending(source)
    service.apply_confirmed_server_purge(barrier)
    repository, _original, registry, keys, _manifest = source
    competing = PersonalContextLifecycle(
        state_repository=registry.state_repository, timeout=0.05
    )
    delete = keys.delete

    def attempt_mutation():
        with competing.mutation(barrier.binding.owner):
            pytest.fail("custody deletion released owner admission")

    def deletion_without_sql(reference):
        for path in (repository.db_path, registry.state_repository.db_path):
            with closing(
                sqlite3.connect(path, timeout=0, isolation_level=None)
            ) as connection:
                connection.execute("BEGIN IMMEDIATE")
                connection.rollback()
        with (
            ThreadPoolExecutor(max_workers=1) as executor,
            pytest.raises(PersonalContextLifecycleBusy),
        ):
            executor.submit(attempt_mutation).result(timeout=2)
        delete(reference)

    monkeypatch.setattr(keys, "delete", deletion_without_sql)
    service.delete_confirmed_server_purge_key(barrier, key_protector=keys)
    assert keys.is_empty
