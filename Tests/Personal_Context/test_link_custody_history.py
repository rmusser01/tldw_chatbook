"""Real link producers retain authenticated origin, not current-store guesses."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from dataclasses import asdict, replace

import pytest

from Tests.Personal_Context.test_purge_link_custody import SecureTestKeyring
from Tests.Sync_Interop.test_personal_context_dispatcher import SCOPE, _dependencies
from Tests.Sync_Interop.test_personal_context_first_link import (
    FakeFirstLinkSync,
    FakeServerSync,
    FakeWrappingProvider,
)
from Tests.Sync_Interop.test_personal_context_purge_state import control as _control
from tldw_chatbook.Personal_Context.key_protector import ProfileLockedError
from tldw_chatbook.Personal_Context.link_key_custody import (
    InMemoryPersonalContextLinkKeyCustodian,
    KeyringPersonalContextLinkKeyCustodian,
    link_key_custodian_id,
    link_key_reference,
)
from tldw_chatbook.Personal_Context.link_service import PersonalContextLinkService
from tldw_chatbook.Personal_Context.purge_journal import PurgeJournalError
from tldw_chatbook.Personal_Context.purge_models import (
    PersonalContextPurgeCustodyTarget,
)
from tldw_chatbook.Sync_Interop.sync_state_repository import SyncStateRepository

control = _control


def target(control, kind="link_integrity", custodian=None):
    binding = control[2].receipt.binding
    custodian = custodian or InMemoryPersonalContextLinkKeyCustodian()
    return PersonalContextPurgeCustodyTarget(
        kind,
        binding.owner,
        binding=binding,
        key_reference=link_key_reference(
            kind, **PersonalContextLinkService._key_binding(asdict(binding))
        ),
        key_protector_id=link_key_custodian_id(custodian),
    )


@pytest.mark.parametrize("kind", ["link_integrity", "link_storage"])
def test_source_roundtrip_is_not_a_purge_journal(control, kind, monkeypatch):
    _store, protector, value, keys = control
    origin = target(control, kind)
    sealed = protector.seal_link_custody(origin, create=True)
    monkeypatch.setattr(
        keys, "load_or_create", lambda *_: pytest.fail("read created key")
    )
    assert protector.open_link_custody(sealed, binding=origin.binding) == origin
    with pytest.raises(PurgeJournalError):
        protector.open(sealed, binding=origin.binding)
    with pytest.raises(PurgeJournalError):
        protector.open_link_custody(protector.seal(value), binding=origin.binding)


@pytest.mark.parametrize(
    "damage", ["ciphertext", "binding", "format", "version", "missing_key"]
)
def test_source_tampering_or_missing_receipt_key_never_creates(
    control, damage, monkeypatch
):
    _store, protector, _value, keys = control
    origin = target(control)
    sealed = protector.seal_link_custody(origin, create=True)
    binding = origin.binding
    if damage == "binding":
        binding = replace(binding, device_id="another-device")
    elif damage == "missing_key":
        keys.delete(protector.key_reference(binding))
    else:
        body = json.loads(sealed)
        if damage == "ciphertext":
            body["envelope"]["ciphertext"] = "AAAA"
        else:
            body[damage] = True if damage == "version" else "other-domain"
        sealed = json.dumps(body).encode()
    monkeypatch.setattr(
        keys, "load_or_create", lambda *_: pytest.fail("recovery created key")
    )
    with pytest.raises(PurgeJournalError):
        protector.open_link_custody(sealed, binding=binding)


def test_source_history_survives_restart_and_mutable_link_deletion(control):
    store, protector, _value, _keys = control
    origin = target(control)
    store._record_personal_context_link_custody(origin)
    store.clear_server_profile_state(server_profile_id=origin.binding.server_profile_id)
    reopened = SyncStateRepository(store.db_path, purge_receipt_protector=protector)
    assert reopened.list_personal_context_link_custody() == (origin,)


@pytest.mark.parametrize("operation", ["UPDATE", "DELETE", "REPLACE"])
def test_source_history_is_sql_immutable(control, operation):
    store = control[0]
    store._record_personal_context_link_custody(target(control))
    with sqlite3.connect(store.db_path) as conn, pytest.raises(sqlite3.IntegrityError):
        conn.execute(
            "UPDATE personal_context_link_custody SET profile_id='foreign'"
            if operation == "UPDATE"
            else "INSERT OR REPLACE INTO personal_context_link_custody SELECT binding_id, owner_kind, canonical_db_path, profile_id, binding_json, X'00' FROM personal_context_link_custody"
            if operation == "REPLACE"
            else "DELETE FROM personal_context_link_custody"
        )


def test_existing_source_cannot_rebind_or_recreate_receipt_custody(control):
    store, protector, _value, keys = control
    origin = target(control)
    store._record_personal_context_link_custody(origin)
    with pytest.raises(ProfileLockedError):
        store._record_personal_context_link_custody(target(control))
    keys.delete(protector.key_reference(origin.binding))
    with pytest.raises(ProfileLockedError):
        store._record_personal_context_link_custody(origin)
    with pytest.raises(ProfileLockedError):
        keys.load(protector.key_reference(origin.binding))


def test_source_record_refuses_fence_before_receipt_key_creation(control, monkeypatch):
    store, _protector, value, keys = control
    with sqlite3.connect(store.db_path) as conn:
        conn.execute(
            "INSERT INTO personal_context_purge_owner_fences VALUES (?, ?, ?)",
            (
                value.receipt.binding.owner.canonical_db_path,
                value.receipt.binding.profile_id,
                9,
            ),
        )
    monkeypatch.setattr(
        keys, "load_or_create", lambda *_: pytest.fail("fenced key creation")
    )
    with pytest.raises(ProfileLockedError):
        store._record_personal_context_link_custody(target(control))


def test_receipt_custody_access_has_no_open_control_transaction(control, monkeypatch):
    store, _protector, _value, keys = control
    active = []
    for name in ("_purge_control_transaction", "_purge_discovery_transaction"):
        original = getattr(store, name)

        @contextmanager
        def tracked(*args, _original=original, **kwargs):
            with _original(*args, **kwargs) as conn:
                active.append(conn)
                try:
                    yield conn
                finally:
                    active.remove(conn)

        monkeypatch.setattr(store, name, tracked)
    for name in ("load", "load_or_create"):
        original = getattr(keys, name)

        def checked(*args, _original=original, **kwargs):
            assert active == []
            return _original(*args, **kwargs)

        monkeypatch.setattr(keys, name, checked)
    origin = target(control)
    store._record_personal_context_link_custody(origin)
    assert store.list_personal_context_link_custody() == (origin,)


def downgrade_to_ten(store):
    with sqlite3.connect(store.db_path) as conn:
        conn.execute("DROP TRIGGER link_custody_guard_duplicate")
        conn.execute("DROP TRIGGER link_custody_guard_insert")
        conn.execute("DROP TRIGGER link_custody_guard_update")
        conn.execute("DROP TRIGGER link_custody_guard_delete")
        conn.execute("DROP TABLE personal_context_link_custody")
        conn.execute("UPDATE schema_version SET version=10")


def test_schema_ten_discovery_is_read_only_then_explicitly_migrates(control):
    store, protector, _value, _keys = control
    downgrade_to_ten(store)
    reopened = SyncStateRepository(store.db_path, purge_receipt_protector=protector)
    assert (
        reopened.list_personal_context_purge_journals(
            owner=control[2].receipt.binding.owner, existing_only=True
        )
        == ()
    )
    assert reopened.list_personal_context_link_custody() == ()
    with sqlite3.connect(store.db_path) as conn:
        assert conn.execute("SELECT version FROM schema_version").fetchall() == [(10,)]
    reopened.provision_personal_context_purge_registry()
    assert reopened.list_personal_context_link_custody() == ()
    with sqlite3.connect(store.db_path) as conn:
        assert conn.execute("SELECT version FROM schema_version").fetchall() == [(11,)]


def test_schema_ten_damaged_controls_cannot_be_repaired_by_migration(control):
    store, protector, _value, _keys = control
    downgrade_to_ten(store)
    with sqlite3.connect(store.db_path) as conn:
        conn.execute("DROP TRIGGER purge_guard_personal_context_link_state_insert")
    reopened = SyncStateRepository(store.db_path, purge_receipt_protector=protector)
    with pytest.raises(ProfileLockedError):
        reopened.provision_personal_context_purge_registry()
    with sqlite3.connect(store.db_path) as conn:
        assert conn.execute("SELECT version FROM schema_version").fetchall() == [(10,)]


def test_schema_eleven_migration_rolls_back_after_full_commit_failure(
    control, monkeypatch
):
    store, protector, _value, _keys = control
    downgrade_to_ten(store)
    reopened = SyncStateRepository(store.db_path, purge_receipt_protector=protector)

    def fail(conn):
        assert conn.in_transaction
        assert conn.execute("PRAGMA synchronous").fetchone()[0] == 2
        raise RuntimeError("migration interruption")

    monkeypatch.setattr(reopened, "_record_schema_version", fail)
    with pytest.raises(RuntimeError, match="migration interruption"):
        reopened.provision_personal_context_purge_registry()
    with sqlite3.connect(store.db_path) as conn:
        assert conn.execute("SELECT version FROM schema_version").fetchall() == [(10,)]
        assert (
            conn.execute(
                "SELECT name FROM sqlite_master WHERE name='personal_context_link_custody'"
            ).fetchall()
            == []
        )


def coordinator(tmp_path, custodian):
    _outbox, store, _adapter, profile = _dependencies(tmp_path, link_complete=False)
    service = PersonalContextLinkService(
        personal_context_service=profile,
        server_sync_service=FakeServerSync(),
        state_repository=store,
        wrapping_key_provider=FakeWrappingProvider(),
        key_custodian=custodian,
        first_link_sync=FakeFirstLinkSync(),
        server_profile_id=SCOPE["server_profile_id"],
        authenticated_principal_id=SCOPE["authenticated_principal_id"],
        display_name="test",
    )
    return profile, store, service


@pytest.mark.asyncio
@pytest.mark.parametrize("native", [False, True])
async def test_real_producer_records_before_integrity_and_storage_io(
    tmp_path, native, monkeypatch
):
    custodian = (
        KeyringPersonalContextLinkKeyCustodian(SecureTestKeyring())
        if native
        else InMemoryPersonalContextLinkKeyCustodian()
    )
    profile, store, service = coordinator(tmp_path, custodian)
    original_profile = profile.get_manifest().profile_id
    original_stage = custodian.stage
    original_storage = custodian.load_or_create_storage_key
    seen = []

    def check_source(kind):
        sources = store.list_personal_context_link_custody()
        source = next(s for s in sources if s.owner_kind == kind)
        assert source.binding.profile_id == "profile-server" != original_profile
        assert source.owner.canonical_db_path == str(profile._repo().db_path)
        assert source.deleted is False
        if native:
            assert source.key_reference is source.key_protector_id is None
        else:
            assert source.key_protector_id == link_key_custodian_id(custodian)
        seen.append(kind)

    def stage(**kwargs):
        check_source("link_integrity")
        original_stage(**kwargs)

    def storage(**kwargs):
        check_source("link_storage")
        return original_storage(**kwargs)

    monkeypatch.setattr(custodian, "stage", stage)
    monkeypatch.setattr(custodian, "load_or_create_storage_key", storage)
    plan = await service.plan()
    await service.apply(plan.plan_id, {})
    assert seen == ["link_integrity", "link_storage"]
    retained = store.list_personal_context_link_custody()
    with sqlite3.connect(store.db_path) as conn:
        conn.execute("DELETE FROM personal_context_link_state")
    assert store.list_personal_context_link_custody() == retained


@pytest.mark.asyncio
async def test_failed_stage_retains_source_without_claiming_storage_origin(
    tmp_path, monkeypatch
):
    custodian = InMemoryPersonalContextLinkKeyCustodian()
    _profile, store, service = coordinator(tmp_path, custodian)

    def fail(**_kwargs):
        raise RuntimeError("stage interruption")

    monkeypatch.setattr(custodian, "stage", fail)
    plan = await service.plan()
    with pytest.raises(RuntimeError, match="stage interruption"):
        await service.apply(plan.plan_id, {})
    assert [s.owner_kind for s in store.list_personal_context_link_custody()] == [
        "link_integrity"
    ]


@pytest.mark.asyncio
async def test_storage_retry_rejects_replacement_before_key_creation(
    tmp_path, monkeypatch
):
    original = InMemoryPersonalContextLinkKeyCustodian()
    _profile, store, service = coordinator(tmp_path, original)
    service._server.fail_complete_once = True
    plan = await service.plan()
    with pytest.raises(RuntimeError, match="temporary failure"):
        await service.apply(plan.plan_id, {})
    sources = store.list_personal_context_link_custody()
    service._custodian = InMemoryPersonalContextLinkKeyCustodian()
    monkeypatch.setattr(
        service._custodian,
        "load_or_create_storage_key",
        lambda **_: pytest.fail("replacement used"),
    )
    state = store.get_personal_context_link_state(
        server_profile_id=SCOPE["server_profile_id"],
        authenticated_principal_id=SCOPE["authenticated_principal_id"],
    )
    with pytest.raises(ProfileLockedError):
        await service._complete(state)
    assert store.list_personal_context_link_custody() == sources


@pytest.mark.asyncio
async def test_failed_source_commit_prevents_staging_and_canonical_activation(
    tmp_path, monkeypatch
):
    custodian = InMemoryPersonalContextLinkKeyCustodian()
    profile, store, service = coordinator(tmp_path, custodian)
    manifest = profile.get_manifest()
    plan = await service.plan()
    original = store._purge_control_transaction

    @contextmanager
    def interrupted():
        with original() as conn:
            assert conn.execute("PRAGMA synchronous").fetchone()[0] == 2
            yield conn
            if conn.execute(
                "SELECT COUNT(*) FROM personal_context_link_custody"
            ).fetchone()[0]:
                raise RuntimeError("source commit interruption")

    monkeypatch.setattr(store, "_purge_control_transaction", interrupted)
    with pytest.raises(RuntimeError, match="source commit interruption"):
        await service.apply(plan.plan_id, {})
    assert profile.get_manifest() == manifest
    assert custodian._staged == {}
    assert store.list_personal_context_link_custody() == ()
