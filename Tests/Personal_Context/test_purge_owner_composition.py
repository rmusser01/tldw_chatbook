"""Local purge owners must settle before their durable control checkpoints."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from dataclasses import asdict, replace
from datetime import timedelta
from types import SimpleNamespace

import pytest

from Tests.Personal_Context.test_purge_inventory import (
    NOW,
    _begin,
    _case,
    _complete,
    _recovery,
    _stored,
)
from Tests.Personal_Context.test_purge_inventory import (
    canonical as _canonical,
)
from Tests.Personal_Context.test_purge_inventory import (
    installation as _installation,
)
from Tests.Personal_Context.test_purge_link_custody import SecureTestKeyring
from Tests.Sync_Interop.test_personal_context_purge_cleanup import seed
from tldw_chatbook.Personal_Context.interview_draft_repository import (
    InterviewDraftRepository,
)
from tldw_chatbook.Personal_Context.key_protector import (
    InMemoryProfileKeyProtector,
    InterviewPassphraseKeyProtector,
    KeyringProfileKeyProtector,
    PassphraseProfileKeyProtector,
    ProfileLockedError,
)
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
from tldw_chatbook.Personal_Context.service import PersonalContextService
from tldw_chatbook.Sync_Interop.local_first_sync_service import LocalFirstSyncService
from tldw_chatbook.Utils.private_paths import secure_private_directory

canonical = _canonical
installation = _installation


@pytest.fixture
def composition(canonical, request):
    case = _case(canonical)
    registry, owner, verifier, receipt = case[2:]
    binding = receipt.binding
    if isinstance(canonical[3], PassphraseProfileKeyProtector):
        directory = canonical[0].db_path.parent / "interview-keys"
        secure_private_directory(directory, create=True, application_owned=True)
        draft_keys = InterviewPassphraseKeyProtector(
            directory, lambda: "temporary cleanup test"
        )
        drafts = InterviewDraftRepository(
            case[0]._path,
            key_protector=draft_keys,
            clock=lambda: NOW,
            owner=owner,
            generation=binding.linked_generation,
            lifecycle=registry.lifecycle,
            identity_provider=case[0]._identity_provider,
        )
        case = (drafts, draft_keys, *case[2:])
    custodian = InMemoryPersonalContextLinkKeyCustodian()
    fields = PersonalContextLinkService._key_binding(asdict(binding))
    with registry.lifecycle.mutation(owner):
        for kind in (
            ("link_integrity", "link_storage")
            if getattr(request, "param", True)
            else ()
        ):
            registry.state_repository._record_personal_context_link_custody(
                PersonalContextPurgeCustodyTarget(
                    kind,
                    owner,
                    binding=binding,
                    key_reference=link_key_reference(kind, **fields),
                    key_protector_id=link_key_custodian_id(custodian),
                )
            )
        custodian.stage(integrity_key=b"i" * 32, **fields)
        storage_key = custodian.load_or_create_storage_key(**fields)
        dataset_keys = {binding.dataset_id: storage_key, "notes-dataset": b"n" * 32}
        if getattr(request, "param", True) == "retained":
            retained = replace(
                binding, dataset_id="retained-dataset", device_id="old-device"
            )
            retained_fields = PersonalContextLinkService._key_binding(asdict(retained))
            for kind in ("link_integrity", "link_storage"):
                registry.state_repository._record_personal_context_link_custody(
                    PersonalContextPurgeCustodyTarget(
                        kind,
                        owner,
                        binding=retained,
                        key_reference=link_key_reference(kind, **retained_fields),
                        key_protector_id=link_key_custodian_id(custodian),
                    )
                )
            custodian.stage(integrity_key=b"r" * 32, **retained_fields)
            dataset_keys[retained.dataset_id] = custodian.load_or_create_storage_key(
                **retained_fields
            )
    case[0].save("session-1", {"answer": "secret"}, expires_at=NOW + timedelta(days=1))
    control = (registry.state_repository, None, None, None)
    seed(control, profile=binding.profile_id)
    seed(control, domain="notes.note", label="notes")
    with sqlite3.connect(registry.state_repository.db_path) as connection:
        connection.execute("DELETE FROM personal_context_link_state")
    runtime = LocalFirstSyncService(
        server_service=None,
        state_repository=registry.state_repository,
        local_store=None,
        personal_context_service=canonical[1],
        dataset_keys=dataset_keys,
        personal_context_outbox_dispatcher=canonical[
            1
        ].build_personal_context_outbox_dispatcher(
            state_repository=registry.state_repository,
            integrity_key_id=binding.integrity_key_id,
        ),
    )
    runtime.personal_context_dataset_id = binding.dataset_id
    _begin(case)
    recovery = PersonalContextService.for_server_purge(
        owner=owner,
        lifecycle=registry.lifecycle,
        journal_verifier=verifier,
    )
    return case, canonical, recovery, _recovery(case), custodian, runtime


def cleanup(composition, **overrides):
    from tldw_chatbook.Personal_Context.purge_service import cleanup_committed_purge

    case, original, canonical, interviews, custodian, runtime = composition
    arguments = {
        "canonical": canonical,
        "interviews": interviews,
        "canonical_key_protector": original[3],
        "link_key_custodians": (custodian,),
        "runtime": runtime,
    }
    arguments.update(overrides)
    return cleanup_committed_purge(case[5], **arguments)


def test_local_cleanup_settles_all_owners_without_network_or_ack(composition):
    case, original, _canonical, interviews, custodian, runtime = composition
    value = cleanup(composition)
    assert value.phase == "keys_removed" and all(
        t.deleted for t in value.custody_targets
    )
    assert _stored(case) == value
    assert original[3].is_empty and case[1].is_empty
    assert not custodian._staged and not custodian._storage
    assert original[0]._keys is None
    assert runtime.personal_context_service is None
    assert runtime.personal_context_outbox_dispatcher is None
    assert runtime.dataset_keys == {"notes-dataset": b"n" * 32}
    with sqlite3.connect(original[0].db_path) as connection:
        assert connection.execute("SELECT destroyed FROM profile_meta").fetchone() == (
            1,
        )
    with sqlite3.connect(interviews._path) as connection:
        assert not connection.execute("SELECT 1 FROM interview_drafts").fetchone()
    with sqlite3.connect(case[2].state_repository.db_path) as connection:
        assert not connection.execute(
            "SELECT 1 FROM sync_v2_local_outbox WHERE domain GLOB 'personal_context.*'"
        ).fetchone()
        assert connection.execute(
            "SELECT 1 FROM sync_v2_local_outbox WHERE domain = 'notes.note'"
        ).fetchone()


@pytest.mark.parametrize("custody", ["canonical", "interview", "link"])
def test_unproved_custody_refuses_before_erasure_or_runtime_retirement(
    composition, custody
):
    case, original, _canonical, interviews, _custodian, runtime = composition
    arguments = {}
    if custody == "canonical":
        arguments["canonical_key_protector"] = InMemoryProfileKeyProtector()
    elif custody == "interview":
        interviews._protector = InMemoryProfileKeyProtector()
    else:
        arguments["link_key_custodians"] = (InMemoryPersonalContextLinkKeyCustodian(),)
    with pytest.raises(ProfileLockedError):
        cleanup(composition, **arguments)
    assert not original[3].is_empty and not case[1].is_empty
    assert runtime.personal_context_service is original[1]
    with sqlite3.connect(original[0].db_path) as connection:
        assert connection.execute("SELECT destroyed FROM profile_meta").fetchone() == (
            0,
        )


@pytest.mark.parametrize(
    "phase", ["canonical_removed", "drafts_removed", "sync_removed", "keys_removed"]
)
def test_interrupted_phase_commit_retries_same_inventory(
    composition, monkeypatch, phase
):
    case = composition[0]
    state = case[2].state_repository
    original = state.advance_personal_context_purge

    def interrupted(*args, **kwargs):
        if kwargs["phase"] == phase:
            raise OSError("checkpoint interrupted")
        return original(*args, **kwargs)

    monkeypatch.setattr(state, "advance_personal_context_purge", interrupted)
    with pytest.raises(OSError, match="checkpoint interrupted"):
        cleanup(composition)
    before = _stored(case)
    assert before.inventory_complete and before.phase != "keys_removed"
    monkeypatch.setattr(state, "advance_personal_context_purge", original)
    value = cleanup(composition)
    assert value.phase == "keys_removed"
    assert value.applied_at == before.applied_at and value.receipt == before.receipt
    assert [t.custody_reference for t in value.custody_targets] == [
        t.custody_reference for t in before.custody_targets
    ]


@pytest.mark.parametrize("composition", [False], indirect=True)
def test_legacy_unbound_link_custody_refuses_before_content_loss(composition):
    case, original = composition[:2]
    with pytest.raises(ProfileLockedError):
        cleanup(composition)
    assert _stored(case).phase == "received"
    assert composition[5].personal_context_service is original[1]
    with sqlite3.connect(original[0].db_path) as connection:
        assert connection.execute("SELECT destroyed FROM profile_meta").fetchone() == (
            0,
        )


def test_native_link_route_is_not_adopted_by_cleanup(composition):
    backend = SecureTestKeyring()
    native = KeyringPersonalContextLinkKeyCustodian(backend)
    with pytest.raises(ProfileLockedError):
        cleanup(composition, link_key_custodians=(native,))
    assert backend.calls == []
    assert composition[5].personal_context_service is composition[1][1]


def test_reused_empty_draft_inventory_preflights_native_owner(composition):
    case, original, _canonical, interviews, _custodian, runtime = composition
    with sqlite3.connect(interviews._path) as connection:
        connection.execute("DELETE FROM interview_drafts")
    proof = _complete(case)
    assert not any(t.owner_kind == "interview" for t in proof.custody_targets)
    backend = SecureTestKeyring()
    interviews._protector = KeyringProfileKeyProtector(backend)
    with pytest.raises(ProfileLockedError):
        cleanup(composition)
    assert _stored(case).phase == "received"
    assert runtime.personal_context_service is original[1]
    assert backend.calls == []
    with sqlite3.connect(original[0].db_path) as connection:
        assert connection.execute("SELECT destroyed FROM profile_meta").fetchone() == (
            0,
        )


def test_recovery_never_creates_absent_empty_draft_database(composition):
    case, _original, _canonical, interviews = composition[:4]
    with closing(sqlite3.connect(interviews._path)) as connection, connection:
        connection.execute("DELETE FROM interview_drafts")
    proof = _complete(case)
    assert not any(t.owner_kind == "interview" for t in proof.custody_targets)
    interviews._path.unlink()
    assert not any(
        interviews._path.with_name(interviews._path.name + suffix).exists()
        for suffix in ("-wal", "-shm", "-journal")
    )
    assert cleanup(composition).phase == "keys_removed"
    assert not interviews._path.exists()


@pytest.mark.parametrize("composition", ["retained"], indirect=True)
def test_cleanup_retires_every_proven_owned_dataset_key(composition):
    runtime = composition[5]
    assert "retained-dataset" in runtime.dataset_keys
    assert cleanup(composition).phase == "keys_removed"
    assert runtime.dataset_keys == {"notes-dataset": b"n" * 32}


def test_ambiguous_cached_dataset_key_refuses_before_erasure(composition):
    case, original = composition[:2]
    runtime = composition[5]
    dataset_id = case[5].binding.dataset_id
    runtime.dataset_keys[dataset_id] = b"foreign-key".ljust(32, b"!")
    before = dict(runtime.dataset_keys)
    with pytest.raises(ProfileLockedError):
        cleanup(composition)
    assert _stored(case).phase == "received"
    assert runtime.dataset_keys == before
    assert runtime.personal_context_service is original[1]
    with sqlite3.connect(original[0].db_path) as connection:
        assert connection.execute("SELECT destroyed FROM profile_meta").fetchone() == (
            0,
        )


def test_missing_inventoried_draft_store_refuses_before_erasure(composition):
    case, original, _canonical, interviews = composition[:4]
    _complete(case)
    interviews._path.unlink()
    with pytest.raises(PurgeJournalError):
        cleanup(composition)
    assert _stored(case).phase == "received"
    assert composition[5].personal_context_service is original[1]


def test_unrelated_active_runtime_and_keys_are_preserved(
    composition, tmp_path, monkeypatch, record_factory
):
    directory = tmp_path / "foreign"
    secure_private_directory(directory, create=True, application_owned=True)
    other = _canonical.__wrapped__(
        installation=_installation.__wrapped__(
            tmp_path=directory, monkeypatch=monkeypatch
        ),
        record_factory=record_factory,
    )
    runtime = composition[5]
    dispatcher = other[1].build_personal_context_outbox_dispatcher(
        state_repository=other[2].state_repository, integrity_key_id="foreign-integrity"
    )
    runtime.personal_context_service = other[1]
    runtime.personal_context_outbox_dispatcher = dispatcher
    runtime.personal_context_dataset_id = "foreign-dataset"
    runtime.dataset_keys["foreign-dataset"] = b"f" * 32
    before = other[0]._keys
    assert cleanup(composition).phase == "keys_removed"
    assert runtime.personal_context_service is other[1]
    assert runtime.personal_context_outbox_dispatcher is dispatcher
    assert runtime.personal_context_dataset_id == "foreign-dataset"
    assert other[0]._keys is before
    assert runtime.dataset_keys == {
        "notes-dataset": b"n" * 32,
        "foreign-dataset": b"f" * 32,
    }


@pytest.mark.parametrize("operation", ["interview", "link_integrity", "link_storage"])
def test_interrupted_owner_key_delete_retries_without_creation(
    composition, monkeypatch, operation
):
    case, _original, _canonical, _interviews, custodian, _runtime = composition
    owner, name = (
        (case[1], "delete")
        if operation == "interview"
        else (
            custodian,
            "delete" if operation == "link_integrity" else "delete_storage_key",
        )
    )
    saved = getattr(owner, name)

    def interrupted(*args, **kwargs):
        raise OSError("owner key delete interrupted")

    monkeypatch.setattr(owner, name, interrupted)
    with pytest.raises(OSError, match="owner key delete interrupted"):
        cleanup(composition)
    assert _stored(case).phase == (
        "canonical_removed" if operation == "interview" else "sync_removed"
    )
    monkeypatch.setattr(owner, name, saved)

    def forbidden(*args, **kwargs):
        raise AssertionError("recovery created a content key")

    for protector in (composition[1][3], case[1]):
        monkeypatch.setattr(protector, "load_or_create", forbidden)
    monkeypatch.setattr(custodian, "load_or_create_storage_key", forbidden)
    assert cleanup(composition).phase == "keys_removed"


def test_committed_checkpoint_with_failed_readback_resumes(composition, monkeypatch):
    case = composition[0]
    state, verifier = case[2].state_repository, case[4]
    advance, require = state.advance_personal_context_purge, verifier.require_committed
    armed = False

    def committed(*args, **kwargs):
        nonlocal armed
        result = advance(*args, **kwargs)
        armed = True
        return result

    def failed_readback(*args, **kwargs):
        nonlocal armed
        if armed:
            armed = False
            raise OSError("control readback interrupted")
        return require(*args, **kwargs)

    monkeypatch.setattr(state, "advance_personal_context_purge", committed)
    monkeypatch.setattr(verifier, "require_committed", failed_readback)
    with pytest.raises(OSError, match="control readback interrupted"):
        cleanup(composition)
    assert (
        require(case[5], allowed_phases=("canonical_removed",)).phase
        == "canonical_removed"
    )
    monkeypatch.setattr(state, "advance_personal_context_purge", advance)
    monkeypatch.setattr(verifier, "require_committed", require)
    assert cleanup(composition).phase == "keys_removed"


def test_terminal_recovery_needs_no_content_custody(composition, monkeypatch):
    value = cleanup(composition)
    case, original, _canonical, interviews, custodian, _runtime = composition

    def forbidden(*args, **kwargs):
        raise AssertionError("terminal recovery touched content custody")

    for protector in (original[3], case[1]):
        for name in ("load", "load_or_create", "delete"):
            monkeypatch.setattr(protector, name, forbidden)
    monkeypatch.setattr(custodian, "delete", forbidden)
    monkeypatch.setattr(custodian, "delete_storage_key", forbidden)
    interviews._protector = InMemoryProfileKeyProtector()
    assert (
        cleanup(composition, canonical_key_protector=None, link_key_custodians=())
        == value
    )


def test_key_deletion_failure_does_not_confirm_or_advance(composition, monkeypatch):
    case, original = composition[:2]
    saved = original[3].delete

    def interrupted(*args, **kwargs):
        raise OSError("key deletion interrupted")

    monkeypatch.setattr(original[3], "delete", interrupted)
    with pytest.raises(OSError, match="key deletion interrupted"):
        cleanup(composition)
    value = _stored(case)
    assert value.phase == "sync_removed"
    assert not next(
        t for t in value.custody_targets if t.owner_kind == "canonical"
    ).deleted
    monkeypatch.setattr(original[3], "delete", saved)
    assert cleanup(composition).phase == "keys_removed"


def test_lost_key_checkpoint_retries_missing_key_without_creation(
    composition, monkeypatch
):
    case, original = composition[:2]
    state = case[2].state_repository
    saved = state.advance_personal_context_purge

    def interrupted(*args, **kwargs):
        value = case[2].receipt_protector.open(
            kwargs["sealed_journal"], binding=case[5].binding
        )
        if value.phase == "sync_removed" and any(
            target.owner_kind == "canonical" and target.deleted
            for target in value.custody_targets
        ):
            raise OSError("key checkpoint interrupted")
        return saved(*args, **kwargs)

    monkeypatch.setattr(state, "advance_personal_context_purge", interrupted)
    with pytest.raises(OSError, match="key checkpoint interrupted"):
        cleanup(composition)
    assert original[3].is_empty and _stored(case).phase == "sync_removed"
    monkeypatch.setattr(state, "advance_personal_context_purge", saved)

    def forbidden(*args, **kwargs):
        raise AssertionError("retry recreated or loaded content key")

    monkeypatch.setattr(original[3], "load", forbidden)
    monkeypatch.setattr(original[3], "load_or_create", forbidden)
    assert cleanup(composition).phase == "keys_removed"


def test_cleanup_preserves_unrelated_link_keys(composition):
    case, _original, _canonical, _interviews, custodian, _runtime = composition
    foreign = replace(
        case[5].binding, server_profile_id="other-server", dataset_id="other-dataset"
    )
    fields = PersonalContextLinkService._key_binding(asdict(foreign))
    custodian.stage(integrity_key=b"f" * 32, **fields)
    key = custodian.load_or_create_storage_key(**fields)
    assert cleanup(composition).phase == "keys_removed"
    assert custodian.load(**fields) == b"f" * 32
    assert custodian.load_storage_key(**fields) == key


def test_custody_deletion_is_sql_free_and_retains_serialization(
    composition, monkeypatch
):
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import contextmanager

    from tldw_chatbook.Personal_Context.lifecycle import (
        PersonalContextLifecycle,
        PersonalContextLifecycleBusy,
    )

    case, original, canonical, interviews, custodian, _runtime = composition
    state = case[2].state_repository
    contender = PersonalContextLifecycle(state_repository=state, timeout=0)
    active = []
    calls = []

    def transaction(method):
        @contextmanager
        def observed(*args, **kwargs):
            with method(*args, **kwargs) as conn:
                active.append(conn)
                try:
                    yield conn
                finally:
                    active.pop()

        return observed

    def contend():
        with pytest.raises(PersonalContextLifecycleBusy), contender.mutation(case[3]):
            pass

    def deletion(method):
        def observed(*args, **kwargs):
            assert not active
            with ThreadPoolExecutor(max_workers=1) as pool:
                pool.submit(contend).result(timeout=10)
            calls.append(True)
            return method(*args, **kwargs)

        return observed

    for owner, name in (
        (state, "_purge_control_transaction"),
        (state, "_purge_discovery_transaction"),
        (canonical._repository, "_server_purge_transaction"),
        (interviews, "_purge_transaction"),
    ):
        monkeypatch.setattr(owner, name, transaction(getattr(owner, name)))
    for owner, name in (
        (original[3], "delete"),
        (case[1], "delete"),
        (custodian, "delete"),
        (custodian, "delete_storage_key"),
    ):
        monkeypatch.setattr(owner, name, deletion(getattr(owner, name)))
    assert cleanup(composition).phase == "keys_removed" and len(calls) == 4


@pytest.mark.parametrize("interrupt", [False, True])
def test_real_passphrase_bundles_cleanup_and_rowless_key_retry(
    installation, record_factory, monkeypatch, interrupt
):
    path, registry, _memory = installation
    keys = PassphraseProfileKeyProtector(
        path.with_suffix(".keys"), lambda: "temporary cleanup test"
    )
    original = _canonical.__wrapped__(
        installation=(path, registry, keys),
        record_factory=record_factory,
    )
    owners = composition.__wrapped__(
        canonical=original, request=SimpleNamespace(param=True)
    )
    case = owners[0]
    state = registry.state_repository
    saved = state.advance_personal_context_purge

    def interrupted(*args, **kwargs):
        if kwargs["phase"] == "keys_removed":
            raise OSError("final checkpoint interrupted")
        return saved(*args, **kwargs)

    if interrupt:
        monkeypatch.setattr(state, "advance_personal_context_purge", interrupted)
        with pytest.raises(OSError, match="final checkpoint interrupted"):
            cleanup(owners)
        assert not keys._path.exists()
        assert not tuple(owners[3]._protector._directory.glob("*.keys"))
        monkeypatch.setattr(state, "advance_personal_context_purge", saved)
        owners[3]._protector = InterviewPassphraseKeyProtector(
            owners[3]._protector._directory,
            lambda: "temporary cleanup test",
        )
        keys = PassphraseProfileKeyProtector(
            path.with_suffix(".keys"), lambda: "temporary cleanup test"
        )
    value = cleanup(owners, canonical_key_protector=keys)
    assert value.phase == "keys_removed" and _stored(case) == value
    assert not keys._path.exists()
    assert not tuple(owners[3]._protector._directory.glob("*.keys"))
    assert original[0]._keys is None
