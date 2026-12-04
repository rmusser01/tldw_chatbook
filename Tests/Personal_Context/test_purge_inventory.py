"""Inventory must prove every owner before destructive cleanup can start."""

from __future__ import annotations

import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from datetime import timedelta

import pytest

from Tests.Personal_Context.test_purge_interview_cleanup import (
    NOW,
    _case,
    _recovery,
)
from Tests.Personal_Context.test_purge_interview_cleanup import (
    canonical as _canonical,
)
from Tests.Personal_Context.test_purge_interview_cleanup import (
    installation as _installation,
)
from Tests.Personal_Context.test_purge_journal import journal, receipt
from tldw_chatbook.Personal_Context.lifecycle import (
    PersonalContextLifecycle,
    PersonalContextLifecycleBusy,
)
from tldw_chatbook.Personal_Context.link_key_custody import (
    InMemoryPersonalContextLinkKeyCustodian,
    link_key_custodian_id,
    link_key_reference,
)
from tldw_chatbook.Personal_Context.link_service import PersonalContextLinkService
from tldw_chatbook.Personal_Context.purge_journal import PurgeJournalError
from tldw_chatbook.Personal_Context.purge_models import (
    PersonalContextPurgeCustodyTarget,
    purge_binding_digest,
)
from tldw_chatbook.Personal_Context.repository import PersonalContextRepository

canonical = _canonical
installation = _installation


def _begin(case, barrier=None):
    registry, owner = case[2:4]
    barrier = case[5] if barrier is None else barrier
    with registry.lifecycle.mutation(owner):
        registry.state_repository.begin_personal_context_purge(
            barrier,
            sealed_journal=registry.receipt_protector.seal(
                journal(barrier), create=True
            ),
        )


def _complete(case, *, barrier=None, interviews=None):
    from tldw_chatbook.Personal_Context.purge_inventory import complete_purge_inventory

    registry, owner, verifier = case[2:5]
    canonical = PersonalContextRepository.for_server_purge(
        owner=owner, lifecycle=registry.lifecycle, journal_verifier=verifier
    )
    return complete_purge_inventory(
        case[5] if barrier is None else barrier,
        canonical=canonical,
        interviews=_recovery(case) if interviews is None else interviews,
    )


def _link(registry, binding):
    fields = asdict(binding)
    fields.pop("owner")
    fields["purge_generation"] = fields.pop("linked_generation")
    registry.state_repository.set_personal_context_link_state(
        **fields,
        state="complete",
        bootstrap_cursor="12",
        plan_id="plan-" + binding.server_profile_id,
        rebaseline_version=1,
        attention_code=None,
    )


def _stored(case):
    return case[2].receipt_protector.open(
        case[2].state_repository.get_personal_context_purge_journal(
            binding=case[5].binding
        ),
        binding=case[5].binding,
    )


def _history(case, binding=None, *, kinds=("link_integrity", "link_storage")):
    registry = case[2]
    binding = case[5].binding if binding is None else binding
    custodian = InMemoryPersonalContextLinkKeyCustodian()
    targets = tuple(
        PersonalContextPurgeCustodyTarget(
            kind,
            binding.owner,
            binding=binding,
            key_reference=link_key_reference(
                kind, **PersonalContextLinkService._key_binding(asdict(binding))
            ),
            key_protector_id=link_key_custodian_id(custodian),
        )
        for kind in kinds
    )
    with registry.lifecycle.mutation(binding.owner):
        for target in targets:
            registry.state_repository._record_personal_context_link_custody(target)
    return targets


def test_inventory_preserves_authenticated_exact_link_origins(canonical):
    case = _case(canonical)
    targets = _history(case)
    _begin(case)
    value = _complete(case)
    assert tuple(t for t in value.custody_targets if t.binding) == targets


@pytest.mark.parametrize("mutable_link", [True, False])
def test_inventory_uses_retained_history_without_another_purge_receipt(
    canonical, mutable_link
):
    case = _case(canonical)
    retained = replace(
        case[5].binding, server_profile_id="retained", device_id="old-device"
    )
    current_targets = _history(case)
    retained_targets = _history(case, retained)
    if mutable_link:
        _link(case[2], retained)
    _begin(case)
    value = _complete(case)
    assert {t for t in value.custody_targets if t.binding} == set(
        current_targets + retained_targets
    )


@pytest.mark.parametrize("alias", ["scope", "storage"])
def test_inventory_refuses_foreign_history_after_mutable_sources_are_gone(
    canonical, alias
):
    case = _case(canonical)
    binding = case[5].binding
    foreign_owner = replace(binding.owner, profile_id="foreign-profile")
    foreign = replace(
        binding,
        owner=foreign_owner,
        profile_id=foreign_owner.profile_id,
        device_id="other-device" if alias == "scope" else binding.device_id,
        authenticated_principal_id=(
            binding.authenticated_principal_id
            if alias == "scope"
            else "other-principal"
        ),
    )
    _history(case, foreign)
    _begin(case)
    with pytest.raises(PurgeJournalError):
        _complete(case)
    assert not _stored(case).inventory_complete and not canonical[3].is_empty


def test_inventory_authenticates_foreign_history_before_owner_filtering(
    canonical, monkeypatch
):
    case = _case(canonical)
    foreign_owner = replace(case[3], profile_id="foreign-profile")
    foreign = replace(
        case[5].binding,
        owner=foreign_owner,
        profile_id=foreign_owner.profile_id,
        server_profile_id="unrelated",
    )
    _history(case, foreign)
    _begin(case)
    original = case[2].receipt_protector.open_link_custody

    def damaged(sealed, *, binding):
        if binding == foreign:
            raise PurgeJournalError()
        return original(sealed, binding=binding)

    monkeypatch.setattr(case[2].receipt_protector, "open_link_custody", damaged)
    with pytest.raises(PurgeJournalError):
        _complete(case)
    assert not _stored(case).inventory_complete


def test_inventory_control_commit_refuses_omitted_history(canonical):
    case = _case(canonical)
    retained = replace(case[5].binding, server_profile_id="retained")
    _history(case, retained)
    _begin(case)
    incomplete = _stored(case)
    candidate = replace(
        incomplete,
        inventory_complete=True,
        custody_targets=(
            PersonalContextPurgeCustodyTarget("canonical", case[3]),
            *(
                PersonalContextPurgeCustodyTarget(
                    kind, case[3], binding=case[5].binding
                )
                for kind in ("link_integrity", "link_storage")
            ),
        ),
    )
    with pytest.raises(PurgeJournalError), case[2].lifecycle.mutation(case[3]):
        case[2].state_repository.complete_personal_context_purge_inventory(
            receipt=case[5], sealed_journal=case[2].receipt_protector.seal(candidate)
        )
    assert not _stored(case).inventory_complete


def test_phase_update_cannot_replace_legacy_link_custody_descriptor(canonical):
    case = _case(canonical)
    _begin(case)
    value = _complete(case)
    custodian = InMemoryPersonalContextLinkKeyCustodian()
    updated = replace(
        value,
        phase="canonical_removed",
        custody_targets=tuple(
            replace(
                target,
                key_reference=link_key_reference(
                    target.owner_kind,
                    **PersonalContextLinkService._key_binding(asdict(target.binding)),
                ),
                key_protector_id=link_key_custodian_id(custodian),
                custody_reference="",
            )
            if target.binding is not None
            else target
            for target in value.custody_targets
        ),
    )
    with pytest.raises(PurgeJournalError), case[2].lifecycle.mutation(case[3]):
        case[2].state_repository.advance_personal_context_purge(
            receipt=case[5],
            expected_phase="received",
            phase="canonical_removed",
            sealed_journal=case[2].receipt_protector.seal(updated),
        )
    assert _stored(case) == value


def test_inventory_partial_history_does_not_guess_storage_custody(canonical):
    case = _case(canonical)
    integrity = _history(case, kinds=("link_integrity",))[0]
    _begin(case)
    value = _complete(case)
    links = [target for target in value.custody_targets if target.binding]
    assert links[0] == integrity
    assert links[1].owner_kind == "link_storage"
    assert links[1].key_reference is None and links[1].key_protector_id is None


def test_inventory_preserves_noncolliding_foreign_history(canonical):
    case = _case(canonical)
    binding = case[5].binding
    foreign_owner = replace(binding.owner, profile_id="foreign-profile")
    foreign = replace(
        binding,
        owner=foreign_owner,
        profile_id=foreign_owner.profile_id,
        authenticated_principal_id="other-principal",
        device_id="other-device",
    )
    origins = _history(case, foreign)
    _begin(case)
    assert _complete(case).inventory_complete
    assert case[2].state_repository.list_personal_context_link_custody() == origins


def test_source_authentication_never_spans_inventory_sql(canonical, monkeypatch):
    from contextlib import contextmanager

    case = _case(canonical)
    _history(case)
    _begin(case)
    state = case[2].state_repository
    active = []

    def wrap(method):
        @contextmanager
        def tracked(*args, **kwargs):
            with method(*args, **kwargs) as conn:
                active.append(conn)
                try:
                    yield conn
                finally:
                    active.pop()

        return tracked

    original = case[2].receipt_protector.open_link_custody
    calls = []

    def observed(*args, **kwargs):
        assert not active
        calls.append(True)
        return original(*args, **kwargs)

    for name in ("_purge_discovery_transaction", "_purge_control_transaction"):
        monkeypatch.setattr(state, name, wrap(getattr(state, name)))
    monkeypatch.setattr(case[2].receipt_protector, "open_link_custody", observed)
    assert _complete(case).inventory_complete and calls


@pytest.mark.parametrize(
    "history_kind",
    ["retained", "foreign_alias", "foreign_storage", "same_binding", "corrupt_foreign"],
)
@pytest.mark.parametrize("boundary", ["canonical", "interview"])
def test_legacy_complete_proof_cannot_hide_history_from_canonical_cleanup(
    canonical, history_kind, boundary
):
    from tldw_chatbook.Personal_Context.service import PersonalContextService

    case = _case(canonical)
    binding = case[5].binding
    if history_kind == "retained":
        historical = replace(binding, server_profile_id="retained")
    elif history_kind == "same_binding":
        historical = binding
    else:
        owner = replace(binding.owner, profile_id="foreign-profile")
        historical = replace(binding, owner=owner, profile_id=owner.profile_id)
        if history_kind == "foreign_storage":
            historical = replace(
                historical, authenticated_principal_id="other-principal"
            )
        elif history_kind == "corrupt_foreign":
            historical = replace(historical, server_profile_id="unrelated")
    _history(case, historical)
    if boundary == "interview":
        case[0].save(
            "session-1", {"answer": "secret"}, expires_at=NOW + timedelta(days=1)
        )
    _begin(case)
    recovery = PersonalContextService.for_server_purge(
        owner=case[3], lifecycle=case[2].lifecycle, journal_verifier=case[4]
    )
    with case[2].lifecycle.mutation(case[3]):
        candidate = replace(
            _stored(case),
            inventory_complete=True,
            custody_targets=(
                recovery._repository.canonical_purge_custody_target(case[5]),
                *_recovery(case).purge_custody_targets(
                    owner=case[3],
                    generation=binding.linked_generation,
                ),
                *(
                    PersonalContextPurgeCustodyTarget(kind, case[3], binding=binding)
                    for kind in ("link_integrity", "link_storage")
                ),
            ),
        )
        # Reproduce the authenticated complete proof the preceding consumer
        # could publish while ignoring the already durable source history.
        with sqlite3.connect(case[2].state_repository.db_path) as connection:
            connection.execute(
                "UPDATE personal_context_purge_journals SET inventory_complete = 1, sealed_journal = ?",
                (case[2].receipt_protector.seal(candidate),),
            )
            if history_kind == "corrupt_foreign":
                guard = connection.execute(
                    "SELECT sql FROM sqlite_master WHERE name = 'link_custody_guard_update'"
                ).fetchone()[0]
                connection.execute("DROP TRIGGER link_custody_guard_update")
                connection.execute(
                    "UPDATE personal_context_link_custody SET sealed_custody = X'00'"
                )
                connection.execute(guard)
    with pytest.raises(PurgeJournalError):
        if boundary == "canonical":
            recovery.apply_confirmed_server_purge(case[5])
        else:
            _recovery(case).fence_server_purge(journal=candidate)
    if boundary == "interview":
        with sqlite3.connect(case[0]._path) as connection:
            assert connection.execute(
                "SELECT session_id FROM interview_drafts"
            ).fetchall() == [("session-1",)]
        assert not case[1].is_empty
    with sqlite3.connect(canonical[0].db_path) as connection:
        assert connection.execute("SELECT destroyed FROM profile_meta").fetchone() == (
            0,
        )
        assert connection.execute(
            "SELECT 1 FROM object_heads WHERE object_id = ?", (canonical[4].record_id,)
        ).fetchone()


@pytest.mark.parametrize("boundary", ["inventory", "sync_cleanup"])
def test_owner_transaction_rechecks_history_after_authentication(
    canonical, monkeypatch, tmp_path, boundary
):
    from contextlib import contextmanager

    case = _case(canonical)
    _history(case)
    owner = replace(
        case[3],
        canonical_db_path=str(tmp_path / "other-profile.db"),
        profile_id="foreign-profile",
    )
    binding = replace(
        case[5].binding,
        owner=owner,
        profile_id=owner.profile_id,
        server_profile_id="unrelated-server",
    )
    custodian = InMemoryPersonalContextLinkKeyCustodian()
    origin = PersonalContextPurgeCustodyTarget(
        "link_integrity",
        owner,
        binding=binding,
        key_reference=link_key_reference(
            "link_integrity", **PersonalContextLinkService._key_binding(asdict(binding))
        ),
        key_protector_id=link_key_custodian_id(custodian),
    )
    sealed = case[2].receipt_protector.seal_link_custody(origin, create=True)
    _begin(case)
    if boundary == "sync_cleanup":
        _complete(case)
    state = case[2].state_repository
    original = state._purge_control_transaction

    @contextmanager
    def changed():
        with sqlite3.connect(state.db_path) as connection:
            connection.execute(
                "INSERT INTO personal_context_link_custody VALUES (?, ?, ?, ?, ?, ?)",
                (
                    purge_binding_digest(binding),
                    origin.owner_kind,
                    owner.canonical_db_path,
                    owner.profile_id,
                    json.dumps(asdict(binding), sort_keys=True, separators=(",", ":")),
                    sealed,
                ),
            )
        with original() as connection:
            yield connection

    monkeypatch.setattr(state, "_purge_control_transaction", changed)
    with pytest.raises(PurgeJournalError):
        if boundary == "inventory":
            _complete(case)
        else:
            state.remove_personal_context_sync_content(
                receipt=case[5], lifecycle=case[2].lifecycle, journal_verifier=case[4]
            )
    assert _stored(case).phase == "received" and not canonical[3].is_empty


def test_complete_inventory_preserves_content_and_keys(canonical):
    profile, _service, registry, content_keys, record = canonical
    case = _case(canonical)
    drafts, keys = case[:2]
    drafts.save("session-1", {"answer": "secret"}, expires_at=NOW + timedelta(days=1))
    _link(registry, case[5].binding)
    _begin(case)
    content_keys.calls.clear()
    value = _complete(case)
    assert value.inventory_complete and value.phase == "received"
    assert [(t.owner_kind, t.session_id) for t in value.custody_targets] == [
        ("canonical", None),
        ("interview", "session-1"),
        ("link_integrity", None),
        ("link_storage", None),
    ]
    assert content_keys.calls == [] and not keys.is_empty
    with sqlite3.connect(profile.db_path) as connection:
        assert connection.execute("SELECT destroyed FROM profile_meta").fetchone() == (
            0,
        )
        assert connection.execute(
            "SELECT 1 FROM object_heads WHERE object_id = ?", (record.record_id,)
        ).fetchone()
    assert _stored(case) == value


def test_two_authenticated_retained_bindings_are_inventoried(canonical):
    case = _case(canonical)
    registry, barrier = case[2], case[5]
    retained = replace(
        barrier.binding, server_profile_id="retained", device_id="old-device"
    )
    _link(registry, barrier.binding)
    _link(registry, retained)
    _begin(case)
    _begin(case, receipt(retained))
    value = _complete(case)
    assert {t.binding for t in value.custody_targets if t.binding} == {
        barrier.binding,
        retained,
    }
    assert len(value.custody_targets) == 5


def test_unproved_retained_binding_cannot_be_promoted_from_link_row(canonical):
    case = _case(canonical)
    _link(case[2], replace(case[5].binding, server_profile_id="unproved"))
    _begin(case)
    with pytest.raises(PurgeJournalError):
        _complete(case)
    assert not _stored(case).inventory_complete and not canonical[3].is_empty


@pytest.mark.parametrize(
    "damage", ["uncommitted", "different_receipt", "corrupt_receipt"]
)
def test_inventory_requires_exact_committed_proof_before_owner_reads(
    canonical, monkeypatch, damage
):
    case = _case(canonical)
    if damage != "uncommitted":
        _begin(case)
    barrier = case[5]
    if damage == "different_receipt":
        barrier = replace(barrier, server_cursor=barrier.server_cursor + 1)
    if damage == "corrupt_receipt":
        with sqlite3.connect(case[2].state_repository.db_path) as connection:
            connection.execute(
                "UPDATE personal_context_purge_journals SET sealed_journal = X'00'"
            )
    opened = []
    original = PersonalContextRepository._connect

    def tracked(self):
        opened.append(True)
        return original(self)

    monkeypatch.setattr(PersonalContextRepository, "_connect", tracked)
    with pytest.raises(PurgeJournalError):
        _complete(case, barrier=barrier)
    assert opened == []


@pytest.mark.parametrize(
    "column,value", [("profile_id", "successor"), ("purge_generation", 3)]
)
def test_inventory_rejects_changed_canonical_owner(canonical, column, value):
    case = _case(canonical)
    _begin(case)
    with sqlite3.connect(canonical[0].db_path) as connection:
        sql = {
            "profile_id": "UPDATE profile_meta SET profile_id = ?",
            "purge_generation": "UPDATE profile_meta SET purge_generation = ?",
        }[column]
        connection.execute(sql, (value,))
    with pytest.raises(PurgeJournalError):
        _complete(case)
    assert not _stored(case).inventory_complete


def test_inventory_retry_does_not_reconstruct_lost_source_references(
    canonical, monkeypatch
):
    case = _case(canonical)
    case[0].save("session-1", {"answer": "secret"}, expires_at=NOW + timedelta(days=1))
    _begin(case)
    value = _complete(case)
    with sqlite3.connect(case[0]._path) as connection:
        connection.execute("DELETE FROM interview_drafts")

    def forbidden(*args, **kwargs):
        raise AssertionError(
            "complete inventory must not enumerate source owners again"
        )

    monkeypatch.setattr(PersonalContextRepository, "_connect", forbidden)
    assert _complete(case) == value


def test_inventory_absent_draft_store_is_not_created(canonical):
    case = _case(canonical)
    case[0]._path.unlink()
    _begin(case)
    assert len(_complete(case).custody_targets) == 3
    assert not case[0]._path.exists()


def test_inventory_draft_authentication_failure_preserves_incomplete_proof(canonical):
    case = _case(canonical)
    case[0].save("session-1", {"answer": "secret"}, expires_at=NOW + timedelta(days=1))
    with sqlite3.connect(case[0]._path) as connection:
        connection.execute("UPDATE interview_drafts SET owner_profile_id = 'other'")
    _begin(case)
    with pytest.raises(PurgeJournalError):
        _complete(case)
    assert not _stored(case).inventory_complete and not case[1].is_empty


def test_inventory_rejects_ordinary_draft_owner_composition(canonical):
    case = _case(canonical)
    _begin(case)
    with pytest.raises(PurgeJournalError):
        _complete(case, interviews=case[0])
    assert not _stored(case).inventory_complete


@pytest.mark.parametrize("point", ["seal", "commit"])
def test_inventory_failure_before_commit_keeps_references_and_keys(
    canonical, monkeypatch, point
):
    case = _case(canonical)
    case[0].save("session-1", {"answer": "secret"}, expires_at=NOW + timedelta(days=1))
    _begin(case)

    def interrupted(*args, **kwargs):
        raise OSError("inventory persistence interrupted")

    target = case[2].receipt_protector if point == "seal" else case[2].state_repository
    method = "seal" if point == "seal" else "complete_personal_context_purge_inventory"
    monkeypatch.setattr(target, method, interrupted)
    with pytest.raises(OSError, match="inventory persistence interrupted"):
        _complete(case)
    assert not _stored(case).inventory_complete
    assert not case[1].is_empty and not canonical[3].is_empty
    with sqlite3.connect(case[0]._path) as connection:
        assert connection.execute(
            "SELECT session_id FROM interview_drafts"
        ).fetchall() == [("session-1",)]


def test_inventory_serialization_is_held_through_seal_and_commit(
    canonical, monkeypatch
):
    case = _case(canonical)
    _begin(case)
    registry, owner = case[2:4]
    contender = PersonalContextLifecycle(
        state_repository=registry.state_repository, timeout=0
    )
    visited = []

    def contend():
        with pytest.raises(PersonalContextLifecycleBusy), contender.mutation(owner):
            pass

    def wrap(method, label):
        def checked(*args, **kwargs):
            with ThreadPoolExecutor(max_workers=1) as pool:
                pool.submit(contend).result(timeout=10)
            visited.append(label)
            return method(*args, **kwargs)

        return checked

    monkeypatch.setattr(
        registry.receipt_protector,
        "seal",
        wrap(registry.receipt_protector.seal, "seal"),
    )
    monkeypatch.setattr(
        registry.state_repository,
        "complete_personal_context_purge_inventory",
        wrap(
            registry.state_repository.complete_personal_context_purge_inventory,
            "commit",
        ),
    )
    assert _complete(case).inventory_complete
    assert visited == ["seal", "commit"]


def test_inventory_refuses_uncovered_retained_device(canonical):
    from Tests.Sync_Interop.test_personal_context_purge_cleanup import seed

    case = _case(canonical)
    barrier, registry = case[5], case[2]
    seed(
        (registry.state_repository, None, None, None),
        profile=barrier.binding.profile_id,
        device="unproved-old-device",
    )
    # The one authenticated receipt proves only its own current device.
    with sqlite3.connect(registry.state_repository.db_path) as connection:
        connection.execute("DELETE FROM personal_context_link_state")
    _begin(case)
    with pytest.raises(PurgeJournalError):
        _complete(case)
    assert not _stored(case).inventory_complete


def test_inventory_refuses_uncovered_canonical_marker(canonical):
    from Tests.Sync_Interop.test_personal_context_purge_state import insert_raw, raw_row

    case = _case(canonical)
    link = case[5].binding
    with sqlite3.connect(canonical[0].db_path) as connection:
        row = raw_row(connection, "first_link_rebaseline_commit")
        row.update(
            target_profile_id=link.profile_id,
            target_purge_generation=link.linked_generation,
            target_integrity_key_id=link.integrity_key_id,
            target_key_record_id="unproved-key",
        )
        insert_raw(connection, "first_link_rebaseline_commit", row)
    _begin(case)
    with pytest.raises(PurgeJournalError):
        _complete(case)
    assert not _stored(case).inventory_complete


@pytest.mark.parametrize(
    "table",
    [
        "sync_v2_remote_heads",
        "sync_v2_source_projection_receipts",
        "sync_v2_conflict_reviews",
    ],
)
def test_inventory_refuses_owned_copies_without_retained_binding(canonical, table):
    from Tests.Sync_Interop.test_personal_context_purge_state import insert_raw, raw_row

    case = _case(canonical)
    with sqlite3.connect(case[2].state_repository.db_path) as connection:
        row = raw_row(connection, table)
        row.update(
            server_profile_id="unproved-server",
            authenticated_principal_id="unproved-principal",
            dataset_id="unproved-dataset",
            domain="personal_context.manifest",
        )
        if table == "sync_v2_remote_heads":
            row["object_id"] = case[5].binding.profile_id
        elif table == "sync_v2_source_projection_receipts":
            row["source_entity_id"] = case[5].binding.profile_id
        else:
            row["details"] = json.dumps({"profile_id": case[5].binding.profile_id})
        insert_raw(connection, table, row)
    _begin(case)
    with pytest.raises(PurgeJournalError):
        _complete(case)
    assert not _stored(case).inventory_complete


@pytest.mark.parametrize(
    "table",
    [
        "sync_v2_remote_heads",
        "sync_v2_source_projection_receipts",
        "sync_v2_conflict_reviews",
    ],
)
def test_inventory_refuses_retained_canonical_record_without_binding(canonical, table):
    from Tests.Sync_Interop.test_personal_context_purge_state import insert_raw, raw_row

    case = _case(canonical)
    record = canonical[4]
    with sqlite3.connect(case[2].state_repository.db_path) as connection:
        row = raw_row(connection, table)
        row.update(
            server_profile_id="unproved-server",
            authenticated_principal_id="unproved-principal",
            dataset_id="unproved-dataset",
            domain="personal_context.record",
        )
        if table == "sync_v2_remote_heads":
            row["object_id"] = record.record_id
        elif table == "sync_v2_source_projection_receipts":
            row["source_entity_id"] = record.record_id
        else:
            row["details"] = json.dumps({"object_id": record.record_id})
        insert_raw(connection, table, row)
    _begin(case)
    with pytest.raises(PurgeJournalError):
        _complete(case)
    assert not _stored(case).inventory_complete


@pytest.mark.parametrize(
    "device,blocked", [("device-1", True), ("other-device", False)]
)
def test_inventory_proves_storage_alias_ownership_before_any_cleanup(
    canonical, device, blocked
):
    from Tests.Sync_Interop.test_personal_context_purge_cleanup import seed

    case = _case(canonical)
    registry = case[2]
    seed(
        (registry.state_repository, None, None, None),
        principal="other-principal",
        profile="other-profile",
        device=device,
    )
    with sqlite3.connect(registry.state_repository.db_path) as connection:
        connection.execute("DELETE FROM personal_context_link_state")
    _begin(case)
    if blocked:
        with pytest.raises(PurgeJournalError):
            _complete(case)
        assert not _stored(case).inventory_complete
    else:
        assert _complete(case).inventory_complete
    assert not canonical[3].is_empty


@pytest.mark.parametrize("details", ["not-json", "[]"])
def test_inventory_refuses_unreadable_review_provenance(canonical, details):
    from Tests.Sync_Interop.test_personal_context_purge_state import insert_raw, raw_row

    case = _case(canonical)
    with sqlite3.connect(case[2].state_repository.db_path) as connection:
        row = raw_row(connection, "sync_v2_conflict_reviews")
        row.update(
            server_profile_id="unproved-server",
            authenticated_principal_id="unproved-principal",
            dataset_id="unproved-dataset",
            domain="personal_context.record",
            details=details,
        )
        insert_raw(connection, "sync_v2_conflict_reviews", row)
    _begin(case)
    with pytest.raises(PurgeJournalError):
        _complete(case)
    assert not _stored(case).inventory_complete
