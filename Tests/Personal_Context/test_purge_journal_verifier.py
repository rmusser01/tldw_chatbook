"""A constructed receipt is not authority; only committed complete proof is."""

from __future__ import annotations

import importlib
import sqlite3
from dataclasses import replace

import pytest

from Tests.Personal_Context.test_purge_journal import journal, receipt
from Tests.Personal_Context.test_purge_lifecycle import (
    admit,
    lifecycle,
)
from Tests.Personal_Context.test_purge_lifecycle import (
    control as control_fixture,
)
from tldw_chatbook.Personal_Context.key_protector import ProfileLockedError

control = control_fixture


def verifier(control):
    store, custody, _value, _keys = control
    module = importlib.import_module("tldw_chatbook.Personal_Context.purge_journal")
    return module.PurgeJournalVerifier(
        lifecycle=lifecycle(store), receipt_protector=custody
    )


def test_exact_committed_complete_received_is_authority_before_canonical_fence(control):
    value = admit(control, complete=True)
    assert (
        verifier(control).require_committed(value.receipt, allowed_phases=("received",))
        == value
    )


@pytest.mark.parametrize("sealed", [False, True])
def test_fabricated_or_sealed_uncommitted_receipt_is_not_authority(control, sealed):
    _store, custody, value, _keys = control
    if sealed:
        custody.seal(value, create=True)
    with pytest.raises(ProfileLockedError):
        verifier(control).require_committed(value.receipt, allowed_phases=("received",))


def test_incomplete_committed_inventory_never_authorizes_destruction(control):
    value = admit(control)
    with pytest.raises(ProfileLockedError):
        verifier(control).require_committed(value.receipt, allowed_phases=("received",))


@pytest.mark.parametrize(
    "field,changed",
    [
        ("envelope_id", "different"),
        ("client_envelope_id", "different"),
        ("server_cursor", 13),
        ("purge_generation", 10),
        ("publication_batch_id", "different"),
        ("profile_publication_sequence", 8),
        ("payload_hash", "hmac-sha256-v1:" + "c" * 64),
        ("barrier_digest", "sha256:" + "c" * 64),
        ("ack_idempotency_key", "different"),
    ],
)
def test_receipt_identity_must_equal_committed_proof(control, field, changed):
    value = admit(control, complete=True)
    with pytest.raises(ProfileLockedError):
        verifier(control).require_committed(
            replace(value.receipt, **{field: changed}), allowed_phases=("received",)
        )


@pytest.mark.parametrize(
    "field,changed",
    [
        ("server_profile_id", "different"),
        ("authority_id", "different"),
        ("dataset_id", "different"),
        ("device_id", "different"),
        ("integrity_key_id", "different"),
        ("key_record_id", "different"),
        ("authenticated_principal_id", "different"),
        ("linked_generation", 2),
    ],
)
def test_full_binding_is_required_not_just_profile_or_public_digest(
    control, field, changed
):
    value = admit(control, complete=True)
    changed_receipt = replace(
        value.receipt, binding=replace(value.receipt.binding, **{field: changed})
    )
    with pytest.raises(ProfileLockedError):
        verifier(control).require_committed(
            changed_receipt, allowed_phases=("received",)
        )


@pytest.mark.parametrize(
    "phases", [(), ("unknown",), ["received"], "received", (True,)]
)
def test_invalid_phase_policy_cannot_widen_recovery_authority(control, phases):
    value = admit(control, complete=True)
    with pytest.raises(ProfileLockedError):
        verifier(control).require_committed(value.receipt, allowed_phases=phases)


def test_every_call_reloads_phase_and_stable_application_identity(control):
    store, custody, _value, _keys = control
    value = admit(control, complete=True)
    check = verifier(control)
    assert check.require_committed(value.receipt, allowed_phases=("received",)) == value
    advanced = replace(value, phase="canonical_removed")
    store.advance_personal_context_purge(
        receipt=value.receipt,
        expected_phase="received",
        phase=advanced.phase,
        sealed_journal=custody.seal(advanced),
    )
    with pytest.raises(ProfileLockedError):
        check.require_committed(value.receipt, allowed_phases=("received",))
    assert (
        check.require_committed(value.receipt, allowed_phases=("canonical_removed",))
        == advanced
    )


@pytest.mark.parametrize(
    "damage",
    [
        "missing_key",
        "bad_blob",
        "missing_fence",
        "wrong_fence",
        "untrusted_phase",
        "missing_registry",
    ],
)
def test_verifier_rechecks_custody_metadata_and_atomic_fence_after_a_prior_success(
    control, damage
):
    store, custody, _value, keys = control
    value = admit(control, complete=True)
    check = verifier(control)
    check.require_committed(value.receipt, allowed_phases=("received",))
    if damage == "missing_key":
        keys.delete(custody.key_reference(value.receipt.binding))
    elif damage == "missing_registry":
        store.db_path.unlink()
    else:
        with sqlite3.connect(store.db_path) as conn:
            if damage == "bad_blob":
                conn.execute(
                    "UPDATE personal_context_purge_journals SET sealed_journal = ?",
                    (b"bad",),
                )
            elif damage == "missing_fence":
                conn.execute("DELETE FROM personal_context_purge_owner_fences")
            elif damage == "wrong_fence":
                conn.execute(
                    "UPDATE personal_context_purge_owner_fences SET purge_generation = 10"
                )
            else:
                conn.execute(
                    "UPDATE personal_context_purge_journals SET phase = 'canonical_removed'"
                )
    with pytest.raises(ProfileLockedError):
        check.require_committed(
            value.receipt, allowed_phases=("received", "canonical_removed")
        )


def test_serialization_does_not_mistake_a_purge_fence_for_recovery_denial(control):
    store, _custody, _value, _keys = control
    value = admit(control, complete=True)
    guard = lifecycle(store)
    with guard.mutation(value.receipt.binding.owner):
        with pytest.raises(ProfileLockedError):
            guard.assert_admissible(value.receipt.binding.owner)
        assert (
            verifier(control).require_committed(
                value.receipt, allowed_phases=("received",)
            )
            == value
        )


def test_new_retained_binding_after_inventory_commit_requires_resolution(control):
    store, custody, _value, _keys = control
    value = admit(control, complete=True)
    retained = replace(
        value.receipt.binding,
        device_id="older-device",
        integrity_key_id="older-integrity",
        key_record_id="older-key-record",
    )
    additional = journal(receipt(retained))
    store.begin_personal_context_purge(
        additional.receipt, sealed_journal=custody.seal(additional, create=True)
    )
    with pytest.raises(ProfileLockedError):
        verifier(control).require_committed(value.receipt, allowed_phases=("received",))


@pytest.mark.parametrize("value", [None, "sha256:" + "b" * 64, {}])
def test_not_a_receipt_never_authorizes_recovery(control, value):
    admit(control, complete=True)
    with pytest.raises(ProfileLockedError):
        verifier(control).require_committed(value, allowed_phases=("received",))


def test_uncovered_retained_scope_is_not_complete_cleanup_authority(control):
    store, _custody, _value, _keys = control
    value = admit(control, complete=True)
    with sqlite3.connect(store.db_path) as conn:
        conn.execute(
            "INSERT INTO personal_context_purge_bound_scopes VALUES (?, ?, ?, ?, ?, ?)",
            (
                value.receipt.binding.owner.canonical_db_path,
                "profile-1",
                "older-server",
                "older-principal",
                "older-dataset",
                "server:older-server:older-principal:",
            ),
        )
    with pytest.raises(ProfileLockedError):
        verifier(control).require_committed(value.receipt, allowed_phases=("received",))
