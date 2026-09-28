"""Authenticated control-only journal invariants and independent key recovery."""

from __future__ import annotations

import importlib
from dataclasses import FrozenInstanceError, asdict, replace

import keyring
import pytest
from hypothesis import given
from hypothesis import strategies as st

from tldw_chatbook.Personal_Context import purge_models as models
from tldw_chatbook.Personal_Context.key_protector import (
    InMemoryProfileKeyProtector,
    PassphraseProfileKeyProtector,
    ProfileLockedError,
    build_purge_receipt_key_protector,
)


def binding(path, *, profile="profile-1", server="server-1"):
    return models.PersonalContextPurgeBinding(
        owner=models.PersonalContextOwner(str(path), profile),
        server_profile_id=server,
        authority_id="authority-1",
        dataset_id="dataset-1",
        device_id="device-1",
        profile_id=profile,
        integrity_key_id="integrity-1",
        key_record_id="key-record-1",
        authenticated_principal_id="principal-1",
        linked_generation=1,
    )


def receipt(link):
    return models.PersonalContextPurgeReceipt(
        binding=link,
        envelope_id="envelope-1",
        client_envelope_id="client-envelope-1",
        server_cursor=12,
        purge_generation=9,
        publication_batch_id="batch-1",
        profile_publication_sequence=7,
        batch_ordinal=0,
        batch_size=1,
        payload_hash="hmac-sha256-v1:" + "a" * 64,
        barrier_digest="sha256:" + "b" * 64,
        ack_idempotency_key="purge-ack-1",
    )


def journal(barrier, *, complete=False, canonical_custody=None):
    targets = (
        tuple(
            models.PersonalContextPurgeCustodyTarget(
                owner_kind=kind,
                owner=barrier.binding.owner,
                binding=None if kind == "canonical" else barrier.binding,
                **(
                    dict(
                        zip(
                            ("key_reference", "key_protector_id"),
                            canonical_custody,
                            strict=True,
                        )
                    )
                    if kind == "canonical" and canonical_custody is not None
                    else {}
                ),
            )
            for kind in ("canonical", "link_integrity", "link_storage")
        )
        if complete
        else ()
    )
    return models.PersonalContextPurgeJournal(
        receipt=barrier,
        applied_at="2026-09-26T12:00:00+00:00",
        phase="received",
        inventory_complete=complete,
        custody_targets=targets,
    )


def protector(keys):
    return importlib.import_module(
        "tldw_chatbook.Personal_Context.purge_journal"
    ).PurgeReceiptProtector(keys)


def test_control_receipt_round_trip_is_frozen_and_key_independent(tmp_path):
    value = journal(receipt(binding(tmp_path / "canonical.db")), complete=True)
    keys = InMemoryProfileKeyProtector()
    custody = protector(keys)
    sealed = custody.seal(value, create=True)
    assert b"principal-1" not in sealed
    assert b"profile-1" not in sealed
    assert custody.open(sealed, binding=value.receipt.binding) == value
    with pytest.raises(FrozenInstanceError):
        value.phase = "acknowledged"


@pytest.mark.parametrize(
    "field",
    [
        "server_profile_id",
        "dataset_id",
        "device_id",
        "key_record_id",
        "authenticated_principal_id",
        "linked_generation",
    ],
)
def test_exact_binding_changes_cannot_open_sealed_receipt(tmp_path, field):
    value = journal(receipt(binding(tmp_path / "canonical.db")))
    keys = InMemoryProfileKeyProtector()
    custody = protector(keys)
    sealed = custody.seal(value, create=True)
    changed = replace(
        value.receipt.binding, **{field: 2 if field == "linked_generation" else "other"}
    )
    with pytest.raises(ProfileLockedError):
        custody.open(sealed, binding=changed)


@pytest.mark.parametrize("damage", ["changed", "truncated", "oversized", "extra_body"])
def test_tampered_journal_cannot_be_recovery_authority(tmp_path, damage):
    value = journal(receipt(binding(tmp_path / "canonical.db")))
    custody = protector(InMemoryProfileKeyProtector())
    sealed = custody.seal(value, create=True)
    if damage == "changed":
        sealed = sealed.replace(b'"nonce":"', b'"nonce":"A', 1)
    elif damage == "truncated":
        sealed = sealed[:-5]
    elif damage == "oversized":
        sealed = b"x" * (1024 * 1024 + 1)
    else:
        sealed = sealed[:-1] + b',"record_body":"PRIVATE-CANARY"}'
    with pytest.raises(ProfileLockedError) as error:
        custody.open(sealed, binding=value.receipt.binding)
    assert "PRIVATE-CANARY" not in str(error.value)


def test_recovery_never_creates_missing_receipt_keys(tmp_path):
    value = journal(receipt(binding(tmp_path / "canonical.db")))
    keys = InMemoryProfileKeyProtector()
    custody = protector(keys)
    with pytest.raises(ProfileLockedError):
        custody.seal(value)
    assert keys.is_empty
    sealed = custody.seal(value, create=True)
    keys.clear_without_authorization()
    with pytest.raises(ProfileLockedError):
        custody.open(sealed, binding=value.receipt.binding)
    assert keys.is_empty


def test_real_passphrase_journal_survives_old_content_key_deletion(
    tmp_path, monkeypatch
):
    class UnavailableKeyring:
        priority = 0

    monkeypatch.setattr(keyring, "get_keyring", UnavailableKeyring)
    directory = tmp_path / "receipts"
    directory.mkdir(mode=0o700)
    old = PassphraseProfileKeyProtector(
        tmp_path / "canonical.keys", lambda: "old-passphrase"
    )
    old.load_or_create("canonical")
    value = journal(receipt(binding(tmp_path / "canonical.db")), complete=True)

    def reopen():
        return protector(
            build_purge_receipt_key_protector(
                private_directory=directory,
                passphrase_provider=lambda: "receipt-passphrase",
            )
        )

    sealed = reopen().seal(value, create=True)
    old.delete("canonical")
    assert reopen().open(sealed, binding=value.receipt.binding) == value


def test_single_file_canonical_protector_is_not_receipt_custody(tmp_path):
    old = PassphraseProfileKeyProtector(
        tmp_path / "canonical.keys", lambda: "passphrase"
    )
    with pytest.raises(ProfileLockedError):
        protector(old)
    assert not (tmp_path / "canonical.keys").exists()


@pytest.mark.parametrize(
    "changes",
    [
        {"phase": "unknown"},
        {"phase": "canonical_removed"},
        {"inventory_complete": 1},
        {"applied_at": "no-time"},
        {"applied_at": "2026-09-26T12:00:00"},
        {"attention_code": "PRIVATE BODY"},
        {"attention_code": "x" * 129},
    ],
)
def test_invalid_control_metadata_cannot_be_sealed(tmp_path, changes):
    value = journal(receipt(binding(tmp_path / "canonical.db")))
    with pytest.raises((ValueError, TypeError)):
        replace(value, **changes)


def test_complete_inventory_requires_primary_link_keys_and_unique_targets(tmp_path):
    value = journal(receipt(binding(tmp_path / "canonical.db")), complete=True)
    for targets in ((), value.custody_targets[:1], value.custody_targets * 2):
        with pytest.raises(ValueError):
            replace(value, custody_targets=targets)


def test_incomplete_inventory_cannot_authorize_confirmed_deletion(tmp_path):
    value = journal(receipt(binding(tmp_path / "canonical.db")), complete=True)
    with pytest.raises(ValueError):
        replace(value, inventory_complete=False)
    with pytest.raises(ValueError):
        replace(value, phase="keys_removed")


@pytest.mark.parametrize(
    "changes",
    [
        {"custody_reference": "../canonical.keys"},
        {"deleted": 1},
        {"owner_kind": "unknown"},
        {"session_id": "unbound-session"},
        {"custody_reference": None},
        {"custody_reference": False},
        {"custody_reference": 0},
    ],
)
def test_custody_target_rejects_redirected_or_untyped_proof(tmp_path, changes):
    value = journal(receipt(binding(tmp_path / "canonical.db")), complete=True)
    with pytest.raises((ValueError, TypeError)):
        replace(value.custody_targets[0], **changes)


def test_other_owner_or_newer_retained_binding_cannot_enter_inventory(tmp_path):
    value = journal(receipt(binding(tmp_path / "canonical.db")), complete=True)
    other = replace(
        value.custody_targets[0],
        owner=models.PersonalContextOwner(str(tmp_path / "other.db"), "other"),
        custody_reference="",
    )
    with pytest.raises(ValueError):
        replace(value, custody_targets=(other, *value.custody_targets[1:]))
    newer = replace(
        value.receipt.binding, linked_generation=value.receipt.purge_generation
    )
    with pytest.raises(ValueError):
        replace(
            value,
            custody_targets=(
                value.custody_targets[0],
                *(
                    replace(target, binding=newer, custody_reference="")
                    for target in value.custody_targets[1:]
                ),
            ),
        )


def test_journal_cannot_retain_unknown_body_fields(tmp_path):
    value = journal(receipt(binding(tmp_path / "canonical.db")))
    with pytest.raises(TypeError):
        models.PersonalContextPurgeJournal(
            **{**asdict(value), "record_body": "PRIVATE-CANARY"}
        )


@given(st.binary(min_size=0, max_size=2048))
def test_random_untrusted_sealed_bytes_never_create_custody(sealed):
    keys = InMemoryProfileKeyProtector()
    custody = protector(keys)
    with pytest.raises(ProfileLockedError):
        custody.open(sealed, binding=binding("/private/tmp/property-profile.db"))
    assert keys.is_empty


@pytest.mark.parametrize(
    "state", ["no_barrier", "retry_required", "acknowledged", "attention_required"]
)
def test_recovery_result_is_frozen_bounded_control_metadata(state):
    value = models.PersonalContextPurgeResult(
        state, generation=9, reason="custody_pending"
    )
    with pytest.raises(FrozenInstanceError):
        value.generation = 10


@pytest.mark.parametrize(
    "changes",
    [
        {"state": "unknown"},
        {"generation": True},
        {"generation": 0},
        {"reason": "PRIVATE BODY"},
        {"reason": False},
    ],
)
def test_recovery_result_rejects_untyped_or_unbounded_metadata(changes):
    with pytest.raises((ValueError, TypeError)):
        models.PersonalContextPurgeResult(**{"state": "retry_required", **changes})


@given(
    st.lists(
        st.text(
            alphabet="abcdefghijklmnopqrstuvwxyz0123456789", min_size=1, max_size=32
        ),
        unique=True,
        max_size=8,
    )
)
def test_sealed_inventory_roundtrip_with_distinct_interview_sessions(sessions):
    value = journal(
        receipt(binding("/private/tmp/property-inventory.db")), complete=True
    )
    owner = value.receipt.binding.owner
    value = replace(
        value,
        custody_targets=value.custody_targets
        + tuple(
            models.PersonalContextPurgeCustodyTarget(
                "interview", owner, session_id=session
            )
            for session in sessions
        ),
    )
    custody = protector(InMemoryProfileKeyProtector())
    assert (
        custody.open(custody.seal(value, create=True), binding=value.receipt.binding)
        == value
    )
