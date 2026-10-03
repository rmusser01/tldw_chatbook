"""A binding proves a key name, not its original link custodian."""

from __future__ import annotations

import json
from dataclasses import asdict, replace

import pytest
from hypothesis import given
from hypothesis import strategies as st

from Tests.Personal_Context.test_purge_link_key_cleanup import (
    Keyring,
    destroy,
    key_binding,
)
from Tests.Sync_Interop.test_personal_context_purge_cleanup import cleanup, commit, seed
from Tests.Sync_Interop.test_personal_context_purge_cleanup import control as _control
from tldw_chatbook.Personal_Context import link_key_custody as custody
from tldw_chatbook.Personal_Context.key_protector import ProfileLockedError
from tldw_chatbook.Personal_Context.purge_journal import _decode_journal
from tldw_chatbook.Personal_Context.purge_models import (
    PersonalContextPurgeCustodyTarget,
)

control = _control


@pytest.mark.parametrize("kind", ["link_integrity", "link_storage"])
@pytest.mark.parametrize("origin", ["memory", "native"])
@pytest.mark.parametrize("swept", [False, True])
def test_unbound_inventory_cannot_authorize_empty_memory_substitution(
    control, monkeypatch, kind, origin, swept
):
    if origin == "native":
        monkeypatch.setattr(custody, "is_secure_keyring_backend", lambda _backend: True)
        original = custody.KeyringPersonalContextLinkKeyCustodian(Keyring())
    else:
        original = custody.InMemoryPersonalContextLinkKeyCustodian()
    binding = key_binding(control[2].receipt.binding)
    original.stage(**binding, integrity_key=b"i" * 32)
    storage = original.load_or_create_storage_key(**binding)
    seed(control)
    authority = commit(control)
    if swept:
        cleanup(control, authority)
    target = next(t for t in authority[2].custody_targets if t.owner_kind == kind)
    sealed = control[0].get_personal_context_purge_journal(
        binding=control[2].receipt.binding
    )
    replacement = custody.InMemoryPersonalContextLinkKeyCustodian()
    with pytest.raises(ProfileLockedError, match="link_key_custody_unproven"):
        destroy(authority, replacement, target)
    assert original.load(**binding) == b"i" * 32
    assert original.load_storage_key(**binding) == storage
    assert (
        control[0].get_personal_context_purge_journal(
            binding=control[2].receipt.binding
        )
        == sealed
    )


@pytest.mark.parametrize("kind", ["link_integrity", "link_storage"])
@pytest.mark.parametrize("swept", [False, True])
def test_bound_memory_rejects_copied_key_substitution(control, kind, swept):
    original = custody.InMemoryPersonalContextLinkKeyCustodian()
    replacement = custody.InMemoryPersonalContextLinkKeyCustodian()
    binding = key_binding(control[2].receipt.binding)
    for custodian in (original, replacement):
        custodian.stage(**binding, integrity_key=b"i" * 32)
    storage = original.load_or_create_storage_key(**binding)
    replacement._storage = dict(original._storage)
    seed(control)
    authority = commit(control, custodian=original)
    if swept:
        cleanup(control, authority)
    target = next(t for t in authority[2].custody_targets if t.owner_kind == kind)
    with pytest.raises(ProfileLockedError, match="link_key_custody_unproven"):
        destroy(authority, replacement, target)
    assert original.load(**binding) == replacement.load(**binding) == b"i" * 32
    assert original.load_storage_key(**binding) == storage
    assert replacement.load_storage_key(**binding) == storage


@pytest.mark.parametrize("kind", ["link_integrity", "link_storage"])
@pytest.mark.parametrize("swept", [False, True])
def test_bound_original_memory_deletes_exactly_and_retries(control, kind, swept):
    original = custody.InMemoryPersonalContextLinkKeyCustodian()
    binding = key_binding(control[2].receipt.binding)
    unrelated = {**binding, "dataset_id": "unrelated"}
    original.stage(**binding, integrity_key=b"i" * 32)
    original.stage(**unrelated, integrity_key=b"u" * 32)
    storage = original.load_or_create_storage_key(**binding)
    other_storage = original.load_or_create_storage_key(**unrelated)
    seed(control)
    authority = commit(control, custodian=original)
    if swept:
        cleanup(control, authority)
    target = next(t for t in authority[2].custody_targets if t.owner_kind == kind)
    destroy(authority, original, target)
    destroy(authority, original, target)
    if kind == "link_integrity":
        with pytest.raises(ValueError):
            original.load(**binding)
        assert original.load_storage_key(**binding) == storage
    else:
        with pytest.raises(ValueError):
            original.load_storage_key(**binding)
        assert original.load(**binding) == b"i" * 32
    assert original.load(**unrelated) == b"u" * 32
    assert original.load_storage_key(**unrelated) == other_storage


@pytest.mark.parametrize("kind", ["link_integrity", "link_storage"])
@pytest.mark.parametrize("swept", [False, True])
@pytest.mark.parametrize(
    "field",
    ["key_reference", "key_protector_id", "deleted", "binding", "owner_kind", "owner"],
)
def test_caller_cannot_change_sealed_custody_descriptor(control, field, kind, swept):
    original = custody.InMemoryPersonalContextLinkKeyCustodian()
    replacement = custody.InMemoryPersonalContextLinkKeyCustodian()
    binding = key_binding(control[2].receipt.binding)
    original.stage(**binding, integrity_key=b"i" * 32)
    storage = original.load_or_create_storage_key(**binding)
    replacement._staged = dict(original._staged)
    replacement._storage = dict(original._storage)
    seed(control)
    authority = commit(control, custodian=original)
    if swept:
        cleanup(control, authority)
    target = replace(
        next(t for t in authority[2].custody_targets if t.owner_kind == kind)
    )
    value = {
        "key_reference": "storage:" + "0" * 64,
        "key_protector_id": custody.link_key_custodian_id(replacement),
        "deleted": True,
        "binding": replace(target.binding, device_id="other-device"),
        "owner_kind": "link_storage" if kind == "link_integrity" else "link_integrity",
        "owner": replace(target.owner, profile_id="other-profile"),
    }[field]
    object.__setattr__(target, field, value)
    with pytest.raises(ProfileLockedError):
        destroy(
            authority, replacement if field == "key_protector_id" else original, target
        )
    assert original.load_storage_key(**binding) == storage
    assert replacement.load_storage_key(**binding) == storage
    assert original.load(**binding) == replacement.load(**binding) == b"i" * 32


@pytest.mark.parametrize("kind", ["link_integrity", "link_storage"])
def test_legacy_serialized_custody_preserves_reference_but_refuses_io(
    control, monkeypatch, kind
):
    authority = commit(control)
    raw = json.loads(json.dumps(asdict(authority[2])))
    for target in raw["custody_targets"]:
        target.pop("key_reference")
        target.pop("key_protector_id")
    decoded = _decode_journal(raw)
    assert decoded == authority[2]
    target = next(t for t in decoded.custody_targets if t.owner_kind == kind)
    original = custody.InMemoryPersonalContextLinkKeyCustodian()
    for operation in ("delete", "delete_storage_key"):
        monkeypatch.setattr(
            original, operation, lambda **_kwargs: pytest.fail("legacy custody I/O")
        )
    with pytest.raises(ProfileLockedError, match="link_key_custody_unproven"):
        destroy(authority, original, target)


@pytest.mark.parametrize("kind", ["link_integrity", "link_storage"])
@pytest.mark.parametrize(
    "damage",
    [
        "wrong_name",
        "wrong_kind",
        "missing_id",
        "missing_reference",
        "invalid_id",
        "native_id",
    ],
)
def test_model_refuses_invalid_link_custody_descriptor(control, kind, damage):
    original = custody.InMemoryPersonalContextLinkKeyCustodian()
    binding = control[2].receipt.binding
    reference = custody.link_key_reference(kind, **key_binding(binding))
    identity = custody.link_key_custodian_id(original)
    if damage == "wrong_name":
        reference = reference.split(":")[0] + ":" + "0" * 64
    elif damage == "wrong_kind":
        other_kind = "link_integrity" if kind == "link_storage" else "link_storage"
        reference = custody.link_key_reference(other_kind, **key_binding(binding))
    elif damage == "missing_id":
        identity = None
    elif damage == "missing_reference":
        reference = None
    elif damage == "native_id":
        identity = "link-key-keyring-v1:" + "a" * 64
    else:
        identity = "profile-key-memory-v1:" + "a" * 64
    with pytest.raises(ValueError, match="personal_context_purge_custody_invalid"):
        PersonalContextPurgeCustodyTarget(
            owner_kind=kind,
            owner=binding.owner,
            binding=binding,
            key_reference=reference,
            key_protector_id=identity,
        )


@pytest.mark.parametrize("kind", ["link_integrity", "link_storage"])
@pytest.mark.parametrize("swept", [False, True])
def test_even_original_memory_cannot_delete_from_unbound_inventory(
    control, monkeypatch, kind, swept
):
    original = custody.InMemoryPersonalContextLinkKeyCustodian()
    binding = key_binding(control[2].receipt.binding)
    original.stage(**binding, integrity_key=b"i" * 32)
    storage = original.load_or_create_storage_key(**binding)
    seed(control)
    authority = commit(control)
    if swept:
        cleanup(control, authority)
    target = next(t for t in authority[2].custody_targets if t.owner_kind == kind)
    with monkeypatch.context() as blocked:
        for operation in (
            "load",
            "load_storage_key",
            "stage",
            "delete",
            "delete_storage_key",
        ):
            blocked.setattr(
                original, operation, lambda **_kwargs: pytest.fail("custody I/O")
            )
        with pytest.raises(ProfileLockedError, match="link_key_custody_unproven"):
            destroy(authority, original, target)
    assert original.load(**binding) == b"i" * 32
    assert original.load_storage_key(**binding) == storage


@pytest.mark.parametrize("kind", ["link_integrity", "link_storage"])
@pytest.mark.parametrize("selected", ["native", "unknown"])
def test_bound_memory_cannot_authorize_native_or_custom_store_io(
    control, monkeypatch, kind, selected
):
    original = custody.InMemoryPersonalContextLinkKeyCustodian()
    binding = key_binding(control[2].receipt.binding)
    original.stage(**binding, integrity_key=b"i" * 32)
    storage = original.load_or_create_storage_key(**binding)
    authority = commit(control, custodian=original)
    target = next(t for t in authority[2].custody_targets if t.owner_kind == kind)
    if selected == "native":
        monkeypatch.setattr(custody, "is_secure_keyring_backend", lambda _backend: True)
        backend = Keyring()
        selected_custodian = custody.KeyringPersonalContextLinkKeyCustodian(backend)
        for operation in ("get_password", "set_password", "delete_password"):
            monkeypatch.setattr(
                backend, operation, lambda *_args: pytest.fail("native I/O")
            )
    else:

        class UnknownCustodian:
            _custody_id = original._custody_id

            def delete(self, **_binding):
                pytest.fail("custom I/O")

            def delete_storage_key(self, **_binding):
                pytest.fail("custom I/O")

        selected_custodian = UnknownCustodian()
    with pytest.raises(ProfileLockedError, match="link_key_custody_unproven"):
        destroy(authority, selected_custodian, target)
    assert original.load(**binding) == b"i" * 32
    assert original.load_storage_key(**binding) == storage


@given(
    st.dictionaries(
        st.sampled_from(
            [
                "server_profile_id",
                "dataset_id",
                "device_id",
                "profile_id",
                "integrity_key_id",
                "key_record_id",
            ]
        ),
        st.text(min_size=1, max_size=24),
        min_size=6,
        max_size=6,
    )
)
def test_link_references_use_existing_exact_secret_addresses(binding):
    assert custody.link_key_reference(
        "link_integrity", **binding
    ) == custody._binding_name(binding)
    assert custody.link_key_reference(
        "link_storage", **binding
    ) == custody._storage_name(binding)


def test_unknown_key_kind_cannot_derive_an_address():
    with pytest.raises(ValueError, match="personal_context_purge_custody_invalid"):
        custody.link_key_reference("canonical")
