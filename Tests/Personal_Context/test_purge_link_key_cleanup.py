"""Link cleanup retries sealed exact references, never reconstructing keys."""

from __future__ import annotations

import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import replace

import pytest

from Tests.Sync_Interop.test_personal_context_purge_cleanup import (
    cleanup,
    commit,
    seed,
)
from Tests.Sync_Interop.test_personal_context_purge_cleanup import (
    control as _control,
)
from tldw_chatbook.Personal_Context import link_key_custody as custody_module
from tldw_chatbook.Personal_Context.key_protector import ProfileLockedError
from tldw_chatbook.Personal_Context.lifecycle import PersonalContextLifecycleBusy
from tldw_chatbook.Personal_Context.purge_models import (
    PersonalContextPurgeCustodyTarget,
)

control = _control


def key_binding(link):
    return {
        key: getattr(link, key)
        for key in (
            "server_profile_id",
            "dataset_id",
            "device_id",
            "profile_id",
            "integrity_key_id",
            "key_record_id",
        )
    }


class Keyring:
    """Deterministic external-storage seam; not actual platform keyring evidence."""

    def __init__(self):
        self.values = {}
        self.fail_delete = False

    def get_password(self, service, name):
        return self.values.get((service, name))

    def set_password(self, service, name, value):
        self.values[service, name] = value

    def delete_password(self, service, name):
        if self.fail_delete:
            raise RuntimeError("injected keyring failure")
        del self.values[service, name]


@pytest.fixture(params=["memory", "keyring"])
def custodian(request, monkeypatch):
    if request.param == "memory":
        return custody_module.InMemoryPersonalContextLinkKeyCustodian(), None
    monkeypatch.setattr(
        custody_module, "is_secure_keyring_backend", lambda _backend: True
    )
    backend = Keyring()
    return custody_module.KeyringPersonalContextLinkKeyCustodian(backend), backend


def destroy(authority, custodian, target):
    guard, verifier, value = authority
    custody_module.delete_purge_link_key(
        receipt=value.receipt,
        target=target,
        custodian=custodian,
        lifecycle=guard,
        journal_verifier=verifier,
    )


@pytest.mark.parametrize("route", ["original", "same_config_store", "default_alias"])
@pytest.mark.parametrize("kind", ["link_integrity", "link_storage"])
@pytest.mark.parametrize("swept", [False, True])
def test_native_link_custody_refuses_before_io_even_after_source_loss(
    control, monkeypatch, route, kind, swept
):
    monkeypatch.setattr(
        custody_module, "is_secure_keyring_backend", lambda _backend: True
    )
    backend = Keyring()
    owner = custody_module.KeyringPersonalContextLinkKeyCustodian(backend)
    binding = key_binding(control[2].receipt.binding)
    owner.stage(**binding, integrity_key=b"i" * 32)
    owner.load_or_create_storage_key(**binding)
    backend.set_password(
        custody_module._KEYRING_SERVICE, custody_module._WRAPPING_KEY_NAME, "keep"
    )
    values = backend.values
    original_keys = dict(values)
    seed(control)
    authority = commit(control)
    if swept:
        cleanup(control, authority)
    target = next(t for t in authority[2].custody_targets if t.owner_kind == kind)
    sealed = control[0].get_personal_context_purge_journal(
        binding=control[2].receipt.binding
    )
    if route == "same_config_store":
        owner._keyring = Keyring()
    elif route == "default_alias":
        backend.values = {}
    with monkeypatch.context() as blocked:
        for operation in ("get_password", "set_password", "delete_password"):
            blocked.setattr(
                owner._keyring,
                operation,
                lambda *_args: pytest.fail("native custody I/O"),
            )
        with pytest.raises(ProfileLockedError, match="link_key_custody_unproven"):
            destroy(authority, owner, target)
    assert values == original_keys
    assert (
        control[0].get_personal_context_purge_journal(
            binding=control[2].receipt.binding
        )
        == sealed
    )


def test_storage_key_deletion_is_exact_and_missing_safe(control, custodian):
    owner, backend = custodian
    binding = key_binding(control[2].receipt.binding)
    unrelated = {**binding, "dataset_id": "other-dataset"}
    owner.stage(**binding, integrity_key=b"i" * 32)
    owner.load_or_create_storage_key(**binding)
    other_key = owner.load_or_create_storage_key(**unrelated)
    if backend:
        backend.set_password(
            custody_module._KEYRING_SERVICE,
            custody_module._WRAPPING_KEY_NAME,
            "shared-wrapping",
        )
    owner.delete_storage_key(**binding)
    owner.delete_storage_key(**binding)
    with pytest.raises(ValueError):
        owner.load_storage_key(**binding)
    assert owner.load(**binding) == b"i" * 32
    assert owner.load_storage_key(**unrelated) == other_key
    if backend:
        assert (
            backend.get_password(
                custody_module._KEYRING_SERVICE, custody_module._WRAPPING_KEY_NAME
            )
            == "shared-wrapping"
        )


def test_two_retained_bindings_recover_key_cleanup_after_link_sweep(control, custodian):
    owner, backend = custodian
    original = control[2].receipt.binding
    retained = replace(
        original, server_profile_id="retained-server", dataset_id="retained-dataset"
    )
    for link in (original, retained):
        owner.stage(**key_binding(link), integrity_key=b"i" * 32)
        owner.load_or_create_storage_key(**key_binding(link))
    seed(control)
    seed(
        control,
        server=retained.server_profile_id,
        dataset=retained.dataset_id,
        label="retained",
    )
    authority = commit(
        control, links=(retained,), custodian=owner if backend is None else None
    )
    first = next(
        t for t in authority[2].custody_targets if t.owner_kind == "link_integrity"
    )
    if backend:
        original_keys = dict(backend.values)
        with pytest.raises(ProfileLockedError, match="link_key_custody_unproven"):
            destroy(authority, owner, first)
    else:
        destroy(authority, owner, first)
    cleanup(control, authority)
    for target in authority[2].custody_targets:
        if target.binding:
            for _retry in range(2):
                if backend:
                    with pytest.raises(
                        ProfileLockedError, match="link_key_custody_unproven"
                    ):
                        destroy(authority, owner, target)
                else:
                    destroy(authority, owner, target)
    for link in (original, retained):
        if backend:
            assert owner.load(**key_binding(link)) == b"i" * 32
            assert backend.values == original_keys
        else:
            with pytest.raises(ValueError):
                owner.load(**key_binding(link))
            with pytest.raises(ValueError):
                owner.load_storage_key(**key_binding(link))
    assert (
        control[1].open(
            control[0].get_personal_context_purge_journal(binding=original),
            binding=original,
        )
        == authority[2]
    )


@pytest.mark.parametrize(
    "invalid",
    [
        "uncommitted",
        "wrong_receipt",
        "unlisted_target",
        "canonical_target",
        "missing_custody",
    ],
)
def test_unproved_key_deletion_is_refused(control, custodian, invalid):
    owner, backend = custodian
    binding = key_binding(control[2].receipt.binding)
    owner.stage(**binding, integrity_key=b"i" * 32)
    original_storage = owner.load_or_create_storage_key(**binding)
    authority = commit(
        control,
        complete=invalid != "uncommitted",
        custodian=owner if backend is None else None,
    )
    target = next(
        t for t in authority[2].custody_targets if t.owner_kind == "link_storage"
    )
    if invalid == "wrong_receipt":
        authority = (
            *authority[:2],
            replace(
                authority[2], receipt=replace(authority[2].receipt, envelope_id="other")
            ),
        )
    if invalid == "unlisted_target":
        target = PersonalContextPurgeCustodyTarget(
            owner_kind="link_storage",
            owner=target.owner,
            binding=replace(target.binding, key_record_id="other-key"),
        )
    if invalid == "canonical_target":
        target = authority[2].custody_targets[0]
    if invalid == "missing_custody":
        control[3].delete(control[1].key_reference(control[2].receipt.binding))
    with pytest.raises(ProfileLockedError):
        destroy(authority, owner, target)
    assert owner.load(**binding) == b"i" * 32
    assert owner.load_storage_key(**binding) == original_storage


def test_native_keyring_recovery_remains_pending_after_backend_recovers(
    control, monkeypatch
):
    monkeypatch.setattr(
        custody_module, "is_secure_keyring_backend", lambda _backend: True
    )
    backend = Keyring()
    owner = custody_module.KeyringPersonalContextLinkKeyCustodian(backend)
    binding = key_binding(control[2].receipt.binding)
    original_storage = owner.load_or_create_storage_key(**binding)
    authority = commit(control)
    target = next(
        t for t in authority[2].custody_targets if t.owner_kind == "link_storage"
    )
    backend.fail_delete = True
    with pytest.raises(ProfileLockedError):
        destroy(authority, owner, target)
    assert owner.load_storage_key(**binding) == original_storage
    backend.fail_delete = False
    with pytest.raises(ProfileLockedError, match="link_key_custody_unproven"):
        destroy(authority, owner, target)
    assert owner.load_storage_key(**binding) == original_storage
    assert (
        control[1]
        .open(
            control[0].get_personal_context_purge_journal(
                binding=control[2].receipt.binding
            ),
            binding=control[2].receipt.binding,
        )
        .phase
        == "received"
    )


def test_another_account_cannot_lose_a_shared_dataset_device_storage_key(
    control, custodian
):
    owner, backend = custodian
    binding = key_binding(control[2].receipt.binding)
    original_storage = owner.load_or_create_storage_key(**binding)
    seed(control)
    seed(control, principal="other-account", profile="other-profile", label="shared")
    authority = commit(control, custodian=owner if backend is None else None)
    target = next(
        t for t in authority[2].custody_targets if t.owner_kind == "link_storage"
    )
    with pytest.raises(ProfileLockedError):
        destroy(authority, owner, target)
    assert owner.load_storage_key(**binding) == original_storage


def test_key_deletion_rechecks_sql_before_keyring_io_and_holds_lifecycle(
    control, custodian, monkeypatch
):
    owner, backend = custodian
    binding = key_binding(control[2].receipt.binding)
    original_storage = owner.load_or_create_storage_key(**binding)
    authority = commit(control, custodian=owner if backend is None else None)
    target = next(
        t for t in authority[2].custody_targets if t.owner_kind == "link_storage"
    )
    original = owner.delete_storage_key

    def deletion(**binding):
        with sqlite3.connect(control[0].db_path, timeout=1) as conn:
            conn.execute("BEGIN IMMEDIATE")
        original(**binding)

    monkeypatch.setattr(owner, "delete_storage_key", deletion)
    if backend:
        with pytest.raises(ProfileLockedError, match="link_key_custody_unproven"):
            destroy(authority, owner, target)
        assert owner.load_storage_key(**binding) == original_storage
        return
    destroy(authority, owner, target)
    with pytest.raises(ValueError):
        owner.load_storage_key(**binding)


def test_shared_storage_key_is_preserved_after_other_link_row_is_gone(
    control, custodian
):
    owner, backend = custodian
    binding = key_binding(control[2].receipt.binding)
    original_storage = owner.load_or_create_storage_key(**binding)
    seed(control)
    seed(control, principal="other-account", profile="other-profile", label="shared")
    with sqlite3.connect(control[0].db_path) as conn:
        conn.execute(
            "DELETE FROM personal_context_link_state WHERE authenticated_principal_id='other-account'"
        )
    authority = commit(control, custodian=owner if backend is None else None)
    cleanup(control, authority)
    target = next(
        t for t in authority[2].custody_targets if t.owner_kind == "link_storage"
    )
    with pytest.raises(ProfileLockedError):
        destroy(authority, owner, target)
    assert owner.load_storage_key(**binding) == original_storage


@pytest.mark.parametrize("kind", ["link_integrity", "link_storage"])
def test_ordinary_keyring_deletion_requires_confirmed_absence(
    control, monkeypatch, kind
):
    monkeypatch.setattr(
        custody_module, "is_secure_keyring_backend", lambda _backend: True
    )
    backend = Keyring()
    owner = custody_module.KeyringPersonalContextLinkKeyCustodian(backend)
    binding = key_binding(control[2].receipt.binding)
    owner.stage(**binding, integrity_key=b"i" * 32)
    original_storage = owner.load_or_create_storage_key(**binding)
    monkeypatch.setattr(backend, "delete_password", lambda _service, _name: None)
    with pytest.raises(ProfileLockedError):
        if kind == "link_integrity":
            owner.delete(**binding)
        else:
            owner.delete_storage_key(**binding)
    assert owner.load(**binding) == b"i" * 32
    assert owner.load_storage_key(**binding) == original_storage


def test_missing_atomic_scope_after_verification_cannot_authorize_key_deletion(
    control, custodian, monkeypatch
):
    owner, backend = custodian
    binding = key_binding(control[2].receipt.binding)
    original_storage = owner.load_or_create_storage_key(**binding)
    authority = commit(control, custodian=owner if backend is None else None)
    target = next(
        t for t in authority[2].custody_targets if t.owner_kind == "link_storage"
    )
    original = control[0]._purge_control_transaction

    @contextmanager
    def raced():
        with sqlite3.connect(control[0].db_path) as conn:
            conn.execute("DELETE FROM personal_context_purge_bound_scopes")
        with original() as conn:
            yield conn

    monkeypatch.setattr(control[0], "_purge_control_transaction", raced)
    with pytest.raises(ProfileLockedError):
        destroy(authority, owner, target)
    assert owner.load_storage_key(**binding) == original_storage


def test_shared_lifecycle_remains_held_through_keyring_io(
    control, custodian, monkeypatch
):
    from Tests.Personal_Context.test_purge_lifecycle import lifecycle

    owner, backend = custodian
    binding = key_binding(control[2].receipt.binding)
    original_storage = owner.load_or_create_storage_key(**binding)
    authority = commit(control, custodian=owner if backend is None else None)
    target = next(
        t for t in authority[2].custody_targets if t.owner_kind == "link_storage"
    )
    paused, release = threading.Event(), threading.Event()
    original = owner.delete_storage_key

    def held(**binding):
        paused.set()
        assert release.wait(30)
        original(**binding)

    monkeypatch.setattr(owner, "delete_storage_key", held)
    if backend:
        with pytest.raises(ProfileLockedError, match="link_key_custody_unproven"):
            destroy(authority, owner, target)
        assert not paused.is_set()
        assert owner.load_storage_key(**binding) == original_storage
        return
    with ThreadPoolExecutor(max_workers=1) as pool:
        worker = pool.submit(destroy, authority, owner, target)
        try:
            assert paused.wait(30)
            with (
                pytest.raises(PersonalContextLifecycleBusy),
                lifecycle(control[0], timeout=0).mutation(
                    control[2].receipt.binding.owner
                ),
            ):
                pytest.fail("purge custody serialization was released")
        finally:
            release.set()
        worker.result(timeout=30)
    with pytest.raises(ValueError):
        owner.load_storage_key(**binding)
