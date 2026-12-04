"""Real file-custody fault tests; journal/ACK composition is tested separately."""

from __future__ import annotations

import itertools
import os
import stat
from types import SimpleNamespace

import keyring
import pytest

from tldw_chatbook.Personal_Context import key_protector
from tldw_chatbook.Personal_Context.key_protector import (
    PassphraseProfileKeyProtector,
    ProfileLockedError,
)
from tldw_chatbook.Utils import private_paths

REF_A = "personal-context-purge-receipt-v1:" + "a" * 64
REF_B = "personal-context-purge-receipt-v1:" + "b" * 64


class SecureKeyring:
    __module__ = "keyring.backends.macOS"
    priority = 5

    def __init__(self):
        self.values = {}

    def get_password(self, service, username):
        return self.values.get((service, username))

    def set_password(self, service, username, value):
        self.values[service, username] = value

    def delete_password(self, service, username):
        del self.values[service, username]


class InsecureKeyring(SecureKeyring):
    __module__ = "keyring.backends.file"


@pytest.fixture(autouse=True)
def admitted_private_paths(tmp_path):
    # Complete real storage bootstrap before injecting key-file durability faults.
    probe = tmp_path / "admission-probe"
    private_paths.create_private_text(probe, "probe")
    private_paths.unlink_private_file(probe)


@pytest.fixture
def receipt_factory(tmp_path, monkeypatch):
    monkeypatch.setattr(keyring, "get_keyring", lambda: InsecureKeyring())
    directory = tmp_path / "receipts"
    directory.mkdir(mode=0o700)

    def build():
        return key_protector.build_purge_receipt_key_protector(
            private_directory=directory,
            passphrase_provider=lambda: "receipt-passphrase",
        )

    return build, directory


@pytest.mark.parametrize(
    "deletion_order", list(itertools.permutations(("canonical", REF_A, REF_B)))
)
def test_passphrase_receipts_survive_canonical_key_deletion(
    tmp_path, receipt_factory, deletion_order
):
    build, directory = receipt_factory
    canonical = PassphraseProfileKeyProtector(
        tmp_path / "canonical.keys", lambda: "canonical-passphrase"
    )
    receipts = build()
    materials = {
        "canonical": canonical.load_or_create("canonical"),
        REF_A: receipts.load_or_create(REF_A),
        REF_B: receipts.load_or_create(REF_B),
    }
    assert len(set(materials.values())) == 3
    assert len(list(directory.iterdir())) == 2
    for deleted in deletion_order:
        custodian = canonical if deleted == "canonical" else receipts
        custodian.delete(deleted)
        custodian.delete(deleted)
        del materials[deleted]
        for remaining, material in materials.items():
            reopened = (
                PassphraseProfileKeyProtector(
                    tmp_path / "canonical.keys", lambda: "canonical-passphrase"
                )
                if remaining == "canonical"
                else build()
            )
            assert reopened.load(remaining) == material
        with pytest.raises(ProfileLockedError):
            custodian.load(deleted)
    assert list(directory.iterdir()) == []


def test_receipt_factory_uses_secure_reference_addressed_keyring(tmp_path, monkeypatch):
    backend = SecureKeyring()
    monkeypatch.setattr(keyring, "get_keyring", lambda: backend)
    protector = key_protector.build_purge_receipt_key_protector(
        private_directory=tmp_path / "unused", passphrase_provider=None
    )
    first = protector.load_or_create(REF_A)
    second = protector.load_or_create(REF_B)
    protector.delete(REF_A)
    assert protector.load(REF_B) == second
    assert first != second
    assert not (tmp_path / "unused").exists()


def test_receipt_factory_never_falls_back_to_memory(tmp_path, monkeypatch):
    monkeypatch.setattr(keyring, "get_keyring", lambda: InsecureKeyring())
    with pytest.raises(ProfileLockedError):
        key_protector.build_purge_receipt_key_protector(
            private_directory=tmp_path, passphrase_provider=None
        )


@pytest.mark.parametrize("posture", ["missing", "public", "symlink"])
def test_receipt_factory_refuses_unsafe_directory(tmp_path, monkeypatch, posture):
    monkeypatch.setattr(keyring, "get_keyring", lambda: InsecureKeyring())
    directory = tmp_path / "receipts"
    if posture == "public":
        directory.mkdir(mode=0o755)
    elif posture == "symlink":
        target = tmp_path / "target"
        target.mkdir(mode=0o700)
        directory.symlink_to(target, target_is_directory=True)
    with pytest.raises(ProfileLockedError):
        key_protector.build_purge_receipt_key_protector(
            private_directory=directory, passphrase_provider=lambda: "passphrase"
        )


def test_receipt_factory_fails_closed_without_owner_validation(
    receipt_factory, monkeypatch
):
    build, directory = receipt_factory
    monkeypatch.delattr(key_protector.os, "geteuid", raising=False)
    with pytest.raises(ProfileLockedError):
        build()
    assert list(directory.iterdir()) == []


def test_receipt_factory_uses_native_security_metadata(receipt_factory, monkeypatch):
    build, directory = receipt_factory
    current_uid = os.geteuid()
    native = SimpleNamespace(
        stat=lambda *args, **kwargs: SimpleNamespace(
            st_mode=stat.S_IFDIR | 0o777, st_uid=current_uid
        ),
        geteuid=lambda: current_uid,
    )
    monkeypatch.setattr(key_protector, "os", native)
    with pytest.raises(ProfileLockedError):
        build()
    assert list(directory.iterdir()) == []


def test_key_publication_uses_facade_file_identity(tmp_path, monkeypatch):
    path = tmp_path / "profile.keys"
    protector = PassphraseProfileKeyProtector(path, lambda: "passphrase")
    protector.load_or_create("canonical")
    real_os = key_protector.os

    class IdentityFacade:
        def __getattr__(self, name):
            return getattr(real_os, name)

        def stat(self, *args, **kwargs):
            value = real_os.stat(*args, **kwargs)
            return SimpleNamespace(st_dev=987654, st_ino=value.st_ino)

        def fstat(self, fd):
            value = real_os.fstat(fd)
            return SimpleNamespace(st_dev=987654, st_ino=value.st_ino)

    facade = IdentityFacade()
    monkeypatch.setattr(key_protector, "os", facade)
    real_write = key_protector.atomic_private_write_bytes

    def checked_write(selected, payload, *, target_precondition):
        native_identity = (987654, selected.stat().st_ino)
        assert target_precondition.target_identity == native_identity
        # Execute the real publisher on POSIX after checking the native boundary.
        return real_write(selected, payload)

    monkeypatch.setattr(key_protector, "atomic_private_write_bytes", checked_write)
    protector.replace("canonical", protector.load("canonical"))


def test_receipt_load_missing_never_creates_keys(receipt_factory):
    build, directory = receipt_factory
    with pytest.raises(ProfileLockedError):
        build().load(REF_A)
    assert list(directory.iterdir()) == []


def test_receipt_replace_preserves_other_reference(receipt_factory):
    build, _directory = receipt_factory
    protector = build()
    protector.load_or_create(REF_A)
    second = protector.load_or_create(REF_B)
    protector.replace(REF_A, second)
    assert build().load(REF_A) == second
    assert build().load(REF_B) == second


def test_key_publication_syncs_file_then_rename_then_parent(tmp_path, monkeypatch):
    events = []
    real_fsync = os.fsync
    real_replace = os.replace

    def sync(fd):
        events.append("directory" if stat.S_ISDIR(os.fstat(fd).st_mode) else "file")
        real_fsync(fd)

    def replace(*args, **kwargs):
        events.append("rename")
        return real_replace(*args, **kwargs)

    monkeypatch.setattr(os, "fsync", sync)
    monkeypatch.setattr(os, "replace", replace)
    protector = PassphraseProfileKeyProtector(
        tmp_path / "profile.keys", lambda: "passphrase"
    )
    material = protector.load_or_create("canonical")
    assert events == ["file", "rename", "directory"]
    assert protector.load("canonical") == material


@pytest.mark.parametrize("fault", ["file_sync", "rename", "directory_sync"])
def test_key_publication_fault_never_confirms_custody(tmp_path, monkeypatch, fault):
    real_fsync = os.fsync

    def sync(fd):
        is_directory = stat.S_ISDIR(os.fstat(fd).st_mode)
        if (fault == "directory_sync" and is_directory) or (
            fault == "file_sync" and not is_directory
        ):
            raise OSError("injected durability failure")
        real_fsync(fd)

    def replace(*args, **kwargs):
        raise OSError("injected rename failure")

    monkeypatch.setattr(os, "fsync", sync)
    if fault == "rename":
        monkeypatch.setattr(os, "replace", replace)
    protector = PassphraseProfileKeyProtector(
        tmp_path / "profile.keys", lambda: "passphrase"
    )
    with pytest.raises(ProfileLockedError):
        protector.load_or_create("canonical")
    assert list(tmp_path.glob(".*.tmp")) == []
    if fault != "directory_sync":
        assert not (tmp_path / "profile.keys").exists()


def test_existing_custody_retry_cannot_hide_directory_sync_failure(
    tmp_path, monkeypatch
):
    protector = PassphraseProfileKeyProtector(
        tmp_path / "profile.keys", lambda: "passphrase"
    )
    protector.load_or_create("canonical")
    real_fsync = os.fsync

    def sync(fd):
        if stat.S_ISDIR(os.fstat(fd).st_mode):
            raise OSError("injected directory sync failure")
        real_fsync(fd)

    monkeypatch.setattr(os, "fsync", sync)
    with pytest.raises(ProfileLockedError):
        protector.load_or_create("canonical")


def test_custody_confirmation_does_not_overwrite_replaced_key(tmp_path, monkeypatch):
    path = tmp_path / "profile.keys"
    protector = PassphraseProfileKeyProtector(path, lambda: "passphrase")
    original = protector.load_or_create("canonical")
    replacement_path = tmp_path / "replacement.keys"
    replacement = PassphraseProfileKeyProtector(
        replacement_path, lambda: "passphrase"
    ).load_or_create("canonical")
    real_write = protector._write_private

    def replace_before_write(*args, **kwargs):
        os.replace(replacement_path, path)
        return real_write(*args, **kwargs)

    monkeypatch.setattr(protector, "_write_private", replace_before_write)
    with pytest.raises(ProfileLockedError):
        protector.load_or_create("canonical")
    assert protector.load("canonical") == replacement
    assert protector.load("canonical") != original


def test_key_deletion_syncs_parent_even_on_missing_retry(tmp_path, monkeypatch):
    path = tmp_path / "profile.keys"
    protector = PassphraseProfileKeyProtector(path, lambda: "passphrase")
    protector.load_or_create("canonical")
    events = []
    real_fsync = os.fsync

    def sync(fd):
        assert stat.S_ISDIR(os.fstat(fd).st_mode)
        assert not path.exists()
        events.append("directory")
        real_fsync(fd)

    monkeypatch.setattr(os, "fsync", sync)
    protector.delete("canonical")
    protector.delete("canonical")
    assert events == ["directory", "directory"]


@pytest.mark.parametrize("exists", [True, False])
def test_key_deletion_directory_sync_failure_never_confirms(
    tmp_path, monkeypatch, exists
):
    path = tmp_path / "profile.keys"
    protector = PassphraseProfileKeyProtector(path, lambda: "passphrase")
    if exists:
        protector.load_or_create("canonical")

    def sync(fd):
        raise OSError("injected directory sync failure")

    monkeypatch.setattr(os, "fsync", sync)
    with pytest.raises(ProfileLockedError):
        protector.delete("canonical")
    monkeypatch.undo()
    protector.delete("canonical")
    assert not path.exists()


def test_key_unlink_failure_keeps_custody_retryable(tmp_path, monkeypatch):
    path = tmp_path / "profile.keys"
    protector = PassphraseProfileKeyProtector(path, lambda: "passphrase")
    material = protector.load_or_create("canonical")

    def fail_unlink(*args, **kwargs):
        raise OSError("injected unlink failure")

    monkeypatch.setattr(os, "unlink", fail_unlink)
    monkeypatch.setattr(os, "supports_dir_fd", {*os.supports_dir_fd, fail_unlink})
    with pytest.raises(ProfileLockedError):
        protector.delete("canonical")
    assert protector.load("canonical") == material
    monkeypatch.undo()
    protector.delete("canonical")
    assert not path.exists()


@pytest.mark.parametrize("substitution", ["symlink", "hardlink", "directory"])
def test_key_deletion_refuses_substituted_file(tmp_path, substitution):
    original = tmp_path / "original.keys"
    PassphraseProfileKeyProtector(original, lambda: "passphrase").load_or_create(
        "canonical"
    )
    path = tmp_path / "substituted.keys"
    if substitution == "symlink":
        path.symlink_to(original)
    elif substitution == "hardlink":
        os.link(original, path)
    else:
        path.mkdir()
    with pytest.raises(ProfileLockedError):
        PassphraseProfileKeyProtector(path, lambda: "passphrase").delete("canonical")
    assert original.exists()
    assert os.path.lexists(path)


def test_key_publication_refuses_unverified_guards_before_writing(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(private_paths, "_atomic_posix_guards_available", lambda: False)
    with pytest.raises(ProfileLockedError):
        PassphraseProfileKeyProtector(
            tmp_path / "profile.keys", lambda: "passphrase"
        ).load_or_create("canonical")
    assert not (tmp_path / "profile.keys").exists()
