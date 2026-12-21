"""Unit tests for fail-closed OS keyring storage for local CalDAV credentials."""

from __future__ import annotations

import base64
import json
from typing import Any

import pytest

from tldw_chatbook.Calendar_Interop.caldav_credentials import (
    CALDAV_SECRET_REF_PATTERN,
    CALENDAR_CALDAV_KEYRING_SERVICE,
    CalDavCredentialStore,
    CalDavSecret,
    build_default_caldav_credential_store,
)
from tldw_chatbook.Calendar_Interop.errors import (
    CalendarCredentialStoreError,
    CalendarSyncError,
    CalendarValidationError,
)
from tldw_chatbook.runtime_policy.server_credentials import RECOVERY_SETUP_REQUIRED


class InMemoryKeyring:
    """Minimal in-memory keyring stub that records calls."""

    def __init__(self) -> None:
        self.values: dict[tuple[str, str], str] = {}
        self.calls: list[tuple[str, str, str]] = []

    def set_password(self, service: str, username: str, password: str) -> None:
        self.calls.append(("set", service, username))
        self.values[(service, username)] = password

    def get_password(self, service: str, username: str) -> str | None:
        self.calls.append(("get", service, username))
        return self.values.get((service, username))

    def delete_password(self, service: str, username: str) -> None:
        self.calls.append(("delete", service, username))
        if (service, username) not in self.values:
            raise KeyError((service, username))
        del self.values[(service, username)]


class ExplodingKeyring:
    """Keyring stub whose operations raise exceptions containing secret material."""

    def __init__(self, leak_text: str) -> None:
        self.leak_text = leak_text

    def set_password(self, service: str, username: str, password: str) -> None:
        raise RuntimeError(f"backend write failure: {password} ({self.leak_text})")

    def get_password(self, service: str, username: str) -> str | None:
        raise RuntimeError(f"backend read failure: {self.leak_text}")

    def delete_password(self, service: str, username: str) -> None:
        raise RuntimeError(f"backend delete failure: {self.leak_text}")


class SecureMacOSKeyring(InMemoryKeyring):
    __module__ = "keyring.backends.macOS"
    priority = 5


class ChainerKeyring:
    __module__ = "keyring.backends.chainer"

    def __init__(self, *backends: Any) -> None:
        self.backends = list(backends)


def _backend_stub(module_name: str, *, priority: int = 1) -> Any:
    return type("StubBackend", (), {"__module__": module_name, "priority": priority})()


def test_basic_credentials_round_trip_and_auth_headers() -> None:
    backend = InMemoryKeyring()
    store = CalDavCredentialStore(keyring_backend=backend)

    ref = store.store_credentials(username="alice@example.com", password="s3cr3t:value")

    assert ref is not None
    assert CALDAV_SECRET_REF_PATTERN.fullmatch(ref)
    assert (CALENDAR_CALDAV_KEYRING_SERVICE, ref) in backend.values

    raw = json.loads(backend.values[(CALENDAR_CALDAV_KEYRING_SERVICE, ref)])
    assert raw == {
        "v": 1,
        "auth_type": "basic",
        "username": "alice@example.com",
        "secret": "s3cr3t:value",
    }

    loaded = store.load_credentials(ref)
    assert loaded is not None
    assert loaded.auth_type == "basic"
    assert loaded.username == "alice@example.com"
    assert loaded.secret == "s3cr3t:value"
    expected_token = base64.b64encode(b"alice@example.com:s3cr3t:value").decode("ascii")
    assert loaded.build_auth_headers() == {"Authorization": f"Basic {expected_token}"}

    store.delete_credentials(ref)
    assert store.load_credentials(ref) is None
    assert (CALENDAR_CALDAV_KEYRING_SERVICE, ref) not in backend.values
    # Deleting again is a safe no-op.
    store.delete_credentials(ref)


def test_bearer_credentials_round_trip_and_auth_headers() -> None:
    backend = InMemoryKeyring()
    store = CalDavCredentialStore(keyring_backend=backend)

    ref = store.store_credentials(token="  tok_super_secret_123  ")

    assert ref is not None
    assert CALDAV_SECRET_REF_PATTERN.fullmatch(ref)

    loaded = store.load_credentials(ref)
    assert loaded is not None
    assert loaded.auth_type == "bearer"
    assert loaded.username is None
    assert loaded.secret == "tok_super_secret_123"
    assert loaded.build_auth_headers() == {
        "Authorization": "Bearer tok_super_secret_123"
    }

    store.delete_credentials(ref)
    assert store.load_credentials(ref) is None


def test_none_secret_returns_empty_auth_headers() -> None:
    secret = CalDavSecret(auth_type="none")
    assert secret.build_auth_headers() == {}


def test_store_credentials_without_secret_returns_none_without_touching_keyring() -> (
    None
):
    backend = InMemoryKeyring()
    store = CalDavCredentialStore(keyring_backend=backend)

    existing = "caldav:" + "a" * 32
    assert store.store_credentials() is None
    assert store.store_credentials(username="alice@example.com") is None
    assert store.store_credentials(password="", token="") is None
    assert store.store_credentials(token="   ", existing_ref=existing) is None
    assert backend.calls == []
    assert backend.values == {}


def test_store_credentials_rejects_both_password_and_token() -> None:
    backend = InMemoryKeyring()
    store = CalDavCredentialStore(keyring_backend=backend)

    with pytest.raises(CalendarValidationError):
        store.store_credentials(username="alice", password="pw", token="tok")

    assert backend.calls == []


def test_existing_ref_rotation_replaces_without_leaking_old_secret() -> None:
    backend = InMemoryKeyring()
    store = CalDavCredentialStore(keyring_backend=backend)

    old_ref = store.store_credentials(
        username="alice@example.com", password="old-password-123"
    )
    assert old_ref is not None

    rotated_ref = store.store_credentials(
        username="alice@example.com",
        password="new-password-456",
        existing_ref=old_ref,
    )
    assert rotated_ref is not None
    assert CALDAV_SECRET_REF_PATTERN.fullmatch(rotated_ref)

    loaded = store.load_credentials(rotated_ref)
    assert loaded is not None
    assert loaded.secret == "new-password-456"
    assert all("old-password-123" not in value for value in backend.values.values())

    # Rotating from basic to bearer replaces cleanly too.
    bearer_ref = store.store_credentials(
        token="rotated-bearer-789", existing_ref=rotated_ref
    )
    assert bearer_ref is not None
    loaded_bearer = store.load_credentials(bearer_ref)
    assert loaded_bearer is not None
    assert loaded_bearer.auth_type == "bearer"
    assert loaded_bearer.secret == "rotated-bearer-789"
    assert all("new-password-456" not in value for value in backend.values.values())


def test_existing_ref_recovery_placeholder_mints_new_ref() -> None:
    backend = InMemoryKeyring()
    store = CalDavCredentialStore(keyring_backend=backend)

    ref = store.store_credentials(
        username="alice@example.com",
        password="reauth-password",
        existing_ref=RECOVERY_SETUP_REQUIRED,
    )

    assert ref is not None
    assert ref != RECOVERY_SETUP_REQUIRED
    assert CALDAV_SECRET_REF_PATTERN.fullmatch(ref)
    loaded = store.load_credentials(ref)
    assert loaded is not None
    assert loaded.secret == "reauth-password"


@pytest.mark.parametrize(
    "module_name",
    [
        "keyring.backends.fail",
        "keyring.backends.null",
        "keyring.backends.plaintext",
        "keyring.backends.file",
        "keyring.backends.unknown",
    ],
)
def test_default_store_rejects_insecure_or_unknown_backends(module_name: str) -> None:
    backend = _backend_stub(module_name)

    with pytest.raises(CalendarCredentialStoreError) as exc_info:
        build_default_caldav_credential_store(keyring_backend=backend)

    assert isinstance(exc_info.value, CalendarSyncError)
    assert exc_info.value.reason_code == "credential_store_unavailable"


def test_default_store_rejects_zero_priority_and_insecure_chained_backend() -> None:
    zero_priority = _backend_stub("keyring.backends.SecretService", priority=0)
    with pytest.raises(CalendarCredentialStoreError) as exc_info:
        build_default_caldav_credential_store(keyring_backend=zero_priority)
    assert exc_info.value.reason_code == "credential_store_unavailable"

    chained = ChainerKeyring(
        _backend_stub("keyring.backends.plaintext"), SecureMacOSKeyring()
    )
    with pytest.raises(CalendarCredentialStoreError) as exc_info:
        build_default_caldav_credential_store(keyring_backend=chained)
    assert exc_info.value.reason_code == "credential_store_unavailable"


def test_default_store_accepts_secure_backend_and_fails_closed_under_default_null() -> (
    None
):
    secure_backend = SecureMacOSKeyring()
    store = build_default_caldav_credential_store(keyring_backend=secure_backend)
    ref = store.store_credentials(username="bob", password="pw")
    assert ref is not None
    assert store.load_credentials(ref) == CalDavSecret(
        auth_type="basic", username="bob", secret="pw"
    )

    # Tests/conftest.py sets PYTHON_KEYRING_BACKEND=keyring.backends.null.Keyring.
    with pytest.raises(CalendarCredentialStoreError) as exc_info:
        build_default_caldav_credential_store()
    assert exc_info.value.reason_code == "credential_store_unavailable"

    with pytest.raises(CalendarCredentialStoreError) as exc_info:
        CalDavCredentialStore()
    assert exc_info.value.reason_code == "credential_store_unavailable"


def test_backend_exceptions_are_redacted_and_unchained() -> None:
    leaked_secret = "ULTRA_SECRET_DO_NOT_LEAK_999"
    store = CalDavCredentialStore(keyring_backend=ExplodingKeyring(leaked_secret))
    valid_ref = "caldav:" + "f" * 32

    with pytest.raises(CalendarCredentialStoreError) as set_exc:
        store.store_credentials(username="alice", password=leaked_secret)
    assert set_exc.value.reason_code == "credential_store_unavailable"
    assert leaked_secret not in str(set_exc.value)
    assert set_exc.value.__cause__ is None
    assert set_exc.value.__suppress_context__ is True

    with pytest.raises(CalendarCredentialStoreError) as get_exc:
        store.load_credentials(valid_ref)
    assert get_exc.value.reason_code == "credential_store_unavailable"
    assert leaked_secret not in str(get_exc.value)
    assert get_exc.value.__cause__ is None
    assert get_exc.value.__suppress_context__ is True

    with pytest.raises(CalendarCredentialStoreError) as del_exc:
        store.delete_credentials(valid_ref)
    assert del_exc.value.reason_code == "credential_store_unavailable"
    assert leaked_secret not in str(del_exc.value)
    assert del_exc.value.__cause__ is None
    assert del_exc.value.__suppress_context__ is True


def test_corrupt_keyring_payload_fails_closed_without_leaking_payload() -> None:
    backend = InMemoryKeyring()
    store = CalDavCredentialStore(keyring_backend=backend)
    ref = "caldav:" + "0123456789abcdef" * 2
    leaked_payload = "RAW_SECRET_CORRUPT_PAYLOAD"

    backend.values[(CALENDAR_CALDAV_KEYRING_SERVICE, ref)] = leaked_payload
    with pytest.raises(CalendarCredentialStoreError) as exc_info:
        store.load_credentials(ref)
    assert exc_info.value.reason_code == "credential_store_unavailable"
    assert leaked_payload not in str(exc_info.value)

    backend.values[(CALENDAR_CALDAV_KEYRING_SERVICE, ref)] = json.dumps(
        {"v": 99, "auth_type": "basic", "username": "a", "secret": leaked_payload}
    )
    with pytest.raises(CalendarCredentialStoreError) as exc_info:
        store.load_credentials(ref)
    assert leaked_payload not in str(exc_info.value)

    backend.values[(CALENDAR_CALDAV_KEYRING_SERVICE, ref)] = json.dumps(
        {"v": 1, "auth_type": "basic", "username": "a", "secret": ""}
    )
    with pytest.raises(CalendarCredentialStoreError):
        store.load_credentials(ref)


def test_caldav_secret_repr_masks_secret() -> None:
    basic = CalDavSecret(
        auth_type="basic", username="alice@example.com", secret="my-secret-pw"
    )
    basic_repr = repr(basic)
    assert "my-secret-pw" not in basic_repr
    assert "***" in basic_repr

    bearer = CalDavSecret(auth_type="bearer", secret="tok-very-secret")
    bearer_repr = repr(bearer)
    assert "tok-very-secret" not in bearer_repr
    assert "***" in bearer_repr

    empty_secret = CalDavSecret(auth_type="basic", username="alice", secret="")
    assert "***" in repr(empty_secret)

    none_secret = CalDavSecret(auth_type="none")
    assert "none" in repr(none_secret)
    assert "secret=None" in repr(none_secret)


def test_load_and_delete_recovery_placeholder_and_reject_invalid_refs() -> None:
    backend = InMemoryKeyring()
    store = CalDavCredentialStore(keyring_backend=backend)

    assert store.load_credentials(None) is None
    assert store.load_credentials("") is None
    assert store.load_credentials(RECOVERY_SETUP_REQUIRED) is None
    store.delete_credentials(None)
    store.delete_credentials("")
    store.delete_credentials(RECOVERY_SETUP_REQUIRED)
    assert backend.calls == []

    valid_ref = "caldav:" + "a1" * 16
    valid_recovery_ref = "caldav:recovery_" + "b2" * 16
    assert store.is_valid_ref(valid_ref) is True
    assert store.is_valid_ref(valid_recovery_ref) is True

    invalid_refs = [
        "caldav:short",
        "caldav:" + "g" * 32,
        "caldav:" + "0" * 32 + "\n",
        "caldav:recovery_" + "0" * 31,
        "caldav:" + "A" * 32,
        "../other",
        "other:" + "0" * 32,
    ]
    for bad_ref in invalid_refs:
        assert store.is_valid_ref(bad_ref) is False
        with pytest.raises(CalendarValidationError):
            store.load_credentials(bad_ref)
        with pytest.raises(CalendarValidationError):
            store.delete_credentials(bad_ref)
        with pytest.raises(CalendarValidationError):
            store.store_credentials(
                username="alice", password="pw", existing_ref=bad_ref
            )

    assert backend.calls == []


def test_control_chars_in_bearer_token_are_rejected() -> None:
    backend = InMemoryKeyring()
    store = CalDavCredentialStore(keyring_backend=backend)

    with pytest.raises(CalendarValidationError):
        store.store_credentials(token="bad\r\ntoken")
    assert backend.calls == []

    with pytest.raises(CalendarValidationError):
        CalDavSecret(auth_type="bearer", secret="bad\ntoken").build_auth_headers()
