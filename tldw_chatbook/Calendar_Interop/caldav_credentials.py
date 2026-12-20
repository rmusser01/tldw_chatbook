"""Fail-closed OS keyring credential store for local-mode CalDAV accounts.

Local CalDAV secrets are stored solely in a verified OS-backed keyring under
:data:`CALENDAR_CALDAV_KEYRING_SERVICE` and referenced from SQLite by opaque
``caldav:<32-hex>`` (or ``caldav:recovery_<32-hex>``) identifiers. Plaintext
files, SQLite columns, and insecure keyring backends (``fail``, ``null``,
``plaintext``, ``file``) are never used as fallbacks.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass
import json
import re
from typing import Any, Literal
from uuid import uuid4

from ..runtime_policy.server_credentials import (
    RECOVERY_SETUP_REQUIRED,
    _resolve_secure_keyring_backend,
)
from .errors import CalendarCredentialStoreError, CalendarValidationError

CALENDAR_CALDAV_KEYRING_SERVICE: str = "tldw_chatbook.calendar.caldav"
CALDAV_SECRET_REF_PATTERN: re.Pattern[str] = re.compile(
    r"^caldav:(?:recovery_)?[0-9a-f]{32}$"
)

_ENVELOPE_VERSION = 1
_VALID_AUTH_TYPES: frozenset[str] = frozenset({"basic", "bearer", "none"})
_OPAQUE_STORE_ERROR = "CalDAV credential store operation failed"
_UNAVAILABLE_STORE_ERROR = (
    "No secure OS-backed credential store is available for CalDAV credentials."
)
_INVALID_PAYLOAD_ERROR = "Stored CalDAV credential payload is invalid"


def _has_control_chars(value: str) -> bool:
    return any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in value)


def _resolve_default_secure_backend(keyring_backend: Any | None = None) -> Any:
    """Resolve and strictly validate a secure OS-backed keyring backend."""
    if keyring_backend is None:
        try:
            import keyring

            keyring_backend = keyring.get_keyring()
        except Exception:
            raise CalendarCredentialStoreError(_UNAVAILABLE_STORE_ERROR) from None
    get_keyring = getattr(keyring_backend, "get_keyring", None)
    if callable(get_keyring):
        try:
            keyring_backend = get_keyring()
        except Exception:
            raise CalendarCredentialStoreError(_UNAVAILABLE_STORE_ERROR) from None
    secure_backend = _resolve_secure_keyring_backend(keyring_backend, seen=set())
    if secure_backend is None:
        raise CalendarCredentialStoreError(_UNAVAILABLE_STORE_ERROR)
    return secure_backend


@dataclass(frozen=True)
class CalDavSecret:
    """Resolved CalDAV credential material with masked representation."""

    auth_type: Literal["basic", "bearer", "none"]
    username: str | None = None
    secret: str | None = None

    def __post_init__(self) -> None:
        if self.auth_type not in _VALID_AUTH_TYPES:
            raise CalendarValidationError("Unsupported CalDAV auth type")

    def __repr__(self) -> str:
        masked_secret = "***" if self.secret is not None else None
        return (
            f"CalDavSecret(auth_type={self.auth_type!r}, "
            f"username={self.username!r}, secret={masked_secret!r})"
        )

    def build_auth_headers(self) -> dict[str, str]:
        """Build HTTP Authorization header dictionary for this credential."""
        if self.auth_type == "none" or not self.secret:
            return {}
        if self.auth_type == "bearer":
            if _has_control_chars(self.secret):
                raise CalendarValidationError(
                    "CalDAV bearer token contains invalid control characters"
                )
            return {"Authorization": f"Bearer {self.secret}"}
        raw = f"{self.username or ''}:{self.secret}".encode("utf-8")
        encoded = base64.b64encode(raw).decode("ascii")
        return {"Authorization": f"Basic {encoded}"}


class CalDavCredentialStore:
    """Opaque-reference credential store backed by an OS keyring."""

    def __init__(
        self,
        keyring_backend: Any | None = None,
        *,
        service_name: str = CALENDAR_CALDAV_KEYRING_SERVICE,
    ) -> None:
        if not isinstance(service_name, str) or not service_name.strip():
            raise CalendarValidationError(
                "CalDAV keyring service name must be non-empty"
            )
        self.service_name = service_name.strip()
        self._backend = (
            _resolve_default_secure_backend()
            if keyring_backend is None
            else keyring_backend
        )

    @staticmethod
    def is_valid_ref(secret_ref: str | None) -> bool:
        """Return True iff ``secret_ref`` matches the opaque CalDAV ref format."""
        return isinstance(secret_ref, str) and bool(
            CALDAV_SECRET_REF_PATTERN.fullmatch(secret_ref)
        )

    def _validate_ref(self, secret_ref: str) -> str:
        if not self.is_valid_ref(secret_ref):
            raise CalendarValidationError("Invalid CalDAV credential reference")
        return secret_ref

    def store_credentials(
        self,
        *,
        username: str | None = None,
        password: str | None = None,
        token: str | None = None,
        existing_ref: str | None = None,
    ) -> str | None:
        """Persist Basic or Bearer credentials and return their opaque reference.

        Returns ``None`` without touching the keyring if neither ``password``
        nor ``token`` is supplied. When ``existing_ref`` is a valid reference,
        it is overwritten in place so old secret material cannot linger.
        """
        if password is not None and not isinstance(password, str):
            raise CalendarValidationError("CalDAV password must be a string")
        if token is not None and not isinstance(token, str):
            raise CalendarValidationError("CalDAV bearer token must be a string")
        if username is not None and not isinstance(username, str):
            raise CalendarValidationError("CalDAV username must be a string")

        password_val = password if password else None
        token_val = token.strip() if token is not None else None
        if token_val == "":
            token_val = None

        if password_val is not None and token_val is not None:
            raise CalendarValidationError(
                "Provide either a password or a bearer token, not both"
            )
        if password_val is None and token_val is None:
            return None

        if token_val is not None:
            if _has_control_chars(token_val):
                raise CalendarValidationError(
                    "CalDAV bearer token contains invalid control characters"
                )
            auth_type: Literal["basic", "bearer"] = "bearer"
            secret_val = token_val
        else:
            auth_type = "basic"
            secret_val = password_val or ""

        if (
            existing_ref is None
            or existing_ref == ""
            or existing_ref == RECOVERY_SETUP_REQUIRED
        ):
            target_ref = f"caldav:{uuid4().hex}"
        else:
            target_ref = self._validate_ref(existing_ref)

        normalized_username = username.strip() or None if username is not None else None
        payload = json.dumps(
            {
                "v": _ENVELOPE_VERSION,
                "auth_type": auth_type,
                "username": normalized_username,
                "secret": secret_val,
            },
            separators=(",", ":"),
            ensure_ascii=True,
        )
        try:
            self._backend.set_password(self.service_name, target_ref, payload)
        except CalendarCredentialStoreError:
            raise
        except Exception:
            raise CalendarCredentialStoreError(_OPAQUE_STORE_ERROR) from None
        return target_ref

    def load_credentials(self, secret_ref: str | None) -> CalDavSecret | None:
        """Load and validate a credential envelope from the keyring."""
        if (
            secret_ref is None
            or secret_ref == ""
            or secret_ref == RECOVERY_SETUP_REQUIRED
        ):
            return None
        validated_ref = self._validate_ref(secret_ref)
        try:
            raw = self._backend.get_password(self.service_name, validated_ref)
        except CalendarCredentialStoreError:
            raise
        except Exception:
            raise CalendarCredentialStoreError(_OPAQUE_STORE_ERROR) from None
        if raw is None:
            return None
        if not isinstance(raw, str):
            raise CalendarCredentialStoreError(_INVALID_PAYLOAD_ERROR)
        try:
            data = json.loads(raw)
        except (TypeError, ValueError):
            raise CalendarCredentialStoreError(_INVALID_PAYLOAD_ERROR) from None
        if not isinstance(data, dict) or data.get("v") != _ENVELOPE_VERSION:
            raise CalendarCredentialStoreError(_INVALID_PAYLOAD_ERROR)
        auth_type = data.get("auth_type")
        username = data.get("username")
        secret = data.get("secret")
        if auth_type not in _VALID_AUTH_TYPES:
            raise CalendarCredentialStoreError(_INVALID_PAYLOAD_ERROR)
        if username is not None and not isinstance(username, str):
            raise CalendarCredentialStoreError(_INVALID_PAYLOAD_ERROR)
        if secret is not None and not isinstance(secret, str):
            raise CalendarCredentialStoreError(_INVALID_PAYLOAD_ERROR)
        if auth_type in ("basic", "bearer") and not secret:
            raise CalendarCredentialStoreError(_INVALID_PAYLOAD_ERROR)
        if auth_type == "bearer" and secret is not None and _has_control_chars(secret):
            raise CalendarCredentialStoreError(_INVALID_PAYLOAD_ERROR)
        return CalDavSecret(auth_type=auth_type, username=username, secret=secret)

    def delete_credentials(self, secret_ref: str | None) -> None:
        """Delete a stored credential entry if present."""
        if (
            secret_ref is None
            or secret_ref == ""
            or secret_ref == RECOVERY_SETUP_REQUIRED
        ):
            return
        validated_ref = self._validate_ref(secret_ref)
        try:
            if self._backend.get_password(self.service_name, validated_ref) is None:
                return
            self._backend.delete_password(self.service_name, validated_ref)
        except CalendarCredentialStoreError:
            raise
        except Exception:
            raise CalendarCredentialStoreError(_OPAQUE_STORE_ERROR) from None


def build_default_caldav_credential_store(
    keyring_backend: Any | None = None,
) -> CalDavCredentialStore:
    """Build a fail-closed CalDAV credential store backed by a secure OS keyring."""
    secure_backend = _resolve_default_secure_backend(keyring_backend)
    return CalDavCredentialStore(keyring_backend=secure_backend)
