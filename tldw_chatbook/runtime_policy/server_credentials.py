from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from threading import RLock
from typing import Any, Protocol
from urllib.parse import quote
from uuid import uuid4

from loguru import logger

SERVER_CREDENTIAL_ACCESS_TOKEN = "access_token"
SERVER_CREDENTIAL_REFRESH_TOKEN = "refresh_token"
SERVER_CREDENTIAL_API_KEY = "api_key"
SERVER_CREDENTIAL_BEARER_TOKEN = "bearer_token"
DEFAULT_KEYRING_SERVICE_NAME = "tldw_chatbook.server_credentials"
RECOVERY_SETUP_REQUIRED = "recovery:setup_required"
_KEYRING_INDEX_USERNAME = "__credential_refs__"
# Windows generic credential blobs are limited to 2,560 bytes. JSON is ASCII,
# so 1,280 characters fit its UTF-16 encoding; parts leave additional margin.
_KEYRING_INDEX_MAX_CHARACTERS = 1280
_KEYRING_INDEX_PART_CHARACTERS = 1024
# Match the existing 16 MiB credential recovery material ceiling. Bound both
# readers and writers before allocating usernames or accessing keyring parts.
_KEYRING_INDEX_MAX_TOTAL_CHARACTERS = 16 * 1024**2
_KEYRING_INDEX_MAX_PARTS = (
    _KEYRING_INDEX_MAX_TOTAL_CHARACTERS // _KEYRING_INDEX_PART_CHARACTERS
)
_RECOVERY_SCOPE_LOCK = RLock()

_KNOWN_SERVER_CREDENTIAL_PURPOSES = (
    SERVER_CREDENTIAL_ACCESS_TOKEN,
    SERVER_CREDENTIAL_REFRESH_TOKEN,
    SERVER_CREDENTIAL_API_KEY,
    SERVER_CREDENTIAL_BEARER_TOKEN,
)
_SECURE_KEYRING_MODULE_PARTS = (
    "macos",
    "windows",
    "secretservice",
    "libsecret",
    "kwallet",
)
_INSECURE_KEYRING_MODULE_PARTS = ("fail", "null", "plaintext", "file")


class ServerCredentialStore(Protocol):
    def set_secret(self, server_id: str, purpose: str, secret: str) -> None: ...

    def get_secret(self, server_id: str, purpose: str) -> str | None: ...

    def delete_secret(self, server_id: str, purpose: str) -> None: ...

    def clear_server(
        self, server_id: str, *, normalized_origin: str | None = None
    ) -> None:
        """Clear stored credentials for one profile, optionally one server.

        Args:
            server_id: `ServerCredentialScope.server_profile_id` to clear.
                In unscoped (default) use this is also the server's own id,
                so omitting `normalized_origin` clears exactly that one
                server -- the pre-task-31824 behavior is unchanged.
            normalized_origin: When given, narrows the clear to entries
                whose `ServerCredentialScope.normalized_origin` also matches
                -- the single server within `server_id`'s profile to clear.
                Omitted (None), every entry under `server_id`'s profile is
                cleared regardless of origin (whole-profile clear).
        """
        ...

    def clear_all(self) -> None: ...

    def set_scoped_secret(self, scope: ServerCredentialScope, secret: str) -> None:
        """Persist `secret` under the exact scope key.

        Args:
            scope: Profile/origin/purpose/principal key the secret is
                stored under.
            secret: Secret value to persist.
        """
        ...

    def get_scoped_secret(self, scope: ServerCredentialScope) -> str | None:
        """Return the secret stored under `scope`, or None if absent.

        Args:
            scope: Profile/origin/purpose/principal key to look up.

        Returns:
            The stored secret, or None if nothing is stored under `scope`
            (and, for a legacy-shaped scope, under its pre-scoping username
            either).
        """
        ...

    def delete_scoped_secret(self, scope: ServerCredentialScope) -> None:
        """Delete the secret stored under `scope`, if any.

        Args:
            scope: Profile/origin/purpose/principal key to delete.
        """
        ...


class CredentialStoreUnavailable(RuntimeError):
    reason_code = "credential_store_unavailable"


@dataclass(frozen=True)
class ServerCredentialRef:
    server_id: str
    purpose: str

    @property
    def username(self) -> str:
        return f"{self.server_id}:{self.purpose}"


@dataclass(frozen=True)
class ServerCredentialScope:
    server_profile_id: str
    normalized_origin: str
    credential_type: str
    principal_id: str | None = None

    @classmethod
    def legacy(cls, server_id: str, purpose: str) -> ServerCredentialScope:
        normalized = _normalize_non_empty(server_id, "server_id")
        return cls(
            server_profile_id=normalized,
            normalized_origin=normalized,
            credential_type=_normalize_purpose(purpose),
            principal_id=None,
        )


def redact_secret(secret: str | None) -> str:
    if not secret:
        return "<unset>"
    if len(secret) <= 8:
        return "<redacted>"
    candidate = f"{secret[:2]}...<redacted>...{secret[-4:]}"
    if candidate == secret:
        candidate = f"{secret[:2]}...<redacted:x>...{secret[-4:]}"
    return candidate


def _normalize_non_empty(value: str, field_name: str) -> str:
    normalized = value.strip()
    if not normalized:
        raise ValueError(f"{field_name} must not be empty")
    return normalized


def _normalize_purpose(purpose: str) -> str:
    normalized = _normalize_non_empty(purpose, "purpose")
    if ":" in normalized:
        raise ValueError("purpose must not contain ':'")
    return normalized


def _username_for_scope(scope: ServerCredentialScope) -> str:
    principal_kind = "none" if scope.principal_id is None else "value"
    principal_value = "" if scope.principal_id is None else scope.principal_id
    return (
        f"{DEFAULT_KEYRING_SERVICE_NAME}:v1|"
        f"profile={quote(scope.server_profile_id, safe='')}|"
        f"origin={quote(scope.normalized_origin, safe='')}|"
        f"principal_kind={principal_kind}|"
        f"principal={quote(principal_value, safe='')}|"
        f"type={quote(scope.credential_type, safe='')}"
    )


def _legacy_username_for_scope(scope: ServerCredentialScope) -> str:
    return f"{scope.server_profile_id}:{scope.credential_type}"


def _is_legacy_scope(scope: ServerCredentialScope) -> bool:
    return (
        scope.normalized_origin == scope.server_profile_id
        and scope.principal_id is None
    )


def _normalize_scope(scope: ServerCredentialScope) -> ServerCredentialScope:
    principal_id = scope.principal_id
    if principal_id is not None:
        principal_id = _normalize_non_empty(principal_id, "principal_id")
    return ServerCredentialScope(
        server_profile_id=_normalize_non_empty(
            scope.server_profile_id, "server_profile_id"
        ),
        normalized_origin=_normalize_non_empty(
            scope.normalized_origin, "normalized_origin"
        ),
        credential_type=_normalize_purpose(scope.credential_type),
        principal_id=principal_id,
    )


def _scope_from_index_entry(entry: Any) -> ServerCredentialScope | None:
    if isinstance(entry, (list, tuple)) and len(entry) == 2:
        server_id, purpose = entry
        if not isinstance(server_id, str) or not isinstance(purpose, str):
            return None
        try:
            return ServerCredentialScope.legacy(server_id, purpose)
        except ValueError:
            return None

    if not isinstance(entry, dict):
        return None
    if entry.get("version") != 1:
        return None

    server_profile_id = entry.get("server_profile_id")
    normalized_origin = entry.get("normalized_origin")
    credential_type = entry.get("credential_type")
    principal_id = entry.get("principal_id")
    if not all(
        isinstance(value, str)
        for value in [server_profile_id, normalized_origin, credential_type]
    ):
        return None
    if principal_id is not None and not isinstance(principal_id, str):
        return None

    try:
        return ServerCredentialScope(
            server_profile_id=_normalize_non_empty(
                server_profile_id, "server_profile_id"
            ),
            normalized_origin=_normalize_non_empty(
                normalized_origin, "normalized_origin"
            ),
            credential_type=_normalize_purpose(credential_type),
            principal_id=principal_id,
        )
    except ValueError:
        return None


def _index_entry_for_scope(scope: ServerCredentialScope) -> dict[str, Any]:
    return {
        "version": 1,
        "server_profile_id": scope.server_profile_id,
        "normalized_origin": scope.normalized_origin,
        "principal_id": scope.principal_id,
        "credential_type": scope.credential_type,
        "username": _username_for_scope(scope),
    }


def _serialize_index(scopes: list[ServerCredentialScope]) -> str:
    unique_scopes = sorted(
        {
            (
                scope.server_profile_id,
                scope.normalized_origin,
                scope.principal_id,
                scope.credential_type,
            )
            for scope in scopes
        },
        key=lambda scope_parts: (
            scope_parts[0],
            scope_parts[1],
            scope_parts[2] or "",
            scope_parts[3],
        ),
    )
    payload = json.dumps(
        [
            _index_entry_for_scope(
                ServerCredentialScope(
                    server_profile_id=server_profile_id,
                    normalized_origin=normalized_origin,
                    principal_id=principal_id,
                    credential_type=credential_type,
                )
            )
            for server_profile_id, normalized_origin, principal_id, credential_type in unique_scopes
        ],
        ensure_ascii=True,
    )
    if len(payload) > _KEYRING_INDEX_MAX_TOTAL_CHARACTERS:
        raise CredentialStoreUnavailable("Credential index exceeds supported size.")
    return payload


def _index_part_usernames(header: Any) -> list[str]:
    if not isinstance(header, dict):
        return []
    generation, parts = header.get("generation"), header.get("parts")
    if (
        header.get("version") != 2
        or not isinstance(generation, str)
        or not re.fullmatch(r"[0-9a-f]{32}", generation)
        or type(parts) is not int
        or not 1 <= parts <= _KEYRING_INDEX_MAX_PARTS
    ):
        raise CredentialStoreUnavailable("Credential index is incomplete.")
    return [f"{_KEYRING_INDEX_USERNAME}:{generation}:{part}" for part in range(parts)]


class InMemoryServerCredentialStore:
    """In-memory credential store, scoped identically to the keyring store.

    Storage key mirrors `KeyringServerCredentialStore`'s scope-derived
    username: `(server_profile_id, normalized_origin, principal_id,
    credential_type)`. The plain `set_secret`/`get_secret`/`delete_secret`
    methods delegate through `ServerCredentialScope.legacy`, so a caller
    using only the plain API sees identical behavior to before per-profile
    scoping existed (task-31416) -- and a caller using the scoped API reads
    back exactly what the plain API wrote for the same `server_id`/`purpose`.
    """

    def __init__(self) -> None:
        self._secrets: dict[tuple[str, str, str | None, str], str] = {}

    @staticmethod
    def _key(scope: ServerCredentialScope) -> tuple[str, str, str | None, str]:
        normalized = _normalize_scope(scope)
        return (
            normalized.server_profile_id,
            normalized.normalized_origin,
            normalized.principal_id,
            normalized.credential_type,
        )

    def set_secret(self, server_id: str, purpose: str, secret: str) -> None:
        self.set_scoped_secret(ServerCredentialScope.legacy(server_id, purpose), secret)

    def get_secret(self, server_id: str, purpose: str) -> str | None:
        return self.get_scoped_secret(ServerCredentialScope.legacy(server_id, purpose))

    def delete_secret(self, server_id: str, purpose: str) -> None:
        self.delete_scoped_secret(ServerCredentialScope.legacy(server_id, purpose))

    def set_scoped_secret(self, scope: ServerCredentialScope, secret: str) -> None:
        self._secrets[self._key(scope)] = secret

    def get_scoped_secret(self, scope: ServerCredentialScope) -> str | None:
        return self._secrets.get(self._key(scope))

    def delete_scoped_secret(self, scope: ServerCredentialScope) -> None:
        self._secrets.pop(self._key(scope), None)

    def clear_server(
        self, server_id: str, *, normalized_origin: str | None = None
    ) -> None:
        normalized_server_id = _normalize_non_empty(server_id, "server_id")
        normalized_origin_value = (
            None
            if normalized_origin is None
            else _normalize_non_empty(normalized_origin, "normalized_origin")
        )
        for key in list(self._secrets):
            if key[0] != normalized_server_id:
                continue
            if (
                normalized_origin_value is not None
                and key[1] != normalized_origin_value
            ):
                continue
            self._secrets.pop(key, None)

    def clear_all(self) -> None:
        self._secrets.clear()


class UnavailableServerCredentialStore:
    def __init__(self, message: str) -> None:
        self.message = message

    def _raise_unavailable(self) -> None:
        raise CredentialStoreUnavailable(self.message)

    def set_secret(self, server_id: str, purpose: str, secret: str) -> None:
        self._raise_unavailable()

    def get_secret(self, server_id: str, purpose: str) -> str | None:
        self._raise_unavailable()

    def delete_secret(self, server_id: str, purpose: str) -> None:
        self._raise_unavailable()

    def clear_server(
        self, server_id: str, *, normalized_origin: str | None = None
    ) -> None:
        self._raise_unavailable()

    def clear_all(self) -> None:
        self._raise_unavailable()

    def set_scoped_secret(self, scope: ServerCredentialScope, secret: str) -> None:
        self._raise_unavailable()

    def get_scoped_secret(self, scope: ServerCredentialScope) -> str | None:
        self._raise_unavailable()

    def delete_scoped_secret(self, scope: ServerCredentialScope) -> None:
        self._raise_unavailable()


def _keyring_backend_children(keyring_backend: Any) -> list[Any]:
    children: list[Any] = []
    for attr_name in ("backends", "_backends", "keyrings", "backend"):
        child = getattr(keyring_backend, attr_name, None)
        if child is None:
            continue
        if isinstance(child, (list, tuple, set)):
            children.extend(child)
        else:
            children.append(child)
    return children


def is_secure_keyring_backend(keyring_backend: Any) -> bool:
    return _resolve_secure_keyring_backend(keyring_backend, seen=set()) is not None


def _resolve_secure_keyring_backend(
    keyring_backend: Any, *, seen: set[int]
) -> Any | None:
    backend_id = id(keyring_backend)
    if backend_id in seen:
        return None
    seen.add(backend_id)

    children = _keyring_backend_children(keyring_backend)
    if children:
        if len(children) != 1:
            return None
        return _resolve_secure_keyring_backend(children[0], seen=seen)

    module_name = str(getattr(keyring_backend.__class__, "__module__", "")).lower()
    priority = getattr(keyring_backend, "priority", None)
    if isinstance(priority, (int, float)) and priority <= 0:
        return None
    if any(part in module_name for part in _INSECURE_KEYRING_MODULE_PARTS):
        return None
    if not any(part in module_name for part in _SECURE_KEYRING_MODULE_PARTS):
        return None
    return keyring_backend


def build_default_server_credential_store(
    keyring_backend: Any | None = None,
) -> ServerCredentialStore:
    if keyring_backend is None:
        import keyring

        keyring_backend = keyring.get_keyring()
    get_keyring = getattr(keyring_backend, "get_keyring", None)
    if callable(get_keyring):
        keyring_backend = get_keyring()
    secure_backend = _resolve_secure_keyring_backend(keyring_backend, seen=set())
    if secure_backend is None:
        raise CredentialStoreUnavailable(
            "No secure OS-backed credential store is available."
        )
    return KeyringServerCredentialStore(keyring_backend=secure_backend)


# TASK-32922: `build_client` resolves the token before its client cache can
# hit, so every server API call re-read the keyring on the UI loop -- one
# SecretService D-Bus round trip per call on Linux. Reads are cached briefly;
# any write or delete through this store drops the whole cache.
# Kept short (Qodo review on #2820): tldw_server drops a rotated key at once,
# so a key rotated by ANOTHER process can fail requests for up to this window.
# ponytail: bounded staleness; invalidate-and-retry on 401 would need a hook
# in every server service -- add one if rotation from other processes grows.
_SECRET_READ_TTL_SECONDS = 5.0


class KeyringServerCredentialStore:
    def __init__(
        self,
        service_name: str = DEFAULT_KEYRING_SERVICE_NAME,
        keyring_backend: Any | None = None,
    ) -> None:
        self.service_name = _normalize_non_empty(service_name, "service_name")
        if keyring_backend is None:
            import keyring

            keyring_backend = keyring
        self._keyring = keyring_backend
        self._reads: dict[str, tuple[float, str | None]] = {}
        # Bumped AFTER every write/delete so a read that raced one is not
        # cached, and nothing cached before it survives.
        self._read_generation = 0

    def _cached_get(self, username: str) -> str | None:
        now = time.monotonic()
        hit = self._reads.get(username)
        if hit is not None and hit[0] > now:
            return hit[1]
        generation = self._read_generation
        value = self._keyring.get_password(self.service_name, username)
        if generation == self._read_generation:
            # Expiry starts when the (possibly prompting) read returns.
            expires = time.monotonic() + _SECRET_READ_TTL_SECONDS
            self._reads[username] = (expires, value)
        return value

    def _drop_cached_reads(self) -> None:
        self._read_generation += 1
        self._reads.clear()

    def _load_index(self) -> list[ServerCredentialScope]:
        payload = self._keyring.get_password(self.service_name, _KEYRING_INDEX_USERNAME)
        if not payload:
            return []
        if (
            isinstance(payload, str)
            and len(payload) > _KEYRING_INDEX_MAX_TOTAL_CHARACTERS
        ):
            raise CredentialStoreUnavailable("Credential index exceeds supported size.")

        try:
            entries = json.loads(payload)
        except (TypeError, ValueError):
            return []

        part_usernames = _index_part_usernames(entries)
        if part_usernames:
            chunks = []
            for username in part_usernames:
                chunk = self._keyring.get_password(self.service_name, username)
                if (
                    not isinstance(chunk, str)
                    or not 1 <= len(chunk) <= _KEYRING_INDEX_PART_CHARACTERS
                ):
                    raise CredentialStoreUnavailable("Credential index is incomplete.")
                chunks.append(chunk)
            try:
                entries = json.loads("".join(chunks))
            except (TypeError, ValueError):
                raise CredentialStoreUnavailable(
                    "Credential index is incomplete."
                ) from None
            if not isinstance(entries, list):
                raise CredentialStoreUnavailable("Credential index is incomplete.")

        scopes: list[ServerCredentialScope] = []
        for entry in entries:
            scope = _scope_from_index_entry(entry)
            if scope is not None:
                scopes.append(scope)
            elif part_usernames:
                raise CredentialStoreUnavailable("Credential index is incomplete.")
        return scopes

    def _save_index(self, scopes: list[ServerCredentialScope]) -> None:
        previous = self._keyring.get_password(
            self.service_name, _KEYRING_INDEX_USERNAME
        )
        try:
            previous_header = json.loads(previous) if previous else None
        except (TypeError, ValueError):
            previous_header = None
        previous_parts = _index_part_usernames(previous_header)
        if not scopes:
            self._delete_index_record()
            self._delete_index_parts(previous_parts)
            return

        payload = _serialize_index(scopes)
        if len(payload) <= _KEYRING_INDEX_MAX_CHARACTERS:
            self._keyring.set_password(
                self.service_name, _KEYRING_INDEX_USERNAME, payload
            )
        else:
            header = {
                "version": 2,
                "generation": uuid4().hex,
                "parts": (len(payload) + _KEYRING_INDEX_PART_CHARACTERS - 1)
                // _KEYRING_INDEX_PART_CHARACTERS,
            }
            written = []
            try:
                for part, username in enumerate(_index_part_usernames(header)):
                    start = part * _KEYRING_INDEX_PART_CHARACTERS
                    written.append(username)
                    self._keyring.set_password(
                        self.service_name,
                        username,
                        payload[start : start + _KEYRING_INDEX_PART_CHARACTERS],
                    )
            except Exception:
                self._delete_index_parts(written)
                raise
            # A root write can commit then raise. Clean new parts only when
            # readback proves the root stayed unchanged or is absent.
            try:
                self._keyring.set_password(
                    self.service_name,
                    _KEYRING_INDEX_USERNAME,
                    json.dumps(header, separators=(",", ":")),
                )
            except Exception:
                try:
                    current = self._keyring.get_password(
                        self.service_name, _KEYRING_INDEX_USERNAME
                    )
                except Exception:  # noqa: BLE001 - retain possibly referenced parts on unknown publication.
                    unpublished = False
                else:
                    unpublished = current is None or current == previous
                if unpublished:
                    self._delete_index_parts(written)
                raise
        self._delete_index_parts(previous_parts)

    def _delete_index_parts(self, usernames: list[str]) -> None:
        """Clean unreferenced metadata without invalidating the committed index."""
        for username in usernames:
            try:
                if self._keyring.get_password(self.service_name, username) is not None:
                    self._keyring.delete_password(self.service_name, username)
            except Exception as error:  # noqa: BLE001 - cleanup must preserve the committed index.
                logger.warning(
                    "Credential index cleanup failed (exception_category={}).",
                    type(error).__name__,
                )

    def _delete_index_record(self) -> None:
        if (
            self._keyring.get_password(self.service_name, _KEYRING_INDEX_USERNAME)
            is None
        ):
            return

        values = getattr(self._keyring, "values", None)
        if isinstance(values, dict):
            values.pop((self.service_name, _KEYRING_INDEX_USERNAME), None)
            return

        self._keyring.delete_password(self.service_name, _KEYRING_INDEX_USERNAME)

    def _remove_scope_from_index(self, scope: ServerCredentialScope) -> None:
        scopes = [
            indexed_scope
            for indexed_scope in self._load_index()
            if (
                indexed_scope.server_profile_id,
                indexed_scope.normalized_origin,
                indexed_scope.principal_id,
                indexed_scope.credential_type,
            )
            != (
                scope.server_profile_id,
                scope.normalized_origin,
                scope.principal_id,
                scope.credential_type,
            )
        ]
        self._save_index(scopes)

    def set_secret(self, server_id: str, purpose: str, secret: str) -> None:
        self.set_scoped_secret(ServerCredentialScope.legacy(server_id, purpose), secret)

    def get_secret(self, server_id: str, purpose: str) -> str | None:
        return self.get_scoped_secret(ServerCredentialScope.legacy(server_id, purpose))

    def delete_secret(self, server_id: str, purpose: str) -> None:
        self.delete_scoped_secret(ServerCredentialScope.legacy(server_id, purpose))

    def set_scoped_secret(self, scope: ServerCredentialScope, secret: str) -> None:
        scope = _normalize_scope(scope)
        with _RECOVERY_SCOPE_LOCK:
            try:
                scopes = self._load_index()
                scopes.append(scope)
                _serialize_index(scopes)
                self._keyring.set_password(
                    self.service_name, _username_for_scope(scope), secret
                )
                self._save_index(scopes)
            finally:
                self._drop_cached_reads()

    def set_recovery_secret_if_absent(
        self, scope: ServerCredentialScope, secret: str
    ) -> None:
        """Create an operation-unique scope; never replace an existing value.

        A retry also adds the index entry that an earlier refused write left out,
        so that clearing the server still finds the value. The value itself is
        complete by then, so an index that is refused again stops nothing.
        """
        with _RECOVERY_SCOPE_LOCK:
            stored = self.get_scoped_secret(scope)
            if stored is not None:
                if stored != secret:
                    raise ValueError("credential_scope_changed")
                try:
                    indexed = self._load_index()
                    if _normalize_scope(scope) not in indexed:
                        self._save_index([*indexed, _normalize_scope(scope)])
                except Exception as error:  # noqa: BLE001 - backend errors may hold secrets
                    logger.warning(
                        "Credential index repair failed (exception_category={}).",
                        type(error).__name__,
                    )
                finally:
                    self._drop_cached_reads()
                return
            self.set_scoped_secret(scope, secret)

    def get_scoped_secret(self, scope: ServerCredentialScope) -> str | None:
        scope = _normalize_scope(scope)
        secret = self._cached_get(_username_for_scope(scope))
        if secret is not None:
            return secret
        if not _is_legacy_scope(scope):
            return None
        return self._cached_get(_legacy_username_for_scope(scope))

    def delete_scoped_secret(self, scope: ServerCredentialScope) -> None:
        with _RECOVERY_SCOPE_LOCK:
            try:
                scope = _normalize_scope(scope)
                self._delete_scoped_value(scope)
                self._remove_scope_from_index(scope)
            finally:
                self._drop_cached_reads()

    def _delete_scoped_value(self, scope: ServerCredentialScope) -> None:
        scope = _normalize_scope(scope)
        username = _username_for_scope(scope)
        legacy_username = _legacy_username_for_scope(scope)

        if self._keyring.get_password(self.service_name, username) is None:
            if not _is_legacy_scope(scope):
                return
            if self._keyring.get_password(self.service_name, legacy_username) is None:
                return
            self._keyring.delete_password(self.service_name, legacy_username)
            return

        self._keyring.delete_password(self.service_name, username)
        legacy_secret_exists = (
            self._keyring.get_password(self.service_name, legacy_username) is not None
        )
        if _is_legacy_scope(scope) and legacy_secret_exists:
            self._keyring.delete_password(self.service_name, legacy_username)

    def _clear_scopes(
        self,
        indexed: list[ServerCredentialScope],
        selected: list[ServerCredentialScope],
    ) -> None:
        remaining = set(indexed)
        completed = False
        try:
            for scope in dict.fromkeys(selected):
                try:
                    self._delete_scoped_value(scope)
                    if scope in remaining:
                        remaining.remove(scope)
                        completed = True
                finally:
                    self._drop_cached_reads()
        except Exception as error:
            # Only finished deletions leave the index, including on partial failure.
            if completed:
                try:
                    self._save_index(list(remaining))
                except Exception as publication_error:
                    raise error from publication_error
            raise
        if completed:
            self._save_index(list(remaining))

    def clear_server(
        self, server_id: str, *, normalized_origin: str | None = None
    ) -> None:
        normalized_server_id = _normalize_non_empty(server_id, "server_id")
        normalized_origin_value = (
            None
            if normalized_origin is None
            else _normalize_non_empty(normalized_origin, "normalized_origin")
        )
        with _RECOVERY_SCOPE_LOCK:
            indexed = self._load_index()
            selected = [
                scope
                for scope in indexed
                if scope.server_profile_id == normalized_server_id
                and (
                    normalized_origin_value is None
                    or scope.normalized_origin == normalized_origin_value
                )
            ]
            # Pre-task-31416 un-migrated entries were keyed directly on
            # server_id (profile == origin); only relevant when this clear
            # isn't narrowed to a different origin within a scoped profile.
            if (
                normalized_origin_value is None
                or normalized_origin_value == normalized_server_id
            ):
                selected.extend(
                    ServerCredentialScope.legacy(normalized_server_id, purpose)
                    for purpose in _KNOWN_SERVER_CREDENTIAL_PURPOSES
                )
            self._clear_scopes(indexed, selected)

    def clear_all(self) -> None:
        with _RECOVERY_SCOPE_LOCK:
            indexed = self._load_index()
            self._clear_scopes(indexed, indexed)


__all__ = [
    "DEFAULT_KEYRING_SERVICE_NAME",
    "SERVER_CREDENTIAL_ACCESS_TOKEN",
    "SERVER_CREDENTIAL_API_KEY",
    "SERVER_CREDENTIAL_BEARER_TOKEN",
    "SERVER_CREDENTIAL_REFRESH_TOKEN",
    "CredentialStoreUnavailable",
    "InMemoryServerCredentialStore",
    "KeyringServerCredentialStore",
    "ServerCredentialRef",
    "ServerCredentialScope",
    "ServerCredentialStore",
    "UnavailableServerCredentialStore",
    "build_default_server_credential_store",
    "is_secure_keyring_backend",
    "redact_secret",
]
