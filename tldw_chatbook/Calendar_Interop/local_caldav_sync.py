"""Local-mode read-only CalDAV account, binding, and sync orchestration (ADR-415)."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Mapping
from contextlib import nullcontext
from datetime import datetime, timedelta, timezone
import sqlite3
import threading
from typing import Any, TypeVar
from urllib.parse import urlsplit, urlunsplit

import httpx
from pydantic import BaseModel, ValidationError

from ..Utils import egress
from ..Utils.sensitive_config_keys import is_sensitive_config_key
from ..runtime_policy.server_credentials import RECOVERY_SETUP_REQUIRED
from ..tldw_api.calendar_schemas import (
    CalDavAccountMutationResponse,
    CalDavAccountVerifyRequest,
    CalDavAccountVerifyResponse,
    CalendarSyncEventListResponse,
    CalendarSyncEventResponse,
    CalendarSyncTriggerRequest,
    CalendarSyncTriggerResponse,
    ExternalCalendarAccountCreateRequest,
    ExternalCalendarAccountListResponse,
    ExternalCalendarAccountResponse,
    ExternalCalendarBindingCreateRequest,
    ExternalCalendarBindingListResponse,
    ExternalCalendarBindingResponse,
    ExternalCalendarBindingUpdateRequest,
    ExternalCalendarDiscoveryResponse,
)
from .caldav_credentials import (
    CalDavCredentialStore,
    CalDavSecret,
    build_default_caldav_credential_store,
)
from .caldav_egress import validate_caldav_url
from .caldav_protocol import (
    discover_caldav_calendars,
    fetch_caldav_calendar_events,
    verify_caldav_account,
)
from .constants import (
    DEFAULT_SYNC_INTERVAL_MINUTES,
    LOCAL_OWNER_USER_ID,
    LOCAL_TENANT_ID,
)
from .errors import (
    CalendarAuthError,
    CalendarError,
    CalendarNotFound,
    CalendarSyncError,
    CalendarValidationError,
)
from .local_calendar_db import (
    CalendarSyncEventRow,
    ExternalCalendarAccountRow,
    ExternalCalendarBindingRow,
    LocalCalendarDB,
)
from .recurrence import resolve_timed_temporal

_TModel = TypeVar("_TModel", bound=BaseModel)

_SECRET_METADATA_KEYS: frozenset[str] = frozenset(
    {
        "password",
        "token",
        "secret",
        "authorization",
        "api_key",
        "access_token",
        "refresh_token",
        "client_secret",
        "secret_ref",
    }
)
_SUPPORTED_PROVIDER = "caldav"


def _coerce_model(payload: Any, model_cls: type[_TModel]) -> _TModel:
    if isinstance(payload, model_cls):
        return payload
    if isinstance(payload, Mapping):
        try:
            return model_cls.model_validate(dict(payload))
        except ValidationError as exc:
            details = "; ".join(
                f"{'.'.join(str(part) for part in err.get('loc', ())) or '<root>'}: "
                f"{err.get('msg', 'invalid value')}"
                for err in exc.errors(include_input=False, include_url=False)
            )
            raise CalendarValidationError(
                f"Invalid {model_cls.__name__}: {details}"
            ) from None
    raise CalendarValidationError(
        f"Expected {model_cls.__name__} or mapping, got {type(payload).__name__}"
    )


def _has_control_chars(value: str) -> bool:
    return any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in value)


def _is_secret_metadata_key(key: object) -> bool:
    return (
        str(key).strip().lower() in _SECRET_METADATA_KEYS
        or is_sensitive_config_key(key)
    )


def _sanitize_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {
            str(k): _sanitize_value(v)
            for k, v in value.items()
            if not _is_secret_metadata_key(k)
        }
    if isinstance(value, (list, tuple)):
        return [_sanitize_value(item) for item in value]
    return value


def _sanitize_metadata(metadata: Mapping[str, Any] | None) -> dict[str, Any]:
    if not metadata:
        return {}
    return _sanitize_value(metadata)


def _sanitize_url_for_metadata(url: str) -> str:
    try:
        parsed = urlsplit(url)
    except ValueError:
        return ""
    host = (parsed.hostname or "").lower()
    if not host:
        return ""
    rendered_host = f"[{host}]" if ":" in host else host
    try:
        port = parsed.port
    except ValueError:
        port = None
    rendered_port = f":{port}" if port is not None else ""
    return urlunsplit((parsed.scheme.lower(), f"{rendered_host}{rendered_port}", parsed.path, "", ""))


def _effective_account_status(row: ExternalCalendarAccountRow) -> str:
    if row.deleted_at is not None:
        return row.status
    if row.revoked_at is not None or row.status == "revoked":
        return "revoked"
    if row.secret_ref == RECOVERY_SETUP_REQUIRED:
        return "reauth_required"
    return row.status


def _account_row_to_response(
    row: ExternalCalendarAccountRow,
) -> ExternalCalendarAccountResponse:
    meta = _sanitize_metadata(row.account_metadata)
    safe_url = _sanitize_url_for_metadata(row.server_url)
    if safe_url:
        meta["server_url"] = safe_url
    if row.username is not None:
        meta["username"] = row.username
    else:
        meta.pop("username", None)
    return ExternalCalendarAccountResponse(
        id=row.id,
        tenant_id=row.tenant_id,
        user_id=row.user_id,
        provider=row.provider,
        display_name=row.display_name,
        account_metadata=meta,
        status=_effective_account_status(row),
        revoked_at=row.revoked_at,
        deleted_at=row.deleted_at,
        created_at=row.created_at,
        updated_at=row.updated_at,
    )


def _binding_row_to_response(
    row: ExternalCalendarBindingRow,
) -> ExternalCalendarBindingResponse:
    return ExternalCalendarBindingResponse(
        id=row.id,
        account_id=row.account_id,
        calendar_id=row.calendar_id,
        remote_calendar_id=row.remote_calendar_id,
        remote_display_name=row.remote_display_name,
        sync_enabled=row.sync_enabled,
        sync_interval_minutes=row.sync_interval_minutes,
        lookback_days=row.lookback_days,
        lookahead_days=row.lookahead_days,
        provider_capabilities=(
            dict(row.provider_capabilities)
            if row.provider_capabilities is not None
            else None
        ),
        sync_cursor=row.sync_cursor,
        last_sync_at=row.last_sync_at,
        next_scan_at=row.next_scan_at,
        last_error=row.last_error,
        disabled_at=row.disabled_at,
        deleted_at=row.deleted_at,
        created_at=row.created_at,
        updated_at=row.updated_at,
    )


def _sync_event_row_to_response(
    row: CalendarSyncEventRow,
) -> CalendarSyncEventResponse:
    return CalendarSyncEventResponse(
        id=row.id,
        binding_id=row.binding_id,
        account_id=row.account_id,
        event_type=row.event_type,
        status=row.status,
        started_at=row.started_at,
        finished_at=row.finished_at,
        items_seen=row.items_seen,
        items_upserted=row.items_upserted,
        items_tombstoned=row.items_tombstoned,
        error_message=row.error_message,
        metadata=dict(row.metadata) if row.metadata is not None else None,
        created_at=row.created_at,
    )


def _build_transient_secret(
    *,
    username: str | None,
    password: str | None,
    token: str | None,
) -> CalDavSecret | None:
    password_val = password if password else None
    token_val = token.strip() if isinstance(token, str) else None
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
        return CalDavSecret(auth_type="bearer", username=None, secret=token_val)
    normalized_username = username.strip() or None if isinstance(username, str) else None
    return CalDavSecret(
        auth_type="basic", username=normalized_username, secret=password_val
    )


class LocalCalDavSyncService:
    """Orchestrate local-mode read-only CalDAV accounts, bindings, and syncs."""

    def __init__(
        self,
        db_provider: Callable[[], LocalCalendarDB] | LocalCalendarDB,
        *,
        credential_store: CalDavCredentialStore | None = None,
        credential_store_factory: Callable[[], CalDavCredentialStore] | None = None,
        http_client_factory: Callable[[], httpx.Client] | None = None,
        resolver: Callable[[str], list[str]] | None = None,
        now_provider: Callable[[], datetime] | None = None,
        tenant_id: str = LOCAL_TENANT_ID,
        user_id: int = LOCAL_OWNER_USER_ID,
    ) -> None:
        if callable(db_provider):
            self._db_provider = db_provider
        else:
            self._db_provider = lambda: db_provider
        self._credential_store = credential_store
        self._credential_store_factory = credential_store_factory
        self._credential_store_lock = threading.Lock()
        self._http_client_factory = http_client_factory
        self._resolver = resolver
        self._now_provider = now_provider or (lambda: datetime.now(timezone.utc))
        self.tenant_id = tenant_id
        self.user_id = int(user_id)
        self._binding_locks_guard = threading.Lock()
        self._binding_locks: dict[int, threading.Lock] = {}

    @property
    def db(self) -> LocalCalendarDB:
        return self._db_provider()

    def _now(self) -> datetime:
        current = self._now_provider()
        if current.tzinfo is None:
            return current.replace(tzinfo=timezone.utc)
        return current.astimezone(timezone.utc)

    def _get_credential_store(self) -> CalDavCredentialStore:
        store = self._credential_store
        if store is not None:
            return store
        with self._credential_store_lock:
            if self._credential_store is None:
                factory = (
                    self._credential_store_factory
                    or build_default_caldav_credential_store
                )
                self._credential_store = factory()
            return self._credential_store

    def _http_client_ctx(self) -> Any:
        if self._http_client_factory is not None:
            return self._http_client_factory()
        return nullcontext(None)

    def _get_binding_lock(self, binding_id: int) -> threading.Lock:
        key = int(binding_id)
        with self._binding_locks_guard:
            lock = self._binding_locks.get(key)
            if lock is None:
                lock = threading.Lock()
                self._binding_locks[key] = lock
            return lock

    def _require_usable_account(
        self, account_id: int
    ) -> tuple[ExternalCalendarAccountRow, CalDavSecret | None]:
        row = self.db.get_external_account(account_id)
        if row.revoked_at is not None or row.status == "revoked":
            raise CalendarSyncError(
                f"CalDAV account {account_id} has been revoked; "
                "re-authenticate or re-add the account."
            )
        if row.secret_ref == RECOVERY_SETUP_REQUIRED or row.status == "reauth_required":
            raise CalendarSyncError(
                f"CalDAV account {account_id} requires re-authentication "
                "before verifying, discovering, or syncing."
            )
        if row.secret_ref is None:
            return row, None
        secret = self._get_credential_store().load_credentials(row.secret_ref)
        if secret is None:
            raise CalendarSyncError(
                f"Stored credentials for CalDAV account {account_id} are missing; "
                "please re-authenticate."
            )
        return row, secret

    # ------------------------------------------------------------------
    # External CalDAV Accounts
    # ------------------------------------------------------------------

    async def list_external_calendar_accounts(
        self,
    ) -> ExternalCalendarAccountListResponse:
        rows = self.db.list_external_accounts(
            tenant_id=self.tenant_id,
            user_id=self.user_id,
            include_deleted=False,
            include_revoked=True,
        )
        items = [_account_row_to_response(row) for row in rows]
        return ExternalCalendarAccountListResponse(items=items, total=len(items))

    async def create_external_calendar_account(
        self, payload: ExternalCalendarAccountCreateRequest | Mapping[str, Any]
    ) -> ExternalCalendarAccountResponse:
        req = _coerce_model(payload, ExternalCalendarAccountCreateRequest)
        return await asyncio.to_thread(self._create_account_sync, req)

    def _create_account_sync(
        self, req: ExternalCalendarAccountCreateRequest
    ) -> ExternalCalendarAccountResponse:
        provider = req.provider.strip().lower()
        if provider != _SUPPORTED_PROVIDER:
            raise CalendarValidationError(
                f"Unsupported local external calendar provider: {req.provider!r}; "
                "only 'caldav' is supported."
            )
        if not req.server_url or not req.server_url.strip():
            raise CalendarValidationError("CalDAV server_url is required")
        normalized_url, _ = validate_caldav_url(
            req.server_url.strip(), resolver=self._resolver
        )
        username = req.username.strip() or None if isinstance(req.username, str) else None
        transient_secret = _build_transient_secret(
            username=username, password=req.password, token=req.token
        )
        if transient_secret is not None and req.secret_ref is not None:
            raise CalendarValidationError(
                "Provide either password/token or secret_ref, not both"
            )
        provided_ref: str | None = None
        if transient_secret is None and req.secret_ref is not None:
            if not CalDavCredentialStore.is_valid_ref(req.secret_ref):
                raise CalendarValidationError("Invalid CalDAV credential reference")
            if self.db.is_secret_ref_in_use(req.secret_ref):
                raise CalendarValidationError(
                    "External account secret_ref is already assigned to another account."
                )
            provided_ref = req.secret_ref

        initial_status = "active"
        if req.verify_before_create:
            probe_secret = transient_secret
            if probe_secret is None and provided_ref is not None:
                probe_secret = self._get_credential_store().load_credentials(provided_ref)
                if probe_secret is None:
                    raise CalendarSyncError(
                        "Stored credentials for the provided CalDAV reference are missing."
                    )
            with self._http_client_ctx() as http_client:
                outcome = verify_caldav_account(
                    normalized_url,
                    probe_secret,
                    client=http_client,
                    resolver=self._resolver,
                )
            if not outcome.verified:
                raise CalendarSyncError(
                    outcome.error or f"CalDAV verification failed ({outcome.status})"
                )
            initial_status = "verified"

        secret_ref = provided_ref
        created_secret_ref: str | None = None
        if transient_secret is not None:
            store = self._get_credential_store()
            secret_ref = store.store_credentials(
                username=username,
                password=req.password,
                token=req.token,
            )
            created_secret_ref = secret_ref

        try:
            row = self.db.create_external_account(
                provider=provider,
                display_name=req.display_name,
                server_url=normalized_url,
                username=username,
                secret_ref=secret_ref,
                account_metadata=_sanitize_metadata(req.account_metadata),
                status=initial_status,
                tenant_id=self.tenant_id,
                user_id=self.user_id,
            )
        except Exception:
            if created_secret_ref is not None:
                self._get_credential_store().delete_credentials(created_secret_ref)
            raise
        return _account_row_to_response(row)

    async def update_external_calendar_account_credentials(
        self,
        account_id: int,
        payload: CalDavAccountVerifyRequest | Mapping[str, Any],
        *,
        verify: bool = False,
    ) -> ExternalCalendarAccountResponse:
        req = _coerce_model(payload, CalDavAccountVerifyRequest)
        return await asyncio.to_thread(
            self._update_account_credentials_sync, account_id, req, verify=verify
        )

    def _update_account_credentials_sync(
        self,
        account_id: int,
        req: CalDavAccountVerifyRequest,
        *,
        verify: bool = False,
    ) -> ExternalCalendarAccountResponse:
        row = self.db.get_external_account(account_id)
        if req.server_url is not None and req.server_url.strip():
            next_url, _ = validate_caldav_url(
                req.server_url.strip(), resolver=self._resolver
            )
        else:
            next_url = row.server_url

        if "username" in req.model_fields_set:
            next_username = (
                req.username.strip() or None if isinstance(req.username, str) else None
            )
        else:
            next_username = row.username

        new_secret = _build_transient_secret(
            username=next_username, password=req.password, token=req.token
        )
        is_cross_origin = not egress.same_origin(row.server_url, next_url)
        if is_cross_origin and new_secret is None and row.secret_ref is not None:
            raise CalendarValidationError(
                "Changing CalDAV server_url to a different origin requires "
                "supplying new credentials."
            )
        if new_secret is None and (
            row.secret_ref == RECOVERY_SETUP_REQUIRED
            or row.revoked_at is not None
            or row.status == "revoked"
        ):
            raise CalendarValidationError(
                "Provide a new password or bearer token to re-authenticate this account."
            )

        existing_basic_secret: CalDavSecret | None = None
        username_changed = (
            "username" in req.model_fields_set and next_username != row.username
        )
        if (
            new_secret is None
            and row.secret_ref is not None
            and row.secret_ref != RECOVERY_SETUP_REQUIRED
            and (verify or username_changed)
        ):
            loaded = self._get_credential_store().load_credentials(row.secret_ref)
            if loaded is None:
                raise CalendarSyncError(
                    f"Stored credentials for CalDAV account {account_id} are missing; "
                    "please re-authenticate."
                )
            if loaded.auth_type == "basic":
                existing_basic_secret = CalDavSecret(
                    auth_type="basic",
                    username=next_username,
                    secret=loaded.secret,
                )
            else:
                existing_basic_secret = loaded

        next_status = "active"
        if verify:
            probe_secret = new_secret if new_secret is not None else existing_basic_secret
            with self._http_client_ctx() as http_client:
                outcome = verify_caldav_account(
                    next_url,
                    probe_secret,
                    client=http_client,
                    resolver=self._resolver,
                )
            if not outcome.verified:
                raise CalendarSyncError(
                    outcome.error or f"CalDAV verification failed ({outcome.status})"
                )
            next_status = "verified"

        old_secret_ref = (
            row.secret_ref
            if row.secret_ref not in (None, "", RECOVERY_SETUP_REQUIRED)
            else None
        )
        next_secret_ref = row.secret_ref
        created_fresh_ref: str | None = None
        store: CalDavCredentialStore | None = None
        if new_secret is not None:
            store = self._get_credential_store()
            next_secret_ref = store.store_credentials(
                username=next_username,
                password=req.password,
                token=req.token,
                existing_ref=None,
            )
            created_fresh_ref = next_secret_ref
        elif (
            username_changed
            and existing_basic_secret is not None
            and existing_basic_secret.auth_type == "basic"
            and old_secret_ref is not None
        ):
            store = self._get_credential_store()
            next_secret_ref = store.store_credentials(
                username=next_username,
                password=existing_basic_secret.secret,
                existing_ref=None,
            )
            created_fresh_ref = next_secret_ref

        try:
            updated = self.db.update_external_account(
                account_id,
                {
                    "server_url": next_url,
                    "username": next_username,
                    "secret_ref": next_secret_ref,
                    "status": next_status,
                    "revoked_at": None,
                },
            )
        except Exception:
            if created_fresh_ref is not None and store is not None:
                try:
                    store.delete_credentials(created_fresh_ref)
                except Exception:  # noqa: BLE001 - preserve original DB error
                    pass
            raise

        if (
            created_fresh_ref is not None
            and old_secret_ref is not None
            and old_secret_ref != created_fresh_ref
            and store is not None
        ):
            try:
                store.delete_credentials(old_secret_ref)
            except Exception:  # noqa: BLE001 - DB already committed with new ref
                pass
        return _account_row_to_response(updated)

    async def verify_external_calendar_account(
        self,
        account_id: int,
        payload: CalDavAccountVerifyRequest | Mapping[str, Any] | None = None,
    ) -> CalDavAccountVerifyResponse:
        req = (
            _coerce_model(payload, CalDavAccountVerifyRequest)
            if payload is not None
            else CalDavAccountVerifyRequest()
        )
        return await asyncio.to_thread(self._verify_account_sync, account_id, req)

    def _verify_account_sync(
        self, account_id: int, req: CalDavAccountVerifyRequest
    ) -> CalDavAccountVerifyResponse:
        has_override_cred = bool(req.password) or bool(
            isinstance(req.token, str) and req.token.strip()
        )
        has_any_override = (
            has_override_cred
            or (req.server_url is not None and bool(req.server_url.strip()))
            or ("username" in req.model_fields_set)
        )
        if has_override_cred:
            row = self.db.get_external_account(account_id)
            username = (
                req.username.strip() or None
                if "username" in req.model_fields_set and isinstance(req.username, str)
                else (None if "username" in req.model_fields_set else row.username)
            )
            secret = _build_transient_secret(
                username=username, password=req.password, token=req.token
            )
        else:
            row, secret = self._require_usable_account(account_id)

        if req.server_url is not None and req.server_url.strip():
            target_url, _ = validate_caldav_url(
                req.server_url.strip(), resolver=self._resolver
            )
        else:
            target_url = row.server_url

        if (
            not has_override_cred
            and secret is not None
            and not egress.same_origin(row.server_url, target_url)
        ):
            raise CalendarValidationError(
                "Cannot forward stored CalDAV credentials to a different origin; "
                "provide new credentials to verify a different server URL."
            )

        if (
            not has_override_cred
            and "username" in req.model_fields_set
            and secret is not None
            and secret.auth_type == "basic"
        ):
            effective_username = (
                req.username.strip() or None if isinstance(req.username, str) else None
            )
            secret = CalDavSecret(
                auth_type="basic",
                username=effective_username,
                secret=secret.secret,
            )

        started_at = self._now().isoformat()
        with self._http_client_ctx() as http_client:
            outcome = verify_caldav_account(
                target_url,
                secret,
                client=http_client,
                resolver=self._resolver,
            )
        finished_at = self._now().isoformat()
        self.db.record_sync_event(
            event_type="verify",
            status="succeeded" if outcome.verified else "failed",
            account_id=row.id,
            started_at=started_at,
            finished_at=finished_at,
            error_message=outcome.error,
        )
        if not has_any_override:
            self.db.update_external_account(
                row.id,
                {"status": "verified" if outcome.verified else "error"},
            )
        return CalDavAccountVerifyResponse(
            account_id=row.id,
            verified=outcome.verified,
            status=outcome.status,
            error=outcome.error,
        )

    async def discover_external_calendars(
        self, account_id: int
    ) -> ExternalCalendarDiscoveryResponse:
        return await asyncio.to_thread(self._discover_calendars_sync, account_id)

    def _discover_calendars_sync(
        self, account_id: int
    ) -> ExternalCalendarDiscoveryResponse:
        row, secret = self._require_usable_account(account_id)
        started_at = self._now().isoformat()
        try:
            with self._http_client_ctx() as http_client:
                items = discover_caldav_calendars(
                    row.server_url,
                    secret,
                    client=http_client,
                    resolver=self._resolver,
                )
        except CalendarError as exc:
            self.db.record_sync_event(
                event_type="discover",
                status="failed",
                account_id=row.id,
                started_at=started_at,
                finished_at=self._now().isoformat(),
                error_message=str(exc),
            )
            raise
        self.db.record_sync_event(
            event_type="discover",
            status="succeeded",
            account_id=row.id,
            started_at=started_at,
            finished_at=self._now().isoformat(),
            items_seen=len(items),
        )
        return ExternalCalendarDiscoveryResponse(items=items)

    async def revoke_external_calendar_account(
        self, account_id: int
    ) -> CalDavAccountMutationResponse:
        row = self.db.get_external_account(account_id)
        if row.secret_ref and row.secret_ref != RECOVERY_SETUP_REQUIRED:
            await asyncio.to_thread(
                self._get_credential_store().delete_credentials, row.secret_ref
            )
        now_iso = self._now().isoformat()
        self.db.revoke_external_account(account_id, timestamp=now_iso)
        self.db.record_sync_event(
            event_type="revoke",
            status="succeeded",
            account_id=account_id,
            started_at=now_iso,
            finished_at=now_iso,
        )
        return CalDavAccountMutationResponse(revoked=True, deleted=None)

    async def delete_external_calendar_account(
        self, account_id: int
    ) -> CalDavAccountMutationResponse:
        row = self.db.get_external_account(account_id)
        if row.secret_ref and row.secret_ref != RECOVERY_SETUP_REQUIRED:
            await asyncio.to_thread(
                self._get_credential_store().delete_credentials, row.secret_ref
            )
        deleted = self.db.soft_delete_external_account(
            account_id, timestamp=self._now().isoformat()
        )
        return CalDavAccountMutationResponse(revoked=None, deleted=deleted)

    # ------------------------------------------------------------------
    # External CalDAV Bindings
    # ------------------------------------------------------------------

    async def create_external_calendar_binding(
        self, payload: ExternalCalendarBindingCreateRequest | Mapping[str, Any]
    ) -> ExternalCalendarBindingResponse:
        req = _coerce_model(payload, ExternalCalendarBindingCreateRequest)
        account = self.db.get_external_account(req.account_id)
        if account.revoked_at is not None or account.status == "revoked":
            raise CalendarSyncError(
                f"CalDAV account {req.account_id} is revoked and cannot bind calendars."
            )
        remote_url, _ = validate_caldav_url(
            req.remote_calendar_id.strip(), resolver=self._resolver
        )
        if not egress.same_origin(account.server_url, remote_url):
            raise CalendarValidationError(
                "External calendar binding URL must share the same origin "
                "(scheme, host, and port) as its CalDAV account."
            )
        row = self.db.create_external_binding(
            account_id=req.account_id,
            calendar_id=req.calendar_id,
            remote_calendar_id=remote_url,
            remote_display_name=req.remote_display_name,
            sync_enabled=req.sync_enabled,
            sync_interval_minutes=req.sync_interval_minutes,
            lookback_days=req.lookback_days,
            lookahead_days=req.lookahead_days,
            provider_capabilities=req.provider_capabilities,
        )
        return _binding_row_to_response(row)

    async def list_external_calendar_bindings(
        self,
        account_id: int | None = None,
        *,
        calendar_id: int | None = None,
    ) -> ExternalCalendarBindingListResponse:
        if account_id is not None:
            self.db.get_external_account(account_id)
        rows = self.db.list_external_bindings(
            account_id=account_id, calendar_id=calendar_id, include_deleted=False
        )
        items = [_binding_row_to_response(row) for row in rows]
        return ExternalCalendarBindingListResponse(items=items, total=len(items))

    async def update_external_calendar_binding(
        self,
        binding_id: int,
        payload: ExternalCalendarBindingUpdateRequest | Mapping[str, Any],
    ) -> ExternalCalendarBindingResponse:
        req = _coerce_model(payload, ExternalCalendarBindingUpdateRequest)
        updates: dict[str, Any] = {}
        for field_name in (
            "sync_enabled",
            "sync_interval_minutes",
            "lookback_days",
            "lookahead_days",
            "provider_capabilities",
        ):
            if field_name in req.model_fields_set:
                updates[field_name] = getattr(req, field_name)
        row = self.db.update_external_binding(binding_id, updates)
        return _binding_row_to_response(row)

    async def enable_external_calendar_binding(
        self, binding_id: int
    ) -> ExternalCalendarBindingResponse:
        row = self.db.update_external_binding(binding_id, {"sync_enabled": True})
        return _binding_row_to_response(row)

    async def disable_external_calendar_binding(
        self, binding_id: int
    ) -> ExternalCalendarBindingResponse:
        row = self.db.update_external_binding(binding_id, {"sync_enabled": False})
        return _binding_row_to_response(row)

    async def delete_external_calendar_binding(
        self, binding_id: int
    ) -> CalDavAccountMutationResponse:
        deleted = self.db.soft_delete_external_binding(
            binding_id, timestamp=self._now().isoformat()
        )
        if not deleted:
            raise CalendarNotFound(f"External calendar binding {binding_id} not found")
        return CalDavAccountMutationResponse(revoked=None, deleted=True)

    async def get_external_calendar_binding_sync_status(
        self, binding_id: int
    ) -> ExternalCalendarBindingResponse:
        return _binding_row_to_response(self.db.get_external_binding(binding_id))

    async def list_external_calendar_binding_sync_events(
        self,
        binding_id: int,
        *,
        limit: int | None = 50,
        offset: int | None = 0,
    ) -> CalendarSyncEventListResponse:
        self.db.get_external_binding(binding_id)
        eff_limit = 50 if limit is None else int(limit)
        eff_offset = 0 if offset is None else int(offset)
        if eff_limit < 1:
            raise CalendarValidationError("limit must be at least 1")
        if eff_offset < 0:
            raise CalendarValidationError("offset must be non-negative")
        rows = self.db.list_sync_events(binding_id, limit=eff_limit + eff_offset)
        sliced = rows[eff_offset : eff_offset + eff_limit]
        items = [_sync_event_row_to_response(row) for row in sliced]
        return CalendarSyncEventListResponse(items=items, total=len(items))

    # ------------------------------------------------------------------
    # Sync execution
    # ------------------------------------------------------------------

    async def trigger_external_calendar_sync(
        self,
        binding_id: int,
        payload: CalendarSyncTriggerRequest | Mapping[str, Any] | None = None,
    ) -> CalendarSyncTriggerResponse:
        req = (
            _coerce_model(payload, CalendarSyncTriggerRequest)
            if payload is not None
            else CalendarSyncTriggerRequest()
        )
        return await asyncio.to_thread(self._sync_binding_sync, binding_id, req)

    def sync_due_external_bindings(
        self, reason: str = "auto_sync_on_open"
    ) -> list[CalendarSyncTriggerResponse]:
        """Synchronize all due enabled bindings on active accounts sequentially."""
        now_iso = self._now().isoformat()
        due_bindings = self.db.list_due_external_bindings(now_iso)
        results: list[CalendarSyncTriggerResponse] = []
        for binding in due_bindings:
            req = CalendarSyncTriggerRequest(reason=reason)
            try:
                outcome = self._sync_binding_sync(
                    binding.id, req, skip_if_unavailable=True
                )
            except (CalendarNotFound, CalendarError):
                continue
            if outcome is not None:
                results.append(outcome)
        return results

    def _sync_binding_sync(
        self,
        binding_id: int,
        req: CalendarSyncTriggerRequest,
        *,
        skip_if_unavailable: bool = False,
    ) -> CalendarSyncTriggerResponse | None:
        lock = self._get_binding_lock(binding_id)
        with lock:
            binding = self.db.get_external_binding(binding_id)
            if not binding.sync_enabled or binding.disabled_at is not None:
                if skip_if_unavailable:
                    return None
                raise CalendarSyncError(
                    f"External calendar binding {binding_id} is disabled; "
                    "enable sync before running."
                )
            try:
                account, secret = self._require_usable_account(binding.account_id)
            except CalendarSyncError:
                if skip_if_unavailable:
                    return None
                raise
            if not egress.same_origin(account.server_url, binding.remote_calendar_id):
                if skip_if_unavailable:
                    return None
                raise CalendarSyncError(
                    f"External calendar binding {binding.id} points to a different origin "
                    f"than CalDAV account {account.id}; refusing to send credentials."
                )

            event_type = (
                "auto_sync_on_open"
                if req.reason == "auto_sync_on_open"
                else "manual_sync"
            )
            started_dt = self._now()
            started_at = started_dt.isoformat()
            custom_window = bool(req.window_start or req.window_end)
            window_start_dt = (
                resolve_timed_temporal(req.window_start, timezone.utc).astimezone(
                    timezone.utc
                )
                if req.window_start
                else started_dt - timedelta(days=binding.lookback_days)
            )
            window_end_dt = (
                resolve_timed_temporal(req.window_end, timezone.utc).astimezone(
                    timezone.utc
                )
                if req.window_end
                else started_dt + timedelta(days=binding.lookahead_days)
            )
            if window_end_dt <= window_start_dt:
                raise CalendarValidationError(
                    "Sync window_end must be after window_start"
                )

            target_cal = self.db.get_calendar(binding.calendar_id)
            known_etags = self.db.list_binding_item_etags(binding.id)
            interval_minutes = (
                binding.sync_interval_minutes or DEFAULT_SYNC_INTERVAL_MINUTES
            )

            try:
                with self._http_client_ctx() as http_client:
                    outcome = fetch_caldav_calendar_events(
                        binding.remote_calendar_id,
                        secret,
                        window_start=window_start_dt,
                        window_end=window_end_dt,
                        default_timezone=target_cal.timezone,
                        known_ctag=None if custom_window else binding.sync_cursor,
                        known_etags=known_etags,
                        force_full_scan=custom_window,
                        client=http_client,
                        resolver=self._resolver,
                    )
            except CalendarError as exc:
                finished_dt = self._now()
                finished_at = finished_dt.isoformat()
                next_scan_at = (
                    finished_dt + timedelta(minutes=interval_minutes)
                ).isoformat()
                err_msg = str(exc)
                if isinstance(exc, CalendarAuthError):
                    self.db.update_external_account(
                        account.id,
                        {"status": "reauth_required"},
                    )
                self.db.update_external_binding(
                    binding.id,
                    {"last_error": err_msg, "next_scan_at": next_scan_at},
                )
                self.db.record_sync_event(
                    binding_id=binding.id,
                    account_id=account.id,
                    event_type=event_type,
                    status="failed",
                    started_at=started_at,
                    finished_at=finished_at,
                    error_message=err_msg,
                    metadata={"reason": req.reason},
                )
                return CalendarSyncTriggerResponse(
                    binding_id=binding.id,
                    queued=False,
                    status="failed",
                )

            finished_dt = self._now()
            finished_at = finished_dt.isoformat()
            next_scan_at = (
                finished_dt + timedelta(minutes=interval_minutes)
            ).isoformat()

            if outcome.unchanged:
                self.db.update_external_binding(
                    binding.id,
                    {
                        "sync_cursor": (
                            outcome.ctag
                            if outcome.ctag is not None
                            else binding.sync_cursor
                        ),
                        "last_sync_at": finished_at,
                        "next_scan_at": next_scan_at,
                        "last_error": None,
                    },
                )
                self.db.record_sync_event(
                    binding_id=binding.id,
                    account_id=account.id,
                    event_type=event_type,
                    status="succeeded",
                    started_at=started_at,
                    finished_at=finished_at,
                    items_seen=0,
                    items_upserted=0,
                    items_tombstoned=0,
                    metadata={"unchanged": True, "reason": req.reason},
                )
                return CalendarSyncTriggerResponse(
                    binding_id=binding.id,
                    queued=False,
                    status="succeeded",
                )

            items_upserted = 0
            items_tombstoned = 0
            try:
                for ev in outcome.events:
                    self.db.upsert_provider_item(
                        binding_id=binding.id,
                        source_uid=ev.source_uid,
                        title=ev.title,
                        calendar_id=binding.calendar_id,
                        kind="event",
                        description=ev.description,
                        location=ev.location,
                        start_at=ev.start_at,
                        end_at=ev.end_at,
                        due_at=None,
                        timezone=ev.timezone,
                        all_day=ev.all_day,
                        status=ev.status,
                        metadata=ev.metadata,
                        source_etag=ev.source_etag,
                        source_ctag=outcome.ctag,
                        source_updated_at=ev.source_updated_at,
                        rrule=ev.rrule,
                        rdate=ev.rdate or None,
                        exdate=ev.exdate or None,
                        recurrence_timezone=ev.timezone,
                        timestamp=finished_at,
                        clear_recurrence_when_absent=True,
                    )
                    items_upserted += 1

                if not outcome.partial:
                    items_tombstoned = self.db.tombstone_missing_provider_items(
                        binding.id,
                        outcome.seen_source_uids,
                        window_start=window_start_dt.isoformat(),
                        window_end=window_end_dt.isoformat(),
                        now_iso=finished_at,
                        preserve_source_hrefs=outcome.unchanged_hrefs or None,
                    )

                next_cursor = (
                    outcome.ctag
                    if not outcome.partial and not custom_window
                    else binding.sync_cursor
                )
                self.db.update_external_binding(
                    binding.id,
                    {
                        "sync_cursor": next_cursor,
                        "last_sync_at": finished_at,
                        "next_scan_at": next_scan_at,
                        "last_error": None,
                    },
                )
                event_meta: dict[str, Any] = {
                    "reason": req.reason,
                    "window_start": window_start_dt.isoformat(),
                    "window_end": window_end_dt.isoformat(),
                }
                if outcome.partial:
                    event_meta["partial"] = True
                if outcome.skipped_count:
                    event_meta["skipped_count"] = outcome.skipped_count
                if outcome.warnings:
                    event_meta["warnings"] = list(outcome.warnings)
                if outcome.unchanged_hrefs:
                    event_meta["unchanged_hrefs_count"] = len(outcome.unchanged_hrefs)

                self.db.record_sync_event(
                    binding_id=binding.id,
                    account_id=account.id,
                    event_type=event_type,
                    status="succeeded",
                    started_at=started_at,
                    finished_at=finished_at,
                    items_seen=(
                        len(outcome.events)
                        + outcome.skipped_count
                        + len(outcome.unchanged_hrefs)
                    ),
                    items_upserted=items_upserted,
                    items_tombstoned=items_tombstoned,
                    metadata=event_meta,
                )
            except (CalendarError, sqlite3.Error) as exc:
                err_msg = str(exc)
                try:
                    self.db.update_external_binding(
                        binding.id,
                        {"last_error": err_msg, "next_scan_at": next_scan_at},
                    )
                except (CalendarError, sqlite3.Error):
                    pass
                try:
                    self.db.record_sync_event(
                        binding_id=binding.id,
                        account_id=account.id,
                        event_type=event_type,
                        status="failed",
                        started_at=started_at,
                        finished_at=finished_at,
                        items_seen=(
                            len(outcome.events)
                            + outcome.skipped_count
                            + len(outcome.unchanged_hrefs)
                        ),
                        items_upserted=items_upserted,
                        items_tombstoned=items_tombstoned,
                        error_message=err_msg,
                        metadata={"reason": req.reason, "phase": "apply"},
                    )
                except (CalendarError, sqlite3.Error):
                    pass
                return CalendarSyncTriggerResponse(
                    binding_id=binding.id,
                    queued=False,
                    status="failed",
                )
            return CalendarSyncTriggerResponse(
                binding_id=binding.id,
                queued=False,
                status="succeeded",
            )


__all__ = ["LocalCalDavSyncService"]
