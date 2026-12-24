"""Standalone SQLiteStoreKernel storage for local Calendar parity (PR #3019)."""

from __future__ import annotations

import json
import os
import sqlite3
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from tldw_chatbook.Calendar_Interop.caldav_credentials import CALDAV_SECRET_REF_PATTERN
from tldw_chatbook.Calendar_Interop.constants import (
    CALENDAR_ROLE_COMMENTER,
    CALENDAR_ROLE_EDITOR,
    CALENDAR_ROLE_OWNER,
    CALENDAR_ROLE_VIEWER,
    CALENDAR_SOURCE_OWNER_LINKED_PROJECTION,
    CALENDAR_SOURCE_OWNER_PROVIDER,
    CALENDAR_SOURCE_OWNER_TLDW,
    LOCAL_OWNER_USER_ID,
    LOCAL_TENANT_ID,
)
from tldw_chatbook.Calendar_Interop.errors import (
    CalendarItemNotFound,
    CalendarNotFound,
    CalendarValidationError,
)
from tldw_chatbook.DB import declare_store
from tldw_chatbook.DB.store_kernel import SQLiteStoreKernel
from tldw_chatbook.runtime_policy.server_credentials import RECOVERY_SETUP_REQUIRED
from tldw_chatbook.Utils.private_paths import lexical_path
from tldw_chatbook.Utils.timestamps import utc_now_iso

SCHEMA_VERSION = 2

_VALID_ITEM_KINDS = frozenset({"event", "todo"})
_VALID_SOURCE_OWNERS = frozenset(
    {
        CALENDAR_SOURCE_OWNER_TLDW,
        CALENDAR_SOURCE_OWNER_PROVIDER,
        CALENDAR_SOURCE_OWNER_LINKED_PROJECTION,
    }
)
_VALID_PRINCIPAL_TYPES = frozenset({"user", "org_role"})
_VALID_ROLES = frozenset(
    {
        CALENDAR_ROLE_OWNER,
        CALENDAR_ROLE_EDITOR,
        CALENDAR_ROLE_COMMENTER,
        CALENDAR_ROLE_VIEWER,
    }
)
_VALID_EXTERNAL_ACCOUNT_STATUSES = frozenset(
    {"active", "verified", "error", "revoked", "reauth_required"}
)
_VALID_SYNC_EVENT_TYPES = frozenset(
    {"manual_sync", "auto_sync_on_open", "verify", "discover", "revoke"}
)
_VALID_SYNC_EVENT_STATUSES = frozenset({"succeeded", "failed", "skipped"})
_QUERY_PARAM_CHUNK_SIZE = 500
_RECURRENCE_CHECK_SLICE_DAYS = 360

_UPDATABLE_EXTERNAL_ACCOUNT_FIELDS = {
    "provider": "provider",
    "display_name": "display_name",
    "server_url": "server_url",
    "username": "username",
    "secret_ref": "secret_ref",
    "status": "status",
    "revoked_at": "revoked_at",
    "deleted_at": "deleted_at",
}

_UPDATABLE_EXTERNAL_BINDING_FIELDS = {
    "remote_display_name": "remote_display_name",
    "sync_enabled": "sync_enabled",
    "sync_interval_minutes": "sync_interval_minutes",
    "lookback_days": "lookback_days",
    "lookahead_days": "lookahead_days",
    "sync_cursor": "sync_cursor",
    "last_sync_at": "last_sync_at",
    "next_scan_at": "next_scan_at",
    "last_error": "last_error",
    "disabled_at": "disabled_at",
    "deleted_at": "deleted_at",
}

_UPDATABLE_ITEM_SCALAR_FIELDS = {
    "calendar_id": "calendar_id",
    "kind": "kind",
    "title": "title",
    "description": "description",
    "location": "location",
    "start_at": "start_at",
    "end_at": "end_at",
    "due_at": "due_at",
    "timezone": "timezone",
    "all_day": "all_day",
    "status": "status",
    "source_owner": "source_owner",
    "provider_owned": "provider_owned",
    "external_binding_id": "external_binding_id",
    "source_uid": "source_uid",
    "source_etag": "source_etag",
    "source_ctag": "source_ctag",
    "source_updated_at": "source_updated_at",
    "copied_from_item_id": "copied_from_item_id",
    "linked_projection_type": "linked_projection_type",
    "linked_projection_id": "linked_projection_id",
    "deleted_at": "deleted_at",
    "remote_deleted_at": "remote_deleted_at",
}

_DDL_STATEMENTS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS local_calendar_schema_meta (
        key TEXT PRIMARY KEY,
        value TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS calendars (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        tenant_id TEXT NOT NULL DEFAULT 'local',
        owner_user_id INTEGER NOT NULL DEFAULT 1,
        org_id INTEGER,
        name TEXT NOT NULL,
        description TEXT,
        color TEXT,
        timezone TEXT NOT NULL DEFAULT 'UTC',
        visibility TEXT NOT NULL DEFAULT 'private',
        default_reminder_policy_json TEXT,
        rbac_policy_ref TEXT,
        archived_at TEXT,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS calendar_memberships (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        calendar_id INTEGER NOT NULL REFERENCES calendars(id) ON DELETE CASCADE,
        principal_type TEXT NOT NULL,
        principal_id TEXT NOT NULL,
        role TEXT NOT NULL,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        UNIQUE(calendar_id, principal_type, principal_id)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS calendar_items (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        calendar_id INTEGER NOT NULL REFERENCES calendars(id) ON DELETE CASCADE,
        kind TEXT NOT NULL CHECK (kind IN ('event', 'todo')),
        source_owner TEXT NOT NULL DEFAULT 'tldw',
        provider_owned INTEGER NOT NULL DEFAULT 0,
        title TEXT NOT NULL,
        description TEXT,
        location TEXT,
        start_at TEXT,
        end_at TEXT,
        due_at TEXT,
        timezone TEXT,
        all_day INTEGER NOT NULL DEFAULT 0,
        status TEXT NOT NULL DEFAULT 'confirmed',
        local_tags_json TEXT NOT NULL DEFAULT '[]',
        metadata_json TEXT NOT NULL DEFAULT '{}',
        external_binding_id INTEGER,
        source_uid TEXT,
        source_etag TEXT,
        source_ctag TEXT,
        source_updated_at TEXT,
        copied_from_item_id INTEGER REFERENCES calendar_items(id) ON DELETE SET NULL,
        linked_projection_type TEXT,
        linked_projection_id TEXT,
        deleted_at TEXT,
        remote_deleted_at TEXT,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS calendar_recurrences (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        calendar_item_id INTEGER NOT NULL UNIQUE REFERENCES calendar_items(id) ON DELETE CASCADE,
        rrule TEXT,
        rdate_json TEXT,
        exdate_json TEXT,
        timezone TEXT,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS calendar_annotations (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        calendar_item_id INTEGER NOT NULL REFERENCES calendar_items(id) ON DELETE CASCADE,
        author_user_id INTEGER NOT NULL,
        body TEXT NOT NULL,
        tags_json TEXT NOT NULL DEFAULT '[]',
        deleted_at TEXT,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS calendar_links (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        calendar_item_id INTEGER NOT NULL REFERENCES calendar_items(id) ON DELETE CASCADE,
        target_type TEXT NOT NULL,
        target_id TEXT NOT NULL,
        label TEXT,
        url TEXT,
        metadata_json TEXT NOT NULL DEFAULT '{}',
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_calendars_owner_active
        ON calendars(tenant_id, owner_user_id, archived_at, id)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_calendar_memberships_calendar
        ON calendar_memberships(calendar_id, id)
    """,
    """
    CREATE UNIQUE INDEX IF NOT EXISTS ux_calendar_items_external_source
        ON calendar_items(external_binding_id, source_uid)
        WHERE external_binding_id IS NOT NULL AND source_uid IS NOT NULL
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_calendar_items_calendar_window
        ON calendar_items(calendar_id, deleted_at, remote_deleted_at, start_at, due_at)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_calendar_items_copied_from
        ON calendar_items(copied_from_item_id)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_calendar_annotations_item
        ON calendar_annotations(calendar_item_id, deleted_at, id)
    """,
    """
    CREATE UNIQUE INDEX IF NOT EXISTS ux_calendar_annotations_tag_overlay
        ON calendar_annotations(calendar_item_id, author_user_id)
        WHERE body = '' AND deleted_at IS NULL
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_calendar_links_item
        ON calendar_links(calendar_item_id, id)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_calendar_links_target
        ON calendar_links(target_type, target_id)
    """,
    """
    CREATE TABLE IF NOT EXISTS external_calendar_accounts (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        tenant_id TEXT NOT NULL DEFAULT 'local',
        user_id INTEGER NOT NULL DEFAULT 1,
        provider TEXT NOT NULL,
        display_name TEXT NOT NULL,
        server_url TEXT NOT NULL,
        username TEXT,
        secret_ref TEXT,
        account_metadata_json TEXT NOT NULL DEFAULT '{}',
        status TEXT NOT NULL DEFAULT 'active',
        revoked_at TEXT,
        deleted_at TEXT,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS external_calendar_bindings (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        account_id INTEGER NOT NULL REFERENCES external_calendar_accounts(id) ON DELETE CASCADE,
        calendar_id INTEGER NOT NULL REFERENCES calendars(id) ON DELETE CASCADE,
        remote_calendar_id TEXT NOT NULL,
        remote_display_name TEXT,
        sync_enabled INTEGER NOT NULL DEFAULT 1,
        sync_interval_minutes INTEGER,
        lookback_days INTEGER NOT NULL DEFAULT 90,
        lookahead_days INTEGER NOT NULL DEFAULT 365,
        provider_capabilities_json TEXT,
        sync_cursor TEXT,
        last_sync_at TEXT,
        next_scan_at TEXT,
        last_error TEXT,
        disabled_at TEXT,
        deleted_at TEXT,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS calendar_sync_events (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        binding_id INTEGER REFERENCES external_calendar_bindings(id) ON DELETE CASCADE,
        account_id INTEGER REFERENCES external_calendar_accounts(id) ON DELETE CASCADE,
        event_type TEXT NOT NULL,
        status TEXT NOT NULL,
        started_at TEXT,
        finished_at TEXT,
        items_seen INTEGER NOT NULL DEFAULT 0,
        items_upserted INTEGER NOT NULL DEFAULT 0,
        items_tombstoned INTEGER NOT NULL DEFAULT 0,
        error_message TEXT,
        metadata_json TEXT,
        created_at TEXT NOT NULL
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_external_calendar_accounts_owner
        ON external_calendar_accounts(tenant_id, user_id, deleted_at, id)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_external_calendar_bindings_account
        ON external_calendar_bindings(account_id, deleted_at, id)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_external_calendar_bindings_calendar
        ON external_calendar_bindings(calendar_id, deleted_at, id)
    """,
    """
    CREATE UNIQUE INDEX IF NOT EXISTS ux_external_calendar_bindings_active
        ON external_calendar_bindings(account_id, calendar_id, remote_calendar_id)
        WHERE deleted_at IS NULL
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_calendar_sync_events_binding
        ON calendar_sync_events(binding_id, id DESC)
    """,
)


@dataclass(frozen=True, slots=True)
class CalendarRow:
    """Typed row representation for ``calendars``."""

    id: int
    tenant_id: str
    owner_user_id: int
    org_id: int | None
    name: str
    description: str | None
    color: str | None
    timezone: str
    visibility: str
    default_reminder_policy: dict[str, Any] | None
    rbac_policy_ref: str | None
    archived_at: str | None
    created_at: str
    updated_at: str


@dataclass(frozen=True, slots=True)
class CalendarMembershipRow:
    """Typed row representation for ``calendar_memberships``."""

    id: int
    calendar_id: int
    principal_type: str
    principal_id: str
    role: str
    created_at: str
    updated_at: str


@dataclass(frozen=True, slots=True)
class CalendarItemRow:
    """Typed row representation for ``calendar_items``."""

    id: int
    calendar_id: int
    kind: str
    source_owner: str
    provider_owned: bool
    title: str
    description: str | None
    location: str | None
    start_at: str | None
    end_at: str | None
    due_at: str | None
    timezone: str | None
    all_day: bool
    status: str
    local_tags: list[str]
    metadata: dict[str, Any]
    external_binding_id: int | None
    source_uid: str | None
    source_etag: str | None
    source_ctag: str | None
    source_updated_at: str | None
    copied_from_item_id: int | None
    linked_projection_type: str | None
    linked_projection_id: str | None
    deleted_at: str | None
    remote_deleted_at: str | None
    created_at: str
    updated_at: str


@dataclass(frozen=True, slots=True)
class CalendarRecurrenceRow:
    """Typed row representation for ``calendar_recurrences``."""

    id: int
    calendar_item_id: int
    rrule: str | None
    rdate: list[str] | None
    exdate: list[str] | None
    timezone: str | None
    created_at: str
    updated_at: str


@dataclass(frozen=True, slots=True)
class CalendarAnnotationRow:
    """Typed row representation for ``calendar_annotations``."""

    id: int
    calendar_item_id: int
    author_user_id: int
    body: str
    tags: list[str]
    deleted_at: str | None
    created_at: str
    updated_at: str


@dataclass(frozen=True, slots=True)
class CalendarLinkRow:
    """Typed row representation for ``calendar_links``."""

    id: int
    calendar_item_id: int
    target_type: str
    target_id: str
    label: str | None
    url: str | None
    metadata: dict[str, Any]
    created_at: str
    updated_at: str


@dataclass(frozen=True, slots=True)
class ExternalCalendarAccountRow:
    """Typed row representation for ``external_calendar_accounts``."""

    id: int
    tenant_id: str
    user_id: int
    provider: str
    display_name: str
    server_url: str
    username: str | None
    secret_ref: str | None
    account_metadata: dict[str, Any]
    status: str
    revoked_at: str | None
    deleted_at: str | None
    created_at: str
    updated_at: str


@dataclass(frozen=True, slots=True)
class ExternalCalendarBindingRow:
    """Typed row representation for ``external_calendar_bindings``."""

    id: int
    account_id: int
    calendar_id: int
    remote_calendar_id: str
    remote_display_name: str | None
    sync_enabled: bool
    sync_interval_minutes: int | None
    lookback_days: int
    lookahead_days: int
    provider_capabilities: dict[str, Any] | None
    sync_cursor: str | None
    last_sync_at: str | None
    next_scan_at: str | None
    last_error: str | None
    disabled_at: str | None
    deleted_at: str | None
    created_at: str
    updated_at: str


@dataclass(frozen=True, slots=True)
class CalendarSyncEventRow:
    """Typed row representation for ``calendar_sync_events``."""

    id: int
    binding_id: int | None
    account_id: int | None
    event_type: str
    status: str
    started_at: str | None
    finished_at: str | None
    items_seen: int
    items_upserted: int
    items_tombstoned: int
    error_message: str | None
    metadata: dict[str, Any] | None
    created_at: str


def _validate_non_empty_str(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise CalendarValidationError(f"{label} cannot be empty")
    return value.strip()


def _validate_secret_ref(secret_ref: Any) -> str | None:
    if secret_ref is None:
        return None
    if not isinstance(secret_ref, str):
        raise CalendarValidationError("Invalid external account secret_ref")
    if secret_ref == RECOVERY_SETUP_REQUIRED or CALDAV_SECRET_REF_PATTERN.fullmatch(
        secret_ref
    ):
        return secret_ref
    raise CalendarValidationError("Invalid external account secret_ref")


def _validate_timezone_name(tz_name: str) -> str:
    try:
        ZoneInfo(tz_name)
    except ZoneInfoNotFoundError as exc:
        raise CalendarValidationError(f"Unsupported calendar timezone: {tz_name}") from exc
    return tz_name


def _normalize_tags(tags: Iterable[str] | None) -> list[str]:
    if not tags:
        return []
    seen: set[str] = set()
    normalized: list[str] = []
    for raw in tags:
        tag = str(raw).strip()
        if tag and tag not in seen:
            seen.add(tag)
            normalized.append(tag)
    return normalized


def _dumps_json(value: Any) -> str:
    return json.dumps(value, separators=(",", ":"), ensure_ascii=True)


def _loads_optional_dict(raw: str | None) -> dict[str, Any] | None:
    if not raw:
        return None
    loaded = json.loads(raw)
    return dict(loaded) if isinstance(loaded, dict) else None


def _loads_dict(raw: str | None) -> dict[str, Any]:
    if not raw:
        return {}
    loaded = json.loads(raw)
    return dict(loaded) if isinstance(loaded, dict) else {}


def _loads_optional_str_list(raw: str | None) -> list[str] | None:
    if raw is None:
        return None
    loaded = json.loads(raw)
    return [str(entry) for entry in loaded] if isinstance(loaded, list) else None


def _loads_str_list(raw: str | None) -> list[str]:
    if not raw:
        return []
    loaded = json.loads(raw)
    return [str(entry) for entry in loaded] if isinstance(loaded, list) else []


def _parse_temporal_bound(value: str) -> tuple[datetime, bool]:
    """Parse an ISO date or datetime string into a UTC datetime and awareness flag."""
    text = value.strip()
    if not text:
        raise CalendarValidationError("Empty calendar temporal value")
    try:
        if "T" in text or "t" in text or " " in text:
            parsed = datetime.fromisoformat(text)
            if parsed.tzinfo is None:
                return parsed.replace(tzinfo=timezone.utc), False
            return parsed.astimezone(timezone.utc), True
        parsed_date = date.fromisoformat(text)
    except ValueError as exc:
        raise CalendarValidationError(f"Invalid ISO date or timestamp: {value}") from exc
    return datetime.combine(parsed_date, time.min, tzinfo=timezone.utc), False


def _row_to_calendar(row: sqlite3.Row) -> CalendarRow:
    return CalendarRow(
        id=int(row["id"]),
        tenant_id=str(row["tenant_id"]),
        owner_user_id=int(row["owner_user_id"]),
        org_id=int(row["org_id"]) if row["org_id"] is not None else None,
        name=str(row["name"]),
        description=row["description"],
        color=row["color"],
        timezone=str(row["timezone"]),
        visibility=str(row["visibility"]),
        default_reminder_policy=_loads_optional_dict(row["default_reminder_policy_json"]),
        rbac_policy_ref=row["rbac_policy_ref"],
        archived_at=row["archived_at"],
        created_at=str(row["created_at"]),
        updated_at=str(row["updated_at"]),
    )


def _row_to_membership(row: sqlite3.Row) -> CalendarMembershipRow:
    return CalendarMembershipRow(
        id=int(row["id"]),
        calendar_id=int(row["calendar_id"]),
        principal_type=str(row["principal_type"]),
        principal_id=str(row["principal_id"]),
        role=str(row["role"]),
        created_at=str(row["created_at"]),
        updated_at=str(row["updated_at"]),
    )


def _row_to_item(row: sqlite3.Row) -> CalendarItemRow:
    return CalendarItemRow(
        id=int(row["id"]),
        calendar_id=int(row["calendar_id"]),
        kind=str(row["kind"]),
        source_owner=str(row["source_owner"]),
        provider_owned=bool(row["provider_owned"]),
        title=str(row["title"]),
        description=row["description"],
        location=row["location"],
        start_at=row["start_at"],
        end_at=row["end_at"],
        due_at=row["due_at"],
        timezone=row["timezone"],
        all_day=bool(row["all_day"]),
        status=str(row["status"]),
        local_tags=_loads_str_list(row["local_tags_json"]),
        metadata=_loads_dict(row["metadata_json"]),
        external_binding_id=(
            int(row["external_binding_id"])
            if row["external_binding_id"] is not None
            else None
        ),
        source_uid=row["source_uid"],
        source_etag=row["source_etag"],
        source_ctag=row["source_ctag"],
        source_updated_at=row["source_updated_at"],
        copied_from_item_id=(
            int(row["copied_from_item_id"])
            if row["copied_from_item_id"] is not None
            else None
        ),
        linked_projection_type=row["linked_projection_type"],
        linked_projection_id=row["linked_projection_id"],
        deleted_at=row["deleted_at"],
        remote_deleted_at=row["remote_deleted_at"],
        created_at=str(row["created_at"]),
        updated_at=str(row["updated_at"]),
    )


def _row_to_recurrence(row: sqlite3.Row) -> CalendarRecurrenceRow:
    return CalendarRecurrenceRow(
        id=int(row["id"]),
        calendar_item_id=int(row["calendar_item_id"]),
        rrule=row["rrule"],
        rdate=_loads_optional_str_list(row["rdate_json"]),
        exdate=_loads_optional_str_list(row["exdate_json"]),
        timezone=row["timezone"],
        created_at=str(row["created_at"]),
        updated_at=str(row["updated_at"]),
    )


def _row_to_annotation(row: sqlite3.Row) -> CalendarAnnotationRow:
    return CalendarAnnotationRow(
        id=int(row["id"]),
        calendar_item_id=int(row["calendar_item_id"]),
        author_user_id=int(row["author_user_id"]),
        body=str(row["body"]),
        tags=_loads_str_list(row["tags_json"]),
        deleted_at=row["deleted_at"],
        created_at=str(row["created_at"]),
        updated_at=str(row["updated_at"]),
    )


def _row_to_link(row: sqlite3.Row) -> CalendarLinkRow:
    return CalendarLinkRow(
        id=int(row["id"]),
        calendar_item_id=int(row["calendar_item_id"]),
        target_type=str(row["target_type"]),
        target_id=str(row["target_id"]),
        label=row["label"],
        url=row["url"],
        metadata=_loads_dict(row["metadata_json"]),
        created_at=str(row["created_at"]),
        updated_at=str(row["updated_at"]),
    )


def _row_to_external_account(row: sqlite3.Row) -> ExternalCalendarAccountRow:
    return ExternalCalendarAccountRow(
        id=int(row["id"]),
        tenant_id=str(row["tenant_id"]),
        user_id=int(row["user_id"]),
        provider=str(row["provider"]),
        display_name=str(row["display_name"]),
        server_url=str(row["server_url"]),
        username=row["username"],
        secret_ref=row["secret_ref"],
        account_metadata=_loads_dict(row["account_metadata_json"]),
        status=str(row["status"]),
        revoked_at=row["revoked_at"],
        deleted_at=row["deleted_at"],
        created_at=str(row["created_at"]),
        updated_at=str(row["updated_at"]),
    )


def _row_to_external_binding(row: sqlite3.Row) -> ExternalCalendarBindingRow:
    return ExternalCalendarBindingRow(
        id=int(row["id"]),
        account_id=int(row["account_id"]),
        calendar_id=int(row["calendar_id"]),
        remote_calendar_id=str(row["remote_calendar_id"]),
        remote_display_name=row["remote_display_name"],
        sync_enabled=bool(row["sync_enabled"]),
        sync_interval_minutes=(
            int(row["sync_interval_minutes"])
            if row["sync_interval_minutes"] is not None
            else None
        ),
        lookback_days=int(row["lookback_days"]),
        lookahead_days=int(row["lookahead_days"]),
        provider_capabilities=_loads_optional_dict(row["provider_capabilities_json"]),
        sync_cursor=row["sync_cursor"],
        last_sync_at=row["last_sync_at"],
        next_scan_at=row["next_scan_at"],
        last_error=row["last_error"],
        disabled_at=row["disabled_at"],
        deleted_at=row["deleted_at"],
        created_at=str(row["created_at"]),
        updated_at=str(row["updated_at"]),
    )


def _row_to_sync_event(row: sqlite3.Row) -> CalendarSyncEventRow:
    return CalendarSyncEventRow(
        id=int(row["id"]),
        binding_id=int(row["binding_id"]) if row["binding_id"] is not None else None,
        account_id=int(row["account_id"]) if row["account_id"] is not None else None,
        event_type=str(row["event_type"]),
        status=str(row["status"]),
        started_at=row["started_at"],
        finished_at=row["finished_at"],
        items_seen=int(row["items_seen"]),
        items_upserted=int(row["items_upserted"]),
        items_tombstoned=int(row["items_tombstoned"]),
        error_message=row["error_message"],
        metadata=_loads_optional_dict(row["metadata_json"]),
        created_at=str(row["created_at"]),
    )


def _chunked(values: Sequence[int], size: int = _QUERY_PARAM_CHUNK_SIZE) -> Iterable[Sequence[int]]:
    for idx in range(0, len(values), size):
        yield values[idx : idx + size]


@declare_store("calendar.local", closer="close")
class LocalCalendarDB(SQLiteStoreKernel):
    """Local Calendar SQLite store built directly on ``SQLiteStoreKernel``."""

    _kernel_sqlite_owner = "calendar.local"

    def __init__(self, db_path: str | Path) -> None:
        raw_path = os.fspath(db_path)
        self.is_memory_db = raw_path == ":memory:"
        self.db_path = Path(":memory:") if self.is_memory_db else lexical_path(db_path)
        self.db_path_str = ":memory:" if self.is_memory_db else str(self.db_path)
        self._init_store_kernel()
        self._join_connection_registry(self.db_path_str)
        try:
            with self.transaction() as conn:
                self._initialize_schema(conn)
        except BaseException:
            self.close()
            raise

    def _configure_connection(
        self, conn: sqlite3.Connection, *, operation_deadline: float | None = None
    ) -> sqlite3.Connection:
        del operation_deadline
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        if not self.is_memory_db:
            conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("PRAGMA synchronous = NORMAL")
        conn.isolation_level = None
        return conn

    def _initialize_schema(self, conn: sqlite3.Connection) -> None:
        # Fail closed before running any DDL if an existing DB has a newer or
        # corrupted schema_version so the file is never silently mutated.
        meta_exists = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'local_calendar_schema_meta'"
        ).fetchone()
        if meta_exists is not None:
            row = conn.execute(
                "SELECT value FROM local_calendar_schema_meta WHERE key = 'schema_version'"
            ).fetchone()
            if row is not None:
                try:
                    current_version = int(row["value"])
                except (TypeError, ValueError) as exc:
                    raise CalendarValidationError(
                        f"Invalid local calendar schema_version: {row['value']!r}"
                    ) from exc
                if current_version < 1 or current_version > SCHEMA_VERSION:
                    raise CalendarValidationError(
                        f"Unsupported local calendar schema_version {current_version}; "
                        f"supported versions are 1..{SCHEMA_VERSION}"
                    )
        for statement in _DDL_STATEMENTS:
            conn.execute(statement)
        conn.execute(
            """
            INSERT INTO local_calendar_schema_meta(key, value)
            VALUES ('schema_version', ?)
            ON CONFLICT(key) DO UPDATE SET value = excluded.value
            """,
            (str(SCHEMA_VERSION),),
        )

    def _require_calendar(self, conn: sqlite3.Connection, calendar_id: int) -> sqlite3.Row:
        row = conn.execute(
            "SELECT * FROM calendars WHERE id = ?",
            (int(calendar_id),),
        ).fetchone()
        if row is None:
            raise CalendarNotFound(f"Calendar {calendar_id} not found")
        return row

    def _require_item(
        self,
        conn: sqlite3.Connection,
        item_id: int,
        *,
        include_deleted: bool = False,
    ) -> sqlite3.Row:
        if include_deleted:
            row = conn.execute(
                "SELECT * FROM calendar_items WHERE id = ?",
                (int(item_id),),
            ).fetchone()
        else:
            row = conn.execute(
                "SELECT * FROM calendar_items WHERE id = ? AND deleted_at IS NULL",
                (int(item_id),),
            ).fetchone()
        if row is None:
            raise CalendarItemNotFound(f"Calendar item {item_id} not found")
        return row

    # ------------------------------------------------------------------
    # Calendars & memberships
    # ------------------------------------------------------------------

    def create_calendar(
        self,
        name: str,
        *,
        description: str | None = None,
        color: str | None = None,
        timezone: str = "UTC",
        org_id: int | None = None,
        visibility: str = "private",
        default_reminder_policy: dict[str, Any] | None = None,
        rbac_policy_ref: str | None = None,
        tenant_id: str = LOCAL_TENANT_ID,
        owner_user_id: int = LOCAL_OWNER_USER_ID,
        archived_at: str | None = None,
    ) -> CalendarRow:
        clean_name = name.strip()
        if not clean_name:
            raise CalendarValidationError("Calendar name cannot be empty")
        _validate_timezone_name(timezone)
        now = utc_now_iso()
        policy_json = (
            _dumps_json(default_reminder_policy)
            if default_reminder_policy is not None
            else None
        )
        with self.transaction() as conn:
            cursor = conn.execute(
                """
                INSERT INTO calendars (
                    tenant_id, owner_user_id, org_id, name, description, color,
                    timezone, visibility, default_reminder_policy_json,
                    rbac_policy_ref, archived_at, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    tenant_id,
                    int(owner_user_id),
                    int(org_id) if org_id is not None else None,
                    clean_name,
                    description,
                    color,
                    timezone,
                    visibility,
                    policy_json,
                    rbac_policy_ref,
                    archived_at,
                    now,
                    now,
                ),
            )
            row = self._require_calendar(conn, int(cursor.lastrowid))
        return _row_to_calendar(row)

    def get_calendar_in_tx(
        self, conn: sqlite3.Connection, calendar_id: int
    ) -> CalendarRow:
        return _row_to_calendar(self._require_calendar(conn, calendar_id))

    def get_calendar(self, calendar_id: int) -> CalendarRow:
        with self.connection() as conn:
            return self.get_calendar_in_tx(conn, calendar_id)

    def list_calendars(self, include_archived: bool = False) -> list[CalendarRow]:
        with self.connection() as conn:
            if include_archived:
                rows = conn.execute("SELECT * FROM calendars ORDER BY id ASC").fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM calendars WHERE archived_at IS NULL ORDER BY id ASC"
                ).fetchall()
        return [_row_to_calendar(row) for row in rows]

    def upsert_membership(
        self,
        calendar_id: int,
        principal_type: str,
        principal_id: str,
        role: str,
    ) -> CalendarMembershipRow:
        if principal_type not in _VALID_PRINCIPAL_TYPES:
            raise CalendarValidationError(f"Invalid principal_type: {principal_type}")
        clean_principal_id = principal_id.strip()
        if not clean_principal_id:
            raise CalendarValidationError("principal_id cannot be empty")
        if role not in _VALID_ROLES:
            raise CalendarValidationError(f"Invalid membership role: {role}")
        now = utc_now_iso()
        with self.transaction() as conn:
            self._require_calendar(conn, calendar_id)
            conn.execute(
                """
                INSERT INTO calendar_memberships (
                    calendar_id, principal_type, principal_id, role, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(calendar_id, principal_type, principal_id) DO UPDATE SET
                    role = excluded.role,
                    updated_at = excluded.updated_at
                """,
                (
                    int(calendar_id),
                    principal_type,
                    clean_principal_id,
                    role,
                    now,
                    now,
                ),
            )
            row = conn.execute(
                """
                SELECT * FROM calendar_memberships
                WHERE calendar_id = ? AND principal_type = ? AND principal_id = ?
                """,
                (int(calendar_id), principal_type, clean_principal_id),
            ).fetchone()
        return _row_to_membership(row)

    def list_memberships(self, calendar_id: int) -> list[CalendarMembershipRow]:
        with self.connection() as conn:
            self._require_calendar(conn, calendar_id)
            rows = conn.execute(
                "SELECT * FROM calendar_memberships WHERE calendar_id = ? ORDER BY id ASC",
                (int(calendar_id),),
            ).fetchall()
        return [_row_to_membership(row) for row in rows]

    def delete_membership(
        self, calendar_id: int, principal_type: str, principal_id: str
    ) -> int:
        with self.transaction() as conn:
            self._require_calendar(conn, calendar_id)
            cursor = conn.execute(
                """
                DELETE FROM calendar_memberships
                WHERE calendar_id = ? AND principal_type = ? AND principal_id = ?
                """,
                (int(calendar_id), principal_type, principal_id),
            )
            return int(cursor.rowcount)

    # ------------------------------------------------------------------
    # Calendar items & window queries
    # ------------------------------------------------------------------

    def create_item_in_tx(
        self,
        conn: sqlite3.Connection,
        *,
        calendar_id: int,
        kind: str,
        title: str,
        description: str | None = None,
        location: str | None = None,
        start_at: str | None = None,
        end_at: str | None = None,
        due_at: str | None = None,
        timezone: str | None = None,
        all_day: bool = False,
        status: str = "confirmed",
        local_tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        source_owner: str = CALENDAR_SOURCE_OWNER_TLDW,
        provider_owned: bool = False,
        external_binding_id: int | None = None,
        source_uid: str | None = None,
        source_etag: str | None = None,
        source_ctag: str | None = None,
        source_updated_at: str | None = None,
        copied_from_item_id: int | None = None,
        linked_projection_type: str | None = None,
        linked_projection_id: str | None = None,
        remote_deleted_at: str | None = None,
        recurrence: Mapping[str, Any] | None = None,
        timestamp: str | None = None,
    ) -> CalendarItemRow:
        if kind not in _VALID_ITEM_KINDS:
            raise CalendarValidationError(f"Unsupported calendar item kind: {kind}")
        if source_owner not in _VALID_SOURCE_OWNERS:
            raise CalendarValidationError(f"Unsupported source_owner: {source_owner}")
        clean_title = title.strip()
        if not clean_title:
            raise CalendarValidationError("Calendar item title cannot be empty")
        if timezone:
            _validate_timezone_name(timezone)
        if recurrence is not None and recurrence.get("timezone"):
            _validate_timezone_name(str(recurrence["timezone"]))
        now = timestamp or utc_now_iso()
        tags_json = _dumps_json(_normalize_tags(local_tags))
        meta_json = _dumps_json(dict(metadata) if metadata else {})
        self._require_calendar(conn, calendar_id)
        cursor = conn.execute(
            """
            INSERT INTO calendar_items (
                calendar_id, kind, source_owner, provider_owned, title,
                description, location, start_at, end_at, due_at, timezone,
                all_day, status, local_tags_json, metadata_json,
                external_binding_id, source_uid, source_etag, source_ctag,
                source_updated_at, copied_from_item_id, linked_projection_type,
                linked_projection_id, deleted_at, remote_deleted_at,
                created_at, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?, ?, ?)
            """,
            (
                int(calendar_id),
                kind,
                source_owner,
                int(bool(provider_owned)),
                clean_title,
                description,
                location,
                start_at,
                end_at,
                due_at,
                timezone,
                int(bool(all_day)),
                status,
                tags_json,
                meta_json,
                int(external_binding_id) if external_binding_id is not None else None,
                source_uid,
                source_etag,
                source_ctag,
                source_updated_at,
                int(copied_from_item_id) if copied_from_item_id is not None else None,
                linked_projection_type,
                linked_projection_id,
                remote_deleted_at,
                now,
                now,
            ),
        )
        assert cursor.lastrowid is not None
        item_id = int(cursor.lastrowid)
        if recurrence is not None:
            self._upsert_recurrence_in_tx(
                conn,
                item_id,
                rrule=recurrence.get("rrule"),
                rdate=recurrence.get("rdate"),
                exdate=recurrence.get("exdate"),
                timezone=recurrence.get("timezone"),
                timestamp=now,
            )
        row = self._require_item(conn, item_id)
        return _row_to_item(row)

    def create_item(
        self,
        *,
        calendar_id: int,
        kind: str,
        title: str,
        description: str | None = None,
        location: str | None = None,
        start_at: str | None = None,
        end_at: str | None = None,
        due_at: str | None = None,
        timezone: str | None = None,
        all_day: bool = False,
        status: str = "confirmed",
        local_tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        source_owner: str = CALENDAR_SOURCE_OWNER_TLDW,
        provider_owned: bool = False,
        external_binding_id: int | None = None,
        source_uid: str | None = None,
        source_etag: str | None = None,
        source_ctag: str | None = None,
        source_updated_at: str | None = None,
        copied_from_item_id: int | None = None,
        linked_projection_type: str | None = None,
        linked_projection_id: str | None = None,
        remote_deleted_at: str | None = None,
        recurrence: Mapping[str, Any] | None = None,
    ) -> CalendarItemRow:
        with self.transaction() as conn:
            return self.create_item_in_tx(
                conn,
                calendar_id=calendar_id,
                kind=kind,
                title=title,
                description=description,
                location=location,
                start_at=start_at,
                end_at=end_at,
                due_at=due_at,
                timezone=timezone,
                all_day=all_day,
                status=status,
                local_tags=local_tags,
                metadata=metadata,
                source_owner=source_owner,
                provider_owned=provider_owned,
                external_binding_id=external_binding_id,
                source_uid=source_uid,
                source_etag=source_etag,
                source_ctag=source_ctag,
                source_updated_at=source_updated_at,
                copied_from_item_id=copied_from_item_id,
                linked_projection_type=linked_projection_type,
                linked_projection_id=linked_projection_id,
                remote_deleted_at=remote_deleted_at,
                recurrence=recurrence,
            )

    def get_item_in_tx(
        self,
        conn: sqlite3.Connection,
        item_id: int,
        *,
        include_deleted: bool = False,
    ) -> CalendarItemRow:
        return _row_to_item(
            self._require_item(conn, item_id, include_deleted=include_deleted)
        )

    def get_item(self, item_id: int, include_deleted: bool = False) -> CalendarItemRow:
        with self.connection() as conn:
            return self.get_item_in_tx(conn, item_id, include_deleted=include_deleted)

    def update_item_in_tx(
        self,
        conn: sqlite3.Connection,
        item_id: int,
        updates: Mapping[str, Any],
        *,
        timestamp: str | None = None,
    ) -> CalendarItemRow:
        if not isinstance(updates, Mapping):
            raise CalendarValidationError("updates must be a mapping")
        for key in updates:
            if key not in _UPDATABLE_ITEM_SCALAR_FIELDS and key not in {"local_tags", "metadata"}:
                raise CalendarValidationError(f"Unsupported calendar item field: {key}")

        current = self._require_item(conn, item_id)
        if not updates:
            return _row_to_item(current)
        if "calendar_id" in updates:
            if updates["calendar_id"] is None:
                raise CalendarValidationError("calendar_id cannot be null")
            self._require_calendar(conn, int(updates["calendar_id"]))
        if "kind" in updates and updates["kind"] not in _VALID_ITEM_KINDS:
            raise CalendarValidationError(f"Unsupported calendar item kind: {updates['kind']}")
        if "source_owner" in updates and updates["source_owner"] not in _VALID_SOURCE_OWNERS:
            raise CalendarValidationError(
                f"Unsupported source_owner: {updates['source_owner']}"
            )
        if "title" in updates:
            raw_title = updates["title"]
            if not isinstance(raw_title, str) or not raw_title.strip():
                raise CalendarValidationError("Calendar item title cannot be empty")
        if "status" in updates:
            raw_status = updates["status"]
            if not isinstance(raw_status, str) or not raw_status.strip():
                raise CalendarValidationError("Calendar item status cannot be empty")
        for bool_field in ("all_day", "provider_owned"):
            if bool_field in updates and updates[bool_field] is None:
                raise CalendarValidationError(f"Calendar item {bool_field} cannot be null")
        if updates.get("timezone"):
            _validate_timezone_name(str(updates["timezone"]))

        assignments: list[str] = []
        params: list[Any] = []
        for key, value in updates.items():
            if key == "local_tags":
                assignments.append("local_tags_json = ?")
                params.append(_dumps_json(_normalize_tags(value)))
            elif key == "metadata":
                assignments.append("metadata_json = ?")
                params.append(_dumps_json(dict(value) if value else {}))
            else:
                col = _UPDATABLE_ITEM_SCALAR_FIELDS[key]
                if key in {"all_day", "provider_owned"}:
                    value = int(bool(value))
                elif key == "title":
                    value = str(value).strip()
                elif key in {"calendar_id", "external_binding_id", "copied_from_item_id"} and value is not None:
                    value = int(value)
                assignments.append(f"{col} = ?")
                params.append(value)

        now = timestamp or utc_now_iso()
        assignments.append("updated_at = ?")
        params.append(now)
        params.append(int(item_id))
        sql = (
            f"UPDATE calendar_items SET {', '.join(assignments)} "  # noqa: S608 - columns from fixed allowlist
            "WHERE id = ? AND deleted_at IS NULL"
        )
        conn.execute(sql, params)
        row = self._require_item(conn, item_id, include_deleted=("deleted_at" in updates))
        return _row_to_item(row)

    def update_item(self, item_id: int, updates: dict[str, Any]) -> CalendarItemRow:
        with self.transaction() as conn:
            return self.update_item_in_tx(conn, item_id, updates)

    def touch_item_updated_at_in_tx(
        self,
        conn: sqlite3.Connection,
        item_id: int,
        *,
        timestamp: str | None = None,
    ) -> CalendarItemRow:
        """Advance ``calendar_items.updated_at`` for recurrence-only master mutations."""
        self._require_item(conn, item_id)
        now = timestamp or utc_now_iso()
        conn.execute(
            "UPDATE calendar_items SET updated_at = ? WHERE id = ? AND deleted_at IS NULL",
            (now, int(item_id)),
        )
        return _row_to_item(self._require_item(conn, item_id))

    def soft_delete_item_in_tx(
        self,
        conn: sqlite3.Connection,
        item_id: int,
        *,
        timestamp: str | None = None,
    ) -> bool:
        now = timestamp or utc_now_iso()
        cursor = conn.execute(
            """
            UPDATE calendar_items
            SET deleted_at = ?, updated_at = ?
            WHERE id = ? AND deleted_at IS NULL
            """,
            (now, now, int(item_id)),
        )
        return int(cursor.rowcount) > 0

    def soft_delete_item(self, item_id: int) -> bool:
        with self.transaction() as conn:
            return self.soft_delete_item_in_tx(conn, item_id)

    def list_items_in_window(
        self,
        calendar_ids: Sequence[int] | None,
        window_start: str,
        window_end: str,
        include_provider_tombstones: bool = False,
    ) -> list[CalendarItemRow]:
        win_start_utc, _ = _parse_temporal_bound(window_start)
        win_end_utc, _ = _parse_temporal_bound(window_end)
        if win_end_utc < win_start_utc:
            raise CalendarValidationError("window_end must not precede window_start")

        if calendar_ids is not None:
            unique_cals = list(dict.fromkeys(int(cid) for cid in calendar_ids))
            if not unique_cals:
                return []
        else:
            unique_cals = None

        # Conservative ±2 day SQL pre-filter keeps all timezone offsets and
        # civil all-day dates in scope before Python performs exact bounds.
        pad_start_date = (win_start_utc.date() - timedelta(days=2)).isoformat()
        pad_end_date = (win_end_utc.date() + timedelta(days=2)).isoformat()

        tombstone_clause = "" if include_provider_tombstones else "AND ci.remote_deleted_at IS NULL"
        window_clause = """
            AND (
                r.id IS NOT NULL
                OR (
                    substr(COALESCE(ci.start_at, ci.due_at, ''), 1, 10) <= ?
                    AND (
                        substr(COALESCE(ci.end_at, ci.start_at, ci.due_at, ''), 1, 10) >= ?
                        OR (
                            ci.end_at IS NULL
                            AND ci.due_at IS NOT NULL
                            AND substr(ci.due_at, 1, 10) >= ?
                        )
                    )
                )
            )
        """

        rows: list[sqlite3.Row] = []
        with self.connection() as conn:
            if unique_cals is None:
                rows = conn.execute(
                    f"""
                    SELECT ci.*, (r.id IS NOT NULL) AS has_recurrence
                    FROM calendar_items ci
                    LEFT JOIN calendar_recurrences r ON r.calendar_item_id = ci.id
                    WHERE ci.deleted_at IS NULL
                      {tombstone_clause}
                      {window_clause}
                    ORDER BY COALESCE(ci.start_at, ci.due_at, '') ASC, ci.id ASC
                    """,
                    (pad_end_date, pad_start_date, pad_start_date),
                ).fetchall()
            else:
                for chunk in _chunked(unique_cals):
                    placeholders = ", ".join("?" for _ in chunk)
                    chunk_rows = conn.execute(
                        f"""
                        SELECT ci.*, (r.id IS NOT NULL) AS has_recurrence
                        FROM calendar_items ci
                        LEFT JOIN calendar_recurrences r ON r.calendar_item_id = ci.id
                        WHERE ci.deleted_at IS NULL
                          {tombstone_clause}
                          AND ci.calendar_id IN ({placeholders})
                          {window_clause}
                        ORDER BY COALESCE(ci.start_at, ci.due_at, '') ASC, ci.id ASC
                        """,
                        (*chunk, pad_end_date, pad_start_date, pad_start_date),
                    ).fetchall()
                    rows.extend(chunk_rows)
                if len(unique_cals) > _QUERY_PARAM_CHUNK_SIZE:
                    rows.sort(
                        key=lambda r: (
                            str(r["start_at"] or r["due_at"] or ""),
                            int(r["id"]),
                        )
                    )

        results: list[CalendarItemRow] = []
        for row in rows:
            has_recurrence = bool(row["has_recurrence"])
            item = _row_to_item(row)
            if self._item_matches_window_candidate(
                item,
                has_recurrence=has_recurrence,
                win_start_utc=win_start_utc,
                win_end_utc=win_end_utc,
            ):
                results.append(item)
        return results

    @staticmethod
    def _item_matches_window_candidate(
        item: CalendarItemRow,
        *,
        has_recurrence: bool,
        win_start_utc: datetime,
        win_end_utc: datetime,
    ) -> bool:
        anchor = item.start_at or item.due_at
        if has_recurrence:
            if not anchor:
                return True
            start_dt, aware = _parse_temporal_bound(anchor)
            limit = win_end_utc if aware else win_end_utc + timedelta(days=1)
            return start_dt <= limit

        if not anchor:
            return False
        start_dt, start_aware = _parse_temporal_bound(anchor)
        end_raw = item.end_at or anchor
        end_dt, end_aware = _parse_temporal_bound(end_raw)

        if item.all_day or not (start_aware and end_aware):
            # Civil dates / naive timestamps depend on caller's view timezone;
            # keep a 1-day margin so CalendarViewService can resolve exact TZ.
            eff_start = win_start_utc - timedelta(days=1)
            eff_end = win_end_utc + timedelta(days=1)
            if start_dt <= eff_end and end_dt >= eff_start:
                return True
        elif end_dt <= start_dt:
            if win_start_utc <= start_dt < win_end_utc:
                return True
        elif start_dt < win_end_utc and end_dt > win_start_utc:
            return True

        if item.end_at is None and item.due_at is not None:
            due_dt, due_aware = _parse_temporal_bound(item.due_at)
            if item.all_day or not due_aware:
                eff_start = win_start_utc - timedelta(days=1)
                eff_end = win_end_utc + timedelta(days=1)
                return eff_start <= due_dt <= eff_end
            return win_start_utc <= due_dt < win_end_utc

        return False

    # ------------------------------------------------------------------
    # Recurrences
    # ------------------------------------------------------------------

    def _upsert_recurrence_in_tx(
        self,
        conn: sqlite3.Connection,
        calendar_item_id: int,
        *,
        rrule: str | None,
        rdate: Sequence[str] | None,
        exdate: Sequence[str] | None,
        timezone: str | None,
        timestamp: str,
    ) -> CalendarRecurrenceRow:
        if timezone:
            _validate_timezone_name(timezone)
        rdate_json = _dumps_json([str(x) for x in rdate]) if rdate is not None else None
        exdate_json = _dumps_json([str(x) for x in exdate]) if exdate is not None else None
        conn.execute(
            """
            INSERT INTO calendar_recurrences (
                calendar_item_id, rrule, rdate_json, exdate_json, timezone,
                created_at, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(calendar_item_id) DO UPDATE SET
                rrule = excluded.rrule,
                rdate_json = excluded.rdate_json,
                exdate_json = excluded.exdate_json,
                timezone = excluded.timezone,
                updated_at = excluded.updated_at
            """,
            (
                int(calendar_item_id),
                rrule,
                rdate_json,
                exdate_json,
                timezone,
                timestamp,
                timestamp,
            ),
        )
        row = conn.execute(
            "SELECT * FROM calendar_recurrences WHERE calendar_item_id = ?",
            (int(calendar_item_id),),
        ).fetchone()
        return _row_to_recurrence(row)

    def upsert_recurrence_in_tx(
        self,
        conn: sqlite3.Connection,
        calendar_item_id: int,
        *,
        rrule: str | None,
        rdate: Sequence[str] | None,
        exdate: Sequence[str] | None,
        timezone: str | None,
        timestamp: str | None = None,
    ) -> CalendarRecurrenceRow:
        self._require_item(conn, calendar_item_id)
        return self._upsert_recurrence_in_tx(
            conn,
            calendar_item_id,
            rrule=rrule,
            rdate=rdate,
            exdate=exdate,
            timezone=timezone,
            timestamp=timestamp or utc_now_iso(),
        )

    def upsert_recurrence(
        self,
        calendar_item_id: int,
        rrule: str | None = None,
        rdate: Sequence[str] | None = None,
        exdate: Sequence[str] | None = None,
        timezone: str | None = None,
    ) -> CalendarRecurrenceRow:
        now = utc_now_iso()
        with self.transaction() as conn:
            return self.upsert_recurrence_in_tx(
                conn,
                calendar_item_id,
                rrule=rrule,
                rdate=rdate,
                exdate=exdate,
                timezone=timezone,
                timestamp=now,
            )

    def delete_recurrence_in_tx(
        self, conn: sqlite3.Connection, calendar_item_id: int
    ) -> int:
        self._require_item(conn, calendar_item_id)
        cursor = conn.execute(
            "DELETE FROM calendar_recurrences WHERE calendar_item_id = ?",
            (int(calendar_item_id),),
        )
        return int(cursor.rowcount)

    def delete_recurrence(self, calendar_item_id: int) -> int:
        with self.transaction() as conn:
            return self.delete_recurrence_in_tx(conn, calendar_item_id)

    def get_recurrence_in_tx(
        self, conn: sqlite3.Connection, calendar_item_id: int
    ) -> CalendarRecurrenceRow | None:
        row = conn.execute(
            "SELECT * FROM calendar_recurrences WHERE calendar_item_id = ?",
            (int(calendar_item_id),),
        ).fetchone()
        return _row_to_recurrence(row) if row is not None else None

    def list_recurrences_for_items(
        self, item_ids: Sequence[int]
    ) -> dict[int, CalendarRecurrenceRow]:
        unique_ids = list(dict.fromkeys(int(item_id) for item_id in item_ids))
        if not unique_ids:
            return {}
        result: dict[int, CalendarRecurrenceRow] = {}
        with self.connection() as conn:
            for chunk in _chunked(unique_ids):
                placeholders = ", ".join("?" for _ in chunk)
                rows = conn.execute(
                    f"SELECT * FROM calendar_recurrences WHERE calendar_item_id IN ({placeholders})",
                    tuple(chunk),
                ).fetchall()
                for row in rows:
                    rec = _row_to_recurrence(row)
                    result[rec.calendar_item_id] = rec
        return result

    # ------------------------------------------------------------------
    # Annotations & empty-body tag overlays
    # ------------------------------------------------------------------

    def create_annotation(
        self,
        calendar_item_id: int,
        author_user_id: int,
        body: str,
        tags: list[str] | None = None,
    ) -> CalendarAnnotationRow:
        if not isinstance(body, str) or not body.strip():
            raise CalendarValidationError(
                "Authored annotations require a non-empty body"
            )
        tags_json = _dumps_json(_normalize_tags(tags))
        now = utc_now_iso()
        with self.transaction() as conn:
            self._require_item(conn, calendar_item_id)
            cursor = conn.execute(
                """
                INSERT INTO calendar_annotations (
                    calendar_item_id, author_user_id, body, tags_json,
                    deleted_at, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, NULL, ?, ?)
                """,
                (
                    int(calendar_item_id),
                    int(author_user_id),
                    body,
                    tags_json,
                    now,
                    now,
                ),
            )
            row = conn.execute(
                "SELECT * FROM calendar_annotations WHERE id = ?",
                (int(cursor.lastrowid),),
            ).fetchone()
        return _row_to_annotation(row)

    def list_annotations(
        self, calendar_item_id: int, include_tag_overlays: bool = False
    ) -> list[CalendarAnnotationRow]:
        with self.connection() as conn:
            self._require_item(conn, calendar_item_id)
            if include_tag_overlays:
                rows = conn.execute(
                    """
                    SELECT * FROM calendar_annotations
                    WHERE calendar_item_id = ? AND deleted_at IS NULL
                    ORDER BY created_at ASC, id ASC
                    """,
                    (int(calendar_item_id),),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT * FROM calendar_annotations
                    WHERE calendar_item_id = ? AND deleted_at IS NULL AND body <> ''
                    ORDER BY created_at ASC, id ASC
                    """,
                    (int(calendar_item_id),),
                ).fetchall()
        return [_row_to_annotation(row) for row in rows]

    def set_actor_local_tags_in_tx(
        self,
        conn: sqlite3.Connection,
        calendar_item_id: int,
        author_user_id: int,
        tags: Sequence[str],
        *,
        timestamp: str | None = None,
    ) -> CalendarAnnotationRow:
        self._require_item(conn, calendar_item_id)
        tags_json = _dumps_json(_normalize_tags(tags))
        now = timestamp or utc_now_iso()
        conn.execute(
            """
            INSERT INTO calendar_annotations (
                calendar_item_id, author_user_id, body, tags_json,
                deleted_at, created_at, updated_at
            )
            VALUES (?, ?, '', ?, NULL, ?, ?)
            ON CONFLICT(calendar_item_id, author_user_id)
            WHERE body = '' AND deleted_at IS NULL
            DO UPDATE SET
                tags_json = excluded.tags_json,
                updated_at = excluded.updated_at
            """,
            (
                int(calendar_item_id),
                int(author_user_id),
                tags_json,
                now,
                now,
            ),
        )
        row = conn.execute(
            """
            SELECT * FROM calendar_annotations
            WHERE calendar_item_id = ? AND author_user_id = ?
              AND body = '' AND deleted_at IS NULL
            """,
            (int(calendar_item_id), int(author_user_id)),
        ).fetchone()
        return _row_to_annotation(row)

    def set_actor_local_tags(
        self, calendar_item_id: int, author_user_id: int, tags: list[str]
    ) -> CalendarAnnotationRow:
        with self.transaction() as conn:
            return self.set_actor_local_tags_in_tx(
                conn, calendar_item_id, author_user_id, tags
            )

    def list_tag_overlays_in_tx(
        self, conn: sqlite3.Connection, calendar_item_id: int, author_user_id: int
    ) -> list[CalendarAnnotationRow]:
        rows = conn.execute(
            """
            SELECT * FROM calendar_annotations
            WHERE calendar_item_id = ?
              AND author_user_id = ?
              AND body = ''
              AND deleted_at IS NULL
            ORDER BY id ASC
            """,
            (int(calendar_item_id), int(author_user_id)),
        ).fetchall()
        return [_row_to_annotation(row) for row in rows]

    def list_tag_overlays_for_items(
        self, item_ids: Sequence[int], author_user_id: int
    ) -> dict[int, list[CalendarAnnotationRow]]:
        unique_ids = list(dict.fromkeys(int(item_id) for item_id in item_ids))
        if not unique_ids:
            return {}
        result: dict[int, list[CalendarAnnotationRow]] = {}
        with self.connection() as conn:
            for chunk in _chunked(unique_ids):
                placeholders = ", ".join("?" for _ in chunk)
                rows = conn.execute(
                    f"""
                    SELECT * FROM calendar_annotations
                    WHERE calendar_item_id IN ({placeholders})
                      AND author_user_id = ?
                      AND body = ''
                      AND deleted_at IS NULL
                    ORDER BY id ASC
                    """,
                    (*chunk, int(author_user_id)),
                ).fetchall()
                for row in rows:
                    overlay = _row_to_annotation(row)
                    result.setdefault(overlay.calendar_item_id, []).append(overlay)
        return result

    # ------------------------------------------------------------------
    # Links
    # ------------------------------------------------------------------

    def create_link(
        self,
        calendar_item_id: int,
        target_type: str,
        target_id: str,
        label: str | None = None,
        url: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> CalendarLinkRow:
        clean_type = target_type.strip()
        clean_id = target_id.strip()
        if not clean_type or not clean_id:
            raise CalendarValidationError("Link target_type and target_id cannot be empty")
        meta_json = _dumps_json(dict(metadata) if metadata else {})
        now = utc_now_iso()
        with self.transaction() as conn:
            self._require_item(conn, calendar_item_id)
            cursor = conn.execute(
                """
                INSERT INTO calendar_links (
                    calendar_item_id, target_type, target_id, label, url,
                    metadata_json, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    int(calendar_item_id),
                    clean_type,
                    clean_id,
                    label,
                    url,
                    meta_json,
                    now,
                    now,
                ),
            )
            row = conn.execute(
                "SELECT * FROM calendar_links WHERE id = ?",
                (int(cursor.lastrowid),),
            ).fetchone()
        return _row_to_link(row)

    def list_links(self, calendar_item_id: int) -> list[CalendarLinkRow]:
        with self.connection() as conn:
            self._require_item(conn, calendar_item_id)
            rows = conn.execute(
                "SELECT * FROM calendar_links WHERE calendar_item_id = ? ORDER BY id ASC",
                (int(calendar_item_id),),
            ).fetchall()
        return [_row_to_link(row) for row in rows]

    def list_links_for_items(
        self, item_ids: Sequence[int]
    ) -> dict[int, list[CalendarLinkRow]]:
        unique_ids = list(dict.fromkeys(int(item_id) for item_id in item_ids))
        if not unique_ids:
            return {}
        result: dict[int, list[CalendarLinkRow]] = {}
        with self.connection() as conn:
            for chunk in _chunked(unique_ids):
                placeholders = ", ".join("?" for _ in chunk)
                rows = conn.execute(
                    f"""
                    SELECT * FROM calendar_links
                    WHERE calendar_item_id IN ({placeholders})
                    ORDER BY id ASC
                    """,
                    tuple(chunk),
                ).fetchall()
                for row in rows:
                    link = _row_to_link(row)
                    result.setdefault(link.calendar_item_id, []).append(link)
        return result

    def delete_link(self, calendar_item_id: int, link_id: int) -> int:
        with self.transaction() as conn:
            self._require_item(conn, calendar_item_id)
            cursor = conn.execute(
                "DELETE FROM calendar_links WHERE calendar_item_id = ? AND id = ?",
                (int(calendar_item_id), int(link_id)),
            )
            return int(cursor.rowcount)

    # ------------------------------------------------------------------
    # External CalDAV accounts, bindings, sync events & provider items
    # ------------------------------------------------------------------

    def _require_external_account(
        self,
        conn: sqlite3.Connection,
        account_id: int,
        *,
        include_deleted: bool = False,
    ) -> sqlite3.Row:
        if include_deleted:
            row = conn.execute(
                "SELECT * FROM external_calendar_accounts WHERE id = ?",
                (int(account_id),),
            ).fetchone()
        else:
            row = conn.execute(
                "SELECT * FROM external_calendar_accounts WHERE id = ? AND deleted_at IS NULL",
                (int(account_id),),
            ).fetchone()
        if row is None:
            raise CalendarNotFound(f"External calendar account {account_id} not found")
        return row

    def _require_external_binding(
        self,
        conn: sqlite3.Connection,
        binding_id: int,
        *,
        include_deleted: bool = False,
    ) -> sqlite3.Row:
        if include_deleted:
            row = conn.execute(
                "SELECT * FROM external_calendar_bindings WHERE id = ?",
                (int(binding_id),),
            ).fetchone()
        else:
            row = conn.execute(
                "SELECT * FROM external_calendar_bindings WHERE id = ? AND deleted_at IS NULL",
                (int(binding_id),),
            ).fetchone()
        if row is None:
            raise CalendarNotFound(f"External calendar binding {binding_id} not found")
        return row

    def create_external_account(
        self,
        *,
        provider: str,
        display_name: str,
        server_url: str,
        username: str | None = None,
        secret_ref: str | None = None,
        account_metadata: dict[str, Any] | None = None,
        status: str = "active",
        tenant_id: str = LOCAL_TENANT_ID,
        user_id: int = LOCAL_OWNER_USER_ID,
    ) -> ExternalCalendarAccountRow:
        clean_provider = _validate_non_empty_str(provider, "External account provider")
        clean_name = _validate_non_empty_str(display_name, "External account display_name")
        clean_url = _validate_non_empty_str(server_url, "External account server_url")
        validated_secret_ref = _validate_secret_ref(secret_ref)
        if status not in _VALID_EXTERNAL_ACCOUNT_STATUSES:
            raise CalendarValidationError(f"Unsupported external account status: {status}")
        meta_json = _dumps_json(dict(account_metadata) if account_metadata else {})
        now = utc_now_iso()
        with self.transaction() as conn:
            cursor = conn.execute(
                """
                INSERT INTO external_calendar_accounts (
                    tenant_id, user_id, provider, display_name, server_url,
                    username, secret_ref, account_metadata_json, status,
                    revoked_at, deleted_at, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, ?, ?)
                """,
                (
                    tenant_id,
                    int(user_id),
                    clean_provider,
                    clean_name,
                    clean_url,
                    username,
                    validated_secret_ref,
                    meta_json,
                    status,
                    now,
                    now,
                ),
            )
            row = self._require_external_account(conn, int(cursor.lastrowid))
        return _row_to_external_account(row)

    def is_secret_ref_in_use(self, secret_ref: str) -> bool:
        """Return True if any non-deleted external account references ``secret_ref``."""
        with self.connection() as conn:
            row = conn.execute(
                "SELECT 1 FROM external_calendar_accounts "
                "WHERE secret_ref = ? AND deleted_at IS NULL LIMIT 1",
                (secret_ref,),
            ).fetchone()
        return row is not None

    def get_external_account(
        self, account_id: int, *, include_deleted: bool = False
    ) -> ExternalCalendarAccountRow:
        with self.connection() as conn:
            return _row_to_external_account(
                self._require_external_account(
                    conn, account_id, include_deleted=include_deleted
                )
            )

    def list_external_accounts(
        self,
        *,
        tenant_id: str | None = None,
        user_id: int | None = None,
        include_deleted: bool = False,
        include_revoked: bool = True,
    ) -> list[ExternalCalendarAccountRow]:
        clauses: list[str] = []
        params: list[Any] = []
        if tenant_id is not None:
            clauses.append("tenant_id = ?")
            params.append(tenant_id)
        if user_id is not None:
            clauses.append("user_id = ?")
            params.append(int(user_id))
        if not include_deleted:
            clauses.append("deleted_at IS NULL")
        if not include_revoked:
            clauses.append("revoked_at IS NULL AND status <> 'revoked'")
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self.connection() as conn:
            rows = conn.execute(
                f"SELECT * FROM external_calendar_accounts {where_sql} ORDER BY id ASC",  # noqa: S608 - static clauses
                tuple(params),
            ).fetchall()
        return [_row_to_external_account(row) for row in rows]

    def update_external_account(
        self, account_id: int, updates: Mapping[str, Any]
    ) -> ExternalCalendarAccountRow:
        if not isinstance(updates, Mapping):
            raise CalendarValidationError("updates must be a mapping")
        for key in updates:
            if (
                key not in _UPDATABLE_EXTERNAL_ACCOUNT_FIELDS
                and key != "account_metadata"
            ):
                raise CalendarValidationError(
                    f"Unsupported external account field: {key}"
                )
        with self.transaction() as conn:
            current = self._require_external_account(conn, account_id)
            if not updates:
                return _row_to_external_account(current)
            assignments: list[str] = []
            params: list[Any] = []
            for key, value in updates.items():
                if key == "account_metadata":
                    assignments.append("account_metadata_json = ?")
                    params.append(_dumps_json(dict(value) if value else {}))
                    continue
                if key in {"provider", "display_name", "server_url"}:
                    value = _validate_non_empty_str(value, f"External account {key}")
                elif key == "secret_ref":
                    value = _validate_secret_ref(value)
                elif key == "status":
                    if value not in _VALID_EXTERNAL_ACCOUNT_STATUSES:
                        raise CalendarValidationError(
                            f"Unsupported external account status: {value}"
                        )
                col = _UPDATABLE_EXTERNAL_ACCOUNT_FIELDS[key]
                assignments.append(f"{col} = ?")
                params.append(value)
            now = utc_now_iso()
            assignments.append("updated_at = ?")
            params.append(now)
            params.append(int(account_id))
            sql = (
                f"UPDATE external_calendar_accounts SET {', '.join(assignments)} "  # noqa: S608 - fixed allowlist
                "WHERE id = ? AND deleted_at IS NULL"
            )
            conn.execute(sql, params)
            row = self._require_external_account(
                conn, account_id, include_deleted=("deleted_at" in updates)
            )
        return _row_to_external_account(row)

    def revoke_external_account(
        self, account_id: int, *, timestamp: str | None = None
    ) -> ExternalCalendarAccountRow:
        now = timestamp or utc_now_iso()
        with self.transaction() as conn:
            self._require_external_account(conn, account_id)
            conn.execute(
                """
                UPDATE external_calendar_accounts
                SET status = 'revoked',
                    revoked_at = COALESCE(revoked_at, ?),
                    secret_ref = NULL,
                    updated_at = ?
                WHERE id = ? AND deleted_at IS NULL
                """,
                (now, now, int(account_id)),
            )
            row = self._require_external_account(conn, account_id)
        return _row_to_external_account(row)

    def soft_delete_external_account(
        self, account_id: int, *, timestamp: str | None = None
    ) -> bool:
        now = timestamp or utc_now_iso()
        with self.transaction() as conn:
            cursor = conn.execute(
                """
                UPDATE external_calendar_accounts
                SET deleted_at = ?, secret_ref = NULL, updated_at = ?
                WHERE id = ? AND deleted_at IS NULL
                """,
                (now, now, int(account_id)),
            )
            if int(cursor.rowcount) == 0:
                return False
            conn.execute(
                """
                UPDATE external_calendar_bindings
                SET deleted_at = ?,
                    sync_enabled = 0,
                    disabled_at = COALESCE(disabled_at, ?),
                    updated_at = ?
                WHERE account_id = ? AND deleted_at IS NULL
                """,
                (now, now, now, int(account_id)),
            )
            return True

    def create_external_binding(
        self,
        *,
        account_id: int,
        calendar_id: int,
        remote_calendar_id: str,
        remote_display_name: str | None = None,
        sync_enabled: bool = True,
        sync_interval_minutes: int | None = None,
        lookback_days: int = 90,
        lookahead_days: int = 365,
        provider_capabilities: dict[str, Any] | None = None,
        sync_cursor: str | None = None,
        next_scan_at: str | None = None,
    ) -> ExternalCalendarBindingRow:
        clean_remote_id = _validate_non_empty_str(
            remote_calendar_id, "remote_calendar_id"
        )
        if int(lookback_days) < 0 or int(lookahead_days) < 0:
            raise CalendarValidationError(
                "lookback_days and lookahead_days must be non-negative"
            )
        if sync_interval_minutes is not None and int(sync_interval_minutes) < 1:
            raise CalendarValidationError("sync_interval_minutes must be at least 1")
        caps_json = (
            _dumps_json(dict(provider_capabilities))
            if provider_capabilities is not None
            else None
        )
        now = utc_now_iso()
        enabled_int = int(bool(sync_enabled))
        disabled_at = None if enabled_int else now
        with self.transaction() as conn:
            self._require_external_account(conn, account_id)
            self._require_calendar(conn, calendar_id)
            try:
                cursor = conn.execute(
                    """
                    INSERT INTO external_calendar_bindings (
                        account_id, calendar_id, remote_calendar_id, remote_display_name,
                        sync_enabled, sync_interval_minutes, lookback_days, lookahead_days,
                        provider_capabilities_json, sync_cursor, last_sync_at, next_scan_at,
                        last_error, disabled_at, deleted_at, created_at, updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?, NULL, ?, NULL, ?, ?)
                    """,
                    (
                        int(account_id),
                        int(calendar_id),
                        clean_remote_id,
                        remote_display_name,
                        enabled_int,
                        (
                            int(sync_interval_minutes)
                            if sync_interval_minutes is not None
                            else None
                        ),
                        int(lookback_days),
                        int(lookahead_days),
                        caps_json,
                        sync_cursor,
                        next_scan_at,
                        disabled_at,
                        now,
                        now,
                    ),
                )
            except sqlite3.IntegrityError as exc:
                raise CalendarValidationError(
                    "An active binding already exists for this account, calendar, and remote calendar"
                ) from exc
            row = self._require_external_binding(conn, int(cursor.lastrowid))
        return _row_to_external_binding(row)

    def get_external_binding(
        self, binding_id: int, *, include_deleted: bool = False
    ) -> ExternalCalendarBindingRow:
        with self.connection() as conn:
            return _row_to_external_binding(
                self._require_external_binding(
                    conn, binding_id, include_deleted=include_deleted
                )
            )

    def list_external_bindings(
        self,
        *,
        account_id: int | None = None,
        calendar_id: int | None = None,
        include_deleted: bool = False,
    ) -> list[ExternalCalendarBindingRow]:
        clauses: list[str] = []
        params: list[Any] = []
        if account_id is not None:
            clauses.append("account_id = ?")
            params.append(int(account_id))
        if calendar_id is not None:
            clauses.append("calendar_id = ?")
            params.append(int(calendar_id))
        if not include_deleted:
            clauses.append("deleted_at IS NULL")
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self.connection() as conn:
            rows = conn.execute(
                f"SELECT * FROM external_calendar_bindings {where_sql} ORDER BY id ASC",  # noqa: S608 - static clauses
                tuple(params),
            ).fetchall()
        return [_row_to_external_binding(row) for row in rows]

    def list_due_external_bindings(
        self, now_iso: str
    ) -> list[ExternalCalendarBindingRow]:
        """Return enabled bindings on active accounts whose ``next_scan_at`` is due."""
        now_utc, _ = _parse_temporal_bound(now_iso)
        with self.connection() as conn:
            rows = conn.execute(
                """
                SELECT b.*
                FROM external_calendar_bindings b
                INNER JOIN external_calendar_accounts a ON a.id = b.account_id
                WHERE b.deleted_at IS NULL
                  AND b.sync_enabled = 1
                  AND b.disabled_at IS NULL
                  AND a.deleted_at IS NULL
                  AND a.revoked_at IS NULL
                  AND a.status IN ('active', 'verified')
                  AND (a.secret_ref IS NULL OR a.secret_ref <> ?)
                ORDER BY b.id ASC
                """,
                (RECOVERY_SETUP_REQUIRED,),
            ).fetchall()
        due: list[ExternalCalendarBindingRow] = []
        for row in rows:
            binding = _row_to_external_binding(row)
            if binding.next_scan_at is None:
                due.append(binding)
                continue
            try:
                next_utc, _ = _parse_temporal_bound(binding.next_scan_at)
            except CalendarValidationError:
                continue
            if next_utc <= now_utc:
                due.append(binding)
        return due

    def update_external_binding(
        self, binding_id: int, updates: Mapping[str, Any]
    ) -> ExternalCalendarBindingRow:
        if not isinstance(updates, Mapping):
            raise CalendarValidationError("updates must be a mapping")
        for key in updates:
            if (
                key not in _UPDATABLE_EXTERNAL_BINDING_FIELDS
                and key != "provider_capabilities"
            ):
                raise CalendarValidationError(
                    f"Unsupported external binding field: {key}"
                )
        with self.transaction() as conn:
            current = self._require_external_binding(conn, binding_id)
            if not updates:
                return _row_to_external_binding(current)
            now = utc_now_iso()
            assignments: list[str] = []
            params: list[Any] = []
            for key, value in updates.items():
                if key == "provider_capabilities":
                    assignments.append("provider_capabilities_json = ?")
                    params.append(
                        _dumps_json(dict(value)) if value is not None else None
                    )
                    continue
                if key in {"sync_enabled", "lookback_days", "lookahead_days"} and value is None:
                    raise CalendarValidationError(
                        f"External binding {key} cannot be null"
                    )
                if key in {"lookback_days", "lookahead_days"}:
                    value = int(value)
                    if value < 0:
                        raise CalendarValidationError(
                            f"External binding {key} must be non-negative"
                        )
                elif key == "sync_interval_minutes" and value is not None:
                    value = int(value)
                    if value < 1:
                        raise CalendarValidationError(
                            "sync_interval_minutes must be at least 1"
                        )
                elif key == "sync_enabled":
                    value = int(bool(value))
                col = _UPDATABLE_EXTERNAL_BINDING_FIELDS[key]
                assignments.append(f"{col} = ?")
                params.append(value)
            if "sync_enabled" in updates and "disabled_at" not in updates:
                new_enabled = bool(updates["sync_enabled"])
                if new_enabled and not bool(current["sync_enabled"]):
                    assignments.append("disabled_at = ?")
                    params.append(None)
                elif not new_enabled and bool(current["sync_enabled"]):
                    assignments.append("disabled_at = ?")
                    params.append(now)
            assignments.append("updated_at = ?")
            params.append(now)
            params.append(int(binding_id))
            sql = (
                f"UPDATE external_calendar_bindings SET {', '.join(assignments)} "  # noqa: S608 - fixed allowlist
                "WHERE id = ? AND deleted_at IS NULL"
            )
            conn.execute(sql, params)
            row = self._require_external_binding(
                conn, binding_id, include_deleted=("deleted_at" in updates)
            )
        return _row_to_external_binding(row)

    def soft_delete_external_binding(
        self, binding_id: int, *, timestamp: str | None = None
    ) -> bool:
        now = timestamp or utc_now_iso()
        with self.transaction() as conn:
            cursor = conn.execute(
                """
                UPDATE external_calendar_bindings
                SET deleted_at = ?,
                    sync_enabled = 0,
                    disabled_at = COALESCE(disabled_at, ?),
                    updated_at = ?
                WHERE id = ? AND deleted_at IS NULL
                """,
                (now, now, now, int(binding_id)),
            )
            return int(cursor.rowcount) > 0

    def record_sync_event(
        self,
        *,
        event_type: str,
        status: str,
        binding_id: int | None = None,
        account_id: int | None = None,
        started_at: str | None = None,
        finished_at: str | None = None,
        items_seen: int = 0,
        items_upserted: int = 0,
        items_tombstoned: int = 0,
        error_message: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> CalendarSyncEventRow:
        if event_type not in _VALID_SYNC_EVENT_TYPES:
            raise CalendarValidationError(f"Unsupported sync event_type: {event_type}")
        if status not in _VALID_SYNC_EVENT_STATUSES:
            raise CalendarValidationError(f"Unsupported sync event status: {status}")
        seen_int = int(items_seen)
        upserted_int = int(items_upserted)
        tombstoned_int = int(items_tombstoned)
        if seen_int < 0 or upserted_int < 0 or tombstoned_int < 0:
            raise CalendarValidationError("Sync event item counts must be non-negative")
        meta_json = _dumps_json(dict(metadata)) if metadata is not None else None
        now = utc_now_iso()
        with self.transaction() as conn:
            resolved_account_id = int(account_id) if account_id is not None else None
            if binding_id is not None:
                binding = self._require_external_binding(
                    conn, binding_id, include_deleted=True
                )
                binding_account_id = int(binding["account_id"])
                if resolved_account_id is None:
                    resolved_account_id = binding_account_id
                elif resolved_account_id != binding_account_id:
                    raise CalendarValidationError(
                        "account_id does not match external binding account_id"
                    )
            if resolved_account_id is not None:
                self._require_external_account(
                    conn, resolved_account_id, include_deleted=True
                )
            cursor = conn.execute(
                """
                INSERT INTO calendar_sync_events (
                    binding_id, account_id, event_type, status, started_at,
                    finished_at, items_seen, items_upserted, items_tombstoned,
                    error_message, metadata_json, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    int(binding_id) if binding_id is not None else None,
                    resolved_account_id,
                    event_type,
                    status,
                    started_at,
                    finished_at,
                    seen_int,
                    upserted_int,
                    tombstoned_int,
                    error_message,
                    meta_json,
                    now,
                ),
            )
            row = conn.execute(
                "SELECT * FROM calendar_sync_events WHERE id = ?",
                (int(cursor.lastrowid),),
            ).fetchone()
        return _row_to_sync_event(row)

    def list_sync_events(
        self, binding_id: int, limit: int = 50
    ) -> list[CalendarSyncEventRow]:
        limit_int = int(limit)
        if limit_int < 1:
            raise CalendarValidationError("limit must be at least 1")
        with self.connection() as conn:
            rows = conn.execute(
                """
                SELECT * FROM calendar_sync_events
                WHERE binding_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (int(binding_id), limit_int),
            ).fetchall()
        return [_row_to_sync_event(row) for row in rows]

    def upsert_provider_item(
        self,
        *,
        binding_id: int,
        source_uid: str,
        title: str,
        calendar_id: int | None = None,
        kind: str = "event",
        description: str | None = None,
        location: str | None = None,
        start_at: str | None = None,
        end_at: str | None = None,
        due_at: str | None = None,
        timezone: str | None = None,
        all_day: bool = False,
        status: str = "confirmed",
        metadata: Mapping[str, Any] | None = None,
        source_etag: str | None = None,
        source_ctag: str | None = None,
        source_updated_at: str | None = None,
        rrule: str | None = None,
        rdate: Sequence[str] | None = None,
        exdate: Sequence[str] | None = None,
        recurrence_timezone: str | None = None,
        timestamp: str | None = None,
        clear_recurrence_when_absent: bool = False,
    ) -> CalendarItemRow:
        """Insert or update a provider-owned item while preserving user-owned state.

        Existing ``local_tags``, ``calendar_annotations``, and ``calendar_links``
        are never overwritten. Reappearing remote UIDs clear ``remote_deleted_at``.
        """
        clean_uid = _validate_non_empty_str(source_uid, "source_uid")
        clean_title = _validate_non_empty_str(title, "Calendar item title")
        clean_status = _validate_non_empty_str(status, "Calendar item status")
        if kind not in _VALID_ITEM_KINDS:
            raise CalendarValidationError(f"Unsupported calendar item kind: {kind}")
        if timezone:
            _validate_timezone_name(timezone)
        if recurrence_timezone:
            _validate_timezone_name(recurrence_timezone)
        meta_json = _dumps_json(dict(metadata) if metadata else {})
        clean_rrule = rrule.strip() if isinstance(rrule, str) else None
        if clean_rrule == "":
            clean_rrule = None
        has_recurrence = bool(clean_rrule) or bool(rdate) or bool(exdate)
        now = timestamp or utc_now_iso()

        with self.transaction() as conn:
            binding = self._require_external_binding(conn, binding_id)
            target_calendar_id = int(binding["calendar_id"])
            if calendar_id is not None and int(calendar_id) != target_calendar_id:
                raise CalendarValidationError(
                    "calendar_id must match external binding calendar_id"
                )
            self._require_calendar(conn, target_calendar_id)
            existing = conn.execute(
                """
                SELECT * FROM calendar_items
                WHERE external_binding_id = ? AND source_uid = ?
                """,
                (int(binding_id), clean_uid),
            ).fetchone()
            if existing is None:
                cursor = conn.execute(
                    """
                    INSERT INTO calendar_items (
                        calendar_id, kind, source_owner, provider_owned, title,
                        description, location, start_at, end_at, due_at, timezone,
                        all_day, status, local_tags_json, metadata_json,
                        external_binding_id, source_uid, source_etag, source_ctag,
                        source_updated_at, copied_from_item_id, linked_projection_type,
                        linked_projection_id, deleted_at, remote_deleted_at,
                        created_at, updated_at
                    )
                    VALUES (?, ?, ?, 1, ?, ?, ?, ?, ?, ?, ?, ?, ?, '[]', ?, ?, ?, ?, ?, ?, NULL, NULL, NULL, NULL, NULL, ?, ?)
                    """,
                    (
                        target_calendar_id,
                        kind,
                        CALENDAR_SOURCE_OWNER_PROVIDER,
                        clean_title,
                        description,
                        location,
                        start_at,
                        end_at,
                        due_at,
                        timezone,
                        int(bool(all_day)),
                        clean_status,
                        meta_json,
                        int(binding_id),
                        clean_uid,
                        source_etag,
                        source_ctag,
                        source_updated_at,
                        now,
                        now,
                    ),
                )
                assert cursor.lastrowid is not None
                item_id = int(cursor.lastrowid)
            else:
                item_id = int(existing["id"])
                conn.execute(
                    """
                    UPDATE calendar_items
                    SET calendar_id = ?,
                        kind = ?,
                        source_owner = ?,
                        provider_owned = 1,
                        title = ?,
                        description = ?,
                        location = ?,
                        start_at = ?,
                        end_at = ?,
                        due_at = ?,
                        timezone = ?,
                        all_day = ?,
                        status = ?,
                        metadata_json = ?,
                        source_etag = ?,
                        source_ctag = ?,
                        source_updated_at = ?,
                        remote_deleted_at = NULL,
                        updated_at = ?
                    WHERE id = ?
                    """,
                    (
                        target_calendar_id,
                        kind,
                        CALENDAR_SOURCE_OWNER_PROVIDER,
                        clean_title,
                        description,
                        location,
                        start_at,
                        end_at,
                        due_at,
                        timezone,
                        int(bool(all_day)),
                        clean_status,
                        meta_json,
                        source_etag,
                        source_ctag,
                        source_updated_at,
                        now,
                        item_id,
                    ),
                )
            if has_recurrence:
                self._upsert_recurrence_in_tx(
                    conn,
                    item_id,
                    rrule=clean_rrule,
                    rdate=rdate,
                    exdate=exdate,
                    timezone=recurrence_timezone or timezone,
                    timestamp=now,
                )
            elif clear_recurrence_when_absent:
                conn.execute(
                    "DELETE FROM calendar_recurrences WHERE calendar_item_id = ?",
                    (item_id,),
                )
            row = self._require_item(conn, item_id, include_deleted=True)
        return _row_to_item(row)

    def list_binding_item_etags(self, binding_id: int) -> dict[str, str | None]:
        """Return known ETags for active provider items keyed by ``source_href``.

        Falls back to ``source_uid`` when ``metadata["source_href"]`` is absent.
        When multiple ``VEVENT`` rows (e.g. a master series and a
        ``RECURRENCE-ID`` override) share one ``source_href``, a non-``None``
        ETag is preferred.
        """
        with self.connection() as conn:
            self._require_external_binding(conn, binding_id)
            rows = conn.execute(
                """
                SELECT source_uid, source_etag, metadata_json
                FROM calendar_items
                WHERE external_binding_id = ?
                  AND provider_owned = 1
                  AND deleted_at IS NULL
                  AND remote_deleted_at IS NULL
                  AND source_uid IS NOT NULL
                ORDER BY id ASC
                """,
                (int(binding_id),),
            ).fetchall()
        etags: dict[str, str | None] = {}
        for row in rows:
            meta = _loads_dict(row["metadata_json"])
            raw_href = meta.get("source_href")
            key = (
                raw_href.strip()
                if isinstance(raw_href, str) and raw_href.strip()
                else str(row["source_uid"])
            )
            etag = row["source_etag"]
            if key not in etags or etag is not None:
                etags[key] = etag
        return etags

    def tombstone_missing_provider_items(
        self,
        binding_id: int,
        seen_source_uids: set[str],
        *,
        window_start: str,
        window_end: str,
        now_iso: str,
        preserve_source_hrefs: set[str] | None = None,
    ) -> int:
        """Mark vanished provider items overlapping ``[window_start, window_end]``.

        Items are skipped when their ``source_uid`` is in ``seen_source_uids``,
        when their ``metadata["source_href"]`` is in ``preserve_source_hrefs``
        (protecting unchanged multiget resources), or when they do not overlap
        the synced window. Recurring masters are checked via chunked recurrence
        expansion (handling windows longer than 370 days) and fall back
        conservatively so ended or unexpandable out-of-window series are never
        falsely tombstoned.
        """
        win_start_utc, _ = _parse_temporal_bound(window_start)
        win_end_utc, _ = _parse_temporal_bound(window_end)
        if win_end_utc < win_start_utc:
            raise CalendarValidationError("window_end must not precede window_start")
        if win_end_utc == win_start_utc:
            return 0

        preserved = (
            {h.strip() for h in preserve_source_hrefs if isinstance(h, str) and h.strip()}
            if preserve_source_hrefs
            else set()
        )
        with self.transaction() as conn:
            self._require_external_binding(conn, binding_id)
            rows = conn.execute(
                """
                SELECT ci.*,
                       c.timezone AS calendar_timezone,
                       r.rrule AS rec_rrule,
                       r.rdate_json AS rec_rdate_json,
                       r.exdate_json AS rec_exdate_json,
                       r.timezone AS rec_timezone,
                       (r.id IS NOT NULL) AS has_recurrence
                FROM calendar_items ci
                INNER JOIN calendars c ON c.id = ci.calendar_id
                LEFT JOIN calendar_recurrences r ON r.calendar_item_id = ci.id
                WHERE ci.external_binding_id = ?
                  AND ci.provider_owned = 1
                  AND ci.deleted_at IS NULL
                  AND ci.remote_deleted_at IS NULL
                  AND ci.source_uid IS NOT NULL
                """,
                (int(binding_id),),
            ).fetchall()
            to_tombstone: list[int] = []
            for row in rows:
                source_uid = str(row["source_uid"])
                if source_uid in seen_source_uids:
                    continue
                item = _row_to_item(row)
                raw_href = item.metadata.get("source_href")
                source_href = raw_href.strip() if isinstance(raw_href, str) else ""
                if preserved and source_href and source_href in preserved:
                    continue
                overlaps = self._provider_item_overlaps_sync_window(
                    item,
                    has_recurrence=bool(row["has_recurrence"]),
                    rrule=row["rec_rrule"],
                    rdate=_loads_optional_str_list(row["rec_rdate_json"]),
                    exdate=_loads_optional_str_list(row["rec_exdate_json"]),
                    rec_timezone=row["rec_timezone"],
                    calendar_timezone=str(row["calendar_timezone"]),
                    win_start_utc=win_start_utc,
                    win_end_utc=win_end_utc,
                )
                if overlaps:
                    to_tombstone.append(item.id)
            if not to_tombstone:
                return 0
            count = 0
            for chunk in _chunked(to_tombstone):
                placeholders = ", ".join("?" for _ in chunk)
                cursor = conn.execute(
                    f"""
                    UPDATE calendar_items
                    SET remote_deleted_at = ?, updated_at = ?
                    WHERE id IN ({placeholders})
                      AND remote_deleted_at IS NULL
                    """,
                    (now_iso, now_iso, *chunk),
                )
                count += int(cursor.rowcount)
            return count

    @staticmethod
    def _provider_item_overlaps_sync_window(
        item: CalendarItemRow,
        *,
        has_recurrence: bool,
        rrule: str | None,
        rdate: list[str] | None,
        exdate: list[str] | None,
        rec_timezone: str | None,
        calendar_timezone: str,
        win_start_utc: datetime,
        win_end_utc: datetime,
    ) -> bool:
        anchor = item.start_at or item.due_at
        if not anchor:
            return False
        try:
            start_dt, start_aware = _parse_temporal_bound(anchor)
        except CalendarValidationError:
            return False

        if has_recurrence:
            # Floating/all-day anchors can shift up to ±14h across civil timezones;
            # apply a 1-day guard so east-of-UTC series on window boundaries are never skipped.
            cutoff_end = (
                win_end_utc + timedelta(days=1)
                if (item.all_day or not start_aware)
                else win_end_utc
            )
            if start_dt >= cutoff_end and not rdate:
                return False
            from tldw_chatbook.Calendar_Interop.recurrence import (
                all_day_overlaps_window,
                expand_recurrence_set,
                parse_temporal_value,
                resolve_all_day_civil_tz,
            )

            tz_name = item.timezone or rec_timezone or calendar_timezone
            slice_start = win_start_utc
            max_span = timedelta(days=_RECURRENCE_CHECK_SLICE_DAYS)
            saw_uncertain = False
            while slice_start < win_end_utc:
                slice_end = min(slice_start + max_span, win_end_utc)
                try:
                    result = expand_recurrence_set(
                        anchor,
                        item.end_at,
                        item.all_day,
                        tz_name,
                        rrule,
                        rdate,
                        exdate,
                        slice_start.isoformat(),
                        slice_end.isoformat(),
                        max_occurrences=1,
                        window_timezone=tz_name if item.all_day else calendar_timezone,
                    )
                except CalendarValidationError:
                    saw_uncertain = True
                    break
                if result.occurrences:
                    return True
                if result.partial or result.warnings:
                    saw_uncertain = True
                slice_start = slice_end
            if saw_uncertain:
                if item.all_day and not start_aware:
                    try:
                        civil_tz = resolve_all_day_civil_tz(tz_name, win_start_utc, None)
                        start_parsed, _ = parse_temporal_value(anchor)
                        occ_start = (
                            start_parsed.date()
                            if isinstance(start_parsed, datetime)
                            else start_parsed
                        )
                        occ_end: date | None = None
                        if item.end_at is not None:
                            end_parsed, _ = parse_temporal_value(item.end_at)
                            occ_end = (
                                end_parsed.date()
                                if isinstance(end_parsed, datetime)
                                else end_parsed
                            )
                        return all_day_overlaps_window(
                            occ_start,
                            occ_end,
                            win_start_utc,
                            win_end_utc,
                            civil_tz=civil_tz,
                        )
                    except CalendarValidationError:
                        return False
                return win_start_utc <= start_dt < win_end_utc
            return False

        if item.all_day and not start_aware:
            from tldw_chatbook.Calendar_Interop.recurrence import (
                all_day_overlaps_window,
                parse_temporal_value,
                resolve_all_day_civil_tz,
            )

            tz_name = item.timezone or rec_timezone or calendar_timezone
            try:
                civil_tz = resolve_all_day_civil_tz(tz_name, win_start_utc, None)
                start_parsed, _ = parse_temporal_value(anchor)
                occ_start = (
                    start_parsed.date()
                    if isinstance(start_parsed, datetime)
                    else start_parsed
                )
                occ_end = None
                if item.end_at is not None:
                    end_parsed, _ = parse_temporal_value(item.end_at)
                    occ_end = (
                        end_parsed.date()
                        if isinstance(end_parsed, datetime)
                        else end_parsed
                    )
            except CalendarValidationError:
                return False
            return all_day_overlaps_window(
                occ_start,
                occ_end,
                win_start_utc,
                win_end_utc,
                civil_tz=civil_tz,
            )

        end_raw = item.end_at or item.due_at or anchor
        try:
            end_dt, _ = _parse_temporal_bound(end_raw)
        except CalendarValidationError:
            return False
        if end_dt <= start_dt:
            return win_start_utc <= start_dt < win_end_utc
        return start_dt < win_end_utc and end_dt > win_start_utc
