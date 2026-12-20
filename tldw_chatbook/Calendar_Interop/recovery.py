"""Installed Calendar content/history recovery, without runtime composition."""

from contextlib import closing
from pathlib import Path
import sqlite3
from threading import Event

from tldw_chatbook.Backup_Recovery.models import OwnerAdapter, StorageItem
from tldw_chatbook.DB.recovery_operations import _SQLiteDeclaration
from tldw_chatbook.DB.recovery_sqlite import _checked_capture, _validate_sqlite

_SCHEMA = (
    (
        1,
        (
            "CREATE INDEX idx_calendar_annotations_item\n        ON calendar_annotations(calendar_item_id, deleted_at, id)\n    ",
            "CREATE INDEX idx_calendar_items_calendar_window\n"
            "        ON calendar_items(calendar_id, deleted_at, remote_deleted_at, start_at, due_at)\n"
            "    ",
            "CREATE INDEX idx_calendar_items_copied_from\n        ON calendar_items(copied_from_item_id)\n    ",
            "CREATE INDEX idx_calendar_links_item\n        ON calendar_links(calendar_item_id, id)\n    ",
            "CREATE INDEX idx_calendar_links_target\n        ON calendar_links(target_type, target_id)\n    ",
            "CREATE INDEX idx_calendar_memberships_calendar\n        ON calendar_memberships(calendar_id, id)\n    ",
            "CREATE INDEX idx_calendars_owner_active\n        ON calendars(tenant_id, owner_user_id, archived_at, id)\n    ",
            "CREATE UNIQUE INDEX ux_calendar_annotations_tag_overlay\n"
            "        ON calendar_annotations(calendar_item_id, author_user_id)\n"
            "        WHERE body = '' AND deleted_at IS NULL\n"
            "    ",
            "CREATE UNIQUE INDEX ux_calendar_items_external_source\n"
            "        ON calendar_items(external_binding_id, source_uid)\n"
            "        WHERE external_binding_id IS NOT NULL AND source_uid IS NOT NULL\n"
            "    ",
            "CREATE TABLE calendar_annotations (\n"
            "        id INTEGER PRIMARY KEY AUTOINCREMENT,\n"
            "        calendar_item_id INTEGER NOT NULL REFERENCES calendar_items(id) ON DELETE CASCADE,\n"
            "        author_user_id INTEGER NOT NULL,\n"
            "        body TEXT NOT NULL,\n"
            "        tags_json TEXT NOT NULL DEFAULT '[]',\n"
            "        deleted_at TEXT,\n"
            "        created_at TEXT NOT NULL,\n"
            "        updated_at TEXT NOT NULL\n"
            "    )",
            "CREATE TABLE calendar_items (\n"
            "        id INTEGER PRIMARY KEY AUTOINCREMENT,\n"
            "        calendar_id INTEGER NOT NULL REFERENCES calendars(id) ON DELETE CASCADE,\n"
            "        kind TEXT NOT NULL CHECK (kind IN ('event', 'todo')),\n"
            "        source_owner TEXT NOT NULL DEFAULT 'tldw',\n"
            "        provider_owned INTEGER NOT NULL DEFAULT 0,\n"
            "        title TEXT NOT NULL,\n"
            "        description TEXT,\n"
            "        location TEXT,\n"
            "        start_at TEXT,\n"
            "        end_at TEXT,\n"
            "        due_at TEXT,\n"
            "        timezone TEXT,\n"
            "        all_day INTEGER NOT NULL DEFAULT 0,\n"
            "        status TEXT NOT NULL DEFAULT 'confirmed',\n"
            "        local_tags_json TEXT NOT NULL DEFAULT '[]',\n"
            "        metadata_json TEXT NOT NULL DEFAULT '{}',\n"
            "        external_binding_id INTEGER,\n"
            "        source_uid TEXT,\n"
            "        source_etag TEXT,\n"
            "        source_ctag TEXT,\n"
            "        source_updated_at TEXT,\n"
            "        copied_from_item_id INTEGER REFERENCES calendar_items(id) ON DELETE SET NULL,\n"
            "        linked_projection_type TEXT,\n"
            "        linked_projection_id TEXT,\n"
            "        deleted_at TEXT,\n"
            "        remote_deleted_at TEXT,\n"
            "        created_at TEXT NOT NULL,\n"
            "        updated_at TEXT NOT NULL\n"
            "    )",
            "CREATE TABLE calendar_links (\n"
            "        id INTEGER PRIMARY KEY AUTOINCREMENT,\n"
            "        calendar_item_id INTEGER NOT NULL REFERENCES calendar_items(id) ON DELETE CASCADE,\n"
            "        target_type TEXT NOT NULL,\n"
            "        target_id TEXT NOT NULL,\n"
            "        label TEXT,\n"
            "        url TEXT,\n"
            "        metadata_json TEXT NOT NULL DEFAULT '{}',\n"
            "        created_at TEXT NOT NULL,\n"
            "        updated_at TEXT NOT NULL\n"
            "    )",
            "CREATE TABLE calendar_memberships (\n"
            "        id INTEGER PRIMARY KEY AUTOINCREMENT,\n"
            "        calendar_id INTEGER NOT NULL REFERENCES calendars(id) ON DELETE CASCADE,\n"
            "        principal_type TEXT NOT NULL,\n"
            "        principal_id TEXT NOT NULL,\n"
            "        role TEXT NOT NULL,\n"
            "        created_at TEXT NOT NULL,\n"
            "        updated_at TEXT NOT NULL,\n"
            "        UNIQUE(calendar_id, principal_type, principal_id)\n"
            "    )",
            "CREATE TABLE calendar_recurrences (\n"
            "        id INTEGER PRIMARY KEY AUTOINCREMENT,\n"
            "        calendar_item_id INTEGER NOT NULL UNIQUE REFERENCES calendar_items(id) ON DELETE CASCADE,\n"
            "        rrule TEXT,\n"
            "        rdate_json TEXT,\n"
            "        exdate_json TEXT,\n"
            "        timezone TEXT,\n"
            "        created_at TEXT NOT NULL,\n"
            "        updated_at TEXT NOT NULL\n"
            "    )",
            "CREATE TABLE calendars (\n"
            "        id INTEGER PRIMARY KEY AUTOINCREMENT,\n"
            "        tenant_id TEXT NOT NULL DEFAULT 'local',\n"
            "        owner_user_id INTEGER NOT NULL DEFAULT 1,\n"
            "        org_id INTEGER,\n"
            "        name TEXT NOT NULL,\n"
            "        description TEXT,\n"
            "        color TEXT,\n"
            "        timezone TEXT NOT NULL DEFAULT 'UTC',\n"
            "        visibility TEXT NOT NULL DEFAULT 'private',\n"
            "        default_reminder_policy_json TEXT,\n"
            "        rbac_policy_ref TEXT,\n"
            "        archived_at TEXT,\n"
            "        created_at TEXT NOT NULL,\n"
            "        updated_at TEXT NOT NULL\n"
            "    )",
            "CREATE TABLE local_calendar_schema_meta (\n        key TEXT PRIMARY KEY,\n        value TEXT NOT NULL\n    )",
            "CREATE TABLE sqlite_sequence(name,seq)",
        ),
    ),
    (
        2,
        (
            "CREATE INDEX idx_calendar_annotations_item\n        ON calendar_annotations(calendar_item_id, deleted_at, id)\n    ",
            "CREATE INDEX idx_calendar_items_calendar_window\n"
            "        ON calendar_items(calendar_id, deleted_at, remote_deleted_at, start_at, due_at)\n"
            "    ",
            "CREATE INDEX idx_calendar_items_copied_from\n        ON calendar_items(copied_from_item_id)\n    ",
            "CREATE INDEX idx_calendar_links_item\n        ON calendar_links(calendar_item_id, id)\n    ",
            "CREATE INDEX idx_calendar_links_target\n        ON calendar_links(target_type, target_id)\n    ",
            "CREATE INDEX idx_calendar_memberships_calendar\n        ON calendar_memberships(calendar_id, id)\n    ",
            "CREATE INDEX idx_calendar_sync_events_binding\n        ON calendar_sync_events(binding_id, id DESC)\n    ",
            "CREATE INDEX idx_calendars_owner_active\n        ON calendars(tenant_id, owner_user_id, archived_at, id)\n    ",
            "CREATE INDEX idx_external_calendar_accounts_owner\n"
            "        ON external_calendar_accounts(tenant_id, user_id, deleted_at, id)\n"
            "    ",
            "CREATE INDEX idx_external_calendar_bindings_account\n"
            "        ON external_calendar_bindings(account_id, deleted_at, id)\n"
            "    ",
            "CREATE INDEX idx_external_calendar_bindings_calendar\n"
            "        ON external_calendar_bindings(calendar_id, deleted_at, id)\n"
            "    ",
            "CREATE UNIQUE INDEX ux_calendar_annotations_tag_overlay\n"
            "        ON calendar_annotations(calendar_item_id, author_user_id)\n"
            "        WHERE body = '' AND deleted_at IS NULL\n"
            "    ",
            "CREATE UNIQUE INDEX ux_calendar_items_external_source\n"
            "        ON calendar_items(external_binding_id, source_uid)\n"
            "        WHERE external_binding_id IS NOT NULL AND source_uid IS NOT NULL\n"
            "    ",
            "CREATE UNIQUE INDEX ux_external_calendar_bindings_active\n"
            "        ON external_calendar_bindings(account_id, calendar_id, remote_calendar_id)\n"
            "        WHERE deleted_at IS NULL\n"
            "    ",
            "CREATE TABLE calendar_annotations (\n"
            "        id INTEGER PRIMARY KEY AUTOINCREMENT,\n"
            "        calendar_item_id INTEGER NOT NULL REFERENCES calendar_items(id) ON DELETE CASCADE,\n"
            "        author_user_id INTEGER NOT NULL,\n"
            "        body TEXT NOT NULL,\n"
            "        tags_json TEXT NOT NULL DEFAULT '[]',\n"
            "        deleted_at TEXT,\n"
            "        created_at TEXT NOT NULL,\n"
            "        updated_at TEXT NOT NULL\n"
            "    )",
            "CREATE TABLE calendar_items (\n"
            "        id INTEGER PRIMARY KEY AUTOINCREMENT,\n"
            "        calendar_id INTEGER NOT NULL REFERENCES calendars(id) ON DELETE CASCADE,\n"
            "        kind TEXT NOT NULL CHECK (kind IN ('event', 'todo')),\n"
            "        source_owner TEXT NOT NULL DEFAULT 'tldw',\n"
            "        provider_owned INTEGER NOT NULL DEFAULT 0,\n"
            "        title TEXT NOT NULL,\n"
            "        description TEXT,\n"
            "        location TEXT,\n"
            "        start_at TEXT,\n"
            "        end_at TEXT,\n"
            "        due_at TEXT,\n"
            "        timezone TEXT,\n"
            "        all_day INTEGER NOT NULL DEFAULT 0,\n"
            "        status TEXT NOT NULL DEFAULT 'confirmed',\n"
            "        local_tags_json TEXT NOT NULL DEFAULT '[]',\n"
            "        metadata_json TEXT NOT NULL DEFAULT '{}',\n"
            "        external_binding_id INTEGER,\n"
            "        source_uid TEXT,\n"
            "        source_etag TEXT,\n"
            "        source_ctag TEXT,\n"
            "        source_updated_at TEXT,\n"
            "        copied_from_item_id INTEGER REFERENCES calendar_items(id) ON DELETE SET NULL,\n"
            "        linked_projection_type TEXT,\n"
            "        linked_projection_id TEXT,\n"
            "        deleted_at TEXT,\n"
            "        remote_deleted_at TEXT,\n"
            "        created_at TEXT NOT NULL,\n"
            "        updated_at TEXT NOT NULL\n"
            "    )",
            "CREATE TABLE calendar_links (\n"
            "        id INTEGER PRIMARY KEY AUTOINCREMENT,\n"
            "        calendar_item_id INTEGER NOT NULL REFERENCES calendar_items(id) ON DELETE CASCADE,\n"
            "        target_type TEXT NOT NULL,\n"
            "        target_id TEXT NOT NULL,\n"
            "        label TEXT,\n"
            "        url TEXT,\n"
            "        metadata_json TEXT NOT NULL DEFAULT '{}',\n"
            "        created_at TEXT NOT NULL,\n"
            "        updated_at TEXT NOT NULL\n"
            "    )",
            "CREATE TABLE calendar_memberships (\n"
            "        id INTEGER PRIMARY KEY AUTOINCREMENT,\n"
            "        calendar_id INTEGER NOT NULL REFERENCES calendars(id) ON DELETE CASCADE,\n"
            "        principal_type TEXT NOT NULL,\n"
            "        principal_id TEXT NOT NULL,\n"
            "        role TEXT NOT NULL,\n"
            "        created_at TEXT NOT NULL,\n"
            "        updated_at TEXT NOT NULL,\n"
            "        UNIQUE(calendar_id, principal_type, principal_id)\n"
            "    )",
            "CREATE TABLE calendar_recurrences (\n"
            "        id INTEGER PRIMARY KEY AUTOINCREMENT,\n"
            "        calendar_item_id INTEGER NOT NULL UNIQUE REFERENCES calendar_items(id) ON DELETE CASCADE,\n"
            "        rrule TEXT,\n"
            "        rdate_json TEXT,\n"
            "        exdate_json TEXT,\n"
            "        timezone TEXT,\n"
            "        created_at TEXT NOT NULL,\n"
            "        updated_at TEXT NOT NULL\n"
            "    )",
            "CREATE TABLE calendar_sync_events (\n"
            "        id INTEGER PRIMARY KEY AUTOINCREMENT,\n"
            "        binding_id INTEGER REFERENCES external_calendar_bindings(id) ON DELETE CASCADE,\n"
            "        account_id INTEGER REFERENCES external_calendar_accounts(id) ON DELETE CASCADE,\n"
            "        event_type TEXT NOT NULL,\n"
            "        status TEXT NOT NULL,\n"
            "        started_at TEXT,\n"
            "        finished_at TEXT,\n"
            "        items_seen INTEGER NOT NULL DEFAULT 0,\n"
            "        items_upserted INTEGER NOT NULL DEFAULT 0,\n"
            "        items_tombstoned INTEGER NOT NULL DEFAULT 0,\n"
            "        error_message TEXT,\n"
            "        metadata_json TEXT,\n"
            "        created_at TEXT NOT NULL\n"
            "    )",
            "CREATE TABLE calendars (\n"
            "        id INTEGER PRIMARY KEY AUTOINCREMENT,\n"
            "        tenant_id TEXT NOT NULL DEFAULT 'local',\n"
            "        owner_user_id INTEGER NOT NULL DEFAULT 1,\n"
            "        org_id INTEGER,\n"
            "        name TEXT NOT NULL,\n"
            "        description TEXT,\n"
            "        color TEXT,\n"
            "        timezone TEXT NOT NULL DEFAULT 'UTC',\n"
            "        visibility TEXT NOT NULL DEFAULT 'private',\n"
            "        default_reminder_policy_json TEXT,\n"
            "        rbac_policy_ref TEXT,\n"
            "        archived_at TEXT,\n"
            "        created_at TEXT NOT NULL,\n"
            "        updated_at TEXT NOT NULL\n"
            "    )",
            "CREATE TABLE external_calendar_accounts (\n"
            "        id INTEGER PRIMARY KEY AUTOINCREMENT,\n"
            "        tenant_id TEXT NOT NULL DEFAULT 'local',\n"
            "        user_id INTEGER NOT NULL DEFAULT 1,\n"
            "        provider TEXT NOT NULL,\n"
            "        display_name TEXT NOT NULL,\n"
            "        server_url TEXT NOT NULL,\n"
            "        username TEXT,\n"
            "        secret_ref TEXT,\n"
            "        account_metadata_json TEXT NOT NULL DEFAULT '{}',\n"
            "        status TEXT NOT NULL DEFAULT 'active',\n"
            "        revoked_at TEXT,\n"
            "        deleted_at TEXT,\n"
            "        created_at TEXT NOT NULL,\n"
            "        updated_at TEXT NOT NULL\n"
            "    )",
            "CREATE TABLE external_calendar_bindings (\n"
            "        id INTEGER PRIMARY KEY AUTOINCREMENT,\n"
            "        account_id INTEGER NOT NULL REFERENCES external_calendar_accounts(id) ON DELETE CASCADE,\n"
            "        calendar_id INTEGER NOT NULL REFERENCES calendars(id) ON DELETE CASCADE,\n"
            "        remote_calendar_id TEXT NOT NULL,\n"
            "        remote_display_name TEXT,\n"
            "        sync_enabled INTEGER NOT NULL DEFAULT 1,\n"
            "        sync_interval_minutes INTEGER,\n"
            "        lookback_days INTEGER NOT NULL DEFAULT 90,\n"
            "        lookahead_days INTEGER NOT NULL DEFAULT 365,\n"
            "        provider_capabilities_json TEXT,\n"
            "        sync_cursor TEXT,\n"
            "        last_sync_at TEXT,\n"
            "        next_scan_at TEXT,\n"
            "        last_error TEXT,\n"
            "        disabled_at TEXT,\n"
            "        deleted_at TEXT,\n"
            "        created_at TEXT NOT NULL,\n"
            "        updated_at TEXT NOT NULL\n"
            "    )",
            "CREATE TABLE local_calendar_schema_meta (\n        key TEXT PRIMARY KEY,\n        value TEXT NOT NULL\n    )",
            "CREATE TABLE sqlite_sequence(name,seq)",
        ),
    ),
)


class _CalendarAdapter(_SQLiteDeclaration):
    def validate(self, candidate: Path) -> tuple[str, ...]:
        from tldw_chatbook.DB.private_sqlite import connect_private_sqlite

        try:
            with closing(
                connect_private_sqlite(
                    "recovery.operations.calendar", candidate, read_only=True
                )
            ) as connection:
                return _validate_sqlite(
                    connection,
                    self.versions,
                    self.schemas,
                    version_query="SELECT CAST(value AS INTEGER) FROM local_calendar_schema_meta WHERE key='schema_version'",
                )
        except (OSError, ValueError, sqlite3.Error, TypeError):
            return ("operational_validation_unavailable",)

    def capture(self, item: StorageItem, destination: Path, cancel: Event) -> None:
        from tldw_chatbook.DB.private_sqlite import copy_private_sqlite

        with _checked_capture(
            self.owner_id, item, destination, cancel, self.validate
        ) as guard:
            copy_private_sqlite(
                "recovery.operations.calendar",
                item.path,
                destination,
                progress_guard=guard,
            )


def recovery_adapters() -> tuple[OwnerAdapter, ...]:
    return (
        _CalendarAdapter(
            "calendar.local",
            None,
            "tldw_chatbook_calendar.db",
            (1, 2),
            _SCHEMA,
            optional_default=True,
        ),
    )
