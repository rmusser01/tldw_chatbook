"""Installed operational SQLite policies; imports never open runtime stores.

Current physical catalogs were captured from actual installed constructors at
dev a3142cb35 during merge qualification. Historical layouts are not qualified by relabeling their version.
Imported history stays inert; activation consumers must allocate fresh live claims.
"""

import sqlite3
from contextlib import closing
from functools import cache
from pathlib import Path
from threading import Event
from typing import Mapping

from tldw_chatbook.Backup_Recovery.models import (
    OwnerAdapter,
    SchemaPolicy,
    StorageItem,
    discovery_context,
    storage_logical_id,
)
from tldw_chatbook.Backup_Recovery.profile_paths import database_path, user_data_dir
from tldw_chatbook.DB.recovery_core_schema import _installed_schema_order
from tldw_chatbook.DB.recovery_sqlite import (
    _SQLiteDeclaration,
    _checked_capture,
    _validate_sqlite,
)
from tldw_chatbook.DB.recovery_workflow_schema import (
    WORKFLOW_MIGRATION,
    _migrate_installed_catalog,
    workflow_catalog,
)


def _sqlite_inventory_status(
    config, path, *, owner, setting_name=None, optional_default=False
):
    """Recognize observable absence only for an explicitly optional default.

    This cannot prove historical never-use after all deletion evidence is gone.
    Existing files, explicit selectors and residual SQLite state are never unused.
    """
    from tldw_chatbook.Backup_Recovery.file_inventory import _inventory_root
    from tldw_chatbook.Backup_Recovery.profile_paths import (
        DATABASE_PATHS,
        custom_database_input,
        setting,
    )

    item = _inventory_root(path, owner=owner, external=False)
    if item.status != "unused":
        return "unsupported" if item.status == "included_directory" else item.status
    if not optional_default:
        return "missing_required"
    if setting_name:
        row = next(row for row in DATABASE_PATHS if row[1] == setting_name)
        legacy = "~/.local/share/tldw_cli/" + row[3] if row[3] else None
        if (
            custom_database_input(setting(config, "database", setting_name), legacy)
            is not None
        ):
            return "missing_required"
    suffixes = ("-wal", "-shm", "-journal")
    if owner in {"tts.profile_store", "tts.references"}:
        suffixes += (".lock",)
    for suffix in suffixes:
        sidecar = _inventory_root(Path(str(path) + suffix), owner=owner, external=False)
        if sidecar.status != "unused":
            return "missing_required" if sidecar.status == "included" else "unavailable"
    return "unused"


def _discover_sqlite_declaration(
    declaration: _SQLiteDeclaration, config: Mapping[str, object]
) -> tuple[StorageItem, ...]:
    context = discovery_context(config)
    if declaration.setting_name:
        path = database_path(config, declaration.setting_name)
    elif declaration.owner_id == "db.agent_runs":
        path = database_path(config, "chachanotes_db_path").parent / declaration.leaf
    else:
        path = user_data_dir(config) / declaration.leaf
    status = _sqlite_inventory_status(
        config,
        path,
        owner=declaration.owner_id,
        setting_name=declaration.setting_name,
        optional_default=declaration.optional_default,
    )
    return (
        StorageItem(
            declaration.owner_id,
            storage_logical_id(context, declaration.owner_id),
            path,
            status,
            tuple(
                storage_logical_id(context, owner)
                for owner in ("config",) + declaration.dependencies
            ),
        ),
    )


_WORKSPACES_BASE_SCHEMA = (
    (
        8,
        (
            "CREATE INDEX idx_research_quick_note_receipts_owner\nON research_quick_note_receipts (\n    workspace_id,\n    local_user_id,\n    operation_kind,\n    canonical_note_id\n)",
            "CREATE INDEX idx_research_quick_note_receipts_reconcile\nON research_quick_note_receipts (\n    local_user_id,\n    state,\n    next_retry_at,\n    lease_expires_at,\n    updated_at,\n    receipt_id\n)",
            "CREATE INDEX idx_research_source_operations_incomplete\nON research_source_operations (\n    catalog_status,\n    association_status,\n    readiness_status,\n    created_at,\n    operation_id\n)",
            "CREATE UNIQUE INDEX idx_workspace_records_name_ci\n                ON workspace_records (lower(name)) WHERE archived = 0\n                ",
            "CREATE TABLE research_quick_note_receipts (\n    receipt_id TEXT PRIMARY KEY CHECK (length(trim(receipt_id)) BETWEEN 1 AND 1024),\n    data_source TEXT NOT NULL DEFAULT 'local' CHECK (data_source = 'local'),\n    server_profile_id TEXT NOT NULL DEFAULT '' CHECK (server_profile_id = ''),\n    principal_id TEXT NOT NULL DEFAULT '' CHECK (principal_id = ''),\n    workspace_id TEXT NOT NULL CHECK (length(trim(workspace_id)) BETWEEN 1 AND 1024),\n    local_user_id TEXT NOT NULL CHECK (length(trim(local_user_id)) BETWEEN 1 AND 1024),\n    operation_token TEXT NOT NULL CHECK (length(trim(operation_token)) BETWEEN 1 AND 1024),\n    operation_kind TEXT NOT NULL CHECK (operation_kind IN ('create', 'delete')),\n    canonical_note_id TEXT NOT NULL CHECK (length(trim(canonical_note_id)) BETWEEN 1 AND 1024),\n    owner_proof TEXT NOT NULL CHECK (length(trim(owner_proof)) BETWEEN 32 AND 256),\n    lease_token TEXT NOT NULL CHECK (length(trim(lease_token)) BETWEEN 32 AND 256),\n    lease_expires_at TEXT NOT NULL CHECK (length(trim(lease_expires_at)) BETWEEN 1 AND 128),\n    abandon_after TEXT NOT NULL CHECK (length(trim(abandon_after)) BETWEEN 1 AND 128),\n    expected_version INTEGER DEFAULT NULL CHECK (\n        (operation_kind = 'create' AND expected_version IS NULL)\n        OR\n        (operation_kind = 'delete'\n         AND expected_version IS NOT NULL\n         AND expected_version >= 1)\n    ),\n    state TEXT NOT NULL DEFAULT 'pending' CHECK (\n        state IN ('pending', 'owner_committed', 'projection_committed', 'blocked')\n    ),\n    revision INTEGER NOT NULL DEFAULT 1 CHECK (\n        (state = 'pending' AND revision >= 1)\n        OR (state = 'owner_committed' AND revision >= 2)\n        OR (state = 'projection_committed' AND revision >= 3)\n        OR (state = 'blocked' AND revision >= 2)\n    ),\n    failure_count INTEGER NOT NULL DEFAULT 0 CHECK (failure_count BETWEEN 0 AND 3),\n    next_retry_at TEXT NOT NULL CHECK (length(trim(next_retry_at)) BETWEEN 1 AND 128),\n    blocked_reason_code TEXT NOT NULL DEFAULT '' CHECK (\n        blocked_reason_code IN (\n            '', 'proof_mismatch', 'owner_conflict', 'owner_missing',\n            'owner_unavailable', 'registry_failure'\n        )\n    ),\n    created_at TEXT NOT NULL CHECK (length(trim(created_at)) BETWEEN 1 AND 128),\n    updated_at TEXT NOT NULL CHECK (length(trim(updated_at)) BETWEEN 1 AND 128),\n    CHECK (state <> 'blocked' OR blocked_reason_code <> ''),\n    CHECK (\n        julianday(created_at) IS NOT NULL\n        AND julianday(updated_at) IS NOT NULL\n        AND julianday(lease_expires_at) IS NOT NULL\n        AND julianday(abandon_after) IS NOT NULL\n        AND julianday(next_retry_at) IS NOT NULL\n        AND julianday(updated_at) >= julianday(created_at)\n        AND julianday(lease_expires_at) >= julianday(created_at)\n        AND julianday(abandon_after) >= julianday(created_at)\n        AND julianday(next_retry_at) >= julianday(created_at)\n    ),\n    FOREIGN KEY(workspace_id)\n        REFERENCES workspace_records(workspace_id)\n        ON DELETE CASCADE,\n    UNIQUE(\n        data_source, server_profile_id, principal_id, workspace_id,\n        local_user_id, operation_token, operation_kind\n    )\n)",
            "CREATE TABLE research_source_operations (\n    operation_id TEXT PRIMARY KEY,\n    idempotency_key TEXT NOT NULL UNIQUE,\n    data_source TEXT NOT NULL CHECK (data_source IN ('local', 'server')),\n    server_profile_id TEXT NOT NULL DEFAULT '',\n    principal_id TEXT NOT NULL DEFAULT '',\n    workspace_id TEXT NOT NULL,\n    ingest_job_id TEXT NOT NULL DEFAULT '',\n    canonical_item_type TEXT NOT NULL CHECK (\n        canonical_item_type IN ('local_library', 'server_media')\n    ),\n    canonical_item_id TEXT NOT NULL DEFAULT '',\n    workspace_source_id TEXT NOT NULL DEFAULT '',\n    desired_selected INTEGER NOT NULL DEFAULT 1 CHECK (desired_selected IN (0, 1)),\n    catalog_status TEXT NOT NULL DEFAULT 'pending' CHECK (\n        catalog_status IN ('pending', 'in_progress', 'succeeded', 'failed')\n    ),\n    association_status TEXT NOT NULL DEFAULT 'pending' CHECK (\n        association_status IN ('pending', 'in_progress', 'succeeded', 'failed')\n    ),\n    readiness_status TEXT NOT NULL DEFAULT 'pending' CHECK (\n        readiness_status IN ('pending', 'in_progress', 'succeeded', 'failed')\n    ),\n    error_stage TEXT DEFAULT NULL CHECK (\n        error_stage IS NULL OR error_stage IN ('catalog', 'association', 'readiness')\n    ),\n    error_code TEXT NOT NULL DEFAULT '',\n    error_message TEXT NOT NULL DEFAULT '',\n    revision INTEGER NOT NULL DEFAULT 1 CHECK (revision >= 1),\n    created_at TEXT NOT NULL,\n    updated_at TEXT NOT NULL,\n    CHECK (\n        (data_source = 'local'\n         AND server_profile_id = ''\n         AND principal_id = ''\n         AND canonical_item_type = 'local_library')\n        OR\n        (data_source = 'server'\n         AND server_profile_id <> ''\n         AND canonical_item_type = 'server_media')\n    )\n)",
            "CREATE TABLE schema_version (\n                    version INTEGER PRIMARY KEY NOT NULL\n                )",
            "CREATE TABLE workspace_agent_backfill (\n                    key TEXT PRIMARY KEY,\n                    completed_at TEXT NOT NULL\n                )",
            "CREATE TABLE workspace_change_review (\n                    workspace_id TEXT PRIMARY KEY,\n                    enabled INTEGER NOT NULL,\n                    updated_at TEXT NOT NULL,\n                    FOREIGN KEY(workspace_id)\n                        REFERENCES workspace_records(workspace_id)\n                        ON DELETE CASCADE\n                )",
            "CREATE TABLE workspace_handoff_audit (\n                    audit_id TEXT PRIMARY KEY,\n                    workspace_id TEXT NOT NULL,\n                    direction TEXT NOT NULL,\n                    status TEXT NOT NULL,\n                    summary TEXT NOT NULL DEFAULT '',\n                    manifest_json TEXT NOT NULL DEFAULT '{}',\n                    created_at TEXT NOT NULL,\n                    FOREIGN KEY(workspace_id)\n                        REFERENCES workspace_records(workspace_id)\n                        ON DELETE CASCADE\n                )",
            "CREATE TABLE workspace_memberships (\n                    membership_id TEXT PRIMARY KEY,\n                    workspace_id TEXT NOT NULL,\n                    item_type TEXT NOT NULL,\n                    item_id TEXT NOT NULL,\n                    role TEXT NOT NULL DEFAULT 'source',\n                    transfer_policy TEXT NOT NULL,\n                    title TEXT NOT NULL DEFAULT '',\n                    created_at TEXT NOT NULL,\n                    FOREIGN KEY(workspace_id)\n                        REFERENCES workspace_records(workspace_id)\n                        ON DELETE CASCADE,\n                    UNIQUE(workspace_id, item_type, item_id, role)\n                )",
            "CREATE TABLE workspace_rag_scopes (\n                    workspace_id TEXT PRIMARY KEY,\n                    payload TEXT NOT NULL,\n                    updated_at TEXT NOT NULL,\n                    FOREIGN KEY(workspace_id)\n                        REFERENCES workspace_records(workspace_id)\n                        ON DELETE CASCADE\n                )",
            "CREATE TABLE workspace_records (\n                    workspace_id TEXT PRIMARY KEY,\n                    name TEXT NOT NULL,\n                    description TEXT NOT NULL DEFAULT '',\n                    authority TEXT NOT NULL,\n                    sync_status TEXT NOT NULL,\n                    active INTEGER NOT NULL DEFAULT 0,\n                    archived INTEGER NOT NULL DEFAULT 0,\n                    created_at TEXT NOT NULL,\n                    updated_at TEXT NOT NULL\n                , assistant_defaults TEXT, assistant_defaults_explicit_none INTEGER NOT NULL DEFAULT 0 CHECK (assistant_defaults_explicit_none IN (0, 1)))",
            "CREATE TABLE workspace_runtime_bindings (\n                    binding_id TEXT PRIMARY KEY,\n                    workspace_id TEXT NOT NULL,\n                    binding_kind TEXT NOT NULL,\n                    label TEXT NOT NULL,\n                    locator TEXT NOT NULL,\n                    status TEXT NOT NULL,\n                    metadata_json TEXT NOT NULL DEFAULT '{}',\n                    created_at TEXT NOT NULL,\n                    updated_at TEXT NOT NULL,\n                    FOREIGN KEY(workspace_id)\n                        REFERENCES workspace_records(workspace_id)\n                        ON DELETE CASCADE\n                )",
        ),
    ),
)


_WORKSPACES_BASE_SCHEMA += (
    (
        9,
        (
            "CREATE INDEX idx_research_quick_note_receipts_owner\nON research_quick_note_receipts (\n    workspace_id,\n    local_user_id,\n    operation_kind,\n    canonical_note_id\n)",
            "CREATE INDEX idx_research_quick_note_receipts_reconcile\nON research_quick_note_receipts (\n    local_user_id,\n    state,\n    next_retry_at,\n    lease_expires_at,\n    updated_at,\n    receipt_id\n)",
            "CREATE INDEX idx_research_source_operations_incomplete\nON research_source_operations (\n    catalog_status,\n    association_status,\n    readiness_status,\n    created_at,\n    operation_id\n)",
            "CREATE UNIQUE INDEX idx_workspace_records_name_ci\n                ON workspace_records (lower(name)) WHERE archived = 0\n                ",
            "CREATE TABLE research_quick_note_receipts (\n    receipt_id TEXT PRIMARY KEY CHECK (length(trim(receipt_id)) BETWEEN 1 AND 1024),\n    data_source TEXT NOT NULL DEFAULT 'local' CHECK (data_source = 'local'),\n    server_profile_id TEXT NOT NULL DEFAULT '' CHECK (server_profile_id = ''),\n    principal_id TEXT NOT NULL DEFAULT '' CHECK (principal_id = ''),\n    workspace_id TEXT NOT NULL CHECK (length(trim(workspace_id)) BETWEEN 1 AND 1024),\n    local_user_id TEXT NOT NULL CHECK (length(trim(local_user_id)) BETWEEN 1 AND 1024),\n    operation_token TEXT NOT NULL CHECK (length(trim(operation_token)) BETWEEN 1 AND 1024),\n    operation_kind TEXT NOT NULL CHECK (operation_kind IN ('create', 'delete')),\n    canonical_note_id TEXT NOT NULL CHECK (length(trim(canonical_note_id)) BETWEEN 1 AND 1024),\n    owner_proof TEXT NOT NULL CHECK (length(trim(owner_proof)) BETWEEN 32 AND 256),\n    lease_token TEXT NOT NULL CHECK (length(trim(lease_token)) BETWEEN 32 AND 256),\n    lease_expires_at TEXT NOT NULL CHECK (length(trim(lease_expires_at)) BETWEEN 1 AND 128),\n    abandon_after TEXT NOT NULL CHECK (length(trim(abandon_after)) BETWEEN 1 AND 128),\n    expected_version INTEGER DEFAULT NULL CHECK (\n        (operation_kind = 'create' AND expected_version IS NULL)\n        OR\n        (operation_kind = 'delete'\n         AND expected_version IS NOT NULL\n         AND expected_version >= 1)\n    ),\n    state TEXT NOT NULL DEFAULT 'pending' CHECK (\n        state IN ('pending', 'owner_committed', 'projection_committed', 'blocked')\n    ),\n    revision INTEGER NOT NULL DEFAULT 1 CHECK (\n        (state = 'pending' AND revision >= 1)\n        OR (state = 'owner_committed' AND revision >= 2)\n        OR (state = 'projection_committed' AND revision >= 3)\n        OR (state = 'blocked' AND revision >= 2)\n    ),\n    failure_count INTEGER NOT NULL DEFAULT 0 CHECK (failure_count BETWEEN 0 AND 3),\n    next_retry_at TEXT NOT NULL CHECK (length(trim(next_retry_at)) BETWEEN 1 AND 128),\n    blocked_reason_code TEXT NOT NULL DEFAULT '' CHECK (\n        blocked_reason_code IN (\n            '', 'proof_mismatch', 'owner_conflict', 'owner_missing',\n            'owner_unavailable', 'registry_failure'\n        )\n    ),\n    created_at TEXT NOT NULL CHECK (length(trim(created_at)) BETWEEN 1 AND 128),\n    updated_at TEXT NOT NULL CHECK (length(trim(updated_at)) BETWEEN 1 AND 128),\n    CHECK (state <> 'blocked' OR blocked_reason_code <> ''),\n    CHECK (\n        julianday(created_at) IS NOT NULL\n        AND julianday(updated_at) IS NOT NULL\n        AND julianday(lease_expires_at) IS NOT NULL\n        AND julianday(abandon_after) IS NOT NULL\n        AND julianday(next_retry_at) IS NOT NULL\n        AND julianday(updated_at) >= julianday(created_at)\n        AND julianday(lease_expires_at) >= julianday(created_at)\n        AND julianday(abandon_after) >= julianday(created_at)\n        AND julianday(next_retry_at) >= julianday(created_at)\n    ),\n    FOREIGN KEY(workspace_id)\n        REFERENCES workspace_records(workspace_id)\n        ON DELETE CASCADE,\n    UNIQUE(\n        data_source, server_profile_id, principal_id, workspace_id,\n        local_user_id, operation_token, operation_kind\n    )\n)",
            "CREATE TABLE research_source_operations (\n    operation_id TEXT PRIMARY KEY,\n    idempotency_key TEXT NOT NULL UNIQUE,\n    data_source TEXT NOT NULL CHECK (data_source IN ('local', 'server')),\n    server_profile_id TEXT NOT NULL DEFAULT '',\n    principal_id TEXT NOT NULL DEFAULT '',\n    workspace_id TEXT NOT NULL,\n    ingest_job_id TEXT NOT NULL DEFAULT '',\n    canonical_item_type TEXT NOT NULL CHECK (\n        canonical_item_type IN ('local_library', 'server_media')\n    ),\n    canonical_item_id TEXT NOT NULL DEFAULT '',\n    workspace_source_id TEXT NOT NULL DEFAULT '',\n    desired_selected INTEGER NOT NULL DEFAULT 1 CHECK (desired_selected IN (0, 1)),\n    catalog_status TEXT NOT NULL DEFAULT 'pending' CHECK (\n        catalog_status IN ('pending', 'in_progress', 'succeeded', 'failed')\n    ),\n    association_status TEXT NOT NULL DEFAULT 'pending' CHECK (\n        association_status IN ('pending', 'in_progress', 'succeeded', 'failed')\n    ),\n    readiness_status TEXT NOT NULL DEFAULT 'pending' CHECK (\n        readiness_status IN ('pending', 'in_progress', 'succeeded', 'failed')\n    ),\n    error_stage TEXT DEFAULT NULL CHECK (\n        error_stage IS NULL OR error_stage IN ('catalog', 'association', 'readiness')\n    ),\n    error_code TEXT NOT NULL DEFAULT '',\n    error_message TEXT NOT NULL DEFAULT '',\n    revision INTEGER NOT NULL DEFAULT 1 CHECK (revision >= 1),\n    created_at TEXT NOT NULL,\n    updated_at TEXT NOT NULL,\n    CHECK (\n        (data_source = 'local'\n         AND server_profile_id = ''\n         AND principal_id = ''\n         AND canonical_item_type = 'local_library')\n        OR\n        (data_source = 'server'\n         AND server_profile_id <> ''\n         AND canonical_item_type = 'server_media')\n    )\n)",
            "CREATE TABLE schema_version (\n                    version INTEGER PRIMARY KEY NOT NULL\n                )",
            "CREATE TABLE workspace_agent_backfill (\n                    key TEXT PRIMARY KEY,\n                    completed_at TEXT NOT NULL\n                )",
            "CREATE TABLE workspace_binding_authority (binding_id TEXT PRIMARY KEY, revision INTEGER NOT NULL CHECK (typeof(revision) = 'integer' AND revision > 0))",
            "CREATE TABLE workspace_change_review (\n                    workspace_id TEXT PRIMARY KEY,\n                    enabled INTEGER NOT NULL,\n                    updated_at TEXT NOT NULL,\n                    FOREIGN KEY(workspace_id)\n                        REFERENCES workspace_records(workspace_id)\n                        ON DELETE CASCADE\n                )",
            "CREATE TABLE workspace_handoff_audit (\n                    audit_id TEXT PRIMARY KEY,\n                    workspace_id TEXT NOT NULL,\n                    direction TEXT NOT NULL,\n                    status TEXT NOT NULL,\n                    summary TEXT NOT NULL DEFAULT '',\n                    manifest_json TEXT NOT NULL DEFAULT '{}',\n                    created_at TEXT NOT NULL,\n                    FOREIGN KEY(workspace_id)\n                        REFERENCES workspace_records(workspace_id)\n                        ON DELETE CASCADE\n                )",
            "CREATE TABLE workspace_memberships (\n                    membership_id TEXT PRIMARY KEY,\n                    workspace_id TEXT NOT NULL,\n                    item_type TEXT NOT NULL,\n                    item_id TEXT NOT NULL,\n                    role TEXT NOT NULL DEFAULT 'source',\n                    transfer_policy TEXT NOT NULL,\n                    title TEXT NOT NULL DEFAULT '',\n                    created_at TEXT NOT NULL,\n                    FOREIGN KEY(workspace_id)\n                        REFERENCES workspace_records(workspace_id)\n                        ON DELETE CASCADE,\n                    UNIQUE(workspace_id, item_type, item_id, role)\n                )",
            "CREATE TABLE workspace_rag_scopes (\n                    workspace_id TEXT PRIMARY KEY,\n                    payload TEXT NOT NULL,\n                    updated_at TEXT NOT NULL,\n                    FOREIGN KEY(workspace_id)\n                        REFERENCES workspace_records(workspace_id)\n                        ON DELETE CASCADE\n                )",
            "CREATE TABLE workspace_records (\n                    workspace_id TEXT PRIMARY KEY,\n                    name TEXT NOT NULL,\n                    description TEXT NOT NULL DEFAULT '',\n                    authority TEXT NOT NULL,\n                    sync_status TEXT NOT NULL,\n                    active INTEGER NOT NULL DEFAULT 0,\n                    archived INTEGER NOT NULL DEFAULT 0,\n                    created_at TEXT NOT NULL,\n                    updated_at TEXT NOT NULL\n                , assistant_defaults TEXT, assistant_defaults_explicit_none INTEGER NOT NULL DEFAULT 0 CHECK (assistant_defaults_explicit_none IN (0, 1)))",
            "CREATE TABLE workspace_runtime_bindings (\n                    binding_id TEXT PRIMARY KEY,\n                    workspace_id TEXT NOT NULL,\n                    binding_kind TEXT NOT NULL,\n                    label TEXT NOT NULL,\n                    locator TEXT NOT NULL,\n                    status TEXT NOT NULL,\n                    metadata_json TEXT NOT NULL DEFAULT '{}',\n                    created_at TEXT NOT NULL,\n                    updated_at TEXT NOT NULL,\n                    FOREIGN KEY(workspace_id)\n                        REFERENCES workspace_records(workspace_id)\n                        ON DELETE CASCADE\n                )",
            "CREATE TRIGGER workspace_binding_authority_delete AFTER DELETE ON workspace_runtime_bindings BEGIN INSERT INTO workspace_binding_authority(binding_id,revision) VALUES(OLD.binding_id,1) ON CONFLICT(binding_id) DO UPDATE SET revision=revision+1; END",
            "CREATE TRIGGER workspace_binding_authority_insert AFTER INSERT ON workspace_runtime_bindings BEGIN INSERT INTO workspace_binding_authority(binding_id,revision) VALUES(NEW.binding_id,1) ON CONFLICT(binding_id) DO UPDATE SET revision=revision+1; END",
            "CREATE TRIGGER workspace_binding_authority_update AFTER UPDATE ON workspace_runtime_bindings BEGIN INSERT INTO workspace_binding_authority(binding_id,revision) VALUES(NEW.binding_id,1) ON CONFLICT(binding_id) DO UPDATE SET revision=revision+1; END",
            "CREATE TRIGGER workspace_binding_authority_workspace AFTER UPDATE OF archived,authority ON workspace_records BEGIN UPDATE workspace_binding_authority SET revision=revision+1 WHERE binding_id IN (SELECT binding_id FROM workspace_runtime_bindings WHERE workspace_id=NEW.workspace_id); END",
        ),
    ),
)


# Exact ALTER-added v10 shape, retaining the installed v9 predecessor catalog.
_WORKSPACES_BASE_SCHEMA = (
    tuple(
        (
            10,
            tuple(
                sql[:-1]
                + ", archived_at TEXT, archive_revision INTEGER NOT NULL DEFAULT 0\n    CHECK (archive_revision >= 0))"
                if sql.startswith("CREATE TABLE workspace_records (")
                else sql
                for sql in schema
            ),
        )
        for version, schema in _WORKSPACES_BASE_SCHEMA
        if version == 9
    )
    + _WORKSPACES_BASE_SCHEMA
)


_WORKSPACES_ARCHIVE_V9_TO_V10_SQL = (
    "ALTER TABLE workspace_records ADD COLUMN archived_at TEXT",
    "ALTER TABLE workspace_records ADD COLUMN archive_revision INTEGER NOT NULL DEFAULT 0\n    CHECK (archive_revision >= 0)",
    "INSERT INTO schema_version (version) VALUES (10)",
)


@cache
def _workspace_catalog():
    """Read sync migration files only when the workspace recovery owner is needed."""
    from . import workspace_sync_migration as migrations

    steps = (
        (9, 10, _WORKSPACES_ARCHIVE_V9_TO_V10_SQL),
        (10, 11, migrations.owned_workspace_migration()),
        (11, 12, migrations.research_source_migration()),
        (12, 13, migrations.research_quick_note_migration()),
        (13, 14, migrations.research_studio_migration()),
        (14, 15, migrations.research_studio_files_migration()),
    )
    schemas = _WORKSPACES_BASE_SCHEMA
    for _, version, statements in steps[1:]:
        # Each migration ends with its schema_version write, outside the catalog.
        ddl = tuple(
            sorted(schemas[0][1] + statements[:-1], key=_installed_schema_order)
        )
        schemas = ((version, ddl), *schemas)
    return schemas, steps


class _WorkspacesAdapter(_SQLiteDeclaration):
    def schema_policy(self) -> SchemaPolicy:
        return SchemaPolicy(
            self.owner_id, self.versions, self.schemas, _workspace_catalog()[1]
        )

    def validate(self, candidate: Path) -> tuple[str, ...]:
        from tldw_chatbook.DB.private_sqlite import connect_private_sqlite

        try:
            with closing(
                connect_private_sqlite(
                    "recovery.operations.workspaces", candidate, read_only=True
                )
            ) as connection:
                return _validate_sqlite(
                    connection,
                    self.versions,
                    self.schemas,
                    version_query="SELECT MAX(version) FROM schema_version",
                )
        except (OSError, ValueError, sqlite3.Error):
            return ("operational_validation_unavailable",)

    def capture(self, item: StorageItem, destination: Path, cancel: Event) -> None:
        from tldw_chatbook.DB.private_sqlite import copy_private_sqlite

        with _checked_capture(
            self.owner_id, item, destination, cancel, self.validate
        ) as guard:
            copy_private_sqlite(
                "recovery.operations.workspaces",
                item.path,
                destination,
                progress_guard=guard,
            )


_AGENT_RUNS_SCHEMA = (
    (
        18,
        (
            "CREATE UNIQUE INDEX idx_agent_definitions_name\n                    ON agent_definitions(name) WHERE deleted = 0",
            "CREATE INDEX idx_agent_runs_conversation\n                    ON agent_runs(conversation_id)",
            "CREATE INDEX idx_agent_runs_parent\n                    ON agent_runs(parent_run_id)",
            "CREATE INDEX idx_automatic_claims_attempt\n    ON automatic_wake_claims(attempt_id)",
            "CREATE INDEX idx_automatic_reservations_chain\n    ON automatic_work_reservations(chain_id)",
            "CREATE UNIQUE INDEX idx_automatic_wake_conversation_active\n    ON automatic_wake_attempts(conversation_id) WHERE state IN ('prepared', 'accepted')",
            "CREATE INDEX idx_change_notes_pending\n                    ON change_notes(run_id) WHERE delivered_at IS NULL",
            "CREATE INDEX idx_change_snapshots_run\n                    ON change_snapshots(run_id)",
            "CREATE INDEX idx_console_activity_receipts_unseen\n                ON console_activity_receipts(created_at DESC, activity_id)\n                WHERE acknowledged_at IS NULL AND superseded_at IS NULL\n            ",
            "CREATE TABLE agent_definitions (\n                    id TEXT PRIMARY KEY,\n                    name TEXT NOT NULL,\n                    description TEXT NOT NULL DEFAULT '',\n                    instructions TEXT NOT NULL DEFAULT '',\n                    tool_allowlist TEXT NOT NULL DEFAULT '[]',\n                    model TEXT NOT NULL DEFAULT '',\n                    enabled INTEGER NOT NULL DEFAULT 1,\n                    deleted INTEGER NOT NULL DEFAULT 0,\n                    created_at TEXT NOT NULL,\n                    updated_at TEXT NOT NULL\n                )",
            "CREATE TABLE agent_run_steps (\n                    run_id TEXT NOT NULL REFERENCES agent_runs(id) ON DELETE CASCADE,\n                    seq INTEGER NOT NULL,\n                    payload TEXT NOT NULL,\n                    created_at TEXT NOT NULL,\n                    PRIMARY KEY (run_id, seq)\n                )",
            "CREATE TABLE agent_runs (\n                    id TEXT PRIMARY KEY,\n                    conversation_id TEXT NOT NULL,\n                    parent_run_id TEXT,\n                    agent_kind TEXT NOT NULL,\n                    task TEXT,\n                    status TEXT NOT NULL,\n                    steps TEXT NOT NULL DEFAULT '[]',\n                    result TEXT,\n                    budget TEXT,\n                    created_at TEXT NOT NULL,\n                    updated_at TEXT NOT NULL,\n                    assistant_message_id TEXT,\n                    agent_definition TEXT,\n                    definition_fingerprint TEXT,\n                    wake_delivered_at TEXT,\n                    -- v11 (fleet PR3b Task 4, spec SS6): when this run is\n                    -- a CONTINUATION of a finished sub-agent -- a NEW run\n                    -- seeded from the old one's retained in-memory\n                    -- transcript via send_to_agent -- this records the\n                    -- run it resumed from. NULL for every ordinary run.\n                    -- Lineage only: parent_run_id still points at the\n                    -- RESUMING turn's primary, never at the old run.\n                    resumed_from_run_id TEXT,\n                    -- v14 (ADR-080): the stable parent Trace event that\n                    -- caused this run to exist. NULL for primary and\n                    -- legacy runs whose precise cause was not captured.\n                    spawn_event_id TEXT,\n                    budget_tokens INTEGER CHECK (\n                        budget_tokens IS NULL OR\n                        (typeof(budget_tokens) = 'integer' AND budget_tokens >= 0)\n                    )\n                , work_chain_id TEXT REFERENCES automatic_work_chains(id))",
            "CREATE TABLE automatic_wake_attempts (\n    id TEXT PRIMARY KEY,\n    chain_id TEXT NOT NULL REFERENCES automatic_work_chains(id),\n    conversation_id TEXT NOT NULL,\n    session_id TEXT NOT NULL,\n    owner_id TEXT NOT NULL,\n    generation_reservation_id TEXT NOT NULL UNIQUE REFERENCES automatic_work_reservations(id),\n    run_ids_json TEXT NOT NULL,\n    state TEXT NOT NULL CHECK (state IN ('prepared', 'accepted', 'completed', 'aborted', 'review_required')),\n    created_at REAL NOT NULL,\n    accepted_at REAL,\n    completed_at REAL\n)",
            "CREATE TABLE automatic_wake_claims (\n    run_id TEXT PRIMARY KEY REFERENCES agent_runs(id),\n    attempt_id TEXT NOT NULL REFERENCES automatic_wake_attempts(id)\n)",
            "CREATE TABLE automatic_work_chains (\n    id TEXT PRIMARY KEY,\n    conversation_id TEXT NOT NULL,\n    root_submission_id TEXT NOT NULL UNIQUE,\n    limits_json TEXT NOT NULL,\n    status TEXT NOT NULL DEFAULT 'active'\n        CHECK (status IN ('active', 'paused', 'review_required')),\n    pause_reason TEXT,\n    created_at REAL NOT NULL,\n    started_at REAL,\n    deadline_at REAL,\n    clock_owner_id TEXT,\n    started_monotonic REAL,\n    last_observed_at REAL NOT NULL\n)",
            "CREATE TABLE automatic_work_reservations (\n    id TEXT PRIMARY KEY,\n    chain_id TEXT NOT NULL REFERENCES automatic_work_chains(id),\n    owner_id TEXT NOT NULL,\n    kind TEXT NOT NULL CHECK (kind IN ('generation', 'child_launch', 'model_call', 'tokens')),\n    amount INTEGER NOT NULL CHECK (typeof(amount) = 'integer' AND amount > 0),\n    state TEXT NOT NULL CHECK (state IN ('reserved', 'committed', 'released', 'settled', 'uncertain')),\n    actual_amount INTEGER CHECK (actual_amount IS NULL OR (typeof(actual_amount) = 'integer' AND actual_amount >= 0)),\n    created_at REAL NOT NULL,\n    updated_at REAL NOT NULL\n)",
            "CREATE TABLE automatic_work_runtime_owner (\n    singleton INTEGER PRIMARY KEY CHECK (singleton = 1),\n    owner_id TEXT NOT NULL CHECK (length(owner_id) BETWEEN 1 AND 256)\n)",
            "CREATE TABLE change_notes (\n                    id INTEGER PRIMARY KEY,\n                    run_id TEXT NOT NULL,\n                    root TEXT NOT NULL,\n                    path TEXT NOT NULL,\n                    hunk_index INTEGER NOT NULL,\n                    hunk_header TEXT NOT NULL,\n                    hunk_excerpt TEXT NOT NULL,\n                    note TEXT NOT NULL,\n                    created_at TEXT NOT NULL,\n                    delivered_at TEXT,\n                    -- v9 (TASK-16800 Task 6 fix round): which run's\n                    -- COMPLETION actually stamped this note delivered --\n                    -- distinct from `run_id` above, which anchors the note\n                    -- to the run whose DIFF it critiques. A note written\n                    -- against an earlier run's diff is commonly delivered\n                    -- on a LATER run's completion, so resume re-derivation\n                    -- needs this to place the disclosure row at the\n                    -- delivering run's position (matching live emission)\n                    -- instead of fragmenting/mis-anchoring at the\n                    -- annotated run. NULL until stamped, and NULL forever\n                    -- on rows stamped by code that predates this column.\n                    delivered_by_run_id TEXT,\n                    -- v10 (Qodo #6, PR #1779 fix round): the exact\n                    -- change_snapshots row (its own DB `id`) this note's\n                    -- hunk was read from. Two windows on the SAME run+\n                    -- root+path (a turn's own window and its surviving\n                    -- sub-agents' post-turn window, PR3a-1 Task 6c) can\n                    -- theoretically carry the same hunk_header at the\n                    -- same hunk_index (identical position/line-count\n                    -- edits against different baselines produce\n                    -- byte-identical \"@@ ... @@\" headers, since a header\n                    -- encodes only positions/counts, never content) --\n                    -- (run_id, hunk_index, hunk_header) alone can't then\n                    -- say which window's diff was actually annotated.\n                    -- NULL for legacy rows saved before this column\n                    -- existed; the card falls back to hunk_index+\n                    -- hunk_header matching for those.\n                    snapshot_id INTEGER,\n                    -- v12 (TASK-18060 Task 1, review-rail spec §4): anchor\n                    -- kind + diff-line anchoring, for the Review screen's\n                    -- plannotator-style comments alongside the card's\n                    -- existing hunk notes. 'hunk' is every pre-v11 row's\n                    -- true, honest kind (nothing else existed before this\n                    -- column), so the DEFAULT both back-declares existing\n                    -- rows correctly and keeps every V1.5 caller (which\n                    -- never passes anchor_kind) byte-compatible.\n                    -- diff_line_index is 0-based over the file's FULL diff\n                    -- text (same semantics as hunk_index, a distinct\n                    -- axis), NULL except for 'diff_line' rows.\n                    -- diff_line_text is the anchored line, captured\n                    -- verbatim at note-creation time -- same retention\n                    -- posture as hunk_excerpt (self-contained even after\n                    -- shadow-repo snapshot pruning), NULL except for\n                    -- 'diff_line' rows. For 'diff_line' rows the hunk\n                    -- fields ABOVE are ALSO populated (the hunk the line\n                    -- falls in) -- a deliberate convergence so the card's\n                    -- existing hunk-note filter renders line comments\n                    -- under their hunk with no card changes. For 'file'\n                    -- rows (whole-file comments) hunk_index=-1,\n                    -- hunk_header='', hunk_excerpt='' -- sentinels that\n                    -- can never match a real hunk, keeping them out of\n                    -- the card's hunk-note filter.\n                    anchor_kind TEXT NOT NULL DEFAULT 'hunk',\n                    diff_line_index INTEGER,\n                    diff_line_text TEXT\n                )",
            "CREATE TABLE change_snapshots (\n                    id INTEGER PRIMARY KEY AUTOINCREMENT,\n                    run_id TEXT NOT NULL,\n                    root TEXT NOT NULL,\n                    baseline_sha TEXT NOT NULL,\n                    end_sha TEXT NOT NULL,\n                    files_changed INTEGER NOT NULL DEFAULT 0,\n                    adds INTEGER NOT NULL DEFAULT 0,\n                    dels INTEGER NOT NULL DEFAULT 0,\n                    reverted TEXT NOT NULL DEFAULT '',\n                    tracking_error TEXT NOT NULL DEFAULT '',\n                    untracked_oversize INTEGER NOT NULL DEFAULT 0,\n                    nested_repos TEXT NOT NULL DEFAULT '[]',\n                    -- v5->v6 (PR3a-1 Task 6c): which WINDOW this row\n                    -- covers. 'turn' is the turn's own B/E window;\n                    -- 'turn_concurrent_subagent' is the same window taken\n                    -- while a sub-agent from an EARLIER turn was writing\n                    -- (so the diff may include changes this turn's agent\n                    -- did not make -- disclosed, never implied);\n                    -- 'subagent_post_turn' is the window AFTER a turn's E\n                    -- during which its surviving sub-agents were still\n                    -- working. The default keeps every pre-existing row\n                    -- reading as what it was.\n                    kind TEXT NOT NULL DEFAULT 'turn',\n                    created_at TEXT NOT NULL\n                )",
            "CREATE TABLE console_activity_receipts (\n                activity_id TEXT PRIMARY KEY,\n                origin TEXT NOT NULL\n                    CHECK(origin IN ('ordinary', 'fleet_survivor')),\n                logical_outcome_id TEXT NOT NULL,\n                transition_revision INTEGER NOT NULL\n                    CHECK(transition_revision > 0),\n                session_id TEXT,\n                conversation_id TEXT,\n                run_id TEXT,\n                assistant_message_id TEXT,\n                status TEXT NOT NULL CHECK(status IN\n                    ('done', 'failed', 'stuck', 'stopped', 'cancelled')),\n                created_at TEXT NOT NULL,\n                acknowledged_at TEXT,\n                superseded_at TEXT,\n                CHECK(session_id IS NOT NULL OR conversation_id IS NOT NULL),\n                UNIQUE(origin, logical_outcome_id, transition_revision)\n            )",
            "CREATE TABLE schema_version (\n                    version INTEGER PRIMARY KEY NOT NULL\n                )",
            "CREATE TABLE sqlite_sequence(name,seq)",
            "CREATE TRIGGER automatic_chain_identity_immutable\nBEFORE UPDATE OF conversation_id, root_submission_id, limits_json ON automatic_work_chains\nWHEN OLD.conversation_id IS NOT NEW.conversation_id\n  OR OLD.root_submission_id IS NOT NEW.root_submission_id\n  OR OLD.limits_json IS NOT NEW.limits_json\nBEGIN SELECT RAISE(ABORT, 'automatic chain identity is immutable'); END",
            "CREATE TRIGGER automatic_run_chain_immutable\nBEFORE UPDATE OF work_chain_id ON agent_runs\nWHEN OLD.work_chain_id IS NOT NULL AND OLD.work_chain_id IS NOT NEW.work_chain_id\nBEGIN SELECT RAISE(ABORT, 'run chain is immutable'); END",
            "CREATE TRIGGER automatic_run_chain_scope_insert\nBEFORE INSERT ON agent_runs WHEN NEW.work_chain_id IS NOT NULL\nAND NOT EXISTS (SELECT 1 FROM automatic_work_chains WHERE id=NEW.work_chain_id\n                AND conversation_id=NEW.conversation_id)\nBEGIN SELECT RAISE(ABORT, 'run chain scope mismatch'); END",
            "CREATE TRIGGER automatic_run_chain_scope_update\nBEFORE UPDATE OF work_chain_id, conversation_id ON agent_runs\nWHEN NEW.work_chain_id IS NOT NULL\nAND NOT EXISTS (SELECT 1 FROM automatic_work_chains WHERE id=NEW.work_chain_id\n                AND conversation_id=NEW.conversation_id)\nBEGIN SELECT RAISE(ABORT, 'run chain scope mismatch'); END",
        ),
    ),
)


# AgentRuns v21 catalogs measured from the merged installed constructor and its
# real v18 and v19/v20 upgrades. Keep the exact v18 catalog, never relabel bytes.
_AGENT_WORKTREES_TABLE = "CREATE TABLE agent_worktrees (\n    run_id TEXT PRIMARY KEY REFERENCES agent_runs(id),\n    workspace_id TEXT NOT NULL,\n    binding_id TEXT NOT NULL,\n    locator_fingerprint TEXT NOT NULL,\n    repo_root TEXT NOT NULL,\n    repo_identity TEXT NOT NULL,\n    git_common_dir TEXT NOT NULL,\n    git_common_identity TEXT NOT NULL,\n    child_path TEXT NOT NULL,\n    child_identity TEXT NOT NULL,\n    branch TEXT NOT NULL,\n    base_sha TEXT NOT NULL,\n    execution_id TEXT NOT NULL,\n    writer_state TEXT NOT NULL DEFAULT 'held'\n        CHECK(writer_state IN ('held', 'drained', 'uncertain')),\n    mutation_state TEXT NOT NULL DEFAULT 'unresolved'\n        CHECK(mutation_state IN ('unresolved', 'applying', 'merging', 'discarding',\n            'applied', 'merged', 'discarded_cleanup_pending', 'uncertain')),\n    operation_id TEXT,\n    created_at TEXT NOT NULL,\n    updated_at TEXT NOT NULL\n)"
_AGENT_WORKTREES_INDEX = "CREATE INDEX idx_agent_worktrees_scope\n    ON agent_worktrees(workspace_id, binding_id, run_id)"
_AGENT_RUNS_V21_TABLES = (
    (
        "CREATE TABLE agent_definitions (\n                    id TEXT PRIMARY KEY,\n                    name TEXT NOT NULL,\n                    description TEXT NOT NULL DEFAULT '',\n                    instructions TEXT NOT NULL DEFAULT '',\n                    tool_allowlist TEXT NOT NULL DEFAULT '[]',\n                    model TEXT NOT NULL DEFAULT '',\n                    -- v21 (ADR-344, TASK-32477): preset routing -- the\n                    -- provider this definition pins ('' = inherit the\n                    -- caller's provider at spawn) and its sampling-param\n                    -- overrides as a JSON object string ('{}' = none).\n                    provider TEXT NOT NULL DEFAULT '',\n                    params_json TEXT NOT NULL DEFAULT '{}',\n                    enabled INTEGER NOT NULL DEFAULT 1,\n                    max_wall_seconds REAL,\n                    deleted INTEGER NOT NULL DEFAULT 0,\n                    created_at TEXT NOT NULL,\n                    updated_at TEXT NOT NULL\n                )",
        "CREATE TABLE agent_runs (\n                    id TEXT PRIMARY KEY,\n                    conversation_id TEXT NOT NULL,\n                    parent_run_id TEXT,\n                    agent_kind TEXT NOT NULL,\n                    task TEXT,\n                    status TEXT NOT NULL,\n                    steps TEXT NOT NULL DEFAULT '[]',\n                    result TEXT,\n                    budget TEXT,\n                    created_at TEXT NOT NULL,\n                    updated_at TEXT NOT NULL,\n                    assistant_message_id TEXT,\n                    agent_definition TEXT,\n                    definition_fingerprint TEXT,\n                    wake_delivered_at TEXT,\n                    -- v11 (fleet PR3b Task 4, spec SS6): when this run is\n                    -- a CONTINUATION of a finished sub-agent -- a NEW run\n                    -- seeded from the old one's retained in-memory\n                    -- transcript via send_to_agent -- this records the\n                    -- run it resumed from. NULL for every ordinary run.\n                    -- Lineage only: parent_run_id still points at the\n                    -- RESUMING turn's primary, never at the old run.\n                    resumed_from_run_id TEXT,\n                    -- v14 (ADR-080): the stable parent Trace event that\n                    -- caused this run to exist. NULL for primary and\n                    -- legacy runs whose precise cause was not captured.\n                    spawn_event_id TEXT,\n                    budget_tokens INTEGER CHECK (\n                        budget_tokens IS NULL OR\n                        (typeof(budget_tokens) = 'integer' AND budget_tokens >= 0)\n                    ),\n                    -- v21 (ADR-344, TASK-32477; planned as v16, renumbered\n                    -- past dev's v16-v20 via #2641 and #2665): the\n                    -- resolved-target snapshot -- where this run's agent\n                    -- ACTUALLY went after preset routing resolved\n                    -- (provider, model, base_url, and the merged params as\n                    -- a raw JSON object string). Written once at spawn\n                    -- (Task 6); read back verbatim on resume/continuation\n                    -- (Task 8). NULL for every pre-v21 row and for runs\n                    -- spawned without routing resolution.\n                    resolved_provider TEXT,\n                    resolved_model TEXT,\n                    resolved_base_url TEXT,\n                    resolved_params_json TEXT\n                , work_chain_id TEXT REFERENCES automatic_work_chains(id))",
    ),
    (
        "CREATE TABLE agent_definitions (\n                    id TEXT PRIMARY KEY,\n                    name TEXT NOT NULL,\n                    description TEXT NOT NULL DEFAULT '',\n                    instructions TEXT NOT NULL DEFAULT '',\n                    tool_allowlist TEXT NOT NULL DEFAULT '[]',\n                    model TEXT NOT NULL DEFAULT '',\n                    enabled INTEGER NOT NULL DEFAULT 1,\n                    deleted INTEGER NOT NULL DEFAULT 0,\n                    created_at TEXT NOT NULL,\n                    updated_at TEXT NOT NULL\n                , max_wall_seconds REAL, provider TEXT NOT NULL DEFAULT '', params_json TEXT NOT NULL DEFAULT '{}')",
        "CREATE TABLE agent_runs (\n                    id TEXT PRIMARY KEY,\n                    conversation_id TEXT NOT NULL,\n                    parent_run_id TEXT,\n                    agent_kind TEXT NOT NULL,\n                    task TEXT,\n                    status TEXT NOT NULL,\n                    steps TEXT NOT NULL DEFAULT '[]',\n                    result TEXT,\n                    budget TEXT,\n                    created_at TEXT NOT NULL,\n                    updated_at TEXT NOT NULL,\n                    assistant_message_id TEXT,\n                    agent_definition TEXT,\n                    definition_fingerprint TEXT,\n                    wake_delivered_at TEXT,\n                    -- v11 (fleet PR3b Task 4, spec SS6): when this run is\n                    -- a CONTINUATION of a finished sub-agent -- a NEW run\n                    -- seeded from the old one's retained in-memory\n                    -- transcript via send_to_agent -- this records the\n                    -- run it resumed from. NULL for every ordinary run.\n                    -- Lineage only: parent_run_id still points at the\n                    -- RESUMING turn's primary, never at the old run.\n                    resumed_from_run_id TEXT,\n                    -- v14 (ADR-080): the stable parent Trace event that\n                    -- caused this run to exist. NULL for primary and\n                    -- legacy runs whose precise cause was not captured.\n                    spawn_event_id TEXT,\n                    budget_tokens INTEGER CHECK (\n                        budget_tokens IS NULL OR\n                        (typeof(budget_tokens) = 'integer' AND budget_tokens >= 0)\n                    )\n                , work_chain_id TEXT REFERENCES automatic_work_chains(id), resolved_provider TEXT, resolved_model TEXT, resolved_base_url TEXT, resolved_params_json TEXT)",
    ),
    (
        "CREATE TABLE agent_definitions (\n                    id TEXT PRIMARY KEY,\n                    name TEXT NOT NULL,\n                    description TEXT NOT NULL DEFAULT '',\n                    instructions TEXT NOT NULL DEFAULT '',\n                    tool_allowlist TEXT NOT NULL DEFAULT '[]',\n                    model TEXT NOT NULL DEFAULT '',\n                    enabled INTEGER NOT NULL DEFAULT 1,\n                    max_wall_seconds REAL,\n                    deleted INTEGER NOT NULL DEFAULT 0,\n                    created_at TEXT NOT NULL,\n                    updated_at TEXT NOT NULL\n                , provider TEXT NOT NULL DEFAULT '', params_json TEXT NOT NULL DEFAULT '{}')",
        "CREATE TABLE agent_runs (\n                    id TEXT PRIMARY KEY,\n                    conversation_id TEXT NOT NULL,\n                    parent_run_id TEXT,\n                    agent_kind TEXT NOT NULL,\n                    task TEXT,\n                    status TEXT NOT NULL,\n                    steps TEXT NOT NULL DEFAULT '[]',\n                    result TEXT,\n                    budget TEXT,\n                    created_at TEXT NOT NULL,\n                    updated_at TEXT NOT NULL,\n                    assistant_message_id TEXT,\n                    agent_definition TEXT,\n                    definition_fingerprint TEXT,\n                    wake_delivered_at TEXT,\n                    -- v11 (fleet PR3b Task 4, spec SS6): when this run is\n                    -- a CONTINUATION of a finished sub-agent -- a NEW run\n                    -- seeded from the old one's retained in-memory\n                    -- transcript via send_to_agent -- this records the\n                    -- run it resumed from. NULL for every ordinary run.\n                    -- Lineage only: parent_run_id still points at the\n                    -- RESUMING turn's primary, never at the old run.\n                    resumed_from_run_id TEXT,\n                    -- v14 (ADR-080): the stable parent Trace event that\n                    -- caused this run to exist. NULL for primary and\n                    -- legacy runs whose precise cause was not captured.\n                    spawn_event_id TEXT,\n                    budget_tokens INTEGER CHECK (\n                        budget_tokens IS NULL OR\n                        (typeof(budget_tokens) = 'integer' AND budget_tokens >= 0)\n                    )\n                , work_chain_id TEXT REFERENCES automatic_work_chains(id), resolved_provider TEXT, resolved_model TEXT, resolved_base_url TEXT, resolved_params_json TEXT)",
    ),
)


def _agent_runs_v21_catalog(definitions, runs):
    """Compose literal installed variants while retaining unchanged v18 objects."""
    rows = []
    for statement in _AGENT_RUNS_SCHEMA[0][1]:
        if statement.startswith("CREATE TABLE agent_definitions "):
            rows.append(definitions)
        elif statement.startswith("CREATE TABLE agent_runs "):
            rows.extend((runs, _AGENT_WORKTREES_TABLE))
        else:
            rows.append(statement)
            if statement.startswith("CREATE INDEX idx_agent_runs_parent"):
                rows.append(_AGENT_WORKTREES_INDEX)
    return tuple(rows)


_AGENT_RUNS_SCHEMA += tuple(
    (21, _agent_runs_v21_catalog(definitions, runs))
    for definitions, runs in _AGENT_RUNS_V21_TABLES
)
_AGENT_RUNS_MIGRATION_18_21 = (
    _AGENT_WORKTREES_TABLE,
    _AGENT_WORKTREES_INDEX,
    "ALTER TABLE agent_definitions ADD COLUMN max_wall_seconds REAL",
    "ALTER TABLE agent_definitions ADD COLUMN provider TEXT NOT NULL DEFAULT ''",
    "ALTER TABLE agent_definitions ADD COLUMN params_json TEXT NOT NULL DEFAULT '{}'",
    "ALTER TABLE agent_runs ADD COLUMN resolved_provider TEXT",
    "ALTER TABLE agent_runs ADD COLUMN resolved_model TEXT",
    "ALTER TABLE agent_runs ADD COLUMN resolved_base_url TEXT",
    "ALTER TABLE agent_runs ADD COLUMN resolved_params_json TEXT",
    "INSERT INTO schema_version (version) VALUES (19)",
    "INSERT INTO schema_version (version) VALUES (20)",
    "INSERT INTO schema_version (version) VALUES (21)",
)


class _AgentRunsAdapter(_SQLiteDeclaration):
    def _validate_connection(self, connection):
        from .recovery_goal_schema import validate_goal_rows
        from .recovery_workflow_schema import validate_workflow_rows

        legacy = _legacy_workflow_version(connection)
        return validate_goal_rows(connection) + validate_workflow_rows(
            connection, schema_version=None if legacy is None else legacy + 1
        )

    def schema_policy(self) -> SchemaPolicy:
        return SchemaPolicy(
            self.owner_id,
            self.versions,
            self.schemas,
            (
                (18, 21, _AGENT_RUNS_MIGRATION_18_21),
                (21, 22, _AGENT_RUNS_MIGRATION_21_22),
                (22, 23, _AGENT_RUNS_MIGRATION_22_23),
                (23, 24, GOAL_MIGRATION),
                (24, 25, REVIEW_BOUNDARY_MIGRATION),
                (25, 26, WORKFLOW_MIGRATION),
                (26, 27, WORKFLOW_ADMISSION_MIGRATION),
                (27, 28, WORKFLOW_CHECKPOINT_MIGRATION),
                (28, 29, WORKFLOW_WINDOW_MIGRATION),
                (29, 30, WORKFLOW_REPAIR_INPUT_MIGRATION),
                (30, 31, WORKFLOW_RECOVERY_REVIEW_MIGRATION),
            ),
        )

    def validate(self, candidate: Path) -> tuple[str, ...]:
        from tldw_chatbook.DB.private_sqlite import connect_private_sqlite

        try:
            with closing(
                connect_private_sqlite(
                    "recovery.operations.agent_runs", candidate, read_only=True
                )
            ) as connection:
                return _validate_sqlite(
                    connection,
                    self.versions,
                    self.schemas,
                    version_query="SELECT MAX(version) FROM schema_version",
                    allow_statistics=True,
                )
        except (OSError, ValueError, sqlite3.Error):
            return ("operational_validation_unavailable",)

    def capture(self, item: StorageItem, destination: Path, cancel: Event) -> None:
        from tldw_chatbook.DB.private_sqlite import copy_private_sqlite

        with _checked_capture(
            self.owner_id, item, destination, cancel, self.validate
        ) as guard:
            copy_private_sqlite(
                "recovery.operations.agent_runs",
                item.path,
                destination,
                progress_guard=guard,
            )


_SUBSCRIPTIONS_SCHEMA: tuple[tuple[int, tuple[str, ...]], ...] = (
    (
        2,
        (
            "CREATE INDEX idx_briefing_audio_script ON briefing_audio(script_id, status)",
            "CREATE INDEX idx_briefing_items_item ON briefing_items(item_id)",
            "CREATE INDEX idx_briefing_scripts_briefing ON briefing_scripts(briefing_id, status)",
            "CREATE INDEX idx_briefings_watchlist_status ON briefings(watchlist_id, status)",
            "CREATE INDEX idx_local_watchlist_runs_batch ON local_watchlist_runs(batch_id)",
            "CREATE INDEX idx_site_configs_domain\n    ON site_configs(domain)",
            "CREATE INDEX idx_subscription_items_canonical_url ON subscription_items(canonical_url)",
            "CREATE INDEX idx_subscription_items_effective_date ON subscription_items(effective_date DESC)",
            "CREATE INDEX idx_subscription_items_flagged ON subscription_items(is_flagged, status)",
            "CREATE INDEX idx_subscription_items_queued ON subscription_items(queued_for_briefing, status)",
            "CREATE INDEX idx_subscription_items_run_id ON subscription_items(run_id)",
            "CREATE INDEX idx_subscription_items_status_created ON subscription_items(subscription_id, status, created_at)",
            "CREATE INDEX idx_subscription_stats_date ON subscription_stats(date)",
            "CREATE INDEX idx_subscriptions_folder ON subscriptions(folder)",
            "CREATE INDEX idx_subscriptions_last_checked ON subscriptions(last_checked)",
            "CREATE INDEX idx_subscriptions_priority_active ON subscriptions(priority DESC, is_active, is_paused)",
            "CREATE INDEX idx_subscriptions_tags ON subscriptions(tags)",
            "CREATE INDEX idx_url_snapshots_lookup ON url_snapshots(subscription_id, url, created_at)",
            "CREATE INDEX idx_watchlist_sources_subscription ON watchlist_sources(subscription_id)",
            "CREATE UNIQUE INDEX uq_briefings_generating_watchlist ON briefings(watchlist_id) WHERE status = 'generating'",
            "CREATE UNIQUE INDEX uq_local_watchlist_runs_active_source ON local_watchlist_runs(source_id) WHERE status IN ('queued', 'running')",
            "CREATE TABLE briefing_audio (\n                id INTEGER PRIMARY KEY AUTOINCREMENT,\n                script_id INTEGER NOT NULL REFERENCES briefing_scripts(id) ON DELETE CASCADE,\n                voice_snapshot_json TEXT NOT NULL,\n                file_path TEXT,\n                duration_seconds REAL,\n                turn_count INTEGER,\n                status TEXT NOT NULL DEFAULT 'generating',\n                error TEXT,\n                created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,\n                updated_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP\n            )",
            "CREATE TABLE briefing_items (\n    briefing_id INTEGER NOT NULL REFERENCES briefings(id) ON DELETE CASCADE,\n    item_id INTEGER NOT NULL,\n    live_item_id INTEGER REFERENCES subscription_items(id) ON DELETE SET NULL,\n    selection_position INTEGER,\n    citation_position INTEGER,\n    featured INTEGER NOT NULL DEFAULT 0,\n    cited INTEGER NOT NULL DEFAULT 0,\n    item_title TEXT,\n    item_url TEXT,\n    item_published_date TEXT,\n    item_created_at TEXT,\n    item_effective_date TEXT,\n    source_id INTEGER,\n    source_name TEXT,\n    source_type TEXT,\n    source_url TEXT,\n    provenance_version INTEGER NOT NULL,\n    PRIMARY KEY (briefing_id, item_id)\n)",
            "CREATE TABLE briefing_presets (\n                id INTEGER PRIMARY KEY AUTOINCREMENT,\n                name TEXT NOT NULL,\n                style_notes TEXT,\n                provider TEXT,\n                model TEXT,\n                roster_json TEXT NOT NULL,\n                created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,\n                updated_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP\n            )",
            "CREATE TABLE briefing_scripts (\n                id INTEGER PRIMARY KEY AUTOINCREMENT,\n                briefing_id INTEGER NOT NULL REFERENCES briefings(id) ON DELETE CASCADE,\n                preset_id INTEGER,\n                preset_name TEXT NOT NULL,\n                roster_snapshot_json TEXT NOT NULL,\n                turns_json TEXT,\n                status TEXT NOT NULL DEFAULT 'generating',\n                error TEXT,\n                model_used TEXT,\n                created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,\n                updated_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP\n            )",
            "CREATE TABLE briefings (\n                id INTEGER PRIMARY KEY AUTOINCREMENT,\n                watchlist_id INTEGER NOT NULL REFERENCES watchlists(id) ON DELETE CASCADE,\n                status TEXT NOT NULL DEFAULT 'generating',\n                error TEXT,\n                covers_through_item_id INTEGER,\n                covers_from_ts DATETIME,\n                selection_mode TEXT,\n                preset_id INTEGER,\n                model_used TEXT,\n                body_markdown TEXT,\n                item_count INTEGER DEFAULT 0,\n                featured_count INTEGER DEFAULT 0,\n                overflow_count INTEGER DEFAULT 0,\n                created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,\n                updated_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP\n            )",
            "CREATE TABLE local_watchlist_alert_rules (\n                id INTEGER PRIMARY KEY AUTOINCREMENT,\n                job_id INTEGER,\n                name TEXT NOT NULL,\n                enabled INTEGER NOT NULL DEFAULT 1,\n                condition_type TEXT NOT NULL,\n                condition_value_json TEXT NOT NULL DEFAULT '{}',\n                severity TEXT NOT NULL DEFAULT 'warning',\n                created_at TEXT NOT NULL,\n                updated_at TEXT NOT NULL,\n                FOREIGN KEY (job_id) REFERENCES subscriptions(id) ON DELETE CASCADE\n            )",
            "CREATE TABLE local_watchlist_runs (\n                id INTEGER PRIMARY KEY AUTOINCREMENT,\n                source_id INTEGER NOT NULL,\n                job_id INTEGER,\n                batch_id TEXT,\n                status TEXT NOT NULL,\n                started_at TEXT,\n                finished_at TEXT,\n                stats_json TEXT,\n                error_msg TEXT,\n                log_text TEXT,\n                created_at TEXT NOT NULL,\n                updated_at TEXT NOT NULL,\n                FOREIGN KEY (source_id) REFERENCES subscriptions(id) ON DELETE CASCADE\n            )",
            "CREATE TABLE schema_version (\n                version INTEGER PRIMARY KEY NOT NULL\n            )",
            "CREATE TABLE site_configs (\n        id INTEGER PRIMARY KEY AUTOINCREMENT,\n        domain TEXT UNIQUE NOT NULL,\n        config_data TEXT NOT NULL,\n        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,\n        updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP\n    )",
            "CREATE TABLE sqlite_sequence(name,seq)",
            "CREATE TABLE \"subscription_filters\" (\n                        id INTEGER PRIMARY KEY AUTOINCREMENT,\n                        subscription_id INTEGER,\n                        name TEXT NOT NULL,\n                        is_active BOOLEAN DEFAULT 1,\n                        conditions TEXT NOT NULL,\n                        action TEXT NOT NULL CHECK(action IN ('auto_ingest','auto_ignore','tag','priority','notify','include','exclude','flag')),\n                        action_params TEXT,\n                        priority INTEGER DEFAULT 0,\n                        is_include_required BOOLEAN DEFAULT 0,\n                        created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,\n                        updated_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,\n                        FOREIGN KEY (subscription_id) REFERENCES subscriptions(id) ON DELETE CASCADE\n                    )",
            "CREATE TABLE subscription_items (\n                id INTEGER PRIMARY KEY AUTOINCREMENT,\n                subscription_id INTEGER NOT NULL,\n                \n                -- Common fields\n                url TEXT NOT NULL,\n                title TEXT,\n                content_hash TEXT,\n                published_date DATETIME,\n                \n                -- Enhanced metadata\n                author TEXT,\n                categories TEXT,\n                enclosures TEXT,\n                extracted_data TEXT,\n                \n                -- Status tracking\n                status TEXT DEFAULT 'new' CHECK(status IN ('new', 'reviewed', 'ingested', 'ignored', 'error')),\n                media_id INTEGER,\n                processing_error TEXT,\n                \n                -- Change tracking for URLs\n                previous_hash TEXT,\n                change_percentage FLOAT,\n                diff_summary TEXT,\n                change_type TEXT CHECK(change_type IN (NULL, 'content', 'metadata', 'structural', 'new', 'removed')),\n                \n                -- Deduplication\n                canonical_url TEXT,\n                duplicate_of INTEGER,\n                \n                created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,\n                updated_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP, queued_for_briefing BOOLEAN DEFAULT 0, run_id INTEGER, alert_matches TEXT, content TEXT, content_format TEXT, content_kind TEXT, is_flagged BOOLEAN DEFAULT 0, effective_date TEXT GENERATED ALWAYS AS (COALESCE(datetime(published_date), datetime(created_at))) VIRTUAL,\n                \n                FOREIGN KEY (subscription_id) REFERENCES subscriptions(id) ON DELETE CASCADE,\n                FOREIGN KEY (duplicate_of) REFERENCES subscription_items(id),\n                UNIQUE(subscription_id, url, content_hash)\n            )",
            "CREATE VIRTUAL TABLE subscription_items_fts USING fts5(\n                title,\n                content,\n                author,\n                content='subscription_items',\n                content_rowid='id'\n            )",
            "CREATE TABLE 'subscription_items_fts_config'(k PRIMARY KEY, v) WITHOUT ROWID",
            "CREATE TABLE 'subscription_items_fts_data'(id INTEGER PRIMARY KEY, block BLOB)",
            "CREATE TABLE 'subscription_items_fts_docsize'(id INTEGER PRIMARY KEY, sz BLOB)",
            "CREATE TABLE 'subscription_items_fts_idx'(segid, term, pgno, PRIMARY KEY(segid, term)) WITHOUT ROWID",
            "CREATE TABLE subscription_stats (\n                id INTEGER PRIMARY KEY AUTOINCREMENT,\n                subscription_id INTEGER NOT NULL,\n                date DATE NOT NULL,\n                \n                -- Daily statistics\n                checks_performed INTEGER DEFAULT 0,\n                successful_checks INTEGER DEFAULT 0,\n                new_items_found INTEGER DEFAULT 0,\n                items_ingested INTEGER DEFAULT 0,\n                errors_encountered INTEGER DEFAULT 0,\n                \n                -- Performance metrics\n                avg_response_time_ms INTEGER,\n                total_bytes_transferred INTEGER,\n                \n                created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,\n                \n                FOREIGN KEY (subscription_id) REFERENCES subscriptions(id) ON DELETE CASCADE,\n                UNIQUE(subscription_id, date)\n            )",
            "CREATE TABLE subscription_templates (\n                id INTEGER PRIMARY KEY AUTOINCREMENT,\n                name TEXT NOT NULL,\n                description TEXT,\n                category TEXT,\n                \n                -- Template configuration\n                type TEXT NOT NULL,\n                check_frequency INTEGER,\n                extraction_method TEXT,\n                extraction_rules TEXT,\n                processing_options TEXT,\n                auth_config_template TEXT,\n                \n                -- Popularity tracking\n                usage_count INTEGER DEFAULT 0,\n                \n                created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,\n                updated_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP\n            )",
            "CREATE TABLE subscriptions (\n                id INTEGER PRIMARY KEY AUTOINCREMENT,\n                name TEXT NOT NULL,\n                type TEXT NOT NULL CHECK(type IN ('rss', 'atom', 'json_feed', 'url', 'url_list', 'podcast', 'sitemap', 'api')),\n                source TEXT NOT NULL,\n                description TEXT,\n                \n                -- Organization\n                tags TEXT,\n                priority INTEGER DEFAULT 3 CHECK(priority BETWEEN 1 AND 5),\n                folder TEXT,\n                \n                -- Monitoring configuration\n                check_frequency INTEGER DEFAULT 3600,\n                last_checked DATETIME,\n                last_successful_check DATETIME,\n                last_error TEXT,\n                error_count INTEGER DEFAULT 0,\n                consecutive_failures INTEGER DEFAULT 0,\n                is_active BOOLEAN DEFAULT 1,\n                is_paused BOOLEAN DEFAULT 0,\n                auto_pause_threshold INTEGER DEFAULT 10,\n                \n                -- Authentication & Headers\n                auth_config TEXT,\n                custom_headers TEXT,\n                rate_limit_config TEXT,\n                \n                -- Processing options\n                extraction_method TEXT DEFAULT 'auto',\n                extraction_rules TEXT,\n                processing_options TEXT,\n                auto_ingest BOOLEAN DEFAULT 0,\n                notification_config TEXT,\n                \n                -- Change detection for URLs\n                change_threshold FLOAT DEFAULT 0.0,\n                ignore_selectors TEXT,\n                \n                -- Performance optimization\n                etag TEXT,\n                last_modified TEXT,\n                \n                created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,\n                updated_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP\n            )",
            "CREATE TABLE url_snapshots (\n                id INTEGER PRIMARY KEY AUTOINCREMENT,\n                subscription_id INTEGER NOT NULL,\n                url TEXT NOT NULL,\n                content_hash TEXT NOT NULL,\n                extracted_content TEXT,\n                raw_html TEXT,\n                headers TEXT,\n                -- Stable hash of the ignore_selectors/extraction_method in\n                -- force when this snapshot's extracted_content was captured\n                -- (TASK-1362). Nullable: pre-migration rows have none, and\n                -- comparing across a settings change must re-baseline\n                -- rather than diff (see Subscriptions/noise_defaults.py).\n                extraction_fingerprint TEXT,\n                created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,\n\n                FOREIGN KEY (subscription_id) REFERENCES subscriptions(id) ON DELETE CASCADE\n            )",
            "CREATE TABLE watchlist_sources (\n                watchlist_id    INTEGER NOT NULL REFERENCES watchlists(id)     ON DELETE CASCADE,\n                subscription_id INTEGER NOT NULL REFERENCES subscriptions(id)  ON DELETE CASCADE,\n                added_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,\n                PRIMARY KEY (watchlist_id, subscription_id)\n            )",
            "CREATE TABLE watchlists (\n                id INTEGER PRIMARY KEY AUTOINCREMENT,\n                name TEXT NOT NULL,\n                description TEXT,\n                tags TEXT,\n                is_active BOOLEAN DEFAULT 1,\n                sort_order INTEGER DEFAULT 0,\n                created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,\n                updated_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP\n            , briefing_selection_mode TEXT DEFAULT 'auto_featured', default_briefing_preset_id INTEGER, briefing_cadence_seconds INTEGER)",
            "CREATE TRIGGER subscription_items_fts_ad\n            AFTER DELETE ON subscription_items BEGIN\n                INSERT INTO subscription_items_fts(subscription_items_fts, rowid, title, content, author)\n                SELECT 'delete', old.id, old.title, old.content, old.author\n                WHERE EXISTS (SELECT 1 FROM subscription_items_fts_docsize WHERE id = old.id);\n            END",
            "CREATE TRIGGER subscription_items_fts_ai\n            AFTER INSERT ON subscription_items BEGIN\n                INSERT INTO subscription_items_fts(rowid, title, content, author)\n                VALUES (new.id, new.title, new.content, new.author);\n            END",
            "CREATE TRIGGER subscription_items_fts_au\n            AFTER UPDATE ON subscription_items BEGIN\n                INSERT INTO subscription_items_fts(subscription_items_fts, rowid, title, content, author)\n                SELECT 'delete', old.id, old.title, old.content, old.author\n                WHERE EXISTS (SELECT 1 FROM subscription_items_fts_docsize WHERE id = old.id);\n                INSERT INTO subscription_items_fts(rowid, title, content, author)\n                VALUES (new.id, new.title, new.content, new.author);\n            END",
            "CREATE TRIGGER update_subscription_filters_timestamp\n                    AFTER UPDATE ON subscription_filters\n                    BEGIN\n                        UPDATE subscription_filters SET updated_at = CURRENT_TIMESTAMP WHERE id = NEW.id;\n                    END",
            "CREATE TRIGGER update_subscription_items_timestamp\n            AFTER UPDATE ON subscription_items\n            BEGIN\n                UPDATE subscription_items SET updated_at = CURRENT_TIMESTAMP WHERE id = NEW.id;\n            END",
            "CREATE TRIGGER update_subscription_templates_timestamp\n            AFTER UPDATE ON subscription_templates\n            BEGIN\n                UPDATE subscription_templates SET updated_at = CURRENT_TIMESTAMP WHERE id = NEW.id;\n            END",
            "CREATE TRIGGER update_subscriptions_timestamp\n            AFTER UPDATE ON subscriptions\n            BEGIN\n                UPDATE subscriptions SET updated_at = CURRENT_TIMESTAMP WHERE id = NEW.id;\n            END",
            "CREATE TRIGGER update_watchlists_timestamp\n            AFTER UPDATE ON watchlists\n            BEGIN\n                UPDATE watchlists SET updated_at = CURRENT_TIMESTAMP WHERE id = NEW.id;\n            END",
        ),
    ),
    (
        2,
        (
            "CREATE INDEX character_conversation_search_dirty_authority_revision\n  ON character_conversation_search_dirty(data_authority_id, source_revision)",
            "CREATE INDEX character_conversation_search_documents_character\n  ON character_conversation_search_documents(\n    data_authority_id, character_id, generation_id, conversation_id\n  )",
            "CREATE INDEX character_conversation_search_documents_revision\n  ON character_conversation_search_documents(data_authority_id, source_revision)",
            "CREATE INDEX character_conversation_search_generations_authority_status\n  ON character_conversation_search_generations(data_authority_id, status)",
            "CREATE UNIQUE INDEX character_conversation_search_one_ready_generation\n  ON character_conversation_search_generations(data_authority_id)\n  WHERE status = 'ready'",
            "CREATE INDEX idx_actor_pack_persona_intents_state\n    ON actor_pack_persona_intents(state, created_at, intent_id)",
            "CREATE INDEX idx_briefing_audio_script ON briefing_audio(script_id, status)",
            "CREATE INDEX idx_briefing_items_item ON briefing_items(item_id)",
            "CREATE INDEX idx_briefing_scripts_briefing ON briefing_scripts(briefing_id, status)",
            "CREATE INDEX idx_briefings_watchlist_status ON briefings(watchlist_id, status)",
            "CREATE UNIQUE INDEX idx_buddy_visual_bindings_active ON buddy_visual_bindings(buddy_id) WHERE status='active'",
            "CREATE INDEX idx_canvas_documents_conversation\n  ON canvas_documents(conversation_id, deleted, created_at, id)",
            "CREATE UNIQUE INDEX idx_canvas_revisions_canvas_sequence\n  ON canvas_revisions(canvas_id, sequence)",
            "CREATE INDEX idx_canvas_revisions_origin_message\n  ON canvas_revisions(origin_message_id, canvas_id, sequence)",
            "CREATE INDEX idx_canvas_revisions_parent\n  ON canvas_revisions(canvas_id, parent_revision_id, sequence)",
            "CREATE INDEX idx_char_expr_images_char ON character_expression_images(character_id)",
            "CREATE INDEX idx_chat_dictionaries_deleted ON chat_dictionaries(deleted)",
            "CREATE INDEX idx_chat_dictionaries_enabled ON chat_dictionaries(enabled)",
            "CREATE INDEX idx_chat_dictionaries_name ON chat_dictionaries(name)",
            "CREATE INDEX idx_collkw_kw ON collection_keywords(keyword_id)",
            "CREATE INDEX idx_console_aux_attempts_conversation_started\n  ON console_auxiliary_attempts(conversation_id, started_at DESC)",
            "CREATE INDEX idx_console_dispatch_checkpoint_conversation\n    ON console_dispatch_checkpoints(conversation_id)",
            "CREATE INDEX idx_console_dispatch_checkpoints_user_message\n  ON console_dispatch_checkpoints(user_message_id)",
            "CREATE INDEX idx_console_memories_boundary\n  ON console_conversation_memories(conversation_id, boundary_message_id)",
            "CREATE INDEX idx_console_memories_conversation_active\n  ON console_conversation_memories(conversation_id, active, created_at DESC)",
            "CREATE UNIQUE INDEX idx_console_memories_id_conversation\n  ON console_conversation_memories(id, conversation_id)",
            "CREATE INDEX idx_console_memory_scopes_conversation_origin\n  ON console_conversation_memory_scopes(conversation_id, origin_kind, coverage_kind)",
            "CREATE INDEX idx_console_memory_selections_activation\n  ON console_conversation_memory_selections(conversation_id, activation_message_id)",
            "CREATE INDEX idx_console_memory_selections_conversation_active_sequence\n  ON console_conversation_memory_selections(conversation_id, active, sequence DESC)",
            "CREATE INDEX idx_console_trace_artifacts_identity\n  ON console_trace_artifacts(identity_digest, media_type, normalization_version)",
            "CREATE INDEX idx_console_trace_calls_owner_order\n  ON console_trace_calls(owner_id, turn_id, run_id, call_sequence)",
            "CREATE INDEX idx_console_trace_calls_segment_order\n  ON console_trace_calls(segment_id, turn_id, run_id, call_sequence)",
            "CREATE INDEX idx_console_trace_calls_surface_policy\n  ON console_trace_calls(surface_node_id, policy_id)\n  WHERE surface_node_id IS NOT NULL",
            "CREATE INDEX idx_console_trace_events_call_order\n  ON console_trace_events(call_id, sequence)\n  WHERE call_id IS NOT NULL",
            "CREATE INDEX idx_console_trace_events_segment_order\n  ON console_trace_events(segment_id, sequence)",
            "CREATE INDEX idx_console_trace_events_semantic_revision_exact\n  ON console_trace_events(semantic_revision_id)",
            "CREATE INDEX idx_console_trace_header_components_artifact\n  ON console_trace_header_components(artifact_id, header_id)",
            "CREATE INDEX idx_console_trace_migration_status\n  ON console_trace_migration_state(status, migration_name)",
            "CREATE UNIQUE INDEX idx_console_trace_owners_root_segment\n  ON console_trace_owners(root_segment_id)",
            "CREATE INDEX idx_console_trace_redaction_artifact\n  ON console_trace_redaction_spans(artifact_id, policy_id, field_path,\n                                   start_codepoint)\n  WHERE artifact_id IS NOT NULL",
            "CREATE INDEX idx_console_trace_redaction_revision\n  ON console_trace_redaction_spans(semantic_revision_id, policy_id, field_path,\n                                   start_codepoint)\n  WHERE semantic_revision_id IS NOT NULL",
            "CREATE INDEX idx_console_trace_redaction_spans_semantic_revision_exact\n  ON console_trace_redaction_spans(semantic_revision_id)",
            "CREATE INDEX idx_console_trace_response_artifact\n  ON console_trace_response_links(artifact_id)\n  WHERE artifact_id IS NOT NULL",
            "CREATE INDEX idx_console_trace_response_links_semantic_revision_exact\n  ON console_trace_response_links(semantic_revision_id)",
            "CREATE INDEX idx_console_trace_response_revision\n  ON console_trace_response_links(semantic_revision_id)\n  WHERE semantic_revision_id IS NOT NULL",
            "CREATE INDEX idx_console_trace_retention_expiry\n  ON console_trace_retention_roots(\n    julianday(retain_until), entity_kind, entity_id\n  )",
            "CREATE INDEX idx_console_trace_revision_bindings_artifact\n  ON console_trace_revision_bindings(artifact_id)\n  WHERE artifact_id IS NOT NULL",
            "CREATE INDEX idx_console_trace_segments_parent_boundary\n  ON console_trace_segments(\n    parent_segment_id, inherited_through_sequence, inherited_surface_head_id\n  )",
            "CREATE INDEX idx_console_trace_semantic_revisions_predecessor_exact\n  ON console_trace_semantic_revisions(predecessor_revision_id)",
            "CREATE INDEX idx_console_trace_semantic_revisions_source\n  ON console_trace_semantic_revisions(source_conversation_id, source_message_id,\n                                      revision_sequence)",
            "CREATE INDEX idx_console_trace_semantic_revisions_source_message_exact\n  ON console_trace_semantic_revisions(source_message_id)",
            "CREATE INDEX idx_console_trace_surface_nodes_predecessor\n  ON console_trace_surface_nodes(predecessor_node_id, segment_id)",
            "CREATE INDEX idx_console_trace_surface_nodes_revision\n  ON console_trace_surface_nodes(semantic_revision_id, node_id)\n  WHERE semantic_revision_id IS NOT NULL",
            "CREATE INDEX idx_console_trace_surface_nodes_segment_order\n  ON console_trace_surface_nodes(segment_id, sequence)",
            "CREATE INDEX idx_console_trace_surface_nodes_semantic_revision_exact\n  ON console_trace_surface_nodes(semantic_revision_id)",
            "CREATE INDEX idx_console_trace_surface_replacements_predecessor\n  ON console_trace_surface_replacements(segment_id, predecessor_head_id)",
            "CREATE INDEX idx_conv_char           ON conversations(character_id)",
            "CREATE INDEX idx_conversation_dictionaries_conv ON conversation_dictionaries(conversation_id)",
            "CREATE INDEX idx_conversation_dictionaries_dict ON conversation_dictionaries(dictionary_id)",
            "CREATE INDEX idx_conversation_dictionary_attachments_dictionary\n  ON conversation_dictionary_attachments(dictionary_id)",
            "CREATE INDEX idx_conversation_local_marks_type\n  ON conversation_local_marks(mark_type, updated_at DESC, conversation_id)",
            "CREATE INDEX idx_conversation_world_books_book ON conversation_world_books(world_book_id)",
            "CREATE INDEX idx_conversation_world_books_conv ON conversation_world_books(conversation_id)",
            "CREATE INDEX idx_conversations_archive\n    ON conversations(archived, deleted, last_modified DESC, id DESC)",
            "CREATE INDEX idx_conversations_assistant_identity ON conversations(assistant_kind, assistant_id)",
            "CREATE INDEX idx_conversations_discovery_entity ON conversations(discovery_entity_id)",
            "CREATE INDEX idx_conversations_discovery_owner ON conversations(discovery_owner)",
            "CREATE INDEX idx_conversations_parent ON conversations(parent_conversation_id)",
            "CREATE INDEX idx_conversations_root   ON conversations(root_id)",
            "CREATE INDEX idx_conversations_runtime_backend ON conversations(runtime_backend)",
            "CREATE INDEX idx_conversations_scope_type ON conversations(scope_type)",
            "CREATE INDEX idx_conversations_state ON conversations(state)",
            "CREATE INDEX idx_conversations_topic_label ON conversations(topic_label)",
            "CREATE INDEX idx_conversations_workspace_id ON conversations(workspace_id)",
            "CREATE INDEX idx_convkw_kw ON conversation_keywords(keyword_id)",
            "CREATE INDEX idx_flashcard_templates_name ON flashcard_templates(name)",
            "CREATE INDEX idx_flashcards_deck_id ON flashcards(deck_id)",
            "CREATE INDEX idx_flashcards_next_review ON flashcards(next_review)",
            "CREATE INDEX idx_hook_continuation_receipts_conversation\n    ON console_hook_continuation_receipts(conversation_id)",
            "CREATE INDEX idx_kept_briefings_kept_at ON kept_briefings(kept_at DESC, id DESC)",
            "CREATE INDEX idx_kept_scripts_briefing ON kept_scripts(kept_briefing_id)",
            "CREATE INDEX idx_local_watchlist_runs_batch ON local_watchlist_runs(batch_id)",
            "CREATE INDEX idx_message_attachments_message ON message_attachments(message_id)",
            "CREATE INDEX idx_message_exchanges_capture_detail\nON message_exchanges(capture_detail, message_id)",
            "CREATE INDEX idx_message_exchanges_message\n  ON message_exchanges(message_id)",
            "CREATE INDEX idx_message_generation_metadata_message\n  ON message_generation_metadata(message_id)",
            "CREATE UNIQUE INDEX idx_message_trajectory_conv_seq\n    ON message_trajectory_metadata (conversation_id, seq)",
            "CREATE INDEX idx_message_trajectory_metadata_message\n  ON message_trajectory_metadata(message_id)",
            "CREATE INDEX idx_message_trajectory_msg\n    ON message_trajectory_metadata (message_id)",
            "CREATE INDEX idx_message_trajectory_turn\n    ON message_trajectory_metadata (conversation_id, turn_id, seq)",
            "CREATE UNIQUE INDEX idx_messages_conversation_id_id\n  ON messages(conversation_id, id)",
            "CREATE INDEX idx_messages_feedback ON messages(feedback) WHERE feedback IS NOT NULL",
            "CREATE INDEX idx_messages_role ON messages(role)",
            "CREATE INDEX idx_messages_selected_variant ON messages(variant_of, is_selected_variant)",
            "CREATE INDEX idx_messages_variant_of ON messages(variant_of)",
            "CREATE INDEX idx_messages_variants_by_parent ON messages(parent_message_id, variant_number)",
            "CREATE INDEX idx_mindmap_nodes_mindmap_id ON mindmap_nodes(mindmap_id)",
            "CREATE INDEX idx_msg_gen_meta_message ON message_generation_metadata(message_id)",
            "CREATE INDEX idx_msgs_conv_ts      ON messages(conversation_id,timestamp)",
            "CREATE INDEX idx_msgs_conversation ON messages(conversation_id)",
            "CREATE INDEX idx_msgs_parent       ON messages(parent_message_id)",
            "CREATE INDEX idx_msgs_ranking      ON messages(ranking)",
            "CREATE INDEX idx_msgs_timestamp    ON messages(timestamp)",
            "CREATE INDEX idx_note_folder_memberships_active_folder\n  ON note_folder_memberships(folder_id, note_id) WHERE deleted = 0",
            "CREATE INDEX idx_note_folder_memberships_active_note\n  ON note_folder_memberships(note_id, folder_id) WHERE deleted = 0",
            "CREATE INDEX idx_note_folder_memberships_managed_owner\n  ON note_folder_memberships(\n    owner_id, deleted, folder_id, note_id, owner_active\n  ) WHERE ownership = 'managed'",
            "CREATE INDEX idx_note_folder_memberships_restore_review\n  ON note_folder_memberships(owner_active, owner_id)\n  WHERE deleted = 0 AND ownership = 'managed'",
            "CREATE INDEX idx_note_folders_active_parent\n  ON note_folders(parent_id, normalized_name) WHERE deleted = 0",
            "CREATE INDEX idx_note_links_target\n  ON note_links(target_note_id, source_note_id)",
            "CREATE INDEX idx_note_sync_publication_intents_pending\n  ON note_sync_publication_intents(\n    server_profile_id, dataset_id, note_id, entity_version, intent_id\n  )\n  WHERE acknowledged_at IS NULL AND cancelled_at IS NULL",
            "CREATE INDEX idx_notekw_kw ON note_keywords(keyword_id)",
            "CREATE INDEX idx_notes_file_path ON notes(file_path_on_disk) WHERE file_path_on_disk IS NOT NULL",
            "CREATE UNIQUE INDEX idx_notes_file_path_unique ON notes(file_path_on_disk) WHERE file_path_on_disk IS NOT NULL",
            "CREATE INDEX idx_notes_is_synced ON notes(is_externally_synced) WHERE is_externally_synced = 1",
            "CREATE INDEX idx_notes_last_modified ON notes(last_modified)",
            "CREATE INDEX idx_notes_organization_adoption_reviews_open\n  ON notes_organization_adoption_reviews(server_profile_id, dataset_id, domain, created_at)\n  WHERE state = 'open'",
            "CREATE INDEX idx_notes_organization_heads_cursor\n  ON notes_organization_heads(server_profile_id, dataset_id, server_cursor)",
            "CREATE INDEX idx_notes_organization_heads_note_subject\n  ON notes_organization_heads(\n    CASE\n      WHEN domain = 'notes.folder_link'\n        THEN json_extract(payload_json, '$.note_id')\n      WHEN domain = 'notes.keyword_link'\n        AND json_extract(payload_json, '$.subject_type') = 'note'\n        THEN json_extract(payload_json, '$.subject_id')\n    END,\n    domain,\n    server_profile_id,\n    dataset_id,\n    object_id\n  )\n  WHERE domain = 'notes.folder_link'\n     OR (domain = 'notes.keyword_link'\n         AND json_extract(payload_json, '$.subject_type') = 'note')",
            "CREATE INDEX idx_notes_organization_intents_note_subject_latest\n  ON notes_organization_sync_intents(\n    CASE\n      WHEN domain = 'notes.folder_link'\n        THEN json_extract(payload_json, '$.note_id')\n      WHEN domain = 'notes.keyword_link'\n        AND json_extract(payload_json, '$.subject_type') = 'note'\n        THEN json_extract(payload_json, '$.subject_id')\n    END,\n    server_profile_id,\n    dataset_id,\n    domain,\n    object_id,\n    intent_sequence DESC\n  )\n  WHERE domain = 'notes.folder_link'\n     OR (domain = 'notes.keyword_link'\n         AND json_extract(payload_json, '$.subject_type') = 'note')",
            "CREATE INDEX idx_notes_organization_intents_pending\n  ON notes_organization_sync_intents(server_profile_id, dataset_id, intent_sequence)\n  WHERE acknowledged_at IS NULL",
            "CREATE INDEX idx_notes_sync_excluded ON notes(sync_excluded)",
            "CREATE INDEX idx_notes_sync_root ON notes(sync_root_folder) WHERE sync_root_folder IS NOT NULL",
            "CREATE UNIQUE INDEX idx_persona_visual_assets_version_key\n    ON persona_visual_assets(pack_version_id, asset_key)",
            "CREATE UNIQUE INDEX idx_persona_visual_bindings_persona_active\n    ON persona_visual_bindings(persona_id)\n    WHERE status = 'active'",
            "CREATE INDEX idx_quiz_attempts_quiz_id ON quiz_attempts(quiz_id)",
            "CREATE INDEX idx_quiz_attempts_started_at ON quiz_attempts(started_at)",
            "CREATE INDEX idx_quiz_questions_order ON quiz_questions(quiz_id, order_index, id)",
            "CREATE INDEX idx_quiz_questions_quiz_id ON quiz_questions(quiz_id)",
            "CREATE INDEX idx_quizzes_last_modified ON quizzes(last_modified)",
            "CREATE INDEX idx_quizzes_name ON quizzes(name)",
            "CREATE INDEX idx_quizzes_workspace_id ON quizzes(workspace_id)",
            "CREATE INDEX idx_rag_citation_traces_legacy_message\n  ON rag_citation_traces(legacy_message_id)",
            "CREATE INDEX idx_rag_message_trace_owners_message\n  ON rag_message_trace_owners(message_id)",
            "CREATE INDEX idx_review_history_flashcard_id ON review_history(flashcard_id)",
            "CREATE INDEX idx_site_configs_domain\n    ON site_configs(domain)",
            "CREATE INDEX idx_study_sessions_entity ON study_sessions(entity_type, entity_id)",
            "CREATE INDEX idx_subscription_items_canonical_url ON subscription_items(canonical_url)",
            "CREATE INDEX idx_subscription_items_effective_date ON subscription_items(effective_date DESC)",
            "CREATE INDEX idx_subscription_items_flagged ON subscription_items(is_flagged, status)",
            "CREATE INDEX idx_subscription_items_queued ON subscription_items(queued_for_briefing, status)",
            "CREATE INDEX idx_subscription_items_run_id ON subscription_items(run_id)",
            "CREATE INDEX idx_subscription_items_status_created ON subscription_items(subscription_id, status, created_at)",
            "CREATE INDEX idx_subscription_stats_date ON subscription_stats(date)",
            "CREATE INDEX idx_subscriptions_folder ON subscriptions(folder)",
            "CREATE INDEX idx_subscriptions_last_checked ON subscriptions(last_checked)",
            "CREATE INDEX idx_subscriptions_priority_active ON subscriptions(priority DESC, is_active, is_paused)",
            "CREATE INDEX idx_subscriptions_tags ON subscriptions(tags)",
            "CREATE INDEX idx_sync_conflicts_note ON sync_conflicts(note_id)",
            "CREATE INDEX idx_sync_conflicts_resolution ON sync_conflicts(resolution)",
            "CREATE INDEX idx_sync_conflicts_session ON sync_conflicts(session_id)",
            "CREATE INDEX idx_sync_log_entity ON sync_log(entity,entity_id)",
            "CREATE INDEX idx_sync_log_ts     ON sync_log(timestamp)",
            "CREATE INDEX idx_sync_sessions_started ON sync_sessions(started_at)",
            "CREATE INDEX idx_sync_sessions_status ON sync_sessions(status)",
            "CREATE INDEX idx_topics_parent_id ON topics(parent_id)",
            "CREATE INDEX idx_topics_path_id ON topics(path_id)",
            "CREATE INDEX idx_transcript_annotations_conv_row\n    ON transcript_annotations (conversation_id, row_key)",
            "CREATE INDEX idx_transcript_annotations_message\n  ON transcript_annotations(message_id)",
            "CREATE INDEX idx_url_snapshots_lookup ON url_snapshots(subscription_id, url, created_at)",
            "CREATE INDEX idx_visual_identity_assets_pack_expression\n    ON visual_identity_assets(pack_id, pack_version_id, expression_key, deleted)",
            "CREATE UNIQUE INDEX idx_visual_identity_bindings_actor_active\n    ON visual_identity_bindings(owner_user_id, actor_kind, actor_id)\n    WHERE status = 'active'",
            "CREATE INDEX idx_visual_identity_packs_owner_status\n    ON visual_identity_packs(owner_user_id, status)",
            "CREATE INDEX idx_watchlist_sources_subscription ON watchlist_sources(subscription_id)",
            "CREATE INDEX idx_world_book_entries_book ON world_book_entries(world_book_id)",
            "CREATE INDEX idx_world_book_entries_enabled ON world_book_entries(enabled)",
            "CREATE INDEX idx_world_book_entries_position ON world_book_entries(position)",
            "CREATE INDEX idx_world_books_deleted ON world_books(deleted)",
            "CREATE INDEX idx_world_books_enabled ON world_books(enabled)",
            "CREATE INDEX idx_world_books_name ON world_books(name)",
            "CREATE UNIQUE INDEX rag_citation_traces_import_identity_uq\nON rag_citation_traces(\n  profile_id,\n  import_package_fingerprint,\n  external_trace_id\n)\nWHERE origin = 'imported'",
            "CREATE UNIQUE INDEX rag_citation_traces_server_identity_uq\nON rag_citation_traces(\n  connection_authority_id,\n  origin_scope_id,\n  server_trace_id,\n  wire_schema_version\n)\nWHERE origin = 'server'",
            "CREATE UNIQUE INDEX rag_evidence_snapshots_content_dedupe_uq\nON rag_evidence_snapshots(\n  governance_scope_id,\n  authority_id,\n  confidentiality_policy_id,\n  revocation_scope_id,\n  content_hash\n)\nWHERE content_hash IS NOT NULL",
            "CREATE UNIQUE INDEX rag_message_trace_owners_active_message_uq\nON rag_message_trace_owners(profile_id, message_id, message_revision)\nWHERE state = 'active'",
            "CREATE UNIQUE INDEX uq_briefings_generating_watchlist ON briefings(watchlist_id) WHERE status = 'generating'",
            "CREATE UNIQUE INDEX uq_canvas_documents_id_conversation\n  ON canvas_documents(id, conversation_id)",
            "CREATE UNIQUE INDEX uq_canvas_revisions_id_canvas\n  ON canvas_revisions(id, canvas_id)",
            "CREATE UNIQUE INDEX uq_console_trace_calls_idempotency\n  ON console_trace_calls(idempotency_key)",
            "CREATE UNIQUE INDEX uq_console_trace_calls_owner_sequence\n  ON console_trace_calls(owner_id, segment_id, turn_id, run_id, call_sequence)",
            "CREATE UNIQUE INDEX uq_console_trace_semantic_revisions_live_message\n  ON console_trace_semantic_revisions(live_message_id)\n  WHERE live_message_id IS NOT NULL",
            "CREATE UNIQUE INDEX uq_keyword_collections_sync_id ON keyword_collections(sync_id)",
            "CREATE UNIQUE INDEX uq_keywords_sync_id ON keywords(sync_id)",
            "CREATE UNIQUE INDEX uq_local_watchlist_runs_active_source ON local_watchlist_runs(source_id) WHERE status IN ('queued', 'running')",
            "CREATE UNIQUE INDEX uq_note_folder_memberships_active_owner\n  ON note_folder_memberships(folder_id, note_id, ownership, owner_id)\n  WHERE deleted = 0",
            "CREATE UNIQUE INDEX uq_note_folders_active_normalized_path\n  ON note_folders(normalized_path) WHERE deleted = 0",
            "CREATE UNIQUE INDEX uq_note_folders_sync_id ON note_folders(sync_id)",
            "CREATE UNIQUE INDEX uq_note_organization_receipts_unresolved_note\n  ON note_organization_receipts(note_id)",
            "CREATE TABLE actor_pack_persona_intents (\n    intent_id TEXT PRIMARY KEY\n        CHECK(length(intent_id) = 32\n              AND intent_id = lower(intent_id)\n              AND intent_id NOT GLOB '*[^0-9a-f]*'),\n    persona_id TEXT NOT NULL\n        CHECK(length(persona_id) BETWEEN 1 AND 200\n              AND instr(persona_id, char(0)) = 0),\n    operation TEXT NOT NULL CHECK(operation IN ('create', 'copy', 'update')),\n    state TEXT NOT NULL CHECK(state IN ('prepared', 'committed', 'quarantined')),\n    old_profile_json TEXT CHECK(old_profile_json IS NULL OR length(old_profile_json) <= 2097152),\n    new_profile_json TEXT NOT NULL CHECK(length(new_profile_json) <= 2097152),\n    old_profile_sha256 TEXT\n        CHECK(old_profile_sha256 IS NULL OR (\n              length(old_profile_sha256) = 64\n              AND old_profile_sha256 NOT GLOB '*[^0-9a-f]*')),\n    new_profile_sha256 TEXT NOT NULL\n        CHECK(length(new_profile_sha256) = 64\n              AND new_profile_sha256 NOT GLOB '*[^0-9a-f]*'),\n    old_store_sha256 TEXT NOT NULL\n        CHECK(length(old_store_sha256) = 64\n              AND old_store_sha256 NOT GLOB '*[^0-9a-f]*'),\n    new_store_sha256 TEXT NOT NULL\n        CHECK(length(new_store_sha256) = 64\n              AND new_store_sha256 NOT GLOB '*[^0-9a-f]*'),\n    old_registry_uuid TEXT\n        CHECK(old_registry_uuid IS NULL OR (\n              length(old_registry_uuid) = 36\n              AND old_registry_uuid = lower(old_registry_uuid)\n              AND old_registry_uuid NOT GLOB '*[^0-9a-f-]*'\n              AND length(replace(old_registry_uuid, '-', '')) = 32\n              AND substr(old_registry_uuid, 9, 1) = '-'\n              AND substr(old_registry_uuid, 14, 1) = '-'\n              AND substr(old_registry_uuid, 15, 1) = '4'\n              AND substr(old_registry_uuid, 19, 1) = '-'\n              AND substr(old_registry_uuid, 20, 1) IN ('8', '9', 'a', 'b')\n              AND substr(old_registry_uuid, 24, 1) = '-')),\n    new_registry_uuid TEXT NOT NULL\n        CHECK(length(new_registry_uuid) = 36\n              AND new_registry_uuid = lower(new_registry_uuid)\n              AND new_registry_uuid NOT GLOB '*[^0-9a-f-]*'\n              AND length(replace(new_registry_uuid, '-', '')) = 32\n              AND substr(new_registry_uuid, 9, 1) = '-'\n              AND substr(new_registry_uuid, 14, 1) = '-'\n              AND substr(new_registry_uuid, 15, 1) = '4'\n              AND substr(new_registry_uuid, 19, 1) = '-'\n              AND substr(new_registry_uuid, 20, 1) IN ('8', '9', 'a', 'b')\n              AND substr(new_registry_uuid, 24, 1) = '-'),\n    quarantine_reason TEXT\n        CHECK(quarantine_reason IS NULL OR (\n              length(quarantine_reason) BETWEEN 1 AND 64\n              AND quarantine_reason NOT GLOB '*[^a-z0-9_]*')),\n    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,\n    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP\n)",
            "CREATE TABLE actor_portable_identities (\n    actor_kind TEXT NOT NULL\n        CHECK(actor_kind IN ('character', 'persona')),\n    local_actor_id TEXT NOT NULL\n        CHECK(length(local_actor_id) BETWEEN 1 AND 200\n              AND instr(local_actor_id, char(0)) = 0),\n    portable_uuid TEXT NOT NULL UNIQUE\n        CHECK(length(portable_uuid) = 36\n              AND portable_uuid = lower(portable_uuid)\n              AND portable_uuid NOT GLOB '*[^0-9a-f-]*'\n              AND length(replace(portable_uuid, '-', '')) = 32\n              AND substr(portable_uuid, 9, 1) = '-'\n              AND substr(portable_uuid, 14, 1) = '-'\n              AND substr(portable_uuid, 15, 1) = '4'\n              AND substr(portable_uuid, 19, 1) = '-'\n              AND substr(portable_uuid, 20, 1) IN ('8', '9', 'a', 'b')\n              AND substr(portable_uuid, 24, 1) = '-'),\n    source_portable_uuid TEXT\n        CHECK(source_portable_uuid IS NULL OR (\n              length(source_portable_uuid) = 36\n              AND source_portable_uuid = lower(source_portable_uuid)\n              AND source_portable_uuid NOT GLOB '*[^0-9a-f-]*'\n              AND length(replace(source_portable_uuid, '-', '')) = 32\n              AND substr(source_portable_uuid, 9, 1) = '-'\n              AND substr(source_portable_uuid, 14, 1) = '-'\n              AND substr(source_portable_uuid, 15, 1) = '4'\n              AND substr(source_portable_uuid, 19, 1) = '-'\n              AND substr(source_portable_uuid, 20, 1) IN ('8', '9', 'a', 'b')\n              AND substr(source_portable_uuid, 24, 1) = '-'\n              AND source_portable_uuid <> portable_uuid)),\n    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,\n    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,\n    version INTEGER NOT NULL DEFAULT 1 CHECK(version > 0),\n    PRIMARY KEY(actor_kind, local_actor_id)\n)",
            "CREATE TABLE agent_lessons_seed_state(\n  profile_id TEXT NOT NULL,\n  dataset_id TEXT NOT NULL,\n  scope_mode TEXT NOT NULL CHECK(scope_mode IN ('local_only', 'synchronized')),\n  state TEXT NOT NULL CHECK(state IN ('unknown', 'not_seeded', 'seeded')),\n  folder_sync_id TEXT,\n  seed_fingerprint TEXT NOT NULL CHECK(\n    length(seed_fingerprint) = 64\n    AND seed_fingerprint = lower(seed_fingerprint)\n    AND seed_fingerprint NOT GLOB '*[^0-9a-f]*'\n  ),\n  PRIMARY KEY(profile_id, dataset_id)\n) WITHOUT ROWID",
            "CREATE TABLE briefing_audio (\n                id INTEGER PRIMARY KEY AUTOINCREMENT,\n                script_id INTEGER NOT NULL REFERENCES briefing_scripts(id) ON DELETE CASCADE,\n                voice_snapshot_json TEXT NOT NULL,\n                file_path TEXT,\n                duration_seconds REAL,\n                turn_count INTEGER,\n                status TEXT NOT NULL DEFAULT 'generating',\n                error TEXT,\n                created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,\n                updated_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP\n            )",
            "CREATE TABLE briefing_items (\n    briefing_id INTEGER NOT NULL REFERENCES briefings(id) ON DELETE CASCADE,\n    item_id INTEGER NOT NULL,\n    live_item_id INTEGER REFERENCES subscription_items(id) ON DELETE SET NULL,\n    selection_position INTEGER,\n    citation_position INTEGER,\n    featured INTEGER NOT NULL DEFAULT 0,\n    cited INTEGER NOT NULL DEFAULT 0,\n    item_title TEXT,\n    item_url TEXT,\n    item_published_date TEXT,\n    item_created_at TEXT,\n    item_effective_date TEXT,\n    source_id INTEGER,\n    source_name TEXT,\n    source_type TEXT,\n    source_url TEXT,\n    provenance_version INTEGER NOT NULL,\n    PRIMARY KEY (briefing_id, item_id)\n)",
            "CREATE TABLE briefing_presets (\n                id INTEGER PRIMARY KEY AUTOINCREMENT,\n                name TEXT NOT NULL,\n                style_notes TEXT,\n                provider TEXT,\n                model TEXT,\n                roster_json TEXT NOT NULL,\n                created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,\n                updated_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP\n            )",
            "CREATE TABLE briefing_scripts (\n                id INTEGER PRIMARY KEY AUTOINCREMENT,\n                briefing_id INTEGER NOT NULL REFERENCES briefings(id) ON DELETE CASCADE,\n                preset_id INTEGER,\n                preset_name TEXT NOT NULL,\n                roster_snapshot_json TEXT NOT NULL,\n                turns_json TEXT,\n                status TEXT NOT NULL DEFAULT 'generating',\n                error TEXT,\n                model_used TEXT,\n                created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,\n                updated_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP\n            )",
            "CREATE TABLE briefings (\n                id INTEGER PRIMARY KEY AUTOINCREMENT,\n                watchlist_id INTEGER NOT NULL REFERENCES watchlists(id) ON DELETE CASCADE,\n                status TEXT NOT NULL DEFAULT 'generating',\n                error TEXT,\n                covers_through_item_id INTEGER,\n                covers_from_ts DATETIME,\n                selection_mode TEXT,\n                preset_id INTEGER,\n                model_used TEXT,\n                body_markdown TEXT,\n                item_count INTEGER DEFAULT 0,\n                featured_count INTEGER DEFAULT 0,\n                overflow_count INTEGER DEFAULT 0,\n                created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,\n                updated_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP\n            )",
            "CREATE TABLE buddy_profiles (\n    id TEXT PRIMARY KEY CHECK(length(id) BETWEEN 1 AND 128),\n    name TEXT NOT NULL CHECK(length(name) BETWEEN 1 AND 256),\n    status TEXT NOT NULL DEFAULT 'active' CHECK(status IN ('active','archived','deleted')),\n    source_key TEXT UNIQUE,\n    version INTEGER NOT NULL DEFAULT 1 CHECK(version > 0),\n    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,\n    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP\n)",
            "CREATE TABLE buddy_visual_bindings (\n    id INTEGER PRIMARY KEY AUTOINCREMENT,\n    buddy_id TEXT NOT NULL REFERENCES buddy_profiles(id),\n    buddy_revision INTEGER NOT NULL CHECK(buddy_revision > 0),\n    pack_id INTEGER NOT NULL REFERENCES persona_visual_packs(id),\n    active_version_id INTEGER NOT NULL,\n    status TEXT NOT NULL DEFAULT 'active' CHECK(status IN ('active','archived','deleted')),\n    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,\n    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,\n    version INTEGER NOT NULL DEFAULT 1 CHECK(version > 0),\n    FOREIGN KEY(pack_id,active_version_id) REFERENCES persona_visual_pack_versions(pack_id,id)\n)",
            "CREATE TABLE canvas_conversation_hints(\n  conversation_id TEXT PRIMARY KEY NOT NULL\n    REFERENCES conversations(id) ON DELETE CASCADE,\n  last_canvas_id TEXT NOT NULL,\n  updated_at TEXT NOT NULL\n    CHECK(length(updated_at) > 0),\n  FOREIGN KEY(last_canvas_id, conversation_id)\n    REFERENCES canvas_documents(id, conversation_id) ON DELETE CASCADE\n)",
            "CREATE TABLE canvas_documents(\n  id TEXT PRIMARY KEY NOT NULL\n    CHECK(length(id) = 36),\n  conversation_id TEXT NOT NULL\n    REFERENCES conversations(id) ON DELETE CASCADE,\n  created_at TEXT NOT NULL\n    CHECK(length(created_at) > 0),\n  deleted INTEGER NOT NULL DEFAULT 0\n    CHECK(deleted IN (0, 1)),\n  deleted_at TEXT DEFAULT NULL,\n  CHECK(\n    (deleted = 0 AND deleted_at IS NULL)\n    OR (deleted = 1 AND length(deleted_at) > 0)\n  )\n)",
            "CREATE TABLE canvas_revisions(\n  id TEXT PRIMARY KEY NOT NULL\n    CHECK(length(id) = 36),\n  canvas_id TEXT NOT NULL\n    REFERENCES canvas_documents(id) ON DELETE CASCADE,\n  parent_revision_id TEXT DEFAULT NULL,\n  sequence INTEGER NOT NULL\n    CHECK(sequence > 0),\n  title TEXT NOT NULL\n    CHECK(length(title) > 0),\n  runtime_profile TEXT NOT NULL\n    CHECK(\n      length(runtime_profile) BETWEEN 3 AND 64\n      AND runtime_profile = lower(runtime_profile)\n      AND substr(runtime_profile, 1, 1) GLOB '[a-z]'\n      AND runtime_profile NOT GLOB '*[^a-z0-9-]*'\n      AND instr(runtime_profile, '-') > 1\n      AND runtime_profile NOT LIKE '%--%'\n      AND substr(runtime_profile, -1) <> '-'\n    ),\n  html TEXT NOT NULL,\n  content_sha256 TEXT NOT NULL\n    CHECK(\n      length(content_sha256) = 64\n      AND content_sha256 NOT GLOB '*[^0-9a-f]*'\n    ),\n  html_bytes INTEGER NOT NULL\n    CHECK(html_bytes >= 0 AND html_bytes = length(CAST(html AS BLOB))),\n  actor_kind TEXT NOT NULL\n    CHECK(actor_kind IN ('assistant', 'user_rename', 'user_import')),\n  origin_message_id TEXT NOT NULL\n    REFERENCES messages(id) ON DELETE RESTRICT,\n  origin_turn_id TEXT NOT NULL\n    CHECK(length(origin_turn_id) > 0),\n  created_at TEXT NOT NULL\n    CHECK(length(created_at) > 0),\n  deleted_at TEXT DEFAULT NULL,\n  CHECK(\n    typeof(html) = 'text'\n    AND canvas_revision_payload_valid(\n      CAST(html AS BLOB), content_sha256, html_bytes\n    ) = 1\n  ),\n  CHECK(\n    (sequence = 1 AND parent_revision_id IS NULL)\n    OR (sequence > 1 AND parent_revision_id IS NOT NULL)\n  ),\n  FOREIGN KEY(parent_revision_id, canvas_id)\n    REFERENCES canvas_revisions(id, canvas_id)\n)",
            "CREATE TABLE character_cards(\n  id            INTEGER  PRIMARY KEY AUTOINCREMENT,\n  name          TEXT     UNIQUE NOT NULL,\n  description   TEXT,\n  personality   TEXT,\n  scenario      TEXT,\n  system_prompt TEXT,\n  image                     BLOB,\n  post_history_instructions TEXT,\n  first_message             TEXT,\n  message_example           TEXT,\n  creator_notes             TEXT,\n  alternate_greetings       TEXT,\n  tags                      TEXT,\n  creator                   TEXT,\n  character_version         TEXT,\n  extensions                TEXT,\n  created_at    DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,\n  last_modified DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,\n  deleted       BOOLEAN  NOT NULL DEFAULT 0,\n  client_id     TEXT     NOT NULL DEFAULT 'unknown',\n  version       INTEGER  NOT NULL DEFAULT 1\n)",
            "CREATE VIRTUAL TABLE character_cards_fts\nUSING fts5(\n  name, description, personality, scenario, system_prompt,\n  content='character_cards',\n  content_rowid='id'\n)",
            "CREATE TABLE 'character_cards_fts_config'(k PRIMARY KEY, v) WITHOUT ROWID",
            "CREATE TABLE 'character_cards_fts_data'(id INTEGER PRIMARY KEY, block BLOB)",
            "CREATE TABLE 'character_cards_fts_docsize'(id INTEGER PRIMARY KEY, sz BLOB)",
            "CREATE TABLE 'character_cards_fts_idx'(segid, term, pgno, PRIMARY KEY(segid, term)) WITHOUT ROWID",
            "CREATE VIRTUAL TABLE character_conversation_fts USING fts5(\n  character_label,\n  title,\n  body,\n  content='character_conversation_search_documents',\n  content_rowid='document_id'\n)",
            "CREATE TABLE 'character_conversation_fts_config'(k PRIMARY KEY, v) WITHOUT ROWID",
            "CREATE TABLE 'character_conversation_fts_data'(id INTEGER PRIMARY KEY, block BLOB)",
            "CREATE TABLE 'character_conversation_fts_docsize'(id INTEGER PRIMARY KEY, sz BLOB)",
            "CREATE TABLE 'character_conversation_fts_idx'(segid, term, pgno, PRIMARY KEY(segid, term)) WITHOUT ROWID",
            "CREATE TABLE character_conversation_search_dirty(\n  conversation_id TEXT PRIMARY KEY NOT NULL,\n  data_authority_id TEXT NOT NULL,\n  source_revision INTEGER NOT NULL CHECK(source_revision >= 0),\n  enqueued_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP\n)",
            "CREATE TABLE character_conversation_search_documents(\n  document_id INTEGER PRIMARY KEY AUTOINCREMENT,\n  data_authority_id TEXT NOT NULL,\n  conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,\n  character_id INTEGER NOT NULL REFERENCES character_cards(id) ON DELETE CASCADE,\n  character_label TEXT NOT NULL,\n  title TEXT NOT NULL,\n  body TEXT NOT NULL,\n  eligibility_digest TEXT NOT NULL,\n  validated_eligibility_digest TEXT NOT NULL,\n  source_revision INTEGER NOT NULL CHECK(source_revision >= 0),\n  generation_id TEXT NOT NULL\n    REFERENCES character_conversation_search_generations(generation_id) ON DELETE CASCADE,\n  UNIQUE(data_authority_id, generation_id, conversation_id)\n)",
            "CREATE TABLE character_conversation_search_generations(\n  generation_id TEXT PRIMARY KEY NOT NULL,\n  data_authority_id TEXT NOT NULL,\n  status TEXT NOT NULL CHECK(status IN ('building', 'ready', 'failed')),\n  policy_version INTEGER NOT NULL CHECK(policy_version > 0),\n  source_revision INTEGER NOT NULL CHECK(source_revision >= 0),\n  processed_conversations INTEGER NOT NULL DEFAULT 0 CHECK(processed_conversations >= 0),\n  error_code TEXT,\n  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,\n  completed_at TEXT,\n  lease_expires_at TEXT,\n  updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP\n)",
            "CREATE TABLE character_conversation_search_revision(\n  singleton_id INTEGER PRIMARY KEY CHECK(singleton_id = 1),\n  data_revision INTEGER NOT NULL CHECK(data_revision >= 0),\n  updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP\n)",
            "CREATE TABLE character_conversation_search_state(\n  singleton_id INTEGER PRIMARY KEY CHECK(singleton_id = 1),\n  data_authority_id TEXT,\n  active_policy_version INTEGER,\n  activated INTEGER NOT NULL DEFAULT 0 CHECK(activated IN (0, 1)),\n  updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP\n)",
            "CREATE TABLE character_expression_images(\n  id            INTEGER PRIMARY KEY AUTOINCREMENT,\n  character_id  INTEGER NOT NULL REFERENCES character_cards(id) ON DELETE CASCADE ON UPDATE CASCADE,\n  state_id      TEXT    NOT NULL,\n  image         BLOB    NOT NULL,\n  mime          TEXT,\n  created_at    TEXT    NOT NULL DEFAULT (STRFTIME('%Y-%m-%dT%H:%M:%fZ','NOW')),\n  updated_at    TEXT    NOT NULL DEFAULT (STRFTIME('%Y-%m-%dT%H:%M:%fZ','NOW')),\n  deleted       INTEGER NOT NULL DEFAULT 0,\n  UNIQUE(character_id, state_id)\n)",
            "CREATE TABLE chat_dictionaries(\n  id              INTEGER  PRIMARY KEY AUTOINCREMENT,\n  name            TEXT     UNIQUE NOT NULL,\n  description     TEXT,\n  file_path       TEXT,\n  content         TEXT,\n  entries_json    TEXT,     -- JSON array of ChatDictionary objects\n  strategy        TEXT     DEFAULT 'sorted_evenly',\n  max_tokens      INTEGER  DEFAULT 1000,\n  enabled         BOOLEAN  NOT NULL DEFAULT 1,\n  created_at      DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,\n  last_modified   DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,\n  deleted         BOOLEAN  NOT NULL DEFAULT 0,\n  client_id       TEXT     NOT NULL DEFAULT 'unknown',\n  version         INTEGER  NOT NULL DEFAULT 1\n)",
            "CREATE VIRTUAL TABLE chat_dictionaries_fts\nUSING fts5(\n  name, description, content,\n  content='chat_dictionaries',\n  content_rowid='id'\n)",
            "CREATE TABLE 'chat_dictionaries_fts_config'(k PRIMARY KEY, v) WITHOUT ROWID",
            "CREATE TABLE 'chat_dictionaries_fts_data'(id INTEGER PRIMARY KEY, block BLOB)",
            "CREATE TABLE 'chat_dictionaries_fts_docsize'(id INTEGER PRIMARY KEY, sz BLOB)",
            "CREATE TABLE 'chat_dictionaries_fts_idx'(segid, term, pgno, PRIMARY KEY(segid, term)) WITHOUT ROWID",
            "CREATE TABLE collection_keywords(\n  collection_id INTEGER NOT NULL REFERENCES keyword_collections(id) ON DELETE CASCADE ON UPDATE CASCADE,\n  keyword_id    INTEGER NOT NULL REFERENCES keywords(id)            ON DELETE CASCADE ON UPDATE CASCADE,\n  created_at    DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,\n  PRIMARY KEY(collection_id,keyword_id)\n)",
            "CREATE TABLE console_auxiliary_attempts(\n  operation_id             TEXT PRIMARY KEY NOT NULL,\n  conversation_id          TEXT NOT NULL\n                               REFERENCES conversations(id)\n                               ON DELETE CASCADE ON UPDATE CASCADE,\n  purpose                  TEXT NOT NULL,\n  provider                 TEXT NOT NULL,\n  model                    TEXT NOT NULL,\n  requested_output_cap     INTEGER NOT NULL CHECK(requested_output_cap > 0),\n  estimated_input_tokens   INTEGER NOT NULL CHECK(estimated_input_tokens >= 0),\n  status                   TEXT NOT NULL\n                                CHECK(status IN ('started','succeeded','failed','cancelled','stale','timed_out')),\n  started_at               DATETIME NOT NULL,\n  finished_at              DATETIME,\n  elapsed_ms               INTEGER CHECK(elapsed_ms >= 0),\n  pricing_provenance_json  TEXT,\n  provider_usage_json      TEXT\n, failure_reason TEXT\n  CHECK(\n    failure_reason IS NULL\n    OR (\n      status IN ('failed', 'cancelled', 'stale', 'timed_out')\n      AND length(failure_reason) BETWEEN 1 AND 64\n      AND failure_reason GLOB '[a-z]*'\n      AND failure_reason NOT GLOB '*[^a-z_]*'\n    )\n  ))",
            "CREATE TABLE console_conversation_capture_policy(\n  conversation_id TEXT PRIMARY KEY NOT NULL\n    REFERENCES conversations(id) ON DELETE CASCADE,\n  capture_detail TEXT NULL CHECK (capture_detail IN ('safe', 'full')),\n  capture_enabled INTEGER NULL CHECK (capture_enabled IN (0, 1)),\n  pii_redaction_enabled INTEGER NULL CHECK (pii_redaction_enabled IN (0, 1)),\n  updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,\n  CHECK (\n    capture_detail IS NOT NULL\n    OR capture_enabled IS NOT NULL\n    OR pii_redaction_enabled IS NOT NULL\n  )\n)",
            "CREATE TABLE console_conversation_context_policy(\n  conversation_id      TEXT PRIMARY KEY\n                            REFERENCES conversations(id)\n                            ON DELETE CASCADE ON UPDATE CASCADE,\n  budget_mode          TEXT CHECK(budget_mode IN ('automatic','custom')),\n  custom_budget_tokens INTEGER CHECK(custom_budget_tokens > 0),\n  compaction_mode      TEXT CHECK(compaction_mode IN ('ask','automatic','off')),\n  trigger_ratio        REAL CHECK(trigger_ratio > 0 AND trigger_ratio <= 0.95),\n  target_ratio         REAL CHECK(target_ratio > 0 AND target_ratio < 1),\n  summary_max_tokens   INTEGER CHECK(summary_max_tokens > 0),\n  failure_behavior     TEXT CHECK(failure_behavior IN ('stop_and_ask','omit_older_context')),\n  carry_forward_mode   TEXT CHECK(carry_forward_mode IN ('memory_with_recent_turns','memory_with_latest_exchange')),\n  policy_revision      INTEGER NOT NULL DEFAULT 1 CHECK(policy_revision > 0),\n  updated_at           DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP\n, compaction_representation TEXT\n    CHECK(compaction_representation IN ('text_summary','visual_transcript','hybrid')))",
            "CREATE TABLE console_conversation_library_policy (\n    conversation_id TEXT PRIMARY KEY\n        REFERENCES conversations(id)\n        ON DELETE CASCADE ON UPDATE CASCADE,\n    schema_version INTEGER NOT NULL DEFAULT 1\n        CHECK(schema_version > 0),\n    auto_retrieve_on_send INTEGER NOT NULL DEFAULT 0\n        CHECK(auto_retrieve_on_send IN (0, 1)),\n    assistant_library_access INTEGER NOT NULL DEFAULT 0\n        CHECK(assistant_library_access IN (0, 1)),\n    policy_revision INTEGER NOT NULL DEFAULT 1\n        CHECK(policy_revision > 0),\n    updated_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP\n)",
            "CREATE TABLE console_conversation_memories(\n  id                       TEXT PRIMARY KEY,\n  conversation_id          TEXT NOT NULL\n                               REFERENCES conversations(id)\n                               ON DELETE CASCADE ON UPDATE CASCADE,\n  boundary_message_id      TEXT,\n  captured_leaf_message_id TEXT,\n  lineage_json             TEXT NOT NULL DEFAULT '[]',\n  summary_text             TEXT NOT NULL,\n  provider                 TEXT,\n  model                    TEXT,\n  prompt_id                TEXT,\n  prompt_revision          INTEGER CHECK(prompt_revision > 0),\n  prompt_digest            TEXT,\n  selected_units_json      TEXT NOT NULL DEFAULT '[]',\n  summarized_prefix_digest TEXT,\n  input_tokens             INTEGER CHECK(input_tokens >= 0),\n  output_tokens            INTEGER CHECK(output_tokens >= 0),\n  before_tokens            INTEGER CHECK(before_tokens >= 0),\n  after_tokens             INTEGER CHECK(after_tokens >= 0),\n  created_at               DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,\n  revision                 INTEGER NOT NULL DEFAULT 1 CHECK(revision > 0),\n  active                   INTEGER NOT NULL DEFAULT 1 CHECK(active IN (0,1)),\n  source_kind              TEXT NOT NULL DEFAULT 'generated'\n                                CHECK(source_kind IN ('generated','legacy')),\n  reset_at                 DATETIME,\n  FOREIGN KEY (conversation_id, boundary_message_id)\n    REFERENCES messages(conversation_id, id)\n    ON DELETE CASCADE ON UPDATE CASCADE,\n  FOREIGN KEY (conversation_id, captured_leaf_message_id)\n    REFERENCES messages(conversation_id, id)\n    ON DELETE CASCADE ON UPDATE CASCADE\n)",
            "CREATE TABLE console_conversation_memory_scopes(\n  memory_id                   TEXT NOT NULL,\n  conversation_id             TEXT NOT NULL\n                                  REFERENCES conversations(id)\n                                  ON DELETE CASCADE ON UPDATE CASCADE,\n  coverage_kind               TEXT NOT NULL\n                                  CHECK(coverage_kind IN ('prefix', 'range')),\n  origin_kind                 TEXT NOT NULL\n                                  CHECK(origin_kind IN ('automatic', 'manual_rewind')),\n  selection_anchor_message_id TEXT,\n  PRIMARY KEY (memory_id),\n  FOREIGN KEY (memory_id, conversation_id)\n    REFERENCES console_conversation_memories(id, conversation_id)\n    ON DELETE CASCADE ON UPDATE CASCADE,\n  FOREIGN KEY (conversation_id, selection_anchor_message_id)\n    REFERENCES messages(conversation_id, id)\n    ON DELETE RESTRICT ON UPDATE CASCADE,\n  CHECK(\n    (origin_kind = 'automatic'\n      AND coverage_kind = 'prefix'\n      AND selection_anchor_message_id IS NULL)\n    OR\n    (origin_kind = 'manual_rewind'\n      AND selection_anchor_message_id IS NOT NULL)\n  )\n)",
            "CREATE TABLE console_conversation_memory_selections(\n  sequence              INTEGER PRIMARY KEY AUTOINCREMENT,\n  selection_id          TEXT NOT NULL UNIQUE,\n  conversation_id       TEXT NOT NULL\n                           REFERENCES conversations(id)\n                           ON DELETE CASCADE ON UPDATE CASCADE,\n  activation_message_id TEXT NOT NULL,\n  selected_memory_id    TEXT,\n  event_kind            TEXT NOT NULL CHECK(event_kind IN ('select', 'reset')),\n  suppresses_legacy     INTEGER NOT NULL DEFAULT 0 CHECK(suppresses_legacy IN (0, 1)),\n  created_at            DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,\n  revision              INTEGER NOT NULL DEFAULT 1 CHECK(revision > 0),\n  active                INTEGER NOT NULL DEFAULT 1 CHECK(active IN (0, 1)),\n  FOREIGN KEY (conversation_id, activation_message_id)\n    REFERENCES messages(conversation_id, id)\n    ON DELETE RESTRICT ON UPDATE CASCADE,\n  FOREIGN KEY (selected_memory_id, conversation_id)\n    REFERENCES console_conversation_memories(id, conversation_id)\n    ON DELETE RESTRICT ON UPDATE CASCADE,\n  CHECK(\n    (event_kind = 'select' AND selected_memory_id IS NOT NULL)\n    OR\n    (event_kind = 'reset' AND selected_memory_id IS NULL)\n  )\n)",
            "CREATE TABLE console_dispatch_checkpoints (\n    assistant_message_id TEXT PRIMARY KEY\n        REFERENCES messages(id) ON DELETE CASCADE,\n    user_message_id TEXT NOT NULL\n        REFERENCES messages(id) ON DELETE CASCADE,\n    conversation_id TEXT NOT NULL\n        REFERENCES conversations(id) ON DELETE CASCADE,\n    schema_version INTEGER NOT NULL DEFAULT 1\n        CHECK(schema_version > 0),\n    preparation_id TEXT NOT NULL UNIQUE,\n    attempt_id TEXT NOT NULL,\n    state TEXT NOT NULL\n        CHECK(state IN ('accepted', 'dispatch_started')),\n    checkpoint_revision INTEGER NOT NULL DEFAULT 1\n        CHECK(checkpoint_revision > 0),\n    user_message_version INTEGER NOT NULL\n        CHECK(user_message_version > 0),\n    assistant_message_version INTEGER NOT NULL\n        CHECK(assistant_message_version > 0),\n    origin TEXT NOT NULL CHECK(origin IN ('manual', 'queued')),\n    queue_entry_id TEXT,\n    frozen_authority_json TEXT NOT NULL,\n    resolved_destination_json TEXT NOT NULL,\n    reconstructability_json TEXT NOT NULL,\n    created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,\n    updated_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP\n)",
            "CREATE TABLE console_hook_continuation_receipts (\n    parent_turn_id TEXT NOT NULL CHECK(length(parent_turn_id) > 0),\n    stop_event_id TEXT NOT NULL CHECK(length(stop_event_id) > 0),\n    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,\n    parent_assistant_message_id TEXT NOT NULL REFERENCES messages(id) ON DELETE CASCADE,\n    assistant_message_id TEXT NOT NULL,\n    chain_id TEXT NOT NULL CHECK(length(chain_id) > 0),\n    admitted_turns INTEGER NOT NULL CHECK(admitted_turns BETWEEN 1 AND 3),\n    initiator TEXT NOT NULL CHECK(initiator = 'hook_continuation'),\n    PRIMARY KEY(parent_turn_id, stop_event_id)\n)",
            "CREATE TABLE console_trace_artifacts(\n  artifact_id TEXT PRIMARY KEY NOT NULL,\n  identity_digest TEXT NOT NULL\n    CHECK(length(identity_digest) = 64)\n    CHECK(identity_digest NOT GLOB '*[^0-9a-f]*'),\n  media_type TEXT NOT NULL CHECK(length(media_type) > 0),\n  normalization_version TEXT NOT NULL CHECK(length(normalization_version) > 0),\n  sanitized_bytes BLOB NOT NULL,\n  byte_length INTEGER NOT NULL CHECK(byte_length >= 0),\n  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,\n  CHECK(typeof(sanitized_bytes) = 'blob'),\n  CHECK(length(sanitized_bytes) = byte_length)\n)",
            "CREATE TABLE console_trace_calls(\n  call_id TEXT PRIMARY KEY NOT NULL,\n  owner_id TEXT NOT NULL REFERENCES console_trace_owners(owner_id),\n  segment_id TEXT NOT NULL REFERENCES console_trace_segments(segment_id),\n  turn_id TEXT NOT NULL,\n  run_id TEXT NOT NULL,\n  call_sequence INTEGER NOT NULL CHECK(call_sequence >= 0),\n  idempotency_key TEXT NOT NULL CHECK(length(idempotency_key) > 0),\n  policy_id TEXT NOT NULL REFERENCES console_trace_policies(policy_id),\n  state TEXT NOT NULL DEFAULT 'reserved' CHECK(state IN (\n    'reserved', 'not_dispatched', 'dispatch_started', 'dispatch_unknown',\n    'response_started', 'complete', 'stopped', 'error', 'interrupted',\n    'abandoned'\n  )),\n  surface_node_id TEXT DEFAULT NULL REFERENCES console_trace_surface_nodes(node_id),\n  request_header_id TEXT DEFAULT NULL\n    REFERENCES console_trace_request_headers(header_id),\n  provider_name TEXT DEFAULT NULL,\n  model_name TEXT DEFAULT NULL,\n  route_identity TEXT DEFAULT NULL,\n  dispatch_started_at TEXT DEFAULT NULL,\n  response_started_at TEXT DEFAULT NULL,\n  settled_at TEXT DEFAULT NULL,\n  provider_inactive_at TEXT DEFAULT NULL,\n  outcome TEXT DEFAULT NULL CHECK(outcome IS NULL OR outcome IN (\n    'complete', 'stopped', 'error', 'interrupted', 'abandoned'\n  )),\n  usage_json TEXT DEFAULT NULL\n    CHECK(usage_json IS NULL OR\n          (json_valid(usage_json) AND json_type(usage_json) = 'object')),\n  integrity_state TEXT NOT NULL DEFAULT 'pending'\n    CHECK(integrity_state IN ('pending', 'complete', 'incomplete')),\n  omission_reason_code TEXT DEFAULT NULL,\n  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP, reservation_provenance TEXT NOT NULL\n  DEFAULT 'crash_durable_reserved'\n  CHECK(reservation_provenance IN (\n    'crash_durable_reserved', 'post_dispatch_promoted'\n  )), import_reason_code TEXT DEFAULT NULL\n  CHECK(import_reason_code IS NULL OR\n        import_reason_code = 'provisional_voice_promoted'),\n  CHECK(\n    (surface_node_id IS NULL AND request_header_id IS NULL) OR\n    (surface_node_id IS NOT NULL AND request_header_id IS NOT NULL)\n  ),\n  CHECK(\n    (provider_name IS NULL AND model_name IS NULL AND route_identity IS NULL) OR\n    (provider_name IS NOT NULL AND model_name IS NOT NULL AND\n     route_identity IS NOT NULL)\n  ),\n  CHECK(\n    state IN ('reserved', 'not_dispatched') OR\n    (surface_node_id IS NOT NULL AND request_header_id IS NOT NULL AND\n     provider_name IS NOT NULL AND dispatch_started_at IS NOT NULL)\n  ),\n  CHECK(\n    (state IN ('complete', 'stopped', 'error', 'interrupted', 'abandoned') AND\n     outcome = state) OR\n    (state NOT IN ('complete', 'stopped', 'error', 'interrupted', 'abandoned') AND\n     outcome IS NULL)\n  ),\n  CHECK(\n    (state = 'reserved' AND dispatch_started_at IS NULL AND\n     response_started_at IS NULL AND settled_at IS NULL AND\n     provider_inactive_at IS NULL) OR\n    (state = 'not_dispatched' AND dispatch_started_at IS NULL AND\n     response_started_at IS NULL AND settled_at IS NOT NULL AND\n     provider_inactive_at IS NULL) OR\n    (state = 'dispatch_started' AND dispatch_started_at IS NOT NULL AND\n     response_started_at IS NULL AND settled_at IS NULL AND\n     provider_inactive_at IS NULL) OR\n    (state = 'dispatch_unknown' AND dispatch_started_at IS NOT NULL AND\n     response_started_at IS NULL AND settled_at IS NOT NULL AND\n     provider_inactive_at IS NULL) OR\n    (state = 'response_started' AND dispatch_started_at IS NOT NULL AND\n     response_started_at IS NOT NULL AND settled_at IS NULL AND\n     provider_inactive_at IS NULL) OR\n    (state IN ('complete', 'stopped', 'interrupted') AND\n     dispatch_started_at IS NOT NULL AND response_started_at IS NOT NULL AND\n     settled_at IS NOT NULL AND provider_inactive_at IS NULL) OR\n    (state = 'error' AND dispatch_started_at IS NOT NULL AND\n     settled_at IS NOT NULL AND provider_inactive_at IS NULL) OR\n    (state = 'abandoned' AND dispatch_started_at IS NOT NULL AND\n     response_started_at IS NULL AND settled_at IS NOT NULL AND\n     provider_inactive_at IS NOT NULL)\n  ),\n  CHECK(\n    usage_json IS NULL OR\n    state IN ('complete', 'stopped', 'error', 'interrupted', 'abandoned')\n  )\n)",
            "CREATE TABLE console_trace_compaction_state(\n  singleton_id INTEGER PRIMARY KEY NOT NULL CHECK(singleton_id = 1),\n  status TEXT NOT NULL DEFAULT 'pending'\n    CHECK(status IN ('pending', 'running', 'complete')),\n  reason_code TEXT NOT NULL DEFAULT 'awaiting_gc'\n    CHECK(length(reason_code) BETWEEN 1 AND 64),\n  last_gc_request_id TEXT DEFAULT NULL\n    CHECK(last_gc_request_id IS NULL OR length(last_gc_request_id) BETWEEN 1 AND 128),\n  attempt_id TEXT DEFAULT NULL\n    CHECK(attempt_id IS NULL OR length(attempt_id) BETWEEN 1 AND 128),\n  retry_count INTEGER NOT NULL DEFAULT 0 CHECK(retry_count BETWEEN 0 AND 32),\n  next_retry_at TEXT DEFAULT NULL,\n  progress_basis_points INTEGER NOT NULL DEFAULT 0\n    CHECK(progress_basis_points BETWEEN 0 AND 10000),\n  allocated_bytes_before INTEGER NOT NULL DEFAULT 0 CHECK(allocated_bytes_before >= 0),\n  allocated_bytes_after INTEGER NOT NULL DEFAULT 0 CHECK(allocated_bytes_after >= 0),\n  freelist_bytes_before INTEGER NOT NULL DEFAULT 0 CHECK(freelist_bytes_before >= 0),\n  freelist_bytes_after INTEGER NOT NULL DEFAULT 0 CHECK(freelist_bytes_after >= 0),\n  wal_bytes_before INTEGER NOT NULL DEFAULT 0 CHECK(wal_bytes_before >= 0),\n  wal_bytes_after INTEGER NOT NULL DEFAULT 0 CHECK(wal_bytes_after >= 0),\n  logical_live_bytes INTEGER NOT NULL DEFAULT 0 CHECK(logical_live_bytes >= 0),\n  started_at TEXT DEFAULT NULL,\n  completed_at TEXT DEFAULT NULL,\n  updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP\n)",
            "CREATE TABLE console_trace_events(\n  event_id TEXT PRIMARY KEY NOT NULL,\n  segment_id TEXT NOT NULL REFERENCES console_trace_segments(segment_id),\n  sequence INTEGER NOT NULL CHECK(sequence >= 0),\n  event_type TEXT NOT NULL CHECK(event_type IN (\n    'turn_boundary', 'call_boundary', 'surface_append', 'surface_replace',\n    'tool_call', 'tool_result', 'request_header_selection',\n    'provider_route_selection', 'response_selection', 'call_outcome',\n    'usage', 'gap'\n  )),\n  turn_id TEXT DEFAULT NULL,\n  call_id TEXT DEFAULT NULL REFERENCES console_trace_calls(call_id),\n  surface_node_id TEXT DEFAULT NULL REFERENCES console_trace_surface_nodes(node_id),\n  surface_replacement_id TEXT DEFAULT NULL\n    REFERENCES console_trace_surface_replacements(replacement_id),\n  request_header_id TEXT DEFAULT NULL\n    REFERENCES console_trace_request_headers(header_id),\n  semantic_revision_id TEXT DEFAULT NULL\n    REFERENCES console_trace_semantic_revisions(revision_id),\n  artifact_id TEXT DEFAULT NULL REFERENCES console_trace_artifacts(artifact_id),\n  omission_reason_code TEXT DEFAULT NULL,\n  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,\n  UNIQUE(segment_id, sequence),\n  CHECK(semantic_revision_id IS NULL OR artifact_id IS NULL),\n  CHECK(event_type <> 'surface_append' OR surface_node_id IS NOT NULL),\n  CHECK(event_type <> 'surface_replace' OR surface_replacement_id IS NOT NULL),\n  CHECK(event_type <> 'request_header_selection' OR request_header_id IS NOT NULL),\n  CHECK(event_type NOT IN (\n    'call_boundary', 'response_selection', 'call_outcome', 'usage'\n  ) OR call_id IS NOT NULL),\n  CHECK(event_type <> 'gap' OR omission_reason_code IS NOT NULL)\n)",
            "CREATE TABLE console_trace_gc_marks(\n  request_id TEXT NOT NULL REFERENCES console_trace_gc_runs(request_id),\n  entity_kind TEXT NOT NULL CHECK(length(entity_kind) > 0),\n  entity_id TEXT NOT NULL CHECK(length(entity_id) > 0),\n  marked_epoch INTEGER NOT NULL CHECK(marked_epoch >= 0),\n  PRIMARY KEY(request_id, entity_kind, entity_id)\n)",
            "CREATE TABLE console_trace_gc_runs(\n  request_id TEXT PRIMARY KEY NOT NULL,\n  status TEXT NOT NULL DEFAULT 'pending'\n    CHECK(status IN ('pending', 'marked', 'completed', 'stale_epoch')),\n  operation_kind TEXT NOT NULL DEFAULT 'collect'\n    CHECK(operation_kind IN ('collect', 'purge_conversation')),\n  target_conversation_id TEXT DEFAULT NULL,\n  target_owner_id TEXT DEFAULT NULL,\n  target_root_segment_id TEXT DEFAULT NULL,\n  marked_epoch INTEGER DEFAULT NULL CHECK(marked_epoch IS NULL OR marked_epoch >= 0),\n  swept_epoch INTEGER DEFAULT NULL CHECK(swept_epoch IS NULL OR swept_epoch >= 0),\n  result_json TEXT DEFAULT NULL\n    CHECK(result_json IS NULL OR (json_valid(result_json) AND json_type(result_json) = 'object')),\n  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,\n  updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,\n  CHECK(\n    (operation_kind = 'collect'\n      AND target_conversation_id IS NULL\n      AND target_owner_id IS NULL\n      AND target_root_segment_id IS NULL)\n    OR\n    (operation_kind = 'purge_conversation'\n      AND length(target_conversation_id) > 0\n      AND length(target_owner_id) > 0\n      AND length(target_root_segment_id) > 0)\n  )\n)",
            "CREATE TABLE console_trace_gc_segment_scopes(\n  request_id TEXT NOT NULL REFERENCES console_trace_gc_runs(request_id),\n  segment_id TEXT NOT NULL REFERENCES console_trace_segments(segment_id),\n  through_sequence INTEGER DEFAULT NULL\n    CHECK(through_sequence IS NULL OR through_sequence >= 0),\n  PRIMARY KEY(request_id, segment_id)\n)",
            "CREATE TABLE console_trace_graph_epoch(\n  singleton_id INTEGER PRIMARY KEY NOT NULL CHECK(singleton_id = 1),\n  epoch INTEGER NOT NULL DEFAULT 0 CHECK(epoch >= 0),\n  updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP\n)",
            "CREATE TABLE console_trace_header_components(\n  header_id TEXT NOT NULL REFERENCES console_trace_request_headers(header_id),\n  component_kind TEXT NOT NULL CHECK(length(component_kind) > 0),\n  ordinal INTEGER NOT NULL CHECK(ordinal >= 0),\n  artifact_id TEXT NOT NULL REFERENCES console_trace_artifacts(artifact_id),\n  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,\n  PRIMARY KEY(header_id, component_kind, ordinal)\n)",
            "CREATE TABLE console_trace_maintenance_state(\n  singleton_id INTEGER PRIMARY KEY NOT NULL CHECK(singleton_id = 1),\n  state TEXT NOT NULL DEFAULT 'idle'\n    CHECK(state IN ('idle', 'marking', 'sweeping', 'compacting')),\n  lease_id TEXT DEFAULT NULL,\n  lease_owner TEXT DEFAULT NULL,\n  lease_expires_at TEXT DEFAULT NULL,\n  marked_epoch INTEGER DEFAULT NULL CHECK(marked_epoch IS NULL OR marked_epoch >= 0),\n  updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,\n  CHECK(\n    (state = 'idle' AND lease_id IS NULL AND lease_owner IS NULL AND\n     lease_expires_at IS NULL AND marked_epoch IS NULL) OR\n    (state <> 'idle' AND lease_id IS NOT NULL AND lease_owner IS NOT NULL AND\n     lease_expires_at IS NOT NULL)\n  )\n)",
            "CREATE TABLE console_trace_migration_state(\n  migration_name TEXT PRIMARY KEY NOT NULL,\n  status TEXT NOT NULL DEFAULT 'pending'\n    CHECK(status IN ('pending', 'running', 'logical_complete', 'failed')),\n  last_exchange_id INTEGER DEFAULT NULL CHECK(last_exchange_id IS NULL OR last_exchange_id >= 0),\n  processed_rows INTEGER NOT NULL DEFAULT 0 CHECK(processed_rows >= 0),\n  processed_bytes INTEGER NOT NULL DEFAULT 0 CHECK(processed_bytes >= 0),\n  updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP\n)",
            "CREATE TABLE console_trace_owners(\n  owner_id TEXT PRIMARY KEY NOT NULL,\n  conversation_id TEXT UNIQUE DEFAULT NULL\n    REFERENCES conversations(id) ON DELETE SET NULL,\n  root_segment_id TEXT NOT NULL REFERENCES console_trace_segments(segment_id),\n  attached INTEGER NOT NULL DEFAULT 1 CHECK(attached IN (0, 1)),\n  detached_at TEXT DEFAULT NULL,\n  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,\n  CHECK(\n    (attached = 1 AND conversation_id IS NOT NULL AND detached_at IS NULL) OR\n    (attached = 0 AND conversation_id IS NULL AND detached_at IS NOT NULL)\n  )\n)",
            "CREATE TABLE console_trace_policies(\n  policy_id TEXT PRIMARY KEY NOT NULL,\n  credential_filter_version TEXT NOT NULL CHECK(length(credential_filter_version) > 0),\n  pii_redaction_enabled INTEGER NOT NULL DEFAULT 0\n    CHECK(pii_redaction_enabled IN (0, 1)),\n  pii_ruleset_revision_id TEXT DEFAULT NULL,\n  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,\n  CHECK(\n    (pii_redaction_enabled = 0) OR\n    (pii_redaction_enabled = 1 AND pii_ruleset_revision_id IS NOT NULL)\n  )\n)",
            "CREATE TABLE console_trace_redaction_spans(\n  span_id TEXT PRIMARY KEY NOT NULL,\n  policy_id TEXT NOT NULL REFERENCES console_trace_policies(policy_id),\n  source_kind TEXT NOT NULL CHECK(source_kind IN ('revision', 'artifact')),\n  semantic_revision_id TEXT DEFAULT NULL\n    REFERENCES console_trace_semantic_revisions(revision_id),\n  artifact_id TEXT DEFAULT NULL REFERENCES console_trace_artifacts(artifact_id),\n  field_path TEXT NOT NULL CHECK(length(field_path) > 0),\n  start_codepoint INTEGER NOT NULL CHECK(start_codepoint >= 0),\n  end_codepoint INTEGER NOT NULL CHECK(end_codepoint > start_codepoint),\n  category TEXT NOT NULL CHECK(length(category) > 0),\n  rule_id TEXT NOT NULL CHECK(length(rule_id) > 0),\n  detector_version TEXT NOT NULL CHECK(length(detector_version) > 0),\n  outcome TEXT NOT NULL CHECK(outcome IN ('applied', 'omitted', 'unavailable')),\n  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,\n  CHECK(\n    (source_kind = 'revision' AND semantic_revision_id IS NOT NULL AND\n     artifact_id IS NULL) OR\n    (source_kind = 'artifact' AND semantic_revision_id IS NULL AND\n     artifact_id IS NOT NULL)\n  )\n)",
            "CREATE TABLE console_trace_request_headers(\n  header_id TEXT PRIMARY KEY NOT NULL,\n  provider_name TEXT NOT NULL CHECK(length(provider_name) > 0),\n  model_name TEXT NOT NULL CHECK(length(model_name) > 0),\n  route_identity TEXT NOT NULL CHECK(length(route_identity) > 0),\n  endpoint_identity TEXT NOT NULL CHECK(length(endpoint_identity) > 0),\n  generation_parameters_json TEXT NOT NULL,\n  adapter_defaults_json TEXT NOT NULL,\n  response_format_json TEXT NOT NULL,\n  reasoning_controls_json TEXT NOT NULL,\n  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,\n  CHECK(json_valid(generation_parameters_json) AND\n        json_type(generation_parameters_json) = 'object'),\n  CHECK(json_valid(adapter_defaults_json) AND\n        json_type(adapter_defaults_json) = 'object'),\n  CHECK(json_valid(response_format_json) AND\n        json_type(response_format_json) = 'object'),\n  CHECK(json_valid(reasoning_controls_json) AND\n        json_type(reasoning_controls_json) = 'object')\n)",
            "CREATE TABLE console_trace_response_links(\n  response_link_id TEXT PRIMARY KEY NOT NULL,\n  call_id TEXT NOT NULL UNIQUE REFERENCES console_trace_calls(call_id),\n  link_kind TEXT NOT NULL CHECK(link_kind IN ('revision', 'artifact')),\n  semantic_revision_id TEXT DEFAULT NULL\n    REFERENCES console_trace_semantic_revisions(revision_id),\n  artifact_id TEXT DEFAULT NULL REFERENCES console_trace_artifacts(artifact_id),\n  verification_outcome TEXT NOT NULL\n    CHECK(verification_outcome IN ('verified_equal', 'sanitized_artifact')),\n  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,\n  CHECK(\n    (link_kind = 'revision' AND semantic_revision_id IS NOT NULL AND\n     artifact_id IS NULL AND verification_outcome = 'verified_equal') OR\n    (link_kind = 'artifact' AND semantic_revision_id IS NULL AND\n     artifact_id IS NOT NULL AND verification_outcome = 'sanitized_artifact')\n  )\n)",
            "CREATE TABLE console_trace_retention_roots(\n  retention_id TEXT PRIMARY KEY NOT NULL,\n  entity_kind TEXT NOT NULL\n    CHECK(entity_kind IN ('owner', 'call', 'revision', 'artifact')),\n  entity_id TEXT NOT NULL CHECK(length(entity_id) > 0),\n  retain_until TEXT NOT NULL CHECK(length(retain_until) > 0),\n  reason_code TEXT NOT NULL CHECK(length(reason_code) > 0),\n  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,\n  UNIQUE(entity_kind, entity_id, reason_code)\n)",
            "CREATE TABLE console_trace_revision_bindings(\n  revision_id TEXT NOT NULL\n    REFERENCES console_trace_semantic_revisions(revision_id),\n  policy_id TEXT NOT NULL REFERENCES console_trace_policies(policy_id),\n  binding_outcome TEXT NOT NULL CHECK(binding_outcome IN ('artifact', 'omission')),\n  artifact_id TEXT DEFAULT NULL REFERENCES console_trace_artifacts(artifact_id),\n  omission_reason_code TEXT DEFAULT NULL,\n  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,\n  PRIMARY KEY(revision_id, policy_id),\n  CHECK(\n    (binding_outcome = 'artifact' AND artifact_id IS NOT NULL AND\n     omission_reason_code IS NULL) OR\n    (binding_outcome = 'omission' AND artifact_id IS NULL AND\n     omission_reason_code IS NOT NULL AND length(omission_reason_code) > 0)\n  )\n)",
            "CREATE TABLE console_trace_segments(\n  segment_id TEXT PRIMARY KEY NOT NULL,\n  parent_segment_id TEXT DEFAULT NULL,\n  inherited_through_sequence INTEGER DEFAULT NULL,\n  inherited_surface_head_id TEXT DEFAULT NULL\n    REFERENCES console_trace_surface_nodes(node_id),\n  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,\n  CHECK(\n    (parent_segment_id IS NULL AND inherited_through_sequence IS NULL AND\n     inherited_surface_head_id IS NULL) OR\n    (parent_segment_id IS NOT NULL AND inherited_through_sequence >= 0 AND\n     inherited_surface_head_id IS NOT NULL)\n  ),\n  CHECK(parent_segment_id IS NULL OR parent_segment_id <> segment_id),\n  FOREIGN KEY(parent_segment_id, inherited_through_sequence)\n    REFERENCES console_trace_events(segment_id, sequence)\n)",
            "CREATE TABLE console_trace_semantic_revisions(\n  revision_id TEXT PRIMARY KEY NOT NULL,\n  source_conversation_id TEXT NOT NULL,\n  source_message_id TEXT NOT NULL,\n  revision_sequence INTEGER NOT NULL CHECK(revision_sequence >= 0),\n  normalized_role TEXT NOT NULL CHECK(length(normalized_role) > 0),\n  content_kind TEXT NOT NULL CHECK(length(content_kind) > 0),\n  creation_reason TEXT NOT NULL CHECK(length(creation_reason) > 0),\n  predecessor_revision_id TEXT DEFAULT NULL\n    REFERENCES console_trace_semantic_revisions(revision_id),\n  live_message_id TEXT DEFAULT NULL REFERENCES messages(id) ON DELETE RESTRICT,\n  live_locator_retired_at TEXT DEFAULT NULL,\n  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,\n  CHECK(predecessor_revision_id IS NULL OR predecessor_revision_id <> revision_id),\n  CHECK(\n    (predecessor_revision_id IS NULL AND revision_sequence = 0) OR\n    (predecessor_revision_id IS NOT NULL AND revision_sequence > 0)\n  ),\n  CHECK(live_message_id IS NULL OR live_message_id = source_message_id),\n  CHECK(\n    (live_message_id IS NOT NULL AND live_locator_retired_at IS NULL) OR\n    (live_message_id IS NULL AND live_locator_retired_at IS NOT NULL)\n  ),\n  UNIQUE(source_message_id, revision_sequence)\n)",
            "CREATE TABLE console_trace_surface_nodes(\n  node_id TEXT PRIMARY KEY NOT NULL,\n  segment_id TEXT NOT NULL REFERENCES console_trace_segments(segment_id),\n  sequence INTEGER NOT NULL CHECK(sequence >= 0),\n  predecessor_node_id TEXT DEFAULT NULL\n    REFERENCES console_trace_surface_nodes(node_id),\n  component_kind TEXT NOT NULL CHECK(length(component_kind) > 0),\n  reference_kind TEXT NOT NULL\n    CHECK(reference_kind IN ('revision', 'artifact', 'omission')),\n  semantic_revision_id TEXT DEFAULT NULL\n    REFERENCES console_trace_semantic_revisions(revision_id),\n  artifact_id TEXT DEFAULT NULL REFERENCES console_trace_artifacts(artifact_id),\n  omission_reason_code TEXT DEFAULT NULL,\n  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,\n  UNIQUE(segment_id, sequence),\n  UNIQUE(node_id, sequence),\n  CHECK(\n    (reference_kind = 'revision' AND semantic_revision_id IS NOT NULL AND\n     artifact_id IS NULL AND omission_reason_code IS NULL) OR\n    (reference_kind = 'artifact' AND semantic_revision_id IS NULL AND\n     artifact_id IS NOT NULL AND omission_reason_code IS NULL) OR\n    (reference_kind = 'omission' AND semantic_revision_id IS NULL AND\n     artifact_id IS NULL AND omission_reason_code IS NOT NULL AND\n     length(omission_reason_code) > 0)\n  )\n)",
            "CREATE TABLE console_trace_surface_replacements(\n  replacement_id TEXT PRIMARY KEY NOT NULL,\n  segment_id TEXT NOT NULL REFERENCES console_trace_segments(segment_id),\n  predecessor_head_id TEXT NOT NULL\n    REFERENCES console_trace_surface_nodes(node_id),\n  start_node_id TEXT NOT NULL,\n  start_sequence INTEGER NOT NULL CHECK(start_sequence >= 0),\n  end_node_id TEXT NOT NULL,\n  end_sequence INTEGER NOT NULL CHECK(end_sequence >= 0),\n  replacement_node_id TEXT NOT NULL\n    REFERENCES console_trace_surface_nodes(node_id),\n  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,\n  FOREIGN KEY(start_node_id, start_sequence)\n    REFERENCES console_trace_surface_nodes(node_id, sequence),\n  FOREIGN KEY(end_node_id, end_sequence)\n    REFERENCES console_trace_surface_nodes(node_id, sequence),\n  CHECK(end_sequence >= start_sequence)\n)",
            "CREATE TABLE conversation_dictionaries(\n  conversation_id INTEGER NOT NULL REFERENCES conversations(id),\n  dictionary_id   INTEGER NOT NULL REFERENCES chat_dictionaries(id),\n  priority        INTEGER NOT NULL DEFAULT 0,\n  PRIMARY KEY (conversation_id, dictionary_id)\n)",
            "CREATE TABLE conversation_dictionary_attachments(\n  conversation_id TEXT    NOT NULL REFERENCES conversations(id)\n                            ON DELETE CASCADE ON UPDATE CASCADE,\n  dictionary_id   INTEGER NOT NULL,\n  PRIMARY KEY (conversation_id, dictionary_id)\n)",
            "CREATE TABLE conversation_dictionary_unresolved(\n  conversation_id TEXT PRIMARY KEY REFERENCES conversations(id)\n                        ON DELETE CASCADE ON UPDATE CASCADE\n)",
            "CREATE TABLE conversation_keywords(\n  conversation_id TEXT    NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,\n  keyword_id      INTEGER NOT NULL REFERENCES keywords(id) ON DELETE CASCADE ON UPDATE CASCADE,\n  created_at      DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,\n  PRIMARY KEY(conversation_id,keyword_id)\n)",
            "CREATE TABLE conversation_local_marks (\n  conversation_id TEXT NOT NULL,\n  mark_type TEXT NOT NULL,\n  created_at TEXT NOT NULL,\n  updated_at TEXT NOT NULL,\n  PRIMARY KEY (conversation_id, mark_type)\n)",
            "CREATE TABLE conversation_world_books(\n  conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,\n  world_book_id   INTEGER NOT NULL REFERENCES world_books(id) ON DELETE CASCADE,\n  priority        INTEGER NOT NULL DEFAULT 0,\n  PRIMARY KEY (conversation_id, world_book_id)\n)",
            "CREATE TABLE conversations(\n  id                     TEXT PRIMARY KEY,            /* UUID */\n  root_id                TEXT NOT NULL,\n  forked_from_message_id TEXT REFERENCES messages(id) ON DELETE SET NULL,\n  parent_conversation_id TEXT REFERENCES conversations(id) ON DELETE SET NULL,\n  character_id           INTEGER REFERENCES character_cards(id)\n                          ON DELETE CASCADE ON UPDATE CASCADE,\n  title        TEXT,\n  rating       INTEGER CHECK(rating BETWEEN 1 AND 5),\n  created_at   DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,\n  last_modified DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,\n  deleted      BOOLEAN  NOT NULL DEFAULT 0,\n  client_id    TEXT     NOT NULL,\n  version      INTEGER  NOT NULL DEFAULT 1,\n  console_project_context_json TEXT\n, assistant_kind TEXT, assistant_id TEXT, persona_memory_mode TEXT, scope_type TEXT NOT NULL DEFAULT 'global', workspace_id TEXT, state TEXT NOT NULL DEFAULT 'in-progress', topic_label TEXT, topic_label_source TEXT, topic_last_tagged_at TEXT, topic_last_tagged_message_id TEXT, cluster_id TEXT, source TEXT, external_ref TEXT, runtime_backend TEXT NOT NULL DEFAULT 'local', discovery_owner TEXT NOT NULL DEFAULT 'general_chat', discovery_entity_id TEXT, system_prompt TEXT, metadata TEXT, active_leaf_message_id TEXT, context_summary TEXT, summary_boundary_message_id TEXT, assistant_authority_id TEXT\n  CHECK(\n    assistant_authority_id IS NULL\n    OR (\n      typeof(assistant_authority_id) = 'text'\n      AND length(CAST(assistant_authority_id AS BLOB)) BETWEEN 1 AND 256\n    )\n  ), thinking_history_policy TEXT DEFAULT NULL\n    CHECK(\n        thinking_history_policy IS NULL OR\n        thinking_history_policy IN ('auto', 'include', 'exclude')\n    ), active_leaf_before_message_id TEXT, archived INTEGER NOT NULL DEFAULT 0\n    CHECK (archived IN (0, 1)))",
            "CREATE VIRTUAL TABLE conversations_fts\nUSING fts5(\n  title,\n  content='conversations',\n  content_rowid='rowid'\n)",
            "CREATE TABLE 'conversations_fts_config'(k PRIMARY KEY, v) WITHOUT ROWID",
            "CREATE TABLE 'conversations_fts_data'(id INTEGER PRIMARY KEY, block BLOB)",
            "CREATE TABLE 'conversations_fts_docsize'(id INTEGER PRIMARY KEY, sz BLOB)",
            "CREATE TABLE 'conversations_fts_idx'(segid, term, pgno, PRIMARY KEY(segid, term)) WITHOUT ROWID",
            "CREATE TABLE db_schema_version(\n  schema_name TEXT PRIMARY KEY NOT NULL,\n  version     INTEGER NOT NULL\n)",
            "CREATE TABLE decks (\n    id TEXT PRIMARY KEY,\n    name TEXT NOT NULL UNIQUE,\n    description TEXT,\n    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,\n    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,\n    created_by TEXT NOT NULL,\n    last_modified_by TEXT NOT NULL,\n    version INTEGER DEFAULT 1,\n    is_deleted INTEGER DEFAULT 0,\n    card_count INTEGER DEFAULT 0,\n    metadata TEXT     -- JSON for Anki export settings, etc.\n)",
            "CREATE TABLE flashcard_assets (\n    asset_uuid TEXT PRIMARY KEY,\n    original_filename TEXT,\n    mime_type TEXT,\n    byte_size INTEGER NOT NULL DEFAULT 0,\n    content BLOB NOT NULL,\n    client_id TEXT NOT NULL DEFAULT 'unknown',\n    deleted INTEGER NOT NULL DEFAULT 0,\n    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,\n    last_modified TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP\n)",
            "CREATE TABLE flashcard_templates (\n    id TEXT PRIMARY KEY,\n    name TEXT NOT NULL,\n    model_type TEXT NOT NULL DEFAULT 'basic',\n    front_template TEXT NOT NULL,\n    back_template TEXT,\n    notes_template TEXT,\n    extra_template TEXT,\n    placeholder_definitions TEXT NOT NULL DEFAULT '[]',\n    client_id TEXT NOT NULL DEFAULT 'unknown',\n    version INTEGER NOT NULL DEFAULT 1,\n    deleted INTEGER NOT NULL DEFAULT 0,\n    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,\n    last_modified TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP\n)",
            "CREATE TABLE flashcards (\n    id TEXT PRIMARY KEY,\n    deck_id TEXT REFERENCES decks(id) ON DELETE CASCADE,\n    front TEXT NOT NULL,  -- Question/prompt\n    back TEXT NOT NULL,   -- Answer\n    tags TEXT,            -- Space-separated tags\n    type TEXT DEFAULT 'basic',  -- basic, cloze, reverse, etc.\n    \n    -- Spaced repetition fields (SM-2 algorithm)\n    interval INTEGER DEFAULT 0,  -- Days until next review\n    repetitions INTEGER DEFAULT 0,\n    ease_factor REAL DEFAULT 2.5,\n    next_review TIMESTAMP,\n    last_review TIMESTAMP,\n    \n    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,\n    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,\n    created_by TEXT NOT NULL,\n    last_modified_by TEXT NOT NULL,\n    version INTEGER DEFAULT 1,\n    is_deleted INTEGER DEFAULT 0,\n    is_suspended INTEGER DEFAULT 0,\n    metadata TEXT     -- JSON for additional Anki fields\n)",
            "CREATE VIRTUAL TABLE flashcards_fts USING fts5(\n    front, back, tags, content=flashcards, content_rowid=rowid\n)",
            "CREATE TABLE 'flashcards_fts_config'(k PRIMARY KEY, v) WITHOUT ROWID",
            "CREATE TABLE 'flashcards_fts_data'(id INTEGER PRIMARY KEY, block BLOB)",
            "CREATE TABLE 'flashcards_fts_docsize'(id INTEGER PRIMARY KEY, sz BLOB)",
            "CREATE TABLE 'flashcards_fts_idx'(segid, term, pgno, PRIMARY KEY(segid, term)) WITHOUT ROWID",
            "CREATE TABLE kept_briefings(\n  id                     INTEGER PRIMARY KEY AUTOINCREMENT,\n  source_briefing_id     INTEGER NOT NULL UNIQUE,\n  watchlist_name         TEXT,\n  body_markdown          TEXT NOT NULL,\n  covers_through_item_id INTEGER,\n  covers_from_ts         DATETIME,\n  selection_mode         TEXT,\n  model_used             TEXT,\n  item_count             INTEGER NOT NULL DEFAULT 0,\n  featured_count         INTEGER NOT NULL DEFAULT 0,\n  overflow_count         INTEGER NOT NULL DEFAULT 0,\n  origin                 TEXT NOT NULL CHECK(origin IN ('manual','scheduled')),\n  original_created_at    DATETIME,\n  kept_at                DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP\n)",
            "CREATE TABLE kept_scripts(\n  id                   INTEGER PRIMARY KEY AUTOINCREMENT,\n  kept_briefing_id     INTEGER NOT NULL REFERENCES kept_briefings(id) ON DELETE CASCADE ON UPDATE CASCADE,\n  source_script_id     INTEGER UNIQUE,\n  preset_name          TEXT NOT NULL,\n  roster_snapshot_json TEXT NOT NULL,\n  turns_json           TEXT NOT NULL,\n  model_used           TEXT,\n  original_created_at  DATETIME,\n  kept_at              DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP\n)",
            "CREATE TABLE keyword_collections(\n  id            INTEGER PRIMARY KEY AUTOINCREMENT,\n  name          TEXT    UNIQUE NOT NULL COLLATE NOCASE,\n  parent_id     INTEGER REFERENCES keyword_collections(id)\n                         ON DELETE SET NULL ON UPDATE CASCADE,\n  created_at    DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,\n  last_modified DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,\n  deleted       BOOLEAN  NOT NULL DEFAULT 0,\n  client_id     TEXT     NOT NULL DEFAULT 'unknown',\n  version       INTEGER  NOT NULL DEFAULT 1\n, sync_id TEXT)",
            "CREATE VIRTUAL TABLE keyword_collections_fts\nUSING fts5(\n  name,\n  content='keyword_collections',\n  content_rowid='id'\n)",
            "CREATE TABLE 'keyword_collections_fts_config'(k PRIMARY KEY, v) WITHOUT ROWID",
            "CREATE TABLE 'keyword_collections_fts_data'(id INTEGER PRIMARY KEY, block BLOB)",
            "CREATE TABLE 'keyword_collections_fts_docsize'(id INTEGER PRIMARY KEY, sz BLOB)",
            "CREATE TABLE 'keyword_collections_fts_idx'(segid, term, pgno, PRIMARY KEY(segid, term)) WITHOUT ROWID",
            "CREATE TABLE keywords(\n  id            INTEGER PRIMARY KEY AUTOINCREMENT,\n  keyword       TEXT    UNIQUE NOT NULL COLLATE NOCASE,\n  created_at    DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,\n  last_modified DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,\n  deleted       BOOLEAN  NOT NULL DEFAULT 0,\n  client_id     TEXT     NOT NULL DEFAULT 'unknown',\n  version       INTEGER  NOT NULL DEFAULT 1\n, sync_id TEXT)",
            "CREATE VIRTUAL TABLE keywords_fts\nUSING fts5(\n  keyword,\n  content='keywords',\n  content_rowid='id'\n)",
            "CREATE TABLE 'keywords_fts_config'(k PRIMARY KEY, v) WITHOUT ROWID",
            "CREATE TABLE 'keywords_fts_data'(id INTEGER PRIMARY KEY, block BLOB)",
            "CREATE TABLE 'keywords_fts_docsize'(id INTEGER PRIMARY KEY, sz BLOB)",
            "CREATE TABLE 'keywords_fts_idx'(segid, term, pgno, PRIMARY KEY(segid, term)) WITHOUT ROWID",
            "CREATE TABLE learning_paths (\n    id TEXT PRIMARY KEY,\n    title TEXT NOT NULL,\n    description TEXT,\n    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,\n    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,\n    created_by TEXT NOT NULL,\n    last_modified_by TEXT NOT NULL,\n    version INTEGER DEFAULT 1,\n    is_deleted INTEGER DEFAULT 0,\n    path_order TEXT,  -- JSON array of topic IDs in order\n    metadata TEXT     -- JSON for additional data\n)",
            "CREATE TABLE local_watchlist_alert_rules (\n                id INTEGER PRIMARY KEY AUTOINCREMENT,\n                job_id INTEGER,\n                name TEXT NOT NULL,\n                enabled INTEGER NOT NULL DEFAULT 1,\n                condition_type TEXT NOT NULL,\n                condition_value_json TEXT NOT NULL DEFAULT '{}',\n                severity TEXT NOT NULL DEFAULT 'warning',\n                created_at TEXT NOT NULL,\n                updated_at TEXT NOT NULL,\n                FOREIGN KEY (job_id) REFERENCES subscriptions(id) ON DELETE CASCADE\n            )",
            "CREATE TABLE local_watchlist_runs (\n                id INTEGER PRIMARY KEY AUTOINCREMENT,\n                source_id INTEGER NOT NULL,\n                job_id INTEGER,\n                batch_id TEXT,\n                status TEXT NOT NULL,\n                started_at TEXT,\n                finished_at TEXT,\n                stats_json TEXT,\n                error_msg TEXT,\n                log_text TEXT,\n                created_at TEXT NOT NULL,\n                updated_at TEXT NOT NULL,\n                FOREIGN KEY (source_id) REFERENCES subscriptions(id) ON DELETE CASCADE\n            )",
            "CREATE TABLE message_attachments(\n  message_id   TEXT    NOT NULL REFERENCES messages(id) ON DELETE CASCADE ON UPDATE CASCADE,\n  position     INTEGER NOT NULL CHECK (position >= 1),\n  data         BLOB    NOT NULL,\n  mime_type    TEXT    NOT NULL,\n  display_name TEXT    NOT NULL DEFAULT '',\n  PRIMARY KEY (message_id, position)\n)",
            "CREATE TABLE message_exchanges(\n  id           INTEGER PRIMARY KEY AUTOINCREMENT,\n  message_id   TEXT NOT NULL REFERENCES messages(id) ON DELETE CASCADE,\n  run_tag      TEXT NOT NULL,\n  seq          INTEGER NOT NULL,\n  status       TEXT NOT NULL,\n  abandoned    BOOLEAN NOT NULL DEFAULT 0,\n  capture_blob BLOB NOT NULL,\n  created_at   TEXT NOT NULL, capture_detail TEXT NOT NULL DEFAULT 'safe'\nCHECK (capture_detail IN ('safe', 'full')),\n  UNIQUE(message_id, run_tag, seq)\n)",
            "CREATE TABLE message_generation_metadata(\n  message_id      TEXT    NOT NULL REFERENCES messages(id) ON DELETE CASCADE ON UPDATE CASCADE,\n  position        INTEGER NOT NULL CHECK (position >= 0),\n  prompt          TEXT    NOT NULL,\n  negative_prompt TEXT    NOT NULL DEFAULT '',\n  backend         TEXT    NOT NULL,\n  model           TEXT,\n  seed            INTEGER,\n  style           TEXT,\n  params_json     TEXT    NOT NULL DEFAULT '{}',\n  created_at      DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,\n  PRIMARY KEY (message_id, position)\n)",
            "CREATE TABLE message_trajectory_metadata (\n    message_id TEXT NOT NULL,\n    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,\n    turn_id TEXT NOT NULL,\n    seq INTEGER NOT NULL,\n    event_kind TEXT NOT NULL,\n    step_started_at REAL,\n    first_token_at REAL,\n    completed_at REAL,\n    model TEXT,\n    provider TEXT,\n    payload_json TEXT,\n    PRIMARY KEY (message_id, event_kind, seq),\n    FOREIGN KEY (message_id) REFERENCES messages(id) ON DELETE CASCADE\n)",
            "CREATE TABLE messages(\n  id                TEXT PRIMARY KEY,                 /* UUID */\n  conversation_id   TEXT  NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,\n  parent_message_id TEXT  REFERENCES messages(id)     ON DELETE SET NULL,\n  sender            TEXT  NOT NULL,\n  content           TEXT  NOT NULL, -- Text content of the message\n  image_data        BLOB DEFAULT NULL,\n  image_mime_type   TEXT DEFAULT NULL,\n  timestamp         DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,\n  ranking           INTEGER,\n  last_modified     DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,\n  deleted           BOOLEAN NOT NULL DEFAULT 0,\n  client_id         TEXT    NOT NULL,\n  version           INTEGER NOT NULL DEFAULT 1\n, feedback TEXT, role TEXT DEFAULT 'assistant', variant_of TEXT REFERENCES messages(id) ON DELETE CASCADE, variant_number INTEGER DEFAULT 1, is_selected_variant BOOLEAN DEFAULT 1, total_variants INTEGER DEFAULT 1, usage_json TEXT DEFAULT NULL, metadata_json TEXT DEFAULT NULL, provider_continuation_json TEXT DEFAULT NULL, assistant_generation_state TEXT\n    CHECK(\n        assistant_generation_state IS NULL OR\n        assistant_generation_state IN (\n            'accepted', 'dispatch_started', 'continuation_active',\n            'complete', 'stopped', 'failed', 'discarded'\n        )\n    ), thinking_blocks_json TEXT DEFAULT NULL)",
            "CREATE VIRTUAL TABLE messages_fts\nUSING fts5(\n  content,\n  content='messages',\n  content_rowid='rowid'\n)",
            "CREATE TABLE 'messages_fts_config'(k PRIMARY KEY, v) WITHOUT ROWID",
            "CREATE TABLE 'messages_fts_data'(id INTEGER PRIMARY KEY, block BLOB)",
            "CREATE TABLE 'messages_fts_docsize'(id INTEGER PRIMARY KEY, sz BLOB)",
            "CREATE TABLE 'messages_fts_idx'(segid, term, pgno, PRIMARY KEY(segid, term)) WITHOUT ROWID",
            "CREATE TABLE mindmap_nodes (\n    id TEXT PRIMARY KEY,\n    mindmap_id TEXT REFERENCES mindmaps(id) ON DELETE CASCADE,\n    parent_id TEXT REFERENCES mindmap_nodes(id) ON DELETE CASCADE,\n    text TEXT NOT NULL,\n    position_x REAL DEFAULT 0,\n    position_y REAL DEFAULT 0,\n    node_order INTEGER DEFAULT 0,\n    color TEXT,\n    icon TEXT,\n    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,\n    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,\n    metadata TEXT     -- JSON for additional properties\n)",
            "CREATE VIRTUAL TABLE mindmap_nodes_fts USING fts5(\n    text, content=mindmap_nodes, content_rowid=rowid\n)",
            "CREATE TABLE 'mindmap_nodes_fts_config'(k PRIMARY KEY, v) WITHOUT ROWID",
            "CREATE TABLE 'mindmap_nodes_fts_data'(id INTEGER PRIMARY KEY, block BLOB)",
            "CREATE TABLE 'mindmap_nodes_fts_docsize'(id INTEGER PRIMARY KEY, sz BLOB)",
            "CREATE TABLE 'mindmap_nodes_fts_idx'(segid, term, pgno, PRIMARY KEY(segid, term)) WITHOUT ROWID",
            "CREATE TABLE mindmaps (\n    id TEXT PRIMARY KEY,\n    title TEXT NOT NULL,\n    root_node_id TEXT,\n    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,\n    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,\n    created_by TEXT NOT NULL,\n    last_modified_by TEXT NOT NULL,\n    version INTEGER DEFAULT 1,\n    is_deleted INTEGER DEFAULT 0,\n    metadata TEXT     -- JSON for styling, layout preferences\n)",
            "CREATE TABLE note_folder_memberships(\n  id              TEXT PRIMARY KEY,\n  folder_id       TEXT NOT NULL REFERENCES note_folders(id),\n  note_id         TEXT NOT NULL REFERENCES notes(id),\n  ownership       TEXT NOT NULL CHECK(ownership IN ('manual', 'managed')),\n  owner_id        TEXT NOT NULL DEFAULT '',\n  owner_active    INTEGER NOT NULL DEFAULT 1 CHECK(owner_active IN (0, 1)),\n  version         INTEGER NOT NULL DEFAULT 1 CHECK(version >= 1),\n  deleted         INTEGER NOT NULL DEFAULT 0 CHECK(deleted IN (0, 1)),\n  created_at      TEXT NOT NULL,\n  modified_at     TEXT NOT NULL,\n  CHECK(\n    (ownership = 'manual' AND owner_id = '' AND owner_active = 1) OR\n    (ownership = 'managed' AND length(owner_id) > 0)\n  )\n)",
            "CREATE TABLE note_folder_sync_suppressions(\n  note_id TEXT NOT NULL REFERENCES notes(id) ON DELETE CASCADE ON UPDATE CASCADE,\n  folder_sync_id TEXT NOT NULL,\n  created_at TEXT NOT NULL,\n  PRIMARY KEY(note_id, folder_sync_id)\n)",
            "CREATE TABLE note_folders(\n  id              TEXT PRIMARY KEY,\n  parent_id       TEXT REFERENCES note_folders(id),\n  name            TEXT NOT NULL,\n  normalized_name TEXT NOT NULL,\n  path            TEXT NOT NULL,\n  normalized_path TEXT NOT NULL,\n  version         INTEGER NOT NULL DEFAULT 1 CHECK(version >= 1),\n  deleted         INTEGER NOT NULL DEFAULT 0 CHECK(deleted IN (0, 1)),\n  created_at      TEXT NOT NULL,\n  modified_at     TEXT NOT NULL, sync_id TEXT,\n  CHECK(parent_id IS NULL OR parent_id <> id)\n)",
            "CREATE TABLE note_keywords(\n  note_id    TEXT    NOT NULL REFERENCES notes(id)                 ON DELETE CASCADE ON UPDATE CASCADE,\n  keyword_id INTEGER NOT NULL REFERENCES keywords(id)              ON DELETE CASCADE ON UPDATE CASCADE,\n  created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,\n  PRIMARY KEY(note_id,keyword_id)\n)",
            "CREATE TABLE note_links(\n  source_note_id TEXT NOT NULL REFERENCES notes(id) ON DELETE CASCADE ON UPDATE CASCADE,\n  target_note_id TEXT NOT NULL,\n  PRIMARY KEY(source_note_id, target_note_id)\n)",
            "CREATE TABLE note_organization_receipts(\n  receipt_id TEXT PRIMARY KEY,\n  note_id TEXT NOT NULL REFERENCES notes(id),\n  requested_folder_name TEXT,\n  requested_folder_sync_id TEXT,\n  requested_keywords_json TEXT NOT NULL,\n  review_id TEXT,\n  collision_ids_json TEXT NOT NULL DEFAULT '[]',\n  note_version INTEGER NOT NULL,\n  organization_version TEXT NOT NULL CHECK(\n    length(organization_version) = 64\n    AND organization_version = lower(organization_version)\n    AND organization_version NOT GLOB '*[^0-9a-f]*'\n  ),\n  state TEXT NOT NULL CHECK(state IN (\n    'pending_organization', 'placement_review'\n  )),\n  created_at TEXT NOT NULL,\n  updated_at TEXT NOT NULL,\n  CHECK(\n    (state = 'pending_organization'\n      AND review_id IS NULL\n      AND collision_ids_json = '[]')\n    OR (state = 'placement_review'\n      AND review_id IS NOT NULL\n      AND collision_ids_json <> '[]')\n  )\n)",
            "CREATE TABLE note_sync_publication_intents(\n  intent_id TEXT PRIMARY KEY,\n  server_profile_id TEXT NOT NULL,\n  dataset_id TEXT NOT NULL,\n  note_id TEXT NOT NULL,\n  operation TEXT NOT NULL CHECK(operation IN ('create', 'update', 'delete')),\n  base_version INTEGER,\n  entity_version INTEGER NOT NULL CHECK(entity_version >= 1),\n  request_fingerprint TEXT NOT NULL CHECK(\n    length(request_fingerprint) = 64\n    AND request_fingerprint = lower(request_fingerprint)\n    AND request_fingerprint NOT GLOB '*[^0-9a-f]*'\n  ),\n  payload_json TEXT NOT NULL,\n  created_at TEXT NOT NULL,\n  outbox_client_envelope_id TEXT,\n  copied_at TEXT,\n  acknowledged_at TEXT,\n  cancelled_at TEXT,\n  UNIQUE(\n    server_profile_id, dataset_id, note_id, entity_version, operation\n  )\n)",
            "CREATE TABLE notes(\n  id            TEXT PRIMARY KEY,                     /* UUID */\n  title         TEXT NOT NULL,\n  content       TEXT NOT NULL,\n  created_at    DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,\n  last_modified DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,\n  deleted       BOOLEAN  NOT NULL DEFAULT 0,\n  client_id     TEXT     NOT NULL DEFAULT 'unknown',\n  version       INTEGER  NOT NULL DEFAULT 1\n, file_path_on_disk TEXT, relative_file_path_on_disk TEXT, sync_root_folder TEXT, last_synced_disk_file_hash TEXT, last_synced_disk_file_mtime REAL, is_externally_synced BOOLEAN NOT NULL DEFAULT 0, sync_strategy TEXT, sync_excluded BOOLEAN NOT NULL DEFAULT 0, file_extension TEXT DEFAULT '.md')",
            "CREATE VIRTUAL TABLE notes_fts\nUSING fts5(\n  title,content,\n  content='notes',\n  content_rowid='rowid'\n)",
            "CREATE TABLE 'notes_fts_config'(k PRIMARY KEY, v) WITHOUT ROWID",
            "CREATE TABLE 'notes_fts_data'(id INTEGER PRIMARY KEY, block BLOB)",
            "CREATE TABLE 'notes_fts_docsize'(id INTEGER PRIMARY KEY, sz BLOB)",
            "CREATE TABLE 'notes_fts_idx'(segid, term, pgno, PRIMARY KEY(segid, term)) WITHOUT ROWID",
            "CREATE TABLE notes_organization_adoption_reviews(\n  review_id TEXT PRIMARY KEY,\n  server_profile_id TEXT NOT NULL,\n  dataset_id TEXT NOT NULL,\n  domain TEXT NOT NULL CHECK(domain IN (\n    'notes.keyword', 'notes.keyword_collection', 'notes.folder'\n  )),\n  local_object_id TEXT NOT NULL,\n  remote_object_id TEXT,\n  collision_key TEXT NOT NULL,\n  display_name TEXT NOT NULL,\n  portable_path TEXT,\n  state TEXT NOT NULL CHECK(state IN ('open', 'resolved')),\n  resolution TEXT CHECK(resolution IN ('merge', 'rename_local', 'keep_local')),\n  created_at TEXT NOT NULL,\n  updated_at TEXT NOT NULL,\n  resolved_at TEXT,\n  UNIQUE(server_profile_id, dataset_id, domain, local_object_id),\n  CHECK(\n    (state = 'open' AND resolution IS NULL AND resolved_at IS NULL)\n    OR (state = 'resolved' AND resolution IS NOT NULL AND resolved_at IS NOT NULL)\n  )\n)",
            "CREATE TABLE notes_organization_heads(\n  server_profile_id TEXT NOT NULL,\n  dataset_id TEXT NOT NULL,\n  domain TEXT NOT NULL CHECK(domain IN (\n    'notes.keyword', 'notes.keyword_link',\n    'notes.keyword_collection', 'notes.keyword_collection_link',\n    'notes.folder', 'notes.folder_link'\n  )),\n  object_id TEXT NOT NULL,\n  operation TEXT NOT NULL CHECK(operation IN ('upsert', 'tombstone')),\n  schema_version INTEGER NOT NULL CHECK(schema_version = 1),\n  encryption_policy TEXT NOT NULL CHECK(encryption_policy = 'server_trusted_v1'),\n  payload_json TEXT NOT NULL,\n  payload_hash TEXT NOT NULL CHECK(\n    length(payload_hash) = 64 AND payload_hash = lower(payload_hash)\n    AND payload_hash NOT GLOB '*[^0-9a-f]*'\n  ),\n  object_revision INTEGER NOT NULL CHECK(object_revision >= 1),\n  object_hash TEXT NOT NULL CHECK(\n    length(object_hash) = 64 AND object_hash = lower(object_hash)\n    AND object_hash NOT GLOB '*[^0-9a-f]*'\n  ),\n  server_cursor TEXT NOT NULL,\n  deleted INTEGER NOT NULL CHECK(deleted IN (0, 1)),\n  apply_state TEXT NOT NULL CHECK(apply_state IN ('pending', 'applied', 'blocked')),\n  applied_at TEXT,\n  updated_at TEXT NOT NULL,\n  PRIMARY KEY(server_profile_id, dataset_id, domain, object_id),\n  CHECK(\n    (operation = 'upsert' AND deleted = 0)\n    OR (operation = 'tombstone' AND deleted = 1)\n  ),\n  CHECK(\n    (apply_state = 'applied' AND applied_at IS NOT NULL)\n    OR (apply_state <> 'applied' AND applied_at IS NULL)\n  )\n)",
            "CREATE TABLE notes_organization_sync_checkpoints(\n  server_profile_id TEXT NOT NULL,\n  dataset_id TEXT NOT NULL,\n  local_state TEXT NOT NULL CHECK(local_state IN (\n    'local_only', 'initializing', 'pulling', 'adoption_review', 'ready', 'failed'\n  )),\n  server_state TEXT NOT NULL CHECK(server_state IN (\n    'unknown', 'absent', 'initializing', 'ready', 'failed', 'incompatible'\n  )),\n  bootstrap_id TEXT,\n  captured_count INTEGER NOT NULL DEFAULT 0 CHECK(captured_count >= 0),\n  expected_count INTEGER NOT NULL DEFAULT 0 CHECK(expected_count >= 0),\n  error_code TEXT,\n  pull_cursor TEXT,\n  inventory_phase TEXT NOT NULL DEFAULT 'not_started' CHECK(inventory_phase IN (\n    'not_started', 'resources', 'links', 'tombstones', 'complete'\n  )),\n  last_inventory_key TEXT,\n  updated_at TEXT NOT NULL,\n  PRIMARY KEY(server_profile_id, dataset_id),\n  CHECK(captured_count <= expected_count),\n  CHECK(\n    local_state <> 'ready'\n    OR (server_state = 'ready' AND inventory_phase = 'complete' AND error_code IS NULL)\n  )\n)",
            "CREATE TABLE notes_organization_sync_intents(\n  intent_id TEXT PRIMARY KEY,\n  intent_sequence INTEGER NOT NULL,\n  predecessor_intent_id TEXT REFERENCES notes_organization_sync_intents(intent_id),\n  server_profile_id TEXT NOT NULL,\n  dataset_id TEXT NOT NULL,\n  domain TEXT NOT NULL CHECK(domain IN (\n    'notes.keyword', 'notes.keyword_link',\n    'notes.keyword_collection', 'notes.keyword_collection_link',\n    'notes.folder', 'notes.folder_link'\n  )),\n  object_id TEXT NOT NULL,\n  operation TEXT NOT NULL CHECK(operation IN ('upsert', 'tombstone')),\n  schema_version INTEGER NOT NULL CHECK(schema_version = 1),\n  encryption_policy TEXT NOT NULL CHECK(encryption_policy = 'server_trusted_v1'),\n  payload_json TEXT NOT NULL,\n  payload_hash TEXT NOT NULL CHECK(\n    length(payload_hash) = 64 AND payload_hash = lower(payload_hash)\n    AND payload_hash NOT GLOB '*[^0-9a-f]*'\n  ),\n  routing_metadata_json TEXT NOT NULL DEFAULT '{}',\n  base_server_cursor TEXT,\n  base_object_revision INTEGER,\n  base_object_hash TEXT,\n  dependency_refs_json TEXT NOT NULL DEFAULT '[]',\n  source_version INTEGER NOT NULL CHECK(source_version >= 1),\n  created_at TEXT NOT NULL,\n  outbox_client_envelope_id TEXT,\n  copied_at TEXT,\n  acknowledged_at TEXT,\n  CHECK(\n    (base_server_cursor IS NULL) = (base_object_revision IS NULL)\n    AND (base_object_revision IS NULL) = (base_object_hash IS NULL)\n  ),\n  CHECK(outbox_client_envelope_id IS NULL OR outbox_client_envelope_id = intent_id),\n  UNIQUE(server_profile_id, dataset_id, intent_sequence),\n  UNIQUE(server_profile_id, dataset_id, domain, object_id, source_version, operation)\n)",
            "CREATE TABLE persona_visual_assets (\n    id INTEGER PRIMARY KEY AUTOINCREMENT,\n    pack_id INTEGER NOT NULL REFERENCES persona_visual_packs(id),\n    pack_version_id INTEGER NOT NULL,\n    asset_key TEXT NOT NULL CHECK(asset_key <> ''),\n    role TEXT NOT NULL CHECK(role <> ''),\n    storage_relpath TEXT NOT NULL\n        CHECK(storage_relpath <> ''\n              AND substr(storage_relpath, 1, 1) <> '/'\n              AND instr(storage_relpath, char(92)) = 0\n              AND instr(storage_relpath, ':') = 0\n              AND storage_relpath <> '..'\n              AND storage_relpath NOT LIKE '../%'\n              AND storage_relpath NOT LIKE '%/../%'\n              AND storage_relpath NOT LIKE '%/..'),\n    mime_type TEXT NOT NULL CHECK(mime_type <> ''),\n    bytes INTEGER NOT NULL CHECK(bytes > 0),\n    sha256 TEXT NOT NULL\n        CHECK(length(sha256) = 64 AND sha256 NOT GLOB '*[^0-9a-f]*'),\n    width INTEGER NOT NULL CHECK(width > 0),\n    height INTEGER NOT NULL CHECK(height > 0),\n    frame_count INTEGER CHECK(frame_count IS NULL OR frame_count > 0),\n    duration_ms INTEGER CHECK(duration_ms IS NULL OR duration_ms > 0),\n    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,\n    FOREIGN KEY(pack_id, pack_version_id)\n        REFERENCES persona_visual_pack_versions(pack_id, id)\n)",
            "CREATE TABLE persona_visual_bindings (\n    id INTEGER PRIMARY KEY AUTOINCREMENT,\n    persona_id TEXT NOT NULL CHECK(persona_id <> ''),\n    persona_revision INTEGER NOT NULL CHECK(persona_revision >= 0),\n    pack_id INTEGER NOT NULL REFERENCES persona_visual_packs(id),\n    active_version_id INTEGER NOT NULL,\n    status TEXT NOT NULL DEFAULT 'active'\n        CHECK(status IN ('active', 'archived', 'deleted')),\n    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,\n    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,\n    version INTEGER NOT NULL DEFAULT 1 CHECK(version > 0),\n    FOREIGN KEY(pack_id, active_version_id)\n        REFERENCES persona_visual_pack_versions(pack_id, id)\n)",
            "CREATE TABLE persona_visual_pack_versions (\n    id INTEGER PRIMARY KEY AUTOINCREMENT,\n    pack_id INTEGER NOT NULL REFERENCES persona_visual_packs(id),\n    version_number INTEGER NOT NULL CHECK(version_number > 0),\n    renderer_type TEXT NOT NULL CHECK(renderer_type <> ''),\n    manifest_version INTEGER NOT NULL CHECK(manifest_version > 0),\n    manifest_json TEXT NOT NULL,\n    manifest_sha256 TEXT NOT NULL\n        CHECK(length(manifest_sha256) = 64\n              AND manifest_sha256 NOT GLOB '*[^0-9a-f]*'),\n    storage_relpath TEXT NOT NULL\n        CHECK(storage_relpath <> ''\n              AND substr(storage_relpath, 1, 1) <> '/'\n              AND instr(storage_relpath, char(92)) = 0\n              AND instr(storage_relpath, ':') = 0\n              AND storage_relpath <> '..'\n              AND storage_relpath NOT LIKE '../%'\n              AND storage_relpath NOT LIKE '%/../%'\n              AND storage_relpath NOT LIKE '%/..'),\n    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,\n    UNIQUE(pack_id, version_number),\n    UNIQUE(pack_id, id)\n)",
            "CREATE TABLE persona_visual_packs (\n    id INTEGER PRIMARY KEY AUTOINCREMENT,\n    title TEXT NOT NULL CHECK(title <> ''),\n    description TEXT NOT NULL DEFAULT '',\n    status TEXT NOT NULL DEFAULT 'active'\n        CHECK(status IN ('active', 'archived', 'deleted')),\n    active_version_id INTEGER,\n    source_kind TEXT NOT NULL DEFAULT 'manual' CHECK(source_kind <> ''),\n    source_context_json TEXT NOT NULL DEFAULT '{}',\n    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,\n    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,\n    version INTEGER NOT NULL DEFAULT 1 CHECK(version > 0),\n    FOREIGN KEY(id, active_version_id)\n        REFERENCES persona_visual_pack_versions(pack_id, id)\n)",
            "CREATE TABLE quiz_attempts (\n    id TEXT PRIMARY KEY,\n    quiz_id TEXT NOT NULL REFERENCES quizzes(id) ON DELETE CASCADE,\n    started_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,\n    completed_at TIMESTAMP,\n    score INTEGER,\n    total_possible INTEGER NOT NULL DEFAULT 0,\n    time_spent_seconds INTEGER,\n    questions_snapshot TEXT,\n    answers TEXT,\n    client_id TEXT NOT NULL DEFAULT 'unknown'\n)",
            "CREATE TABLE quiz_questions (\n    id TEXT PRIMARY KEY,\n    quiz_id TEXT NOT NULL REFERENCES quizzes(id) ON DELETE CASCADE,\n    question_type TEXT NOT NULL,\n    question_text TEXT NOT NULL,\n    options TEXT,\n    correct_answer TEXT,\n    explanation TEXT,\n    hint TEXT,\n    hint_penalty_points INTEGER NOT NULL DEFAULT 0,\n    source_citations_json TEXT,\n    points INTEGER NOT NULL DEFAULT 1,\n    order_index INTEGER NOT NULL DEFAULT 0,\n    tags_json TEXT,\n    deleted INTEGER NOT NULL DEFAULT 0,\n    client_id TEXT NOT NULL DEFAULT 'unknown',\n    version INTEGER NOT NULL DEFAULT 1,\n    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,\n    last_modified TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP\n)",
            "CREATE TABLE quizzes (\n    id TEXT PRIMARY KEY,\n    name TEXT NOT NULL,\n    description TEXT,\n    workspace_id TEXT,\n    total_questions INTEGER NOT NULL DEFAULT 0,\n    time_limit_seconds INTEGER,\n    passing_score INTEGER,\n    deleted INTEGER NOT NULL DEFAULT 0,\n    client_id TEXT NOT NULL DEFAULT 'unknown',\n    version INTEGER NOT NULL DEFAULT 1,\n    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,\n    last_modified TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP\n)",
            "CREATE TABLE rag_answer_attempt_payloads(\n  profile_id TEXT NOT NULL,\n  payload_id TEXT NOT NULL\n    CHECK(length(CAST(payload_id AS BLOB)) BETWEEN 1 AND 256),\n  trace_id TEXT NOT NULL,\n  attempt_id TEXT NOT NULL\n    CHECK(length(CAST(attempt_id AS BLOB)) BETWEEN 1 AND 256),\n  redaction_state TEXT NOT NULL\n    CHECK(redaction_state IN ('available','purged')),\n  retention_class TEXT NOT NULL CHECK(length(retention_class) BETWEEN 1 AND 256),\n  answer_body TEXT\n    CHECK(answer_body IS NULL OR length(CAST(answer_body AS BLOB)) <= 1048576),\n  body_integrity_hmac TEXT\n    CHECK(body_integrity_hmac IS NULL OR length(CAST(body_integrity_hmac AS BLOB)) BETWEEN 1 AND 256),\n  created_at TEXT NOT NULL,\n  retain_until TEXT,\n  purged_at TEXT,\n  PRIMARY KEY(profile_id, payload_id),\n  UNIQUE(profile_id, trace_id, attempt_id),\n  FOREIGN KEY(profile_id, trace_id)\n    REFERENCES rag_citation_traces(profile_id, trace_id) ON DELETE CASCADE,\n  CHECK(\n    (\n      redaction_state = 'available'\n      AND answer_body IS NOT NULL\n      AND body_integrity_hmac IS NOT NULL\n      AND purged_at IS NULL\n    )\n    OR (\n      redaction_state = 'purged'\n      AND answer_body IS NULL\n      AND body_integrity_hmac IS NULL\n      AND purged_at IS NOT NULL\n    )\n  )\n)",
            "CREATE TABLE rag_artifact_owner_leases(\n  profile_id TEXT NOT NULL,\n  artifact_store_id TEXT NOT NULL\n    CHECK(length(CAST(artifact_store_id AS BLOB)) BETWEEN 1 AND 256),\n  artifact_id TEXT NOT NULL\n    CHECK(length(CAST(artifact_id AS BLOB)) BETWEEN 1 AND 256),\n  artifact_revision INTEGER NOT NULL CHECK(artifact_revision >= 0),\n  trace_id TEXT NOT NULL,\n  lease_id TEXT UNIQUE NOT NULL\n    CHECK(length(CAST(lease_id AS BLOB)) BETWEEN 1 AND 256),\n  state TEXT NOT NULL\n    CHECK(state IN ('link_pending','live','unlink_pending','released')),\n  created_at TEXT NOT NULL,\n  updated_at TEXT NOT NULL,\n  retain_until TEXT,\n  PRIMARY KEY(profile_id, artifact_store_id, artifact_id, artifact_revision, trace_id),\n  FOREIGN KEY(profile_id, trace_id)\n    REFERENCES rag_citation_traces(profile_id, trace_id) ON DELETE RESTRICT\n)",
            "CREATE TABLE rag_artifact_owner_operations(\n  profile_id TEXT NOT NULL,\n  operation_id TEXT NOT NULL\n    CHECK(length(CAST(operation_id AS BLOB)) BETWEEN 1 AND 256),\n  artifact_store_id TEXT NOT NULL,\n  artifact_id TEXT NOT NULL,\n  artifact_revision INTEGER NOT NULL CHECK(artifact_revision >= 0),\n  trace_id TEXT NOT NULL,\n  operation_kind TEXT NOT NULL CHECK(operation_kind IN ('link','unlink')),\n  state TEXT NOT NULL CHECK(state IN ('pending','applied','acknowledged')),\n  created_at TEXT NOT NULL,\n  updated_at TEXT NOT NULL,\n  PRIMARY KEY(profile_id, operation_id),\n  UNIQUE(\n    profile_id,\n    artifact_store_id,\n    artifact_id,\n    artifact_revision,\n    trace_id,\n    operation_kind\n  ),\n  FOREIGN KEY(profile_id, artifact_store_id, artifact_id, artifact_revision, trace_id)\n    REFERENCES rag_artifact_owner_leases(\n      profile_id,\n      artifact_store_id,\n      artifact_id,\n      artifact_revision,\n      trace_id\n    ) ON DELETE RESTRICT\n)",
            "CREATE TABLE rag_citation_traces(\n  profile_id TEXT NOT NULL\n    CHECK(length(CAST(profile_id AS BLOB)) BETWEEN 1 AND 256),\n  trace_id TEXT NOT NULL\n    CHECK(length(CAST(trace_id AS BLOB)) BETWEEN 1 AND 256),\n  schema_version INTEGER NOT NULL CHECK(schema_version = 1),\n  request_id TEXT NOT NULL\n    CHECK(length(CAST(request_id AS BLOB)) BETWEEN 1 AND 256),\n  generation_id TEXT NOT NULL\n    CHECK(length(CAST(generation_id AS BLOB)) BETWEEN 1 AND 256),\n  origin_scope_id TEXT NOT NULL\n    CHECK(length(CAST(origin_scope_id AS BLOB)) BETWEEN 1 AND 256),\n  origin TEXT NOT NULL\n    CHECK(origin IN ('local','server','imported','legacy_inferred')),\n  lifecycle TEXT NOT NULL CHECK(lifecycle = 'sealed'),\n  completeness_at_seal TEXT NOT NULL\n    CHECK(completeness_at_seal IN ('complete','partial','redacted','unavailable')),\n  selected_attempt_id TEXT NOT NULL\n    CHECK(length(CAST(selected_attempt_id AS BLOB)) BETWEEN 1 AND 256),\n  policy_version TEXT NOT NULL\n    CHECK(length(CAST(policy_version AS BLOB)) BETWEEN 1 AND 256),\n  aggregate_json TEXT NOT NULL\n    CHECK(length(CAST(aggregate_json AS BLOB)) <= 262144),\n  visibility_state TEXT NOT NULL\n    CHECK(visibility_state IN ('migrating','active')),\n  created_at TEXT NOT NULL,\n  sealed_at TEXT NOT NULL,\n  connection_authority_id TEXT\n    CHECK(connection_authority_id IS NULL OR length(CAST(connection_authority_id AS BLOB)) BETWEEN 1 AND 256),\n  tenant_id TEXT\n    CHECK(tenant_id IS NULL OR length(CAST(tenant_id AS BLOB)) BETWEEN 1 AND 256),\n  server_trace_id TEXT\n    CHECK(server_trace_id IS NULL OR length(CAST(server_trace_id AS BLOB)) BETWEEN 1 AND 256),\n  wire_schema_version TEXT\n    CHECK(wire_schema_version IS NULL OR length(CAST(wire_schema_version AS BLOB)) BETWEEN 1 AND 256),\n  import_package_fingerprint TEXT\n    CHECK(import_package_fingerprint IS NULL OR length(CAST(import_package_fingerprint AS BLOB)) BETWEEN 1 AND 256),\n  external_trace_id TEXT\n    CHECK(external_trace_id IS NULL OR length(CAST(external_trace_id AS BLOB)) BETWEEN 1 AND 256),\n  legacy_conversation_id TEXT\n    CHECK(legacy_conversation_id IS NULL OR length(CAST(legacy_conversation_id AS BLOB)) BETWEEN 1 AND 256),\n  legacy_message_id TEXT\n    CHECK(legacy_message_id IS NULL OR length(CAST(legacy_message_id AS BLOB)) BETWEEN 1 AND 256),\n  PRIMARY KEY(profile_id, trace_id),\n  CHECK(\n    (\n      origin = 'local'\n      AND origin_scope_id = profile_id\n      AND connection_authority_id IS NULL\n      AND tenant_id IS NULL\n      AND server_trace_id IS NULL\n      AND wire_schema_version IS NULL\n      AND import_package_fingerprint IS NULL\n      AND external_trace_id IS NULL\n      AND legacy_conversation_id IS NULL\n      AND legacy_message_id IS NULL\n    )\n    OR (\n      origin = 'server'\n      AND connection_authority_id IS NOT NULL\n      AND server_trace_id IS NOT NULL\n      AND wire_schema_version IS NOT NULL\n      AND origin_scope_id = COALESCE(tenant_id, 'authority-root')\n      AND import_package_fingerprint IS NULL\n      AND external_trace_id IS NULL\n      AND legacy_conversation_id IS NULL\n      AND legacy_message_id IS NULL\n    )\n    OR (\n      origin = 'imported'\n      AND origin_scope_id = import_package_fingerprint\n      AND import_package_fingerprint IS NOT NULL\n      AND external_trace_id IS NOT NULL\n      AND connection_authority_id IS NULL\n      AND tenant_id IS NULL\n      AND server_trace_id IS NULL\n      AND wire_schema_version IS NULL\n      AND legacy_conversation_id IS NULL\n      AND legacy_message_id IS NULL\n    )\n    OR (\n      origin = 'legacy_inferred'\n      AND origin_scope_id = profile_id\n      AND legacy_conversation_id IS NOT NULL\n      AND legacy_message_id IS NOT NULL\n      AND connection_authority_id IS NULL\n      AND tenant_id IS NULL\n      AND server_trace_id IS NULL\n      AND wire_schema_version IS NULL\n      AND import_package_fingerprint IS NULL\n      AND external_trace_id IS NULL\n    )\n  )\n)",
            "CREATE TABLE rag_evidence_runs(\n  profile_id TEXT NOT NULL,\n  trace_id TEXT NOT NULL,\n  run_id TEXT NOT NULL\n    CHECK(length(CAST(run_id AS BLOB)) BETWEEN 1 AND 256),\n  run_ordinal INTEGER NOT NULL CHECK(run_ordinal >= 0),\n  stage TEXT NOT NULL CHECK(length(stage) BETWEEN 1 AND 256),\n  redaction_state TEXT NOT NULL\n    CHECK(redaction_state IN ('available','redacted','purged')),\n  run_payload_json TEXT\n    CHECK(run_payload_json IS NULL OR length(CAST(run_payload_json AS BLOB)) <= 4194304),\n  started_at TEXT NOT NULL,\n  ended_at TEXT,\n  purged_at TEXT,\n  PRIMARY KEY(profile_id, trace_id, run_id),\n  UNIQUE(profile_id, trace_id, run_ordinal),\n  FOREIGN KEY(profile_id, trace_id)\n    REFERENCES rag_citation_traces(profile_id, trace_id) ON DELETE CASCADE,\n  CHECK(\n    (redaction_state = 'available' AND run_payload_json IS NOT NULL AND purged_at IS NULL)\n    OR (redaction_state = 'redacted' AND run_payload_json IS NULL)\n    OR (redaction_state = 'purged' AND run_payload_json IS NULL AND purged_at IS NOT NULL)\n  )\n)",
            "CREATE TABLE rag_evidence_snapshots(\n  profile_id TEXT NOT NULL\n    CHECK(length(CAST(profile_id AS BLOB)) BETWEEN 1 AND 256),\n  payload_id TEXT NOT NULL\n    CHECK(length(CAST(payload_id AS BLOB)) BETWEEN 1 AND 256),\n  governance_scope_id TEXT NOT NULL\n    CHECK(length(CAST(governance_scope_id AS BLOB)) BETWEEN 1 AND 256),\n  authority_id TEXT NOT NULL\n    CHECK(length(CAST(authority_id AS BLOB)) BETWEEN 1 AND 256),\n  confidentiality_policy_id TEXT NOT NULL\n    CHECK(length(CAST(confidentiality_policy_id AS BLOB)) BETWEEN 1 AND 256),\n  revocation_scope_id TEXT NOT NULL\n    CHECK(length(CAST(revocation_scope_id AS BLOB)) BETWEEN 1 AND 256),\n  origin_namespace TEXT NOT NULL\n    CHECK(length(CAST(origin_namespace AS BLOB)) BETWEEN 1 AND 256),\n  origin_payload_id TEXT NOT NULL\n    CHECK(length(CAST(origin_payload_id AS BLOB)) BETWEEN 1 AND 256),\n  storage_mode TEXT NOT NULL\n    CHECK(storage_mode IN ('embedded','server_reference','ephemeral','redacted')),\n  redaction_state TEXT NOT NULL\n    CHECK(redaction_state IN ('available','redacted','purged')),\n  retention_class TEXT NOT NULL CHECK(length(retention_class) BETWEEN 1 AND 256),\n  snapshot_text TEXT\n    CHECK(snapshot_text IS NULL OR length(CAST(snapshot_text AS BLOB)) <= 65536),\n  title TEXT,\n  source_identity_json TEXT\n    CHECK(source_identity_json IS NULL OR length(CAST(source_identity_json AS BLOB)) <= 16384),\n  locator_json TEXT\n    CHECK(locator_json IS NULL OR length(CAST(locator_json AS BLOB)) <= 16384),\n  lineage_json TEXT\n    CHECK(lineage_json IS NULL OR length(CAST(lineage_json AS BLOB)) <= 16384),\n  transformations_json TEXT\n    CHECK(transformations_json IS NULL OR length(CAST(transformations_json AS BLOB)) <= 16384),\n  content_hash TEXT\n    CHECK(content_hash IS NULL OR length(CAST(content_hash AS BLOB)) BETWEEN 1 AND 256),\n  comparison_fingerprint TEXT\n    CHECK(comparison_fingerprint IS NULL OR length(CAST(comparison_fingerprint AS BLOB)) BETWEEN 1 AND 256),\n  created_at TEXT NOT NULL,\n  retain_until TEXT,\n  purged_at TEXT,\n  PRIMARY KEY(profile_id, payload_id),\n  CHECK(\n    (redaction_state = 'available' AND purged_at IS NULL)\n    OR (redaction_state = 'redacted')\n    OR (\n      redaction_state = 'purged'\n      AND snapshot_text IS NULL\n      AND title IS NULL\n      AND source_identity_json IS NULL\n      AND locator_json IS NULL\n      AND lineage_json IS NULL\n      AND transformations_json IS NULL\n      AND content_hash IS NULL\n      AND comparison_fingerprint IS NULL\n      AND purged_at IS NOT NULL\n    )\n  )\n)",
            "CREATE TABLE rag_identity_context(\n  context_name TEXT PRIMARY KEY NOT NULL CHECK(context_name = 'default'),\n  profile_id TEXT UNIQUE NOT NULL\n    CHECK(length(CAST(profile_id AS BLOB)) BETWEEN 1 AND 256),\n  local_authority_id TEXT UNIQUE NOT NULL\n    CHECK(length(CAST(local_authority_id AS BLOB)) BETWEEN 1 AND 256),\n  fingerprint_key_id TEXT UNIQUE NOT NULL\n    CHECK(length(CAST(fingerprint_key_id AS BLOB)) BETWEEN 1 AND 256),\n  created_at TEXT NOT NULL\n)",
            "CREATE TABLE rag_legacy_migration_journal(\n  profile_id TEXT NOT NULL\n    CHECK(length(CAST(profile_id AS BLOB)) BETWEEN 1 AND 256),\n  conversation_id TEXT NOT NULL,\n  source_fingerprint TEXT NOT NULL\n    CHECK(length(CAST(source_fingerprint AS BLOB)) BETWEEN 1 AND 256),\n  state TEXT NOT NULL\n    CHECK(state IN ('pending','running','complete','failed','diverged')),\n  attempt_count INTEGER NOT NULL CHECK(attempt_count >= 0),\n  started_at TEXT NOT NULL,\n  updated_at TEXT NOT NULL,\n  next_message_cursor TEXT\n    CHECK(next_message_cursor IS NULL OR length(CAST(next_message_cursor AS BLOB)) BETWEEN 1 AND 256),\n  error_code TEXT CHECK(error_code IS NULL OR length(error_code) <= 256),\n  completed_at TEXT,\n  PRIMARY KEY(profile_id, conversation_id),\n  FOREIGN KEY(conversation_id) REFERENCES conversations(id) ON DELETE CASCADE\n)",
            "CREATE TABLE rag_message_trace_owners(\n  profile_id TEXT NOT NULL,\n  message_id TEXT NOT NULL,\n  message_revision INTEGER NOT NULL CHECK(message_revision >= 0),\n  trace_id TEXT NOT NULL,\n  state TEXT NOT NULL CHECK(state IN ('active','body_mismatch','deleted')),\n  body_fingerprint TEXT NOT NULL\n    CHECK(length(CAST(body_fingerprint AS BLOB)) BETWEEN 1 AND 256),\n  idempotency_key TEXT NOT NULL\n    CHECK(length(CAST(idempotency_key AS BLOB)) BETWEEN 1 AND 256),\n  created_at TEXT NOT NULL,\n  updated_at TEXT NOT NULL,\n  PRIMARY KEY(profile_id, message_id, message_revision, trace_id),\n  UNIQUE(profile_id, idempotency_key),\n  FOREIGN KEY(message_id) REFERENCES messages(id) ON DELETE CASCADE,\n  FOREIGN KEY(profile_id, trace_id)\n    REFERENCES rag_citation_traces(profile_id, trace_id) ON DELETE RESTRICT\n)",
            "CREATE TABLE rag_payload_tombstones(\n  profile_id TEXT NOT NULL\n    CHECK(length(CAST(profile_id AS BLOB)) BETWEEN 1 AND 256),\n  origin_namespace TEXT NOT NULL\n    CHECK(length(CAST(origin_namespace AS BLOB)) BETWEEN 1 AND 256),\n  origin_payload_id TEXT NOT NULL\n    CHECK(length(CAST(origin_payload_id AS BLOB)) BETWEEN 1 AND 256),\n  revocation_scope_id TEXT NOT NULL\n    CHECK(length(CAST(revocation_scope_id AS BLOB)) BETWEEN 1 AND 256),\n  reason_code TEXT NOT NULL CHECK(length(reason_code) BETWEEN 1 AND 256),\n  policy_version TEXT NOT NULL\n    CHECK(length(CAST(policy_version AS BLOB)) BETWEEN 1 AND 256),\n  revoked_at TEXT NOT NULL,\n  retain_until TEXT NOT NULL,\n  PRIMARY KEY(profile_id, origin_namespace, origin_payload_id)\n)",
            "CREATE TABLE rag_source_observations(\n  profile_id TEXT NOT NULL,\n  trace_id TEXT NOT NULL,\n  prompt_set_id TEXT NOT NULL\n    CHECK(length(CAST(prompt_set_id AS BLOB)) BETWEEN 1 AND 256),\n  evidence_ordinal INTEGER NOT NULL CHECK(evidence_ordinal >= 0),\n  snapshot_payload_id TEXT NOT NULL,\n  resolver_kind TEXT NOT NULL\n    CHECK(length(CAST(resolver_kind AS BLOB)) BETWEEN 1 AND 256),\n  resolver_version TEXT NOT NULL\n    CHECK(length(CAST(resolver_version AS BLOB)) BETWEEN 1 AND 256),\n  availability TEXT NOT NULL CHECK(length(availability) BETWEEN 1 AND 256),\n  permission_state TEXT NOT NULL CHECK(length(permission_state) BETWEEN 1 AND 256),\n  content_state TEXT NOT NULL CHECK(length(content_state) BETWEEN 1 AND 256),\n  location_state TEXT NOT NULL CHECK(length(location_state) BETWEEN 1 AND 256),\n  capabilities_json TEXT NOT NULL\n    CHECK(length(CAST(capabilities_json AS BLOB)) <= 8192),\n  request_nonce TEXT NOT NULL\n    CHECK(length(CAST(request_nonce AS BLOB)) BETWEEN 1 AND 256),\n  observed_at TEXT NOT NULL,\n  error_code TEXT CHECK(error_code IS NULL OR length(error_code) <= 256),\n  PRIMARY KEY(\n    profile_id,\n    trace_id,\n    prompt_set_id,\n    evidence_ordinal,\n    snapshot_payload_id,\n    resolver_kind,\n    resolver_version\n  ),\n  FOREIGN KEY(profile_id, trace_id)\n    REFERENCES rag_citation_traces(profile_id, trace_id) ON DELETE CASCADE,\n  FOREIGN KEY(profile_id, snapshot_payload_id)\n    REFERENCES rag_evidence_snapshots(profile_id, payload_id) ON DELETE CASCADE\n)",
            "CREATE TABLE rag_trace_evidence_refs(\n  profile_id TEXT NOT NULL,\n  trace_id TEXT NOT NULL,\n  prompt_set_id TEXT NOT NULL\n    CHECK(length(CAST(prompt_set_id AS BLOB)) BETWEEN 1 AND 256),\n  evidence_ordinal INTEGER NOT NULL CHECK(evidence_ordinal >= 0),\n  run_id TEXT NOT NULL,\n  snapshot_payload_id TEXT NOT NULL,\n  marker_ordinal INTEGER NOT NULL CHECK(marker_ordinal >= 0),\n  storage_mode TEXT NOT NULL\n    CHECK(storage_mode IN ('embedded','server_reference','ephemeral','redacted')),\n  PRIMARY KEY(profile_id, trace_id, prompt_set_id, evidence_ordinal),\n  UNIQUE(profile_id, trace_id, prompt_set_id, marker_ordinal),\n  FOREIGN KEY(profile_id, trace_id)\n    REFERENCES rag_citation_traces(profile_id, trace_id) ON DELETE CASCADE,\n  FOREIGN KEY(profile_id, trace_id, run_id)\n    REFERENCES rag_evidence_runs(profile_id, trace_id, run_id) ON DELETE CASCADE,\n  FOREIGN KEY(profile_id, snapshot_payload_id)\n    REFERENCES rag_evidence_snapshots(profile_id, payload_id) ON DELETE RESTRICT\n)",
            "CREATE TABLE research_quick_note_owner_proofs(\n  note_id     TEXT PRIMARY KEY NOT NULL\n              REFERENCES notes(id) ON DELETE CASCADE ON UPDATE CASCADE,\n  owner_proof TEXT NOT NULL CHECK (\n      length(owner_proof) = 64\n      AND owner_proof = lower(owner_proof)\n      AND owner_proof NOT GLOB '*[^0-9a-f]*'\n  ),\n  created_at  DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP\n)",
            "CREATE TABLE review_history (\n    id TEXT PRIMARY KEY,\n    flashcard_id TEXT REFERENCES flashcards(id) ON DELETE CASCADE,\n    reviewed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,\n    rating INTEGER NOT NULL,  -- 0-5 (Again, Hard, Good, Easy, etc.)\n    time_taken INTEGER,       -- Seconds to answer\n    interval_before INTEGER,  -- Previous interval\n    interval_after INTEGER,   -- New interval\n    ease_before REAL,\n    ease_after REAL\n)",
            "CREATE TABLE schema_version (\n                version INTEGER PRIMARY KEY NOT NULL\n            )",
            "CREATE TABLE site_configs (\n        id INTEGER PRIMARY KEY AUTOINCREMENT,\n        domain TEXT UNIQUE NOT NULL,\n        config_data TEXT NOT NULL,\n        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,\n        updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP\n    )",
            "CREATE TABLE sqlite_sequence(name,seq)",
            "CREATE TABLE study_sessions (\n    id TEXT PRIMARY KEY,\n    entity_type TEXT NOT NULL,  -- topic, flashcard_deck, mindmap\n    entity_id TEXT NOT NULL,\n    started_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,\n    ended_at TIMESTAMP,\n    duration INTEGER,  -- Seconds\n    cards_reviewed INTEGER DEFAULT 0,\n    topics_completed INTEGER DEFAULT 0,\n    metadata TEXT     -- JSON for session details\n)",
            "CREATE TABLE \"subscription_filters\" (\n                        id INTEGER PRIMARY KEY AUTOINCREMENT,\n                        subscription_id INTEGER,\n                        name TEXT NOT NULL,\n                        is_active BOOLEAN DEFAULT 1,\n                        conditions TEXT NOT NULL,\n                        action TEXT NOT NULL CHECK(action IN ('auto_ingest','auto_ignore','tag','priority','notify','include','exclude','flag')),\n                        action_params TEXT,\n                        priority INTEGER DEFAULT 0,\n                        is_include_required BOOLEAN DEFAULT 0,\n                        created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,\n                        updated_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,\n                        FOREIGN KEY (subscription_id) REFERENCES subscriptions(id) ON DELETE CASCADE\n                    )",
            "CREATE TABLE subscription_items (\n                id INTEGER PRIMARY KEY AUTOINCREMENT,\n                subscription_id INTEGER NOT NULL,\n                \n                -- Common fields\n                url TEXT NOT NULL,\n                title TEXT,\n                content_hash TEXT,\n                published_date DATETIME,\n                \n                -- Enhanced metadata\n                author TEXT,\n                categories TEXT,\n                enclosures TEXT,\n                extracted_data TEXT,\n                \n                -- Status tracking\n                status TEXT DEFAULT 'new' CHECK(status IN ('new', 'reviewed', 'ingested', 'ignored', 'error')),\n                media_id INTEGER,\n                processing_error TEXT,\n                \n                -- Change tracking for URLs\n                previous_hash TEXT,\n                change_percentage FLOAT,\n                diff_summary TEXT,\n                change_type TEXT CHECK(change_type IN (NULL, 'content', 'metadata', 'structural', 'new', 'removed')),\n                \n                -- Deduplication\n                canonical_url TEXT,\n                duplicate_of INTEGER,\n                \n                created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,\n                updated_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP, queued_for_briefing BOOLEAN DEFAULT 0, run_id INTEGER, alert_matches TEXT, content TEXT, content_format TEXT, content_kind TEXT, is_flagged BOOLEAN DEFAULT 0, effective_date TEXT GENERATED ALWAYS AS (COALESCE(datetime(published_date), datetime(created_at))) VIRTUAL,\n                \n                FOREIGN KEY (subscription_id) REFERENCES subscriptions(id) ON DELETE CASCADE,\n                FOREIGN KEY (duplicate_of) REFERENCES subscription_items(id),\n                UNIQUE(subscription_id, url, content_hash)\n            )",
            "CREATE VIRTUAL TABLE subscription_items_fts USING fts5(\n                title,\n                content,\n                author,\n                content='subscription_items',\n                content_rowid='id'\n            )",
            "CREATE TABLE 'subscription_items_fts_config'(k PRIMARY KEY, v) WITHOUT ROWID",
            "CREATE TABLE 'subscription_items_fts_data'(id INTEGER PRIMARY KEY, block BLOB)",
            "CREATE TABLE 'subscription_items_fts_docsize'(id INTEGER PRIMARY KEY, sz BLOB)",
            "CREATE TABLE 'subscription_items_fts_idx'(segid, term, pgno, PRIMARY KEY(segid, term)) WITHOUT ROWID",
            "CREATE TABLE subscription_stats (\n                id INTEGER PRIMARY KEY AUTOINCREMENT,\n                subscription_id INTEGER NOT NULL,\n                date DATE NOT NULL,\n                \n                -- Daily statistics\n                checks_performed INTEGER DEFAULT 0,\n                successful_checks INTEGER DEFAULT 0,\n                new_items_found INTEGER DEFAULT 0,\n                items_ingested INTEGER DEFAULT 0,\n                errors_encountered INTEGER DEFAULT 0,\n                \n                -- Performance metrics\n                avg_response_time_ms INTEGER,\n                total_bytes_transferred INTEGER,\n                \n                created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,\n                \n                FOREIGN KEY (subscription_id) REFERENCES subscriptions(id) ON DELETE CASCADE,\n                UNIQUE(subscription_id, date)\n            )",
            "CREATE TABLE subscription_templates (\n                id INTEGER PRIMARY KEY AUTOINCREMENT,\n                name TEXT NOT NULL,\n                description TEXT,\n                category TEXT,\n                \n                -- Template configuration\n                type TEXT NOT NULL,\n                check_frequency INTEGER,\n                extraction_method TEXT,\n                extraction_rules TEXT,\n                processing_options TEXT,\n                auth_config_template TEXT,\n                \n                -- Popularity tracking\n                usage_count INTEGER DEFAULT 0,\n                \n                created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,\n                updated_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP\n            )",
            "CREATE TABLE subscriptions (\n                id INTEGER PRIMARY KEY AUTOINCREMENT,\n                name TEXT NOT NULL,\n                type TEXT NOT NULL CHECK(type IN ('rss', 'atom', 'json_feed', 'url', 'url_list', 'podcast', 'sitemap', 'api')),\n                source TEXT NOT NULL,\n                description TEXT,\n                \n                -- Organization\n                tags TEXT,\n                priority INTEGER DEFAULT 3 CHECK(priority BETWEEN 1 AND 5),\n                folder TEXT,\n                \n                -- Monitoring configuration\n                check_frequency INTEGER DEFAULT 3600,\n                last_checked DATETIME,\n                last_successful_check DATETIME,\n                last_error TEXT,\n                error_count INTEGER DEFAULT 0,\n                consecutive_failures INTEGER DEFAULT 0,\n                is_active BOOLEAN DEFAULT 1,\n                is_paused BOOLEAN DEFAULT 0,\n                auto_pause_threshold INTEGER DEFAULT 10,\n                \n                -- Authentication & Headers\n                auth_config TEXT,\n                custom_headers TEXT,\n                rate_limit_config TEXT,\n                \n                -- Processing options\n                extraction_method TEXT DEFAULT 'auto',\n                extraction_rules TEXT,\n                processing_options TEXT,\n                auto_ingest BOOLEAN DEFAULT 0,\n                notification_config TEXT,\n                \n                -- Change detection for URLs\n                change_threshold FLOAT DEFAULT 0.0,\n                ignore_selectors TEXT,\n                \n                -- Performance optimization\n                etag TEXT,\n                last_modified TEXT,\n                \n                created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,\n                updated_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP\n            )",
            "CREATE TABLE sync_conflicts(\n  id INTEGER PRIMARY KEY AUTOINCREMENT,\n  session_id TEXT NOT NULL REFERENCES sync_sessions(session_id),\n  note_id TEXT REFERENCES notes(id),\n  file_path TEXT NOT NULL,\n  conflict_type TEXT NOT NULL CHECK(conflict_type IN ('both_changed', 'deleted_on_disk', 'deleted_in_db')),\n  db_content_hash TEXT,\n  disk_content_hash TEXT,\n  db_modified_time DATETIME,\n  disk_modified_time REAL,\n  resolution TEXT CHECK(resolution IN ('use_db', 'use_disk', 'merge', 'skip', NULL)),\n  resolved_at DATETIME,\n  created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP\n, losing_side TEXT, losing_content TEXT, preserved_file_path TEXT)",
            "CREATE TABLE sync_log(\n  change_id   INTEGER  PRIMARY KEY AUTOINCREMENT,\n  entity      TEXT     NOT NULL,\n  entity_id   TEXT     NOT NULL,\n  operation   TEXT     NOT NULL CHECK(operation IN('create','update','delete')),\n  timestamp   DATETIME NOT NULL,\n  client_id   TEXT     NOT NULL,\n  version     INTEGER  NOT NULL,\n  payload     TEXT     NOT NULL          /* JSON blob */\n)",
            "CREATE TABLE sync_sessions(\n  id INTEGER PRIMARY KEY AUTOINCREMENT,\n  session_id TEXT UNIQUE NOT NULL,  -- UUID for the sync session\n  sync_root_folder TEXT NOT NULL,\n  sync_direction TEXT NOT NULL CHECK(sync_direction IN ('disk_to_db', 'db_to_disk', 'bidirectional')),\n  conflict_resolution TEXT NOT NULL CHECK(conflict_resolution IN ('ask', 'disk_wins', 'db_wins', 'newer_wins')),\n  started_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,\n  completed_at DATETIME,\n  status TEXT NOT NULL CHECK(status IN ('running', 'completed', 'failed', 'cancelled')),\n  total_files INTEGER DEFAULT 0,\n  processed_files INTEGER DEFAULT 0,\n  conflicts_found INTEGER DEFAULT 0,\n  errors_count INTEGER DEFAULT 0,\n  client_id TEXT NOT NULL,\n  summary TEXT  -- JSON summary of the sync operation\n)",
            "CREATE TABLE topics (\n    id TEXT PRIMARY KEY,\n    path_id TEXT REFERENCES learning_paths(id) ON DELETE CASCADE,\n    parent_id TEXT REFERENCES topics(id) ON DELETE CASCADE,\n    title TEXT NOT NULL,\n    content TEXT,\n    topic_order INTEGER DEFAULT 0,\n    status TEXT DEFAULT 'not_started',  -- not_started, in_progress, completed\n    progress REAL DEFAULT 0.0,  -- 0.0 to 1.0\n    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,\n    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,\n    created_by TEXT NOT NULL,\n    last_modified_by TEXT NOT NULL,\n    version INTEGER DEFAULT 1,\n    is_deleted INTEGER DEFAULT 0,\n    metadata TEXT     -- JSON for additional data\n)",
            "CREATE VIRTUAL TABLE topics_fts USING fts5(\n    title, content, content=topics, content_rowid=rowid\n)",
            "CREATE TABLE 'topics_fts_config'(k PRIMARY KEY, v) WITHOUT ROWID",
            "CREATE TABLE 'topics_fts_data'(id INTEGER PRIMARY KEY, block BLOB)",
            "CREATE TABLE 'topics_fts_docsize'(id INTEGER PRIMARY KEY, sz BLOB)",
            "CREATE TABLE 'topics_fts_idx'(segid, term, pgno, PRIMARY KEY(segid, term)) WITHOUT ROWID",
            "CREATE TABLE transcript_annotations (\n    annotation_id TEXT PRIMARY KEY,\n    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,\n    row_key TEXT NOT NULL,\n    message_id TEXT,\n    quote_text TEXT NOT NULL,\n    comment TEXT NOT NULL,\n    created_at TEXT NOT NULL,\n    updated_at TEXT NOT NULL,\n    deleted BOOLEAN NOT NULL DEFAULT 0\n)",
            "CREATE TABLE url_snapshots (\n                id INTEGER PRIMARY KEY AUTOINCREMENT,\n                subscription_id INTEGER NOT NULL,\n                url TEXT NOT NULL,\n                content_hash TEXT NOT NULL,\n                extracted_content TEXT,\n                raw_html TEXT,\n                headers TEXT,\n                -- Stable hash of the ignore_selectors/extraction_method in\n                -- force when this snapshot's extracted_content was captured\n                -- (TASK-1362). Nullable: pre-migration rows have none, and\n                -- comparing across a settings change must re-baseline\n                -- rather than diff (see Subscriptions/noise_defaults.py).\n                extraction_fingerprint TEXT,\n                created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,\n\n                FOREIGN KEY (subscription_id) REFERENCES subscriptions(id) ON DELETE CASCADE\n            )",
            "CREATE TABLE visual_identity_assets (\n    id INTEGER PRIMARY KEY AUTOINCREMENT,\n    owner_user_id INTEGER NOT NULL,\n    pack_id INTEGER REFERENCES visual_identity_packs(id),\n    pack_version_id INTEGER NOT NULL REFERENCES visual_identity_pack_versions(id),\n    expression_key TEXT NOT NULL,\n    original_expression_key TEXT NOT NULL DEFAULT '',\n    display_label TEXT NOT NULL DEFAULT '',\n    source_filename TEXT NOT NULL,\n    storage_relpath TEXT NOT NULL,\n    content_type TEXT NOT NULL,\n    bytes INTEGER NOT NULL CHECK(bytes > 0),\n    sha256 TEXT NOT NULL,\n    width INTEGER NOT NULL CHECK(width > 0),\n    height INTEGER NOT NULL CHECK(height > 0),\n    source_context_json TEXT NOT NULL DEFAULT '{}',\n    is_animated INTEGER NOT NULL DEFAULT 0 CHECK(is_animated IN (0, 1)),\n    frame_count INTEGER,\n    duration_ms INTEGER,\n    preview_relpath TEXT,\n    deleted INTEGER NOT NULL DEFAULT 0 CHECK(deleted IN (0, 1)),\n    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,\n    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP\n)",
            "CREATE TABLE visual_identity_bindings (\n    id INTEGER PRIMARY KEY AUTOINCREMENT,\n    owner_user_id INTEGER NOT NULL,\n    actor_kind TEXT NOT NULL CHECK(actor_kind IN ('character', 'persona')),\n    actor_id TEXT NOT NULL,\n    pack_id INTEGER NOT NULL REFERENCES visual_identity_packs(id),\n    active_version_id INTEGER NOT NULL REFERENCES visual_identity_pack_versions(id),\n    status TEXT NOT NULL DEFAULT 'active' CHECK(status IN ('active', 'deleted')),\n    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,\n    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,\n    version INTEGER NOT NULL DEFAULT 1\n)",
            "CREATE TABLE visual_identity_pack_versions (\n    id INTEGER PRIMARY KEY AUTOINCREMENT,\n    pack_id INTEGER NOT NULL REFERENCES visual_identity_packs(id),\n    owner_user_id INTEGER NOT NULL,\n    version_number INTEGER NOT NULL,\n    default_expression_key TEXT NOT NULL DEFAULT 'neutral',\n    manifest_json TEXT NOT NULL,\n    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,\n    UNIQUE(pack_id, version_number)\n)",
            "CREATE TABLE visual_identity_packs (\n    id INTEGER PRIMARY KEY AUTOINCREMENT,\n    owner_user_id INTEGER NOT NULL,\n    title TEXT NOT NULL,\n    description TEXT NOT NULL DEFAULT '',\n    status TEXT NOT NULL DEFAULT 'active'\n        CHECK(status IN ('active', 'archived', 'deleted')),\n    active_version_id INTEGER REFERENCES visual_identity_pack_versions(id),\n    default_expression_key TEXT NOT NULL DEFAULT 'neutral',\n    source_kind TEXT NOT NULL DEFAULT 'manual',\n    source_context_json TEXT NOT NULL DEFAULT '{}',\n    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,\n    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,\n    version INTEGER NOT NULL DEFAULT 1\n)",
            "CREATE TABLE watchlist_sources (\n                watchlist_id    INTEGER NOT NULL REFERENCES watchlists(id)     ON DELETE CASCADE,\n                subscription_id INTEGER NOT NULL REFERENCES subscriptions(id)  ON DELETE CASCADE,\n                added_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,\n                PRIMARY KEY (watchlist_id, subscription_id)\n            )",
            "CREATE TABLE watchlists (\n                id INTEGER PRIMARY KEY AUTOINCREMENT,\n                name TEXT NOT NULL,\n                description TEXT,\n                tags TEXT,\n                is_active BOOLEAN DEFAULT 1,\n                sort_order INTEGER DEFAULT 0,\n                created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,\n                updated_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP\n            , briefing_selection_mode TEXT DEFAULT 'auto_featured', default_briefing_preset_id INTEGER, briefing_cadence_seconds INTEGER)",
            "CREATE TABLE world_book_entries(\n  id              INTEGER  PRIMARY KEY AUTOINCREMENT,\n  world_book_id   INTEGER  NOT NULL REFERENCES world_books(id) ON DELETE CASCADE,\n  keys            TEXT     NOT NULL, -- JSON array of keywords\n  content         TEXT     NOT NULL,\n  enabled         BOOLEAN  DEFAULT 1,\n  position        TEXT     DEFAULT 'before_char', -- before_char, after_char, at_start, at_end\n  insertion_order INTEGER  DEFAULT 0,\n  priority        INTEGER  DEFAULT 0,\n  selective       BOOLEAN  DEFAULT 0,\n  secondary_keys  TEXT,    -- JSON array of secondary keywords\n  case_sensitive  BOOLEAN  DEFAULT 0,\n  regex           BOOLEAN  DEFAULT 0,\n  extensions      TEXT,    -- JSON for future extensibility\n  created_at      DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,\n  last_modified   DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP\n)",
            "CREATE VIRTUAL TABLE world_book_entries_fts\nUSING fts5(\n  keys, content,\n  content='world_book_entries',\n  content_rowid='id'\n)",
            "CREATE TABLE 'world_book_entries_fts_config'(k PRIMARY KEY, v) WITHOUT ROWID",
            "CREATE TABLE 'world_book_entries_fts_data'(id INTEGER PRIMARY KEY, block BLOB)",
            "CREATE TABLE 'world_book_entries_fts_docsize'(id INTEGER PRIMARY KEY, sz BLOB)",
            "CREATE TABLE 'world_book_entries_fts_idx'(segid, term, pgno, PRIMARY KEY(segid, term)) WITHOUT ROWID",
            "CREATE TABLE world_books(\n  id              INTEGER  PRIMARY KEY AUTOINCREMENT,\n  name            TEXT     UNIQUE NOT NULL,\n  description     TEXT,\n  scan_depth      INTEGER  DEFAULT 3,\n  token_budget    INTEGER  DEFAULT 500,\n  recursive_scanning BOOLEAN DEFAULT 0,\n  enabled         BOOLEAN  NOT NULL DEFAULT 1,\n  created_at      DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,\n  last_modified   DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,\n  deleted         BOOLEAN  NOT NULL DEFAULT 0,\n  client_id       TEXT     NOT NULL DEFAULT 'unknown',\n  version         INTEGER  NOT NULL DEFAULT 1\n)",
            "CREATE VIRTUAL TABLE world_books_fts\nUSING fts5(\n  name, description,\n  content='world_books',\n  content_rowid='id'\n)",
            "CREATE TABLE 'world_books_fts_config'(k PRIMARY KEY, v) WITHOUT ROWID",
            "CREATE TABLE 'world_books_fts_data'(id INTEGER PRIMARY KEY, block BLOB)",
            "CREATE TABLE 'world_books_fts_docsize'(id INTEGER PRIMARY KEY, sz BLOB)",
            "CREATE TABLE 'world_books_fts_idx'(segid, term, pgno, PRIMARY KEY(segid, term)) WITHOUT ROWID",
            "CREATE TRIGGER agent_lessons_seed_state_monotonic_update\nBEFORE UPDATE OF scope_mode, state ON agent_lessons_seed_state\nWHEN (OLD.state = 'seeded' AND NEW.state <> 'seeded')\n OR (\n   OLD.scope_mode = 'synchronized'\n   AND (\n     NEW.scope_mode <> 'synchronized'\n     OR (OLD.state = 'not_seeded' AND NEW.state = 'unknown')\n   )\n )\nBEGIN\n  SELECT RAISE(ABORT, 'agent_lessons_seed_state cannot regress');\nEND",
            "CREATE TRIGGER canvas_documents_ownership_immutable\nBEFORE UPDATE OF id, conversation_id, created_at ON canvas_documents\nWHEN\n  OLD.id IS NOT NEW.id\n  OR OLD.conversation_id IS NOT NEW.conversation_id\n  OR OLD.created_at IS NOT NEW.created_at\nBEGIN\n  SELECT RAISE(ABORT, 'canvas document ownership is immutable');\nEND",
            "CREATE TRIGGER canvas_origin_message_owner_guard\nBEFORE UPDATE OF conversation_id ON messages\nWHEN OLD.conversation_id IS NOT NEW.conversation_id\n  AND EXISTS (\n    SELECT 1\n      FROM canvas_revisions AS revision\n      JOIN canvas_documents AS document\n        ON document.id = revision.canvas_id\n     WHERE revision.origin_message_id = OLD.id\n       AND document.conversation_id IS NOT NEW.conversation_id\n  )\nBEGIN\n  SELECT RAISE(ABORT, 'canvas revision origin owner mismatch');\nEND",
            "CREATE TRIGGER canvas_revisions_no_delete\nBEFORE DELETE ON canvas_revisions\nWHEN canvas_revision_delete_authorized(OLD.canvas_id) <> 1\nBEGIN\n  SELECT RAISE(ABORT, 'canvas revision deletion authorization required');\nEND",
            "CREATE TRIGGER canvas_revisions_no_update\nBEFORE UPDATE ON canvas_revisions\nBEGIN\n  SELECT RAISE(ABORT, 'canvas revisions are immutable');\nEND",
            "CREATE TRIGGER canvas_revisions_origin_owner_guard\nBEFORE INSERT ON canvas_revisions\nWHEN NOT EXISTS (\n  SELECT 1\n    FROM canvas_documents AS document\n    JOIN messages AS message\n      ON message.id = NEW.origin_message_id\n   WHERE document.id = NEW.canvas_id\n     AND message.conversation_id = document.conversation_id\n)\nBEGIN\n  SELECT RAISE(ABORT, 'canvas revision origin owner mismatch');\nEND",
            "CREATE TRIGGER canvas_revisions_parent_guard\nBEFORE INSERT ON canvas_revisions\nWHEN NEW.parent_revision_id IS NOT NULL AND NOT EXISTS (\n  SELECT 1\n    FROM canvas_revisions AS parent\n   WHERE parent.id = NEW.parent_revision_id\n     AND parent.canvas_id = NEW.canvas_id\n     AND parent.sequence < NEW.sequence\n)\nBEGIN\n  SELECT RAISE(ABORT, 'canvas revision parent mismatch');\nEND",
            "CREATE TRIGGER character_cards_ad\nAFTER DELETE ON character_cards BEGIN\n  INSERT INTO character_cards_fts(character_cards_fts,rowid,\n                                  name,description,personality,scenario,system_prompt)\n  VALUES('delete',old.id,old.name,old.description,old.personality,old.scenario,old.system_prompt);\nEND",
            "CREATE TRIGGER character_cards_ai\nAFTER INSERT ON character_cards BEGIN\n  INSERT INTO character_cards_fts(rowid,name,description,personality,scenario,system_prompt)\n  SELECT new.id,new.name,new.description,new.personality,new.scenario,new.system_prompt\n  WHERE new.deleted = 0;\nEND",
            "CREATE TRIGGER character_cards_au\nAFTER UPDATE ON character_cards BEGIN\n  INSERT INTO character_cards_fts(character_cards_fts,rowid,\n                                  name,description,personality,scenario,system_prompt)\n  SELECT 'delete',old.id,old.name,old.description,old.personality,old.scenario,old.system_prompt\n  WHERE old.deleted = 0;\n\n  INSERT INTO character_cards_fts(rowid,name,description,personality,scenario,system_prompt)\n  SELECT new.id,new.name,new.description,new.personality,new.scenario,new.system_prompt\n  WHERE new.deleted = 0;\nEND",
            "CREATE TRIGGER character_cards_sync_create\nAFTER INSERT ON character_cards BEGIN\n  INSERT INTO sync_log(entity,entity_id,operation,timestamp,client_id,version,payload)\n  VALUES('character_cards',CAST(NEW.id AS TEXT),'create',NEW.last_modified,NEW.client_id,NEW.version,\n         json_object('id',NEW.id,'name',NEW.name,'description',NEW.description,'personality',NEW.personality,\n                     'scenario',NEW.scenario,'post_history_instructions',NEW.post_history_instructions,\n                     'first_message',NEW.first_message,'message_example',NEW.message_example,'creator_notes',NEW.creator_notes,\n                     'system_prompt',NEW.system_prompt,'alternate_greetings',NEW.alternate_greetings,'tags',NEW.tags,'creator',NEW.creator,\n                     'character_version',NEW.character_version,'extensions',NEW.extensions,'created_at',NEW.created_at,\n                     'last_modified',NEW.last_modified,'deleted',NEW.deleted,'client_id',NEW.client_id,'version',NEW.version));\nEND",
            "CREATE TRIGGER character_cards_sync_delete\nAFTER UPDATE ON character_cards\nWHEN OLD.deleted = 0 AND NEW.deleted = 1\nBEGIN\n  INSERT INTO sync_log(entity,entity_id,operation,timestamp,client_id,version,payload)\n  VALUES('character_cards',CAST(NEW.id AS TEXT),'delete',NEW.last_modified,NEW.client_id,NEW.version,\n         json_object('id',NEW.id,'deleted',NEW.deleted,'last_modified',NEW.last_modified,\n                     'version',NEW.version,'client_id',NEW.client_id));\nEND",
            "CREATE TRIGGER character_cards_sync_undelete\nAFTER UPDATE ON character_cards\nWHEN OLD.deleted = 1 AND NEW.deleted = 0\nBEGIN\n  INSERT INTO sync_log(entity,entity_id,operation,timestamp,client_id,version,payload)\n  VALUES('character_cards',CAST(NEW.id AS TEXT),'update',NEW.last_modified,NEW.client_id,NEW.version,\n         json_object('id',NEW.id,'name',NEW.name,'description',NEW.description,'personality',NEW.personality,\n                     'scenario',NEW.scenario,'post_history_instructions',NEW.post_history_instructions,\n                     'first_message',NEW.first_message,'message_example',NEW.message_example,'creator_notes',NEW.creator_notes,\n                     'system_prompt',NEW.system_prompt,'alternate_greetings',NEW.alternate_greetings,'tags',NEW.tags,'creator',NEW.creator,\n                     'character_version',NEW.character_version,'extensions',NEW.extensions,'created_at',NEW.created_at,\n                     'last_modified',NEW.last_modified,'deleted',NEW.deleted,'client_id',NEW.client_id,'version',NEW.version));\nEND",
            "CREATE TRIGGER character_cards_sync_update\nAFTER UPDATE ON character_cards\nWHEN OLD.deleted = NEW.deleted AND (\n     OLD.name IS NOT NEW.name OR\n     OLD.description IS NOT NEW.description OR\n     OLD.personality IS NOT NEW.personality OR\n     OLD.scenario IS NOT NEW.scenario OR\n     OLD.image IS NOT NEW.image OR\n     OLD.post_history_instructions IS NOT NEW.post_history_instructions OR\n     OLD.first_message IS NOT NEW.first_message OR\n     OLD.message_example IS NOT NEW.message_example OR\n     OLD.creator_notes IS NOT NEW.creator_notes OR\n     OLD.system_prompt IS NOT NEW.system_prompt OR\n     OLD.alternate_greetings IS NOT NEW.alternate_greetings OR\n     OLD.tags IS NOT NEW.tags OR\n     OLD.creator IS NOT NEW.creator OR\n     OLD.character_version IS NOT NEW.character_version OR\n     OLD.extensions IS NOT NEW.extensions OR\n     OLD.last_modified IS NOT NEW.last_modified OR\n     OLD.version IS NOT NEW.version)\nBEGIN\n  INSERT INTO sync_log(entity,entity_id,operation,timestamp,client_id,version,payload)\n  VALUES('character_cards',CAST(NEW.id AS TEXT),'update',NEW.last_modified,NEW.client_id,NEW.version,\n         json_object('id',NEW.id,'name',NEW.name,'description',NEW.description,'personality',NEW.personality,\n                     'scenario',NEW.scenario,'post_history_instructions',NEW.post_history_instructions,\n                     'first_message',NEW.first_message,'message_example',NEW.message_example,'creator_notes',NEW.creator_notes,\n                     'system_prompt',NEW.system_prompt,'alternate_greetings',NEW.alternate_greetings,'tags',NEW.tags,'creator',NEW.creator,\n                     'character_version',NEW.character_version,'extensions',NEW.extensions,'created_at',NEW.created_at,\n                     'last_modified',NEW.last_modified,'deleted',NEW.deleted,'client_id',NEW.client_id,'version',NEW.version));\nEND",
            "CREATE TRIGGER character_conversation_search_characters_ad\nAFTER DELETE ON character_cards BEGIN\n  UPDATE character_conversation_search_revision\n     SET data_revision = data_revision + 1, updated_at = CURRENT_TIMESTAMP\n   WHERE singleton_id = 1;\n  INSERT INTO character_conversation_search_dirty(\n    conversation_id, data_authority_id, source_revision\n  )\n  SELECT c.id, state.data_authority_id, revision.data_revision\n    FROM conversations AS c,\n         character_conversation_search_state AS state,\n         character_conversation_search_revision AS revision\n   WHERE c.character_id = old.id\n     AND state.singleton_id = 1 AND state.activated = 1\n  ON CONFLICT(conversation_id) DO UPDATE SET\n    data_authority_id = excluded.data_authority_id,\n    source_revision = excluded.source_revision,\n    enqueued_at = CURRENT_TIMESTAMP;\nEND",
            "CREATE TRIGGER character_conversation_search_characters_ai\nAFTER INSERT ON character_cards BEGIN\n  UPDATE character_conversation_search_revision\n     SET data_revision = data_revision + 1, updated_at = CURRENT_TIMESTAMP\n   WHERE singleton_id = 1;\n  INSERT INTO character_conversation_search_dirty(\n    conversation_id, data_authority_id, source_revision\n  )\n  SELECT c.id, state.data_authority_id, revision.data_revision\n    FROM conversations AS c,\n         character_conversation_search_state AS state,\n         character_conversation_search_revision AS revision\n   WHERE c.character_id = new.id\n     AND state.singleton_id = 1 AND state.activated = 1\n  ON CONFLICT(conversation_id) DO UPDATE SET\n    data_authority_id = excluded.data_authority_id,\n    source_revision = excluded.source_revision,\n    enqueued_at = CURRENT_TIMESTAMP;\nEND",
            "CREATE TRIGGER character_conversation_search_characters_au\nAFTER UPDATE ON character_cards BEGIN\n  UPDATE character_conversation_search_revision\n     SET data_revision = data_revision + 1, updated_at = CURRENT_TIMESTAMP\n   WHERE singleton_id = 1;\n  INSERT INTO character_conversation_search_dirty(\n    conversation_id, data_authority_id, source_revision\n  )\n  SELECT c.id, state.data_authority_id, revision.data_revision\n    FROM conversations AS c,\n         character_conversation_search_state AS state,\n         character_conversation_search_revision AS revision\n   WHERE c.character_id = new.id\n     AND state.singleton_id = 1 AND state.activated = 1\n  ON CONFLICT(conversation_id) DO UPDATE SET\n    data_authority_id = excluded.data_authority_id,\n    source_revision = excluded.source_revision,\n    enqueued_at = CURRENT_TIMESTAMP;\nEND",
            "CREATE TRIGGER character_conversation_search_conversations_ad\nAFTER DELETE ON conversations BEGIN\n  UPDATE character_conversation_search_revision\n     SET data_revision = data_revision + 1, updated_at = CURRENT_TIMESTAMP\n   WHERE singleton_id = 1;\n  INSERT INTO character_conversation_search_dirty(\n    conversation_id, data_authority_id, source_revision\n  )\n  SELECT old.id, state.data_authority_id, revision.data_revision\n    FROM character_conversation_search_state AS state,\n         character_conversation_search_revision AS revision\n   WHERE state.singleton_id = 1 AND state.activated = 1\n  ON CONFLICT(conversation_id) DO UPDATE SET\n    data_authority_id = excluded.data_authority_id,\n    source_revision = excluded.source_revision,\n    enqueued_at = CURRENT_TIMESTAMP;\nEND",
            "CREATE TRIGGER character_conversation_search_conversations_ai\nAFTER INSERT ON conversations BEGIN\n  UPDATE character_conversation_search_revision\n     SET data_revision = data_revision + 1, updated_at = CURRENT_TIMESTAMP\n   WHERE singleton_id = 1;\n  INSERT INTO character_conversation_search_dirty(\n    conversation_id, data_authority_id, source_revision\n  )\n  SELECT new.id, state.data_authority_id, revision.data_revision\n    FROM character_conversation_search_state AS state,\n         character_conversation_search_revision AS revision\n   WHERE state.singleton_id = 1 AND state.activated = 1\n  ON CONFLICT(conversation_id) DO UPDATE SET\n    data_authority_id = excluded.data_authority_id,\n    source_revision = excluded.source_revision,\n    enqueued_at = CURRENT_TIMESTAMP;\nEND",
            "CREATE TRIGGER character_conversation_search_conversations_au\nAFTER UPDATE ON conversations BEGIN\n  UPDATE character_conversation_search_revision\n     SET data_revision = data_revision + 1, updated_at = CURRENT_TIMESTAMP\n   WHERE singleton_id = 1;\n  INSERT INTO character_conversation_search_dirty(\n    conversation_id, data_authority_id, source_revision\n  )\n  SELECT new.id, state.data_authority_id, revision.data_revision\n    FROM character_conversation_search_state AS state,\n         character_conversation_search_revision AS revision\n   WHERE state.singleton_id = 1 AND state.activated = 1\n  ON CONFLICT(conversation_id) DO UPDATE SET\n    data_authority_id = excluded.data_authority_id,\n    source_revision = excluded.source_revision,\n    enqueued_at = CURRENT_TIMESTAMP;\nEND",
            "CREATE TRIGGER character_conversation_search_documents_ad\nAFTER DELETE ON character_conversation_search_documents BEGIN\n  INSERT INTO character_conversation_fts(\n    character_conversation_fts, rowid, character_label, title, body\n  ) VALUES('delete', old.document_id, old.character_label, old.title, old.body);\nEND",
            "CREATE TRIGGER character_conversation_search_documents_ai\nAFTER INSERT ON character_conversation_search_documents BEGIN\n  INSERT INTO character_conversation_fts(rowid, character_label, title, body)\n  VALUES(new.document_id, new.character_label, new.title, new.body);\nEND",
            "CREATE TRIGGER character_conversation_search_documents_au\nAFTER UPDATE ON character_conversation_search_documents\nWHEN old.character_label IS NOT new.character_label\n  OR old.title IS NOT new.title OR old.body IS NOT new.body\nBEGIN\n  INSERT INTO character_conversation_fts(\n    character_conversation_fts, rowid, character_label, title, body\n  ) VALUES('delete', old.document_id, old.character_label, old.title, old.body);\n  INSERT INTO character_conversation_fts(rowid, character_label, title, body)\n  VALUES(new.document_id, new.character_label, new.title, new.body);\nEND",
            "CREATE TRIGGER character_conversation_search_messages_ad\nAFTER DELETE ON messages BEGIN\n  UPDATE character_conversation_search_revision\n     SET data_revision = data_revision + 1, updated_at = CURRENT_TIMESTAMP\n   WHERE singleton_id = 1;\n  INSERT INTO character_conversation_search_dirty(\n    conversation_id, data_authority_id, source_revision\n  )\n  SELECT old.conversation_id, state.data_authority_id, revision.data_revision\n    FROM character_conversation_search_state AS state,\n         character_conversation_search_revision AS revision\n   WHERE state.singleton_id = 1 AND state.activated = 1\n  ON CONFLICT(conversation_id) DO UPDATE SET\n    data_authority_id = excluded.data_authority_id,\n    source_revision = excluded.source_revision,\n    enqueued_at = CURRENT_TIMESTAMP;\nEND",
            "CREATE TRIGGER character_conversation_search_messages_ai\nAFTER INSERT ON messages BEGIN\n  UPDATE character_conversation_search_revision\n     SET data_revision = data_revision + 1, updated_at = CURRENT_TIMESTAMP\n   WHERE singleton_id = 1;\n  INSERT INTO character_conversation_search_dirty(\n    conversation_id, data_authority_id, source_revision\n  )\n  SELECT new.conversation_id, state.data_authority_id, revision.data_revision\n    FROM character_conversation_search_state AS state,\n         character_conversation_search_revision AS revision\n   WHERE state.singleton_id = 1 AND state.activated = 1\n  ON CONFLICT(conversation_id) DO UPDATE SET\n    data_authority_id = excluded.data_authority_id,\n    source_revision = excluded.source_revision,\n    enqueued_at = CURRENT_TIMESTAMP;\nEND",
            "CREATE TRIGGER character_conversation_search_messages_au\nAFTER UPDATE ON messages BEGIN\n  UPDATE character_conversation_search_revision\n     SET data_revision = data_revision + 1, updated_at = CURRENT_TIMESTAMP\n   WHERE singleton_id = 1;\n  INSERT INTO character_conversation_search_dirty(\n    conversation_id, data_authority_id, source_revision\n  )\n  SELECT new.conversation_id, state.data_authority_id, revision.data_revision\n    FROM character_conversation_search_state AS state,\n         character_conversation_search_revision AS revision\n   WHERE state.singleton_id = 1 AND state.activated = 1\n  ON CONFLICT(conversation_id) DO UPDATE SET\n    data_authority_id = excluded.data_authority_id,\n    source_revision = excluded.source_revision,\n    enqueued_at = CURRENT_TIMESTAMP;\nEND",
            "CREATE TRIGGER character_conversation_search_revision_no_delete\nBEFORE DELETE ON character_conversation_search_revision\nBEGIN\n  SELECT RAISE(ABORT, 'character conversation search revision is required');\nEND",
            "CREATE TRIGGER chat_dictionaries_ad\nAFTER DELETE ON chat_dictionaries BEGIN\n  DELETE FROM chat_dictionaries_fts WHERE rowid = OLD.id;\nEND",
            "CREATE TRIGGER chat_dictionaries_ai\nAFTER INSERT ON chat_dictionaries BEGIN\n  INSERT INTO chat_dictionaries_fts(rowid, name, description, content)\n  VALUES(NEW.id, NEW.name, NEW.description, NEW.content);\nEND",
            "CREATE TRIGGER chat_dictionaries_au\nAFTER UPDATE ON chat_dictionaries BEGIN\n  INSERT INTO chat_dictionaries_fts(chat_dictionaries_fts, rowid, name, description, content)\n  SELECT 'delete', OLD.id, OLD.name, OLD.description, OLD.content\n  WHERE OLD.deleted = 0;\n\n  INSERT INTO chat_dictionaries_fts(rowid, name, description, content)\n  SELECT NEW.id, NEW.name, NEW.description, NEW.content\n  WHERE NEW.deleted = 0;\nEND",
            "CREATE TRIGGER chat_dictionaries_sync_create\nAFTER INSERT ON chat_dictionaries BEGIN\n  INSERT INTO sync_log(entity, entity_id, operation, timestamp, client_id, version, payload)\n  VALUES('chat_dictionaries', CAST(NEW.id AS TEXT), 'create', NEW.last_modified, NEW.client_id, NEW.version,\n         json_object('id', NEW.id, 'name', NEW.name, 'description', NEW.description,\n                     'file_path', NEW.file_path, 'strategy', NEW.strategy, 'max_tokens', NEW.max_tokens,\n                     'enabled', NEW.enabled, 'created_at', NEW.created_at, 'last_modified', NEW.last_modified,\n                     'deleted', NEW.deleted, 'client_id', NEW.client_id, 'version', NEW.version));\nEND",
            "CREATE TRIGGER chat_dictionaries_sync_delete\nAFTER UPDATE ON chat_dictionaries\nWHEN OLD.deleted = 0 AND NEW.deleted = 1\nBEGIN\n  INSERT INTO sync_log(entity, entity_id, operation, timestamp, client_id, version, payload)\n  VALUES('chat_dictionaries', CAST(NEW.id AS TEXT), 'delete', NEW.last_modified, NEW.client_id, NEW.version,\n         json_object('id', NEW.id, 'deleted', NEW.deleted, 'last_modified', NEW.last_modified,\n                     'version', NEW.version, 'client_id', NEW.client_id));\nEND",
            "CREATE TRIGGER chat_dictionaries_sync_undelete\nAFTER UPDATE ON chat_dictionaries\nWHEN OLD.deleted = 1 AND NEW.deleted = 0\nBEGIN\n  INSERT INTO sync_log(entity, entity_id, operation, timestamp, client_id, version, payload)\n  VALUES('chat_dictionaries', CAST(NEW.id AS TEXT), 'update', NEW.last_modified, NEW.client_id, NEW.version,\n         json_object('id', NEW.id, 'name', NEW.name, 'description', NEW.description,\n                     'file_path', NEW.file_path, 'strategy', NEW.strategy, 'max_tokens', NEW.max_tokens,\n                     'enabled', NEW.enabled, 'created_at', NEW.created_at, 'last_modified', NEW.last_modified,\n                     'deleted', NEW.deleted, 'client_id', NEW.client_id, 'version', NEW.version));\nEND",
            "CREATE TRIGGER chat_dictionaries_sync_update\nAFTER UPDATE ON chat_dictionaries\nWHEN OLD.deleted = NEW.deleted AND (\n     OLD.name IS NOT NEW.name OR\n     OLD.description IS NOT NEW.description OR\n     OLD.file_path IS NOT NEW.file_path OR\n     OLD.content IS NOT NEW.content OR\n     OLD.entries_json IS NOT NEW.entries_json OR\n     OLD.strategy IS NOT NEW.strategy OR\n     OLD.max_tokens IS NOT NEW.max_tokens OR\n     OLD.enabled IS NOT NEW.enabled OR\n     OLD.last_modified IS NOT NEW.last_modified OR\n     OLD.version IS NOT NEW.version)\nBEGIN\n  INSERT INTO sync_log(entity, entity_id, operation, timestamp, client_id, version, payload)\n  VALUES('chat_dictionaries', CAST(NEW.id AS TEXT), 'update', NEW.last_modified, NEW.client_id, NEW.version,\n         json_object('id', NEW.id, 'name', NEW.name, 'description', NEW.description,\n                     'file_path', NEW.file_path, 'strategy', NEW.strategy, 'max_tokens', NEW.max_tokens,\n                     'enabled', NEW.enabled, 'created_at', NEW.created_at, 'last_modified', NEW.last_modified,\n                     'deleted', NEW.deleted, 'client_id', NEW.client_id, 'version', NEW.version));\nEND",
            "CREATE TRIGGER chat_dictionaries_update_timestamp\nAFTER UPDATE ON chat_dictionaries\nBEGIN\n  UPDATE chat_dictionaries SET last_modified = CURRENT_TIMESTAMP WHERE id = NEW.id;\nEND",
            "CREATE TRIGGER console_trace_artifacts_no_delete\nBEFORE DELETE ON console_trace_artifacts\nWHEN console_trace_gc_delete_authorized('console_trace_artifacts') <> 1\nBEGIN SELECT RAISE(ABORT, 'trace GC deletion authorization required'); END",
            "CREATE TRIGGER console_trace_artifacts_no_update\nBEFORE UPDATE ON console_trace_artifacts BEGIN\n  SELECT RAISE(ABORT, 'console_trace_artifacts is append-only');\nEND",
            "CREATE TRIGGER console_trace_call_boundary_source_guard\nBEFORE INSERT ON console_trace_events\nWHEN NEW.event_type = 'call_boundary' AND NEW.semantic_revision_id IS NOT NULL\n AND NOT EXISTS (\n   SELECT 1 FROM console_trace_calls AS call\n   JOIN console_trace_owners AS owner ON owner.owner_id = call.owner_id\n   JOIN console_trace_semantic_revisions AS revision\n     ON revision.revision_id = NEW.semantic_revision_id\n   WHERE call.call_id = NEW.call_id AND call.segment_id = NEW.segment_id\n     AND revision.source_message_id = call.turn_id\n     AND revision.source_conversation_id = owner.conversation_id\n )\nBEGIN\n  SELECT RAISE(ABORT, 'trace call boundary source does not own its turn');\nEND",
            "CREATE TRIGGER console_trace_calls_binding_guard\nBEFORE UPDATE ON console_trace_calls\nWHEN NEW.surface_node_id IS NOT NULL AND (\n  OLD.surface_node_id IS NOT NEW.surface_node_id OR\n  OLD.request_header_id IS NOT NEW.request_header_id OR\n  OLD.provider_name IS NOT NEW.provider_name OR\n  OLD.model_name IS NOT NEW.model_name OR\n  OLD.route_identity IS NOT NEW.route_identity\n) AND NOT EXISTS (\n  WITH RECURSIVE\n  inherited_chain(node_id, predecessor_node_id) AS (\n    SELECT node.node_id, node.predecessor_node_id\n      FROM console_trace_segments AS segment\n      JOIN console_trace_surface_nodes AS node\n        ON node.node_id = segment.inherited_surface_head_id\n     WHERE segment.segment_id = NEW.segment_id\n    UNION ALL\n    SELECT node.node_id, node.predecessor_node_id\n      FROM console_trace_surface_nodes AS node\n      JOIN inherited_chain AS successor\n        ON successor.predecessor_node_id = node.node_id\n  ),\n  call_surface_chain(node_id, predecessor_node_id) AS (\n    SELECT node.node_id, node.predecessor_node_id\n      FROM console_trace_surface_nodes AS node\n     WHERE node.node_id = NEW.surface_node_id\n    UNION ALL\n    SELECT node.node_id, node.predecessor_node_id\n      FROM console_trace_surface_nodes AS node\n      JOIN call_surface_chain AS successor\n        ON successor.predecessor_node_id = node.node_id\n  )\n  SELECT 1\n    FROM console_trace_segments AS segment\n    JOIN console_trace_surface_nodes AS surface\n      ON surface.node_id = NEW.surface_node_id\n    JOIN console_trace_request_headers AS header\n      ON header.header_id = NEW.request_header_id\n   WHERE segment.segment_id = NEW.segment_id\n     AND header.provider_name = NEW.provider_name\n     AND header.model_name = NEW.model_name\n     AND header.route_identity = NEW.route_identity\n     AND (\n       (segment.parent_segment_id IS NULL AND\n        surface.segment_id = NEW.segment_id) OR\n       (segment.parent_segment_id IS NOT NULL AND (\n         (surface.segment_id = NEW.segment_id AND EXISTS (\n           SELECT 1 FROM call_surface_chain\n            WHERE node_id = segment.inherited_surface_head_id\n         )) OR\n         EXISTS (\n           SELECT 1 FROM inherited_chain\n            WHERE node_id = surface.node_id\n         )\n       ))\n     )\n)\nBEGIN\n  SELECT RAISE(\n    ABORT,\n    'call binding must match reachable surface and immutable request header'\n  );\nEND",
            "CREATE TRIGGER console_trace_calls_immutable_guard\nBEFORE UPDATE ON console_trace_calls\nWHEN\n  OLD.call_id IS NOT NEW.call_id OR\n  OLD.owner_id IS NOT NEW.owner_id OR\n  OLD.segment_id IS NOT NEW.segment_id OR\n  OLD.turn_id IS NOT NEW.turn_id OR\n  OLD.run_id IS NOT NEW.run_id OR\n  OLD.call_sequence IS NOT NEW.call_sequence OR\n  OLD.idempotency_key IS NOT NEW.idempotency_key OR\n  OLD.policy_id IS NOT NEW.policy_id OR\n  OLD.created_at IS NOT NEW.created_at\nBEGIN\n  SELECT RAISE(ABORT, 'provider call ownership and identity are immutable');\nEND",
            "CREATE TRIGGER console_trace_calls_insert_reserved\nBEFORE INSERT ON console_trace_calls\nWHEN NOT (\n  (\n    NEW.reservation_provenance = 'crash_durable_reserved' AND\n    NEW.import_reason_code IS NULL AND\n    NEW.state = 'reserved' AND\n    NEW.surface_node_id IS NULL AND NEW.request_header_id IS NULL AND\n    NEW.provider_name IS NULL AND NEW.model_name IS NULL AND\n    NEW.route_identity IS NULL AND NEW.dispatch_started_at IS NULL AND\n    NEW.response_started_at IS NULL AND NEW.settled_at IS NULL AND\n    NEW.provider_inactive_at IS NULL AND NEW.outcome IS NULL AND\n    NEW.usage_json IS NULL AND NEW.integrity_state = 'pending' AND\n    NEW.omission_reason_code IS NULL\n  ) OR (\n    NEW.reservation_provenance = 'post_dispatch_promoted' AND\n    NEW.import_reason_code = 'provisional_voice_promoted' AND\n    NEW.state IN ('complete', 'stopped', 'error', 'interrupted') AND\n    NEW.surface_node_id IS NOT NULL AND NEW.request_header_id IS NOT NULL AND\n    NEW.provider_name IS NOT NULL AND NEW.model_name IS NOT NULL AND\n    NEW.route_identity IS NOT NULL AND NEW.dispatch_started_at IS NOT NULL AND\n    NEW.settled_at IS NOT NULL AND NEW.provider_inactive_at IS NULL AND\n    NEW.outcome = NEW.state AND\n    NEW.integrity_state = 'complete' AND NEW.omission_reason_code IS NULL AND\n    console_voice_trace_import_authorized(NEW.call_id) = 1\n  )\n)\nBEGIN\n  SELECT RAISE(\n    ABORT,\n    'provider call reservation provenance or terminal import authorization is invalid'\n  );\nEND",
            "CREATE TRIGGER console_trace_calls_lifecycle_guard\nBEFORE UPDATE ON console_trace_calls\nWHEN NEW.state IS NOT OLD.state AND NOT (\n  (OLD.state = 'reserved' AND NEW.state IN ('not_dispatched', 'dispatch_started')) OR\n  (OLD.state = 'dispatch_started' AND (\n    NEW.state IN ('response_started', 'dispatch_unknown', 'abandoned') OR\n    (NEW.state = 'error' AND NEW.response_started_at IS NULL)\n  )) OR\n  (OLD.state = 'response_started' AND NEW.state IN (\n    'complete', 'stopped', 'error', 'interrupted'\n  ))\n)\nBEGIN\n  SELECT RAISE(ABORT, 'invalid provider call lifecycle transition');\nEND",
            "CREATE TRIGGER console_trace_calls_no_delete\nBEFORE DELETE ON console_trace_calls\nWHEN console_trace_gc_delete_authorized('console_trace_calls') <> 1\nBEGIN SELECT RAISE(ABORT, 'trace GC deletion authorization required'); END",
            "CREATE TRIGGER console_trace_calls_open_root_epoch\nAFTER UPDATE OF state ON console_trace_calls\nWHEN (\n  OLD.state IN ('reserved', 'dispatch_started', 'response_started')\n) <> (\n  NEW.state IN ('reserved', 'dispatch_started', 'response_started')\n)\nBEGIN\n  UPDATE console_trace_graph_epoch\n     SET epoch = epoch + 1, updated_at = CURRENT_TIMESTAMP\n   WHERE singleton_id = 1;\nEND",
            "CREATE TRIGGER console_trace_calls_owner_lineage\nBEFORE INSERT ON console_trace_calls\nWHEN NOT EXISTS (\n  WITH RECURSIVE segment_ancestry(segment_id, depth) AS (\n    SELECT NEW.segment_id, 0\n    UNION ALL\n    SELECT segment.parent_segment_id, child.depth + 1\n      FROM console_trace_segments AS segment\n      JOIN segment_ancestry AS child\n        ON child.segment_id = segment.segment_id\n     WHERE segment.parent_segment_id IS NOT NULL\n  ),\n  effective_owner AS (\n    SELECT owner.owner_id, owner.attached\n      FROM segment_ancestry AS owned\n      JOIN console_trace_owners AS owner\n        ON owner.root_segment_id = owned.segment_id\n     ORDER BY owned.depth\n     LIMIT 1\n  )\n  SELECT 1\n    FROM effective_owner AS owner\n   WHERE owner.owner_id = NEW.owner_id\n     AND owner.attached = 1\n)\nBEGIN\n  SELECT RAISE(ABORT, 'provider call must use the active effective owner');\nEND",
            "CREATE TRIGGER console_trace_calls_provenance_update_guard\nBEFORE UPDATE ON console_trace_calls\nWHEN\n  OLD.reservation_provenance IS NOT NEW.reservation_provenance OR\n  OLD.import_reason_code IS NOT NEW.import_reason_code\nBEGIN\n  SELECT RAISE(ABORT, 'provider call provenance is immutable');\nEND",
            "CREATE TRIGGER console_trace_calls_set_once_guard\nBEFORE UPDATE ON console_trace_calls\nWHEN\n  (OLD.surface_node_id IS NOT NULL AND OLD.surface_node_id IS NOT NEW.surface_node_id) OR\n  (OLD.request_header_id IS NOT NULL AND OLD.request_header_id IS NOT NEW.request_header_id) OR\n  (OLD.provider_name IS NOT NULL AND OLD.provider_name IS NOT NEW.provider_name) OR\n  (OLD.model_name IS NOT NULL AND OLD.model_name IS NOT NEW.model_name) OR\n  (OLD.route_identity IS NOT NULL AND OLD.route_identity IS NOT NEW.route_identity) OR\n  (OLD.dispatch_started_at IS NOT NULL AND OLD.dispatch_started_at IS NOT NEW.dispatch_started_at) OR\n  (OLD.response_started_at IS NOT NULL AND OLD.response_started_at IS NOT NEW.response_started_at) OR\n  (OLD.settled_at IS NOT NULL AND OLD.settled_at IS NOT NEW.settled_at) OR\n  (OLD.provider_inactive_at IS NOT NULL AND OLD.provider_inactive_at IS NOT NEW.provider_inactive_at) OR\n  (OLD.outcome IS NOT NULL AND OLD.outcome IS NOT NEW.outcome) OR\n  (OLD.usage_json IS NOT NULL AND OLD.usage_json IS NOT NEW.usage_json) OR\n  (OLD.omission_reason_code IS NOT NULL AND\n   OLD.omission_reason_code IS NOT NEW.omission_reason_code) OR\n  (OLD.integrity_state IS NOT NEW.integrity_state AND NOT (\n    OLD.integrity_state = 'pending' AND\n    NEW.integrity_state IN ('complete', 'incomplete')\n  ))\nBEGIN\n  SELECT RAISE(ABORT, 'provider call settlement fields are set-once');\nEND",
            "CREATE TRIGGER console_trace_calls_terminal_guard\nBEFORE UPDATE ON console_trace_calls\nWHEN OLD.state IN (\n  'not_dispatched', 'dispatch_unknown', 'complete', 'stopped', 'error',\n  'interrupted', 'abandoned'\n) AND (\n  OLD.state IS NOT NEW.state OR\n  OLD.surface_node_id IS NOT NEW.surface_node_id OR\n  OLD.request_header_id IS NOT NEW.request_header_id OR\n  OLD.provider_name IS NOT NEW.provider_name OR\n  OLD.model_name IS NOT NEW.model_name OR\n  OLD.route_identity IS NOT NEW.route_identity OR\n  OLD.dispatch_started_at IS NOT NEW.dispatch_started_at OR\n  OLD.response_started_at IS NOT NEW.response_started_at OR\n  OLD.settled_at IS NOT NEW.settled_at OR\n  OLD.provider_inactive_at IS NOT NEW.provider_inactive_at OR\n  OLD.outcome IS NOT NEW.outcome OR\n  OLD.usage_json IS NOT NEW.usage_json OR\n  OLD.integrity_state IS NOT NEW.integrity_state OR\n  OLD.omission_reason_code IS NOT NEW.omission_reason_code\n)\nBEGIN\n  SELECT RAISE(ABORT, 'terminal provider call settlement is immutable');\nEND",
            "CREATE TRIGGER console_trace_compaction_state_immutable_key\nBEFORE UPDATE ON console_trace_compaction_state\nWHEN OLD.singleton_id IS NOT NEW.singleton_id\nBEGIN\n  SELECT RAISE(ABORT, 'trace compaction singleton identity is immutable');\nEND",
            "CREATE TRIGGER console_trace_compaction_state_no_delete\nBEFORE DELETE ON console_trace_compaction_state BEGIN\n  SELECT RAISE(ABORT, 'console_trace_compaction_state deletion prohibited');\nEND",
            "CREATE TRIGGER console_trace_conversations_detach_owner\nBEFORE DELETE ON conversations\nBEGIN\n  UPDATE console_trace_owners\n     SET conversation_id = NULL,\n         attached = 0,\n         detached_at = CURRENT_TIMESTAMP\n   WHERE conversation_id = OLD.id\n     AND attached = 1;\n  UPDATE console_trace_graph_epoch\n     SET epoch = epoch + 1\n   WHERE singleton_id = 1\n     AND changes() > 0;\nEND",
            "CREATE TRIGGER console_trace_events_append_order\nBEFORE INSERT ON console_trace_events\nWHEN EXISTS (\n  SELECT 1\n    FROM console_trace_events AS existing\n   WHERE existing.segment_id = NEW.segment_id\n     AND existing.sequence >= NEW.sequence\n)\nBEGIN\n  SELECT RAISE(\n    ABORT,\n    'trace event sequence must preserve per-segment append order'\n  );\nEND",
            "CREATE TRIGGER console_trace_events_lineage_guard\nBEFORE INSERT ON console_trace_events\nWHEN\n  (NEW.surface_node_id IS NOT NULL AND NOT EXISTS (\n    SELECT 1\n      FROM console_trace_surface_nodes AS surface\n     WHERE surface.node_id = NEW.surface_node_id\n       AND surface.segment_id = NEW.segment_id\n  )) OR\n  (NEW.surface_replacement_id IS NOT NULL AND NOT EXISTS (\n    SELECT 1\n      FROM console_trace_surface_replacements AS replacement\n     WHERE replacement.replacement_id = NEW.surface_replacement_id\n       AND replacement.segment_id = NEW.segment_id\n  )) OR\n  (NEW.call_id IS NOT NULL AND NOT EXISTS (\n    SELECT 1\n      FROM console_trace_calls AS call\n     WHERE call.call_id = NEW.call_id\n       AND call.segment_id = NEW.segment_id\n  )) OR\n  (NEW.request_header_id IS NOT NULL AND NOT EXISTS (\n    SELECT 1\n      FROM console_trace_calls AS call\n     WHERE call.call_id = NEW.call_id\n       AND call.segment_id = NEW.segment_id\n       AND call.request_header_id = NEW.request_header_id\n  ))\nBEGIN\n  SELECT RAISE(ABORT, 'trace event ownership lineage is inconsistent');\nEND",
            "CREATE TRIGGER console_trace_events_no_delete\nBEFORE DELETE ON console_trace_events\nWHEN console_trace_gc_delete_authorized('console_trace_events') <> 1\nBEGIN SELECT RAISE(ABORT, 'trace GC deletion authorization required'); END",
            "CREATE TRIGGER console_trace_events_no_update\nBEFORE UPDATE ON console_trace_events BEGIN\n  SELECT RAISE(ABORT, 'console_trace_events is append-only');\nEND",
            "CREATE TRIGGER console_trace_events_owner_guard\nBEFORE INSERT ON console_trace_events\nWHEN NOT EXISTS (\n  WITH RECURSIVE segment_ancestry(segment_id, depth) AS (\n    SELECT NEW.segment_id, 0\n    UNION ALL\n    SELECT segment.parent_segment_id, child.depth + 1\n      FROM console_trace_segments AS segment\n      JOIN segment_ancestry AS child\n        ON child.segment_id = segment.segment_id\n     WHERE segment.parent_segment_id IS NOT NULL\n  ),\n  effective_owner AS (\n    SELECT owner.conversation_id, owner.attached\n      FROM segment_ancestry AS owned\n      JOIN console_trace_owners AS owner\n        ON owner.root_segment_id = owned.segment_id\n     ORDER BY owned.depth\n     LIMIT 1\n  )\n  SELECT 1\n    FROM effective_owner AS owner\n   WHERE owner.attached = 1\n     AND (\n       NEW.semantic_revision_id IS NULL OR EXISTS (\n         SELECT 1\n           FROM console_trace_semantic_revisions AS revision\n          WHERE revision.revision_id = NEW.semantic_revision_id\n            AND revision.source_conversation_id = owner.conversation_id\n       )\n     )\n)\nBEGIN\n  SELECT RAISE(\n    ABORT,\n    'trace event requires one active effective owner and matching revision domain'\n  );\nEND",
            "CREATE TRIGGER console_trace_events_shape_guard\nBEFORE INSERT ON console_trace_events\nWHEN NOT (\n  (NEW.event_type = 'call_boundary' AND\n   NEW.turn_id IS NULL AND NEW.call_id IS NOT NULL AND\n   NEW.surface_node_id IS NULL AND NEW.surface_replacement_id IS NULL AND\n   NEW.request_header_id IS NULL AND NEW.artifact_id IS NULL AND\n   NEW.omission_reason_code IS NULL) OR\n  (NEW.event_type = 'turn_boundary' AND\n   NEW.turn_id IS NOT NULL AND\n   NEW.call_id IS NULL AND NEW.surface_node_id IS NULL AND\n   NEW.surface_replacement_id IS NULL AND NEW.request_header_id IS NULL AND\n   NEW.semantic_revision_id IS NULL AND NEW.artifact_id IS NULL AND\n   NEW.omission_reason_code IS NULL) OR\n  (NEW.event_type IN ('call_outcome', 'usage') AND\n   NEW.turn_id IS NULL AND NEW.call_id IS NOT NULL AND\n   NEW.surface_node_id IS NULL AND NEW.surface_replacement_id IS NULL AND\n   NEW.request_header_id IS NULL AND NEW.semantic_revision_id IS NULL AND\n   NEW.artifact_id IS NULL AND NEW.omission_reason_code IS NULL) OR\n  (NEW.event_type = 'surface_append' AND\n   NEW.turn_id IS NULL AND NEW.call_id IS NULL AND\n   NEW.surface_node_id IS NOT NULL AND NEW.surface_replacement_id IS NULL AND\n   NEW.request_header_id IS NULL AND NEW.semantic_revision_id IS NULL AND\n   NEW.artifact_id IS NULL AND NEW.omission_reason_code IS NULL) OR\n  (NEW.event_type = 'surface_replace' AND\n   NEW.turn_id IS NULL AND NEW.call_id IS NULL AND\n   NEW.surface_node_id IS NULL AND NEW.surface_replacement_id IS NOT NULL AND\n   NEW.request_header_id IS NULL AND NEW.semantic_revision_id IS NULL AND\n   NEW.artifact_id IS NULL AND NEW.omission_reason_code IS NULL) OR\n  (NEW.event_type IN ('tool_call', 'tool_result') AND\n   NEW.turn_id IS NULL AND NEW.call_id IS NOT NULL AND\n   NEW.surface_node_id IS NULL AND NEW.surface_replacement_id IS NULL AND\n   NEW.request_header_id IS NULL AND\n   ((NEW.semantic_revision_id IS NOT NULL) +\n    (NEW.artifact_id IS NOT NULL) +\n    (NEW.omission_reason_code IS NOT NULL)) = 1) OR\n  (NEW.event_type IN (\n     'request_header_selection', 'provider_route_selection'\n   ) AND\n   NEW.turn_id IS NULL AND NEW.call_id IS NOT NULL AND\n   NEW.surface_node_id IS NULL AND NEW.surface_replacement_id IS NULL AND\n   NEW.request_header_id IS NOT NULL AND NEW.semantic_revision_id IS NULL AND\n   NEW.artifact_id IS NULL AND NEW.omission_reason_code IS NULL) OR\n  (NEW.event_type = 'response_selection' AND\n   NEW.turn_id IS NULL AND NEW.call_id IS NOT NULL AND\n   NEW.surface_node_id IS NULL AND NEW.surface_replacement_id IS NULL AND\n   NEW.request_header_id IS NULL AND NEW.omission_reason_code IS NULL AND\n   ((NEW.semantic_revision_id IS NOT NULL) +\n    (NEW.artifact_id IS NOT NULL)) = 1) OR\n  (NEW.event_type = 'gap' AND\n   NEW.turn_id IS NULL AND NEW.call_id IS NULL AND\n   NEW.surface_node_id IS NULL AND NEW.surface_replacement_id IS NULL AND\n   NEW.request_header_id IS NULL AND NEW.semantic_revision_id IS NULL AND\n   NEW.artifact_id IS NULL AND NEW.omission_reason_code IS NOT NULL)\n)\nBEGIN\n  SELECT RAISE(ABORT, 'invalid trace event reference shape');\nEND",
            "CREATE TRIGGER console_trace_graph_epoch_monotonic\nBEFORE UPDATE ON console_trace_graph_epoch\nWHEN OLD.singleton_id IS NOT NEW.singleton_id OR NEW.epoch <> OLD.epoch + 1\nBEGIN\n  SELECT RAISE(ABORT, 'trace graph epoch must advance by exactly one');\nEND",
            "CREATE TRIGGER console_trace_graph_epoch_no_delete\nBEFORE DELETE ON console_trace_graph_epoch BEGIN\n  SELECT RAISE(ABORT, 'console_trace_graph_epoch deletion prohibited');\nEND",
            "CREATE TRIGGER console_trace_header_components_no_delete\nBEFORE DELETE ON console_trace_header_components\nWHEN console_trace_gc_delete_authorized('console_trace_header_components') <> 1\nBEGIN SELECT RAISE(ABORT, 'trace GC deletion authorization required'); END",
            "CREATE TRIGGER console_trace_header_components_no_update\nBEFORE UPDATE ON console_trace_header_components BEGIN\n  SELECT RAISE(ABORT, 'console_trace_header_components is append-only');\nEND",
            "CREATE TRIGGER console_trace_maintenance_state_immutable_key\nBEFORE UPDATE ON console_trace_maintenance_state\nWHEN OLD.singleton_id IS NOT NEW.singleton_id\nBEGIN\n  SELECT RAISE(ABORT, 'trace maintenance singleton identity is immutable');\nEND",
            "CREATE TRIGGER console_trace_maintenance_state_no_delete\nBEFORE DELETE ON console_trace_maintenance_state BEGIN\n  SELECT RAISE(ABORT, 'console_trace_maintenance_state deletion prohibited');\nEND",
            "CREATE TRIGGER console_trace_migration_root_epoch\nAFTER UPDATE OF status ON console_trace_migration_state\nWHEN (OLD.status <> 'logical_complete') <> (NEW.status <> 'logical_complete')\nBEGIN\n  UPDATE console_trace_graph_epoch\n     SET epoch = epoch + 1, updated_at = CURRENT_TIMESTAMP\n   WHERE singleton_id = 1;\nEND",
            "CREATE TRIGGER console_trace_migration_state_immutable_key\nBEFORE UPDATE ON console_trace_migration_state\nWHEN OLD.migration_name IS NOT NEW.migration_name\nBEGIN\n  SELECT RAISE(ABORT, 'trace migration identity is immutable');\nEND",
            "CREATE TRIGGER console_trace_migration_state_no_delete\nBEFORE DELETE ON console_trace_migration_state BEGIN\n  SELECT RAISE(ABORT, 'console_trace_migration_state deletion prohibited');\nEND",
            "CREATE TRIGGER console_trace_owners_active_prefix_guard\nBEFORE INSERT ON console_trace_owners\nWHEN EXISTS (\n  WITH RECURSIVE segment_ancestry(segment_id, depth) AS (\n    SELECT root.parent_segment_id, 0\n      FROM console_trace_segments AS root\n     WHERE root.segment_id = NEW.root_segment_id\n       AND root.parent_segment_id IS NOT NULL\n    UNION ALL\n    SELECT segment.parent_segment_id, child.depth + 1\n      FROM console_trace_segments AS segment\n      JOIN segment_ancestry AS child\n        ON child.segment_id = segment.segment_id\n     WHERE segment.parent_segment_id IS NOT NULL\n  ),\n  effective_owner AS (\n    SELECT owner.attached\n      FROM segment_ancestry AS owned\n      JOIN console_trace_owners AS owner\n        ON owner.root_segment_id = owned.segment_id\n     ORDER BY owned.depth\n     LIMIT 1\n  )\n  SELECT 1 FROM effective_owner WHERE attached = 0\n)\nBEGIN\n  SELECT RAISE(ABORT, 'trace owner cannot revive a detached owner prefix');\nEND",
            "CREATE TRIGGER console_trace_owners_detach_only\nBEFORE UPDATE ON console_trace_owners\nWHEN\n  OLD.owner_id IS NOT NEW.owner_id OR\n  OLD.root_segment_id IS NOT NEW.root_segment_id OR\n  OLD.created_at IS NOT NEW.created_at OR\n  NOT (\n    OLD.attached = 1 AND NEW.attached = 0 AND\n    OLD.conversation_id IS NOT NULL AND NEW.conversation_id IS NULL AND\n    OLD.detached_at IS NULL AND NEW.detached_at IS NOT NULL\n  )\nBEGIN\n  SELECT RAISE(ABORT, 'trace owner updates are limited to one-way detach');\nEND",
            "CREATE TRIGGER console_trace_owners_empty_root_guard\nBEFORE INSERT ON console_trace_owners\nWHEN\n  EXISTS (\n    SELECT 1 FROM console_trace_surface_nodes\n     WHERE segment_id = NEW.root_segment_id\n  ) OR\n  EXISTS (\n    SELECT 1 FROM console_trace_surface_replacements\n     WHERE segment_id = NEW.root_segment_id\n  ) OR\n  EXISTS (\n    SELECT 1 FROM console_trace_calls\n     WHERE segment_id = NEW.root_segment_id\n  ) OR\n  EXISTS (\n    SELECT 1 FROM console_trace_events\n     WHERE segment_id = NEW.root_segment_id\n  ) OR\n  EXISTS (\n    SELECT 1 FROM console_trace_segments\n     WHERE parent_segment_id = NEW.root_segment_id\n  )\nBEGIN\n  SELECT RAISE(ABORT, 'trace owner must attach to a distinct empty root segment');\nEND",
            "CREATE TRIGGER console_trace_owners_no_delete\nBEFORE DELETE ON console_trace_owners\nWHEN console_trace_gc_delete_authorized('console_trace_owners') <> 1\nBEGIN SELECT RAISE(ABORT, 'trace GC deletion authorization required'); END",
            "CREATE TRIGGER console_trace_policies_no_delete\nBEFORE DELETE ON console_trace_policies\nWHEN console_trace_gc_delete_authorized('console_trace_policies') <> 1\nBEGIN SELECT RAISE(ABORT, 'trace GC deletion authorization required'); END",
            "CREATE TRIGGER console_trace_policies_no_update\nBEFORE UPDATE ON console_trace_policies BEGIN\n  SELECT RAISE(ABORT, 'console_trace_policies is append-only');\nEND",
            "CREATE TRIGGER console_trace_redaction_spans_no_delete\nBEFORE DELETE ON console_trace_redaction_spans\nWHEN console_trace_gc_delete_authorized('console_trace_redaction_spans') <> 1\nBEGIN SELECT RAISE(ABORT, 'trace GC deletion authorization required'); END",
            "CREATE TRIGGER console_trace_redaction_spans_no_update\nBEFORE UPDATE ON console_trace_redaction_spans BEGIN\n  SELECT RAISE(ABORT, 'console_trace_redaction_spans is append-only');\nEND",
            "CREATE TRIGGER console_trace_request_headers_no_delete\nBEFORE DELETE ON console_trace_request_headers\nWHEN console_trace_gc_delete_authorized('console_trace_request_headers') <> 1\nBEGIN SELECT RAISE(ABORT, 'trace GC deletion authorization required'); END",
            "CREATE TRIGGER console_trace_request_headers_no_update\nBEFORE UPDATE ON console_trace_request_headers BEGIN\n  SELECT RAISE(ABORT, 'console_trace_request_headers is append-only');\nEND",
            "CREATE TRIGGER console_trace_response_links_no_delete\nBEFORE DELETE ON console_trace_response_links\nWHEN console_trace_gc_delete_authorized('console_trace_response_links') <> 1\nBEGIN SELECT RAISE(ABORT, 'trace GC deletion authorization required'); END",
            "CREATE TRIGGER console_trace_response_links_no_update\nBEFORE UPDATE ON console_trace_response_links BEGIN\n  SELECT RAISE(ABORT, 'console_trace_response_links is append-only');\nEND",
            "CREATE TRIGGER console_trace_response_links_owner_guard\nBEFORE INSERT ON console_trace_response_links\nWHEN NOT EXISTS (\n  WITH RECURSIVE segment_ancestry(segment_id, depth) AS (\n    SELECT call.segment_id, 0\n      FROM console_trace_calls AS call\n     WHERE call.call_id = NEW.call_id\n    UNION ALL\n    SELECT segment.parent_segment_id, child.depth + 1\n      FROM console_trace_segments AS segment\n      JOIN segment_ancestry AS child\n        ON child.segment_id = segment.segment_id\n     WHERE segment.parent_segment_id IS NOT NULL\n  ),\n  effective_owner AS (\n    SELECT owner.owner_id, owner.conversation_id, owner.attached\n      FROM segment_ancestry AS owned\n      JOIN console_trace_owners AS owner\n        ON owner.root_segment_id = owned.segment_id\n     ORDER BY owned.depth\n     LIMIT 1\n  )\n  SELECT 1\n    FROM console_trace_calls AS call\n    JOIN effective_owner AS owner\n      ON owner.owner_id = call.owner_id\n   WHERE call.call_id = NEW.call_id\n     AND owner.attached = 1\n     AND (\n       NEW.semantic_revision_id IS NULL OR EXISTS (\n         SELECT 1\n           FROM console_trace_semantic_revisions AS revision\n          WHERE revision.revision_id = NEW.semantic_revision_id\n            AND revision.source_conversation_id = owner.conversation_id\n       )\n     )\n)\nBEGIN\n  SELECT RAISE(\n    ABORT,\n    'response link requires one active effective owner and matching revision domain'\n  );\nEND",
            "CREATE TRIGGER console_trace_retention_roots_delete_epoch\nAFTER DELETE ON console_trace_retention_roots\nWHEN julianday(OLD.retain_until) > julianday('now')\nBEGIN\n  UPDATE console_trace_graph_epoch\n     SET epoch = epoch + 1, updated_at = CURRENT_TIMESTAMP\n   WHERE singleton_id = 1;\nEND",
            "CREATE TRIGGER console_trace_retention_roots_insert_epoch\nAFTER INSERT ON console_trace_retention_roots\nBEGIN\n  UPDATE console_trace_graph_epoch\n     SET epoch = epoch + 1, updated_at = CURRENT_TIMESTAMP\n   WHERE singleton_id = 1;\nEND",
            "CREATE TRIGGER console_trace_retention_roots_no_delete\nBEFORE DELETE ON console_trace_retention_roots\nWHEN console_trace_gc_delete_authorized('console_trace_retention_roots') <> 1\nBEGIN SELECT RAISE(ABORT, 'trace GC deletion authorization required'); END",
            "CREATE TRIGGER console_trace_retention_roots_no_update\nBEFORE UPDATE ON console_trace_retention_roots\nBEGIN SELECT RAISE(ABORT, 'console_trace_retention_roots is immutable'); END",
            "CREATE TRIGGER console_trace_revision_bindings_no_delete\nBEFORE DELETE ON console_trace_revision_bindings\nWHEN console_trace_gc_delete_authorized('console_trace_revision_bindings') <> 1\nBEGIN SELECT RAISE(ABORT, 'trace GC deletion authorization required'); END",
            "CREATE TRIGGER console_trace_revision_bindings_no_update\nBEFORE UPDATE ON console_trace_revision_bindings BEGIN\n  SELECT RAISE(ABORT, 'console_trace_revision_bindings is append-only');\nEND",
            "CREATE TRIGGER console_trace_segments_inherited_surface\nBEFORE INSERT ON console_trace_segments\nWHEN NEW.parent_segment_id IS NOT NULL AND NOT EXISTS (\n  WITH RECURSIVE\n  parent_inherited_chain(node_id, predecessor_node_id) AS (\n    SELECT node.node_id, node.predecessor_node_id\n      FROM console_trace_segments AS parent\n      JOIN console_trace_surface_nodes AS node\n        ON node.node_id = parent.inherited_surface_head_id\n     WHERE parent.segment_id = NEW.parent_segment_id\n    UNION ALL\n    SELECT node.node_id, node.predecessor_node_id\n      FROM console_trace_surface_nodes AS node\n      JOIN parent_inherited_chain AS successor\n        ON successor.predecessor_node_id = node.node_id\n  ),\n  last_surface_event(head_id) AS (\n    SELECT CASE event.event_type\n             WHEN 'surface_append' THEN event.surface_node_id\n             ELSE replacement.replacement_node_id\n           END\n      FROM console_trace_events AS event\n      LEFT JOIN console_trace_surface_replacements AS replacement\n        ON replacement.replacement_id = event.surface_replacement_id\n     WHERE event.segment_id = NEW.parent_segment_id\n       AND event.sequence <= NEW.inherited_through_sequence\n       AND event.event_type IN ('surface_append', 'surface_replace')\n     ORDER BY event.sequence DESC\n     LIMIT 1\n  ),\n  expected_surface(head_id) AS (\n    SELECT head_id FROM last_surface_event\n    UNION ALL\n    SELECT parent.inherited_surface_head_id\n      FROM console_trace_segments AS parent\n     WHERE parent.segment_id = NEW.parent_segment_id\n       AND NOT EXISTS (SELECT 1 FROM last_surface_event)\n  )\n  SELECT 1\n    FROM console_trace_segments AS parent\n    JOIN expected_surface AS expected\n      ON expected.head_id = NEW.inherited_surface_head_id\n    JOIN console_trace_surface_nodes AS head\n      ON head.node_id = expected.head_id\n   WHERE parent.segment_id = NEW.parent_segment_id\n     AND (\n       head.segment_id = parent.segment_id OR\n       EXISTS (\n         SELECT 1 FROM parent_inherited_chain\n          WHERE node_id = head.node_id\n       )\n     )\n)\nBEGIN\n  SELECT RAISE(\n    ABORT,\n    'inherited surface head must match the parent surface at the event boundary'\n  );\nEND",
            "CREATE TRIGGER console_trace_segments_no_delete\nBEFORE DELETE ON console_trace_segments\nWHEN console_trace_gc_delete_authorized('console_trace_segments') <> 1\nBEGIN SELECT RAISE(ABORT, 'trace GC deletion authorization required'); END",
            "CREATE TRIGGER console_trace_segments_no_update\nBEFORE UPDATE ON console_trace_segments BEGIN\n  SELECT RAISE(ABORT, 'console_trace_segments is append-only');\nEND",
            "CREATE TRIGGER console_trace_segments_parent_owner_guard\nBEFORE INSERT ON console_trace_segments\nWHEN NEW.parent_segment_id IS NOT NULL AND EXISTS (\n  WITH RECURSIVE segment_ancestry(segment_id, depth) AS (\n    SELECT NEW.parent_segment_id, 0\n    UNION ALL\n    SELECT segment.parent_segment_id, child.depth + 1\n      FROM console_trace_segments AS segment\n      JOIN segment_ancestry AS child\n        ON child.segment_id = segment.segment_id\n     WHERE segment.parent_segment_id IS NOT NULL\n  ),\n  effective_owner AS (\n    SELECT owner.attached\n      FROM segment_ancestry AS owned\n      JOIN console_trace_owners AS owner\n        ON owner.root_segment_id = owned.segment_id\n     ORDER BY owned.depth\n     LIMIT 1\n  )\n  SELECT 1 FROM effective_owner WHERE attached = 0\n)\nBEGIN\n  SELECT RAISE(ABORT, 'child segment cannot extend a detached owner prefix');\nEND",
            "CREATE TRIGGER console_trace_semantic_revisions_lineage\nBEFORE INSERT ON console_trace_semantic_revisions\nWHEN\n  (NEW.live_message_id IS NOT NULL AND NOT EXISTS (\n    SELECT 1\n      FROM messages AS source\n     WHERE source.id = NEW.live_message_id\n       AND source.id = NEW.source_message_id\n       AND source.conversation_id = NEW.source_conversation_id\n  )) OR\n  (NEW.predecessor_revision_id IS NOT NULL AND NOT EXISTS (\n    SELECT 1\n      FROM console_trace_semantic_revisions AS predecessor\n     WHERE predecessor.revision_id = NEW.predecessor_revision_id\n       AND predecessor.source_conversation_id = NEW.source_conversation_id\n       AND predecessor.source_message_id = NEW.source_message_id\n       AND predecessor.revision_sequence = NEW.revision_sequence - 1\n  ))\nBEGIN\n  SELECT RAISE(\n    ABORT,\n    'semantic revision locator or predecessor lineage is inconsistent'\n  );\nEND",
            "CREATE TRIGGER console_trace_semantic_revisions_locator_only\nBEFORE UPDATE ON console_trace_semantic_revisions\nWHEN\n  OLD.revision_id IS NOT NEW.revision_id OR\n  OLD.source_conversation_id IS NOT NEW.source_conversation_id OR\n  OLD.source_message_id IS NOT NEW.source_message_id OR\n  OLD.revision_sequence IS NOT NEW.revision_sequence OR\n  OLD.normalized_role IS NOT NEW.normalized_role OR\n  OLD.content_kind IS NOT NEW.content_kind OR\n  OLD.creation_reason IS NOT NEW.creation_reason OR\n  OLD.predecessor_revision_id IS NOT NEW.predecessor_revision_id OR\n  OLD.created_at IS NOT NEW.created_at OR\n  NOT (\n    OLD.live_message_id IS NOT NULL AND NEW.live_message_id IS NULL AND\n    OLD.live_locator_retired_at IS NULL AND\n    NEW.live_locator_retired_at IS NOT NULL\n  )\nBEGIN\n  SELECT RAISE(ABORT, 'semantic revision updates are limited to locator retirement');\nEND",
            "CREATE TRIGGER console_trace_semantic_revisions_no_delete\nBEFORE DELETE ON console_trace_semantic_revisions\nWHEN console_trace_gc_delete_authorized('console_trace_semantic_revisions') <> 1\nBEGIN SELECT RAISE(ABORT, 'trace GC deletion authorization required'); END",
            "CREATE TRIGGER console_trace_semantic_revisions_retirement_guard\nBEFORE UPDATE OF live_message_id, live_locator_retired_at\nON console_trace_semantic_revisions\nWHEN OLD.live_message_id IS NOT NULL AND (\n  NEW.live_message_id IS NOT NULL OR\n  NEW.live_locator_retired_at IS NULL OR\n  console_semantic_mutation_authorized(OLD.live_message_id, 'locator_retire') <> 1\n)\nBEGIN\n  SELECT RAISE(ABORT, 'semantic mutation authorization required for locator retirement');\nEND",
            "CREATE TRIGGER console_trace_surface_nodes_contiguous\nBEFORE INSERT ON console_trace_surface_nodes\nWHEN\n  (NEW.predecessor_node_id IS NULL AND (\n    NEW.sequence <> 0 OR EXISTS (\n      SELECT 1 FROM console_trace_segments AS segment\n       WHERE segment.segment_id = NEW.segment_id\n         AND segment.parent_segment_id IS NOT NULL\n    )\n  )) OR\n  (NEW.predecessor_node_id IS NOT NULL AND NOT EXISTS (\n    SELECT 1\n      FROM console_trace_surface_nodes AS predecessor\n      JOIN console_trace_segments AS segment\n        ON segment.segment_id = NEW.segment_id\n     WHERE predecessor.node_id = NEW.predecessor_node_id\n       AND predecessor.sequence = NEW.sequence - 1\n       AND (\n         (segment.parent_segment_id IS NULL AND\n          predecessor.segment_id = NEW.segment_id) OR\n         (segment.parent_segment_id IS NOT NULL AND (\n           predecessor.segment_id = NEW.segment_id OR\n           predecessor.node_id = segment.inherited_surface_head_id\n         ))\n       )\n  ))\nBEGIN\n  SELECT RAISE(\n    ABORT,\n    'surface node predecessor must be contiguous and within segment lineage'\n  );\nEND",
            "CREATE TRIGGER console_trace_surface_nodes_no_delete\nBEFORE DELETE ON console_trace_surface_nodes\nWHEN console_trace_gc_delete_authorized('console_trace_surface_nodes') <> 1\nBEGIN SELECT RAISE(ABORT, 'trace GC deletion authorization required'); END",
            "CREATE TRIGGER console_trace_surface_nodes_no_update\nBEFORE UPDATE ON console_trace_surface_nodes BEGIN\n  SELECT RAISE(ABORT, 'console_trace_surface_nodes is append-only');\nEND",
            "CREATE TRIGGER console_trace_surface_nodes_owner_guard\nBEFORE INSERT ON console_trace_surface_nodes\nWHEN NOT EXISTS (\n  WITH RECURSIVE segment_ancestry(segment_id, depth) AS (\n    SELECT NEW.segment_id, 0\n    UNION ALL\n    SELECT segment.parent_segment_id, child.depth + 1\n      FROM console_trace_segments AS segment\n      JOIN segment_ancestry AS child\n        ON child.segment_id = segment.segment_id\n     WHERE segment.parent_segment_id IS NOT NULL\n  ),\n  effective_owner AS (\n    SELECT owner.conversation_id, owner.attached\n      FROM segment_ancestry AS owned\n      JOIN console_trace_owners AS owner\n        ON owner.root_segment_id = owned.segment_id\n     ORDER BY owned.depth\n     LIMIT 1\n  )\n  SELECT 1\n    FROM effective_owner AS owner\n   WHERE owner.attached = 1\n     AND (\n       NEW.semantic_revision_id IS NULL OR EXISTS (\n         SELECT 1\n           FROM console_trace_semantic_revisions AS revision\n          WHERE revision.revision_id = NEW.semantic_revision_id\n            AND revision.source_conversation_id = owner.conversation_id\n       )\n     )\n)\nBEGIN\n  SELECT RAISE(\n    ABORT,\n    'surface node requires one active effective owner and matching revision domain'\n  );\nEND",
            "CREATE TRIGGER console_trace_surface_replacements_lineage\nBEFORE INSERT ON console_trace_surface_replacements\nWHEN NOT EXISTS (\n  WITH RECURSIVE\n  inherited_chain(node_id, predecessor_node_id) AS (\n    SELECT node.node_id, node.predecessor_node_id\n      FROM console_trace_segments AS segment\n      JOIN console_trace_surface_nodes AS node\n        ON node.node_id = segment.inherited_surface_head_id\n     WHERE segment.segment_id = NEW.segment_id\n    UNION ALL\n    SELECT node.node_id, node.predecessor_node_id\n      FROM console_trace_surface_nodes AS node\n      JOIN inherited_chain AS successor\n        ON successor.predecessor_node_id = node.node_id\n  ),\n  predecessor_chain(node_id, predecessor_node_id) AS (\n    SELECT node.node_id, node.predecessor_node_id\n      FROM console_trace_surface_nodes AS node\n     WHERE node.node_id = NEW.predecessor_head_id\n    UNION ALL\n    SELECT node.node_id, node.predecessor_node_id\n      FROM console_trace_surface_nodes AS node\n      JOIN predecessor_chain AS successor\n        ON successor.predecessor_node_id = node.node_id\n  ),\n  replacement_chain(node_id, predecessor_node_id) AS (\n    SELECT node.node_id, node.predecessor_node_id\n      FROM console_trace_surface_nodes AS node\n     WHERE node.node_id = NEW.replacement_node_id\n    UNION ALL\n    SELECT node.node_id, node.predecessor_node_id\n      FROM console_trace_surface_nodes AS node\n      JOIN replacement_chain AS successor\n        ON successor.predecessor_node_id = node.node_id\n  )\n  SELECT 1\n    FROM console_trace_segments AS segment\n    JOIN console_trace_surface_nodes AS predecessor_head\n      ON predecessor_head.node_id = NEW.predecessor_head_id\n    JOIN console_trace_surface_nodes AS replacement\n      ON replacement.node_id = NEW.replacement_node_id\n   WHERE segment.segment_id = NEW.segment_id\n     AND (\n       (segment.parent_segment_id IS NULL AND\n        predecessor_head.segment_id = NEW.segment_id) OR\n       (segment.parent_segment_id IS NOT NULL AND (\n         (predecessor_head.segment_id = NEW.segment_id AND EXISTS (\n           SELECT 1 FROM predecessor_chain\n            WHERE node_id = segment.inherited_surface_head_id\n         )) OR\n         EXISTS (\n           SELECT 1 FROM inherited_chain\n            WHERE node_id = predecessor_head.node_id\n         )\n       ))\n     )\n     AND replacement.segment_id = NEW.segment_id\n     AND replacement.node_id <> predecessor_head.node_id\n     AND EXISTS (\n       SELECT 1 FROM predecessor_chain\n        WHERE node_id = NEW.start_node_id\n     )\n     AND EXISTS (\n       SELECT 1 FROM predecessor_chain\n        WHERE node_id = NEW.end_node_id\n     )\n     AND EXISTS (\n       SELECT 1 FROM replacement_chain\n        WHERE node_id = NEW.predecessor_head_id\n     )\n)\nBEGIN\n  SELECT RAISE(ABORT, 'surface replacement references must remain within lineage');\nEND",
            "CREATE TRIGGER console_trace_surface_replacements_no_delete\nBEFORE DELETE ON console_trace_surface_replacements\nWHEN console_trace_gc_delete_authorized('console_trace_surface_replacements') <> 1\nBEGIN SELECT RAISE(ABORT, 'trace GC deletion authorization required'); END",
            "CREATE TRIGGER console_trace_surface_replacements_no_update\nBEFORE UPDATE ON console_trace_surface_replacements BEGIN\n  SELECT RAISE(ABORT, 'console_trace_surface_replacements is append-only');\nEND",
            "CREATE TRIGGER console_trace_surface_replacements_owner_guard\nBEFORE INSERT ON console_trace_surface_replacements\nWHEN NOT EXISTS (\n  WITH RECURSIVE segment_ancestry(segment_id, depth) AS (\n    SELECT NEW.segment_id, 0\n    UNION ALL\n    SELECT segment.parent_segment_id, child.depth + 1\n      FROM console_trace_segments AS segment\n      JOIN segment_ancestry AS child\n        ON child.segment_id = segment.segment_id\n     WHERE segment.parent_segment_id IS NOT NULL\n  ),\n  effective_owner AS (\n    SELECT owner.attached\n      FROM segment_ancestry AS owned\n      JOIN console_trace_owners AS owner\n        ON owner.root_segment_id = owned.segment_id\n     ORDER BY owned.depth\n     LIMIT 1\n  )\n  SELECT 1 FROM effective_owner WHERE attached = 1\n)\nBEGIN\n  SELECT RAISE(\n    ABORT,\n    'surface replacement requires one active effective owner'\n  );\nEND",
            "CREATE TRIGGER conversation_dictionary_index_ad\nAFTER DELETE ON conversations BEGIN\n  DELETE FROM conversation_dictionary_attachments WHERE conversation_id = OLD.id;\n  DELETE FROM conversation_dictionary_unresolved  WHERE conversation_id = OLD.id;\nEND",
            "CREATE TRIGGER conversation_dictionary_index_ai\nAFTER INSERT ON conversations\nWHEN NEW.metadata LIKE '%active_dictionaries%'\nBEGIN\n  INSERT OR IGNORE INTO conversation_dictionary_attachments(conversation_id, dictionary_id)\n  SELECT NEW.id, CAST(element.value AS INTEGER)\n    FROM json_each(\n           CASE WHEN json_valid(NEW.metadata) THEN NEW.metadata ELSE '{}' END,\n           '$.active_dictionaries'\n         ) AS element\n   WHERE json_type(CASE WHEN json_valid(NEW.metadata) THEN NEW.metadata ELSE '{}' END) = 'object'\n     AND json_type(CASE WHEN json_valid(NEW.metadata) THEN NEW.metadata ELSE '{}' END,\n                   '$.active_dictionaries') = 'array'\n     AND element.type = 'integer'\n     AND typeof(element.value) = 'integer';\n\n  INSERT OR IGNORE INTO conversation_dictionary_unresolved(conversation_id)\n  SELECT NEW.id\n   WHERE json_valid(NEW.metadata) = 0\n      OR (length(NEW.metadata) - length(replace(NEW.metadata, 'active_dictionaries', ''))) / 19 <> 1\n      OR EXISTS (\n           SELECT 1\n             FROM json_each(\n                    CASE WHEN json_valid(NEW.metadata) THEN NEW.metadata ELSE '{}' END,\n                    '$.active_dictionaries'\n                  ) AS element\n            WHERE json_type(CASE WHEN json_valid(NEW.metadata) THEN NEW.metadata ELSE '{}' END,\n                            '$.active_dictionaries') = 'array'\n              AND element.type NOT IN ('null', 'object', 'array')\n              AND NOT (element.type = 'integer' AND typeof(element.value) = 'integer')\n         );\nEND",
            "CREATE TRIGGER conversation_dictionary_index_au\nAFTER UPDATE ON conversations\nWHEN NEW.metadata IS NOT OLD.metadata OR NEW.id <> OLD.id\nBEGIN\n  DELETE FROM conversation_dictionary_attachments\n   WHERE conversation_id IN (OLD.id, NEW.id);\n  DELETE FROM conversation_dictionary_unresolved\n   WHERE conversation_id IN (OLD.id, NEW.id);\n\n  INSERT OR IGNORE INTO conversation_dictionary_attachments(conversation_id, dictionary_id)\n  SELECT NEW.id, CAST(element.value AS INTEGER)\n    FROM json_each(\n           CASE WHEN json_valid(NEW.metadata) THEN NEW.metadata ELSE '{}' END,\n           '$.active_dictionaries'\n         ) AS element\n   WHERE NEW.metadata LIKE '%active_dictionaries%'\n     AND json_type(CASE WHEN json_valid(NEW.metadata) THEN NEW.metadata ELSE '{}' END) = 'object'\n     AND json_type(CASE WHEN json_valid(NEW.metadata) THEN NEW.metadata ELSE '{}' END,\n                   '$.active_dictionaries') = 'array'\n     AND element.type = 'integer'\n     AND typeof(element.value) = 'integer';\n\n  INSERT OR IGNORE INTO conversation_dictionary_unresolved(conversation_id)\n  SELECT NEW.id\n   WHERE NEW.metadata LIKE '%active_dictionaries%'\n     AND (json_valid(NEW.metadata) = 0\n      OR (length(NEW.metadata) - length(replace(NEW.metadata, 'active_dictionaries', ''))) / 19 <> 1\n      OR EXISTS (\n           SELECT 1\n             FROM json_each(\n                    CASE WHEN json_valid(NEW.metadata) THEN NEW.metadata ELSE '{}' END,\n                    '$.active_dictionaries'\n                  ) AS element\n            WHERE json_type(CASE WHEN json_valid(NEW.metadata) THEN NEW.metadata ELSE '{}' END,\n                            '$.active_dictionaries') = 'array'\n              AND element.type NOT IN ('null', 'object', 'array')\n              AND NOT (element.type = 'integer' AND typeof(element.value) = 'integer')\n         ));\nEND",
            "CREATE TRIGGER conversations_ad\nAFTER DELETE ON conversations BEGIN\n  INSERT INTO conversations_fts(conversations_fts,rowid,title)\n  SELECT 'delete',old.rowid,old.title\n  WHERE old.title IS NOT NULL;\nEND",
            "CREATE TRIGGER conversations_ai\nAFTER INSERT ON conversations BEGIN\n  INSERT INTO conversations_fts(rowid,title)\n  SELECT new.rowid,new.title\n  WHERE new.deleted = 0 AND new.title IS NOT NULL;\nEND",
            "CREATE TRIGGER conversations_au\nAFTER UPDATE ON conversations BEGIN\n  INSERT INTO conversations_fts(conversations_fts,rowid,title)\n  SELECT 'delete',old.rowid,old.title\n  WHERE old.deleted = 0 AND old.title IS NOT NULL;\n\n  INSERT INTO conversations_fts(rowid,title)\n  SELECT new.rowid,new.title\n  WHERE new.deleted = 0 AND new.title IS NOT NULL;\nEND",
            "CREATE TRIGGER conversations_sync_create\nAFTER INSERT ON conversations BEGIN\n  INSERT INTO sync_log(entity,entity_id,operation,timestamp,client_id,version,payload)\n  VALUES('conversations',NEW.id,'create',NEW.last_modified,NEW.client_id,NEW.version,\n         json_object('id',NEW.id,'root_id',NEW.root_id,'forked_from_message_id',NEW.forked_from_message_id,\n                     'parent_conversation_id',NEW.parent_conversation_id,'character_id',NEW.character_id,\n                     'assistant_kind',NEW.assistant_kind,'assistant_id',NEW.assistant_id,\n                     'persona_memory_mode',NEW.persona_memory_mode,'scope_type',NEW.scope_type,\n                     'workspace_id',NEW.workspace_id,'state',NEW.state,'topic_label',NEW.topic_label,\n                     'topic_label_source',NEW.topic_label_source,'topic_last_tagged_at',NEW.topic_last_tagged_at,\n                     'topic_last_tagged_message_id',NEW.topic_last_tagged_message_id,'cluster_id',NEW.cluster_id,\n                     'source',NEW.source,'external_ref',NEW.external_ref,\n                     'runtime_backend',NEW.runtime_backend,'discovery_owner',NEW.discovery_owner,\n                     'discovery_entity_id',NEW.discovery_entity_id,'system_prompt',NEW.system_prompt,\n                     'metadata',NEW.metadata,'thinking_history_policy',NEW.thinking_history_policy,\n                     'title',NEW.title,'rating',NEW.rating,'created_at',NEW.created_at,'last_modified',NEW.last_modified,\n                     'deleted',NEW.deleted,'client_id',NEW.client_id,'version',NEW.version));\nEND",
            "CREATE TRIGGER conversations_sync_delete\nAFTER UPDATE ON conversations\nWHEN OLD.deleted = 0 AND NEW.deleted = 1\nBEGIN\n  INSERT INTO sync_log(entity,entity_id,operation,timestamp,client_id,version,payload)\n  VALUES('conversations',NEW.id,'delete',NEW.last_modified,NEW.client_id,NEW.version,\n         json_object('id',NEW.id,'deleted',NEW.deleted,'last_modified',NEW.last_modified,\n                     'version',NEW.version,'client_id',NEW.client_id));\nEND",
            "CREATE TRIGGER conversations_sync_undelete\nAFTER UPDATE ON conversations\nWHEN OLD.deleted = 1 AND NEW.deleted = 0\nBEGIN\n  INSERT INTO sync_log(entity,entity_id,operation,timestamp,client_id,version,payload)\n  VALUES('conversations',NEW.id,'update',NEW.last_modified,NEW.client_id,NEW.version,\n         json_object('id',NEW.id,'root_id',NEW.root_id,'forked_from_message_id',NEW.forked_from_message_id,\n                     'parent_conversation_id',NEW.parent_conversation_id,'character_id',NEW.character_id,\n                     'assistant_kind',NEW.assistant_kind,'assistant_id',NEW.assistant_id,\n                     'persona_memory_mode',NEW.persona_memory_mode,'scope_type',NEW.scope_type,\n                     'workspace_id',NEW.workspace_id,'state',NEW.state,'topic_label',NEW.topic_label,\n                     'topic_label_source',NEW.topic_label_source,'topic_last_tagged_at',NEW.topic_last_tagged_at,\n                     'topic_last_tagged_message_id',NEW.topic_last_tagged_message_id,'cluster_id',NEW.cluster_id,\n                     'source',NEW.source,'external_ref',NEW.external_ref,\n                     'runtime_backend',NEW.runtime_backend,'discovery_owner',NEW.discovery_owner,\n                     'discovery_entity_id',NEW.discovery_entity_id,'system_prompt',NEW.system_prompt,\n                     'metadata',NEW.metadata,'thinking_history_policy',NEW.thinking_history_policy,\n                     'title',NEW.title,'rating',NEW.rating,'created_at',NEW.created_at,'last_modified',NEW.last_modified,\n                     'deleted',NEW.deleted,'client_id',NEW.client_id,'version',NEW.version));\nEND",
            "CREATE TRIGGER conversations_sync_update\nAFTER UPDATE ON conversations\nWHEN OLD.deleted = NEW.deleted AND (\n     OLD.title IS NOT NEW.title OR\n     OLD.rating IS NOT NEW.rating OR\n     OLD.forked_from_message_id IS NOT NEW.forked_from_message_id OR\n     OLD.parent_conversation_id IS NOT NEW.parent_conversation_id OR\n     OLD.character_id IS NOT NEW.character_id OR\n     OLD.assistant_kind IS NOT NEW.assistant_kind OR\n     OLD.assistant_id IS NOT NEW.assistant_id OR\n     OLD.persona_memory_mode IS NOT NEW.persona_memory_mode OR\n     OLD.scope_type IS NOT NEW.scope_type OR\n     OLD.workspace_id IS NOT NEW.workspace_id OR\n     OLD.state IS NOT NEW.state OR\n     OLD.topic_label IS NOT NEW.topic_label OR\n     OLD.topic_label_source IS NOT NEW.topic_label_source OR\n     OLD.topic_last_tagged_at IS NOT NEW.topic_last_tagged_at OR\n     OLD.topic_last_tagged_message_id IS NOT NEW.topic_last_tagged_message_id OR\n     OLD.cluster_id IS NOT NEW.cluster_id OR\n     OLD.source IS NOT NEW.source OR\n     OLD.external_ref IS NOT NEW.external_ref OR\n     OLD.runtime_backend IS NOT NEW.runtime_backend OR\n     OLD.discovery_owner IS NOT NEW.discovery_owner OR\n     OLD.discovery_entity_id IS NOT NEW.discovery_entity_id OR\n     OLD.system_prompt IS NOT NEW.system_prompt OR\n     OLD.metadata IS NOT NEW.metadata OR\n     OLD.thinking_history_policy IS NOT NEW.thinking_history_policy OR\n     OLD.root_id IS NOT NEW.root_id OR\n     OLD.created_at IS NOT NEW.created_at OR\n     OLD.client_id IS NOT NEW.client_id OR\n     (OLD.archived IS NEW.archived AND (\n         OLD.last_modified IS NOT NEW.last_modified OR\n         OLD.version IS NOT NEW.version)))\nBEGIN\n  INSERT INTO sync_log(entity,entity_id,operation,timestamp,client_id,version,payload)\n  VALUES('conversations',NEW.id,'update',NEW.last_modified,NEW.client_id,NEW.version,\n         json_object('id',NEW.id,'root_id',NEW.root_id,'forked_from_message_id',NEW.forked_from_message_id,\n                     'parent_conversation_id',NEW.parent_conversation_id,'character_id',NEW.character_id,\n                     'assistant_kind',NEW.assistant_kind,'assistant_id',NEW.assistant_id,\n                     'persona_memory_mode',NEW.persona_memory_mode,'scope_type',NEW.scope_type,\n                     'workspace_id',NEW.workspace_id,'state',NEW.state,'topic_label',NEW.topic_label,\n                     'topic_label_source',NEW.topic_label_source,'topic_last_tagged_at',NEW.topic_last_tagged_at,\n                     'topic_last_tagged_message_id',NEW.topic_last_tagged_message_id,'cluster_id',NEW.cluster_id,\n                     'source',NEW.source,'external_ref',NEW.external_ref,\n                     'runtime_backend',NEW.runtime_backend,'discovery_owner',NEW.discovery_owner,\n                     'discovery_entity_id',NEW.discovery_entity_id,'system_prompt',NEW.system_prompt,\n                     'metadata',NEW.metadata,'thinking_history_policy',NEW.thinking_history_policy,\n                     'title',NEW.title,'rating',NEW.rating,'created_at',NEW.created_at,'last_modified',NEW.last_modified,\n                     'deleted',NEW.deleted,'client_id',NEW.client_id,'version',NEW.version));\nEND",
            "CREATE TRIGGER flashcards_ad AFTER DELETE ON flashcards BEGIN\n    INSERT INTO flashcards_fts(flashcards_fts, rowid, front, back, tags)\n    VALUES('delete', old.rowid, old.front, old.back, old.tags);\nEND",
            "CREATE TRIGGER flashcards_ai AFTER INSERT ON flashcards BEGIN\n    INSERT INTO flashcards_fts(rowid, front, back, tags) \n    VALUES (new.rowid, new.front, new.back, new.tags);\nEND",
            "CREATE TRIGGER flashcards_au AFTER UPDATE ON flashcards BEGIN\n    INSERT INTO flashcards_fts(flashcards_fts, rowid, front, back, tags)\n    VALUES('delete', old.rowid, old.front, old.back, old.tags);\n    INSERT INTO flashcards_fts(rowid, front, back, tags)\n    VALUES (new.rowid, new.front, new.back, new.tags);\nEND",
            "CREATE TRIGGER keyword_collections_ad\nAFTER DELETE ON keyword_collections BEGIN\n  INSERT INTO keyword_collections_fts(keyword_collections_fts,rowid,name)\n  VALUES('delete',old.id,old.name);\nEND",
            "CREATE TRIGGER keyword_collections_ai\nAFTER INSERT ON keyword_collections BEGIN\n  INSERT INTO keyword_collections_fts(rowid,name)\n  SELECT new.id,new.name\n  WHERE new.deleted = 0;\nEND",
            "CREATE TRIGGER keyword_collections_au\nAFTER UPDATE ON keyword_collections BEGIN\n  INSERT INTO keyword_collections_fts(keyword_collections_fts,rowid,name)\n  SELECT 'delete',old.id,old.name\n  WHERE old.deleted = 0;\n\n  INSERT INTO keyword_collections_fts(rowid,name)\n  SELECT new.id,new.name\n  WHERE new.deleted = 0;\nEND",
            "CREATE TRIGGER keyword_collections_sync_create\nAFTER INSERT ON keyword_collections BEGIN\n  INSERT INTO sync_log(entity,entity_id,operation,timestamp,client_id,version,payload)\n  VALUES('keyword_collections',CAST(NEW.id AS TEXT),'create',NEW.last_modified,NEW.client_id,NEW.version,\n         json_object('id',NEW.id,'name',NEW.name,'parent_id',NEW.parent_id,'created_at',NEW.created_at,\n                     'last_modified',NEW.last_modified,'deleted',NEW.deleted,'client_id',NEW.client_id,'version',NEW.version));\nEND",
            "CREATE TRIGGER keyword_collections_sync_delete\nAFTER UPDATE ON keyword_collections\nWHEN OLD.deleted = 0 AND NEW.deleted = 1\nBEGIN\n  INSERT INTO sync_log(entity,entity_id,operation,timestamp,client_id,version,payload)\n  VALUES('keyword_collections',CAST(NEW.id AS TEXT),'delete',NEW.last_modified,NEW.client_id,NEW.version,\n         json_object('id',NEW.id,'deleted',NEW.deleted,'last_modified',NEW.last_modified,\n                     'version',NEW.version,'client_id',NEW.client_id));\nEND",
            "CREATE TRIGGER keyword_collections_sync_undelete\nAFTER UPDATE ON keyword_collections\nWHEN OLD.deleted = 1 AND NEW.deleted = 0\nBEGIN\n  INSERT INTO sync_log(entity,entity_id,operation,timestamp,client_id,version,payload)\n  VALUES('keyword_collections',CAST(NEW.id AS TEXT),'update',NEW.last_modified,NEW.client_id,NEW.version,\n         json_object('id',NEW.id,'name',NEW.name,'parent_id',NEW.parent_id,'created_at',NEW.created_at,\n                     'last_modified',NEW.last_modified,'deleted',NEW.deleted,'client_id',NEW.client_id,'version',NEW.version));\nEND",
            "CREATE TRIGGER keyword_collections_sync_update\nAFTER UPDATE ON keyword_collections\nWHEN OLD.deleted = NEW.deleted AND (\n     OLD.name IS NOT NEW.name OR\n     OLD.parent_id IS NOT NEW.parent_id OR\n     OLD.last_modified IS NOT NEW.last_modified OR\n     OLD.version IS NOT NEW.version)\nBEGIN\n  INSERT INTO sync_log(entity,entity_id,operation,timestamp,client_id,version,payload)\n  VALUES('keyword_collections',CAST(NEW.id AS TEXT),'update',NEW.last_modified,NEW.client_id,NEW.version,\n         json_object('id',NEW.id,'name',NEW.name,'parent_id',NEW.parent_id,'created_at',NEW.created_at,\n                     'last_modified',NEW.last_modified,'deleted',NEW.deleted,'client_id',NEW.client_id,'version',NEW.version));\nEND",
            "CREATE TRIGGER keywords_ai\nAFTER INSERT ON keywords BEGIN\n  INSERT INTO keywords_fts(rowid, keyword)\n  SELECT new.id, new.keyword\n  WHERE new.deleted = 0;\nEND",
            "CREATE TRIGGER keywords_au\nAFTER UPDATE ON keywords BEGIN\n  /* delete the old doc only if it was indexed */\n  INSERT INTO keywords_fts(keywords_fts, rowid, keyword)\n  SELECT 'delete', old.id, old.keyword\n  WHERE old.deleted = 0;\n\n  /* add the new doc if it should be indexed */\n  INSERT INTO keywords_fts(rowid, keyword)\n  SELECT new.id, new.keyword\n  WHERE new.deleted = 0;\nEND",
            "CREATE TRIGGER keywords_bd\nBEFORE DELETE ON keywords BEGIN\n  INSERT INTO keywords_fts(keywords_fts, rowid, keyword)\n  SELECT 'delete', old.id, old.keyword\n  WHERE old.deleted = 0;\nEND",
            "CREATE TRIGGER keywords_sync_create\nAFTER INSERT ON keywords BEGIN\n  INSERT INTO sync_log(entity,entity_id,operation,timestamp,client_id,version,payload)\n  VALUES('keywords',CAST(NEW.id AS TEXT),'create',NEW.last_modified,NEW.client_id,NEW.version,\n         json_object('id',NEW.id,'keyword',NEW.keyword,'created_at',NEW.created_at,\n                     'last_modified',NEW.last_modified,'deleted',NEW.deleted,'client_id',NEW.client_id,'version',NEW.version));\nEND",
            "CREATE TRIGGER keywords_sync_delete\nAFTER UPDATE ON keywords\nWHEN OLD.deleted = 0 AND NEW.deleted = 1\nBEGIN\n  INSERT INTO sync_log(entity,entity_id,operation,timestamp,client_id,version,payload)\n  VALUES('keywords',CAST(NEW.id AS TEXT),'delete',NEW.last_modified,NEW.client_id,NEW.version,\n         json_object('id',NEW.id,'deleted',NEW.deleted,'last_modified',NEW.last_modified,\n                     'version',NEW.version,'client_id',NEW.client_id));\nEND",
            "CREATE TRIGGER keywords_sync_undelete\nAFTER UPDATE ON keywords\nWHEN OLD.deleted = 1 AND NEW.deleted = 0\nBEGIN\n  INSERT INTO sync_log(entity,entity_id,operation,timestamp,client_id,version,payload)\n  VALUES('keywords',CAST(NEW.id AS TEXT),'update',NEW.last_modified,NEW.client_id,NEW.version,\n         json_object('id',NEW.id,'keyword',NEW.keyword,'created_at',NEW.created_at,\n                     'last_modified',NEW.last_modified,'deleted',NEW.deleted,'client_id',NEW.client_id,'version',NEW.version));\nEND",
            "CREATE TRIGGER keywords_sync_update\nAFTER UPDATE ON keywords\nWHEN OLD.deleted = NEW.deleted AND (\n     OLD.keyword IS NOT NEW.keyword OR -- Though keyword itself is unlikely to change if it's the unique identifier\n     OLD.last_modified IS NOT NEW.last_modified OR\n     OLD.version IS NOT NEW.version)\nBEGIN\n  INSERT INTO sync_log(entity,entity_id,operation,timestamp,client_id,version,payload)\n  VALUES('keywords',CAST(NEW.id AS TEXT),'update',NEW.last_modified,NEW.client_id,NEW.version,\n         json_object('id',NEW.id,'keyword',NEW.keyword,'created_at',NEW.created_at,\n                     'last_modified',NEW.last_modified,'deleted',NEW.deleted,'client_id',NEW.client_id,'version',NEW.version));\nEND",
            "CREATE TRIGGER message_attachments_semantic_delete_guard\nBEFORE DELETE ON message_attachments\nWHEN EXISTS (\n  SELECT 1\n    FROM console_trace_semantic_revisions AS revision\n   WHERE revision.live_message_id = OLD.message_id\n) AND console_semantic_mutation_authorized(OLD.message_id, 'attachment_delete') <> 1\nBEGIN\n  SELECT RAISE(ABORT, 'semantic mutation authorization required for attachment delete');\nEND",
            "CREATE TRIGGER message_attachments_semantic_insert_guard\nBEFORE INSERT ON message_attachments\nWHEN EXISTS (\n  SELECT 1\n    FROM console_trace_semantic_revisions AS revision\n   WHERE revision.live_message_id = NEW.message_id\n) AND console_semantic_mutation_authorized(NEW.message_id, 'attachment_insert') <> 1\nBEGIN\n  SELECT RAISE(ABORT, 'semantic mutation authorization required for attachment insert');\nEND",
            "CREATE TRIGGER message_attachments_semantic_update_guard\nBEFORE UPDATE ON message_attachments\nWHEN (\n  EXISTS (\n    SELECT 1\n      FROM console_trace_semantic_revisions AS revision\n     WHERE revision.live_message_id = OLD.message_id\n  ) OR EXISTS (\n    SELECT 1\n      FROM console_trace_semantic_revisions AS revision\n     WHERE revision.live_message_id = NEW.message_id\n  )\n) AND (\n  console_semantic_mutation_authorized(OLD.message_id, 'attachment_update') <> 1 OR\n  OLD.message_id IS NOT NEW.message_id\n)\nBEGIN\n  SELECT RAISE(ABORT, 'semantic mutation authorization required for attachment update');\nEND",
            "CREATE TRIGGER messages_ad\nAFTER DELETE ON messages BEGIN\n  INSERT INTO messages_fts(messages_fts,rowid,content)\n  SELECT 'delete',old.rowid,old.content\n  WHERE EXISTS (SELECT 1 FROM messages_fts_docsize WHERE rowid = old.rowid);\nEND",
            "CREATE TRIGGER messages_ai\nAFTER INSERT ON messages BEGIN\n  INSERT INTO messages_fts(rowid,content)\n  SELECT new.rowid,new.content\n  WHERE new.deleted = 0;\nEND",
            "CREATE TRIGGER messages_au\nAFTER UPDATE OF content, deleted ON messages BEGIN\n  INSERT INTO messages_fts(messages_fts,rowid,content)\n  SELECT 'delete',old.rowid,old.content\n  WHERE old.deleted = 0\n    AND EXISTS (SELECT 1 FROM messages_fts_docsize WHERE rowid = old.rowid);\n\n  INSERT INTO messages_fts(rowid,content)\n  SELECT new.rowid,new.content\n  WHERE new.deleted = 0;\nEND",
            "CREATE TRIGGER messages_semantic_delete_guard\nBEFORE DELETE ON messages\nWHEN EXISTS (\n  SELECT 1\n    FROM console_trace_semantic_revisions AS revision\n   WHERE revision.live_message_id = OLD.id\n) AND console_semantic_mutation_authorized(OLD.id, 'message_delete') <> 1\nBEGIN\n  SELECT RAISE(ABORT, 'semantic mutation authorization required for message delete');\nEND",
            "CREATE TRIGGER messages_semantic_update_guard\nBEFORE UPDATE OF\n  id, conversation_id, parent_message_id, sender, role, content, image_data,\n  image_mime_type, provider_continuation_json, thinking_blocks_json,\n  assistant_generation_state\nON messages\nWHEN EXISTS (\n  SELECT 1\n    FROM console_trace_semantic_revisions AS revision\n   WHERE revision.live_message_id = OLD.id\n) AND (\n  OLD.id IS NOT NEW.id OR\n  OLD.conversation_id IS NOT NEW.conversation_id OR\n  OLD.parent_message_id IS NOT NEW.parent_message_id OR\n  OLD.sender IS NOT NEW.sender OR\n  OLD.role IS NOT NEW.role OR\n  OLD.content IS NOT NEW.content OR\n  OLD.image_data IS NOT NEW.image_data OR\n  OLD.image_mime_type IS NOT NEW.image_mime_type OR\n  OLD.provider_continuation_json IS NOT NEW.provider_continuation_json OR\n  OLD.thinking_blocks_json IS NOT NEW.thinking_blocks_json OR\n  OLD.assistant_generation_state IS NOT NEW.assistant_generation_state\n) AND console_semantic_mutation_authorized(OLD.id, 'message_update') <> 1\nBEGIN\n  SELECT RAISE(ABORT, 'semantic mutation authorization required for message update');\nEND",
            "CREATE TRIGGER messages_sync_create\nAFTER INSERT ON messages BEGIN\n  INSERT INTO sync_log(entity,entity_id,operation,timestamp,client_id,version,payload)\n  VALUES('messages',NEW.id,'create',NEW.last_modified,NEW.client_id,NEW.version,\n         json_object('id',NEW.id,'conversation_id',NEW.conversation_id,'parent_message_id',NEW.parent_message_id,\n                     'sender',NEW.sender,'content',NEW.content,\n                     'image_mime_type',NEW.image_mime_type,\n                     'provider_continuation_json',NEW.provider_continuation_json,\n                     'thinking_blocks_json',NEW.thinking_blocks_json,\n                     'assistant_generation_state',NEW.assistant_generation_state,\n                     'timestamp',NEW.timestamp,'ranking',NEW.ranking,\n                     'last_modified',NEW.last_modified,'deleted',NEW.deleted,'client_id',NEW.client_id,'version',NEW.version));\nEND",
            "CREATE TRIGGER messages_sync_delete\nAFTER UPDATE ON messages\nWHEN OLD.deleted = 0 AND NEW.deleted = 1\nBEGIN\n  INSERT INTO sync_log(entity,entity_id,operation,timestamp,client_id,version,payload)\n  VALUES('messages',NEW.id,'delete',NEW.last_modified,NEW.client_id,NEW.version,\n         json_object('id',NEW.id,'deleted',NEW.deleted,'last_modified',NEW.last_modified,\n                     'assistant_generation_state',NEW.assistant_generation_state,\n                     'version',NEW.version,'client_id',NEW.client_id));\nEND",
            "CREATE TRIGGER messages_sync_undelete\nAFTER UPDATE ON messages\nWHEN OLD.deleted = 1 AND NEW.deleted = 0\nBEGIN\n  INSERT INTO sync_log(entity,entity_id,operation,timestamp,client_id,version,payload)\n  VALUES('messages',NEW.id,'update',NEW.last_modified,NEW.client_id,NEW.version,\n         json_object('id',NEW.id,'conversation_id',NEW.conversation_id,'parent_message_id',NEW.parent_message_id,\n                     'sender',NEW.sender,'content',NEW.content,\n                     'image_mime_type',NEW.image_mime_type,\n                     'provider_continuation_json',NEW.provider_continuation_json,\n                     'thinking_blocks_json',NEW.thinking_blocks_json,\n                     'assistant_generation_state',NEW.assistant_generation_state,\n                     'timestamp',NEW.timestamp,'ranking',NEW.ranking,\n                     'last_modified',NEW.last_modified,'deleted',NEW.deleted,'client_id',NEW.client_id,'version',NEW.version));\nEND",
            "CREATE TRIGGER messages_sync_update\nAFTER UPDATE ON messages\nWHEN OLD.deleted = NEW.deleted AND (\n     OLD.content IS NOT NEW.content OR\n     OLD.image_data IS NOT NEW.image_data OR\n     OLD.image_mime_type IS NOT NEW.image_mime_type OR\n     OLD.provider_continuation_json IS NOT NEW.provider_continuation_json OR\n     OLD.thinking_blocks_json IS NOT NEW.thinking_blocks_json OR\n     OLD.assistant_generation_state IS NOT NEW.assistant_generation_state OR\n     OLD.ranking IS NOT NEW.ranking OR\n     OLD.parent_message_id IS NOT NEW.parent_message_id OR\n     OLD.last_modified IS NOT NEW.last_modified OR\n     OLD.version IS NOT NEW.version)\nBEGIN\n  INSERT INTO sync_log(entity,entity_id,operation,timestamp,client_id,version,payload)\n  VALUES('messages',NEW.id,'update',NEW.last_modified,NEW.client_id,NEW.version,\n         json_object('id',NEW.id,'conversation_id',NEW.conversation_id,'parent_message_id',NEW.parent_message_id,\n                     'sender',NEW.sender,'content',NEW.content,\n                     'image_mime_type',NEW.image_mime_type,\n                     'provider_continuation_json',NEW.provider_continuation_json,\n                     'thinking_blocks_json',NEW.thinking_blocks_json,\n                     'assistant_generation_state',NEW.assistant_generation_state,\n                     'timestamp',NEW.timestamp,'ranking',NEW.ranking,\n                     'last_modified',NEW.last_modified,'deleted',NEW.deleted,'client_id',NEW.client_id,'version',NEW.version));\nEND",
            "CREATE TRIGGER mindmap_nodes_ad AFTER DELETE ON mindmap_nodes BEGIN\n    DELETE FROM mindmap_nodes_fts WHERE rowid = old.rowid;\nEND",
            "CREATE TRIGGER mindmap_nodes_ai AFTER INSERT ON mindmap_nodes BEGIN\n    INSERT INTO mindmap_nodes_fts(rowid, text) \n    VALUES (new.rowid, new.text);\nEND",
            "CREATE TRIGGER mindmap_nodes_au AFTER UPDATE ON mindmap_nodes BEGIN\n    DELETE FROM mindmap_nodes_fts WHERE rowid = old.rowid;\n    INSERT INTO mindmap_nodes_fts(rowid, text) \n    VALUES (new.rowid, new.text);\nEND",
            "CREATE TRIGGER notes_ad\nAFTER DELETE ON notes BEGIN\n  INSERT INTO notes_fts(notes_fts,rowid,title,content)\n  VALUES('delete',old.rowid,old.title,old.content);\nEND",
            "CREATE TRIGGER notes_ai\nAFTER INSERT ON notes BEGIN\n  INSERT INTO notes_fts(rowid,title,content)\n  SELECT new.rowid,new.title,new.content\n  WHERE new.deleted = 0;\nEND",
            "CREATE TRIGGER notes_au\nAFTER UPDATE ON notes BEGIN\n  INSERT INTO notes_fts(notes_fts,rowid,title,content)\n  SELECT 'delete',old.rowid,old.title,old.content\n  WHERE old.deleted = 0;\n\n  INSERT INTO notes_fts(rowid,title,content)\n  SELECT new.rowid,new.title,new.content\n  WHERE new.deleted = 0;\nEND",
            "CREATE TRIGGER notes_sync_create\nAFTER INSERT ON notes BEGIN\n  INSERT INTO sync_log(entity,entity_id,operation,timestamp,client_id,version,payload)\n  VALUES('notes',NEW.id,'create',NEW.last_modified,NEW.client_id,NEW.version,\n         json_object('id',NEW.id,'title',NEW.title,'content',NEW.content,'created_at',NEW.created_at,\n                     'last_modified',NEW.last_modified,'deleted',NEW.deleted,'client_id',NEW.client_id,'version',NEW.version));\nEND",
            "CREATE TRIGGER notes_sync_delete\nAFTER UPDATE ON notes\nWHEN OLD.deleted = 0 AND NEW.deleted = 1\nBEGIN\n  INSERT INTO sync_log(entity,entity_id,operation,timestamp,client_id,version,payload)\n  VALUES('notes',NEW.id,'delete',NEW.last_modified,NEW.client_id,NEW.version,\n         json_object('id',NEW.id,'deleted',NEW.deleted,'last_modified',NEW.last_modified,\n                     'version',NEW.version,'client_id',NEW.client_id));\nEND",
            "CREATE TRIGGER notes_sync_undelete\nAFTER UPDATE ON notes\nWHEN OLD.deleted = 1 AND NEW.deleted = 0\nBEGIN\n  INSERT INTO sync_log(entity,entity_id,operation,timestamp,client_id,version,payload)\n  VALUES('notes',NEW.id,'update',NEW.last_modified,NEW.client_id,NEW.version,\n         json_object('id',NEW.id,'title',NEW.title,'content',NEW.content,'created_at',NEW.created_at,\n                     'last_modified',NEW.last_modified,'deleted',NEW.deleted,'client_id',NEW.client_id,'version',NEW.version));\nEND",
            "CREATE TRIGGER notes_sync_update\nAFTER UPDATE ON notes\nWHEN OLD.deleted = NEW.deleted AND (\n     OLD.title IS NOT NEW.title OR\n     OLD.content IS NOT NEW.content OR\n     OLD.last_modified IS NOT NEW.last_modified OR\n     OLD.version IS NOT NEW.version)\nBEGIN\n  INSERT INTO sync_log(entity,entity_id,operation,timestamp,client_id,version,payload)\n  VALUES('notes',NEW.id,'update',NEW.last_modified,NEW.client_id,NEW.version,\n         json_object('id',NEW.id,'title',NEW.title,'content',NEW.content,'created_at',NEW.created_at,\n                     'last_modified',NEW.last_modified,'deleted',NEW.deleted,'client_id',NEW.client_id,'version',NEW.version));\nEND",
            "CREATE TRIGGER subscription_items_fts_ad\n            AFTER DELETE ON subscription_items BEGIN\n                INSERT INTO subscription_items_fts(subscription_items_fts, rowid, title, content, author)\n                SELECT 'delete', old.id, old.title, old.content, old.author\n                WHERE EXISTS (SELECT 1 FROM subscription_items_fts_docsize WHERE id = old.id);\n            END",
            "CREATE TRIGGER subscription_items_fts_ai\n            AFTER INSERT ON subscription_items BEGIN\n                INSERT INTO subscription_items_fts(rowid, title, content, author)\n                VALUES (new.id, new.title, new.content, new.author);\n            END",
            "CREATE TRIGGER subscription_items_fts_au\n            AFTER UPDATE ON subscription_items BEGIN\n                INSERT INTO subscription_items_fts(subscription_items_fts, rowid, title, content, author)\n                SELECT 'delete', old.id, old.title, old.content, old.author\n                WHERE EXISTS (SELECT 1 FROM subscription_items_fts_docsize WHERE id = old.id);\n                INSERT INTO subscription_items_fts(rowid, title, content, author)\n                VALUES (new.id, new.title, new.content, new.author);\n            END",
            "CREATE TRIGGER sync_log_prune_character_cards\nAFTER UPDATE ON character_cards\nWHEN NEW.version > 1\nBEGIN\n  DELETE FROM sync_log\n   WHERE entity = 'character_cards'\n     AND entity_id = CAST(NEW.id AS TEXT)\n     AND version < NEW.version;\nEND",
            "CREATE TRIGGER sync_log_prune_character_cards_hard\nAFTER DELETE ON character_cards\nBEGIN\n  DELETE FROM sync_log\n   WHERE entity = 'character_cards' AND entity_id = CAST(OLD.id AS TEXT);\nEND",
            "CREATE TRIGGER sync_log_prune_chat_dictionaries\nAFTER INSERT ON sync_log\nWHEN NEW.entity = 'chat_dictionaries'\nBEGIN\n  DELETE FROM sync_log\n   WHERE entity = 'chat_dictionaries'\n     AND entity_id = NEW.entity_id\n     AND (version < NEW.version\n          OR (operation <> 'delete'\n              AND (change_id < NEW.change_id\n                   OR NOT EXISTS (SELECT 1 FROM chat_dictionaries AS src\n                                   WHERE CAST(src.id AS TEXT) = NEW.entity_id\n                                     AND src.deleted = 0))));\nEND",
            "CREATE TRIGGER sync_log_prune_chat_dictionaries_hard\nAFTER DELETE ON chat_dictionaries\nBEGIN\n  DELETE FROM sync_log\n   WHERE entity = 'chat_dictionaries' AND entity_id = CAST(OLD.id AS TEXT);\nEND",
            "CREATE TRIGGER sync_log_prune_conversations\nAFTER INSERT ON sync_log\nWHEN NEW.entity = 'conversations'\nBEGIN\n  DELETE FROM sync_log\n   WHERE entity = 'conversations'\n     AND entity_id = NEW.entity_id\n     AND version < (\n         SELECT MAX(frontier.version) FROM sync_log AS frontier\n          WHERE frontier.entity = 'conversations'\n            AND frontier.entity_id = NEW.entity_id);\nEND",
            "CREATE TRIGGER sync_log_prune_conversations_hard\nAFTER DELETE ON conversations\nBEGIN\n  DELETE FROM sync_log\n   WHERE entity = 'conversations' AND entity_id = OLD.id;\nEND",
            "CREATE TRIGGER sync_log_prune_keyword_collections\nAFTER UPDATE ON keyword_collections\nWHEN NEW.version > 1\nBEGIN\n  DELETE FROM sync_log\n   WHERE entity = 'keyword_collections'\n     AND entity_id = CAST(NEW.id AS TEXT)\n     AND version < NEW.version;\nEND",
            "CREATE TRIGGER sync_log_prune_keyword_collections_hard\nAFTER DELETE ON keyword_collections\nBEGIN\n  DELETE FROM sync_log\n   WHERE entity = 'keyword_collections' AND entity_id = CAST(OLD.id AS TEXT);\nEND",
            "CREATE TRIGGER sync_log_prune_keywords\nAFTER UPDATE ON keywords\nWHEN NEW.version > 1\nBEGIN\n  DELETE FROM sync_log\n   WHERE entity = 'keywords'\n     AND entity_id = CAST(NEW.id AS TEXT)\n     AND version < NEW.version;\nEND",
            "CREATE TRIGGER sync_log_prune_keywords_hard\nAFTER DELETE ON keywords\nBEGIN\n  DELETE FROM sync_log\n   WHERE entity = 'keywords' AND entity_id = CAST(OLD.id AS TEXT);\nEND",
            "CREATE TRIGGER sync_log_prune_messages\nAFTER UPDATE ON messages\nWHEN NEW.version > 1\nBEGIN\n  DELETE FROM sync_log\n   WHERE entity = 'messages'\n     AND entity_id = NEW.id\n     AND version < (CASE WHEN NEW.deleted = 1\n                         THEN NEW.version\n                         ELSE NEW.version - 1 END);\nEND",
            "CREATE TRIGGER sync_log_prune_messages_hard\nAFTER DELETE ON messages\nBEGIN\n  DELETE FROM sync_log\n   WHERE entity = 'messages' AND entity_id = OLD.id;\nEND",
            "CREATE TRIGGER sync_log_prune_notes\nAFTER UPDATE ON notes\nWHEN NEW.version > 1\nBEGIN\n  DELETE FROM sync_log\n   WHERE entity = 'notes'\n     AND entity_id = NEW.id\n     AND version < NEW.version;\nEND",
            "CREATE TRIGGER sync_log_prune_notes_hard\nAFTER DELETE ON notes\nBEGIN\n  DELETE FROM sync_log\n   WHERE entity = 'notes' AND entity_id = OLD.id;\nEND",
            "CREATE TRIGGER sync_log_prune_world_book_entries\nAFTER INSERT ON sync_log\nWHEN NEW.entity = 'world_book_entries'\nBEGIN\n  DELETE FROM sync_log\n   WHERE entity = 'world_book_entries'\n     AND entity_id = NEW.entity_id\n     AND operation <> 'delete'\n     AND (change_id < NEW.change_id\n          OR NOT EXISTS (SELECT 1 FROM world_book_entries AS src\n                          WHERE CAST(src.id AS TEXT) = NEW.entity_id));\nEND",
            "CREATE TRIGGER sync_log_prune_world_book_entries_hard\nAFTER DELETE ON world_book_entries\nBEGIN\n  DELETE FROM sync_log\n   WHERE entity = 'world_book_entries'\n     AND entity_id = CAST(OLD.id AS TEXT)\n     AND operation <> 'delete';\nEND",
            "CREATE TRIGGER sync_log_prune_world_books\nAFTER INSERT ON sync_log\nWHEN NEW.entity = 'world_books'\nBEGIN\n  DELETE FROM sync_log\n   WHERE entity = 'world_books'\n     AND entity_id = NEW.entity_id\n     AND (version < NEW.version\n          OR (operation <> 'delete'\n              AND (change_id < NEW.change_id\n                   OR NOT EXISTS (SELECT 1 FROM world_books AS src\n                                   WHERE CAST(src.id AS TEXT) = NEW.entity_id\n                                     AND src.deleted = 0))));\nEND",
            "CREATE TRIGGER sync_log_prune_world_books_hard\nAFTER DELETE ON world_books\nBEGIN\n  DELETE FROM sync_log\n   WHERE entity = 'world_books' AND entity_id = CAST(OLD.id AS TEXT);\nEND",
            "CREATE TRIGGER topics_ad AFTER DELETE ON topics BEGIN\n    DELETE FROM topics_fts WHERE rowid = old.rowid;\nEND",
            "CREATE TRIGGER topics_ai AFTER INSERT ON topics BEGIN\n    INSERT INTO topics_fts(rowid, title, content) \n    VALUES (new.rowid, new.title, new.content);\nEND",
            "CREATE TRIGGER topics_au AFTER UPDATE ON topics BEGIN\n    DELETE FROM topics_fts WHERE rowid = old.rowid;\n    INSERT INTO topics_fts(rowid, title, content) \n    VALUES (new.rowid, new.title, new.content);\nEND",
            "CREATE TRIGGER update_subscription_filters_timestamp\n                    AFTER UPDATE ON subscription_filters\n                    BEGIN\n                        UPDATE subscription_filters SET updated_at = CURRENT_TIMESTAMP WHERE id = NEW.id;\n                    END",
            "CREATE TRIGGER update_subscription_items_timestamp\n            AFTER UPDATE ON subscription_items\n            BEGIN\n                UPDATE subscription_items SET updated_at = CURRENT_TIMESTAMP WHERE id = NEW.id;\n            END",
            "CREATE TRIGGER update_subscription_templates_timestamp\n            AFTER UPDATE ON subscription_templates\n            BEGIN\n                UPDATE subscription_templates SET updated_at = CURRENT_TIMESTAMP WHERE id = NEW.id;\n            END",
            "CREATE TRIGGER update_subscriptions_timestamp\n            AFTER UPDATE ON subscriptions\n            BEGIN\n                UPDATE subscriptions SET updated_at = CURRENT_TIMESTAMP WHERE id = NEW.id;\n            END",
            "CREATE TRIGGER update_watchlists_timestamp\n            AFTER UPDATE ON watchlists\n            BEGIN\n                UPDATE watchlists SET updated_at = CURRENT_TIMESTAMP WHERE id = NEW.id;\n            END",
            "CREATE TRIGGER world_book_entries_ad\nAFTER DELETE ON world_book_entries BEGIN\n  DELETE FROM world_book_entries_fts WHERE rowid = OLD.id;\nEND",
            "CREATE TRIGGER world_book_entries_ai\nAFTER INSERT ON world_book_entries BEGIN\n  INSERT INTO world_book_entries_fts(rowid, keys, content)\n  VALUES(NEW.id, NEW.keys, NEW.content);\nEND",
            "CREATE TRIGGER world_book_entries_au\nAFTER UPDATE ON world_book_entries BEGIN\n  INSERT INTO world_book_entries_fts(world_book_entries_fts, rowid, keys, content)\n  VALUES('delete', OLD.id, OLD.keys, OLD.content);\n  \n  INSERT INTO world_book_entries_fts(rowid, keys, content)\n  VALUES(NEW.id, NEW.keys, NEW.content);\nEND",
            "CREATE TRIGGER world_book_entries_sync_create\nAFTER INSERT ON world_book_entries BEGIN\n  INSERT INTO sync_log(entity, entity_id, operation, timestamp, client_id, version, payload)\n  VALUES('world_book_entries', CAST(NEW.id AS TEXT), 'create', NEW.last_modified,\n         (SELECT client_id FROM world_books WHERE id = NEW.world_book_id), 1,\n         json_object('id', NEW.id, 'world_book_id', NEW.world_book_id, 'keys', NEW.keys,\n                     'content', NEW.content, 'enabled', NEW.enabled, 'position', NEW.position,\n                     'insertion_order', NEW.insertion_order, 'priority', NEW.priority,\n                     'selective', NEW.selective, 'secondary_keys', NEW.secondary_keys,\n                     'case_sensitive', NEW.case_sensitive, 'regex', NEW.regex,\n                     'extensions', NEW.extensions,\n                     'created_at', NEW.created_at, 'last_modified', NEW.last_modified));\nEND",
            "CREATE TRIGGER world_book_entries_sync_delete\nAFTER DELETE ON world_book_entries BEGIN\n  INSERT INTO sync_log(entity, entity_id, operation, timestamp, client_id, version, payload)\n  VALUES('world_book_entries', CAST(OLD.id AS TEXT), 'delete', datetime('now'),\n         (SELECT client_id FROM world_books WHERE id = OLD.world_book_id), 1,\n         json_object('id', OLD.id, 'world_book_id', OLD.world_book_id));\nEND",
            "CREATE TRIGGER world_book_entries_sync_update\nAFTER UPDATE ON world_book_entries\nWHEN OLD.keys IS NOT NEW.keys OR\n     OLD.content IS NOT NEW.content OR\n     OLD.enabled IS NOT NEW.enabled OR\n     OLD.position IS NOT NEW.position OR\n     OLD.insertion_order IS NOT NEW.insertion_order OR\n     OLD.priority IS NOT NEW.priority OR\n     OLD.selective IS NOT NEW.selective OR\n     OLD.secondary_keys IS NOT NEW.secondary_keys OR\n     OLD.case_sensitive IS NOT NEW.case_sensitive OR\n     OLD.regex IS NOT NEW.regex OR\n     OLD.extensions IS NOT NEW.extensions\nBEGIN\n  INSERT INTO sync_log(entity, entity_id, operation, timestamp, client_id, version, payload)\n  VALUES('world_book_entries', CAST(NEW.id AS TEXT), 'update', NEW.last_modified,\n         (SELECT client_id FROM world_books WHERE id = NEW.world_book_id), 1,\n         json_object('id', NEW.id, 'world_book_id', NEW.world_book_id, 'keys', NEW.keys,\n                     'content', NEW.content, 'enabled', NEW.enabled, 'position', NEW.position,\n                     'insertion_order', NEW.insertion_order, 'priority', NEW.priority,\n                     'selective', NEW.selective, 'secondary_keys', NEW.secondary_keys,\n                     'case_sensitive', NEW.case_sensitive, 'regex', NEW.regex,\n                     'extensions', NEW.extensions,\n                     'created_at', NEW.created_at, 'last_modified', NEW.last_modified));\nEND",
            "CREATE TRIGGER world_books_ad\nAFTER DELETE ON world_books BEGIN\n  DELETE FROM world_books_fts WHERE rowid = OLD.id;\nEND",
            "CREATE TRIGGER world_books_ai\nAFTER INSERT ON world_books BEGIN\n  INSERT INTO world_books_fts(rowid, name, description)\n  VALUES(NEW.id, NEW.name, NEW.description);\nEND",
            "CREATE TRIGGER world_books_au\nAFTER UPDATE ON world_books BEGIN\n  INSERT INTO world_books_fts(world_books_fts, rowid, name, description)\n  SELECT 'delete', OLD.id, OLD.name, OLD.description\n  WHERE OLD.deleted = 0;\n\n  INSERT INTO world_books_fts(rowid, name, description)\n  SELECT NEW.id, NEW.name, NEW.description\n  WHERE NEW.deleted = 0;\nEND",
            "CREATE TRIGGER world_books_sync_create\nAFTER INSERT ON world_books BEGIN\n  INSERT INTO sync_log(entity, entity_id, operation, timestamp, client_id, version, payload)\n  VALUES('world_books', CAST(NEW.id AS TEXT), 'create', NEW.last_modified, NEW.client_id, NEW.version,\n         json_object('id', NEW.id, 'name', NEW.name, 'description', NEW.description,\n                     'scan_depth', NEW.scan_depth, 'token_budget', NEW.token_budget,\n                     'recursive_scanning', NEW.recursive_scanning, 'enabled', NEW.enabled,\n                     'created_at', NEW.created_at, 'last_modified', NEW.last_modified,\n                     'deleted', NEW.deleted, 'client_id', NEW.client_id, 'version', NEW.version));\nEND",
            "CREATE TRIGGER world_books_sync_delete\nAFTER UPDATE ON world_books\nWHEN OLD.deleted = 0 AND NEW.deleted = 1\nBEGIN\n  INSERT INTO sync_log(entity, entity_id, operation, timestamp, client_id, version, payload)\n  VALUES('world_books', CAST(NEW.id AS TEXT), 'delete', NEW.last_modified, NEW.client_id, NEW.version,\n         json_object('id', NEW.id, 'deleted', NEW.deleted, 'last_modified', NEW.last_modified,\n                     'version', NEW.version, 'client_id', NEW.client_id));\nEND",
            "CREATE TRIGGER world_books_sync_undelete\nAFTER UPDATE ON world_books\nWHEN OLD.deleted = 1 AND NEW.deleted = 0\nBEGIN\n  INSERT INTO sync_log(entity, entity_id, operation, timestamp, client_id, version, payload)\n  VALUES('world_books', CAST(NEW.id AS TEXT), 'update', NEW.last_modified, NEW.client_id, NEW.version,\n         json_object('id', NEW.id, 'name', NEW.name, 'description', NEW.description,\n                     'scan_depth', NEW.scan_depth, 'token_budget', NEW.token_budget,\n                     'recursive_scanning', NEW.recursive_scanning, 'enabled', NEW.enabled,\n                     'created_at', NEW.created_at, 'last_modified', NEW.last_modified,\n                     'deleted', NEW.deleted, 'client_id', NEW.client_id, 'version', NEW.version));\nEND",
            "CREATE TRIGGER world_books_sync_update\nAFTER UPDATE ON world_books\nWHEN OLD.deleted = NEW.deleted AND (\n     OLD.name IS NOT NEW.name OR\n     OLD.description IS NOT NEW.description OR\n     OLD.scan_depth IS NOT NEW.scan_depth OR\n     OLD.token_budget IS NOT NEW.token_budget OR\n     OLD.recursive_scanning IS NOT NEW.recursive_scanning OR\n     OLD.enabled IS NOT NEW.enabled OR\n     OLD.last_modified IS NOT NEW.last_modified OR\n     OLD.version IS NOT NEW.version)\nBEGIN\n  INSERT INTO sync_log(entity, entity_id, operation, timestamp, client_id, version, payload)\n  VALUES('world_books', CAST(NEW.id AS TEXT), 'update', NEW.last_modified, NEW.client_id, NEW.version,\n         json_object('id', NEW.id, 'name', NEW.name, 'description', NEW.description,\n                     'scan_depth', NEW.scan_depth, 'token_budget', NEW.token_budget,\n                     'recursive_scanning', NEW.recursive_scanning, 'enabled', NEW.enabled,\n                     'created_at', NEW.created_at, 'last_modified', NEW.last_modified,\n                     'deleted', NEW.deleted, 'client_id', NEW.client_id, 'version', NEW.version));\nEND",
            "CREATE VIEW visual_owner_bindings AS\n    SELECT id,persona_id,persona_revision,NULL AS buddy_id,NULL AS buddy_revision,\n           pack_id,active_version_id,status,created_at,updated_at,version\n      FROM persona_visual_bindings\n    UNION ALL\n    SELECT binding.id,NULL,0,binding.buddy_id,binding.buddy_revision,\n           binding.pack_id,binding.active_version_id,binding.status,\n           binding.created_at,binding.updated_at,binding.version\n      FROM buddy_visual_bindings AS binding JOIN buddy_profiles AS buddy ON buddy.id=binding.buddy_id\n     WHERE buddy.status='active' AND buddy.version=binding.buddy_revision",
        ),
    ),
)


def _briefing_relocation_authorizer(read_authorizer):
    """Permit only the installed locator update in a disposable candidate."""

    def authorize(action, first, second, database, source):
        if source is None and (
            action == sqlite3.SQLITE_TRANSACTION
            and database is None
            and first in {"BEGIN", "COMMIT", "ROLLBACK"}
            or action == sqlite3.SQLITE_UPDATE
            and database == "main"
            and (first, second) == ("briefing_audio", "file_path")
        ):
            return sqlite3.SQLITE_OK
        return read_authorizer(action, first, second, database, source)

    return authorize


class _SubscriptionsAdapter(_SQLiteDeclaration):
    @staticmethod
    def _article_rows(connection, profile, ready="status='ready'"):
        """Use only after this connection passes the installed catalog check."""
        from .subscriptions_schema import LISTENING_SCHEMA_VERSION

        if (
            connection.execute("SELECT MAX(version) FROM schema_version").fetchone()[0]
            < LISTENING_SCHEMA_VERSION
        ):
            return ()
        return connection.execute(
            "SELECT file_key,sha256,sample_rate,content_frames,file_frames,byte_size "
            f"FROM article_audio WHERE profile=? AND {ready} ORDER BY generation",
            (profile,),
        )

    def rebind_listening_profile(
        self,
        item: StorageItem,
        candidate: Path,
        mapping: Mapping[str, Path],
        *,
        aliases: tuple[StorageItem, ...] = (),
    ) -> None:
        """Rebind a reviewed selector and discard device-local custody on a private image."""
        from tldw_chatbook.DB.private_sqlite import open_recovery_validation
        from tldw_chatbook.Subscriptions.article_listening_models import (
            listening_profile_key,
        )
        from .subscriptions_schema import LISTENING_SCHEMA_VERSION

        profiles = {}
        unlinked = False
        for row in (item, *aliases):
            parts = row.logical_id.split(":")
            if (
                len(parts) != 3
                or parts[0] != "profile"
                or not parts[1]
                or parts[2] != self.owner_id
                or row.owner != self.owner_id
                or aliases
                and (
                    not item.shared_group
                    or row.shared_group != item.shared_group
                    or row.path != item.path
                )
            ):
                raise ValueError("listening_profile_mapping_required")
            source = parts[1]
            config_id = f"profile:{source}:config"
            if config_id not in row.dependencies:
                # A legacy archive declares no links; it is refused below only
                # if it holds listening rows that would need one.
                unlinked = True
                continue
            selector = mapping.get(config_id)
            if (
                not isinstance(selector, Path)
                or not selector.is_absolute()
                or ".." in selector.parts
            ):
                raise ValueError("listening_profile_mapping_required")
            profiles[source] = listening_profile_key(selector)
        if len(set(profiles.values())) != len(profiles):
            raise ValueError("listening_profile_collision")
        moves = [(source, target) for source, target in profiles.items() if source != target]
        with open_recovery_validation(
            self.owner_id, candidate, writable=True, with_restrictions=True
        ) as opened:
            connection, restrictions = opened

            def authorize(action, table, column, database, origin):
                if origin is None and (
                    action == sqlite3.SQLITE_TRANSACTION
                    and database is None
                    and table in {"BEGIN", "COMMIT", "ROLLBACK"}
                    or action == sqlite3.SQLITE_UPDATE
                    and database == "main"
                    and (table, column)
                    in {
                        ("listening_session", "profile"),
                        ("article_audio", "profile"),
                        ("article_audio", "custody_witness"),
                    }
                ):
                    return sqlite3.SQLITE_OK
                return restrictions.authorize(action, table, column, database, origin)

            connection.set_authorizer(authorize)
            with connection:
                connection.execute("BEGIN IMMEDIATE")
                issues = self._validate_catalog(connection)
                if issues:
                    raise ValueError(issues[0])
                if (
                    connection.execute(
                        "SELECT MAX(version) FROM schema_version"
                    ).fetchone()[0]
                    < LISTENING_SCHEMA_VERSION
                ):
                    return
                if (
                    unlinked
                    and connection.execute(
                        "SELECT 1 FROM listening_session UNION ALL "
                        "SELECT 1 FROM article_audio LIMIT 1"
                    ).fetchone()
                ):
                    raise ValueError("listening_profile_mapping_required")
                destinations = {target for _, target in moves}
                for target in destinations:
                    if connection.execute(
                        "SELECT 1 FROM listening_session WHERE profile=? UNION ALL "
                        "SELECT 1 FROM article_audio WHERE profile=? LIMIT 1",
                        (target, target),
                    ).fetchone():
                        raise ValueError("listening_profile_collision")
                for source, target in moves:
                    # Every destination was empty in both tables before any move.
                    # An overlapping source can now contain only newly moved rows.
                    if source in destinations:
                        continue
                    connection.execute(
                        "UPDATE listening_session SET profile=? WHERE profile=?",
                        (target, source),
                    )
                    connection.execute(
                        "UPDATE article_audio SET profile=? WHERE profile=?",
                        (target, source),
                    )
                # Every partition now lives in a different physical image, including
                # an imported copy restored under the original selector spelling.
                connection.execute(
                    "UPDATE article_audio SET custody_witness=NULL WHERE custody_witness IS NOT NULL"
                )
                if (
                    self._validate_catalog(connection)
                    or connection.execute("PRAGMA foreign_key_check").fetchone()
                ):
                    raise ValueError("invalid_listening_state")

    def _check_article_peers(
        self, connection, item, profile, candidates, topology=None
    ):
        """Match every included article payload to its profile's actual generation."""
        from tldw_chatbook.Backup_Recovery.storage_admission import (
            _consume_recovery_file,
        )
        from tldw_chatbook.Backup_Recovery.recovery_files import article_id

        source = item.logical_id.split(":")[1]
        root = article_id(source)
        keys = {key for key in candidates if key.startswith(root + "-")}
        if keys != {key for key in item.dependencies if key.startswith(root + "-")}:
            return ("dependency_unavailable",)
        if not keys:
            return ()
        if topology is not None and topology.get(root) != (root, None, "", "directory"):
            return ("dependency_unavailable",)
        from tldw_chatbook.Subscriptions.article_listening_models import AudioMetadata

        for name, *fields in self._article_rows(connection, profile):
            key = article_id(source, name)
            if key not in keys:
                continue
            if topology is not None and topology.get(key) != (root, root, name, "file"):
                return ("dependency_unavailable",)
            metadata = AudioMetadata(*fields)
            # Hash in pieces: one file can be 384 MiB. Playback checks the layout
            # of the WAV again before it opens an output.
            if _consume_recovery_file(
                "subscriptions.assets",
                candidates[key],
                max_bytes=metadata.byte_size,
                collect=False,
                digest=True,
                private=True,
            ) != (metadata.byte_size, metadata.sha256):
                raise ValueError("invalid_article_audio")
            keys.remove(key)
        return ("dependency_unavailable",) if keys else ()

    def schema_policy(self) -> SchemaPolicy:
        from .subscriptions_schema import migration

        return SchemaPolicy(
            self.owner_id,
            self.versions,
            self.schemas,
            tuple((version, version + 1, migration(version)) for version in (2, 3, 4)),
        )

    def relocate_restore(
        self, item: StorageItem, candidate: Path, mapping: Mapping[str, Path]
    ) -> None:
        """Relocate only completed rows through their original declared asset IDs."""
        from tldw_chatbook.Backup_Recovery.models import DiscoveryContext
        from tldw_chatbook.Backup_Recovery.recovery_files import _tree_member_id
        from tldw_chatbook.Backup_Recovery.sqlite_validation import _Restrictions
        from tldw_chatbook.DB.private_sqlite import open_recovery_validation

        parts = item.logical_id.split(":")
        if (
            item.owner != self.owner_id
            or len(parts) != 3
            or parts[0] != "profile"
            or parts[2] != self.owner_id
            or not parts[1]
        ):
            raise ValueError("briefing_audio_mapping_required")
        context = DiscoveryContext(Path("/historical-selector-not-opened"), parts[1])
        with (
            open_recovery_validation(
                self.owner_id, candidate, writable=True
            ) as connection,
            connection,
        ):
            restrictions = _Restrictions(connection)
            connection.set_authorizer(
                _briefing_relocation_authorizer(restrictions.authorize)
            )
            connection.execute("BEGIN IMMEDIATE")
            issues = self._validate_catalog(connection)
            if issues:
                raise ValueError(issues[0])
            updates = []
            for row_id, value in connection.execute(
                "SELECT id,file_path FROM briefing_audio WHERE status='complete'"
            ):
                if (
                    not isinstance(value, str)
                    or not Path(value).is_absolute()
                    or ".." in Path(value).parts
                ):
                    raise ValueError("briefing_audio_mapping_required")
                original = Path(value)
                key = _tree_member_id(
                    context, "subscriptions.assets", original.parent, original
                )
                selected = mapping.get(key)
                if (
                    key not in item.dependencies
                    or not isinstance(selected, Path)
                    or not selected.is_absolute()
                    or ".." in selected.parts
                    or selected.name != original.name
                ):
                    raise ValueError("briefing_audio_mapping_required")
                if str(selected) != value:
                    updates.append((str(selected), row_id))
            connection.executemany(
                "UPDATE briefing_audio SET file_path=? WHERE id=?", updates
            )

    def validate_restore_dependencies(
        self,
        item: StorageItem,
        candidate: Path,
        candidates: Mapping[str, Path],
        *,
        topology: Mapping[str, tuple[str, str | None, str, str]],
        selector: Path | None = None,
    ) -> tuple[str, ...]:
        """Bind relocated rows to the selected config and original finite topology.

        Archive and publication fingerprints check bytes; this hook checks the
        declared relationship and regular candidate, without opening source paths.
        """
        import tomllib

        from tldw_chatbook.Backup_Recovery.recovery_files import _RawDeclaration
        from tldw_chatbook.Backup_Recovery.storage_admission import _read_recovery_file
        from tldw_chatbook.DB.private_sqlite import open_recovery_validation
        from tldw_chatbook.Subscriptions.article_listening_models import listening_profile_key

        parts = item.logical_id.split(":")
        if (
            item.owner != self.owner_id
            or len(parts) != 3
            or parts[0] != "profile"
            or parts[2] != self.owner_id
            or not parts[1]
        ):
            return ("invalid_dependency_context",)
        try:
            with open_recovery_validation(
                self.owner_id, candidate, writable=False
            ) as connection:
                issues = self._validate_catalog(connection)
                if issues:
                    return issues
                article_issues = self._check_article_peers(
                    connection,
                    item,
                    listening_profile_key(selector)
                    if selector is not None
                    else parts[1],
                    candidates,
                    topology,
                )
                if article_issues:
                    return article_issues
                paths = tuple(
                    row[0]
                    for row in connection.execute(
                        "SELECT file_path FROM briefing_audio WHERE status='complete'"
                    )
                )
            if not paths:
                return ()
            config_key = f"profile:{parts[1]}:config"
            if config_key not in item.dependencies or config_key not in candidates:
                return ("dependency_unavailable",)
            config = tomllib.loads(
                _read_recovery_file(
                    "config", candidates[config_key], max_bytes=16 * 1024**2
                ).decode("utf-8")
            )
            root = user_data_dir(config) / "briefing_audio"
            prefix = f"profile:{parts[1]}:subscriptions.assets:"
            for value in paths:
                if (
                    not isinstance(value, str)
                    or not Path(value).is_absolute()
                    or ".." in Path(value).parts
                    or Path(value).parent != root
                ):
                    return ("dependency_unavailable",)
                matches = []
                for key in item.dependencies:
                    if not key.startswith(prefix) or key not in candidates:
                        continue
                    record = topology.get(key)
                    if record is None:
                        continue
                    root_id, parent_id, relative, kind = record
                    if (
                        kind == "file"
                        and not key.startswith(prefix + "article_audio")
                        and relative == Path(value).name
                        and parent_id == root_id
                        and root_id.startswith(prefix)
                        and topology.get(root_id) == (root_id, None, "", "directory")
                    ):
                        matches.append(key)
                if len(matches) != 1 or _RawDeclaration(
                    "subscriptions.assets"
                ).validate(candidates[matches[0]]):
                    return ("dependency_unavailable",)
            return ()
        except (OSError, ValueError, RuntimeError, sqlite3.Error):
            return ("dependency_unavailable",)

    def discover(self, config: Mapping[str, object]) -> tuple[StorageItem, ...]:
        from dataclasses import replace

        from tldw_chatbook.Backup_Recovery.recovery_files import (
            _tree_member_id,
            article_id,
            article_tree,
            unplayable_claim,
        )
        from tldw_chatbook.DB.private_sqlite import connect_private_sqlite

        item = super().discover(config)[0]
        if item.status != "included":
            return (item,)
        root = user_data_dir(config) / "briefing_audio"
        try:
            with closing(
                connect_private_sqlite(
                    "recovery.operations.subscriptions", item.path, read_only=True
                )
            ) as connection:
                connection.execute("BEGIN")
                if self._validate_catalog(connection):
                    return (replace(item, status="unsupported"),)
                profile = discovery_context(config).profile_id
                files = {
                    row.logical_id
                    for row in article_tree(
                        config, user_data_dir(config) / "article_audio"
                    )
                    if row.status == "included"
                }
                ready = {
                    article_id(profile, row[0])
                    for row in self._article_rows(connection, profile)
                }
                unplayable = {
                    unplayable_claim(profile, row[0])
                    for row in self._article_rows(connection, profile, "status<>'ready'")
                    if article_id(profile, row[0]) in files
                }
                paths = tuple(
                    row[0]
                    for row in connection.execute(
                        "SELECT file_path FROM briefing_audio WHERE status='complete'"
                    )
                )
            # The asset census joins these selector-specific claims after all
            # selected databases have reported their members of the physical tree.
            dependencies = [
                *item.dependencies, *sorted(files & ready), *sorted(unplayable)
            ]
            for value in paths:
                if (
                    not isinstance(value, str)
                    or Path(value).parent != root
                    or Path(value).name in ("", ".", "..")
                ):
                    return (replace(item, status="unsupported"),)
                dependencies.append(
                    _tree_member_id(
                        discovery_context(config),
                        "subscriptions.assets",
                        root,
                        Path(value),
                    )
                )
            return (replace(item, dependencies=tuple(dict.fromkeys(dependencies))),)
        except (OSError, ValueError, sqlite3.Error):
            return (replace(item, status="unavailable"),)

    def validate_dependencies(
        self, item: StorageItem, candidate: Path, candidates: Mapping[str, Path], *, staged=False
    ) -> tuple[str, ...]:
        from tldw_chatbook.Backup_Recovery.models import DiscoveryContext
        from tldw_chatbook.Backup_Recovery.recovery_files import (
            _RawDeclaration,
            _tree_member_id,
        )
        from tldw_chatbook.DB.private_sqlite import connect_private_sqlite, open_recovery_validation

        parts = item.logical_id.split(":")
        if (
            item.owner != self.owner_id
            or len(parts) != 3
            or parts[0] != "profile"
            or parts[2] != self.owner_id
            or not parts[1]
        ):
            return ("invalid_dependency_context",)
        context = DiscoveryContext(Path("/historical-selector-not-opened"), parts[1])
        try:
            with (
                open_recovery_validation(self.owner_id, candidate, writable=False)
                if staged
                else closing(
                    connect_private_sqlite(
                        "recovery.operations.subscriptions", candidate, read_only=True
                    )
                )
            ) as connection:
                issues = self._validate_catalog(connection)
                if issues:
                    return issues
                issues = self._check_article_peers(
                    connection, item, parts[1], candidates
                )
                if issues:
                    return issues
                for (value,) in connection.execute(
                    "SELECT file_path FROM briefing_audio WHERE status='complete'"
                ):
                    if (
                        not isinstance(value, str)
                        or not Path(value).is_absolute()
                        or ".." in Path(value).parts
                    ):
                        return ("dependency_unavailable",)
                    path = Path(value)
                    key = _tree_member_id(
                        context, "subscriptions.assets", path.parent, path
                    )
                    if (
                        key not in item.dependencies
                        or key not in candidates
                        or _RawDeclaration("subscriptions.assets").validate(
                            candidates[key]
                        )
                    ):
                        return ("dependency_unavailable",)
            return ()
        except (OSError, RuntimeError, ValueError, sqlite3.Error):
            return ("dependency_unavailable",)

    def _validate_catalog(self, connection: sqlite3.Connection) -> tuple[str, ...]:
        issues = _validate_sqlite(
            connection,
            self.versions,
            self.schemas,
            version_query="SELECT MAX(version) FROM schema_version",
        )
        if issues:
            return issues
        if connection.execute(
            "SELECT 1 FROM sqlite_schema WHERE name='db_schema_version'"
        ).fetchone():
            stamp = connection.execute(
                "SELECT version FROM db_schema_version WHERE schema_name='rag_char_chat_schema'"
            ).fetchone()
            actual = tuple(
                row[0]
                for row in connection.execute(
                    "SELECT sql FROM sqlite_schema WHERE sql IS NOT NULL ORDER BY type,name"
                )
            )
            if stamp not in _subscriptions_chachanotes_stamps(actual):
                return ("unsupported_schema_version",)
        from .subscriptions_schema import LISTENING_SCHEMA_VERSION, listening_issues

        if (
            connection.execute("SELECT MAX(version) FROM schema_version").fetchone()[0]
            >= LISTENING_SCHEMA_VERSION
        ):
            return listening_issues(connection)
        return ()

    def validate_restore(self, item: StorageItem, candidate: Path) -> tuple[str, ...]:
        """Inspect disposable bytes without caching them as immutable live sources."""
        from tldw_chatbook.DB.private_sqlite import open_recovery_validation

        if item.owner != self.owner_id:
            return ("invalid_dependency_context",)
        try:
            with open_recovery_validation(
                self.owner_id, candidate, writable=False
            ) as connection:
                return self._validate_catalog(connection)
        except (OSError, ValueError, sqlite3.Error):
            return ("operational_validation_unavailable",)

    def validate(self, candidate: Path) -> tuple[str, ...]:
        from tldw_chatbook.DB.private_sqlite import connect_private_sqlite

        try:
            with closing(
                connect_private_sqlite(
                    "recovery.operations.subscriptions", candidate, read_only=True
                )
            ) as connection:
                return self._validate_catalog(connection)
        except (OSError, ValueError, sqlite3.Error):
            return ("operational_validation_unavailable",)

    def capture(self, item: StorageItem, destination: Path, cancel: Event) -> None:
        from tldw_chatbook.DB.private_sqlite import copy_private_sqlite

        with _checked_capture(
            self.owner_id, item, destination, cancel, self.validate
        ) as guard:
            copy_private_sqlite(
                "recovery.operations.subscriptions",
                item.path,
                destination,
                progress_guard=guard,
            )


def recovery_adapters() -> tuple[OwnerAdapter, ...]:
    return (
        _WorkspacesAdapter(
            "db.workspaces",
            "workspaces_db_path",
            "tldw_chatbook_workspaces.db",
            (15, 14, 13, 12, 11, 10, 9, 8),
            _workspace_catalog()[0],
            (),
        ),
        _AgentRunsAdapter(
            "db.agent_runs",
            None,
            "agent_runs.db",
            (18, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31),
            (*_AGENT_RUNS_SCHEMA, *_LEGACY_WORKFLOW_SCHEMAS),
            ("db.chachanotes.primary",),
            optional_default=True,
        ),
        _SubscriptionsAdapter(
            "db.subscriptions",
            "subscriptions_db_path",
            "tldw_chatbook_subscriptions.db",
            (5, 4, 3, 2),
            _SUBSCRIPTIONS_SCHEMA,
            (),
        ),
    )


# ADR-219: exact constructor-captured v22 object deltas; all v18/v21 variants remain.
_AGENT_RUNS_V22_REMOVED = (
    "CREATE TABLE automatic_work_chains (\n    id TEXT PRIMARY KEY,\n    conversation_id TEXT NOT NULL,\n    root_submission_id TEXT NOT NULL UNIQUE,\n    limits_json TEXT NOT NULL,\n    status TEXT NOT NULL DEFAULT 'active'\n        CHECK (status IN ('active', 'paused', 'review_required')),\n    pause_reason TEXT,\n    created_at REAL NOT NULL,\n    started_at REAL,\n    deadline_at REAL,\n    clock_owner_id TEXT,\n    started_monotonic REAL,\n    last_observed_at REAL NOT NULL\n)",
    "CREATE TRIGGER automatic_chain_identity_immutable\nBEFORE UPDATE OF conversation_id, root_submission_id, limits_json ON automatic_work_chains\nWHEN OLD.conversation_id IS NOT NEW.conversation_id\n  OR OLD.root_submission_id IS NOT NEW.root_submission_id\n  OR OLD.limits_json IS NOT NEW.limits_json\nBEGIN SELECT RAISE(ABORT, 'automatic chain identity is immutable'); END",
)
_AGENT_RUNS_V22_ADDED = (
    "CREATE INDEX idx_automatic_chains_allowance_root\n    ON automatic_work_chains(allowance_root_chain_id)",
    "CREATE UNIQUE INDEX idx_automatic_chat_start_conversation_active\n    ON automatic_chat_start_attempts(conversation_id) WHERE state IN ('prepared', 'accepted')",
    "CREATE TABLE automatic_chat_start_attempts (\n    id TEXT PRIMARY KEY,\n    source_run_id TEXT NOT NULL REFERENCES agent_runs(id),\n    source_chain_id TEXT NOT NULL REFERENCES automatic_work_chains(id),\n    chain_id TEXT NOT NULL UNIQUE REFERENCES automatic_work_chains(id),\n    conversation_id TEXT NOT NULL,\n    session_id TEXT NOT NULL,\n    session_incarnation TEXT NOT NULL,\n    owner_id TEXT NOT NULL,\n    draft_revision INTEGER NOT NULL CHECK (typeof(draft_revision)='integer' AND draft_revision>=0),\n    context_epoch INTEGER NOT NULL CHECK (typeof(context_epoch)='integer' AND context_epoch>=0),\n    request_fingerprint TEXT NOT NULL CHECK (length(request_fingerprint)=64 AND request_fingerprint NOT GLOB '*[^0-9a-f]*'),\n    generation_reservation_id TEXT NOT NULL UNIQUE REFERENCES automatic_work_reservations(id),\n    state TEXT NOT NULL CHECK (state IN ('prepared', 'accepted', 'completed', 'aborted', 'review_required')),\n    created_at REAL NOT NULL,\n    accepted_at REAL,\n    completed_at REAL\n)",
    "CREATE TABLE automatic_work_chains (\n    id TEXT PRIMARY KEY,\n    conversation_id TEXT NOT NULL,\n    root_submission_id TEXT NOT NULL UNIQUE,\n    limits_json TEXT NOT NULL,\n    status TEXT NOT NULL DEFAULT 'active'\n        CHECK (status IN ('active', 'paused', 'review_required')),\n    pause_reason TEXT,\n    created_at REAL NOT NULL,\n    started_at REAL,\n    deadline_at REAL,\n    clock_owner_id TEXT,\n    started_monotonic REAL,\n    last_observed_at REAL NOT NULL\n, allowance_root_chain_id TEXT REFERENCES automatic_work_chains(id))",
    "CREATE TRIGGER automatic_chain_identity_immutable\nBEFORE UPDATE OF id, conversation_id, root_submission_id, limits_json, allowance_root_chain_id ON automatic_work_chains\nWHEN OLD.id IS NOT NEW.id\n  OR OLD.allowance_root_chain_id IS NOT NEW.allowance_root_chain_id\n  OR OLD.conversation_id IS NOT NEW.conversation_id\n  OR OLD.root_submission_id IS NOT NEW.root_submission_id\n  OR OLD.limits_json IS NOT NEW.limits_json\nBEGIN SELECT RAISE(ABORT, 'automatic chain identity is immutable'); END",
    "CREATE TRIGGER automatic_chain_root_insert\nBEFORE INSERT ON automatic_work_chains\nWHEN NEW.allowance_root_chain_id IS NOT NULL\nAND (NEW.id=NEW.allowance_root_chain_id OR NOT EXISTS (\n    SELECT 1 FROM automatic_work_chains WHERE id=NEW.allowance_root_chain_id\n    AND allowance_root_chain_id IS NULL))\nBEGIN SELECT RAISE(ABORT, 'automatic allowance must name a direct root'); END",
    "CREATE TRIGGER automatic_chain_root_update\nBEFORE UPDATE OF allowance_root_chain_id ON automatic_work_chains\nWHEN NEW.allowance_root_chain_id IS NOT NULL\nAND (NEW.id=NEW.allowance_root_chain_id OR NOT EXISTS (\n    SELECT 1 FROM automatic_work_chains WHERE id=NEW.allowance_root_chain_id\n    AND allowance_root_chain_id IS NULL))\nBEGIN SELECT RAISE(ABORT, 'automatic allowance must name a direct root'); END",
    "CREATE TRIGGER automatic_chat_start_identity_immutable\nBEFORE UPDATE OF id, source_run_id, source_chain_id, chain_id, conversation_id,\n    session_id, session_incarnation, owner_id, draft_revision, context_epoch,\n    request_fingerprint, generation_reservation_id ON automatic_chat_start_attempts\nWHEN OLD.id IS NOT NEW.id OR OLD.source_run_id IS NOT NEW.source_run_id\n  OR OLD.source_chain_id IS NOT NEW.source_chain_id OR OLD.chain_id IS NOT NEW.chain_id\n  OR OLD.conversation_id IS NOT NEW.conversation_id OR OLD.session_id IS NOT NEW.session_id\n  OR OLD.session_incarnation IS NOT NEW.session_incarnation OR OLD.owner_id IS NOT NEW.owner_id\n  OR OLD.draft_revision IS NOT NEW.draft_revision OR OLD.context_epoch IS NOT NEW.context_epoch\n  OR OLD.request_fingerprint IS NOT NEW.request_fingerprint\n  OR OLD.generation_reservation_id IS NOT NEW.generation_reservation_id\nBEGIN SELECT RAISE(ABORT, 'chat start identity is immutable'); END",
)


def _agent_runs_v22_catalog(schema):
    import re

    def catalog_key(sql):
        match = re.match(
            r'CREATE (?:UNIQUE |VIRTUAL )?(INDEX|TABLE|TRIGGER) (?:IF NOT EXISTS )?["`]?([^"` (]+)',
            sql,
        )
        assert match is not None
        return match[1].lower(), match[2]

    unchanged = tuple(sql for sql in schema if sql not in _AGENT_RUNS_V22_REMOVED)
    return tuple(sorted(unchanged + _AGENT_RUNS_V22_ADDED, key=catalog_key))


_AGENT_RUNS_SCHEMA += tuple(
    (22, _agent_runs_v22_catalog(schema))
    for version, schema in _AGENT_RUNS_SCHEMA
    if version == 21
)
_SUBSCRIPTIONS_V76_REPLACEMENTS = {
    "CREATE INDEX idx_console_dispatch_checkpoints_user_message\n  ON console_dispatch_checkpoints(user_message_id)": "CREATE INDEX idx_console_dispatch_checkpoints_user_message\n    ON console_dispatch_checkpoints(user_message_id)",
    "CREATE TABLE console_dispatch_checkpoints (\n    assistant_message_id TEXT PRIMARY KEY\n        REFERENCES messages(id) ON DELETE CASCADE,\n    user_message_id TEXT NOT NULL\n        REFERENCES messages(id) ON DELETE CASCADE,\n    conversation_id TEXT NOT NULL\n        REFERENCES conversations(id) ON DELETE CASCADE,\n    schema_version INTEGER NOT NULL DEFAULT 1\n        CHECK(schema_version > 0),\n    preparation_id TEXT NOT NULL UNIQUE,\n    attempt_id TEXT NOT NULL,\n    state TEXT NOT NULL\n        CHECK(state IN ('accepted', 'dispatch_started')),\n    checkpoint_revision INTEGER NOT NULL DEFAULT 1\n        CHECK(checkpoint_revision > 0),\n    user_message_version INTEGER NOT NULL\n        CHECK(user_message_version > 0),\n    assistant_message_version INTEGER NOT NULL\n        CHECK(assistant_message_version > 0),\n    origin TEXT NOT NULL CHECK(origin IN ('manual', 'queued')),\n    queue_entry_id TEXT,\n    frozen_authority_json TEXT NOT NULL,\n    resolved_destination_json TEXT NOT NULL,\n    reconstructability_json TEXT NOT NULL,\n    created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,\n    updated_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP\n)": "CREATE TABLE \"console_dispatch_checkpoints\" (\n    assistant_message_id TEXT PRIMARY KEY\n        REFERENCES messages(id) ON DELETE CASCADE,\n    user_message_id TEXT NOT NULL\n        REFERENCES messages(id) ON DELETE CASCADE,\n    conversation_id TEXT NOT NULL\n        REFERENCES conversations(id) ON DELETE CASCADE,\n    schema_version INTEGER NOT NULL DEFAULT 1\n        CHECK(schema_version > 0),\n    preparation_id TEXT NOT NULL UNIQUE,\n    attempt_id TEXT NOT NULL,\n    state TEXT NOT NULL\n        CHECK(state IN ('accepted', 'dispatch_started')),\n    checkpoint_revision INTEGER NOT NULL DEFAULT 1\n        CHECK(checkpoint_revision > 0),\n    user_message_version INTEGER NOT NULL\n        CHECK(user_message_version > 0),\n    assistant_message_version INTEGER NOT NULL\n        CHECK(assistant_message_version > 0),\n    origin TEXT NOT NULL CHECK(origin IN ('manual', 'queued', 'agent_chat_start')),\n    queue_entry_id TEXT,\n    agent_chat_start_attempt_id TEXT UNIQUE,\n    frozen_authority_json TEXT NOT NULL,\n    resolved_destination_json TEXT NOT NULL,\n    reconstructability_json TEXT NOT NULL,\n    created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,\n    updated_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,\n    CHECK ((origin = 'queued' AND queue_entry_id IS NOT NULL)\n        OR (origin IN ('manual', 'agent_chat_start') AND queue_entry_id IS NULL)),\n    CHECK ((origin = 'agent_chat_start' AND agent_chat_start_attempt_id IS NOT NULL\n            AND length(agent_chat_start_attempt_id) BETWEEN 1 AND 200)\n        OR (origin IN ('manual', 'queued') AND agent_chat_start_attempt_id IS NULL))\n)",
}
_SUBSCRIPTIONS_V76_SCHEMA = tuple(
    _SUBSCRIPTIONS_V76_REPLACEMENTS.get(sql, sql) for sql in _SUBSCRIPTIONS_SCHEMA[1][1]
)
# Qualified shared-file constructor catalogs; these are not primary-owner policies.
from .recovery_core_schema import (
    _CHAT_DICTIONARIES_INITIAL_TRIGGER,
    _CHAT_DICTIONARIES_UPDATED_TRIGGER,
    _CHACHANOTES_V77_QUEUE_CHECK,
)

_SUBSCRIPTIONS_NATIVE_RECEIPT_SCHEMAS = (
    _SUBSCRIPTIONS_V76_SCHEMA,
    tuple(
        _CHAT_DICTIONARIES_UPDATED_TRIGGER
        if sql == _CHAT_DICTIONARIES_INITIAL_TRIGGER
        else sql
        for sql in _SUBSCRIPTIONS_V76_SCHEMA
    ),
)
_SUBSCRIPTIONS_SHIPPED_CHACHANOTES_SCHEMAS = (
    _SUBSCRIPTIONS_SCHEMA[1][1],
    tuple(
        _CHAT_DICTIONARIES_UPDATED_TRIGGER
        if sql == _CHAT_DICTIONARIES_INITIAL_TRIGGER
        else sql
        for sql in _SUBSCRIPTIONS_SCHEMA[1][1]
    ),
)
_SUBSCRIPTIONS_REPAIRED_RECEIPT_SCHEMAS = tuple(
    tuple(
        sql.replace(
            _CHACHANOTES_V77_QUEUE_CHECK,
            "CHECK (origin != 'agent_chat_start' OR queue_entry_id IS NULL)",
        )
        for sql in schema
    )
    for schema in _SUBSCRIPTIONS_NATIVE_RECEIPT_SCHEMAS
)
_SUBSCRIPTIONS_V77_SCHEMA = _SUBSCRIPTIONS_REPAIRED_RECEIPT_SCHEMAS[0]
_SUBSCRIPTIONS_SCHEMA += tuple(
    (2, schema)
    for schema in _SUBSCRIPTIONS_REPAIRED_RECEIPT_SCHEMAS
    + _SUBSCRIPTIONS_NATIVE_RECEIPT_SCHEMAS
    + _SUBSCRIPTIONS_SHIPPED_CHACHANOTES_SCHEMAS[1:]
)
# task-34399: the subscriptions constructor now also creates
# idx_subscriptions_source (the exact-source lookups otherwise full-scan the
# subscriptions table during OPML dedupe). Freshly created v2 catalogs carry
# the index at its sorted catalog position; catalogs created before the index
# remain the exact captured alternative above. Appended, never inserted:
# _SUBSCRIPTIONS_SCHEMA[0] and [1] stay the captured plain and shipped
# chachanotes catalogs that the stamp groups below select by identity.
_SUBSCRIPTIONS_V2_SOURCE_INDEX_SCHEMA = list(_SUBSCRIPTIONS_SCHEMA[0][1])
_SUBSCRIPTIONS_V2_SOURCE_INDEX_SCHEMA.insert(
    _SUBSCRIPTIONS_V2_SOURCE_INDEX_SCHEMA.index(
        "CREATE INDEX idx_subscriptions_tags ON subscriptions(tags)"
    ),
    "CREATE INDEX idx_subscriptions_source ON subscriptions(source)",
)
_SUBSCRIPTIONS_SCHEMA += ((2, tuple(_SUBSCRIPTIONS_V2_SOURCE_INDEX_SCHEMA)),)


def _subscriptions_chachanotes_stamps(schema):
    """Return embedded stamps for a matched complete Subscription catalog."""
    schema = _SUBSCRIPTIONS_LISTENING_PREDECESSORS.get(schema, schema)
    schema = _SUBSCRIPTIONS_CLOCK_PREDECESSORS.get(schema, schema)
    schema = without_note_graph(schema)
    if schema in _SUBSCRIPTIONS_MERGED_V99_SCHEMAS:
        return ((99,),)
    if schema in _SUBSCRIPTIONS_MERGED_V100_SCHEMAS:
        return ((100,),)
    if schema in _SUBSCRIPTIONS_MERGED_V98_SCHEMAS:
        return ((98,),)
    for version, variants in _SUBSCRIPTIONS_CHECKPOINT_SCHEMAS.items():
        if schema in variants:
            return ((version,),)
    if schema in _SUBSCRIPTIONS_TOOL_OVERRIDES_V92_SCHEMAS:
        return ((92,),)
    if schema in _SUBSCRIPTIONS_SEQUENCE_LINEAGE_V91_SCHEMAS:
        return ((91,),)
    if schema in _SUBSCRIPTIONS_TRACE_CALL_RUN_INDEX_V90_SCHEMAS:
        return ((90,),)
    if schema in _SUBSCRIPTIONS_RESPONSE_REVISION_DROP_V89_SCHEMAS:
        return ((89,),)
    if schema in _SUBSCRIPTIONS_LOCATOR_INDEXES_V88_SCHEMAS:
        return ((88,),)
    if schema in _SUBSCRIPTIONS_CHILD_SEGMENTS_V87_SCHEMAS:
        return ((87,),)
    if schema in _SUBSCRIPTIONS_MIXINS_V86_SCHEMAS:
        return ((86,),)
    if schema in _SUBSCRIPTIONS_ARCHIVE_V85_SCHEMAS:
        return ((85,),)
    if schema in _SUBSCRIPTIONS_REGIONS_V84_SCHEMAS:
        return ((84,),)
    if schema in _SUBSCRIPTIONS_PORTRAIT_V83_SCHEMAS:
        return ((83,),)
    if schema in _SUBSCRIPTIONS_CANVAS_V82_SCHEMAS:
        return ((82,),)
    if schema in _SUBSCRIPTIONS_CANVAS_V81_SCHEMAS:
        return ((81,),)
    if schema in _SUBSCRIPTIONS_BROWSE_ORDER_SCHEMAS:
        return ((80,),)
    if schema in _SUBSCRIPTIONS_SARGABLE_SCHEMAS:
        return ((79,),)
    if schema in _SUBSCRIPTIONS_FLEET_PROGRESS_SCHEMAS:
        return ((78,),)
    if schema in _SUBSCRIPTIONS_REPAIRED_RECEIPT_SCHEMAS:
        return ((77,),)
    if schema in _SUBSCRIPTIONS_NATIVE_RECEIPT_SCHEMAS:
        return ((76,), (77,))
    if schema in _SUBSCRIPTIONS_SHIPPED_CHACHANOTES_SCHEMAS:
        return ((75,), (76,))
    return ()


_AGENT_RUNS_V22_FRESH_CHAIN = "CREATE TABLE automatic_work_chains (\n    id TEXT PRIMARY KEY,\n    conversation_id TEXT NOT NULL,\n    root_submission_id TEXT NOT NULL UNIQUE,\n    limits_json TEXT NOT NULL,\n    status TEXT NOT NULL DEFAULT 'active'\n        CHECK (status IN ('active', 'paused', 'review_required')),\n    pause_reason TEXT,\n    created_at REAL NOT NULL,\n    started_at REAL,\n    deadline_at REAL,\n    clock_owner_id TEXT,\n    started_monotonic REAL,\n    last_observed_at REAL NOT NULL,\n    allowance_root_chain_id TEXT REFERENCES automatic_work_chains(id)\n)"
_AGENT_RUNS_SCHEMA += (
    (
        22,
        tuple(
            _AGENT_RUNS_V22_FRESH_CHAIN
            if sql.startswith("CREATE TABLE automatic_work_chains ")
            else sql
            for sql in next(
                schema for version, schema in _AGENT_RUNS_SCHEMA if version == 22
            )
        ),
    ),
)


# ADR-219: fixed installed v21→v22 SQL; only disposable candidates migrate.
_AGENT_RUNS_MIGRATION_21_22 = (
    "ALTER TABLE automatic_work_chains ADD COLUMN allowance_root_chain_id TEXT REFERENCES automatic_work_chains(id)",
    "DROP TRIGGER IF EXISTS automatic_chain_identity_immutable",
    "CREATE TRIGGER IF NOT EXISTS automatic_chain_identity_immutable\nBEFORE UPDATE OF id, conversation_id, root_submission_id, limits_json, allowance_root_chain_id ON automatic_work_chains\nWHEN OLD.id IS NOT NEW.id\n  OR OLD.allowance_root_chain_id IS NOT NEW.allowance_root_chain_id\n  OR OLD.conversation_id IS NOT NEW.conversation_id\n  OR OLD.root_submission_id IS NOT NEW.root_submission_id\n  OR OLD.limits_json IS NOT NEW.limits_json\nBEGIN SELECT RAISE(ABORT, 'automatic chain identity is immutable'); END",
    "CREATE INDEX IF NOT EXISTS idx_automatic_chains_allowance_root\n    ON automatic_work_chains(allowance_root_chain_id)",
    "CREATE TRIGGER IF NOT EXISTS automatic_chain_root_insert\nBEFORE INSERT ON automatic_work_chains\nWHEN NEW.allowance_root_chain_id IS NOT NULL\nAND (NEW.id=NEW.allowance_root_chain_id OR NOT EXISTS (\n    SELECT 1 FROM automatic_work_chains WHERE id=NEW.allowance_root_chain_id\n    AND allowance_root_chain_id IS NULL))\nBEGIN SELECT RAISE(ABORT, 'automatic allowance must name a direct root'); END",
    "CREATE TRIGGER IF NOT EXISTS automatic_chain_root_update\nBEFORE UPDATE OF allowance_root_chain_id ON automatic_work_chains\nWHEN NEW.allowance_root_chain_id IS NOT NULL\nAND (NEW.id=NEW.allowance_root_chain_id OR NOT EXISTS (\n    SELECT 1 FROM automatic_work_chains WHERE id=NEW.allowance_root_chain_id\n    AND allowance_root_chain_id IS NULL))\nBEGIN SELECT RAISE(ABORT, 'automatic allowance must name a direct root'); END",
    "CREATE TABLE IF NOT EXISTS automatic_chat_start_attempts (\n    id TEXT PRIMARY KEY,\n    source_run_id TEXT NOT NULL REFERENCES agent_runs(id),\n    source_chain_id TEXT NOT NULL REFERENCES automatic_work_chains(id),\n    chain_id TEXT NOT NULL UNIQUE REFERENCES automatic_work_chains(id),\n    conversation_id TEXT NOT NULL,\n    session_id TEXT NOT NULL,\n    session_incarnation TEXT NOT NULL,\n    owner_id TEXT NOT NULL,\n    draft_revision INTEGER NOT NULL CHECK (typeof(draft_revision)='integer' AND draft_revision>=0),\n    context_epoch INTEGER NOT NULL CHECK (typeof(context_epoch)='integer' AND context_epoch>=0),\n    request_fingerprint TEXT NOT NULL CHECK (length(request_fingerprint)=64 AND request_fingerprint NOT GLOB '*[^0-9a-f]*'),\n    generation_reservation_id TEXT NOT NULL UNIQUE REFERENCES automatic_work_reservations(id),\n    state TEXT NOT NULL CHECK (state IN ('prepared', 'accepted', 'completed', 'aborted', 'review_required')),\n    created_at REAL NOT NULL,\n    accepted_at REAL,\n    completed_at REAL\n)",
    "CREATE UNIQUE INDEX IF NOT EXISTS idx_automatic_chat_start_conversation_active\n    ON automatic_chat_start_attempts(conversation_id) WHERE state IN ('prepared', 'accepted')",
    "CREATE TRIGGER IF NOT EXISTS automatic_chat_start_identity_immutable\nBEFORE UPDATE OF id, source_run_id, source_chain_id, chain_id, conversation_id,\n    session_id, session_incarnation, owner_id, draft_revision, context_epoch,\n    request_fingerprint, generation_reservation_id ON automatic_chat_start_attempts\nWHEN OLD.id IS NOT NEW.id OR OLD.source_run_id IS NOT NEW.source_run_id\n  OR OLD.source_chain_id IS NOT NEW.source_chain_id OR OLD.chain_id IS NOT NEW.chain_id\n  OR OLD.conversation_id IS NOT NEW.conversation_id OR OLD.session_id IS NOT NEW.session_id\n  OR OLD.session_incarnation IS NOT NEW.session_incarnation OR OLD.owner_id IS NOT NEW.owner_id\n  OR OLD.draft_revision IS NOT NEW.draft_revision OR OLD.context_epoch IS NOT NEW.context_epoch\n  OR OLD.request_fingerprint IS NOT NEW.request_fingerprint\n  OR OLD.generation_reservation_id IS NOT NEW.generation_reservation_id\nBEGIN SELECT RAISE(ABORT, 'chat start identity is immutable'); END",
    "INSERT OR IGNORE INTO schema_version (version) VALUES (22)",
)


# ADR-199/200 follow exact shipped native v22, including its fresh-chain variant.
_AGENT_RUNS_V23_WAKE_TABLES = (
    "CREATE TABLE automatic_wake_attempts (\n    id TEXT PRIMARY KEY,\n    chain_id TEXT NOT NULL REFERENCES automatic_work_chains(id),\n    conversation_id TEXT NOT NULL,\n    session_id TEXT NOT NULL,\n    owner_id TEXT NOT NULL,\n    generation_reservation_id TEXT NOT NULL UNIQUE REFERENCES automatic_work_reservations(id),\n    run_ids_json TEXT NOT NULL,\n    cause TEXT NOT NULL DEFAULT 'completion' CHECK (cause IN ('completion', 'progress', 'mixed')),\n    message_ids_json TEXT NOT NULL DEFAULT '[]',\n    state TEXT NOT NULL CHECK (state IN ('prepared', 'accepted', 'completed', 'aborted', 'review_required')),\n    created_at REAL NOT NULL,\n    accepted_at REAL,\n    completed_at REAL\n)",
    "CREATE TABLE automatic_wake_attempts (\n    id TEXT PRIMARY KEY,\n    chain_id TEXT NOT NULL REFERENCES automatic_work_chains(id),\n    conversation_id TEXT NOT NULL,\n    session_id TEXT NOT NULL,\n    owner_id TEXT NOT NULL,\n    generation_reservation_id TEXT NOT NULL UNIQUE REFERENCES automatic_work_reservations(id),\n    run_ids_json TEXT NOT NULL,\n    state TEXT NOT NULL CHECK (state IN ('prepared', 'accepted', 'completed', 'aborted', 'review_required')),\n    created_at REAL NOT NULL,\n    accepted_at REAL,\n    completed_at REAL\n, cause TEXT NOT NULL DEFAULT 'completion' CHECK (cause IN ('completion', 'progress', 'mixed')), message_ids_json TEXT NOT NULL DEFAULT '[]')",
)
_AGENT_RUNS_V23_PROGRESS_TABLE = "CREATE TABLE automatic_progress_wake_claims (\n    message_id TEXT PRIMARY KEY,\n    source_run_id TEXT NOT NULL REFERENCES agent_runs(id),\n    attempt_id TEXT NOT NULL REFERENCES automatic_wake_attempts(id)\n)"
_AGENT_RUNS_V23_PROGRESS_INDEX = "CREATE INDEX idx_automatic_progress_claims_attempt\n    ON automatic_progress_wake_claims(attempt_id)"
_AGENT_RUNS_V23_FRESH_TABLES = (
    "CREATE TABLE agent_definitions (\n                    id TEXT PRIMARY KEY,\n                    name TEXT NOT NULL,\n                    description TEXT NOT NULL DEFAULT '',\n                    instructions TEXT NOT NULL DEFAULT '',\n                    tool_allowlist TEXT NOT NULL DEFAULT '[]',\n                    model TEXT NOT NULL DEFAULT '',\n                    -- v21 (ADR-344, TASK-32477): preset routing -- the\n                    -- provider this definition pins ('' = inherit the\n                    -- caller's provider at spawn) and its sampling-param\n                    -- overrides as a JSON object string ('{}' = none).\n                    provider TEXT NOT NULL DEFAULT '',\n                    params_json TEXT NOT NULL DEFAULT '{}',\n                    fallback_models_json TEXT NOT NULL DEFAULT '[]',\n                    enabled INTEGER NOT NULL DEFAULT 1,\n                    max_wall_seconds REAL,\n                    deleted INTEGER NOT NULL DEFAULT 0,\n                    created_at TEXT NOT NULL,\n                    updated_at TEXT NOT NULL\n                )",
    "CREATE TABLE agent_runs (\n                    id TEXT PRIMARY KEY,\n                    conversation_id TEXT NOT NULL,\n                    parent_run_id TEXT,\n                    agent_kind TEXT NOT NULL,\n                    task TEXT,\n                    status TEXT NOT NULL,\n                    steps TEXT NOT NULL DEFAULT '[]',\n                    result TEXT,\n                    budget TEXT,\n                    created_at TEXT NOT NULL,\n                    updated_at TEXT NOT NULL,\n                    assistant_message_id TEXT,\n                    agent_definition TEXT,\n                    definition_fingerprint TEXT,\n                    wake_delivered_at TEXT,\n                    -- v11 (fleet PR3b Task 4, spec SS6): when this run is\n                    -- a CONTINUATION of a finished sub-agent -- a NEW run\n                    -- seeded from the old one's retained in-memory\n                    -- transcript via send_to_agent -- this records the\n                    -- run it resumed from. NULL for every ordinary run.\n                    -- Lineage only: parent_run_id still points at the\n                    -- RESUMING turn's primary, never at the old run.\n                    resumed_from_run_id TEXT,\n                    -- v14 (ADR-080): the stable parent Trace event that\n                    -- caused this run to exist. NULL for primary and\n                    -- legacy runs whose precise cause was not captured.\n                    spawn_event_id TEXT,\n                    budget_tokens INTEGER CHECK (\n                        budget_tokens IS NULL OR\n                        (typeof(budget_tokens) = 'integer' AND budget_tokens >= 0)\n                    ),\n                    -- v21 (ADR-344, TASK-32477; planned as v16, renumbered\n                    -- past dev's v16-v20 via #2641 and #2665): the\n                    -- resolved-target snapshot -- where this run's agent\n                    -- ACTUALLY went after preset routing resolved\n                    -- (provider, model, base_url, and the merged params as\n                    -- a raw JSON object string). Written once at spawn\n                    -- (Task 6); read back verbatim on resume/continuation\n                    -- (Task 8). NULL for every pre-v21 row and for runs\n                    -- spawned without routing resolution.\n                    resolved_provider TEXT,\n                    resolved_model TEXT,\n                    resolved_base_url TEXT,\n                    resolved_params_json TEXT,\n                    fallback_targets_json TEXT,\n                    active_fallback_index INTEGER NOT NULL DEFAULT 0\n                , work_chain_id TEXT REFERENCES automatic_work_chains(id))",
)


def _agent_runs_v23_catalog(catalog):
    """Freeze the installed ALTER deltas without changing native v22 objects."""
    rows = []
    for item in catalog:
        if item.startswith("CREATE TABLE agent_definitions "):
            rows.append(
                item[:-1] + ", fallback_models_json TEXT NOT NULL DEFAULT '[]')"
            )
        elif item.startswith("CREATE TABLE agent_runs "):
            rows.append(
                item[:-1]
                + ", fallback_targets_json TEXT, active_fallback_index INTEGER NOT NULL DEFAULT 0)"
            )
        elif item.startswith("CREATE TABLE automatic_wake_attempts "):
            rows.extend(
                (_AGENT_RUNS_V23_PROGRESS_TABLE, _AGENT_RUNS_V23_WAKE_TABLES[1])
            )
        else:
            rows.append(item)
            if item.startswith("CREATE INDEX idx_automatic_claims_attempt"):
                rows.append(_AGENT_RUNS_V23_PROGRESS_INDEX)
    return tuple(rows)


_AGENT_RUNS_SCHEMA += tuple(
    (23, _agent_runs_v23_catalog(catalog))
    for version, catalog in _AGENT_RUNS_SCHEMA
    if version == 22
)
_AGENT_RUNS_SCHEMA += (
    (
        23,
        tuple(
            _AGENT_RUNS_V23_FRESH_TABLES[0]
            if item.startswith("CREATE TABLE agent_definitions ")
            else _AGENT_RUNS_V23_FRESH_TABLES[1]
            if item.startswith("CREATE TABLE agent_runs ")
            else _AGENT_RUNS_V23_WAKE_TABLES[0]
            if item.startswith("CREATE TABLE automatic_wake_attempts ")
            else item
            for item in _agent_runs_v23_catalog(
                next(
                    catalog
                    for version, catalog in _AGENT_RUNS_SCHEMA
                    if version == 22 and _AGENT_RUNS_V22_FRESH_CHAIN in catalog
                )
            )
        ),
    ),
)
_AGENT_RUNS_MIGRATION_22_23 = (
    "ALTER TABLE agent_definitions ADD COLUMN fallback_models_json TEXT NOT NULL DEFAULT '[]'",
    "ALTER TABLE agent_runs ADD COLUMN fallback_targets_json TEXT",
    "ALTER TABLE agent_runs ADD COLUMN active_fallback_index INTEGER NOT NULL DEFAULT 0",
    "ALTER TABLE automatic_wake_attempts ADD COLUMN cause TEXT NOT NULL DEFAULT 'completion' CHECK (cause IN ('completion', 'progress', 'mixed'))",
    "ALTER TABLE automatic_wake_attempts ADD COLUMN message_ids_json TEXT NOT NULL DEFAULT '[]'",
    _AGENT_RUNS_V23_PROGRESS_TABLE,
    _AGENT_RUNS_V23_PROGRESS_INDEX,
    "INSERT INTO schema_version (version) VALUES (23)",
)

from .recovery_core_schema import (
    _browse_order_catalog,
    _fleet_progress_catalog,
    _sargable_catalog,
)

_SUBSCRIPTIONS_FLEET_PROGRESS_SCHEMAS = tuple(
    _fleet_progress_catalog(schema)
    for schema in _SUBSCRIPTIONS_REPAIRED_RECEIPT_SCHEMAS
    + _SUBSCRIPTIONS_NATIVE_RECEIPT_SCHEMAS
)
_SUBSCRIPTIONS_SCHEMA += tuple(
    (2, schema) for schema in _SUBSCRIPTIONS_FLEET_PROGRESS_SCHEMAS
)
# ADR-224: hybrid shared-file catalogs whose ChaChaNotes side migrated to
# the v79 sargable indexes (stamp 79).
_SUBSCRIPTIONS_SARGABLE_SCHEMAS = tuple(
    _sargable_catalog(schema) for schema in _SUBSCRIPTIONS_FLEET_PROGRESS_SCHEMAS
)
_SUBSCRIPTIONS_SCHEMA += tuple(
    (2, schema) for schema in _SUBSCRIPTIONS_SARGABLE_SCHEMAS
)

# ADR-216: v80 appends the browse-order indexes to every shared v79 catalog
# (stamp 80).
_SUBSCRIPTIONS_BROWSE_ORDER_SCHEMAS = tuple(
    _browse_order_catalog(schema) for schema in _SUBSCRIPTIONS_SARGABLE_SCHEMAS
)
_SUBSCRIPTIONS_SCHEMA += tuple(
    (2, schema) for schema in _SUBSCRIPTIONS_BROWSE_ORDER_SCHEMAS
)

# ADR-239: compose only immutable installed declarations for the shared file.
# Retain every predecessor and successor with both shipped subscription indexes.
from .recovery_core_schema import (
    CHACHANOTES_V81_SCHEMAS,
    CHACHANOTES_V82_SCHEMAS,
    CHACHANOTES_V83_SCHEMAS,
    CHACHANOTES_V84_SCHEMAS,
    CHACHANOTES_V85_SCHEMAS,
    CHACHANOTES_V86_SCHEMAS,
    CHACHANOTES_V87_SCHEMAS,
    CHACHANOTES_V88_SCHEMAS,
    CHACHANOTES_V89_SCHEMAS,
    CHACHANOTES_V90_SCHEMAS,
    CHACHANOTES_V91_SCHEMAS,
    CHACHANOTES_V92_SCHEMAS,
    CHACHANOTES_V98_SCHEMAS,
    CHACHANOTES_V99_SCHEMAS,
    CHACHANOTES_V100_SCHEMAS,
    CHACHANOTES_CHECKPOINT_SCHEMAS,
    with_note_graph,
    without_note_graph,
)

def _shared_subscription_catalogs(chat_schemas):
    """Compose the two installed Subscriptions layouts with each complete history."""
    return tuple(
        tuple(
            sorted(
                chat_schema
                + tuple(
                    sql
                    for sql in subscriptions_schema
                    if sql != "CREATE TABLE sqlite_sequence(name,seq)"
                ),
                key=_installed_schema_order,
            )
        )
        for chat_schema in chat_schemas
        for subscriptions_schema in (
            _SUBSCRIPTIONS_SCHEMA[0][1],
            tuple(_SUBSCRIPTIONS_V2_SOURCE_INDEX_SCHEMA),
        )
    )


(
    _SUBSCRIPTIONS_CANVAS_V81_SCHEMAS,
    _SUBSCRIPTIONS_CANVAS_V82_SCHEMAS,
    _SUBSCRIPTIONS_PORTRAIT_V83_SCHEMAS,
    _SUBSCRIPTIONS_REGIONS_V84_SCHEMAS,
    _SUBSCRIPTIONS_ARCHIVE_V85_SCHEMAS,
    _SUBSCRIPTIONS_MIXINS_V86_SCHEMAS,
    _SUBSCRIPTIONS_CHILD_SEGMENTS_V87_SCHEMAS,
    _SUBSCRIPTIONS_LOCATOR_INDEXES_V88_SCHEMAS,
    _SUBSCRIPTIONS_RESPONSE_REVISION_DROP_V89_SCHEMAS,
    _SUBSCRIPTIONS_TRACE_CALL_RUN_INDEX_V90_SCHEMAS,
    _SUBSCRIPTIONS_SEQUENCE_LINEAGE_V91_SCHEMAS,
    _SUBSCRIPTIONS_TOOL_OVERRIDES_V92_SCHEMAS,
) = (
    _shared_subscription_catalogs(chat_schemas)
    for chat_schemas in (
        CHACHANOTES_V81_SCHEMAS,
        CHACHANOTES_V82_SCHEMAS,
        CHACHANOTES_V83_SCHEMAS,
        CHACHANOTES_V84_SCHEMAS,
        CHACHANOTES_V85_SCHEMAS,
        CHACHANOTES_V86_SCHEMAS,
        CHACHANOTES_V87_SCHEMAS,
        CHACHANOTES_V88_SCHEMAS,
        CHACHANOTES_V89_SCHEMAS,
        CHACHANOTES_V90_SCHEMAS,
        CHACHANOTES_V91_SCHEMAS,
        CHACHANOTES_V92_SCHEMAS,
    )
)
_SUBSCRIPTIONS_CHECKPOINT_SCHEMAS = {
    stamp: _shared_subscription_catalogs(variants)
    for stamp, variants in CHACHANOTES_CHECKPOINT_SCHEMAS.items()
}
_SUBSCRIPTIONS_MERGED_V98_SCHEMAS = _shared_subscription_catalogs(CHACHANOTES_V98_SCHEMAS)
_SUBSCRIPTIONS_MERGED_V99_SCHEMAS = _shared_subscription_catalogs(CHACHANOTES_V99_SCHEMAS)
_SUBSCRIPTIONS_MERGED_V100_SCHEMAS = _shared_subscription_catalogs(CHACHANOTES_V100_SCHEMAS)


def subscriptions_history_versions(catalog: tuple[str, ...]) -> tuple[int, ...]:
    """Return allowed Subscriptions stamps for a recognized shared catalog."""
    if catalog in _SUBSCRIPTIONS_LISTENING_PREDECESSORS:
        return (5,)
    return (4,) if catalog in _SUBSCRIPTIONS_CLOCK_PREDECESSORS else (2, 3)


def subscriptions_chachanotes_history(version: int, catalog: tuple[str, ...]) -> str | None:
    """Identify the embedded history only for an exact installed shared catalog."""
    catalog = _SUBSCRIPTIONS_LISTENING_PREDECESSORS.get(catalog, catalog)
    catalog = _SUBSCRIPTIONS_CLOCK_PREDECESSORS.get(catalog, catalog)
    catalog = without_note_graph(catalog)
    if version == 90 and catalog in _SUBSCRIPTIONS_TRACE_CALL_RUN_INDEX_V90_SCHEMAS:
        return "common"
    if (
        version == 91 and catalog in _SUBSCRIPTIONS_SEQUENCE_LINEAGE_V91_SCHEMAS
        or version == 92 and catalog in _SUBSCRIPTIONS_TOOL_OVERRIDES_V92_SCHEMAS
    ):
        return "dev"
    if catalog in _SUBSCRIPTIONS_CHECKPOINT_SCHEMAS.get(version, ()):
        return "checkpoint"
    if version == 99 and catalog in _SUBSCRIPTIONS_MERGED_V99_SCHEMAS:
        return "merged"
    if version == 100 and catalog in _SUBSCRIPTIONS_MERGED_V100_SCHEMAS:
        return "merged"
    if version == 98 and catalog in _SUBSCRIPTIONS_MERGED_V98_SCHEMAS:
        return "merged"
    return None


_SUBSCRIPTIONS_FORK_SCHEMAS = (
    _SUBSCRIPTIONS_TRACE_CALL_RUN_INDEX_V90_SCHEMAS
    + _SUBSCRIPTIONS_SEQUENCE_LINEAGE_V91_SCHEMAS
    + _SUBSCRIPTIONS_TOOL_OVERRIDES_V92_SCHEMAS
    + tuple(schema for variants in _SUBSCRIPTIONS_CHECKPOINT_SCHEMAS.values() for schema in variants)
    + _SUBSCRIPTIONS_MERGED_V98_SCHEMAS
    + _SUBSCRIPTIONS_MERGED_V99_SCHEMAS
    + _SUBSCRIPTIONS_MERGED_V100_SCHEMAS
)
_SUBSCRIPTIONS_SCHEMA += tuple(
    (2, schema)
    for schema in (
        _SUBSCRIPTIONS_CANVAS_V81_SCHEMAS
        + _SUBSCRIPTIONS_CANVAS_V82_SCHEMAS
        + _SUBSCRIPTIONS_PORTRAIT_V83_SCHEMAS
        + _SUBSCRIPTIONS_REGIONS_V84_SCHEMAS
        + _SUBSCRIPTIONS_ARCHIVE_V85_SCHEMAS
        + _SUBSCRIPTIONS_MIXINS_V86_SCHEMAS
        + _SUBSCRIPTIONS_CHILD_SEGMENTS_V87_SCHEMAS
        + _SUBSCRIPTIONS_LOCATOR_INDEXES_V88_SCHEMAS
        + _SUBSCRIPTIONS_RESPONSE_REVISION_DROP_V89_SCHEMAS
        + _SUBSCRIPTIONS_FORK_SCHEMAS
        + tuple(with_note_graph(schema) for schema in _SUBSCRIPTIONS_FORK_SCHEMAS)
    )
)


from .recovery_goal_schema import GOAL_MIGRATION, goal_catalog

_AGENT_RUNS_SCHEMA += tuple(
    (24, goal_catalog(catalog))
    for version, catalog in _AGENT_RUNS_SCHEMA
    if version == 23
)

from .recovery_review_boundary_schema import (
    REVIEW_BOUNDARY_MIGRATION,
    review_boundary_catalogs,
)

_AGENT_RUNS_SCHEMA += tuple(
    (25, variant)
    for version, catalog in _AGENT_RUNS_SCHEMA
    if version == 24
    for variant in dict.fromkeys(review_boundary_catalogs(catalog))
)


# ADR-207: v3 is an atomic provenance data migration, with unchanged exact DDL.
# Keep every previously qualified physical lineage at both supported versions.
_SUBSCRIPTIONS_SCHEMA = (
    tuple((3, schema) for version, schema in _SUBSCRIPTIONS_SCHEMA if version == 2)
    + _SUBSCRIPTIONS_SCHEMA
)

# ADR-407 changes just the watchlists DDL. Replay the installed statements
# once on the two affected tables, retaining each historical sibling catalog.
from .subscriptions_schema import listening_catalog, listening_objects
from .subscriptions_schema import migration as subscriptions_migration

_SUBSCRIPTIONS_CLOCK_MIGRATION = subscriptions_migration(3)
_SUBSCRIPTIONS_CLOCK_SCHEMA = next(
    sql
    for sql in _migrate_installed_catalog(
        tuple(
            sql
            for sql in _SUBSCRIPTIONS_SCHEMA[0][1]
            if sql.startswith(
                ("CREATE TABLE watchlists ", "CREATE TABLE schema_version ")
            )
        ),
        _SUBSCRIPTIONS_CLOCK_MIGRATION,
    )
    if sql.startswith("CREATE TABLE watchlists ")
)
_SUBSCRIPTIONS_CLOCK_PREDECESSORS = {
    tuple(
        _SUBSCRIPTIONS_CLOCK_SCHEMA
        if sql.startswith("CREATE TABLE watchlists ")
        else sql
        for sql in schema
    ): schema
    for version, schema in _SUBSCRIPTIONS_SCHEMA
    if version == 3
}
_SUBSCRIPTIONS_SCHEMA = (
    tuple((4, schema) for schema in _SUBSCRIPTIONS_CLOCK_PREDECESSORS)
    + _SUBSCRIPTIONS_SCHEMA
)

# ADR-367: v5 only adds the listening objects, so every admitted v4 lineage has
# one exact v5 successor and keeps its own embedded ChaChaNotes stamp.
_LISTENING_OBJECTS = listening_objects()
_SUBSCRIPTIONS_LISTENING_PREDECESSORS = {
    listening_catalog(schema, _LISTENING_OBJECTS): schema
    for schema in _SUBSCRIPTIONS_CLOCK_PREDECESSORS
}
_SUBSCRIPTIONS_SCHEMA = (
    tuple((5, schema) for schema in _SUBSCRIPTIONS_LISTENING_PREDECESSORS)
    + _SUBSCRIPTIONS_SCHEMA
)


_AGENT_RUNS_SCHEMA += tuple(
    (26, workflow_catalog(catalog))
    for version, catalog in _AGENT_RUNS_SCHEMA
    if version == 25
)


from .recovery_workflow_schema import (
    WORKFLOW_ADMISSION_MIGRATION,
    workflow_admission_catalog,
)

_AGENT_RUNS_SCHEMA += tuple(
    (27, workflow_admission_catalog(catalog))
    for version, catalog in _AGENT_RUNS_SCHEMA
    if version == 26
)

from .recovery_workflow_schema import (
    WORKFLOW_CHECKPOINT_MIGRATION,
    workflow_checkpoint_catalog,
)

_AGENT_RUNS_SCHEMA += tuple(
    (28, workflow_checkpoint_catalog(catalog))
    for version, catalog in _AGENT_RUNS_SCHEMA
    if version == 27
)


from .recovery_workflow_schema import WORKFLOW_WINDOW_MIGRATION, workflow_window_catalog

_AGENT_RUNS_SCHEMA += tuple(
    (29, workflow_window_catalog(catalog))
    for version, catalog in _AGENT_RUNS_SCHEMA
    if version == 28
)


from .recovery_workflow_schema import (
    WORKFLOW_REPAIR_INPUT_MIGRATION,
    workflow_repair_input_catalog,
)

_AGENT_RUNS_SCHEMA += tuple(
    (30, workflow_repair_input_catalog(catalog))
    for version, catalog in _AGENT_RUNS_SCHEMA
    if version == 29
)


from .recovery_workflow_schema import (
    WORKFLOW_RECOVERY_REVIEW_MIGRATION,
    workflow_recovery_review_catalog,
)

_AGENT_RUNS_SCHEMA += tuple(
    (31, workflow_recovery_review_catalog(catalog))
    for version, catalog in _AGENT_RUNS_SCHEMA
    if version == 30
)


# Standalone pre-integration workflow versions used a different v25 meaning.
# Freeze their exact catalogs separately; numeric labels never choose this bridge.
def _build_legacy_workflow_schemas():
    schemas = []
    for catalog25 in dict.fromkeys(
        workflow_catalog(catalog)
        for version, catalog in _AGENT_RUNS_SCHEMA
        if version == 24
    ):
        legacy_catalog = catalog25
        for legacy_version, transform in enumerate(
            (
                None,
                workflow_admission_catalog,
                workflow_checkpoint_catalog,
                workflow_window_catalog,
                workflow_repair_input_catalog,
                workflow_recovery_review_catalog,
            ),
            start=25,
        ):
            if transform is not None:
                legacy_catalog = transform(legacy_catalog)
            schemas.append((legacy_version, legacy_catalog))
    return tuple(dict.fromkeys(schemas))


_LEGACY_WORKFLOW_SCHEMAS = _build_legacy_workflow_schemas()


def _legacy_workflow_version(connection):
    tables = {
        row[0]
        for row in connection.execute(
            "SELECT name FROM sqlite_schema WHERE type='table'"
        )
    }
    if "workflow_runs" not in tables or "automatic_review_boundary_claims" in tables:
        return None
    row = connection.execute("SELECT MAX(version) FROM schema_version").fetchone()
    if row is None or type(row[0]) is not int:
        return None
    catalog = tuple(
        item[0]
        for item in connection.execute(
            "SELECT sql FROM sqlite_schema WHERE sql IS NOT NULL ORDER BY type,name"
        )
    )
    return row[0] if (row[0], catalog) in _LEGACY_WORKFLOW_SCHEMAS else None


def _legacy_workflow_upgrade(connection):
    """Return one installed additive bridge only for an exact legacy catalog."""
    version = _legacy_workflow_version(connection)
    if version is None:
        return None
    statements = list(REVIEW_BOUNDARY_MIGRATION[:-1])
    # Normalize the existing attempt-kind column order after adding review state.
    if version >= 26:
        statements.extend(WORKFLOW_ADMISSION_MIGRATION[:4])
    for prior, migration in (
        (26, WORKFLOW_ADMISSION_MIGRATION),
        (27, WORKFLOW_CHECKPOINT_MIGRATION),
        (28, WORKFLOW_WINDOW_MIGRATION),
        (29, WORKFLOW_REPAIR_INPUT_MIGRATION),
        (30, WORKFLOW_RECOVERY_REVIEW_MIGRATION),
    ):
        if version < prior:
            statements.extend(migration[:-1])
    statements.extend(
        f"INSERT OR IGNORE INTO schema_version(version) VALUES ({current})"
        for current in range(26, 32)
    )
    return 31, tuple(statements)
