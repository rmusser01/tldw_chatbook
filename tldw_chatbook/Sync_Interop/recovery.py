"""Installed operational SQLite policies; imports never open runtime stores.

Current physical catalogs were captured from actual installed constructors at
dev a3142cb35 during merge qualification. Historical layouts are not qualified by relabeling their version.
Imported history stays inert; activation consumers must allocate fresh live claims.
"""

from contextlib import closing
from functools import lru_cache
from pathlib import Path
import sqlite3
from threading import Event

from tldw_chatbook.Backup_Recovery.models import (
    OwnerAdapter,
    StorageItem,
)
from tldw_chatbook.DB.recovery_sqlite import _checked_capture, _validate_sqlite

from tldw_chatbook.DB.recovery_operations import _SQLiteDeclaration

_SYNC_SCHEMA = (
    (
        9,
        (
            "CREATE INDEX idx_sync_conflict_scope\n                    ON sync_conflict_reports(source_scope_key, conflict_id)",
            "CREATE INDEX idx_sync_identity_local_side\n                    ON sync_identity_mappings(local_side_key)\n                    WHERE local_side_key IS NOT NULL",
            "CREATE INDEX idx_sync_identity_remote_side\n                    ON sync_identity_mappings(remote_side_key)\n                    WHERE remote_side_key IS NOT NULL",
            "CREATE INDEX idx_sync_identity_scope\n                    ON sync_identity_mappings(source_scope_key, mapping_status, mapping_id)",
            "CREATE INDEX idx_sync_v2_conflict_reviews_scope\n                    ON sync_v2_conflict_reviews(source_scope_key, dataset_id, resolution_status, conflict_review_id)",
            "CREATE INDEX idx_sync_v2_outbox_scope_status\n                    ON sync_v2_local_outbox(source_scope_key, dataset_id, status, outbox_id)",
            "CREATE TABLE domain_sync_eligibility (\n                    domain TEXT PRIMARY KEY,\n                    sync_eligible INTEGER NOT NULL,\n                    write_enabled INTEGER NOT NULL,\n                    reason_codes TEXT NOT NULL,\n                    details TEXT NOT NULL,\n                    updated_at TEXT NOT NULL\n                )",
            "CREATE TABLE mirror_reports (\n                    report_id INTEGER PRIMARY KEY AUTOINCREMENT,\n                    source_scope_key TEXT NOT NULL,\n                    source_authority TEXT NOT NULL,\n                    server_profile_id TEXT,\n                    authenticated_principal_id TEXT,\n                    workspace_scope TEXT,\n                    domain TEXT NOT NULL,\n                    dry_run INTEGER NOT NULL,\n                    write_enabled INTEGER NOT NULL,\n                    report TEXT NOT NULL,\n                    created_at TEXT NOT NULL\n                )",
            "CREATE TABLE personal_context_link_state (\n                    server_profile_id TEXT NOT NULL,\n                    authenticated_principal_id TEXT NOT NULL,\n                    state TEXT NOT NULL,\n                    device_id TEXT NOT NULL,\n                    dataset_id TEXT NOT NULL,\n                    authority_id TEXT NOT NULL,\n                    profile_id TEXT NOT NULL,\n                    integrity_key_id TEXT NOT NULL,\n                    key_record_id TEXT NOT NULL,\n                    purge_generation INTEGER NOT NULL,\n                    bootstrap_cursor TEXT NOT NULL,\n                    sync_transport_cursor TEXT NOT NULL,\n                    confirmed_cursor TEXT,\n                    bootstrap_heads TEXT NOT NULL DEFAULT '{}',\n                    expected_heads TEXT NOT NULL DEFAULT '{}',\n                    reviewed_lineage TEXT NOT NULL DEFAULT '[]',\n                    plan_id TEXT NOT NULL,\n                    rebaseline_version INTEGER NOT NULL,\n                    attention_code TEXT,\n                    updated_at TEXT NOT NULL,\n                    PRIMARY KEY (server_profile_id, authenticated_principal_id)\n                )",
            "CREATE TABLE remote_pull_cursors (\n                    source_scope_key TEXT NOT NULL,\n                    remote_collection TEXT NOT NULL,\n                    source_authority TEXT NOT NULL,\n                    server_profile_id TEXT,\n                    authenticated_principal_id TEXT,\n                    workspace_scope TEXT,\n                    domain TEXT NOT NULL,\n                    cursor TEXT,\n                    updated_at TEXT NOT NULL,\n                    PRIMARY KEY (source_scope_key, remote_collection)\n                )",
            "CREATE TABLE schema_version (\n                    version INTEGER PRIMARY KEY NOT NULL\n                )",
            "CREATE TABLE sqlite_sequence(name,seq)",
            "CREATE TABLE sync_conflict_reports (\n                    conflict_id INTEGER PRIMARY KEY AUTOINCREMENT,\n                    conflict_type TEXT NOT NULL,\n                    source_scope_key TEXT NOT NULL,\n                    local_side_key TEXT,\n                    remote_side_key TEXT,\n                    domain TEXT NOT NULL,\n                    entity_type TEXT NOT NULL,\n                    details TEXT NOT NULL,\n                    created_at TEXT NOT NULL\n                )",
            "CREATE TABLE sync_identity_mappings (\n                    mapping_id INTEGER PRIMARY KEY AUTOINCREMENT,\n                    source_scope_key TEXT NOT NULL,\n                    local_side_key TEXT,\n                    remote_side_key TEXT,\n                    source_authority TEXT NOT NULL,\n                    server_profile_id TEXT,\n                    authenticated_principal_id TEXT,\n                    workspace_scope TEXT,\n                    domain TEXT NOT NULL,\n                    entity_type TEXT NOT NULL,\n                    local_entity_id TEXT,\n                    remote_entity_id TEXT,\n                    mapping_status TEXT NOT NULL,\n                    details TEXT NOT NULL,\n                    created_at TEXT NOT NULL,\n                    updated_at TEXT NOT NULL\n                )",
            "CREATE TABLE sync_profile_state (\n                    source_authority TEXT NOT NULL,\n                    server_profile_id TEXT NOT NULL,\n                    authenticated_principal_id TEXT NOT NULL,\n                    workspace_scope TEXT NOT NULL,\n                    profile_mode TEXT NOT NULL DEFAULT 'local_only',\n                    device_id TEXT,\n                    dataset_id TEXT,\n                    dataset_cursors TEXT NOT NULL DEFAULT '{}',\n                    capabilities TEXT NOT NULL DEFAULT '{}',\n                    dry_run_metadata TEXT NOT NULL DEFAULT '{}',\n                    last_error TEXT,\n                    last_mirror_report_id INTEGER,\n                    updated_at TEXT NOT NULL,\n                    PRIMARY KEY (\n                        source_authority,\n                        server_profile_id,\n                        authenticated_principal_id,\n                        workspace_scope\n                    )\n                )",
            "CREATE TABLE sync_v2_conflict_reviews (\n                    conflict_review_id INTEGER PRIMARY KEY AUTOINCREMENT,\n                    source_scope_key TEXT NOT NULL,\n                    server_profile_id TEXT NOT NULL,\n                    authenticated_principal_id TEXT NOT NULL,\n                    workspace_scope TEXT NOT NULL,\n                    dataset_id TEXT NOT NULL,\n                    domain TEXT NOT NULL,\n                    source_conflict_key TEXT NOT NULL,\n                    conflict_kind TEXT NOT NULL,\n                    item_label TEXT NOT NULL,\n                    cause TEXT NOT NULL,\n                    local_summary TEXT NOT NULL,\n                    remote_summary TEXT NOT NULL,\n                    recovery_options TEXT NOT NULL,\n                    resolution_status TEXT NOT NULL,\n                    details TEXT NOT NULL,\n                    created_at TEXT NOT NULL,\n                    updated_at TEXT NOT NULL,\n                    resolved_at TEXT,\n                    UNIQUE(source_scope_key, dataset_id, source_conflict_key)\n                )",
            "CREATE TABLE sync_v2_local_outbox (\n                    outbox_id INTEGER PRIMARY KEY AUTOINCREMENT,\n                    source_scope_key TEXT NOT NULL,\n                    server_profile_id TEXT NOT NULL,\n                    authenticated_principal_id TEXT NOT NULL,\n                    workspace_scope TEXT NOT NULL,\n                    dataset_id TEXT NOT NULL,\n                    domain TEXT NOT NULL,\n                    client_envelope_id TEXT NOT NULL,\n                    envelope TEXT NOT NULL,\n                    status TEXT NOT NULL,\n                    attempt_count INTEGER NOT NULL DEFAULT 0,\n                    last_error TEXT,\n                    accepted_result TEXT,\n                    created_at TEXT NOT NULL,\n                    updated_at TEXT NOT NULL,\n                    dispatched_at TEXT,\n                    UNIQUE(source_scope_key, dataset_id, client_envelope_id)\n                )",
            "CREATE TABLE sync_v2_remote_heads (\n                    source_scope_key TEXT NOT NULL,\n                    dataset_id TEXT NOT NULL,\n                    domain TEXT NOT NULL,\n                    object_id TEXT NOT NULL,\n                    server_cursor INTEGER NOT NULL,\n                    object_revision INTEGER,\n                    payload_hash TEXT NOT NULL,\n                    updated_at TEXT NOT NULL,\n                    PRIMARY KEY (source_scope_key, dataset_id, domain, object_id)\n                )",
            "CREATE TABLE sync_v2_source_projection_receipts (\n                    source_scope_key TEXT NOT NULL,\n                    server_profile_id TEXT NOT NULL,\n                    authenticated_principal_id TEXT NOT NULL,\n                    workspace_scope TEXT NOT NULL,\n                    dataset_id TEXT NOT NULL,\n                    domain TEXT NOT NULL,\n                    source_entity_id TEXT NOT NULL,\n                    source_version INTEGER NOT NULL,\n                    source_payload_hash TEXT NOT NULL,\n                    client_envelope_id TEXT NOT NULL,\n                    created_at TEXT NOT NULL,\n                    PRIMARY KEY (\n                        source_scope_key,\n                        dataset_id,\n                        domain,\n                        source_entity_id,\n                        source_version,\n                        source_payload_hash\n                    ),\n                    FOREIGN KEY (\n                        source_scope_key, dataset_id, client_envelope_id\n                    ) REFERENCES sync_v2_local_outbox (\n                        source_scope_key, dataset_id, client_envelope_id\n                    ) ON DELETE CASCADE\n                )",
        ),
    ),
)

PURGE_PROOF_PRESENT = "personal_context_purge_proof_present"
_PURGE_TABLES = (
    """CREATE TABLE personal_context_purge_journals (
                binding_id TEXT PRIMARY KEY NOT NULL,
                canonical_db_path TEXT NOT NULL, profile_id TEXT NOT NULL,
                binding_json TEXT NOT NULL, receipt_hash TEXT NOT NULL,
                purge_generation INTEGER NOT NULL CHECK(purge_generation > 0),
                applied_at TEXT NOT NULL, phase TEXT NOT NULL,
                inventory_complete INTEGER NOT NULL CHECK(inventory_complete IN (0,1)),
                sealed_journal BLOB NOT NULL
            )""",
    """CREATE TABLE personal_context_purge_owner_fences (
                canonical_db_path TEXT NOT NULL, profile_id TEXT NOT NULL,
                purge_generation INTEGER NOT NULL CHECK(purge_generation > 0),
                PRIMARY KEY(canonical_db_path, profile_id)
            )""",
    """CREATE TABLE personal_context_purge_bound_scopes (
                canonical_db_path TEXT NOT NULL, profile_id TEXT NOT NULL,
                server_profile_id TEXT NOT NULL, authenticated_principal_id TEXT NOT NULL,
                dataset_id TEXT NOT NULL, scope_prefix TEXT NOT NULL,
                PRIMARY KEY(canonical_db_path, profile_id, server_profile_id, authenticated_principal_id, dataset_id)
            )""",
)


@lru_cache(maxsize=1)
def _sync_schemas():
    from .sync_state_repository import (
        _LINK_CUSTODY_TABLE,
        _link_custody_triggers,
        _purge_fence_triggers,
    )

    v10 = tuple(
        sql.replace(
            "updated_at TEXT NOT NULL,",
            "updated_at TEXT NOT NULL, server_profile_id TEXT, authenticated_principal_id TEXT,",
        )
        if sql.startswith("CREATE TABLE sync_v2_remote_heads ")
        else sql
        for sql in _SYNC_SCHEMA[0][1]
    ) + (*_PURGE_TABLES, *_purge_fence_triggers().values())
    return (
        *_SYNC_SCHEMA,
        (10, tuple(sorted(v10))),
        (11, tuple(sorted((*v10, _LINK_CUSTODY_TABLE, *_link_custody_triggers().values())))),
    )


class _SyncAdapter(_SQLiteDeclaration):
    def _validate_connection(self, connection: sqlite3.Connection) -> tuple[str, ...]:
        versions = connection.execute("SELECT version FROM schema_version LIMIT 2").fetchall()
        if len(versions) != 1 or versions[0][0] not in self.versions:
            return ("unsupported_schema_version",)
        if versions[0][0] >= 10 and connection.execute(
            "SELECT 1 FROM personal_context_purge_journals "
            "UNION ALL SELECT 1 FROM personal_context_purge_owner_fences "
            "UNION ALL SELECT 1 FROM personal_context_purge_bound_scopes LIMIT 1"
        ).fetchone():
            return (PURGE_PROOF_PRESENT,)
        return ()

    def validate(self, candidate: Path) -> tuple[str, ...]:
        from tldw_chatbook.DB.private_sqlite import connect_private_sqlite

        try:
            with closing(
                connect_private_sqlite(
                    "recovery.operations.sync", candidate, read_only=True
                )
            ) as connection:
                issues = _validate_sqlite(
                    connection,
                    self.versions,
                    self.schemas,
                    version_query="SELECT MAX(version) FROM schema_version",
                )
                return issues or self._validate_connection(connection)
        except (OSError, ValueError, sqlite3.Error):
            return ("operational_validation_unavailable",)

    def capture(self, item: StorageItem, destination: Path, cancel: Event) -> None:
        from tldw_chatbook.DB.private_sqlite import copy_private_sqlite

        with _checked_capture(
            self.owner_id, item, destination, cancel, self.validate
        ) as guard:
            copy_private_sqlite(
                "recovery.operations.sync", item.path, destination, progress_guard=guard
            )


def recovery_adapters() -> tuple[OwnerAdapter, ...]:
    return (
        _SyncAdapter(
            "runtime.sync_state",
            None,
            "tldw_chatbook_sync_state.db",
            (9, 10, 11),
            _sync_schemas(),
            (),
            optional_default=True,
        ),
    )


# TASK-40139, owner ruling on TASK-40137 (2026-11-12): one reviewed step
# approves `config` and `runtime.sync_state` together and, in the same step,
# clears the restored server identity, so no sync acts as the old device. It is
# the only approver of `runtime.sync_state` (TASK-40711 may approve `config`
# alone). The counts the user confirmed must still hold when it runs.
SYNC_IDENTITY_OWNERS = ("config", "runtime.sync_state")
SYNC_IDENTITY_CHANGED = "sync_identity_counts_changed"


def _sync_identity_generations(state_path: Path):
    """Unapproved restored generations binding a sync-identity owner."""
    from tldw_chatbook.Backup_Recovery.activation import ActivationStore
    from tldw_chatbook.Backup_Recovery.generation_witnesses import _witnesses_now as _witnesses
    from tldw_chatbook.Backup_Recovery.storage_admission import acquire_storage

    pending = {}
    for path in (None, state_path):
        with acquire_storage(path) as lease:
            for witness in _witnesses(path, lease):
                store = ActivationStore(Path(witness["store_root"]))
                owners = tuple(
                    owner
                    for owner in SYNC_IDENTITY_OWNERS
                    if owner in witness["owners"]
                    and not store.allowed(witness["generation"], owner)
                )
                if owners:
                    pending[(witness["store_root"], witness["generation"])] = owners
    return pending


def _identity_counts(state_path: Path) -> dict[str, int]:
    from .sync_state_repository import SyncStateRepository

    if not Path(state_path).exists():
        return {name: 0 for name, _ in SyncStateRepository._RESTORED_IDENTITY_COUNTS}
    repository = SyncStateRepository(state_path)
    try:
        return repository.restored_identity_counts()
    finally:
        repository.close()


def sync_identity_review(state_path: Path) -> dict[str, int] | None:
    """The counts the review shows, or None when no restore awaits it."""
    if not _sync_identity_generations(Path(state_path)):
        return None
    return _identity_counts(Path(state_path))


def approve_sync_identity(state_path: Path, *, shown: dict[str, int]) -> None:
    """Clear the restored identity the user saw counted, then approve both owners.

    The whole step holds the sync state's storage; the counts are compared and
    the identity cleared inside one write transaction.
    """
    from tldw_chatbook.Backup_Recovery.activation import ActivationStore
    from tldw_chatbook.Backup_Recovery.storage_admission import acquire_storage

    from .sync_state_repository import SyncStateRepository

    state_path = Path(state_path)
    with acquire_storage(state_path):
        pending = _sync_identity_generations(state_path)
        if not pending:
            return
        if state_path.exists():
            repository = SyncStateRepository(state_path)
            try:
                repository.clear_restored_identity(expected=shown)
            finally:
                repository.close()
        elif dict(shown) != _identity_counts(state_path):
            raise ValueError(SYNC_IDENTITY_CHANGED)
        for (store_root, generation), owners in pending.items():
            store = ActivationStore(Path(store_root))
            for owner in owners:
                store.approve(generation, owner)

