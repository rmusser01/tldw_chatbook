"""Named workspace edits and archive transitions shared by native and sync writers."""

from __future__ import annotations

import sqlite3

from .models import (
    DEFAULT_WORKSPACE_DESCRIPTION,
    DEFAULT_WORKSPACE_ID,
    DEFAULT_WORKSPACE_NAME,
    WorkspaceAuthority,
    WorkspaceRecord,
    WorkspaceSyncStatus,
)
from .registry_service import (
    LocalWorkspaceRegistryService,
    WorkspaceArchiveConflict,
    WorkspaceNotFound,
    WorkspaceRegistryServiceError,
    _normalize_required_text,
    _STORAGE_FAILURE_MESSAGE,
)


def conflicting_name_owner(
    conn: sqlite3.Connection, name: str, exclude_workspace_id: str | None
) -> str | None:
    """Resolve native Unicode casefold uniqueness inside the caller's snapshot."""
    needle = name.strip().casefold()
    for workspace_id, existing in conn.execute(
        "SELECT workspace_id,name FROM workspace_records WHERE archived=0 AND workspace_id IS NOT ?",
        (exclude_workspace_id,),
    ):
        if existing.strip().casefold() == needle:
            return workspace_id
    return None


def update_workspace_metadata(
    registry: LocalWorkspaceRegistryService,
    workspace_id: str,
    *,
    name: str | None = None,
    description: str | None = None,
    expected: WorkspaceRecord | None = None,
) -> WorkspaceRecord:
    """Save the fields edited in an active named workspace.

    Args:
        registry: Native registry whose transaction owns the change.
        workspace_id: Native workspace identity.
        name: Replacement display name when provided.
        description: Replacement description. An empty string clears it.
        expected: Record shown to the editor. Independently changed fields survive.

    Returns:
        The updated workspace record.

    Raises:
        WorkspaceNotFound: Unknown or archived workspace.
        WorkspaceRegistryServiceError: Invalid, protected, stale or conflicting change.
    """
    safe_workspace_id = _normalize_required_text(workspace_id, "workspace_id")
    safe_name = name.strip() if isinstance(name, str) else None
    if name is not None and not safe_name:
        raise WorkspaceRegistryServiceError("Workspace name cannot be blank.")
    if description is not None and not isinstance(description, str):
        raise WorkspaceRegistryServiceError("Workspace description must be text.")
    safe_description = description.strip() if description is not None else None
    if safe_workspace_id == DEFAULT_WORKSPACE_ID:
        raise WorkspaceRegistryServiceError(
            "The Default workspace cannot be renamed."
            if safe_name is not None
            else "The Default workspace details cannot be edited."
        )
    now = registry._now_factory()
    try:
        with registry.db.transaction(immediate=True) as conn:
            record = registry.get_workspace(safe_workspace_id)
            if record is None or record.archived:
                raise WorkspaceNotFound(safe_workspace_id)
            if expected is not None and (
                expected.workspace_id != safe_workspace_id
                or safe_name is not None
                and record.name not in (expected.name, safe_name)
                or safe_description is not None
                and record.description not in (expected.description, safe_description)
            ):
                raise WorkspaceRegistryServiceError(
                    "These workspace details changed. Reopen the workspace to review them."
                )
            if safe_name is not None:
                registry._reject_duplicate_name(
                    safe_name, exclude_workspace_id=safe_workspace_id
                )
            if safe_name is None and safe_description is None:
                return record
            conn.execute(
                """UPDATE workspace_records SET name=COALESCE(?,name),
                       description=COALESCE(?,description), updated_at=? WHERE workspace_id=?""",
                (safe_name, safe_description, now, safe_workspace_id),
            )
    except sqlite3.IntegrityError as exc:
        if safe_name is not None and "idx_workspace_records_name_ci" in str(exc):
            raise WorkspaceRegistryServiceError(
                f"A workspace named {safe_name} already exists."
            ) from exc
        raise WorkspaceRegistryServiceError(_STORAGE_FAILURE_MESSAGE) from exc
    except sqlite3.Error as exc:
        raise WorkspaceRegistryServiceError(_STORAGE_FAILURE_MESSAGE) from exc
    registry._bump_mutation_generation()
    updated = registry.get_workspace(safe_workspace_id)
    if updated is None:
        raise WorkspaceRegistryServiceError("Workspace update failed.")
    return updated


def archive_in_transaction(
    conn: sqlite3.Connection, record: WorkspaceRecord, now: str
) -> tuple[str, ...]:
    """Archive a captured row and establish its safe active fallback in the same commit."""
    bindings = tuple(
        row[0]
        for row in conn.execute(
            "SELECT binding_id FROM workspace_runtime_bindings WHERE workspace_id=?",
            (record.workspace_id,),
        )
    )
    changed = conn.execute(
        """UPDATE workspace_records SET archived=1, active=0, archived_at=?,
               archive_revision=archive_revision+1, updated_at=?
           WHERE workspace_id=? AND archived=0 AND archive_revision=?""",
        (now, now, record.workspace_id, record.archive_revision),
    )
    if changed.rowcount != 1:
        raise WorkspaceArchiveConflict(record.workspace_id)
    if record.active:
        conn.execute("UPDATE workspace_records SET active=0 WHERE active=1")
        conn.execute(
            """INSERT INTO workspace_records(workspace_id,name,description,authority,sync_status,
                   active,archived,created_at,updated_at) VALUES(?,?,?,?,?,1,0,?,?)
               ON CONFLICT(workspace_id) DO UPDATE SET active=1, archived=0, archived_at=NULL,
                   archive_revision=archive_revision+archived, updated_at=excluded.updated_at,
                   name=CASE WHEN archived=1 THEN excluded.name ELSE name END,
                   description=CASE WHEN archived=1 THEN excluded.description ELSE description END,
                   authority=CASE WHEN archived=1 THEN excluded.authority ELSE authority END,
                   sync_status=CASE WHEN archived=1 THEN excluded.sync_status ELSE sync_status END""",
            (
                DEFAULT_WORKSPACE_ID,
                DEFAULT_WORKSPACE_NAME,
                DEFAULT_WORKSPACE_DESCRIPTION,
                WorkspaceAuthority.LOCAL_ONLY.value,
                WorkspaceSyncStatus.NOT_CONFIGURED.value,
                now,
                now,
            ),
        )
        conn.execute(
            "DELETE FROM workspace_runtime_bindings WHERE workspace_id=?",
            (DEFAULT_WORKSPACE_ID,),
        )
    return bindings


def restore_in_transaction(
    conn: sqlite3.Connection, record: WorkspaceRecord, name: str, now: str
) -> None:
    """Restore the captured archive episode without changing active focus."""
    changed = conn.execute(
        """UPDATE workspace_records SET archived=0, archived_at=NULL,
               archive_revision=archive_revision+1, name=?, updated_at=?
           WHERE workspace_id=? AND archived=1 AND archive_revision=? AND name=?""",
        (name, now, record.workspace_id, record.archive_revision, record.name),
    )
    if changed.rowcount != 1:
        raise WorkspaceArchiveConflict(record.workspace_id)
