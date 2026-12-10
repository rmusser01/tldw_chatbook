"""Compare content-free server observations with one admitted Database Notes owner."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import sqlite3
from typing import TYPE_CHECKING, Callable, Literal

from pydantic import ValidationError

from tldw_chatbook.Backup_Recovery.activation import execution_scope
from tldw_chatbook.Backup_Recovery.bootstrap import RecoveryRequired
from tldw_chatbook.Backup_Recovery.storage_admission import acquire_storage
from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDBError
from tldw_chatbook.Notes.notes_replica_repository import NotesReplicaRepository
from tldw_chatbook.tldw_api.exceptions import TLDWAPIError
from tldw_chatbook.tldw_api.sync_schemas import SyncV2NotesInventoryCounts

if TYPE_CHECKING:
    from tldw_chatbook.runtime_policy.server_context import RuntimeServerContextProvider

Binding = tuple[str, str, str, str, str | None, int, int]


@dataclass(frozen=True)
class NotesInventoryAssessment:
    """A read-only observation. No result authorizes first link or publication."""

    status: Literal[
        "observed",
        "review_required",
        "history_required",
        "unavailable",
        "restart_required",
    ]
    reason: str | None = None
    counts: SyncV2NotesInventoryCounts | None = None
    through_server_cursor: int | None = None
    local_receipt_cursor: int | None = None
    _binding: Binding | None = field(default=None, repr=False)


@dataclass(frozen=True)
class _OwnerState:
    receipt_cursor: int
    heads: int
    trashed: int
    divergent: int
    head_cursor: int


def _source_generation(path: Path) -> tuple[int, int]:
    """Sample the same admitted local owner immediately before reading its SQLite state."""
    current = path.stat()
    return current.st_dev, current.st_ino


def _local_state(owner: NotesReplicaRepository) -> _OwnerState:
    """Read scoped Notes receipts, current heads and their product witnesses in one SQLite snapshot."""
    conn = owner.db.get_connection()
    if conn.in_transaction:
        raise ValueError("uncommitted Notes owner")
    row = conn.execute(
        """SELECT (SELECT coalesce(max(server_cursor),0) FROM note_sync_replica_receipts
                    WHERE server_profile_id=? AND authenticated_principal_id=? AND dataset_id=?),
                  count(*), coalesce(sum(h.deleted),0),
                  coalesce(sum(CASE WHEN h.synced_local_version=0 THEN n.id IS NOT NULL
                          ELSE n.id IS NULL OR w.local_note_id IS NULL OR n.version<>h.synced_local_version
                          OR n.deleted<>h.deleted END),0), coalesce(max(h.server_cursor),0)
           FROM note_sync_replica_heads h LEFT JOIN notes n ON n.id=h.local_note_id
           LEFT JOIN note_sync_replica_rows w ON w.local_note_id=n.id
           WHERE h.server_profile_id=? AND h.authenticated_principal_id=? AND h.dataset_id=?""",
        (*owner.scope, *owner.scope),
    ).fetchone()
    return _OwnerState(*row)


def _summarize(
    binding: Binding,
    local: _OwnerState,
    through: int,
    counts: SyncV2NotesInventoryCounts,
) -> NotesInventoryAssessment:
    if counts.untracked or counts.divergent or counts.held:
        status, reason = "review_required", "server_notes_require_review"
    elif through > local.receipt_cursor:
        status, reason = "history_required", "notes_history_pending"
    elif (
        local.divergent
        or local.head_cursor != local.receipt_cursor
        or (local.heads, local.trashed) != (counts.projected, counts.trashed)
    ):
        status, reason = "review_required", "local_owner_disagrees"
    else:
        # A high receipt cursor and aggregate agreement do not prove a contiguous
        # delivery checkpoint or an unchanged inventory behind positional paging.
        status, reason = "observed", None
    return NotesInventoryAssessment(
        status, reason, counts, through, local.receipt_cursor, binding
    )


def _enrollment_revision(
    profile: dict | None,
    owner: NotesReplicaRepository,
    device_id: str,
    workspace_scope: str | None,
) -> str | None:
    """Return the currently persisted revision of this exact server-trusted enrollment."""
    if not isinstance(profile, dict):
        return None
    identity = (
        profile.get("server_profile_id"),
        profile.get("authenticated_principal_id"),
        profile.get("dataset_id"),
        profile.get("device_id"),
        profile.get("workspace_scope"),
    )
    metadata = profile.get("dry_run_metadata")
    if (
        identity != (*owner.scope, device_id, workspace_scope)
        or profile.get("source_authority") != "server"
        or profile.get("profile_mode") != "local_first_sync"
        or not isinstance(metadata, dict)
        or metadata.get("encryption_policy") != "server_trusted_v1"
        or not isinstance(metadata.get("domains"), list)
        or "notes.note" not in metadata["domains"]
    ):
        return None
    revision = profile.get("updated_at")
    return revision if isinstance(revision, str) and revision else None


async def assess_inventory(
    owner: NotesReplicaRepository,
    provider: RuntimeServerContextProvider | None,
    *,
    device_id: str,
    workspace_scope: str | None,
    read_enrollment: Callable[[], dict | None],
    previous: NotesInventoryAssessment | None,
    limit: int,
    max_pages: int,
) -> NotesInventoryAssessment:
    """Pin the authenticated transport and storage across a bounded full scan. Discard partial counts."""
    if (
        type(limit) is not int
        or not 1 <= limit <= 100
        or type(max_pages) is not int
        or not 1 <= max_pages <= 1000
    ):
        raise ValueError("Invalid Notes inventory scan bounds")
    if (
        not isinstance(owner, NotesReplicaRepository)
        or not callable(getattr(provider, "sync_client_for_principal", None))
        or not isinstance(device_id, str)
        or not device_id.strip()
    ):
        return NotesInventoryAssessment("unavailable", "source_unavailable")
    path = Path(owner.db_path)
    try:
        with (
            acquire_storage(path) as lease,
            execution_scope(
                ("config", "runtime.sync_state", "db.chachanotes.primary"),
                path,
                retained=lease,
            ) as allowed,
        ):
            if not allowed:
                return NotesInventoryAssessment("unavailable", "source_unavailable")
            binding = (
                *owner.scope,
                device_id,
                workspace_scope,
                *_source_generation(path),
            )
            if previous is not None and previous._binding != binding:
                return NotesInventoryAssessment(
                    "unavailable", "previous_source_mismatch"
                )
            with provider.sync_client_for_principal(*owner.scope[:2]) as pinned:
                revision = _enrollment_revision(
                    read_enrollment(), owner, device_id, workspace_scope
                )
                if revision is None:
                    return NotesInventoryAssessment(
                        "unavailable", "enrollment_unavailable"
                    )
                local = _local_state(owner)
                floor = max(
                    local.receipt_cursor,
                    previous.through_server_cursor or 0 if previous is not None else 0,
                )
                total = dict.fromkeys(SyncV2NotesInventoryCounts.model_fields, 0)
                through = None
                offset = 0
                for _ in range(max_pages):
                    lease.execution_context(path)
                    if _source_generation(path) != binding[-2:]:
                        return NotesInventoryAssessment(
                            "unavailable", "source_unavailable"
                        )
                    # The runtime provider pins its credential and revision at entry
                    # and checks again before accepting the result of each await.
                    with provider.sync_client_for_principal(*owner.scope[:2]) as client:
                        if client is not pinned:
                            return NotesInventoryAssessment(
                                "unavailable", "source_unavailable"
                            )
                        fetch = getattr(
                            client, "get_sync_v2_notes_first_link_inventory", None
                        )
                        if not callable(fetch):
                            return NotesInventoryAssessment(
                                "unavailable", "inventory_unavailable"
                            )
                        page = await fetch(
                            dataset_id=owner.dataset_id,
                            device_id=device_id,
                            offset=offset,
                            limit=limit,
                        )
                    if (
                        _enrollment_revision(
                            read_enrollment(), owner, device_id, workspace_scope
                        )
                        != revision
                    ):
                        return NotesInventoryAssessment(
                            "unavailable", "enrollment_changed"
                        )
                    if (page.dataset_id, page.device_id) != (
                        owner.dataset_id,
                        device_id,
                    ):
                        return NotesInventoryAssessment(
                            "unavailable", "inventory_scope_mismatch"
                        )
                    if page.through_server_cursor < floor:
                        return NotesInventoryAssessment(
                            "restart_required", "frontier_regressed"
                        )
                    if through is not None and through != page.through_server_cursor:
                        return NotesInventoryAssessment(
                            "restart_required", "frontier_changed"
                        )
                    through = page.through_server_cursor
                    count = page.counts.total
                    if count > limit or (
                        not page.scan_complete
                        and (not count or page.next_offset != offset + count)
                    ):
                        return NotesInventoryAssessment(
                            "unavailable", "invalid_inventory"
                        )
                    for name, value in page.counts.model_dump().items():
                        total[name] += value
                    if page.scan_complete:
                        lease.execution_context(path)
                        if (
                            _source_generation(path) != binding[-2:]
                            or _local_state(owner) != local
                        ):
                            return NotesInventoryAssessment(
                                "restart_required", "local_owner_changed"
                            )
                        return _summarize(
                            binding, local, through, SyncV2NotesInventoryCounts(**total)
                        )
                    offset += count
                return NotesInventoryAssessment("unavailable", "page_limit")
    except ValidationError:
        return NotesInventoryAssessment("unavailable", "invalid_inventory")
    except TLDWAPIError:
        return NotesInventoryAssessment("unavailable", "inventory_unavailable")
    except (OSError, ValueError, RecoveryRequired, sqlite3.Error, CharactersRAGDBError):
        return NotesInventoryAssessment("unavailable", "source_unavailable")
