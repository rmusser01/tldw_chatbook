"""SyncStateRepository persistence adapter for Calendar Sync v2 mirroring."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from tldw_chatbook.Calendar_Interop.calendar_mirror_models import (
    CalendarMirrorConflict,
    CalendarMirrorJournal,
    CalendarMirrorScope,
)
from tldw_chatbook.Sync_Interop.sync_state import SourceAuthority
from tldw_chatbook.Sync_Interop.sync_state_repository import (
    SyncIdentityMappingRecord,
    SyncStateRepository,
)

DOMAIN = "calendar"
BASELINES_CURSOR_COLLECTION = "calendar_mirror_baselines"
JOURNAL_CURSOR_COLLECTION = "calendar_mirror_journal"
CONFLICT_DATASET_ID = "calendar.local_server_mirror"

_DEFAULT_RECOVERY_OPTIONS: dict[str, str] = {
    "keep-local": "Keep local calendar item and push it to server",
    "accept-remote": "Accept server calendar item and overwrite local replica",
    "duplicate-fork": "Keep both copies by creating a separate local copy",
    "defer-later": "Defer conflict resolution for later review",
}


def _resolve_source_authority(scope: CalendarMirrorScope) -> SourceAuthority:
    return "local" if scope.source_authority == "local" else "server"


def _parse_optional_int(value: Any) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _matches_scope(
    record: SyncIdentityMappingRecord,
    scope: CalendarMirrorScope,
    source_authority: SourceAuthority,
) -> bool:
    return (
        record.source_authority == source_authority
        and record.server_profile_id == scope.server_profile_id
        and record.authenticated_principal_id == scope.authenticated_principal_id
        and record.workspace_scope == scope.workspace_scope
        and record.domain == DOMAIN
    )


def _baseline_entity_type(key: str, entry: Mapping[str, Any]) -> str | None:
    explicit = entry.get("entity_type")
    if isinstance(explicit, str) and explicit.strip():
        return explicit.strip()
    if ":" in key:
        prefix = key.split(":", 1)[0].strip()
        if prefix:
            return prefix
    return None


def _iter_superseded_ids(entry: Mapping[str, Any], singular_key: str, plural_key: str) -> list[int]:
    result: list[int] = []
    single = _parse_optional_int(entry.get(singular_key))
    if single is not None:
        result.append(single)
    plural = entry.get(plural_key)
    if isinstance(plural, (list, tuple, set)):
        for raw in plural:
            parsed = _parse_optional_int(raw)
            if parsed is not None:
                result.append(parsed)
    return result


def _bind_pair(
    l2r: dict[int, int],
    r2l: dict[int, int],
    local_id: int,
    remote_id: int,
) -> None:
    """Insert a strict 1:1 pair, evicting any prior partner from both dicts."""
    prev_remote = l2r.pop(local_id, None)
    if prev_remote is not None and r2l.get(prev_remote) == local_id:
        r2l.pop(prev_remote, None)

    prev_local = r2l.pop(remote_id, None)
    if prev_local is not None and l2r.get(prev_local) == remote_id:
        l2r.pop(prev_local, None)

    l2r[local_id] = remote_id
    r2l[remote_id] = local_id


def _apply_baseline_entry(
    local_to_remote: dict[str, dict[int, int]],
    remote_to_local: dict[str, dict[int, int]],
    key: str,
    entry: Mapping[str, Any],
) -> None:
    entity_type = _baseline_entity_type(key, entry)
    if not entity_type:
        return
    local_id = _parse_optional_int(entry.get("local_id"))
    remote_id = _parse_optional_int(entry.get("remote_id"))
    if local_id is None or remote_id is None:
        return

    l2r = local_to_remote.setdefault(entity_type, {})
    r2l = remote_to_local.setdefault(entity_type, {})

    for dead_local in _iter_superseded_ids(
        entry, "superseded_local_id", "superseded_local_ids"
    ):
        dead_partner = l2r.pop(dead_local, None)
        if dead_partner is not None and r2l.get(dead_partner) == dead_local:
            r2l.pop(dead_partner, None)

    for dead_remote in _iter_superseded_ids(
        entry, "superseded_remote_id", "superseded_remote_ids"
    ):
        dead_partner = r2l.pop(dead_remote, None)
        if dead_partner is not None and l2r.get(dead_partner) == dead_remote:
            l2r.pop(dead_partner, None)

    _bind_pair(l2r, r2l, local_id, remote_id)


class CalendarMirrorStore:
    """Persistence adapter backed exclusively by ``SyncStateRepository`` public APIs."""

    def __init__(self, repo: SyncStateRepository) -> None:
        self._repo = repo

    @property
    def repo(self) -> SyncStateRepository:
        """Underlying ``SyncStateRepository`` instance."""
        return self._repo

    def load_identity_maps(
        self,
        scope: CalendarMirrorScope,
    ) -> tuple[dict[str, dict[int, int]], dict[str, dict[int, int]]]:
        """Load active bidirectional ID maps merging immutable mappings with live baselines.

        Tombstoned baseline entries are applied first (so superseded tombstones
        still evict dead IDs from ``sync_identity_mappings`` without dropping the
        latest tombstoned pair), followed by active baseline entries so any live
        replacement always wins cleanly over an older tombstone.
        """
        source_authority = _resolve_source_authority(scope)
        local_to_remote: dict[str, dict[int, int]] = {"calendar": {}, "item": {}}
        remote_to_local: dict[str, dict[int, int]] = {"calendar": {}, "item": {}}

        records = self._repo.list_identity_mappings(
            source_authority=source_authority,
            server_profile_id=scope.server_profile_id,
            authenticated_principal_id=scope.authenticated_principal_id,
            workspace_scope=scope.workspace_scope,
            domain=DOMAIN,
        )
        for rec in records:
            if not _matches_scope(rec, scope, source_authority):
                continue
            if rec.mapping_status == "conflict":
                continue
            local_id = _parse_optional_int(rec.local_entity_id)
            remote_id = _parse_optional_int(rec.remote_entity_id)
            if local_id is None or remote_id is None:
                continue
            l2r = local_to_remote.setdefault(rec.entity_type, {})
            r2l = remote_to_local.setdefault(rec.entity_type, {})
            _bind_pair(l2r, r2l, local_id, remote_id)

        baselines = self.load_baselines(scope)
        for key, entry in baselines.items():
            if bool(entry.get("deleted")):
                _apply_baseline_entry(local_to_remote, remote_to_local, key, entry)

        for key, entry in baselines.items():
            if not bool(entry.get("deleted")):
                _apply_baseline_entry(local_to_remote, remote_to_local, key, entry)

        return local_to_remote, remote_to_local

    def bind_identity_once(
        self,
        scope: CalendarMirrorScope,
        entity_type: str,
        local_id: int,
        remote_id: int,
        details: Mapping[str, Any] | None = None,
    ) -> bool:
        """Append an immutable 1:1 identity binding only if neither side is bound.

        Returns ``True`` when a new mapping row is inserted and ``False`` when
        either ``local_id`` or ``remote_id`` already has a binding in this scope,
        preventing duplicate-insert conflicts in ``sync_conflict_reports``.
        """
        source_authority = _resolve_source_authority(scope)
        local_str = str(int(local_id))
        remote_str = str(int(remote_id))

        existing = self._repo.list_identity_mappings(
            source_authority=source_authority,
            server_profile_id=scope.server_profile_id,
            authenticated_principal_id=scope.authenticated_principal_id,
            workspace_scope=scope.workspace_scope,
            domain=DOMAIN,
            entity_type=entity_type,
        )
        for rec in existing:
            if not _matches_scope(rec, scope, source_authority):
                continue
            if rec.local_entity_id == local_str or rec.remote_entity_id == remote_str:
                return False

        self._repo.record_identity_mapping(
            source_authority=source_authority,
            server_profile_id=scope.server_profile_id,
            authenticated_principal_id=scope.authenticated_principal_id,
            workspace_scope=scope.workspace_scope,
            domain=DOMAIN,
            entity_type=entity_type,
            local_entity_id=local_str,
            remote_entity_id=remote_str,
            mapping_status="confirmed",
            details=dict(details) if details else None,
        )
        return True

    def load_baselines(self, scope: CalendarMirrorScope) -> dict[str, dict[str, Any]]:
        """Load persisted three-way baseline digests from ``remote_pull_cursors``."""
        record = self._repo.get_remote_pull_cursor(
            source_authority=_resolve_source_authority(scope),
            server_profile_id=scope.server_profile_id,
            authenticated_principal_id=scope.authenticated_principal_id,
            workspace_scope=scope.workspace_scope,
            domain=DOMAIN,
            remote_collection=BASELINES_CURSOR_COLLECTION,
        )
        if not record.cursor:
            return {}
        loaded = json.loads(record.cursor)
        if not isinstance(loaded, Mapping):
            return {}
        return {
            str(key): dict(value)
            for key, value in loaded.items()
            if isinstance(value, Mapping)
        }

    def save_baselines(
        self,
        scope: CalendarMirrorScope,
        baselines: Mapping[str, Mapping[str, Any]],
    ) -> None:
        """Upsert three-way baseline digests into ``remote_pull_cursors``."""
        payload = {str(key): dict(value) for key, value in baselines.items()}
        encoded = json.dumps(payload, separators=(",", ":"), sort_keys=True, ensure_ascii=True)
        self._repo.set_remote_pull_cursor(
            source_authority=_resolve_source_authority(scope),
            server_profile_id=scope.server_profile_id,
            authenticated_principal_id=scope.authenticated_principal_id,
            workspace_scope=scope.workspace_scope,
            domain=DOMAIN,
            remote_collection=BASELINES_CURSOR_COLLECTION,
            cursor=encoded,
        )

    def load_journal(self, scope: CalendarMirrorScope) -> CalendarMirrorJournal | None:
        """Load the persisted crash-resume journal from ``remote_pull_cursors``."""
        record = self._repo.get_remote_pull_cursor(
            source_authority=_resolve_source_authority(scope),
            server_profile_id=scope.server_profile_id,
            authenticated_principal_id=scope.authenticated_principal_id,
            workspace_scope=scope.workspace_scope,
            domain=DOMAIN,
            remote_collection=JOURNAL_CURSOR_COLLECTION,
        )
        if not record.cursor:
            return None
        loaded = json.loads(record.cursor)
        if not isinstance(loaded, Mapping):
            return None
        return CalendarMirrorJournal.from_dict(loaded)

    def save_journal(
        self,
        scope: CalendarMirrorScope,
        journal: CalendarMirrorJournal | None,
    ) -> None:
        """Upsert or clear the crash-resume journal in ``remote_pull_cursors``."""
        encoded = (
            json.dumps(journal.to_dict(), separators=(",", ":"), sort_keys=True, ensure_ascii=True)
            if journal is not None
            else None
        )
        self._repo.set_remote_pull_cursor(
            source_authority=_resolve_source_authority(scope),
            server_profile_id=scope.server_profile_id,
            authenticated_principal_id=scope.authenticated_principal_id,
            workspace_scope=scope.workspace_scope,
            domain=DOMAIN,
            remote_collection=JOURNAL_CURSOR_COLLECTION,
            cursor=encoded,
        )

    def record_conflict(
        self,
        scope: CalendarMirrorScope,
        conflict: CalendarMirrorConflict,
        resolution_status: str = "open",
        *,
        details: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Persist or update a Calendar conflict row in ``sync_v2_conflict_reviews``."""
        merged_details: dict[str, Any] = {
            "entity_type": conflict.entity_type,
            "local_id": conflict.local_id,
            "remote_id": conflict.remote_id,
            "local_digest": conflict.local_digest,
            "remote_digest": conflict.remote_digest,
            "baseline_digest": conflict.baseline_digest,
        }
        if details:
            merged_details.update(details)

        item_label = conflict.item_label.strip() or (
            f"Calendar item {conflict.local_id or conflict.remote_id or 'unknown'}"
        )
        return self._repo.record_sync_v2_conflict_review(
            server_profile_id=scope.server_profile_id,
            authenticated_principal_id=scope.authenticated_principal_id,
            workspace_scope=scope.workspace_scope,
            dataset_id=CONFLICT_DATASET_ID,
            domain=DOMAIN,
            item_label=item_label,
            cause=conflict.cause,
            local_summary=conflict.local_summary,
            remote_summary=conflict.remote_summary,
            source_conflict_key=conflict.conflict_key,
            conflict_kind=conflict.kind,
            recovery_options=_DEFAULT_RECOVERY_OPTIONS,
            details=merged_details,
            resolution_status=resolution_status,
        )

    def list_open_conflicts(
        self,
        scope: CalendarMirrorScope,
        *,
        resolution_status: str | None = "open",
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        """List Calendar conflict review rows for this scope (defaulting to ``open``)."""
        return self._repo.list_sync_v2_conflict_reviews(
            server_profile_id=scope.server_profile_id,
            authenticated_principal_id=scope.authenticated_principal_id,
            workspace_scope=scope.workspace_scope,
            dataset_id=CONFLICT_DATASET_ID,
            domains=[DOMAIN],
            resolution_status=resolution_status,
            limit=limit,
        )

    def record_report(
        self,
        scope: CalendarMirrorScope,
        *,
        dry_run: bool,
        payload: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Persist a preview or apply summary in ``mirror_reports``."""
        report_payload = dict(payload)
        report_payload["dry_run"] = bool(dry_run)
        report_payload["write_enabled"] = (
            False if dry_run else bool(report_payload.get("write_enabled", True))
        )
        return self._repo.record_mirror_report(
            source_authority=_resolve_source_authority(scope),
            server_profile_id=scope.server_profile_id,
            authenticated_principal_id=scope.authenticated_principal_id,
            workspace_scope=scope.workspace_scope,
            domain=DOMAIN,
            report=report_payload,
        )


__all__ = [
    "BASELINES_CURSOR_COLLECTION",
    "CONFLICT_DATASET_ID",
    "DOMAIN",
    "JOURNAL_CURSOR_COLLECTION",
    "CalendarMirrorStore",
]
