"""Three-way Calendar Sync v2 local<->server mirror reconciliation and crash-resume executor."""

from __future__ import annotations

import re
import uuid
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import replace
from datetime import date, datetime, time, timedelta, timezone
from typing import Any

from tldw_chatbook.Calendar_Interop.calendar_mirror_models import (
    MIRROR_UUID_METADATA_KEY,
    CalendarMirrorApplyResult,
    CalendarMirrorConflict,
    CalendarMirrorConflictKind,
    CalendarMirrorJournal,
    CalendarMirrorJournalStep,
    CalendarMirrorOperation,
    CalendarMirrorPlan,
    CalendarMirrorResolution,
    CalendarMirrorScope,
    CalendarMirrorSkipped,
    canonical_calendar_digest,
    canonical_item_digest,
    canonical_overlay_digest,
)
from tldw_chatbook.Calendar_Interop.calendar_mirror_store import CalendarMirrorStore
from tldw_chatbook.Calendar_Interop.constants import (
    CALENDAR_SOURCE_OWNER_LINKED_PROJECTION,
    CALENDAR_SOURCE_OWNER_PROVIDER,
    CALENDAR_SOURCE_OWNER_TLDW,
    LOCAL_OWNER_USER_ID,
)
from tldw_chatbook.Calendar_Interop.errors import (
    CalendarItemNotFound,
    CalendarSyncError,
    CalendarValidationError,
)
from tldw_chatbook.Calendar_Interop.local_calendar_db import (
    CalendarAnnotationRow,
    CalendarItemRow,
    CalendarLinkRow,
    CalendarRecurrenceRow,
    LocalCalendarDB,
)
from tldw_chatbook.Calendar_Interop.view_service import _merge_tags
from tldw_chatbook.Sync_Interop.sync_state_repository import SyncStateRepository
from tldw_chatbook.Utils.timestamps import utc_now_iso
from tldw_chatbook.runtime_policy.types import PolicyDeniedError

POLICY_ACTION_DRY_RUN = "sync.v2.dry_run.server"
POLICY_ACTION_PUSH = "sync.v2.push.server"

_VALID_RESOLUTIONS = frozenset(
    {"keep-local", "accept-remote", "duplicate-fork", "defer-later"}
)
_VIEW_SYNTHESIZED_METADATA_KEYS = frozenset({"timezone", "item_start_at", "item_due_at"})
_SECRET_REDACTION_RE = re.compile(
    r"(?i)(bearer\s+[A-Za-z0-9\-._~+/]+=*|"
    r"basic\s+\S+|"
    r"(?:(?:x-)?api[_-]?key|token|password|secret)\s*[:=]\s*\S+)"
)


def _strip_view_synthesized_metadata(metadata: Mapping[str, Any] | None) -> dict[str, Any]:
    """Return metadata without keys synthesized on-the-fly by CalendarViewService."""
    if not isinstance(metadata, Mapping):
        return {}
    return {
        str(k): v
        for k, v in metadata.items()
        if str(k) not in _VIEW_SYNTHESIZED_METADATA_KEYS
    }


def _redact_error(exc: Exception) -> str:
    raw = f"{type(exc).__name__}: {exc}".strip()
    redacted = _SECRET_REDACTION_RE.sub("[REDACTED]", raw)
    return redacted[:500]


def _normalize_tags(tags: Iterable[Any] | None) -> list[str]:
    if not tags:
        return []
    seen: set[str] = set()
    cleaned: list[str] = []
    for raw in tags:
        if raw is None:
            continue
        tag = str(raw).strip()
        if tag and tag not in seen:
            seen.add(tag)
            cleaned.append(tag)
    return sorted(cleaned)


def _link_key(link: Any) -> tuple[str, str, str, str]:
    if isinstance(link, Mapping):
        return (
            str(link.get("target_type") or "").strip(),
            str(link.get("target_id") or "").strip(),
            str(link.get("label") or ""),
            str(link.get("url") or ""),
        )
    return (
        str(getattr(link, "target_type", "") or "").strip(),
        str(getattr(link, "target_id", "") or "").strip(),
        str(getattr(link, "label", "") or ""),
        str(getattr(link, "url", "") or ""),
    )


def _annotation_key(annotation: Any) -> tuple[str, tuple[str, ...]] | None:
    if isinstance(annotation, Mapping):
        raw_body = annotation.get("body")
        raw_tags = annotation.get("tags") or ()
    else:
        raw_body = getattr(annotation, "body", "")
        raw_tags = getattr(annotation, "tags", None) or ()
    body = str(raw_body or "").strip()
    if not body:
        return None
    return (body, tuple(_normalize_tags(raw_tags)))


def _combined_digest(item_digest: str | None, overlay_digest: str | None) -> str | None:
    if item_digest is None and overlay_digest is None:
        return None
    return f"{item_digest or ''}:{overlay_digest or ''}"


def _parse_temporal_utc(value: str | None) -> tuple[datetime | None, bool]:
    """Parse an ISO date or datetime string into ``(utc_datetime, is_date_only)``."""
    if not value:
        return None, False
    text = str(value).strip()
    if not text:
        return None, False
    try:
        if "T" in text or "t" in text or " " in text:
            parsed = datetime.fromisoformat(text)
            if parsed.tzinfo is None:
                return parsed.replace(tzinfo=timezone.utc), False
            return parsed.astimezone(timezone.utc), False
        parsed_date = date.fromisoformat(text)
        return datetime.combine(parsed_date, time.min, tzinfo=timezone.utc), True
    except ValueError:
        return None, False


def _anchor_in_window(
    anchor_start: str | None,
    anchor_end: str | None,
    win_start_dt: datetime,
    win_end_dt: datetime,
    *,
    all_day: bool = False,
) -> bool:
    """Return True only when an item's anchor provably falls inside ``[win_start_dt, win_end_dt)``."""
    start_dt, start_date_only = _parse_temporal_utc(anchor_start)
    if start_dt is None:
        return False
    end_dt, end_date_only = _parse_temporal_utc(anchor_end) if anchor_end else (None, False)
    if end_dt is None:
        end_dt = start_dt
        end_date_only = start_date_only

    if all_day or start_date_only or end_date_only:
        start_d = start_dt.date()
        end_d = end_dt.date()
        win_start_d = win_start_dt.date()
        win_end_d = win_end_dt.date()
        # Require strict interior dates for civil/all-day items so timezone offsets
        # around the half-open [win_start, win_end) boundary never cause false deletes.
        return start_d > win_start_d and end_d < win_end_d

    if end_dt <= start_dt:
        return win_start_dt <= start_dt < win_end_dt
    return start_dt < win_end_dt and end_dt > win_start_dt


def _baseline_key(entity_type: str, local_id: int) -> str:
    return f"{entity_type}:{int(local_id)}"


def _summarize_snapshot(side_label: str, snapshot: Mapping[str, Any]) -> str:
    title = str(snapshot.get("title") or "Untitled").strip()
    when = snapshot.get("start_at") or snapshot.get("due_at") or "undated"
    tags = _normalize_tags(snapshot.get("local_tags"))
    tag_suffix = f" [tags: {', '.join(tags)}]" if tags else ""
    return f"{side_label}: {title} ({when}){tag_suffix}"


def _conflict_to_dict(conflict: CalendarMirrorConflict) -> dict[str, Any]:
    return {
        "conflict_key": conflict.conflict_key,
        "kind": conflict.kind,
        "entity_type": conflict.entity_type,
        "local_id": conflict.local_id,
        "remote_id": conflict.remote_id,
        "item_label": conflict.item_label,
        "cause": conflict.cause,
        "local_summary": conflict.local_summary,
        "remote_summary": conflict.remote_summary,
        "local_digest": conflict.local_digest,
        "remote_digest": conflict.remote_digest,
        "baseline_digest": conflict.baseline_digest,
    }


def _conflict_from_dict(data: Mapping[str, Any]) -> CalendarMirrorConflict:
    return CalendarMirrorConflict(
        conflict_key=str(data["conflict_key"]),
        kind=data["kind"],
        entity_type="item",
        local_id=int(data["local_id"]) if data.get("local_id") is not None else None,
        remote_id=int(data["remote_id"]) if data.get("remote_id") is not None else None,
        item_label=str(data.get("item_label") or ""),
        cause=str(data.get("cause") or ""),
        local_summary=str(data.get("local_summary") or ""),
        remote_summary=str(data.get("remote_summary") or ""),
        local_digest=str(data["local_digest"]) if data.get("local_digest") is not None else None,
        remote_digest=str(data["remote_digest"]) if data.get("remote_digest") is not None else None,
        baseline_digest=(
            str(data["baseline_digest"]) if data.get("baseline_digest") is not None else None
        ),
    )


def _snapshot_digests(snapshot: Mapping[str, Any]) -> tuple[str, str]:
    item_digest = canonical_item_digest(snapshot)
    overlay_digest = canonical_overlay_digest(
        local_tags=snapshot.get("local_tags"),
        links=snapshot.get("links"),
        annotations=snapshot.get("annotations"),
    )
    return item_digest, overlay_digest


def _collect_superseded_ids(
    existing_entry: Mapping[str, Any] | None,
    singular_key: str,
    plural_key: str,
    extra_id: int | None = None,
) -> list[int]:
    collected: list[int] = []
    if existing_entry:
        single = existing_entry.get(singular_key)
        if single is not None:
            collected.append(int(single))
        plural = existing_entry.get(plural_key)
        if isinstance(plural, (list, tuple, set)):
            for raw in plural:
                if raw is not None:
                    val = int(raw)
                    if val not in collected:
                        collected.append(val)
    if extra_id is not None and int(extra_id) not in collected:
        collected.append(int(extra_id))
    return collected


def _build_local_snapshot(
    item: CalendarItemRow,
    *,
    tag_overlays: Sequence[CalendarAnnotationRow],
    links: Sequence[CalendarLinkRow],
    annotations: Sequence[CalendarAnnotationRow],
    recurrence: CalendarRecurrenceRow | None,
) -> dict[str, Any]:
    merged_tags = _merge_tags(item.local_tags, tag_overlays)
    return {
        "calendar_id": item.calendar_id,
        "kind": item.kind,
        "title": item.title,
        "description": item.description,
        "location": item.location,
        "start_at": item.start_at,
        "end_at": item.end_at,
        "due_at": item.due_at,
        "timezone": item.timezone,
        "all_day": bool(item.all_day),
        "status": item.status,
        "local_tags": merged_tags,
        "metadata": dict(item.metadata),
        "links": [
            {
                "target_type": link.target_type,
                "target_id": link.target_id,
                "label": link.label,
                "url": link.url,
                "metadata": dict(link.metadata),
            }
            for link in links
        ],
        "annotations": [
            {
                "body": ann.body,
                "tags": list(ann.tags),
            }
            for ann in annotations
            if str(ann.body or "").strip()
        ],
        "recurrence": (
            {
                "rrule": recurrence.rrule,
                "rdate": list(recurrence.rdate) if recurrence.rdate is not None else None,
                "exdate": list(recurrence.exdate) if recurrence.exdate is not None else None,
                "timezone": recurrence.timezone,
            }
            if recurrence is not None
            else None
        ),
    }


def _opt_mapping_dict(value: Any) -> dict[str, Any]:
    return dict(value) if isinstance(value, Mapping) else {}


def _build_remote_snapshot(
    item: Any,
    *,
    links: Sequence[Any],
    annotations: Sequence[Any],
) -> dict[str, Any]:
    raw_metadata = getattr(item, "metadata", None)
    metadata = dict(raw_metadata) if isinstance(raw_metadata, Mapping) else {}
    return {
        "calendar_id": getattr(item, "calendar_id", None),
        "kind": str(getattr(item, "kind", "event") or "event"),
        "title": str(getattr(item, "title", "") or ""),
        "description": getattr(item, "description", None),
        "location": getattr(item, "location", None),
        "start_at": getattr(item, "start_at", None),
        "end_at": getattr(item, "end_at", None),
        "due_at": getattr(item, "due_at", None),
        "timezone": None,
        "all_day": bool(getattr(item, "all_day", False)),
        "status": str(getattr(item, "status", None) or "confirmed"),
        "local_tags": _normalize_tags(getattr(item, "local_tags", None)),
        "metadata": metadata,
        "links": [
            {
                "target_type": str(getattr(link, "target_type", "") or ""),
                "target_id": str(getattr(link, "target_id", "") or ""),
                "label": getattr(link, "label", None),
                "url": getattr(link, "url", None),
                "metadata": _opt_mapping_dict(getattr(link, "metadata", None)),
            }
            for link in links
        ],
        "annotations": [
            {
                "body": str(getattr(ann, "body", "") or ""),
                "tags": list(getattr(ann, "tags", None) or []),
            }
            for ann in annotations
            if str(getattr(ann, "body", "") or "").strip()
        ],
        "recurrence": None,
    }


def _scan_window_for_item(
    journal: CalendarMirrorJournal,
    snapshot: Mapping[str, Any],
) -> tuple[str, str]:
    """Return a server-safe <=365d scan window covering ``snapshot``'s anchor."""
    anchor = snapshot.get("start_at") or snapshot.get("due_at")
    anchor_dt, _ = _parse_temporal_utc(anchor)
    end_dt, _ = _parse_temporal_utc(snapshot.get("end_at"))
    upper_dt = max(anchor_dt, end_dt) if (anchor_dt is not None and end_dt is not None) else anchor_dt

    def _bounded_anchor_window(start_anchor: datetime, end_anchor: datetime) -> tuple[str, str]:
        start_bound = start_anchor - timedelta(days=7)
        end_bound = end_anchor + timedelta(days=7)
        if end_bound - start_bound > timedelta(days=365):
            end_bound = start_bound + timedelta(days=365)
        return (
            start_bound.isoformat().replace("+00:00", "Z"),
            end_bound.isoformat().replace("+00:00", "Z"),
        )

    if anchor_dt is not None and upper_dt is not None:
        if snapshot.get("recurrence") is None:
            return _bounded_anchor_window(anchor_dt, upper_dt)
        win_start_dt, _ = _parse_temporal_utc(journal.window_start)
        win_end_dt, _ = _parse_temporal_utc(journal.window_end)
        if (
            win_start_dt is not None
            and win_end_dt is not None
            and not (win_start_dt <= anchor_dt < win_end_dt)
        ):
            return _bounded_anchor_window(anchor_dt, upper_dt)
    return journal.window_start, journal.window_end


class CalendarMirrorService:
    """Explicit, review-first, crash-resumable Calendar local<->server mirror engine."""

    def __init__(
        self,
        local_service: Any,
        server_service: Any,
        sync_state_repo: SyncStateRepository,
        *,
        scope_provider: Callable[[], CalendarMirrorScope],
        policy_enforcer: Any | None = None,
    ) -> None:
        self._local_service = local_service
        self._server_service = server_service
        self._sync_state_repo = sync_state_repo
        self._store = CalendarMirrorStore(sync_state_repo)
        self._scope_provider = scope_provider
        self._policy_enforcer = policy_enforcer

    def _local_db(self) -> LocalCalendarDB:
        return self._local_service.db

    def _author_user_id(self) -> int:
        raw = getattr(self._local_service, "author_user_id", LOCAL_OWNER_USER_ID)
        return int(raw) if raw is not None else LOCAL_OWNER_USER_ID

    def _resolve_scope(self) -> CalendarMirrorScope:
        scope = self._scope_provider()
        if not isinstance(scope, CalendarMirrorScope):
            raise CalendarValidationError("scope_provider must return CalendarMirrorScope")
        return scope

    def _enforce(self, action_id: str) -> None:
        if self._policy_enforcer is None:
            return
        require_allowed = getattr(self._policy_enforcer, "require_allowed", None)
        if callable(require_allowed):
            require_allowed(action_id=action_id)
            return
        require_ui_action_allowed = getattr(
            self._policy_enforcer, "require_ui_action_allowed", None
        )
        if callable(require_ui_action_allowed):
            decision = require_ui_action_allowed(action_id=action_id)
            if decision is not None and getattr(decision, "allowed", True) is False:
                raise PolicyDeniedError(
                    action_id=action_id,
                    reason_code=getattr(decision, "reason_code", None)
                    or "authority_denied",
                    user_message=getattr(decision, "user_message", None)
                    or "Calendar mirror action is not allowed.",
                    effective_source=getattr(decision, "effective_source", None)
                    or "server",
                    authority_owner=getattr(decision, "authority_owner", None)
                    or "server",
                )

    def _pending_journal_for_scope(
        self, scope: CalendarMirrorScope
    ) -> CalendarMirrorJournal | None:
        journal = self._store.load_journal(scope)
        if journal is None:
            return None
        if journal.status not in ("running", "failed"):
            return None
        if not any(step.status in ("pending", "in_progress", "failed") for step in journal.steps):
            return None
        return journal

    def pending_journal(self) -> CalendarMirrorJournal | None:
        """Return any incomplete mirror journal awaiting explicit resume."""
        scope = self._resolve_scope()
        return self._pending_journal_for_scope(scope)

    def list_open_conflicts(self) -> list[dict[str, Any]]:
        """List currently open Calendar conflict review rows for the active scope."""
        scope = self._resolve_scope()
        return self._store.list_open_conflicts(scope, resolution_status="open")

    # ------------------------------------------------------------------
    # Three-way preview planner
    # ------------------------------------------------------------------

    async def preview(
        self,
        *,
        window_days: int = 365,
        now: datetime | None = None,
    ) -> CalendarMirrorPlan:
        """Compute a read-only three-way reconciliation plan between local and server calendars."""
        self._enforce(POLICY_ACTION_DRY_RUN)
        scope = self._resolve_scope()

        clamped_days = max(1, min(365, int(window_days)))
        now_utc = now or datetime.now(timezone.utc)
        if now_utc.tzinfo is None:
            now_utc = now_utc.replace(tzinfo=timezone.utc)
        else:
            now_utc = now_utc.astimezone(timezone.utc)

        lookback_days = min(30, clamped_days // 2)
        win_start_dt = now_utc - timedelta(days=lookback_days)
        win_end_dt = win_start_dt + timedelta(days=clamped_days)
        window_start = win_start_dt.isoformat().replace("+00:00", "Z")
        window_end = win_end_dt.isoformat().replace("+00:00", "Z")

        local_to_remote, remote_to_local = self._store.load_identity_maps(scope)
        baselines = self._store.load_baselines(scope)
        cal_l2r = dict(local_to_remote.get("calendar", {}))
        cal_r2l = dict(remote_to_local.get("calendar", {}))
        item_l2r = dict(local_to_remote.get("item", {}))
        item_r2l = dict(remote_to_local.get("item", {}))

        db = self._local_db()
        author_user_id = self._author_user_id()

        local_calendars = db.list_calendars(include_archived=True)
        local_cal_by_id = {cal.id: cal for cal in local_calendars}
        mapped_local_item_ids = list(item_l2r.keys())
        local_items = db.list_items_for_mirror(
            window_start,
            window_end,
            include_item_ids=mapped_local_item_ids,
        )
        local_item_ids = [item.id for item in local_items]
        local_recurrences = db.list_recurrences_for_items(local_item_ids)
        local_tag_overlays = db.list_tag_overlays_for_items(local_item_ids, author_user_id)
        local_links_map = db.list_links_for_items(local_item_ids)

        # Fetch remote calendars & bounded agenda
        remote_cals_resp = await self._server_service.list_calendars(include_archived=False)
        remote_calendars = list(getattr(remote_cals_resp, "items", None) or [])
        remote_cal_by_id = {int(cal.id): cal for cal in remote_calendars}

        remote_agenda = await self._server_service.get_agenda(
            window_start,
            window_end,
            include_scheduled_tasks=False,
        )
        remote_partial = bool(getattr(remote_agenda, "partial", False))
        warnings: list[str] = []
        for raw_warning in getattr(remote_agenda, "warnings", None) or ():
            text = str(raw_warning).strip()
            if text and text not in warnings:
                warnings.append(text)
        if remote_partial:
            partial_msg = (
                "Server agenda response is partial; remote-missing deletions are suppressed."
            )
            if partial_msg not in warnings:
                warnings.append(partial_msg)

        operations: list[CalendarMirrorOperation] = []
        conflicts: list[CalendarMirrorConflict] = []
        skipped: list[CalendarMirrorSkipped] = []

        # 1. Classify calendars (no rename/delete ops due to PR #3019 contract)
        known_remote_cal_ids = sorted(remote_cal_by_id.keys())
        known_local_cal_ids = sorted(local_cal_by_id.keys())

        for cal in local_calendars:
            if cal.archived_at is not None:
                continue
            if cal.id not in cal_l2r:
                operations.append(
                    CalendarMirrorOperation(
                        op_id=f"op:push_calendar_create:local:{cal.id}",
                        op_kind="push_calendar_create",
                        entity_type="calendar",
                        local_id=cal.id,
                        remote_id=None,
                        local_calendar_id=cal.id,
                        remote_calendar_id=None,
                        title=cal.name,
                        summary=f"Create calendar '{cal.name}' on server",
                        payload={
                            "name": cal.name,
                            "description": cal.description,
                            "color": cal.color,
                            "timezone": cal.timezone,
                            "visibility": cal.visibility,
                            "known_remote_calendar_ids": known_remote_cal_ids,
                            "calendar_digest": canonical_calendar_digest(
                                {
                                    "name": cal.name,
                                    "description": cal.description,
                                    "color": cal.color,
                                    "timezone": cal.timezone,
                                    "visibility": cal.visibility,
                                }
                            ),
                        },
                    )
                )

        for rcal in remote_calendars:
            if getattr(rcal, "archived_at", None) is not None:
                continue
            rcal_id = int(rcal.id)
            if rcal_id not in cal_r2l:
                operations.append(
                    CalendarMirrorOperation(
                        op_id=f"op:pull_calendar_create:remote:{rcal_id}",
                        op_kind="pull_calendar_create",
                        entity_type="calendar",
                        local_id=None,
                        remote_id=rcal_id,
                        local_calendar_id=None,
                        remote_calendar_id=rcal_id,
                        title=rcal.name,
                        summary=f"Create local calendar '{rcal.name}' from server",
                        payload={
                            "name": rcal.name,
                            "description": rcal.description,
                            "color": rcal.color,
                            "timezone": rcal.timezone,
                            "visibility": rcal.visibility,
                            "known_local_calendar_ids": known_local_cal_ids,
                            "calendar_digest": canonical_calendar_digest(
                                {
                                    "name": rcal.name,
                                    "description": rcal.description,
                                    "color": rcal.color,
                                    "timezone": rcal.timezone,
                                    "visibility": rcal.visibility,
                                }
                            ),
                        },
                    )
                )

        # 2. Filter local items by ownership
        eligible_local_items: dict[int, CalendarItemRow] = {}
        local_snapshots: dict[int, dict[str, Any]] = {}
        skipped_local_item_ids: set[int] = set()
        for item in local_items:
            if item.provider_owned or item.source_owner == CALENDAR_SOURCE_OWNER_PROVIDER:
                skipped_local_item_ids.add(item.id)
                skipped.append(
                    CalendarMirrorSkipped(
                        entity_type="item",
                        side="local",
                        entity_id=str(item.id),
                        title=item.title,
                        reason="provider_owned",
                    )
                )
                continue
            if item.source_owner == CALENDAR_SOURCE_OWNER_LINKED_PROJECTION:
                skipped_local_item_ids.add(item.id)
                skipped.append(
                    CalendarMirrorSkipped(
                        entity_type="item",
                        side="local",
                        entity_id=str(item.id),
                        title=item.title,
                        reason="linked_projection",
                    )
                )
                continue
            if item.source_owner != CALENDAR_SOURCE_OWNER_TLDW:
                skipped_local_item_ids.add(item.id)
                skipped.append(
                    CalendarMirrorSkipped(
                        entity_type="item",
                        side="local",
                        entity_id=str(item.id),
                        title=item.title,
                        reason=f"unsupported_source_owner:{item.source_owner}",
                    )
                )
                continue

            eligible_local_items[item.id] = item
            if item.deleted_at is None:
                anns = db.list_annotations(item.id, include_tag_overlays=False)
                local_snapshots[item.id] = _build_local_snapshot(
                    item,
                    tag_overlays=local_tag_overlays.get(item.id, ()),
                    links=local_links_map.get(item.id, ()),
                    annotations=anns,
                    recurrence=local_recurrences.get(item.id),
                )

        # 3. Filter remote agenda items by ownership & recurrence
        remote_tldw_items: dict[int, Any] = {}
        remote_snapshots: dict[int, dict[str, Any]] = {}
        seen_remote_skip_keys: set[str] = set()
        skipped_remote_item_ids: set[int] = set()
        recurring_push_only_remote_ids: set[int] = set()
        for local_id, remote_id in item_l2r.items():
            entry = baselines.get(_baseline_key("item", local_id))
            if entry and bool(entry.get("recurring_push_only")):
                recurring_push_only_remote_ids.add(remote_id)

        for r_item in getattr(remote_agenda, "items", None) or ():
            source_owner = str(getattr(r_item, "source_owner", "") or "")
            read_only_reason = str(getattr(r_item, "read_only_reason", "") or "")
            provider_owned = bool(getattr(r_item, "provider_owned", False))
            raw_item_id = getattr(r_item, "calendar_item_id", None)
            entity_key = str(raw_item_id if raw_item_id is not None else getattr(r_item, "id", ""))
            title = str(getattr(r_item, "title", "") or "")

            if (
                provider_owned
                or source_owner == CALENDAR_SOURCE_OWNER_PROVIDER
                or read_only_reason == "provider"
            ):
                if raw_item_id is not None:
                    skipped_remote_item_ids.add(int(raw_item_id))
                dedup_key = f"provider:{entity_key}"
                if dedup_key not in seen_remote_skip_keys:
                    seen_remote_skip_keys.add(dedup_key)
                    skipped.append(
                        CalendarMirrorSkipped(
                            entity_type="item",
                            side="remote",
                            entity_id=entity_key,
                            title=title,
                            reason="provider_owned",
                        )
                    )
                continue

            if (
                source_owner == CALENDAR_SOURCE_OWNER_LINKED_PROJECTION
                or read_only_reason == "linked_projection"
            ):
                if raw_item_id is not None:
                    skipped_remote_item_ids.add(int(raw_item_id))
                dedup_key = f"projection:{entity_key}"
                if dedup_key not in seen_remote_skip_keys:
                    seen_remote_skip_keys.add(dedup_key)
                    skipped.append(
                        CalendarMirrorSkipped(
                            entity_type="item",
                            side="remote",
                            entity_id=entity_key,
                            title=title,
                            reason="linked_projection",
                        )
                    )
                continue

            if source_owner != CALENDAR_SOURCE_OWNER_TLDW:
                if raw_item_id is not None:
                    skipped_remote_item_ids.add(int(raw_item_id))
                dedup_key = f"other:{entity_key}"
                if dedup_key not in seen_remote_skip_keys:
                    seen_remote_skip_keys.add(dedup_key)
                    skipped.append(
                        CalendarMirrorSkipped(
                            entity_type="item",
                            side="remote",
                            entity_id=entity_key,
                            title=title,
                            reason=f"unsupported_source_owner:{source_owner}",
                        )
                    )
                continue

            if getattr(r_item, "recurrence_id", None) is not None:
                if raw_item_id is not None and int(raw_item_id) in recurring_push_only_remote_ids:
                    continue
                if raw_item_id is not None:
                    skipped_remote_item_ids.add(int(raw_item_id))
                dedup_key = f"rec:{raw_item_id if raw_item_id is not None else getattr(r_item, 'recurrence_id', entity_key)}"
                if dedup_key not in seen_remote_skip_keys:
                    seen_remote_skip_keys.add(dedup_key)
                    skipped.append(
                        CalendarMirrorSkipped(
                            entity_type="item",
                            side="remote",
                            entity_id=entity_key,
                            title=title,
                            reason="recurring metadata unavailable on server",
                        )
                    )
                continue

            if raw_item_id is None:
                continue
            remote_id = int(raw_item_id)
            if remote_id in recurring_push_only_remote_ids:
                continue
            if remote_id in remote_tldw_items:
                continue
            remote_tldw_items[remote_id] = r_item

        # Load overlays (links + non-empty annotations) for candidate remote items
        for remote_id, r_item in remote_tldw_items.items():
            if remote_id not in item_r2l:
                raw_rcal = getattr(r_item, "calendar_id", None)
                rcal_id_check = int(raw_rcal) if raw_rcal is not None else None
                if rcal_id_check is None or (
                    rcal_id_check not in cal_r2l and rcal_id_check not in remote_cal_by_id
                ):
                    continue
            raw_links = list(getattr(r_item, "links", None) or [])
            if not raw_links:
                links_resp = await self._server_service.list_links(remote_id)
                raw_links = list(getattr(links_resp, "items", None) or [])
            anns_resp = await self._server_service.list_annotations(remote_id)
            raw_anns = list(getattr(anns_resp, "items", None) or [])
            remote_snapshots[remote_id] = _build_remote_snapshot(
                r_item,
                links=raw_links,
                annotations=raw_anns,
            )

        # 4. Classify mapped items via three-way digest comparison
        for local_id, remote_id in sorted(item_l2r.items()):
            baseline = baselines.get(_baseline_key("item", local_id))
            local_item = eligible_local_items.get(local_id)
            remote_item = remote_tldw_items.get(remote_id)

            # Tombstoned pairs stay quiescent once recorded deleted
            if baseline and bool(baseline.get("deleted")):
                continue

            # Ownership or recurrence transitions on mapped items are skipped, never deleted
            if local_id in skipped_local_item_ids or remote_id in skipped_remote_item_ids:
                continue

            # Recurring push-only series are never pulled or overwritten
            if (baseline and bool(baseline.get("recurring_push_only"))) or (
                local_id in local_recurrences
            ):
                skipped.append(
                    CalendarMirrorSkipped(
                        entity_type="item",
                        side="local",
                        entity_id=str(local_id),
                        title=(
                            local_item.title
                            if local_item is not None
                            else str((baseline or {}).get("title") or f"Item {local_id}")
                        ),
                        reason="recurring series already pushed; server pull unsupported",
                    )
                )
                continue

            local_deleted = local_item is None or local_item.deleted_at is not None
            remote_present = remote_item is not None
            base_item_digest = baseline.get("item_digest") if baseline else None
            base_overlay_digest = baseline.get("overlay_digest") if baseline else None
            base_combined = _combined_digest(base_item_digest, base_overlay_digest)

            if local_deleted and not remote_present:
                item_label = local_item.title if local_item is not None else (
                    str((baseline or {}).get("title") or f"Item {local_id}")
                )
                if remote_partial:
                    warnings.append(
                        f"Skipped delete-baseline check for '{item_label}' (local #{local_id}) "
                        "because server agenda response was partial."
                    )
                    continue

                anchor_start = (
                    baseline.get("anchor_start")
                    if baseline and baseline.get("anchor_start")
                    else (
                        (local_item.start_at or local_item.due_at)
                        if local_item is not None
                        else None
                    )
                )
                anchor_end = (
                    baseline.get("anchor_end")
                    if baseline and baseline.get("anchor_end")
                    else (local_item.end_at if local_item is not None else None)
                )
                item_all_day = (
                    bool(local_item.all_day)
                    if local_item is not None
                    else (
                        bool(baseline["all_day"])
                        if baseline and "all_day" in baseline
                        else False
                    )
                )
                if not _anchor_in_window(
                    anchor_start,
                    anchor_end,
                    win_start_dt,
                    win_end_dt,
                    all_day=item_all_day,
                ):
                    warnings.append(
                        f"Skipped delete-baseline check for '{item_label}' (local #{local_id}) "
                        "because its anchor falls outside the scanned mirror window."
                    )
                    continue

                mapped_remote_cal = (
                    cal_l2r.get(local_item.calendar_id)
                    if local_item is not None
                    else (
                        int(baseline["remote_calendar_id"])
                        if baseline and baseline.get("remote_calendar_id") is not None
                        else None
                    )
                )
                if mapped_remote_cal is not None and mapped_remote_cal not in remote_cal_by_id:
                    warnings.append(
                        f"Skipped delete-baseline check for '{item_label}' (local #{local_id}) "
                        "because its server calendar is not active."
                    )
                    continue

                operations.append(
                    CalendarMirrorOperation(
                        op_id=f"op:advance_baseline:item:{local_id}",
                        op_kind="advance_baseline",
                        entity_type="item",
                        local_id=local_id,
                        remote_id=remote_id,
                        local_calendar_id=local_item.calendar_id if local_item else None,
                        remote_calendar_id=mapped_remote_cal,
                        title=item_label,
                        summary="Mark deleted calendar item pair tombstoned in baseline",
                        payload={"deleted": True, "local_id": local_id, "remote_id": remote_id},
                    )
                )
                continue

            if local_deleted and remote_present:
                remote_snap = remote_snapshots[remote_id]
                rem_item_d, rem_overlay_d = _snapshot_digests(remote_snap)
                remote_changed = (
                    rem_item_d != base_item_digest or rem_overlay_d != base_overlay_digest
                )
                if not remote_changed:
                    operations.append(
                        CalendarMirrorOperation(
                            op_id=f"op:push_item_delete:item:{local_id}:{remote_id}",
                            op_kind="push_item_delete",
                            entity_type="item",
                            local_id=local_id,
                            remote_id=remote_id,
                            local_calendar_id=local_item.calendar_id if local_item else None,
                            remote_calendar_id=remote_snap.get("calendar_id"),
                            title=remote_snap["title"],
                            summary=f"Delete server item '{remote_snap['title']}' deleted locally",
                            payload={
                                "local_id": local_id,
                                "remote_id": remote_id,
                                "title": remote_snap["title"],
                            },
                        )
                    )
                else:
                    conflicts.append(
                        CalendarMirrorConflict(
                            conflict_key=f"item:{local_id}:{remote_id}",
                            kind="local_deleted_remote_modified",
                            entity_type="item",
                            local_id=local_id,
                            remote_id=remote_id,
                            item_label=remote_snap["title"] or f"Item {local_id}",
                            cause="Item was deleted locally while modified on the server.",
                            local_summary=(
                                f"Local: deleted ({local_item.deleted_at})"
                                if local_item and local_item.deleted_at
                                else "Local: deleted"
                            ),
                            remote_summary=_summarize_snapshot("Server", remote_snap),
                            local_digest=None,
                            remote_digest=_combined_digest(rem_item_d, rem_overlay_d),
                            baseline_digest=base_combined,
                            local_payload=None,
                            remote_payload=remote_snap,
                        )
                    )
                continue

            assert local_item is not None
            local_snap = local_snapshots[local_id]
            loc_item_d, loc_overlay_d = _snapshot_digests(local_snap)

            if not remote_present:
                # Partial-window and out-of-window delete safety guardrails
                if remote_partial:
                    warnings.append(
                        f"Skipped remote-delete check for '{local_item.title}' (local #{local_id}) "
                        "because server agenda response was partial."
                    )
                    continue

                anchor_start = (
                    baseline.get("anchor_start")
                    if baseline and baseline.get("anchor_start")
                    else (local_item.start_at or local_item.due_at)
                )
                anchor_end = (
                    baseline.get("anchor_end")
                    if baseline and baseline.get("anchor_end")
                    else local_item.end_at
                )
                if not _anchor_in_window(
                    anchor_start,
                    anchor_end,
                    win_start_dt,
                    win_end_dt,
                    all_day=local_item.all_day,
                ):
                    warnings.append(
                        f"Skipped remote-delete check for '{local_item.title}' (local #{local_id}) "
                        "because its anchor falls outside the scanned mirror window."
                    )
                    continue

                mapped_remote_cal = cal_l2r.get(local_item.calendar_id)
                if mapped_remote_cal is not None and mapped_remote_cal not in remote_cal_by_id:
                    warnings.append(
                        f"Skipped remote-delete check for '{local_item.title}' (local #{local_id}) "
                        "because its server calendar is not active."
                    )
                    continue

                local_changed = (
                    loc_item_d != base_item_digest or loc_overlay_d != base_overlay_digest
                )
                if not local_changed:
                    operations.append(
                        CalendarMirrorOperation(
                            op_id=f"op:pull_item_delete:item:{local_id}:{remote_id}",
                            op_kind="pull_item_delete",
                            entity_type="item",
                            local_id=local_id,
                            remote_id=remote_id,
                            local_calendar_id=local_item.calendar_id,
                            remote_calendar_id=mapped_remote_cal,
                            title=local_item.title,
                            summary=(
                                f"Soft-delete local item '{local_item.title}' deleted on server"
                            ),
                            payload={
                                "local_id": local_id,
                                "remote_id": remote_id,
                                "title": local_item.title,
                            },
                        )
                    )
                else:
                    conflicts.append(
                        CalendarMirrorConflict(
                            conflict_key=f"item:{local_id}:{remote_id}",
                            kind="remote_deleted_local_modified",
                            entity_type="item",
                            local_id=local_id,
                            remote_id=remote_id,
                            item_label=local_item.title or f"Item {local_id}",
                            cause="Item was deleted on the server while modified locally.",
                            local_summary=_summarize_snapshot("Local", local_snap),
                            remote_summary="Server: deleted (missing from server agenda)",
                            local_digest=_combined_digest(loc_item_d, loc_overlay_d),
                            remote_digest=None,
                            baseline_digest=base_combined,
                            local_payload=local_snap,
                            remote_payload=None,
                        )
                    )
                continue

            # Both local and remote are present
            remote_snap = remote_snapshots[remote_id]
            rem_item_d, rem_overlay_d = _snapshot_digests(remote_snap)

            local_changed = (
                loc_item_d != base_item_digest or loc_overlay_d != base_overlay_digest
            )
            remote_changed = (
                rem_item_d != base_item_digest or rem_overlay_d != base_overlay_digest
            )
            sides_equal = loc_item_d == rem_item_d and loc_overlay_d == rem_overlay_d

            if not local_changed and not remote_changed:
                continue

            if sides_equal:
                operations.append(
                    CalendarMirrorOperation(
                        op_id=f"op:advance_baseline:item:{local_id}",
                        op_kind="advance_baseline",
                        entity_type="item",
                        local_id=local_id,
                        remote_id=remote_id,
                        local_calendar_id=local_item.calendar_id,
                        remote_calendar_id=remote_snap.get("calendar_id"),
                        title=local_item.title,
                        summary=f"Advance baseline for converged item '{local_item.title}'",
                        payload={
                            "local_id": local_id,
                            "remote_id": remote_id,
                            "item_digest": loc_item_d,
                            "overlay_digest": loc_overlay_d,
                            "anchor_start": local_item.start_at or local_item.due_at,
                            "anchor_end": local_item.end_at,
                            "all_day": bool(local_item.all_day),
                            "deleted": False,
                        },
                    )
                )
            elif local_changed and not remote_changed:
                operations.append(
                    CalendarMirrorOperation(
                        op_id=f"op:push_item_update:item:{local_id}:{remote_id}",
                        op_kind="push_item_update",
                        entity_type="item",
                        local_id=local_id,
                        remote_id=remote_id,
                        local_calendar_id=local_item.calendar_id,
                        remote_calendar_id=remote_snap.get("calendar_id"),
                        title=local_item.title,
                        summary=f"Push local updates for '{local_item.title}' to server",
                        payload={
                            "snapshot": local_snap,
                            "remote_metadata": _strip_view_synthesized_metadata(
                                remote_snap.get("metadata")
                            ),
                            "item_digest": loc_item_d,
                            "overlay_digest": loc_overlay_d,
                        },
                    )
                )
            elif remote_changed and not local_changed:
                operations.append(
                    CalendarMirrorOperation(
                        op_id=f"op:pull_item_update:item:{local_id}:{remote_id}",
                        op_kind="pull_item_update",
                        entity_type="item",
                        local_id=local_id,
                        remote_id=remote_id,
                        local_calendar_id=local_item.calendar_id,
                        remote_calendar_id=remote_snap.get("calendar_id"),
                        title=remote_snap["title"],
                        summary=f"Pull server updates for '{remote_snap['title']}' to local",
                        payload={
                            "snapshot": remote_snap,
                            "item_digest": rem_item_d,
                            "overlay_digest": rem_overlay_d,
                        },
                    )
                )
            else:
                conflicts.append(
                    CalendarMirrorConflict(
                        conflict_key=f"item:{local_id}:{remote_id}",
                        kind="both_modified",
                        entity_type="item",
                        local_id=local_id,
                        remote_id=remote_id,
                        item_label=local_item.title or remote_snap["title"] or f"Item {local_id}",
                        cause="Both local and server copies changed since the last sync baseline.",
                        local_summary=_summarize_snapshot("Local", local_snap),
                        remote_summary=_summarize_snapshot("Server", remote_snap),
                        local_digest=_combined_digest(loc_item_d, loc_overlay_d),
                        remote_digest=_combined_digest(rem_item_d, rem_overlay_d),
                        baseline_digest=base_combined,
                        local_payload=local_snap,
                        remote_payload=remote_snap,
                    )
                )

        # 5. Classify unmapped local items
        for local_id, item in sorted(eligible_local_items.items()):
            if local_id in item_l2r or item.deleted_at is not None:
                continue
            parent_cal = local_cal_by_id.get(item.calendar_id)
            if parent_cal is not None and parent_cal.archived_at is not None and item.calendar_id not in cal_l2r:
                skipped.append(
                    CalendarMirrorSkipped(
                        entity_type="item",
                        side="local",
                        entity_id=str(local_id),
                        title=item.title,
                        reason="archived_calendar",
                    )
                )
                continue
            local_snap = local_snapshots[local_id]
            loc_item_d, loc_overlay_d = _snapshot_digests(local_snap)
            is_recurring = local_id in local_recurrences
            operations.append(
                CalendarMirrorOperation(
                    op_id=f"op:push_item_create:local:{local_id}",
                    op_kind="push_item_create",
                    entity_type="item",
                    local_id=local_id,
                    remote_id=None,
                    local_calendar_id=item.calendar_id,
                    remote_calendar_id=cal_l2r.get(item.calendar_id),
                    title=item.title,
                    summary=(
                        f"Push recurring item '{item.title}' to server (one-time)"
                        if is_recurring
                        else f"Push item '{item.title}' to server"
                    ),
                    correlation_uuid=str(uuid.uuid4()),
                    payload={
                        "snapshot": local_snap,
                        "recurring_push_only": is_recurring,
                        "item_digest": loc_item_d,
                        "overlay_digest": loc_overlay_d,
                    },
                )
            )

        # 6. Classify unmapped remote items
        for remote_id, r_item in sorted(remote_tldw_items.items()):
            if remote_id in item_r2l:
                continue
            remote_cal_id = (
                int(r_item.calendar_id) if getattr(r_item, "calendar_id", None) is not None else None
            )
            if remote_cal_id is None or (
                remote_cal_id not in cal_r2l and remote_cal_id not in remote_cal_by_id
            ):
                skipped.append(
                    CalendarMirrorSkipped(
                        entity_type="item",
                        side="remote",
                        entity_id=str(remote_id),
                        title=str(getattr(r_item, "title", "") or ""),
                        reason="archived_or_unknown_calendar",
                    )
                )
                continue
            remote_snap = remote_snapshots[remote_id]
            rem_item_d, rem_overlay_d = _snapshot_digests(remote_snap)
            operations.append(
                CalendarMirrorOperation(
                    op_id=f"op:pull_item_create:remote:{remote_id}",
                    op_kind="pull_item_create",
                    entity_type="item",
                    local_id=None,
                    remote_id=remote_id,
                    local_calendar_id=cal_r2l.get(remote_cal_id),
                    remote_calendar_id=remote_cal_id,
                    title=remote_snap["title"],
                    summary=f"Pull item '{remote_snap['title']}' from server",
                    correlation_uuid=str(uuid.uuid4()),
                    payload={
                        "snapshot": remote_snap,
                        "item_digest": rem_item_d,
                        "overlay_digest": rem_overlay_d,
                    },
                )
            )

        # Persist open conflicts and record dry-run mirror report
        for conflict in conflicts:
            self._store.record_conflict(scope, conflict, resolution_status="open")

        plan_id = f"cal-plan-{uuid.uuid4().hex[:12]}"
        has_pending = self._pending_journal_for_scope(scope) is not None
        self._store.record_report(
            scope,
            dry_run=True,
            payload={
                "plan_id": plan_id,
                "window_start": window_start,
                "window_end": window_end,
                "remote_partial": remote_partial,
                "operations_count": len(operations),
                "conflicts_count": len(conflicts),
                "skipped_count": len(skipped),
                "warnings_count": len(warnings),
            },
        )

        return CalendarMirrorPlan(
            plan_id=plan_id,
            scope=scope,
            window_start=window_start,
            window_end=window_end,
            remote_partial=remote_partial,
            operations=tuple(operations),
            conflicts=tuple(conflicts),
            skipped=tuple(skipped),
            warnings=tuple(warnings),
            has_pending_journal=has_pending,
        )

    # ------------------------------------------------------------------
    # Journaled apply & crash-resume executor
    # ------------------------------------------------------------------

    async def apply(
        self,
        plan: CalendarMirrorPlan,
        resolutions: Mapping[str, CalendarMirrorResolution] | None = None,
    ) -> CalendarMirrorApplyResult:
        """Execute a previewed mirror plan with durable journaled crash-resume support."""
        self._enforce(POLICY_ACTION_PUSH)
        active_scope = self._resolve_scope()
        if active_scope != plan.scope:
            raise CalendarSyncError(
                "Active server or workspace scope changed since preview; "
                "refresh preview before applying."
            )
        scope = plan.scope

        if self._pending_journal_for_scope(scope) is not None:
            raise CalendarSyncError(
                "An interrupted calendar mirror sync journal is pending; "
                "call resume_pending_journal() before starting a new apply."
            )

        resolution_map = dict(resolutions or {})
        for key, value in resolution_map.items():
            if value not in _VALID_RESOLUTIONS:
                raise CalendarValidationError(
                    f"Unsupported resolution '{value}' for conflict '{key}'"
                )

        steps: list[CalendarMirrorJournalStep] = []
        deferred_conflicts = 0
        step_counter = 0

        def _next_step_id() -> str:
            nonlocal step_counter
            step_counter += 1
            return f"step-{step_counter:04d}"

        # Order: calendar creates first, then item operations, then resolved conflicts
        calendar_ops = [op for op in plan.operations if op.entity_type == "calendar"]
        item_ops = [op for op in plan.operations if op.entity_type != "calendar"]

        for op in (*calendar_ops, *item_ops):
            steps.append(
                CalendarMirrorJournalStep(
                    step_id=_next_step_id(),
                    op_kind=op.op_kind,
                    entity_type=op.entity_type,
                    status="pending",
                    local_id=op.local_id,
                    remote_id=op.remote_id,
                    local_calendar_id=op.local_calendar_id,
                    remote_calendar_id=op.remote_calendar_id,
                    title=op.title,
                    summary=op.summary,
                    correlation_uuid=op.correlation_uuid,
                    conflict_key=op.conflict_key,
                    payload=dict(op.payload),
                )
            )

        for conflict in plan.conflicts:
            choice = resolution_map.get(conflict.conflict_key, "defer-later")
            if choice == "defer-later":
                deferred_conflicts += 1
                self._store.record_conflict(
                    scope,
                    conflict,
                    resolution_status="open",
                    details={"deferred": True, "selected_resolution": "defer-later"},
                )
                continue

            conflict_step = self._build_conflict_resolution_step(
                step_id=_next_step_id(),
                conflict=conflict,
                resolution=choice,
            )
            if conflict_step is not None:
                steps.append(conflict_step)

        run_id = f"cal-run-{uuid.uuid4().hex[:12]}"
        if not steps:
            self._store.record_report(
                scope,
                dry_run=False,
                payload={
                    "run_id": run_id,
                    "plan_id": plan.plan_id,
                    "applied_count": 0,
                    "skipped_count": 0,
                    "resolved_conflicts": 0,
                    "deferred_conflicts": deferred_conflicts,
                    "resumed": False,
                },
            )
            return CalendarMirrorApplyResult(
                run_id=run_id,
                applied_count=0,
                skipped_count=0,
                resolved_conflicts=0,
                deferred_conflicts=deferred_conflicts,
                warnings=plan.warnings,
                errors=(),
                resumed=False,
            )

        now_iso = utc_now_iso()
        journal = CalendarMirrorJournal(
            run_id=run_id,
            scope=scope,
            window_start=plan.window_start,
            window_end=plan.window_end,
            status="running",
            started_at=now_iso,
            updated_at=now_iso,
            steps=tuple(steps),
        )
        self._store.save_journal(scope, journal)
        return await self._execute_journal(
            journal,
            resumed=False,
            deferred_conflicts=deferred_conflicts,
            initial_warnings=plan.warnings,
        )

    async def resume_pending_journal(self) -> CalendarMirrorApplyResult:
        """Resume an interrupted mirror journal safely without duplicating creates."""
        self._enforce(POLICY_ACTION_PUSH)
        journal = self.pending_journal()
        if journal is None:
            raise CalendarSyncError("No pending calendar mirror journal to resume.")
        return await self._execute_journal(journal, resumed=True)

    def _build_conflict_resolution_step(
        self,
        *,
        step_id: str,
        conflict: CalendarMirrorConflict,
        resolution: CalendarMirrorResolution,
    ) -> CalendarMirrorJournalStep | None:
        conflict_meta = _conflict_to_dict(conflict)
        kind: CalendarMirrorConflictKind = conflict.kind

        if kind == "both_modified":
            if resolution == "keep-local":
                snap = dict(conflict.local_payload or {})
                item_d, ov_d = _snapshot_digests(snap)
                remote_meta = _strip_view_synthesized_metadata(
                    (conflict.remote_payload or {}).get("metadata")
                )
                return CalendarMirrorJournalStep(
                    step_id=step_id,
                    op_kind="push_item_update",
                    entity_type="item",
                    status="pending",
                    local_id=conflict.local_id,
                    remote_id=conflict.remote_id,
                    local_calendar_id=snap.get("calendar_id"),
                    title=conflict.item_label,
                    summary=f"Resolve conflict '{conflict.item_label}' (keep-local)",
                    conflict_key=conflict.conflict_key,
                    resolution="keep-local",
                    payload={
                        "snapshot": snap,
                        "remote_metadata": remote_meta,
                        "item_digest": item_d,
                        "overlay_digest": ov_d,
                        "conflict": conflict_meta,
                    },
                )
            if resolution == "accept-remote":
                snap = dict(conflict.remote_payload or {})
                item_d, ov_d = _snapshot_digests(snap)
                return CalendarMirrorJournalStep(
                    step_id=step_id,
                    op_kind="pull_item_update",
                    entity_type="item",
                    status="pending",
                    local_id=conflict.local_id,
                    remote_id=conflict.remote_id,
                    remote_calendar_id=snap.get("calendar_id"),
                    title=conflict.item_label,
                    summary=f"Resolve conflict '{conflict.item_label}' (accept-remote)",
                    conflict_key=conflict.conflict_key,
                    resolution="accept-remote",
                    payload={
                        "snapshot": snap,
                        "item_digest": item_d,
                        "overlay_digest": ov_d,
                        "conflict": conflict_meta,
                    },
                )
            if resolution == "duplicate-fork":
                local_snap = dict(conflict.local_payload or {})
                remote_snap = dict(conflict.remote_payload or {})
                return CalendarMirrorJournalStep(
                    step_id=step_id,
                    op_kind="resolve_duplicate_fork",
                    entity_type="item",
                    status="pending",
                    local_id=conflict.local_id,
                    remote_id=conflict.remote_id,
                    local_calendar_id=local_snap.get("calendar_id"),
                    remote_calendar_id=remote_snap.get("calendar_id"),
                    title=conflict.item_label,
                    summary=f"Resolve conflict '{conflict.item_label}' (duplicate-fork)",
                    correlation_uuid=str(uuid.uuid4()),
                    conflict_key=conflict.conflict_key,
                    resolution="duplicate-fork",
                    payload={
                        "conflict_kind": "both_modified",
                        "local_snapshot": local_snap,
                        "remote_snapshot": remote_snap,
                        "conflict": conflict_meta,
                    },
                )

        if kind == "local_deleted_remote_modified":
            if resolution == "keep-local":
                return CalendarMirrorJournalStep(
                    step_id=step_id,
                    op_kind="push_item_delete",
                    entity_type="item",
                    status="pending",
                    local_id=conflict.local_id,
                    remote_id=conflict.remote_id,
                    title=conflict.item_label,
                    summary=f"Resolve conflict '{conflict.item_label}' (keep-local delete)",
                    conflict_key=conflict.conflict_key,
                    resolution="keep-local",
                    payload={
                        "local_id": conflict.local_id,
                        "remote_id": conflict.remote_id,
                        "title": conflict.item_label,
                        "conflict": conflict_meta,
                    },
                )
            if resolution == "accept-remote":
                snap = dict(conflict.remote_payload or {})
                item_d, ov_d = _snapshot_digests(snap)
                return CalendarMirrorJournalStep(
                    step_id=step_id,
                    op_kind="pull_item_create",
                    entity_type="item",
                    status="pending",
                    local_id=None,
                    remote_id=conflict.remote_id,
                    remote_calendar_id=snap.get("calendar_id"),
                    title=conflict.item_label,
                    summary=f"Resolve conflict '{conflict.item_label}' (accept-remote restore)",
                    correlation_uuid=str(uuid.uuid4()),
                    conflict_key=conflict.conflict_key,
                    resolution="accept-remote",
                    payload={
                        "snapshot": snap,
                        "item_digest": item_d,
                        "overlay_digest": ov_d,
                        "superseded_local_id": conflict.local_id,
                        "conflict": conflict_meta,
                    },
                )
            if resolution == "duplicate-fork":
                remote_snap = dict(conflict.remote_payload or {})
                return CalendarMirrorJournalStep(
                    step_id=step_id,
                    op_kind="resolve_duplicate_fork",
                    entity_type="item",
                    status="pending",
                    local_id=conflict.local_id,
                    remote_id=conflict.remote_id,
                    remote_calendar_id=remote_snap.get("calendar_id"),
                    title=conflict.item_label,
                    summary=f"Resolve conflict '{conflict.item_label}' (duplicate-fork)",
                    correlation_uuid=str(uuid.uuid4()),
                    conflict_key=conflict.conflict_key,
                    resolution="duplicate-fork",
                    payload={
                        "conflict_kind": "local_deleted_remote_modified",
                        "remote_snapshot": remote_snap,
                        "conflict": conflict_meta,
                    },
                )

        if kind == "remote_deleted_local_modified":
            if resolution in ("keep-local", "duplicate-fork"):
                snap = dict(conflict.local_payload or {})
                item_d, ov_d = _snapshot_digests(snap)
                return CalendarMirrorJournalStep(
                    step_id=step_id,
                    op_kind="push_item_create",
                    entity_type="item",
                    status="pending",
                    local_id=conflict.local_id,
                    remote_id=None,
                    local_calendar_id=snap.get("calendar_id"),
                    title=conflict.item_label,
                    summary=f"Resolve conflict '{conflict.item_label}' ({resolution} re-create)",
                    correlation_uuid=str(uuid.uuid4()),
                    conflict_key=conflict.conflict_key,
                    resolution=resolution,
                    payload={
                        "snapshot": snap,
                        "recurring_push_only": False,
                        "item_digest": item_d,
                        "overlay_digest": ov_d,
                        "superseded_remote_id": conflict.remote_id,
                        "conflict": conflict_meta,
                    },
                )
            if resolution == "accept-remote":
                return CalendarMirrorJournalStep(
                    step_id=step_id,
                    op_kind="pull_item_delete",
                    entity_type="item",
                    status="pending",
                    local_id=conflict.local_id,
                    remote_id=conflict.remote_id,
                    title=conflict.item_label,
                    summary=f"Resolve conflict '{conflict.item_label}' (accept-remote delete)",
                    conflict_key=conflict.conflict_key,
                    resolution="accept-remote",
                    payload={
                        "local_id": conflict.local_id,
                        "remote_id": conflict.remote_id,
                        "title": conflict.item_label,
                        "conflict": conflict_meta,
                    },
                )

        return None

    async def _execute_journal(
        self,
        journal: CalendarMirrorJournal,
        *,
        resumed: bool,
        deferred_conflicts: int = 0,
        initial_warnings: Sequence[str] = (),
    ) -> CalendarMirrorApplyResult:
        scope = journal.scope
        local_to_remote, remote_to_local = self._store.load_identity_maps(scope)
        baselines = self._store.load_baselines(scope)
        cal_l2r = dict(local_to_remote.get("calendar", {}))
        cal_r2l = dict(remote_to_local.get("calendar", {}))
        item_l2r = dict(local_to_remote.get("item", {}))
        item_r2l = dict(remote_to_local.get("item", {}))

        steps_list = list(journal.steps)
        applied_count = 0
        skipped_count = 0
        resolved_conflicts = 0
        warnings = list(initial_warnings)
        errors: list[str] = []

        for idx, step in enumerate(steps_list):
            if step.status in ("done", "skipped"):
                skipped_count += 1
                continue

            was_in_progress = step.status == "in_progress"
            in_progress_step = replace(step, status="in_progress", error=None)
            steps_list[idx] = in_progress_step
            journal = replace(
                journal,
                status="running",
                updated_at=utc_now_iso(),
                steps=tuple(steps_list),
            )
            self._store.save_journal(scope, journal)

            try:
                updated_step = await self._execute_step(
                    journal=journal,
                    step=in_progress_step,
                    was_in_progress=was_in_progress,
                    cal_l2r=cal_l2r,
                    cal_r2l=cal_r2l,
                    item_l2r=item_l2r,
                    item_r2l=item_r2l,
                    baselines=baselines,
                )
            except Exception as exc:
                redacted = _redact_error(exc)
                # Preserve status="in_progress" so crash-resume runs tldw_mirror_uuid dedup!
                steps_list[idx] = replace(in_progress_step, error=redacted)
                failed_journal = replace(
                    journal,
                    status="failed",
                    updated_at=utc_now_iso(),
                    steps=tuple(steps_list),
                )
                try:
                    self._store.save_journal(scope, failed_journal)
                except Exception:  # noqa: BLE001 - keep original failure intact
                    pass
                raise

            done_step = replace(updated_step, status="done", error=None)
            steps_list[idx] = done_step
            applied_count += 1
            if done_step.conflict_key and done_step.resolution:
                resolved_conflicts += 1

            journal = replace(
                journal,
                status="running",
                updated_at=utc_now_iso(),
                steps=tuple(steps_list),
            )
            self._store.save_journal(scope, journal)

        completed_journal = replace(
            journal,
            status="completed",
            updated_at=utc_now_iso(),
            steps=tuple(steps_list),
        )
        self._store.save_journal(scope, completed_journal)
        self._store.record_report(
            scope,
            dry_run=False,
            payload={
                "run_id": completed_journal.run_id,
                "applied_count": applied_count,
                "skipped_count": skipped_count,
                "resolved_conflicts": resolved_conflicts,
                "deferred_conflicts": deferred_conflicts,
                "resumed": resumed,
                "errors": list(errors),
            },
        )
        return CalendarMirrorApplyResult(
            run_id=completed_journal.run_id,
            applied_count=applied_count,
            skipped_count=skipped_count,
            resolved_conflicts=resolved_conflicts,
            deferred_conflicts=deferred_conflicts,
            warnings=tuple(warnings),
            errors=tuple(errors),
            resumed=resumed,
        )

    async def _execute_step(
        self,
        *,
        journal: CalendarMirrorJournal,
        step: CalendarMirrorJournalStep,
        was_in_progress: bool,
        cal_l2r: dict[int, int],
        cal_r2l: dict[int, int],
        item_l2r: dict[int, int],
        item_r2l: dict[int, int],
        baselines: dict[str, dict[str, Any]],
    ) -> CalendarMirrorJournalStep:
        op_kind = step.op_kind
        if op_kind == "push_calendar_create":
            return await self._exec_push_calendar_create(
                journal.scope, step, was_in_progress, cal_l2r, cal_r2l, baselines
            )
        if op_kind == "pull_calendar_create":
            return self._exec_pull_calendar_create(
                journal.scope, step, was_in_progress, cal_l2r, cal_r2l, baselines
            )
        if op_kind == "push_item_create":
            return await self._exec_push_item_create(
                journal, step, was_in_progress, cal_l2r, item_l2r, item_r2l, baselines
            )
        if op_kind == "pull_item_create":
            return self._exec_pull_item_create(
                journal, step, was_in_progress, cal_r2l, item_l2r, item_r2l, baselines
            )
        if op_kind == "push_item_update":
            return await self._exec_push_item_update(
                journal.scope, step, item_l2r, baselines
            )
        if op_kind == "pull_item_update":
            return self._exec_pull_item_update(
                journal.scope, step, item_r2l, baselines
            )
        if op_kind == "push_item_delete":
            return await self._exec_push_item_delete(
                journal.scope, step, item_l2r, baselines
            )
        if op_kind == "pull_item_delete":
            return self._exec_pull_item_delete(
                journal.scope, step, item_r2l, baselines
            )
        if op_kind == "advance_baseline":
            return self._exec_advance_baseline(journal.scope, step, baselines)
        if op_kind == "resolve_duplicate_fork":
            return self._exec_resolve_duplicate_fork(
                journal, step, was_in_progress, cal_r2l, baselines
            )
        raise CalendarSyncError(f"Unsupported calendar mirror operation: {op_kind}")

    # ------------------------------------------------------------------
    # Step handlers
    # ------------------------------------------------------------------

    async def _exec_push_calendar_create(
        self,
        scope: CalendarMirrorScope,
        step: CalendarMirrorJournalStep,
        was_in_progress: bool,
        cal_l2r: dict[int, int],
        cal_r2l: dict[int, int],
        baselines: dict[str, dict[str, Any]],
    ) -> CalendarMirrorJournalStep:
        assert step.local_id is not None
        local_id = int(step.local_id)
        payload = step.payload

        remote_id: int | None = cal_l2r.get(local_id)
        if remote_id is None and was_in_progress:
            # Crash-resume check: only match a calendar newly created after preview(),
            # never adopting pre-existing unmapped server calendars by name.
            raw_known = payload.get("known_remote_calendar_ids")
            if isinstance(raw_known, (list, tuple, set)):
                known_remote_ids = {int(cid) for cid in raw_known}
                listed = await self._server_service.list_calendars(include_archived=False)
                for cand in getattr(listed, "items", None) or ():
                    cid = int(cand.id)
                    if cid in cal_r2l or cid in known_remote_ids:
                        continue
                    if (
                        (cand.name or "").strip() == str(payload.get("name") or "").strip()
                        and (cand.timezone or "UTC") == (payload.get("timezone") or "UTC")
                        and (cand.description or "") == (payload.get("description") or "")
                        and (cand.color or "") == (payload.get("color") or "")
                        and (cand.visibility or "private")
                        == (payload.get("visibility") or "private")
                    ):
                        remote_id = cid
                        break

        if remote_id is None:
            create_req: dict[str, Any] = {
                "name": payload["name"],
                "description": payload.get("description"),
                "color": payload.get("color"),
                "timezone": payload.get("timezone") or "UTC",
                "visibility": payload.get("visibility") or "private",
            }
            created = await self._server_service.create_calendar(create_req)
            remote_id = int(created.id)

        self._store.bind_identity_once(scope, "calendar", local_id, remote_id)
        cal_l2r[local_id] = remote_id
        cal_r2l[remote_id] = local_id
        baselines[_baseline_key("calendar", local_id)] = {
            "entity_type": "calendar",
            "local_id": local_id,
            "remote_id": remote_id,
            "calendar_digest": payload.get("calendar_digest")
            or canonical_calendar_digest(payload),
        }
        self._store.save_baselines(scope, baselines)
        return replace(step, remote_id=remote_id, remote_calendar_id=remote_id)

    def _exec_pull_calendar_create(
        self,
        scope: CalendarMirrorScope,
        step: CalendarMirrorJournalStep,
        was_in_progress: bool,
        cal_l2r: dict[int, int],
        cal_r2l: dict[int, int],
        baselines: dict[str, dict[str, Any]],
    ) -> CalendarMirrorJournalStep:
        assert step.remote_id is not None
        remote_id = int(step.remote_id)
        payload = step.payload
        db = self._local_db()

        local_id: int | None = cal_r2l.get(remote_id)
        if local_id is None and was_in_progress:
            # Crash-resume check: only match a calendar newly created after preview(),
            # never adopting pre-existing unmapped local calendars by name.
            raw_known = payload.get("known_local_calendar_ids")
            if isinstance(raw_known, (list, tuple, set)):
                known_local_ids = {int(cid) for cid in raw_known}
                for cand in db.list_calendars(include_archived=False):
                    if cand.id in cal_l2r or cand.id in known_local_ids:
                        continue
                    if (
                        (cand.name or "").strip() == str(payload.get("name") or "").strip()
                        and (cand.timezone or "UTC") == (payload.get("timezone") or "UTC")
                        and (cand.description or "") == (payload.get("description") or "")
                        and (cand.color or "") == (payload.get("color") or "")
                        and (cand.visibility or "private")
                        == (payload.get("visibility") or "private")
                    ):
                        local_id = cand.id
                        break

        if local_id is None:
            created = db.create_calendar(
                name=payload["name"],
                description=payload.get("description"),
                color=payload.get("color"),
                timezone=payload.get("timezone") or "UTC",
                visibility=payload.get("visibility") or "private",
            )
            local_id = int(created.id)

        self._store.bind_identity_once(scope, "calendar", local_id, remote_id)
        cal_l2r[local_id] = remote_id
        cal_r2l[remote_id] = local_id
        baselines[_baseline_key("calendar", local_id)] = {
            "entity_type": "calendar",
            "local_id": local_id,
            "remote_id": remote_id,
            "calendar_digest": payload.get("calendar_digest")
            or canonical_calendar_digest(payload),
        }
        self._store.save_baselines(scope, baselines)
        return replace(step, local_id=local_id, local_calendar_id=local_id)

    async def _find_remote_by_mirror_uuid(
        self,
        journal: CalendarMirrorJournal,
        snapshot: Mapping[str, Any],
        correlation_uuid: str,
    ) -> int | None:
        scan_start, scan_end = _scan_window_for_item(journal, snapshot)
        agenda = await self._server_service.get_agenda(
            scan_start,
            scan_end,
            include_scheduled_tasks=False,
        )
        for cand in getattr(agenda, "items", None) or ():
            meta = getattr(cand, "metadata", None)
            if isinstance(meta, Mapping) and meta.get(MIRROR_UUID_METADATA_KEY) == correlation_uuid:
                raw_id = getattr(cand, "calendar_item_id", None)
                if raw_id is not None:
                    return int(raw_id)
        if bool(getattr(agenda, "partial", False)):
            raise CalendarSyncError(
                "Cannot safely verify server item deduplication during resume because "
                "the server agenda response was partial."
            )
        return None

    def _find_local_by_mirror_uuid(
        self,
        journal: CalendarMirrorJournal,
        snapshot: Mapping[str, Any],
        correlation_uuid: str,
    ) -> int | None:
        scan_start, scan_end = _scan_window_for_item(journal, snapshot)
        db = self._local_db()
        for cand in db.list_items_for_mirror(scan_start, scan_end):
            if cand.deleted_at is not None:
                continue
            if cand.metadata.get(MIRROR_UUID_METADATA_KEY) == correlation_uuid:
                return int(cand.id)
        return None

    async def _exec_push_item_create(
        self,
        journal: CalendarMirrorJournal,
        step: CalendarMirrorJournalStep,
        was_in_progress: bool,
        cal_l2r: dict[int, int],
        item_l2r: dict[int, int],
        item_r2l: dict[int, int],
        baselines: dict[str, dict[str, Any]],
    ) -> CalendarMirrorJournalStep:
        assert step.local_id is not None
        scope = journal.scope
        local_id = int(step.local_id)
        payload = step.payload
        snapshot = dict(payload.get("snapshot") or {})
        recurring_push_only = bool(payload.get("recurring_push_only", False))
        superseded_remote_id = payload.get("superseded_remote_id")

        source_local_cal = (
            step.local_calendar_id
            if step.local_calendar_id is not None
            else snapshot.get("calendar_id")
        )
        target_remote_cal = (
            step.remote_calendar_id
            if step.remote_calendar_id is not None
            else (cal_l2r.get(int(source_local_cal)) if source_local_cal is not None else None)
        )
        if target_remote_cal is None:
            raise CalendarSyncError(
                f"Cannot push item '{step.title}': parent local calendar "
                f"{source_local_cal} has no server calendar mapping."
            )

        correlation_uuid = step.correlation_uuid or str(uuid.uuid4())
        merged_metadata = dict(snapshot.get("metadata") or {})
        merged_metadata[MIRROR_UUID_METADATA_KEY] = correlation_uuid

        remote_id: int | None = None
        if was_in_progress:
            remote_id = await self._find_remote_by_mirror_uuid(
                journal, snapshot, correlation_uuid
            )

        if remote_id is None:
            create_req: dict[str, Any] = {
                "calendar_id": int(target_remote_cal),
                "kind": snapshot["kind"],
                "title": snapshot["title"],
                "description": snapshot.get("description"),
                "location": snapshot.get("location"),
                "start_at": snapshot.get("start_at"),
                "end_at": snapshot.get("end_at"),
                "due_at": snapshot.get("due_at"),
                "timezone": snapshot.get("timezone"),
                "all_day": bool(snapshot.get("all_day", False)),
                "status": snapshot.get("status") or "confirmed",
                "local_tags": _normalize_tags(snapshot.get("local_tags")),
                "metadata": merged_metadata,
            }
            if snapshot.get("recurrence") is not None:
                create_req["recurrence"] = dict(snapshot["recurrence"])
            created = await self._server_service.create_item(create_req)
            remote_id = int(created.id)

        await self._sync_overlays_to_server(remote_id, snapshot)

        self._store.bind_identity_once(scope, "item", local_id, remote_id)
        item_d, ov_d = _snapshot_digests(snapshot)
        key = _baseline_key("item", local_id)
        prev_entry = baselines.get(key)
        superseded_remotes = _collect_superseded_ids(
            prev_entry,
            "superseded_remote_id",
            "superseded_remote_ids",
            extra_id=int(superseded_remote_id) if superseded_remote_id is not None else None,
        )
        superseded_locals = _collect_superseded_ids(
            prev_entry,
            "superseded_local_id",
            "superseded_local_ids",
        )
        if superseded_remote_id is not None:
            item_r2l.pop(int(superseded_remote_id), None)

        new_baseline: dict[str, Any] = {
            "entity_type": "item",
            "local_id": local_id,
            "remote_id": remote_id,
            "remote_calendar_id": int(target_remote_cal),
            "title": snapshot.get("title") or step.title,
            "item_digest": payload.get("item_digest") or item_d,
            "overlay_digest": payload.get("overlay_digest") or ov_d,
            "anchor_start": snapshot.get("start_at") or snapshot.get("due_at"),
            "anchor_end": snapshot.get("end_at"),
            "all_day": bool(snapshot.get("all_day", False)),
            "recurring_push_only": recurring_push_only,
            "deleted": False,
        }
        if superseded_locals:
            new_baseline["superseded_local_id"] = superseded_locals[-1]
            new_baseline["superseded_local_ids"] = superseded_locals
        if superseded_remotes:
            new_baseline["superseded_remote_id"] = superseded_remotes[-1]
            new_baseline["superseded_remote_ids"] = superseded_remotes

        baselines[key] = new_baseline
        self._store.save_baselines(scope, baselines)
        item_l2r[local_id] = remote_id
        item_r2l[remote_id] = local_id
        self._record_resolved_conflict_if_needed(scope, step)
        return replace(step, remote_id=remote_id, remote_calendar_id=int(target_remote_cal))

    def _exec_pull_item_create(
        self,
        journal: CalendarMirrorJournal,
        step: CalendarMirrorJournalStep,
        was_in_progress: bool,
        cal_r2l: dict[int, int],
        item_l2r: dict[int, int],
        item_r2l: dict[int, int],
        baselines: dict[str, dict[str, Any]],
    ) -> CalendarMirrorJournalStep:
        assert step.remote_id is not None
        scope = journal.scope
        remote_id = int(step.remote_id)
        payload = step.payload
        snapshot = dict(payload.get("snapshot") or {})
        superseded_local_id = payload.get("superseded_local_id")
        db = self._local_db()

        source_remote_cal = (
            step.remote_calendar_id
            if step.remote_calendar_id is not None
            else snapshot.get("calendar_id")
        )
        target_local_cal = (
            step.local_calendar_id
            if step.local_calendar_id is not None
            else (cal_r2l.get(int(source_remote_cal)) if source_remote_cal is not None else None)
        )
        if target_local_cal is None:
            raise CalendarSyncError(
                f"Cannot pull item '{step.title}': parent server calendar "
                f"{source_remote_cal} has no local calendar mapping."
            )

        correlation_uuid = step.correlation_uuid or str(uuid.uuid4())
        merged_metadata = _strip_view_synthesized_metadata(snapshot.get("metadata"))
        merged_metadata[MIRROR_UUID_METADATA_KEY] = correlation_uuid

        local_id: int | None = None
        if was_in_progress:
            local_id = self._find_local_by_mirror_uuid(
                journal, snapshot, correlation_uuid
            )

        if local_id is None:
            created = db.create_item(
                calendar_id=int(target_local_cal),
                kind=snapshot["kind"],
                title=snapshot["title"],
                description=snapshot.get("description"),
                location=snapshot.get("location"),
                start_at=snapshot.get("start_at"),
                end_at=snapshot.get("end_at"),
                due_at=snapshot.get("due_at"),
                timezone=snapshot.get("timezone"),
                all_day=bool(snapshot.get("all_day", False)),
                status=snapshot.get("status") or "confirmed",
                local_tags=_normalize_tags(snapshot.get("local_tags")),
                metadata=merged_metadata,
                source_owner=CALENDAR_SOURCE_OWNER_TLDW,
                provider_owned=False,
            )
            local_id = int(created.id)

        self._sync_overlays_to_local(local_id, snapshot)

        self._store.bind_identity_once(scope, "item", local_id, remote_id)
        item_d, ov_d = _snapshot_digests(snapshot)

        prev_entry = (
            baselines.pop(_baseline_key("item", int(superseded_local_id)), None)
            if superseded_local_id is not None
            else baselines.get(_baseline_key("item", local_id))
        )
        superseded_locals = _collect_superseded_ids(
            prev_entry,
            "superseded_local_id",
            "superseded_local_ids",
            extra_id=int(superseded_local_id) if superseded_local_id is not None else None,
        )
        superseded_remotes = _collect_superseded_ids(
            prev_entry,
            "superseded_remote_id",
            "superseded_remote_ids",
        )
        if superseded_local_id is not None:
            item_l2r.pop(int(superseded_local_id), None)

        new_baseline: dict[str, Any] = {
            "entity_type": "item",
            "local_id": local_id,
            "remote_id": remote_id,
            "remote_calendar_id": (
                int(source_remote_cal) if source_remote_cal is not None else None
            ),
            "title": snapshot.get("title") or step.title,
            "item_digest": payload.get("item_digest") or item_d,
            "overlay_digest": payload.get("overlay_digest") or ov_d,
            "anchor_start": snapshot.get("start_at") or snapshot.get("due_at"),
            "anchor_end": snapshot.get("end_at"),
            "all_day": bool(snapshot.get("all_day", False)),
            "recurring_push_only": False,
            "deleted": False,
        }
        if superseded_locals:
            new_baseline["superseded_local_id"] = superseded_locals[-1]
            new_baseline["superseded_local_ids"] = superseded_locals
        if superseded_remotes:
            new_baseline["superseded_remote_id"] = superseded_remotes[-1]
            new_baseline["superseded_remote_ids"] = superseded_remotes

        baselines[_baseline_key("item", local_id)] = new_baseline
        self._store.save_baselines(scope, baselines)
        item_l2r[local_id] = remote_id
        item_r2l[remote_id] = local_id
        self._record_resolved_conflict_if_needed(scope, step)
        return replace(step, local_id=local_id, local_calendar_id=int(target_local_cal))

    async def _exec_push_item_update(
        self,
        scope: CalendarMirrorScope,
        step: CalendarMirrorJournalStep,
        item_l2r: dict[int, int],
        baselines: dict[str, dict[str, Any]],
    ) -> CalendarMirrorJournalStep:
        assert step.local_id is not None
        local_id = int(step.local_id)
        remote_id = step.remote_id if step.remote_id is not None else item_l2r.get(local_id)
        if remote_id is None:
            raise CalendarSyncError(f"Missing server item mapping for local item {local_id}")
        payload = step.payload
        snapshot = dict(payload.get("snapshot") or {})

        remote_meta = _strip_view_synthesized_metadata(payload.get("remote_metadata"))
        local_meta = dict(snapshot.get("metadata") or {})
        merged_metadata = {**remote_meta, **local_meta}

        update_req: dict[str, Any] = {
            "kind": snapshot["kind"],
            "title": snapshot["title"],
            "description": snapshot.get("description"),
            "location": snapshot.get("location"),
            "start_at": snapshot.get("start_at"),
            "end_at": snapshot.get("end_at"),
            "due_at": snapshot.get("due_at"),
            "all_day": bool(snapshot.get("all_day", False)),
            "status": snapshot.get("status") or "confirmed",
            "local_tags": _normalize_tags(snapshot.get("local_tags")),
            "metadata": merged_metadata,
        }
        if snapshot.get("timezone"):
            update_req["timezone"] = snapshot["timezone"]

        await self._server_service.update_item(int(remote_id), update_req)
        await self._sync_overlays_to_server(int(remote_id), snapshot)

        item_d, ov_d = _snapshot_digests(snapshot)
        key = _baseline_key("item", local_id)
        existing = dict(baselines.get(key) or {})
        existing.update(
            {
                "entity_type": "item",
                "local_id": local_id,
                "remote_id": int(remote_id),
                "title": snapshot.get("title") or step.title,
                "item_digest": payload.get("item_digest") or item_d,
                "overlay_digest": payload.get("overlay_digest") or ov_d,
                "anchor_start": snapshot.get("start_at") or snapshot.get("due_at"),
                "anchor_end": snapshot.get("end_at"),
                "all_day": bool(snapshot.get("all_day", False)),
                "deleted": False,
            }
        )
        baselines[key] = existing
        self._store.save_baselines(scope, baselines)
        self._record_resolved_conflict_if_needed(scope, step)
        return step

    def _exec_pull_item_update(
        self,
        scope: CalendarMirrorScope,
        step: CalendarMirrorJournalStep,
        item_r2l: dict[int, int],
        baselines: dict[str, dict[str, Any]],
    ) -> CalendarMirrorJournalStep:
        assert step.remote_id is not None
        remote_id = int(step.remote_id)
        local_id = step.local_id if step.local_id is not None else item_r2l.get(remote_id)
        if local_id is None:
            raise CalendarSyncError(f"Missing local item mapping for server item {remote_id}")
        payload = step.payload
        snapshot = dict(payload.get("snapshot") or {})
        db = self._local_db()

        existing_local = db.get_item(int(local_id))
        merged_metadata = {
            **existing_local.metadata,
            **_strip_view_synthesized_metadata(snapshot.get("metadata")),
        }
        updates: dict[str, Any] = {
            "kind": snapshot["kind"],
            "title": snapshot["title"],
            "description": snapshot.get("description"),
            "location": snapshot.get("location"),
            "start_at": snapshot.get("start_at"),
            "end_at": snapshot.get("end_at"),
            "due_at": snapshot.get("due_at"),
            "all_day": bool(snapshot.get("all_day", False)),
            "status": snapshot.get("status") or "confirmed",
            "metadata": merged_metadata,
        }
        db.update_item(int(local_id), updates)
        self._sync_overlays_to_local(int(local_id), snapshot)

        item_d, ov_d = _snapshot_digests(snapshot)
        key = _baseline_key("item", int(local_id))
        existing = dict(baselines.get(key) or {})
        existing.update(
            {
                "entity_type": "item",
                "local_id": int(local_id),
                "remote_id": remote_id,
                "title": snapshot.get("title") or step.title,
                "item_digest": payload.get("item_digest") or item_d,
                "overlay_digest": payload.get("overlay_digest") or ov_d,
                "anchor_start": snapshot.get("start_at") or snapshot.get("due_at"),
                "anchor_end": snapshot.get("end_at"),
                "all_day": bool(snapshot.get("all_day", False)),
                "deleted": False,
            }
        )
        baselines[key] = existing
        self._store.save_baselines(scope, baselines)
        self._record_resolved_conflict_if_needed(scope, step)
        return step

    async def _exec_push_item_delete(
        self,
        scope: CalendarMirrorScope,
        step: CalendarMirrorJournalStep,
        item_l2r: dict[int, int],
        baselines: dict[str, dict[str, Any]],
    ) -> CalendarMirrorJournalStep:
        assert step.local_id is not None
        local_id = int(step.local_id)
        remote_id = step.remote_id if step.remote_id is not None else item_l2r.get(local_id)
        if remote_id is None:
            raise CalendarSyncError(f"Missing server item mapping for local item {local_id}")
        try:
            await self._server_service.delete_item(int(remote_id))
        except CalendarItemNotFound:
            pass  # Already deleted on server (idempotent resume)

        key = _baseline_key("item", local_id)
        existing = dict(baselines.get(key) or {})
        existing.update(
            {
                "entity_type": "item",
                "local_id": local_id,
                "remote_id": int(remote_id),
                "deleted": True,
            }
        )
        baselines[key] = existing
        self._store.save_baselines(scope, baselines)
        self._record_resolved_conflict_if_needed(scope, step)
        return step

    def _exec_pull_item_delete(
        self,
        scope: CalendarMirrorScope,
        step: CalendarMirrorJournalStep,
        item_r2l: dict[int, int],
        baselines: dict[str, dict[str, Any]],
    ) -> CalendarMirrorJournalStep:
        assert step.remote_id is not None
        remote_id = int(step.remote_id)
        local_id = step.local_id if step.local_id is not None else item_r2l.get(remote_id)
        if local_id is None:
            raise CalendarSyncError(f"Missing local item mapping for server item {remote_id}")
        self._local_db().soft_delete_item(int(local_id))

        key = _baseline_key("item", int(local_id))
        existing = dict(baselines.get(key) or {})
        existing.update(
            {
                "entity_type": "item",
                "local_id": int(local_id),
                "remote_id": remote_id,
                "deleted": True,
            }
        )
        baselines[key] = existing
        self._store.save_baselines(scope, baselines)
        self._record_resolved_conflict_if_needed(scope, step)
        return step

    def _exec_advance_baseline(
        self,
        scope: CalendarMirrorScope,
        step: CalendarMirrorJournalStep,
        baselines: dict[str, dict[str, Any]],
    ) -> CalendarMirrorJournalStep:
        assert step.local_id is not None and step.remote_id is not None
        local_id = int(step.local_id)
        remote_id = int(step.remote_id)
        payload = step.payload
        key = _baseline_key("item", local_id)
        existing = dict(baselines.get(key) or {})
        existing.update(
            {
                "entity_type": "item",
                "local_id": local_id,
                "remote_id": remote_id,
                "deleted": bool(payload.get("deleted", False)),
            }
        )
        if payload.get("item_digest") is not None:
            existing["item_digest"] = payload["item_digest"]
        if payload.get("overlay_digest") is not None:
            existing["overlay_digest"] = payload["overlay_digest"]
        if payload.get("anchor_start") is not None:
            existing["anchor_start"] = payload["anchor_start"]
        if "anchor_end" in payload:
            existing["anchor_end"] = payload["anchor_end"]
        if "all_day" in payload:
            existing["all_day"] = bool(payload["all_day"])
        baselines[key] = existing
        self._store.save_baselines(scope, baselines)
        return step

    def _exec_resolve_duplicate_fork(
        self,
        journal: CalendarMirrorJournal,
        step: CalendarMirrorJournalStep,
        was_in_progress: bool,
        cal_r2l: dict[int, int],
        baselines: dict[str, dict[str, Any]],
    ) -> CalendarMirrorJournalStep:
        scope = journal.scope
        payload = step.payload
        conflict_kind = payload.get("conflict_kind")
        fork_uuid = step.correlation_uuid or str(uuid.uuid4())
        db = self._local_db()

        if conflict_kind == "both_modified":
            assert step.local_id is not None and step.remote_id is not None
            local_id = int(step.local_id)
            remote_id = int(step.remote_id)
            local_snap = dict(payload.get("local_snapshot") or {})
            remote_snap = dict(payload.get("remote_snapshot") or {})

            # 1. Create unmapped "(Local copy)" with local content (dedup on resume)
            fork_id: int | None = None
            if was_in_progress:
                fork_id = self._find_local_by_mirror_uuid(journal, local_snap, fork_uuid)
            if fork_id is None:
                fork_meta = dict(local_snap.get("metadata") or {})
                fork_meta[MIRROR_UUID_METADATA_KEY] = fork_uuid
                target_cal = int(
                    step.local_calendar_id
                    if step.local_calendar_id is not None
                    else local_snap["calendar_id"]
                )
                created_fork = db.create_item(
                    calendar_id=target_cal,
                    kind=local_snap["kind"],
                    title=f"{local_snap['title']} (Local copy)",
                    description=local_snap.get("description"),
                    location=local_snap.get("location"),
                    start_at=local_snap.get("start_at"),
                    end_at=local_snap.get("end_at"),
                    due_at=local_snap.get("due_at"),
                    timezone=local_snap.get("timezone"),
                    all_day=bool(local_snap.get("all_day", False)),
                    status=local_snap.get("status") or "confirmed",
                    local_tags=_normalize_tags(local_snap.get("local_tags")),
                    metadata=fork_meta,
                    source_owner=CALENDAR_SOURCE_OWNER_TLDW,
                    provider_owned=False,
                )
                fork_id = int(created_fork.id)
            self._sync_overlays_to_local(fork_id, local_snap)

            # 2. Pull remote into the mapped local item and advance baseline
            existing_local = db.get_item(local_id)
            merged_meta = {
                **existing_local.metadata,
                **_strip_view_synthesized_metadata(remote_snap.get("metadata")),
            }
            db.update_item(
                local_id,
                {
                    "kind": remote_snap["kind"],
                    "title": remote_snap["title"],
                    "description": remote_snap.get("description"),
                    "location": remote_snap.get("location"),
                    "start_at": remote_snap.get("start_at"),
                    "end_at": remote_snap.get("end_at"),
                    "due_at": remote_snap.get("due_at"),
                    "all_day": bool(remote_snap.get("all_day", False)),
                    "status": remote_snap.get("status") or "confirmed",
                    "metadata": merged_meta,
                },
            )
            self._sync_overlays_to_local(local_id, remote_snap)

            rem_item_d, rem_ov_d = _snapshot_digests(remote_snap)
            key = _baseline_key("item", local_id)
            existing = dict(baselines.get(key) or {})
            existing.update(
                {
                    "entity_type": "item",
                    "local_id": local_id,
                    "remote_id": remote_id,
                    "title": remote_snap.get("title") or step.title,
                    "item_digest": rem_item_d,
                    "overlay_digest": rem_ov_d,
                    "anchor_start": remote_snap.get("start_at") or remote_snap.get("due_at"),
                    "anchor_end": remote_snap.get("end_at"),
                    "all_day": bool(remote_snap.get("all_day", False)),
                    "deleted": False,
                }
            )
            baselines[key] = existing
            self._store.save_baselines(scope, baselines)
            self._record_resolved_conflict_if_needed(scope, step)
            return step

        if conflict_kind == "local_deleted_remote_modified":
            assert step.local_id is not None and step.remote_id is not None
            old_local_id = int(step.local_id)
            remote_id = int(step.remote_id)
            remote_snap = dict(payload.get("remote_snapshot") or {})

            source_remote_cal = (
                step.remote_calendar_id
                if step.remote_calendar_id is not None
                else remote_snap.get("calendar_id")
            )
            target_local_cal = (
                step.local_calendar_id
                if step.local_calendar_id is not None
                else (cal_r2l.get(int(source_remote_cal)) if source_remote_cal is not None else None)
            )
            if target_local_cal is None:
                raise CalendarSyncError(
                    f"Cannot fork remote item '{step.title}': parent server calendar "
                    f"{source_remote_cal} has no local calendar mapping."
                )

            fork_id = None
            if was_in_progress:
                fork_id = self._find_local_by_mirror_uuid(journal, remote_snap, fork_uuid)
            if fork_id is None:
                fork_meta = _strip_view_synthesized_metadata(remote_snap.get("metadata"))
                fork_meta[MIRROR_UUID_METADATA_KEY] = fork_uuid
                created_fork = db.create_item(
                    calendar_id=int(target_local_cal),
                    kind=remote_snap["kind"],
                    title=f"{remote_snap['title']} (Remote copy)",
                    description=remote_snap.get("description"),
                    location=remote_snap.get("location"),
                    start_at=remote_snap.get("start_at"),
                    end_at=remote_snap.get("end_at"),
                    due_at=remote_snap.get("due_at"),
                    timezone=remote_snap.get("timezone"),
                    all_day=bool(remote_snap.get("all_day", False)),
                    status=remote_snap.get("status") or "confirmed",
                    local_tags=_normalize_tags(remote_snap.get("local_tags")),
                    metadata=fork_meta,
                    source_owner=CALENDAR_SOURCE_OWNER_TLDW,
                    provider_owned=False,
                )
                fork_id = int(created_fork.id)
            self._sync_overlays_to_local(fork_id, remote_snap)

            # Tombstone old mapping so remote copy is preserved and not deleted on next sync
            key = _baseline_key("item", old_local_id)
            existing = dict(baselines.get(key) or {})
            existing.update(
                {
                    "entity_type": "item",
                    "local_id": old_local_id,
                    "remote_id": remote_id,
                    "deleted": True,
                    "forked": True,
                }
            )
            baselines[key] = existing
            self._store.save_baselines(scope, baselines)
            self._record_resolved_conflict_if_needed(scope, step)
            return step

        raise CalendarSyncError(f"Unsupported duplicate-fork conflict kind: {conflict_kind}")

    def _record_resolved_conflict_if_needed(
        self,
        scope: CalendarMirrorScope,
        step: CalendarMirrorJournalStep,
    ) -> None:
        if not step.conflict_key or not step.resolution:
            return
        raw_conflict = step.payload.get("conflict")
        if not isinstance(raw_conflict, Mapping):
            return
        conflict = _conflict_from_dict(raw_conflict)
        self._store.record_conflict(scope, conflict, resolution_status=step.resolution)

    # ------------------------------------------------------------------
    # Overlay synchronization helpers (tags, links diff, non-empty annotations)
    # ------------------------------------------------------------------

    async def _sync_overlays_to_server(
        self,
        remote_id: int,
        snapshot: Mapping[str, Any],
    ) -> None:
        desired_tags = _normalize_tags(snapshot.get("local_tags"))
        await self._server_service.update_local_tags(remote_id, {"tags": desired_tags})

        # Diff links
        desired_links = list(snapshot.get("links") or ())
        desired_link_map: dict[tuple[str, str, str, str], Mapping[str, Any]] = {}
        for link in desired_links:
            key = _link_key(link)
            if key[0] and key[1]:
                desired_link_map[key] = link

        existing_links_resp = await self._server_service.list_links(remote_id)
        existing_links = list(getattr(existing_links_resp, "items", None) or [])
        kept_keys: set[tuple[str, str, str, str]] = set()
        for existing in existing_links:
            key = _link_key(existing)
            if key not in desired_link_map or key in kept_keys:
                await self._server_service.delete_link(remote_id, int(existing.id))
            else:
                kept_keys.add(key)

        for key, link in desired_link_map.items():
            if key in kept_keys:
                continue
            await self._server_service.create_link(
                remote_id,
                {
                    "target_type": key[0],
                    "target_id": key[1],
                    "label": link.get("label"),
                    "url": link.get("url"),
                    "metadata": dict(link.get("metadata") or {}),
                },
            )

        # Append-only non-empty annotations (filter out empty-body tag-overlay rows!)
        existing_anns_resp = await self._server_service.list_annotations(remote_id)
        existing_anns = list(getattr(existing_anns_resp, "items", None) or [])
        existing_ann_keys: set[tuple[str, tuple[str, ...]]] = {
            ann_key
            for ann in existing_anns
            if (ann_key := _annotation_key(ann)) is not None
        }
        for ann in snapshot.get("annotations") or ():
            ann_key = _annotation_key(ann)
            if ann_key is None or ann_key in existing_ann_keys:
                continue
            body, tags = ann_key
            await self._server_service.create_annotation(
                remote_id,
                {"body": body, "tags": list(tags)},
            )
            existing_ann_keys.add(ann_key)

    def _sync_overlays_to_local(
        self,
        local_id: int,
        snapshot: Mapping[str, Any],
    ) -> None:
        db = self._local_db()
        author_user_id = self._author_user_id()
        desired_tags = _normalize_tags(snapshot.get("local_tags"))
        with db.transaction() as conn:
            db.update_item_in_tx(conn, local_id, {"local_tags": desired_tags})
            db.set_actor_local_tags_in_tx(conn, local_id, author_user_id, desired_tags)

        # Diff links
        desired_links = list(snapshot.get("links") or ())
        desired_link_map: dict[tuple[str, str, str, str], Mapping[str, Any]] = {}
        for link in desired_links:
            key = _link_key(link)
            if key[0] and key[1]:
                desired_link_map[key] = link

        existing_links = db.list_links(local_id)
        kept_keys: set[tuple[str, str, str, str]] = set()
        for existing in existing_links:
            key = _link_key(existing)
            if key not in desired_link_map or key in kept_keys:
                db.delete_link(local_id, existing.id)
            else:
                kept_keys.add(key)

        for key, link in desired_link_map.items():
            if key in kept_keys:
                continue
            db.create_link(
                local_id,
                target_type=key[0],
                target_id=key[1],
                label=link.get("label"),
                url=link.get("url"),
                metadata=dict(link.get("metadata") or {}),
            )

        # Append-only non-empty annotations
        existing_anns = db.list_annotations(local_id, include_tag_overlays=False)
        existing_ann_keys: set[tuple[str, tuple[str, ...]]] = {
            ann_key
            for ann in existing_anns
            if (ann_key := _annotation_key(ann)) is not None
        }
        for ann in snapshot.get("annotations") or ():
            ann_key = _annotation_key(ann)
            if ann_key is None or ann_key in existing_ann_keys:
                continue
            body, tags = ann_key
            db.create_annotation(
                local_id,
                author_user_id=author_user_id,
                body=body,
                tags=list(tags),
            )
            existing_ann_keys.add(ann_key)


__all__ = [
    "POLICY_ACTION_DRY_RUN",
    "POLICY_ACTION_PUSH",
    "CalendarMirrorService",
]
