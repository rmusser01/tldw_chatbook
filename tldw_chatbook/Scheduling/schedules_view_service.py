"""App-free Schedules destination host service (ADR-385 Step 1 / ADR-250).

Owns transient Schedules view state (active tab ``queue`` / ``results`` /
``conflicts``, chip filter, search query, selection, monotonic ``revision``,
and change listeners) over a real :class:`SchedulingService` and
:class:`ScheduledTasksDB` without importing Textual, ``TldwCli``, or any
``UI/`` module.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from croniter import croniter

from tldw_chatbook.Constants import SCHEDULES_NAV_CONTEXT_TASK_ID
from tldw_chatbook.Scheduling.db.scheduled_tasks_db import (
    DORMANT_TRANSFER_STATES,
    ScheduledTasksDB,
)
from tldw_chatbook.Scheduling.models import ReminderTask, ReviewState, ScheduleKind
from tldw_chatbook.Scheduling.schedule_input_parsing import is_valid_zone
from tldw_chatbook.Scheduling.scheduler_heartbeat import (
    SchedulerHeartbeat,
    classify_scheduler_liveness,
    read_heartbeat,
    scheduler_liveness_line,
)
from tldw_chatbook.Scheduling.services.scheduling_service import SchedulingService
from tldw_chatbook.Scheduling.unified_rows import (
    Chip,
    UnifiedRow,
    _definition_question_text,
    _duplicate_definition_payload,
    _format_local_timestamp,
    build_unified_rows,
    definition_for_result,
    extract_navigation_task_id,
    filter_rows,
    index_definitions_by_id,
    owner_display_label,
    resolve_deep_link_focus,
    sort_rows,
)

SchedulesViewMode = Literal["queue", "results", "conflicts"]
SCHEDULES_VIEW_MODES: frozenset[str] = frozenset({"queue", "results", "conflicts"})
SCHEDULES_CHIPS: frozenset[str] = frozenset({"all", "active", "paused", "completed"})
SCHEDULES_LIVENESS_STATES: frozenset[str] = frozenset(
    {"live", "stale", "never_started"}
)

_DEFAULT_POLL_INTERVAL = 30.0
_MAX_DETAIL_RUNS = 20
_MAX_DETAIL_INCIDENTS = 20
_MAX_DETAIL_REFS = 25
_RESULTS_LOAD_LIMIT = 500
_CONFLICTS_LOAD_LIMIT = 200


@dataclass(frozen=True)
class SchedulesCapabilitiesView:
    has_service: bool = False
    can_create_reminder: bool = False
    can_sync: bool = False
    has_scheduler_loop: bool = False
    has_automation_runner: bool = False


@dataclass(frozen=True)
class ScheduleQueueRowView:
    row_id: str
    local_id: str
    kind: str  # "reminder" | "definition"
    title: str
    schedule_summary: str
    next_run_label: str
    owner_id: str
    owner_label: str
    bucket: str  # "active" | "paused" | "completed"
    glyph: str
    status_label: str
    unread_count: int = 0
    transfer_state: str = ""
    family: str = ""


@dataclass(frozen=True)
class ScheduleRunSummaryView:
    run_id: str
    status: str
    outcome: str
    trigger_reason: str
    started_at: str
    ended_at: str
    summary: str


@dataclass(frozen=True)
class ScheduleIncidentSummaryView:
    incident_id: int
    severity: str
    summary: str
    created_at: str
    acknowledged: bool


@dataclass(frozen=True)
class ScheduleQueueDetailView:
    row_id: str
    local_id: str
    kind: str
    title: str
    subtitle: str
    body_text: str
    schedule_summary: str
    next_run_label: str
    last_run_label: str
    owner_id: str
    owner_label: str
    bucket: str
    status_label: str
    health_label: str
    family: str
    transfer_state: str
    transfer_locked_reason: str
    missed_count: int
    unread_count: int
    can_toggle: bool
    toggle_label: str
    can_run_now: bool
    run_now_reason: str
    can_delete: bool
    delete_label: str
    can_duplicate: bool
    recent_runs: tuple[ScheduleRunSummaryView, ...] = ()
    open_incidents: tuple[ScheduleIncidentSummaryView, ...] = ()


@dataclass(frozen=True)
class ScheduleResultRowView:
    result_id: str
    definition_id: str
    definition_name: str
    kind: str
    title: str
    summary: str
    review_state: str
    owner_label: str
    created_at: str
    source_ref_count: int = 0


@dataclass(frozen=True)
class ScheduleResultDetailView:
    result_id: str
    definition_id: str
    definition_name: str
    run_id: str
    kind: str
    title: str
    summary: str
    answer_text: str
    review_state: str
    review_note: str
    owner_label: str
    created_at: str
    source_refs: tuple[str, ...] = ()


@dataclass(frozen=True)
class ScheduleConflictRowView:
    conflict_id: str
    entity_kind: str
    entity_id: str
    title: str
    owner_label: str
    local_updated_at: str
    server_updated_at: str
    summary: str
    retry_count: int = 0


@dataclass(frozen=True)
class ScheduleConflictDetailView:
    conflict_id: str
    entity_kind: str
    entity_id: str
    title: str
    owner_label: str
    local_updated_at: str
    server_updated_at: str
    summary: str
    local_excerpt: str
    server_excerpt: str
    retry_count: int = 0


@dataclass(frozen=True)
class SchedulesViewSnapshot:
    revision: int
    view: str
    chip: str
    filter_text: str
    liveness_state: str
    liveness_line: str
    sync_status_line: str
    status_line: str
    total_queue_count: int
    active_count: int
    paused_count: int
    completed_count: int
    unread_results_count: int
    total_results_count: int
    open_conflicts_count: int
    selected_row_id: str
    queue_rows: tuple[ScheduleQueueRowView, ...] = ()
    result_rows: tuple[ScheduleResultRowView, ...] = ()
    conflict_rows: tuple[ScheduleConflictRowView, ...] = ()
    selected_queue_detail: ScheduleQueueDetailView | None = None
    selected_result_detail: ScheduleResultDetailView | None = None
    selected_conflict_detail: ScheduleConflictDetailView | None = None
    capabilities: SchedulesCapabilitiesView = SchedulesCapabilitiesView()


@dataclass(frozen=True)
class SchedulesCommandResult:
    action: str
    accepted: bool
    revision: int
    status: str  # "ok" | "declined" | "error"
    message: str
    severity: str = "information"  # "information" | "warning" | "error"
    reason: str | None = None
    snapshot: SchedulesViewSnapshot | None = None


SchedulesChangeListener = Callable[[SchedulesViewSnapshot], None]


def _format_dt_label(dt: datetime | None) -> str:
    if dt is None:
        return "—"
    return _format_local_timestamp(dt.isoformat())


def _safe_str(value: Any, default: str = "") -> str:
    if value is None:
        return default
    return str(value)


def _format_answer_text(answer: Any) -> str:
    if answer is None:
        return ""
    if isinstance(answer, str):
        return answer
    if isinstance(answer, Mapping):
        for key in ("text", "markdown", "content", "summary", "answer"):
            val = answer.get(key)
            if isinstance(val, str) and val.strip():
                return val
    try:
        return json.dumps(answer, indent=2, ensure_ascii=False, sort_keys=True)
    except (TypeError, ValueError):
        return str(answer)


def _format_source_ref(ref: Any) -> str:
    if isinstance(ref, str):
        return ref
    if isinstance(ref, Mapping):
        title = str(ref.get("title") or ref.get("label") or "").strip()
        locator = str(
            ref.get("url")
            or ref.get("path")
            or ref.get("id")
            or ref.get("source_id")
            or ""
        ).strip()
        if title and locator:
            return f"{title} ({locator})"
        return title or locator or str(ref)
    return str(ref)


def _excerpt_json(value: Any, max_chars: int = 1200) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        raw = value
    else:
        try:
            raw = json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True)
        except (TypeError, ValueError):
            raw = str(value)
    if len(raw) > max_chars:
        return raw[: max_chars - 1] + "…"
    return raw


def _is_server_owner(owner_id: str) -> bool:
    return bool(owner_id) and owner_id != "local"


def _extract_outcome_error(outcome: Any, default: str) -> str:
    errors = getattr(outcome, "errors", None) or ()
    if not errors:
        return default
    first = errors[0]
    if isinstance(first, Mapping):
        msg = str(first.get("message") or "").strip()
        return msg or default
    msg = str(getattr(first, "message", "") or "").strip()
    return msg or default


class SchedulesViewService:
    """App-free, Textual-free host service for the Schedules (``Ctrl+7``) destination."""

    def __init__(
        self,
        scheduling_service: SchedulingService | None = None,
        *,
        scheduler_loop: Any = None,
        heartbeat_path: Path | None = None,
        heartbeat_reader: Callable[[], SchedulerHeartbeat | None] | None = None,
        poll_interval: float = _DEFAULT_POLL_INTERVAL,
        now_fn: Callable[[], datetime] | None = None,
    ) -> None:
        self._service = scheduling_service
        self._scheduler_loop = scheduler_loop
        self._heartbeat_path = heartbeat_path
        self._heartbeat_reader = heartbeat_reader
        self._poll_interval = max(1.0, float(poll_interval or _DEFAULT_POLL_INTERVAL))
        self._now_fn = now_fn or (lambda: datetime.now(timezone.utc))

        self._revision: int = 0
        self._loaded: bool = False
        self._view: SchedulesViewMode = "queue"
        self._chip: Chip = "all"
        self._filter_text: str = ""
        self._selected_row_id: str = ""
        self._last_deep_link_matched: bool = False
        self._last_snapshot: SchedulesViewSnapshot | None = None
        self._mutation_lock = asyncio.Lock()
        self._listeners: list[SchedulesChangeListener] = []

    @classmethod
    def from_db_path(
        cls,
        db_path: str | Path,
        *,
        scheduler_loop: Any = None,
        heartbeat_path: Path | None = None,
        poll_interval: float = _DEFAULT_POLL_INTERVAL,
    ) -> SchedulesViewService:
        """Build a standalone local-only ``SchedulesViewService`` over one SQLite file."""
        db = ScheduledTasksDB(db_path=Path(db_path))
        service = SchedulingService(db=db, runtime_source="local")
        return cls(
            scheduling_service=service,
            scheduler_loop=scheduler_loop,
            heartbeat_path=heartbeat_path,
            poll_interval=poll_interval,
        )

    @property
    def revision(self) -> int:
        return self._revision

    @property
    def scheduling_service(self) -> SchedulingService | None:
        return self._service

    def subscribe(self, listener: SchedulesChangeListener) -> Callable[[], None]:
        """Register a listener invoked on every snapshot revision transition."""
        self._listeners.append(listener)

        def _unsubscribe() -> None:
            try:
                self._listeners.remove(listener)
            except ValueError:
                pass

        return _unsubscribe

    def _notify_listeners(self, snapshot: SchedulesViewSnapshot) -> None:
        for listener in list(self._listeners):
            try:
                listener(snapshot)
            except Exception:  # noqa: BLE001 - isolate listener failures
                pass

    def _read_heartbeat_sync(self) -> SchedulerHeartbeat | None:
        if self._heartbeat_reader is not None:
            try:
                return self._heartbeat_reader()
            except Exception:  # noqa: BLE001
                return None
        if self._heartbeat_path is not None:
            return read_heartbeat(self._heartbeat_path)
        return None

    def _capabilities(self) -> SchedulesCapabilitiesView:
        svc = self._service
        if svc is None:
            return SchedulesCapabilitiesView()
        active_srv_fn = getattr(svc, "_active_server_owner_id", None)
        active_srv = active_srv_fn() if callable(active_srv_fn) else None
        can_sync = bool(active_srv) or _is_server_owner(str(getattr(svc, "owner_id", "local")))
        getter = getattr(svc, "automation_handler_getter", None)
        has_auto = callable(getter) and getter() is not None
        return SchedulesCapabilitiesView(
            has_service=True,
            can_create_reminder=True,
            can_sync=can_sync,
            has_scheduler_loop=self._scheduler_loop is not None,
            has_automation_runner=has_auto,
        )

    async def _load_state_locked(
        self,
        *,
        pending_task_id: str | None = None,
        bump_revision: bool = False,
    ) -> SchedulesViewSnapshot:
        now = self._now_fn()
        heartbeat = await asyncio.to_thread(self._read_heartbeat_sync)
        liveness_state = classify_scheduler_liveness(
            heartbeat, now=now, poll_interval=self._poll_interval
        )
        liveness_line = scheduler_liveness_line(
            heartbeat, now=now, poll_interval=self._poll_interval
        )
        caps = self._capabilities()

        if self._service is None:
            if bump_revision or self._revision == 0:
                self._revision += 1
            snap = SchedulesViewSnapshot(
                revision=self._revision,
                view=self._view,
                chip=self._chip,
                filter_text=self._filter_text,
                liveness_state=liveness_state,
                liveness_line=liveness_line,
                sync_status_line="Scheduling service unavailable",
                status_line="Schedules · Service unavailable",
                total_queue_count=0,
                active_count=0,
                paused_count=0,
                completed_count=0,
                unread_results_count=0,
                total_results_count=0,
                open_conflicts_count=0,
                selected_row_id="",
                capabilities=caps,
            )
            self._loaded = True
            self._last_snapshot = snap
            return snap

        service = self._service
        db = service.db
        sync_target_fn = getattr(service, "sync_target_owner_id", None)
        sync_owner = (
            str(sync_target_fn() or service.owner_id)
            if callable(sync_target_fn)
            else str(service.owner_id)
        )

        def _read_db() -> tuple[
            list[ReminderTask],
            list[dict[str, Any]],
            list[dict[str, Any]],
            int,
            int,
            list[dict[str, Any]],
            int,
        ]:
            raw_reminders = db.list_reminder_tasks(owner_id=None)
            reminders = [
                service._row_to_reminder(r)  # noqa: SLF001
                for r in raw_reminders
            ]
            definitions = db.list_automation_definitions(owner_id=None)
            results = db.list_automation_results(
                owner_id=None, limit=_RESULTS_LOAD_LIMIT
            )
            total_results = db.count_automation_results(owner_id=None)
            unread_results = db.count_unread_results(owner_id=None)

            # Collect conflicts & pending mutations across active + server owners (C3).
            owner_candidates: list[str] = []
            for candidate in (
                service.owner_id,
                sync_owner,
                *(r.owner_id for r in reminders),
                *(str(d.get("owner_id") or "") for d in definitions),
            ):
                if candidate and candidate not in owner_candidates:
                    owner_candidates.append(candidate)

            seen_conflict_ids: set[str] = set()
            conflicts: list[dict[str, Any]] = []
            pending_mutations = 0
            for owner in owner_candidates:
                for conf in db.get_conflicts(owner):
                    cid = _safe_str(conf.get("id"))
                    if cid and cid not in seen_conflict_ids:
                        seen_conflict_ids.add(cid)
                        conflicts.append(conf)
                pending_mutations += len(db.get_pending_mutations(owner))
            conflicts = conflicts[:_CONFLICTS_LOAD_LIMIT]
            return (
                reminders,
                definitions,
                results,
                total_results,
                unread_results,
                conflicts,
                pending_mutations,
            )

        (
            reminders,
            definitions,
            raw_results,
            total_results,
            unread_results,
            raw_conflicts,
            pending_mutations,
        ) = await asyncio.to_thread(_read_db)

        all_unified = build_unified_rows(reminders, definitions, raw_results)
        active_count = sum(1 for r in all_unified if r.bucket == "active")
        paused_count = sum(1 for r in all_unified if r.bucket == "paused")
        completed_count = sum(1 for r in all_unified if r.bucket == "completed")

        visible_unified = sort_rows(
            filter_rows(all_unified, chip=self._chip, query=self._filter_text),
            self._chip,
        )
        self._last_deep_link_matched = False
        if pending_task_id and self._view == "queue":
            (
                visible_unified,
                next_chip,
                next_filter,
                focus_idx,
                _changed,
            ) = resolve_deep_link_focus(
                all_unified,
                visible_unified,
                pending_task_id,
                chip=self._chip,
                filter_text=self._filter_text,
            )
            self._chip = next_chip
            self._filter_text = next_filter
            if focus_idx is not None and 0 <= focus_idx < len(visible_unified):
                self._selected_row_id = visible_unified[focus_idx].row_id
                self._last_deep_link_matched = True

        queue_rows = tuple(self._to_queue_row_view(r) for r in visible_unified)

        defs_by_id = index_definitions_by_id(definitions)
        needle = self._filter_text.strip().lower()
        filtered_results: list[dict[str, Any]] = []
        for res in raw_results:
            if needle:
                res_defn = definition_for_result(dict(res), dict(defs_by_id))
                def_name = (
                    _safe_str(res_defn.get("name"))
                    if isinstance(res_defn, Mapping)
                    else ""
                )
                haystack = " ".join(
                    (
                        _safe_str(res.get("title")),
                        _safe_str(res.get("summary")),
                        _safe_str(res.get("kind")),
                        def_name,
                    )
                ).lower()
                if needle not in haystack:
                    continue
            filtered_results.append(res)

        result_rows = tuple(
            self._to_result_row_view(res, defs_by_id) for res in filtered_results
        )
        conflict_rows = tuple(
            self._to_conflict_row_view(conf) for conf in raw_conflicts
        )

        # Reconcile selected_row_id for the active view.
        if self._view == "queue":
            valid_ids = [r.row_id for r in queue_rows]
        elif self._view == "results":
            valid_ids = [r.result_id for r in result_rows]
        else:
            valid_ids = [r.conflict_id for r in conflict_rows]

        if not valid_ids:
            self._selected_row_id = ""
        elif self._selected_row_id not in valid_ids:
            self._selected_row_id = valid_ids[0]

        selected_queue_detail: ScheduleQueueDetailView | None = None
        selected_result_detail: ScheduleResultDetailView | None = None
        selected_conflict_detail: ScheduleConflictDetailView | None = None

        if self._view == "queue" and self._selected_row_id:
            selected_unified = next(
                (r for r in visible_unified if r.row_id == self._selected_row_id),
                None,
            )
            if selected_unified is not None:
                selected_queue_detail = await self._build_queue_detail(
                    selected_unified
                )
        elif self._view == "results" and self._selected_row_id:
            selected_raw_res = next(
                (
                    r
                    for r in filtered_results
                    if _safe_str(r.get("id")) == self._selected_row_id
                ),
                None,
            )
            if selected_raw_res is not None:
                selected_result_detail = self._build_result_detail(
                    selected_raw_res, defs_by_id
                )
        elif self._view == "conflicts" and self._selected_row_id:
            selected_raw_conf = next(
                (
                    c
                    for c in raw_conflicts
                    if _safe_str(c.get("id")) == self._selected_row_id
                ),
                None,
            )
            if selected_raw_conf is not None:
                selected_conflict_detail = self._build_conflict_detail(
                    selected_raw_conf
                )

        if caps.can_sync:
            owner_lbl = owner_display_label(sync_owner)
            sync_parts = [f"Owner: {owner_lbl}"]
            if pending_mutations > 0:
                sync_parts.append(f"{pending_mutations} pending")
            if raw_conflicts:
                sync_parts.append(f"{len(raw_conflicts)} conflicts")
            sync_status_line = " · ".join(sync_parts)
        else:
            sync_status_line = "Local-only"

        status_line = (
            f"Schedules · {active_count} active · {paused_count} paused"
            f" · {unread_results} unread results"
        )
        if raw_conflicts:
            status_line += f" · {len(raw_conflicts)} conflicts"

        if bump_revision or self._revision == 0:
            self._revision += 1

        snap = SchedulesViewSnapshot(
            revision=self._revision,
            view=self._view,
            chip=self._chip,
            filter_text=self._filter_text,
            liveness_state=liveness_state,
            liveness_line=liveness_line,
            sync_status_line=sync_status_line,
            status_line=status_line,
            total_queue_count=len(all_unified),
            active_count=active_count,
            paused_count=paused_count,
            completed_count=completed_count,
            unread_results_count=unread_results,
            total_results_count=total_results,
            open_conflicts_count=len(raw_conflicts),
            selected_row_id=self._selected_row_id,
            queue_rows=queue_rows,
            result_rows=result_rows,
            conflict_rows=conflict_rows,
            selected_queue_detail=selected_queue_detail,
            selected_result_detail=selected_result_detail,
            selected_conflict_detail=selected_conflict_detail,
            capabilities=caps,
        )
        self._loaded = True
        self._last_snapshot = snap
        return snap

    def _to_queue_row_view(self, row: UnifiedRow) -> ScheduleQueueRowView:
        if row.kind == "reminder":
            task = row.source_row
            assert isinstance(task, ReminderTask)
            local_id = str(task.id)
            status_label = task.last_status.value
            family = "reminder"
        else:
            defn = row.source_row
            assert isinstance(defn, Mapping)
            local_id = _safe_str(defn.get("id"))
            status_label = _safe_str(defn.get("lifecycle"), "configured")
            family = _safe_str(defn.get("family"), "recurring_question")
        return ScheduleQueueRowView(
            row_id=row.row_id,
            local_id=local_id,
            kind=row.kind,
            title=row.title,
            schedule_summary=row.schedule_summary,
            next_run_label=_format_dt_label(row.next_run_at),
            owner_id=row.owner_id,
            owner_label=row.owner_label,
            bucket=row.bucket,
            glyph=row.glyph,
            status_label=status_label,
            unread_count=row.unread_count,
            transfer_state=_safe_str(row.transfer_state),
            family=family,
        )

    async def _build_queue_detail(
        self, row: UnifiedRow
    ) -> ScheduleQueueDetailView:
        assert self._service is not None
        db = self._service.db
        caps = self._capabilities()

        if row.kind == "reminder":
            task = row.source_row
            assert isinstance(task, ReminderTask)
            raw_row = await asyncio.to_thread(db.get_reminder_task, str(task.id))
            locked_reason = (
                self._service.transfer_lock_reason(raw_row)
                if raw_row is not None
                else None
            )
            raw_runs = await asyncio.to_thread(
                lambda: db.list_task_runs(str(task.id), limit=_MAX_DETAIL_RUNS)
            )
            raw_incidents = await asyncio.to_thread(
                lambda: [
                    inc
                    for inc in db.list_task_incidents(
                        str(task.id), limit=_MAX_DETAIL_INCIDENTS * 2
                    )
                    if inc.get("status") == "alerting" and not inc.get("acknowledged_at")
                ][:_MAX_DETAIL_INCIDENTS]
            )
            runs = tuple(
                ScheduleRunSummaryView(
                    run_id=_safe_str(r.get("id")),
                    status=_safe_str(r.get("status"), "unknown"),
                    outcome="",
                    trigger_reason=_safe_str(r.get("task_type"), "reminder"),
                    started_at=_format_local_timestamp(r.get("started_at")),
                    ended_at=_format_local_timestamp(r.get("finished_at")),
                    summary=_safe_str(
                        r.get("error_msg") or r.get("error") or r.get("outcome") or ""
                    ),
                )
                for r in raw_runs
            )
            incidents = tuple(
                ScheduleIncidentSummaryView(
                    incident_id=int(inc.get("id") or 0),
                    severity="error" if inc.get("status") == "alerting" else "warning",
                    summary=_safe_str(
                        inc.get("signature") or inc.get("message") or "Task failure"
                    ),
                    created_at=_format_local_timestamp(
                        inc.get("last_seen_at")
                        or inc.get("first_seen_at")
                        or inc.get("created_at")
                    ),
                    acknowledged=bool(inc.get("acknowledged_at")),
                )
                for inc in raw_incidents
            )

            can_toggle = locked_reason is None
            toggle_label = "Pause" if task.enabled else "Enable"
            can_run = (
                locked_reason is None
                and not _is_server_owner(row.owner_id)
                and (row.transfer_state not in DORMANT_TRANSFER_STATES)
                and caps.has_scheduler_loop
            )
            if locked_reason:
                run_reason = locked_reason
            elif _is_server_owner(row.owner_id):
                run_reason = "Server-scoped reminders are executed by the server."
            elif row.transfer_state in DORMANT_TRANSFER_STATES:
                run_reason = "Transfer is in progress."
            elif not caps.has_scheduler_loop:
                run_reason = "Scheduler loop is not attached."
            else:
                run_reason = ""

            return ScheduleQueueDetailView(
                row_id=row.row_id,
                local_id=str(task.id),
                kind="reminder",
                title=task.title,
                subtitle=f"Reminder · {row.owner_label}",
                body_text=_safe_str(task.body),
                schedule_summary=row.schedule_summary,
                next_run_label=_format_dt_label(row.next_run_at),
                last_run_label=_format_dt_label(task.last_run_at),
                owner_id=row.owner_id,
                owner_label=row.owner_label,
                bucket=row.bucket,
                status_label=task.last_status.value,
                health_label="ready" if task.enabled else "paused",
                family="reminder",
                transfer_state=_safe_str(row.transfer_state),
                transfer_locked_reason=_safe_str(locked_reason),
                missed_count=max(0, int(task.missed_count or 0)),
                unread_count=0,
                can_toggle=can_toggle,
                toggle_label=toggle_label,
                can_run_now=can_run,
                run_now_reason=run_reason,
                can_delete=locked_reason is None,
                delete_label="Delete",
                can_duplicate=True,
                recent_runs=runs,
                open_incidents=incidents,
            )

        defn = row.source_row
        assert isinstance(defn, Mapping)
        local_id = _safe_str(defn.get("id"))
        lifecycle = _safe_str(defn.get("lifecycle"), "configured")
        family = _safe_str(defn.get("family"), "recurring_question")
        locked_reason = self._service.transfer_lock_reason(dict(defn))
        if not _is_server_owner(row.owner_id):
            local_health_fn = getattr(self._service, "local_health", None)
            if callable(local_health_fn):
                health_res = local_health_fn(dict(defn))
                health = (
                    str(health_res[0])
                    if isinstance(health_res, tuple) and health_res
                    else _safe_str(health_res, "ready")
                )
            else:
                health = _safe_str(defn.get("health"), "ready")
        else:
            health = _safe_str(defn.get("health"), "ready")
        raw_runs = await asyncio.to_thread(
            lambda: db.list_automation_runs(
                owner_id=row.owner_id,
                definition_id=local_id,
                limit=_MAX_DETAIL_RUNS,
            )
        )
        runs = tuple(
            ScheduleRunSummaryView(
                run_id=_safe_str(r.get("id")),
                status=_safe_str(r.get("status"), "unknown"),
                outcome=_safe_str(r.get("outcome"), "none"),
                trigger_reason=_safe_str(r.get("trigger_reason"), "scheduled"),
                started_at=_format_local_timestamp(
                    r.get("started_at") or r.get("created_at")
                ),
                ended_at=_format_local_timestamp(r.get("ended_at")),
                summary=_safe_str(
                    (r.get("failure_reason") or {}).get("message")
                    if isinstance(r.get("failure_reason"), Mapping)
                    else ""
                ),
            )
            for r in raw_runs
        )

        is_archived = lifecycle in {"archived", "disabled"}
        can_toggle = locked_reason is None and not is_archived
        toggle_label = "Resume" if lifecycle == "paused" else "Pause"
        can_run = (
            locked_reason is None
            and not _is_server_owner(row.owner_id)
            and lifecycle in {"configured", "paused"}
            and (row.transfer_state not in DORMANT_TRANSFER_STATES)
            and health == "ready"
            and caps.has_automation_runner
        )
        if locked_reason:
            run_reason = locked_reason
        elif _is_server_owner(row.owner_id):
            run_reason = "Server-scoped automations are executed by the server."
        elif lifecycle not in {"configured", "paused"}:
            run_reason = f"Automation is {lifecycle}."
        elif row.transfer_state in DORMANT_TRANSFER_STATES:
            run_reason = "Transfer is in progress."
        elif health != "ready":
            run_reason = f"Automation health is {health}."
        elif not caps.has_automation_runner:
            run_reason = "Automation runner is not attached."
        else:
            run_reason = ""

        question = _definition_question_text(dict(defn))
        desc = _safe_str(defn.get("description"))
        body_text = question if question else desc
        if question and desc and desc != question:
            body_text = f"{desc}\n\n{question}"

        last_run_raw = (
            raw_runs[0].get("ended_at")
            or raw_runs[0].get("started_at")
            or raw_runs[0].get("created_at")
            if raw_runs
            else None
        )
        return ScheduleQueueDetailView(
            row_id=row.row_id,
            local_id=local_id,
            kind="definition",
            title=row.title,
            subtitle=f"{family.replace('_', ' ').title()} · {row.owner_label}",
            body_text=body_text,
            schedule_summary=row.schedule_summary,
            next_run_label=_format_dt_label(row.next_run_at),
            last_run_label=_format_local_timestamp(last_run_raw),
            owner_id=row.owner_id,
            owner_label=row.owner_label,
            bucket=row.bucket,
            status_label=lifecycle,
            health_label=health,
            family=family,
            transfer_state=_safe_str(row.transfer_state),
            transfer_locked_reason=_safe_str(locked_reason),
            missed_count=0,
            unread_count=row.unread_count,
            can_toggle=can_toggle,
            toggle_label=toggle_label,
            can_run_now=can_run,
            run_now_reason=run_reason,
            can_delete=locked_reason is None and lifecycle != "archived",
            delete_label="Archive",
            can_duplicate=family == "recurring_question",
            recent_runs=runs,
            open_incidents=(),
        )

    def _to_result_row_view(
        self,
        res: Mapping[str, Any],
        defs_by_id: Mapping[str, dict[str, Any]],
    ) -> ScheduleResultRowView:
        defn = definition_for_result(dict(res), dict(defs_by_id))
        def_name = (
            _safe_str(defn.get("name"))
            if isinstance(defn, Mapping)
            else _safe_str(res.get("definition_id"), "Automation")
        )
        refs = res.get("source_refs")
        ref_count = len(refs) if isinstance(refs, list) else 0
        return ScheduleResultRowView(
            result_id=_safe_str(res.get("id")),
            definition_id=_safe_str(res.get("definition_id")),
            definition_name=def_name or "Automation",
            kind=_safe_str(res.get("kind"), "finding"),
            title=_safe_str(res.get("title"), "Untitled result"),
            summary=_safe_str(res.get("summary")),
            review_state=_safe_str(res.get("review_state"), "unread"),
            owner_label=owner_display_label(res.get("owner_id") or "local"),
            created_at=_format_local_timestamp(res.get("created_at")),
            source_ref_count=ref_count,
        )

    def _build_result_detail(
        self,
        res: Mapping[str, Any],
        defs_by_id: Mapping[str, dict[str, Any]],
    ) -> ScheduleResultDetailView:
        row = self._to_result_row_view(res, defs_by_id)
        refs = res.get("source_refs")
        formatted_refs = (
            tuple(_format_source_ref(item) for item in refs[:_MAX_DETAIL_REFS])
            if isinstance(refs, list)
            else ()
        )
        return ScheduleResultDetailView(
            result_id=row.result_id,
            definition_id=row.definition_id,
            definition_name=row.definition_name,
            run_id=_safe_str(res.get("run_id")),
            kind=row.kind,
            title=row.title,
            summary=row.summary,
            answer_text=_format_answer_text(res.get("answer")),
            review_state=row.review_state,
            review_note=_safe_str(res.get("review_note")),
            owner_label=row.owner_label,
            created_at=row.created_at,
            source_refs=formatted_refs,
        )

    def _to_conflict_row_view(self, conf: Mapping[str, Any]) -> ScheduleConflictRowView:
        local_data = conf.get("local_state")
        if not isinstance(local_data, Mapping):
            local_data = conf.get("local_data")
        if isinstance(local_data, Mapping) and isinstance(
            local_data.get("record"), Mapping
        ):
            local_data = local_data["record"]
        server_data = conf.get("server_state")
        if not isinstance(server_data, Mapping):
            server_data = conf.get("server_data")
        if isinstance(server_data, Mapping) and isinstance(
            server_data.get("record"), Mapping
        ):
            server_data = server_data["record"]
        title = ""
        for blob in (local_data, server_data):
            if isinstance(blob, Mapping):
                candidate = str(blob.get("title") or blob.get("name") or "").strip()
                if candidate:
                    title = candidate
                    break
        entity_kind = _safe_str(conf.get("primitive") or conf.get("entity_type"), "task")
        entity_id = _safe_str(conf.get("local_id") or conf.get("server_id") or conf.get("id"))
        if not title:
            title = f"{entity_kind}:{entity_id}"
        return ScheduleConflictRowView(
            conflict_id=_safe_str(conf.get("id")),
            entity_kind=entity_kind,
            entity_id=entity_id,
            title=title,
            owner_label=owner_display_label(conf.get("owner_id") or "local"),
            local_updated_at=_format_local_timestamp(
                local_data.get("updated_at") if isinstance(local_data, Mapping) else None
            ),
            server_updated_at=_format_local_timestamp(
                server_data.get("updated_at")
                if isinstance(server_data, Mapping)
                else None
            ),
            summary=_safe_str(conf.get("reason") or "Local and server versions diverged."),
            retry_count=max(0, int(conf.get("retry_count") or 0)),
        )

    def _build_conflict_detail(
        self, conf: Mapping[str, Any]
    ) -> ScheduleConflictDetailView:
        row = self._to_conflict_row_view(conf)
        local_blob = conf.get("local_state")
        if local_blob is None:
            local_blob = conf.get("local_data")
        server_blob = conf.get("server_state")
        if server_blob is None:
            server_blob = conf.get("server_data")
        return ScheduleConflictDetailView(
            conflict_id=row.conflict_id,
            entity_kind=row.entity_kind,
            entity_id=row.entity_id,
            title=row.title,
            owner_label=row.owner_label,
            local_updated_at=row.local_updated_at,
            server_updated_at=row.server_updated_at,
            summary=row.summary,
            local_excerpt=_excerpt_json(local_blob),
            server_excerpt=_excerpt_json(server_blob),
            retry_count=row.retry_count,
        )

    # -- Public Snapshot & Command API ---------------------------------------

    async def snapshot(self, *, refresh: bool = False) -> SchedulesViewSnapshot:
        async with self._mutation_lock:
            if self._loaded and not refresh and self._last_snapshot is not None:
                return self._last_snapshot
            snap = await self._load_state_locked(bump_revision=refresh or not self._loaded)
        if refresh:
            self._notify_listeners(snap)
        return snap

    async def refresh(self) -> SchedulesCommandResult:
        async with self._mutation_lock:
            snap = await self._load_state_locked(bump_revision=True)
        self._notify_listeners(snap)
        return SchedulesCommandResult(
            action="refresh",
            accepted=True,
            revision=snap.revision,
            status="ok",
            message="Schedules refreshed.",
            snapshot=snap,
        )

    async def set_view(self, view: str) -> SchedulesCommandResult:
        if view not in SCHEDULES_VIEW_MODES:
            return self._declined("set_view", "invalid_schedules_view", f"Unsupported view: {view}")
        async with self._mutation_lock:
            self._view = view  # type: ignore[assignment]
            self._selected_row_id = ""
            snap = await self._load_state_locked(bump_revision=True)
        self._notify_listeners(snap)
        return SchedulesCommandResult(
            action="set_view",
            accepted=True,
            revision=snap.revision,
            status="ok",
            message=f"Switched to {view}.",
            snapshot=snap,
        )

    async def set_chip(self, chip: str) -> SchedulesCommandResult:
        if chip not in SCHEDULES_CHIPS:
            return self._declined("set_chip", "invalid_schedules_chip", f"Unsupported chip: {chip}")
        async with self._mutation_lock:
            self._view = "queue"
            self._chip = chip  # type: ignore[assignment]
            snap = await self._load_state_locked(bump_revision=True)
        self._notify_listeners(snap)
        return SchedulesCommandResult(
            action="set_chip",
            accepted=True,
            revision=snap.revision,
            status="ok",
            message=f"Filter chip: {chip}.",
            snapshot=snap,
        )

    async def set_filter(self, filter_text: str) -> SchedulesCommandResult:
        async with self._mutation_lock:
            self._filter_text = str(filter_text).strip()
            snap = await self._load_state_locked(bump_revision=True)
        self._notify_listeners(snap)
        return SchedulesCommandResult(
            action="set_filter",
            accepted=True,
            revision=snap.revision,
            status="ok",
            message=(
                f"Filtered by '{self._filter_text}'."
                if self._filter_text
                else "Search filter cleared."
            ),
            snapshot=snap,
        )

    async def clear_filters(self) -> SchedulesCommandResult:
        async with self._mutation_lock:
            self._chip = "all"
            self._filter_text = ""
            snap = await self._load_state_locked(bump_revision=True)
        self._notify_listeners(snap)
        return SchedulesCommandResult(
            action="clear_filters",
            accepted=True,
            revision=snap.revision,
            status="ok",
            message="Filters cleared.",
            snapshot=snap,
        )

    async def select_row(self, row_id: str) -> SchedulesCommandResult:
        cleaned = str(row_id).strip()
        if not cleaned:
            return self._declined("select_row", "invalid_payload_field", "Row id is required.")
        async with self._mutation_lock:
            if not self._loaded or self._last_snapshot is None:
                await self._load_state_locked(bump_revision=False)
            cur = self._last_snapshot
            assert cur is not None
            if self._view == "queue":
                valid_ids = {r.row_id for r in cur.queue_rows}
            elif self._view == "results":
                valid_ids = {r.result_id for r in cur.result_rows}
            else:
                valid_ids = {r.conflict_id for r in cur.conflict_rows}
            if cleaned not in valid_ids:
                return self._declined(
                    "select_row", "row_not_found", "Scheduled item not found in current view."
                )
            self._selected_row_id = cleaned
            snap = await self._load_state_locked(bump_revision=True)
        self._notify_listeners(snap)
        return SchedulesCommandResult(
            action="select_row",
            accepted=True,
            revision=snap.revision,
            status="ok",
            message="",
            snapshot=snap,
        )

    async def move_selection(self, direction: str) -> SchedulesCommandResult:
        if direction not in {"up", "down"}:
            return self._declined(
                "move_selection", "invalid_payload_field", "Direction must be up or down."
            )
        async with self._mutation_lock:
            if not self._loaded or self._last_snapshot is None:
                await self._load_state_locked(bump_revision=False)
            cur = self._last_snapshot
            assert cur is not None
            if self._view == "queue":
                ids = [r.row_id for r in cur.queue_rows]
            elif self._view == "results":
                ids = [r.result_id for r in cur.result_rows]
            else:
                ids = [r.conflict_id for r in cur.conflict_rows]
            if ids:
                try:
                    idx = ids.index(self._selected_row_id)
                except ValueError:
                    idx = 0
                next_idx = max(0, idx - 1) if direction == "up" else min(len(ids) - 1, idx + 1)
                self._selected_row_id = ids[next_idx]
            snap = await self._load_state_locked(bump_revision=True)
        self._notify_listeners(snap)
        return SchedulesCommandResult(
            action="move_selection",
            accepted=True,
            revision=snap.revision,
            status="ok",
            message="",
            snapshot=snap,
        )

    async def apply_nav_context(
        self,
        *,
        task_id: str | None = None,
        view: str | None = None,
    ) -> SchedulesCommandResult:
        if view is not None and view not in SCHEDULES_VIEW_MODES:
            return self._declined(
                "apply_nav_context",
                "invalid_schedules_view",
                f"Unsupported view: {view}",
            )
        resolved_task_id = extract_navigation_task_id(
            {SCHEDULES_NAV_CONTEXT_TASK_ID: task_id} if task_id else None
        )
        async with self._mutation_lock:
            if view is not None:
                self._view = view  # type: ignore[assignment]
            elif resolved_task_id is not None:
                self._view = "queue"
            effective_task_id = resolved_task_id if self._view == "queue" else None
            snap = await self._load_state_locked(
                pending_task_id=effective_task_id, bump_revision=True
            )
            matched = self._last_deep_link_matched
        self._notify_listeners(snap)
        if effective_task_id is not None:
            msg = "Focused scheduled item." if matched else "Scheduled item not found."
        else:
            msg = ""
        return SchedulesCommandResult(
            action="apply_nav_context",
            accepted=True,
            revision=snap.revision,
            status="ok",
            message=msg,
            snapshot=snap,
        )

    async def toggle_enabled(self, row_id: str) -> SchedulesCommandResult:
        if self._service is None:
            return self._declined("toggle_enabled", "service_unavailable", "Scheduling service unavailable.")
        kind, local_id = _split_row_id(row_id)
        if not local_id:
            return self._declined("toggle_enabled", "row_not_found", "Scheduled item not found.")

        async with self._mutation_lock:
            if kind == "reminder":
                rem = await self._service.get_reminder(local_id)
                if rem is None:
                    return self._declined("toggle_enabled", "row_not_found", "Reminder not found.")
                new_enabled = not rem.enabled
                updated = await self._service.update_reminder(
                    local_id, {"enabled": new_enabled}, owner_id=rem.owner_id
                )
                if updated is None:
                    return self._declined(
                        "toggle_enabled",
                        "transfer_in_progress",
                        "Reminder cannot be modified right now.",
                    )
                msg = f"{'Enabled' if new_enabled else 'Paused'} reminder '{rem.title}'."
            elif kind == "definition":
                raw = await asyncio.to_thread(
                    self._service.db.get_automation_definition, local_id
                )
                if raw is None:
                    return self._declined("toggle_enabled", "row_not_found", "Automation not found.")
                lifecycle = _safe_str(raw.get("lifecycle"), "configured")
                if lifecycle in {"archived", "disabled"}:
                    return self._declined(
                        "toggle_enabled",
                        "lifecycle_locked",
                        f"Cannot toggle an {lifecycle} automation.",
                    )
                action = "resume" if lifecycle == "paused" else "pause"
                outcome = await self._service.set_definition_lifecycle(local_id, action)
                if outcome.status != "saved":
                    err_msg = _extract_outcome_error(
                        outcome, "Could not update automation lifecycle."
                    )
                    return self._declined("toggle_enabled", "lifecycle_refused", err_msg)
                msg = f"{'Resumed' if action == 'resume' else 'Paused'} automation '{_safe_str(raw.get('name'))}'."
            else:
                return self._declined("toggle_enabled", "invalid_row_id", "Invalid row identifier.")

            snap = await self._load_state_locked(bump_revision=True)
        self._notify_listeners(snap)
        return SchedulesCommandResult(
            action="toggle_enabled",
            accepted=True,
            revision=snap.revision,
            status="ok",
            message=msg,
            snapshot=snap,
        )

    async def run_now(self, row_id: str) -> SchedulesCommandResult:
        if self._service is None:
            return self._declined("run_now", "service_unavailable", "Scheduling service unavailable.")
        kind, local_id = _split_row_id(row_id)
        if not local_id:
            return self._declined("run_now", "row_not_found", "Scheduled item not found.")

        refused_snap: SchedulesViewSnapshot | None = None
        async with self._mutation_lock:
            if kind == "reminder":
                if self._scheduler_loop is None:
                    return self._declined(
                        "run_now",
                        "scheduler_loop_unavailable",
                        "Cannot run reminder now: scheduler loop is not attached.",
                    )
                result = await self._service.run_reminder_now(
                    local_id, loop=self._scheduler_loop
                )
                if result is None:
                    refused_snap = await self._load_state_locked(bump_revision=True)
                else:
                    msg = f"Dispatched reminder '{result.title}'."
            elif kind == "definition":
                outcome = await self._service.run_automation_now(local_id)
                if outcome is None:
                    return self._declined(
                        "run_now",
                        "run_refused",
                        "Automation run was refused (runner unavailable, server-scoped, or not ready).",
                    )
                msg = (
                    "Automation run already in flight."
                    if outcome.get("deduped")
                    else "Started manual automation run."
                )
            else:
                return self._declined("run_now", "invalid_row_id", "Invalid row identifier.")

            if refused_snap is None:
                snap = await self._load_state_locked(bump_revision=True)
        if refused_snap is not None:
            self._notify_listeners(refused_snap)
            return SchedulesCommandResult(
                action="run_now",
                accepted=False,
                revision=refused_snap.revision,
                status="declined",
                message="Reminder run was refused (server-scoped, transfer-locked, or failed).",
                severity="warning",
                reason="run_refused",
                snapshot=refused_snap,
            )
        self._notify_listeners(snap)
        return SchedulesCommandResult(
            action="run_now",
            accepted=True,
            revision=snap.revision,
            status="ok",
            message=msg,
            snapshot=snap,
        )

    async def create_reminder(
        self,
        *,
        title: str,
        schedule_kind: str = "recurring",
        cron: str | None = None,
        run_at: str | None = None,
        body: str | None = None,
        timezone_name: str | None = None,
    ) -> SchedulesCommandResult:
        if self._service is None:
            return self._declined(
                "create_reminder", "service_unavailable", "Scheduling service unavailable."
            )
        clean_title = str(title).strip()
        if not clean_title:
            return self._declined(
                "create_reminder", "invalid_payload_field", "Reminder title is required."
            )
        if schedule_kind not in {"one_time", "recurring"}:
            return self._declined(
                "create_reminder",
                "invalid_payload_field",
                "schedule_kind must be one_time or recurring.",
            )
        tz_clean = (timezone_name or "").strip() or "UTC"
        if not is_valid_zone(tz_clean):
            return self._declined(
                "create_reminder",
                "invalid_schedule",
                "Invalid IANA timezone name.",
            )
        payload: dict[str, Any] = {
            "title": clean_title,
            "body": (body or "").strip() or None,
            "schedule_kind": ScheduleKind(schedule_kind),
            "timezone": tz_clean,
        }
        if schedule_kind == "recurring":
            cron_clean = (cron or "").strip() or "0 9 * * *"
            if not croniter.is_valid(cron_clean):
                return self._declined(
                    "create_reminder",
                    "invalid_schedule",
                    "Invalid reminder cron expression.",
                )
            payload["cron"] = cron_clean
        else:
            run_at_clean = (run_at or "").strip()
            if not run_at_clean:
                return self._declined(
                    "create_reminder",
                    "invalid_payload_field",
                    "run_at is required for one_time reminders.",
                )
            try:
                parsed_run_at = datetime.fromisoformat(
                    run_at_clean.replace("Z", "+00:00")
                )
            except ValueError:
                return self._declined(
                    "create_reminder",
                    "invalid_payload_field",
                    "run_at must be a valid ISO-8601 timestamp.",
                )
            if parsed_run_at.tzinfo is None:
                parsed_run_at = parsed_run_at.replace(tzinfo=timezone.utc)
            payload["run_at"] = parsed_run_at

        async with self._mutation_lock:
            try:
                created = await self._service.create_reminder(payload)
            except (ValueError, TypeError, KeyError):
                return self._declined(
                    "create_reminder",
                    "invalid_schedule",
                    "Invalid reminder schedule expression.",
                )
            self._view = "queue"
            if self._chip in ("paused", "completed"):
                self._chip = "all"
            self._selected_row_id = f"reminder:{created.id}"
            snap = await self._load_state_locked(
                pending_task_id=str(created.id), bump_revision=True
            )
        self._notify_listeners(snap)
        return SchedulesCommandResult(
            action="create_reminder",
            accepted=True,
            revision=snap.revision,
            status="ok",
            message=f"Created reminder '{created.title}'.",
            snapshot=snap,
        )

    async def delete_reminder(self, row_id: str) -> SchedulesCommandResult:
        if self._service is None:
            return self._declined(
                "delete_reminder", "service_unavailable", "Scheduling service unavailable."
            )
        kind, local_id = _split_row_id(row_id)
        if not local_id:
            return self._declined("delete_reminder", "row_not_found", "Scheduled item not found.")

        async with self._mutation_lock:
            if kind == "reminder":
                rem = await self._service.get_reminder(local_id)
                if rem is None:
                    return self._declined(
                        "delete_reminder", "row_not_found", "Reminder not found."
                    )
                deleted = await self._service.delete_reminder(
                    local_id, owner_id=rem.owner_id
                )
                if not deleted:
                    return self._declined(
                        "delete_reminder",
                        "delete_refused",
                        "Reminder could not be deleted (missing or transfer-locked).",
                    )
                msg = "Deleted reminder."
            elif kind == "definition":
                outcome = await self._service.set_definition_lifecycle(local_id, "archive")
                if outcome.status != "saved":
                    err_msg = _extract_outcome_error(
                        outcome, "Could not archive automation."
                    )
                    return self._declined("delete_reminder", "archive_refused", err_msg)
                msg = "Archived automation."
            else:
                return self._declined("delete_reminder", "invalid_row_id", "Invalid row identifier.")

            if self._selected_row_id == row_id:
                self._selected_row_id = ""
            snap = await self._load_state_locked(bump_revision=True)
        self._notify_listeners(snap)
        return SchedulesCommandResult(
            action="delete_reminder",
            accepted=True,
            revision=snap.revision,
            status="ok",
            message=msg,
            snapshot=snap,
        )

    async def duplicate_row(self, row_id: str) -> SchedulesCommandResult:
        if self._service is None:
            return self._declined(
                "duplicate_row", "service_unavailable", "Scheduling service unavailable."
            )
        kind, local_id = _split_row_id(row_id)
        if not local_id:
            return self._declined("duplicate_row", "row_not_found", "Scheduled item not found.")

        async with self._mutation_lock:
            if kind == "reminder":
                rem = await self._service.get_reminder(local_id)
                if rem is None:
                    return self._declined("duplicate_row", "row_not_found", "Reminder not found.")
                payload = rem.model_dump(
                    exclude={
                        "id",
                        "server_id",
                        "owner_id",
                        "created_at",
                        "updated_at",
                        "sync_version",
                        "next_run_at",
                        "last_run_at",
                        "missed_at",
                        "missed_count",
                        "transfer_state",
                    }
                )
                payload["title"] = f"{rem.title} (copy)"
                try:
                    created = await self._service.create_reminder(
                        payload, owner_id="local"
                    )
                except (ValueError, TypeError, KeyError):
                    return self._declined(
                        "duplicate_row",
                        "invalid_schedule",
                        "Could not duplicate reminder schedule.",
                    )
                self._view = "queue"
                self._selected_row_id = f"reminder:{created.id}"
                msg = f"Duplicated reminder '{rem.title}'."
            elif kind == "definition":
                raw = await asyncio.to_thread(
                    self._service.db.get_automation_definition, local_id
                )
                if raw is None:
                    return self._declined("duplicate_row", "row_not_found", "Automation not found.")
                if _safe_str(raw.get("family")) != "recurring_question":
                    return self._declined(
                        "duplicate_row",
                        "unsupported_family",
                        "Only recurring_question automations can be duplicated here.",
                    )
                dup_payload = _duplicate_definition_payload(dict(raw))
                outcome = await self._service.save_definition(dup_payload, owner_id="local")
                if outcome.status != "saved" or not outcome.definition_id:
                    return self._declined(
                        "duplicate_row",
                        "duplicate_failed",
                        _extract_outcome_error(
                            outcome, "Could not duplicate automation."
                        ),
                    )
                self._view = "queue"
                self._selected_row_id = f"definition:{outcome.definition_id}"
                msg = f"Duplicated automation '{_safe_str(raw.get('name'))}'."
            else:
                return self._declined("duplicate_row", "invalid_row_id", "Invalid row identifier.")

            snap = await self._load_state_locked(bump_revision=True)
        self._notify_listeners(snap)
        return SchedulesCommandResult(
            action="duplicate_row",
            accepted=True,
            revision=snap.revision,
            status="ok",
            message=msg,
            snapshot=snap,
        )

    async def review_result(
        self,
        result_id: str,
        review_state: str,
        *,
        review_note: str | None = None,
    ) -> SchedulesCommandResult:
        if self._service is None:
            return self._declined(
                "review_result", "service_unavailable", "Scheduling service unavailable."
            )
        valid_states = {s.value for s in ReviewState}
        if review_state not in valid_states:
            return self._declined(
                "review_result",
                "invalid_payload_field",
                "review_state must be unread, read, or dismissed.",
            )
        async with self._mutation_lock:
            ok = await self._service.review_automation_result(
                result_id, review_state, review_note=review_note
            )
            if not ok:
                return self._declined(
                    "review_result", "result_not_found", "Automation result not found."
                )
            snap = await self._load_state_locked(bump_revision=True)
        self._notify_listeners(snap)
        return SchedulesCommandResult(
            action="review_result",
            accepted=True,
            revision=snap.revision,
            status="ok",
            message=f"Marked result {review_state}.",
            snapshot=snap,
        )

    async def acknowledge_incident(self, incident_id: int) -> SchedulesCommandResult:
        if self._service is None:
            return self._declined(
                "acknowledge_incident",
                "service_unavailable",
                "Scheduling service unavailable.",
            )
        if incident_id <= 0:
            return self._declined(
                "acknowledge_incident",
                "invalid_payload_field",
                "incident_id must be a positive integer.",
            )
        now = self._now_fn()
        service = self._service
        async with self._mutation_lock:
            def _ack_if_alerting() -> bool:
                with service.db.connection() as conn:
                    row = conn.execute(
                        "SELECT 1 FROM task_incidents WHERE id = ? AND status = 'alerting'",
                        (int(incident_id),),
                    ).fetchone()
                if row is None:
                    return False
                service.db.acknowledge_incident(incident_id, now)
                return True

            acked = await asyncio.to_thread(_ack_if_alerting)
            if not acked:
                return self._declined(
                    "acknowledge_incident",
                    "incident_not_found",
                    "Open incident not found.",
                )
            snap = await self._load_state_locked(bump_revision=True)
        self._notify_listeners(snap)
        return SchedulesCommandResult(
            action="acknowledge_incident",
            accepted=True,
            revision=snap.revision,
            status="ok",
            message="Incident acknowledged.",
            snapshot=snap,
        )

    async def sync_now(self) -> SchedulesCommandResult:
        if self._service is None:
            return self._declined(
                "sync_now", "service_unavailable", "Scheduling service unavailable."
            )
        if not self._capabilities().can_sync:
            return self._declined(
                "sync_now",
                "sync_unavailable",
                "Sync unavailable in local-only mode.",
            )
        async with self._mutation_lock:
            outcome = await self._service.sync_now()
            if outcome is None:
                return self._declined(
                    "sync_now",
                    "sync_blocked",
                    "Sync blocked by recovery activation scope.",
                )
            snap = await self._load_state_locked(bump_revision=True)
        self._notify_listeners(snap)
        ok = not getattr(outcome, "errors", None)
        return SchedulesCommandResult(
            action="sync_now",
            accepted=True,
            revision=snap.revision,
            status="ok",
            message="Sync completed." if ok else "Sync finished with warnings.",
            severity="information" if ok else "warning",
            snapshot=snap,
        )

    def _declined(
        self, action: str, reason: str, message: str
    ) -> SchedulesCommandResult:
        return SchedulesCommandResult(
            action=action,
            accepted=False,
            revision=self._revision,
            status="declined",
            message=message,
            severity="warning",
            reason=reason,
            snapshot=self._last_snapshot,
        )


def _split_row_id(row_id: str) -> tuple[str, str]:
    raw = str(row_id or "").strip()
    if ":" not in raw:
        return "", ""
    kind, local_id = raw.split(":", 1)
    return kind.strip(), local_id.strip()
