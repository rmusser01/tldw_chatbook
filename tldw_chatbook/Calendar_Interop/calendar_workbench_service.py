"""App-free Calendar workbench service for ADR-385 Steps 1–2 and ADR-250.

Coordinates ``CalendarScopeService`` across all six Calendar views (``agenda``,
``week``, ``sync``, ``month``, ``day``, ``free_busy``) with zero Textual,
``UI``, or ``TldwCli`` imports so both Textual and external Ratatui shells
share one authoritative domain boundary (ADR-386, ADR-415, ADR-431).
"""

from __future__ import annotations

import asyncio
import calendar
import inspect
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone, tzinfo
from typing import Any, Literal
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import ValidationError

from tldw_chatbook.Calendar_Interop.errors import (
    CalendarError,
    CalendarItemNotFound,
    CalendarNotFound,
    CalendarPermissionDenied,
    CalendarRateLimitError,
    CalendarReadOnlyError,
    CalendarRouteDisabledError,
    CalendarSyncError,
    CalendarValidationError,
)
from tldw_chatbook.Constants import (
    CALENDAR_NAV_CONTEXT_ANCHOR_DATE,
    CALENDAR_NAV_CONTEXT_CALENDAR_ITEM_ID,
    CALENDAR_NAV_CONTEXT_ITEM_ID,
    CALENDAR_NAV_CONTEXT_SOURCE_MODE,
    CALENDAR_NAV_CONTEXT_VIEW_MODE,
    LIBRARY_NAV_CONTEXT_CONVERSATION_ID,
    LIBRARY_NAV_CONTEXT_MODE,
    LIBRARY_NAV_CONTEXT_NOTE_ID,
    LIBRARY_NAV_CONTEXT_OPEN_SOURCE_ID,
    LIBRARY_NAV_CONTEXT_OPEN_SOURCE_TYPE,
    SCHEDULES_NAV_CONTEXT_TASK_ID,
    TAB_LIBRARY,
    TAB_SCHEDULES,
)
from tldw_chatbook.runtime_policy.types import PolicyDeniedError
from tldw_chatbook.tldw_api.calendar_schemas import (
    CalendarAnnotationCreateRequest,
    CalendarCreateRequest,
    CalendarItemCopyRequest,
    CalendarItemCreateRequest,
    CalendarItemUpdateRequest,
    CalendarLinkCreateRequest,
    CalendarLocalTagsUpdateRequest,
    CalendarRecurrenceRequest,
    CalendarReminderCreateRequest,
    CalendarViewItemResponse,
    ExternalCalendarBindingCreateRequest,
)

CalendarViewMode = Literal["agenda", "week", "sync", "month", "day", "free_busy"]
CALENDAR_VIEW_MODES: tuple[str, ...] = (
    "agenda",
    "week",
    "sync",
    "month",
    "day",
    "free_busy",
)
CALENDAR_SOURCE_MODES: tuple[str, ...] = ("local", "server")
CALENDAR_ITEM_KINDS: tuple[str, ...] = ("event", "todo")
CALENDAR_EDIT_SCOPES: tuple[str, ...] = ("series", "single", "following")
CALENDAR_DELETE_SCOPES: tuple[str, ...] = ("series", "single")
CALENDAR_SYNC_OPS: tuple[str, ...] = (
    "select_account",
    "select_binding",
    "verify_account",
    "discover_account",
    "revoke_account",
    "delete_account",
    "trigger_sync",
    "enable_binding",
    "disable_binding",
    "delete_binding",
    "bind_remote",
    "toggle_auto_sync",
)

_AGENDA_WINDOW_DAYS = 14
_DAY_FREE_GAP_MIN_MINUTES = 15
_DEFAULT_TIMED_DURATION_MINUTES = 30
_WORK_START_HOUR = 8
_WORK_END_HOUR = 20

_MAX_ITEMS = 250
_MAX_CALENDARS = 100
_MAX_ANNOTATIONS = 100
_MAX_LINKS = 50
_MAX_TAGS = 50
_MAX_SYNC_ACCOUNTS = 50
_MAX_SYNC_BINDINGS = 100
_MAX_SYNC_EVENTS = 100
_MAX_DISCOVERED = 100
_MAX_WARNINGS = 32
_MAX_CAPABILITY_NOTICES = 32
_MAX_FILTER_QUERY_CHARS = 256
_MAX_ERROR_CHARS = 300

_CANCELLED_STATUSES = frozenset({"cancelled", "canceled"})
_SAFE_LINK_TARGETS = frozenset({"scheduled_task", "note", "media", "conversation"})
_UNSAFE_LINK_SCHEMES = frozenset(
    {
        "http",
        "https",
        "javascript",
        "data",
        "vbscript",
        "file",
        "mailto",
        "ftp",
        "ssh",
        "tel",
    }
)
_ROUTE_DISABLED_RECOVERY_MESSAGE = (
    "Server Calendar API is disabled (/api/v1/calendar returned 404). "
    "Enable `calendar` in `[API-Routes] enable` or switch to Local mode."
)
_PATH_TOKEN_RE = re.compile(
    r"(?:(?:/(?:Users|home|var|tmp|private|etc|opt|mnt|Volumes|root|srv)/[^\s\"']+)|(?:~/[^\s\"']+)|(?:[A-Za-z]:\\[^\s\"']+))"
)
_URL_USERINFO_RE = re.compile(r"://[^/\s@]+@")
_AUTH_TOKEN_RE = re.compile(
    r"(?i)\b(?:(?:bearer|basic)\s+[^\s,;\"']+|authorization\s*:\s*(?:(?:bearer|basic|token|digest)\s+)?[^\s,;\"']+)"
)


def _safe_str(value: Any, default: str = "") -> str:
    if value is None:
        return default
    return str(value)


def _sanitize_error_message(exc: BaseException | str, fallback: str) -> str:
    raw = str(exc) if isinstance(exc, BaseException) else exc
    text = "".join(
        ch if ord(ch) >= 0x20 and not (0x7F <= ord(ch) <= 0x9F) else " "
        for ch in (raw or "")
    )
    text = " ".join(text.split())
    text = _URL_USERINFO_RE.sub("://<redacted>@", text)
    text = _AUTH_TOKEN_RE.sub("<redacted>", text)
    text = _PATH_TOKEN_RE.sub("<path>", text)
    if not text:
        return fallback
    return text[:_MAX_ERROR_CHARS]


async def _maybe_await(value: Any) -> Any:
    if inspect.isawaitable(value):
        return await value
    return value


def _resolve_tz(tz_name: str | None) -> ZoneInfo:
    name = (tz_name or "").strip() or "UTC"
    try:
        return ZoneInfo(name)
    except (ZoneInfoNotFoundError, ValueError):
        return ZoneInfo("UTC")


def _default_timezone_name() -> str:
    try:
        tz = datetime.now().astimezone().tzinfo
        key = getattr(tz, "key", None)
        if isinstance(key, str) and key.strip():
            ZoneInfo(key.strip())
            return key.strip()
    except (ZoneInfoNotFoundError, ValueError):
        pass
    return "UTC"


def _local_midnight(day: date, tz_obj: ZoneInfo) -> datetime:
    wall = datetime.combine(day, time.min, tzinfo=tz_obj)
    return wall.astimezone(timezone.utc).astimezone(tz_obj)


def _week_start_for(anchor: date) -> date:
    return anchor - timedelta(days=anchor.weekday())


def _month_grid_bounds(anchor: date) -> tuple[date, date]:
    first_of_month = date(anchor.year, anchor.month, 1)
    last_day = calendar.monthrange(anchor.year, anchor.month)[1]
    last_of_month = date(anchor.year, anchor.month, last_day)
    grid_start = first_of_month - timedelta(days=first_of_month.weekday())
    grid_end = last_of_month + timedelta(days=6 - last_of_month.weekday())
    return grid_start, grid_end


def _shift_month(anchor: date, delta_months: int) -> date:
    total_months = anchor.year * 12 + (anchor.month - 1) + int(delta_months)
    year, month_zero = divmod(total_months, 12)
    month = month_zero + 1
    clamped_day = min(anchor.day, calendar.monthrange(year, month)[1])
    return date(year, month, clamped_day)


def _has_time_component(raw: str) -> bool:
    return "T" in raw or "t" in raw or " " in raw


def _is_cancelled_item(item: CalendarViewItemResponse) -> bool:
    return str(item.status or "").strip().lower() in _CANCELLED_STATUSES


def _is_all_day_item(item: CalendarViewItemResponse) -> bool:
    raw = (item.start_at or item.due_at or "").strip()
    return bool(item.all_day or (raw and not _has_time_component(raw)))


def _is_item_editable(item: CalendarViewItemResponse) -> bool:
    return (
        item.source_owner == "tldw"
        and getattr(item, "read_only_reason", None) is None
        and not bool(getattr(item, "provider_owned", False))
    )


def _ownership_label(source_owner: str, read_only_reason: str | None = None) -> str:
    if source_owner == "tldw":
        return "Local (Read-only)" if read_only_reason is not None else "Local"
    if source_owner == "provider":
        return "Provider"
    if source_owner == "linked_projection":
        return "Scheduled"
    return str(source_owner or "Unknown")


def _parse_civil_date(raw: str | None) -> date | None:
    if not raw:
        return None
    text = raw.strip()
    if not text:
        return None
    try:
        return (
            datetime.fromisoformat(text).date()
            if _has_time_component(text)
            else date.fromisoformat(text)
        )
    except ValueError:
        return None


def _parse_timed_in_zone(
    raw: str,
    target_tz: tzinfo,
    item_metadata: Mapping[str, Any] | None = None,
) -> datetime | None:
    text = raw.strip()
    if not text or not _has_time_component(text):
        return None
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        fallback_tz: tzinfo = target_tz
        meta_tz = (
            item_metadata.get("timezone")
            if isinstance(item_metadata, Mapping)
            else None
        )
        if isinstance(meta_tz, str) and meta_tz.strip():
            try:
                fallback_tz = ZoneInfo(meta_tz.strip())
            except (ZoneInfoNotFoundError, ValueError):
                fallback_tz = target_tz
        parsed = parsed.replace(tzinfo=fallback_tz)
    return parsed.astimezone(target_tz)


def _normalize_wall_in_zone(day: date, wall_time: time, target_tz: tzinfo) -> datetime:
    wall = datetime.combine(day, wall_time, tzinfo=target_tz)
    if isinstance(target_tz, ZoneInfo):
        return wall.astimezone(timezone.utc).astimezone(target_tz)
    return wall


def _day_bounds_in_zone(day: date, target_tz: tzinfo) -> tuple[datetime, datetime]:
    return (
        _normalize_wall_in_zone(day, time.min, target_tz),
        _normalize_wall_in_zone(day + timedelta(days=1), time.min, target_tz),
    )


def _work_window_bounds_in_zone(
    day: date,
    target_tz: tzinfo,
    work_start_hour: int = _WORK_START_HOUR,
    work_end_hour: int = _WORK_END_HOUR,
) -> tuple[datetime, datetime]:
    day_start, day_end = _day_bounds_in_zone(day, target_tz)
    if work_start_hour <= 0:
        ws = day_start
    elif work_start_hour >= 24:
        ws = day_end
    else:
        ws = _normalize_wall_in_zone(day, time(hour=work_start_hour), target_tz)
    if work_end_hour <= 0:
        we = day_start
    elif work_end_hour >= 24:
        we = day_end
    else:
        we = _normalize_wall_in_zone(day, time(hour=work_end_hour), target_tz)
    return ws, we


def _format_item_time_label(item: CalendarViewItemResponse, tz_name: str) -> str:
    if item.all_day:
        return "All day"
    target_tz = _resolve_tz(tz_name)
    if item.start_at:
        start_dt = _parse_timed_in_zone(item.start_at, target_tz, item.metadata)
        if start_dt is None:
            return item.start_at
        start_label = start_dt.strftime("%H:%M")
        if item.end_at:
            end_dt = _parse_timed_in_zone(item.end_at, target_tz, item.metadata)
            if end_dt is not None:
                return f"{start_label}-{end_dt.strftime('%H:%M')}"
        return start_label
    if item.due_at:
        due_dt = _parse_timed_in_zone(item.due_at, target_tz, item.metadata)
        if due_dt is None:
            return f"Due {item.due_at}"
        return f"Due {due_dt.strftime('%H:%M')}"
    return ""


def _item_primary_day(item: CalendarViewItemResponse, target_tz: tzinfo) -> date | None:
    raw = (item.start_at or item.due_at or "").strip()
    if not raw:
        return None
    if _is_all_day_item(item):
        return _parse_civil_date(raw)
    dt = _parse_timed_in_zone(raw, target_tz, item.metadata)
    return dt.date() if dt is not None else _parse_civil_date(raw)


def _expand_item_days_in_range(
    item: CalendarViewItemResponse,
    range_start: date,
    range_end: date,
    target_tz: tzinfo,
) -> list[tuple[date, tuple[int, datetime, str]]]:
    raw = (item.start_at or item.due_at or "").strip()
    if not raw:
        return []
    if _is_all_day_item(item):
        start_date = _parse_civil_date(raw)
        if start_date is None:
            return []
        end_date = (
            _parse_civil_date(item.end_at)
            if (item.start_at and item.end_at)
            else None
        )
        eff_end = (
            end_date
            if (end_date is not None and end_date > start_date)
            else (start_date + timedelta(days=1))
        )
        lo = max(start_date, range_start)
        hi = min(eff_end, range_end + timedelta(days=1))
        expanded: list[tuple[date, tuple[int, datetime, str]]] = []
        cur = lo
        while cur < hi:
            sort_dt = _normalize_wall_in_zone(cur, time.min, target_tz).astimezone(
                timezone.utc
            )
            expanded.append((cur, (0, sort_dt, item.id)))
            cur += timedelta(days=1)
        return expanded

    start_dt = _parse_timed_in_zone(raw, target_tz, item.metadata)
    if start_dt is None:
        return []
    start_utc = start_dt.astimezone(timezone.utc)
    end_dt = (
        _parse_timed_in_zone(item.end_at, target_tz, item.metadata)
        if (item.start_at and item.end_at)
        else None
    )
    end_utc = end_dt.astimezone(timezone.utc) if end_dt is not None else None
    if end_utc is None or end_utc <= start_utc:
        d = start_dt.date()
        if range_start <= d <= range_end:
            return [(d, (1, start_utc, item.id))]
        return []

    assert end_dt is not None
    lo = max(start_dt.date(), range_start)
    hi = min(end_dt.date(), range_end)
    expanded = []
    cur = lo
    while cur <= hi:
        day_start_dt, day_end_dt = _day_bounds_in_zone(cur, target_tz)
        day_start_utc = day_start_dt.astimezone(timezone.utc)
        day_end_utc = day_end_dt.astimezone(timezone.utc)
        if start_utc < day_end_utc and end_utc > day_start_utc:
            expanded.append((cur, (1, max(start_utc, day_start_utc), item.id)))
        cur += timedelta(days=1)
    return expanded


def _merge_utc_intervals(
    intervals: Sequence[tuple[datetime, datetime]],
) -> list[tuple[datetime, datetime]]:
    if not intervals:
        return []
    ordered = sorted(intervals, key=lambda row: (row[0], row[1]))
    merged: list[tuple[datetime, datetime]] = []
    cur_start, cur_end = ordered[0]
    for seg_start, seg_end in ordered[1:]:
        if seg_start <= cur_end:
            if seg_end > cur_end:
                cur_end = seg_end
        else:
            merged.append((cur_start, cur_end))
            cur_start, cur_end = seg_start, seg_end
    merged.append((cur_start, cur_end))
    return merged


def _has_control_chars(value: str) -> bool:
    return any(ord(ch) < 0x20 or 0x7F <= ord(ch) <= 0x9F for ch in value)


def _is_safe_link_target(
    target_type: Any,
    target_id: Any,
    *,
    raw_url: Any = None,
) -> tuple[str, str] | None:
    if not isinstance(target_type, str) or target_type not in _SAFE_LINK_TARGETS:
        return None
    if raw_url is not None:
        url_text = str(raw_url).strip()
        if url_text:
            if _has_control_chars(url_text):
                return None
            parsed_url = urlsplit(url_text)
            if parsed_url.scheme or parsed_url.netloc or url_text.startswith("//"):
                return None
    tid = str(target_id).strip() if target_id is not None else ""
    if not tid or _has_control_chars(tid) or tid.startswith("//"):
        return None
    parsed_id = urlsplit(tid)
    if (
        parsed_id.netloc
        or "://" in tid
        or parsed_id.scheme.lower() in _UNSAFE_LINK_SCHEMES
    ):
        return None
    return target_type, tid


def _resolve_single_link_candidate(
    candidate: Any,
) -> tuple[str, dict[str, Any], str] | None:
    validated = _is_safe_link_target(
        getattr(candidate, "target_type", None),
        getattr(candidate, "target_id", None),
        raw_url=getattr(candidate, "url", None),
    )
    if validated is None:
        return None
    target_type, target_id = validated
    label = _safe_str(getattr(candidate, "label", None)).strip()
    if target_type == "scheduled_task":
        return (
            TAB_SCHEDULES,
            {SCHEDULES_NAV_CONTEXT_TASK_ID: target_id},
            label or f"Scheduled task {target_id}",
        )
    if target_type == "note":
        return (
            TAB_LIBRARY,
            {
                LIBRARY_NAV_CONTEXT_MODE: "notes",
                LIBRARY_NAV_CONTEXT_NOTE_ID: target_id,
            },
            label or f"Note {target_id}",
        )
    if target_type == "media":
        return (
            TAB_LIBRARY,
            {
                LIBRARY_NAV_CONTEXT_OPEN_SOURCE_TYPE: "media",
                LIBRARY_NAV_CONTEXT_OPEN_SOURCE_ID: target_id,
            },
            label or f"Media {target_id}",
        )
    if target_type == "conversation":
        return (
            TAB_LIBRARY,
            {LIBRARY_NAV_CONTEXT_CONVERSATION_ID: target_id},
            label or f"Conversation {target_id}",
        )
    return None


def resolve_internal_link_target(
    item: CalendarViewItemResponse,
) -> tuple[str, dict[str, Any], str] | None:
    """Resolve an item's first allowlisted internal link to ``(route, context, label)``."""
    candidates: list[Any] = []
    if item.link is not None:
        candidates.append(item.link)
    candidates.extend(item.links)
    for candidate in candidates:
        resolved = _resolve_single_link_candidate(candidate)
        if resolved is not None:
            return resolved
    return None


@dataclass(frozen=True)
class CalendarFilterStateView:
    calendar_ids: tuple[int, ...]
    show_local: bool
    show_provider: bool
    show_scheduled: bool
    show_events: bool
    show_todos: bool
    query: str


@dataclass(frozen=True)
class CalendarCapabilityNoticeView:
    operation_id: str
    source: str
    supported: bool
    reason_code: str
    user_message: str


@dataclass(frozen=True)
class CalendarCapabilitiesView:
    local_available: bool
    server_available: bool
    server_configured: bool
    supports_occurrence_exceptions: bool
    occurrence_exception_notice: str
    can_switch_source: bool
    auto_sync_on_open: bool
    notices: tuple[CalendarCapabilityNoticeView, ...]


@dataclass(frozen=True)
class CalendarSummaryRowView:
    calendar_id: int
    name: str
    description: str
    color: str
    timezone: str
    visibility: str
    item_count: int


@dataclass(frozen=True)
class CalendarAnnotationRowView:
    annotation_id: int
    body: str
    tags: tuple[str, ...]
    created_at: str
    updated_at: str


@dataclass(frozen=True)
class CalendarLinkRowView:
    link_id: int
    target_type: str
    target_id: str
    label: str
    safe_internal: bool


@dataclass(frozen=True)
class CalendarItemRowView:
    item_id: str
    calendar_id: int | None
    calendar_item_id: int | None
    title: str
    kind: str
    source_owner: str
    ownership_label: str
    start_at: str
    end_at: str
    due_at: str
    day_key: str
    time_label: str
    all_day: bool
    status: str
    location: str
    local_tags: tuple[str, ...]
    is_editable: bool
    is_recurring: bool
    occurrence_index: int | None
    read_only_reason: str
    link_count: int
    has_internal_link: bool


@dataclass(frozen=True)
class CalendarItemDetailView:
    item_id: str
    calendar_id: int | None
    calendar_item_id: int | None
    calendar_name: str
    title: str
    kind: str
    source_owner: str
    ownership_label: str
    description: str
    location: str
    start_at: str
    end_at: str
    due_at: str
    time_label: str
    timezone: str
    all_day: bool
    status: str
    local_tags: tuple[str, ...]
    is_editable: bool
    is_recurring: bool
    occurrence_index: int | None
    read_only_reason: str
    annotations: tuple[CalendarAnnotationRowView, ...]
    links: tuple[CalendarLinkRowView, ...]
    can_edit: bool
    can_delete: bool
    can_copy_local: bool
    can_annotate: bool
    can_edit_tags: bool
    can_manage_links: bool
    can_create_reminder: bool
    can_open_link: bool
    open_link_target_route: str
    open_link_label: str


@dataclass(frozen=True)
class CalendarDayBucketView:
    day: str
    in_month: bool
    is_today: bool
    is_anchor: bool
    item_ids: tuple[str, ...]
    busy_minutes: int
    free_minutes: int
    all_day_count: int
    free_slots: tuple[str, ...]


@dataclass(frozen=True)
class CalendarExternalAccountRowView:
    account_id: int
    provider: str
    display_name: str
    status: str
    server_url: str
    username: str
    revoked: bool
    updated_at: str


@dataclass(frozen=True)
class CalendarExternalDiscoveryRowView:
    account_id: int
    remote_calendar_id: str
    remote_display_name: str


@dataclass(frozen=True)
class CalendarExternalBindingRowView:
    binding_id: int
    account_id: int
    calendar_id: int
    remote_calendar_id: str
    remote_display_name: str
    sync_enabled: bool
    sync_interval_minutes: int | None
    last_sync_at: str
    last_error: str


@dataclass(frozen=True)
class CalendarSyncEventRowView:
    event_id: int
    binding_id: int | None
    account_id: int | None
    event_type: str
    status: str
    items_seen: int
    items_upserted: int
    items_tombstoned: int
    error_message: str
    timestamp: str


@dataclass(frozen=True)
class CalendarSyncOverviewView:
    accounts: tuple[CalendarExternalAccountRowView, ...]
    bindings: tuple[CalendarExternalBindingRowView, ...]
    sync_events: tuple[CalendarSyncEventRowView, ...]
    discovered_calendars: tuple[CalendarExternalDiscoveryRowView, ...]
    selected_account_id: int | None
    selected_binding_id: int | None


@dataclass(frozen=True)
class CalendarNavigationTargetView:
    target_route: str
    screen_context: dict[str, Any]


@dataclass(frozen=True)
class CalendarViewSnapshot:
    revision: int
    source_mode: str
    view_mode: str
    anchor_date: str
    window_start: str
    window_end: str
    timezone: str
    header_line: str
    status_line: str
    route_disabled: bool
    partial: bool
    error_message: str
    warnings: tuple[str, ...]
    filters: CalendarFilterStateView
    capabilities: CalendarCapabilitiesView
    calendars: tuple[CalendarSummaryRowView, ...]
    items: tuple[CalendarItemRowView, ...]
    selected_item_id: str
    selected_item: CalendarItemDetailView | None
    day_buckets: tuple[CalendarDayBucketView, ...]
    sync: CalendarSyncOverviewView
    total_items_in_window: int
    visible_item_count: int
    truncated: bool


@dataclass(frozen=True)
class CalendarCommandResult:
    action: str
    status: Literal["ok", "declined", "error"]
    accepted: bool
    revision: int
    message: str
    severity: Literal["information", "warning", "error"]
    snapshot: CalendarViewSnapshot
    navigation: CalendarNavigationTargetView | None = None


@dataclass(frozen=True)
class CalendarChangeNotification:
    revision: int
    view_mode: str
    source_mode: str
    visible_item_count: int


class CalendarWorkbenchService:
    """App-free, Textual-free workbench service over ``CalendarScopeService``."""

    def __init__(
        self,
        scope_service: Any,
        *,
        initial_date: date | None = None,
        timezone_name: str | None = None,
        source_mode: str | None = None,
        server_configured: bool | Callable[[], bool] | None = None,
        auto_sync_getter: Callable[[], bool] | None = None,
        auto_sync_setter: Callable[[bool], bool] | None = None,
        today_provider: Callable[[], date] | None = None,
        owns_service: bool = False,
    ) -> None:
        self._scope = scope_service
        self._owns_service = bool(owns_service)
        self._timezone: str = self._normalize_timezone(timezone_name)
        self._today_provider = today_provider
        self._anchor_date: date = initial_date or self._current_today()
        self._view_mode: CalendarViewMode = "agenda"
        self._source_mode: str = self._initial_source_mode(source_mode)
        self._server_configured = server_configured
        self._auto_sync_getter = auto_sync_getter
        self._auto_sync_setter = auto_sync_setter

        self._selected_calendar_ids: tuple[int, ...] = ()
        self._show_local: bool = True
        self._show_provider: bool = True
        self._show_scheduled: bool = True
        self._show_events: bool = True
        self._show_todos: bool = True
        self._query: str = ""

        self._selected_item_id: str = ""
        self._pending_reselect_item_id: str | None = None
        self._pending_reselect_calendar_item_id: int | None = None
        self._selected_account_id: int | None = None
        self._selected_binding_id: int | None = None
        self._discovered_by_account: dict[
            int, tuple[CalendarExternalDiscoveryRowView, ...]
        ] = {}

        self._mutation_lock = asyncio.Lock()
        self._revision: int = 0
        self._last_snapshot: CalendarViewSnapshot | None = None
        self._listeners: list[Callable[[CalendarChangeNotification], None]] = []
        self._closed: bool = False

    @staticmethod
    def _normalize_timezone(tz_name: str | None) -> str:
        if tz_name:
            try:
                ZoneInfo(tz_name.strip())
                return tz_name.strip()
            except (ZoneInfoNotFoundError, ValueError):
                pass
        return _default_timezone_name()

    def _current_today(self) -> date:
        if self._today_provider is not None:
            return self._today_provider()
        return datetime.now(_resolve_tz(self._timezone)).date()

    def _initial_source_mode(self, override: str | None) -> str:
        if override in CALENDAR_SOURCE_MODES:
            return override
        provider = getattr(self._scope, "active_source_provider", None)
        if callable(provider):
            try:
                raw = provider()
                if hasattr(raw, "active_source"):
                    raw = raw.active_source
                normalized = str(raw or "").strip().lower()
                if normalized in CALENDAR_SOURCE_MODES:
                    return normalized
            except Exception:  # noqa: BLE001
                pass
        return "local"

    def _is_local_available(self) -> bool:
        return getattr(self._scope, "local_service", None) is not None

    def _is_server_available(self) -> bool:
        return getattr(self._scope, "server_service", None) is not None

    def _is_server_configured(self) -> bool:
        if callable(self._server_configured):
            try:
                return bool(self._server_configured())
            except Exception:  # noqa: BLE001
                return False
        if isinstance(self._server_configured, bool):
            return self._server_configured
        server_svc = getattr(self._scope, "server_service", None)
        if server_svc is None:
            return False
        if getattr(server_svc, "client", None) is not None:
            return True
        if getattr(server_svc, "client_provider", None) is not None:
            return True
        return False

    def _has_active_backend(self, mode: str) -> bool:
        if mode == "local":
            return self._is_local_available()
        return self._is_server_available() and self._is_server_configured()

    def _read_auto_sync_on_open(self) -> bool:
        if self._auto_sync_getter is not None:
            try:
                return bool(self._auto_sync_getter())
            except Exception:  # noqa: BLE001
                return False
        try:
            from tldw_chatbook.Calendar_Interop.calendar_config import (
                get_auto_sync_caldav_on_open,
            )

            return bool(get_auto_sync_caldav_on_open())
        except Exception:  # noqa: BLE001
            return False

    def _write_auto_sync_on_open(self, enabled: bool) -> bool:
        if self._auto_sync_setter is not None:
            return bool(self._auto_sync_setter(bool(enabled)))
        try:
            from tldw_chatbook.Calendar_Interop.calendar_config import (
                set_auto_sync_caldav_on_open,
            )

            return bool(set_auto_sync_caldav_on_open(bool(enabled)))
        except Exception:  # noqa: BLE001
            return False

    @property
    def revision(self) -> int:
        return self._revision

    def subscribe(
        self, listener: Callable[[CalendarChangeNotification], None]
    ) -> Callable[[], None]:
        """Register an exception-isolated change listener and return an unsubscribe thunk."""
        if self._closed:
            return lambda: None
        self._listeners.append(listener)

        def _unsubscribe() -> None:
            try:
                self._listeners.remove(listener)
            except ValueError:
                pass

        return _unsubscribe

    def _notify_listeners(self, snapshot: CalendarViewSnapshot) -> None:
        note = CalendarChangeNotification(
            revision=snapshot.revision,
            view_mode=snapshot.view_mode,
            source_mode=snapshot.source_mode,
            visible_item_count=snapshot.visible_item_count,
        )
        for listener in list(self._listeners):
            try:
                listener(note)
            except Exception:  # noqa: BLE001
                continue

    async def aclose(self) -> None:
        """Idempotently close any owned backing service."""
        async with self._mutation_lock:
            if self._closed:
                return
            self._closed = True
            self._listeners.clear()
            if self._owns_service:
                local_svc = getattr(self._scope, "local_service", None)
                close_fn = getattr(local_svc, "close", None)
                if callable(close_fn):
                    try:
                        await _maybe_await(close_fn())
                    except Exception:  # noqa: BLE001
                        pass

    def _reset_source_scoped_state(self) -> None:
        self._selected_calendar_ids = ()
        self._selected_item_id = ""
        self._pending_reselect_item_id = None
        self._pending_reselect_calendar_item_id = None
        self._selected_account_id = None
        self._selected_binding_id = None
        self._discovered_by_account.clear()

    def _build_capabilities(self, mode: str) -> CalendarCapabilitiesView:
        local_available = self._is_local_available()
        server_available = self._is_server_available()
        server_configured = self._is_server_configured()
        can_switch = (
            (server_available and server_configured)
            if mode == "local"
            else local_available
        )

        supports_occ = False
        occ_notice = ""
        if self._scope is not None:
            sup_fn = getattr(self._scope, "supports_occurrence_exceptions", None)
            if callable(sup_fn):
                try:
                    supports_occ = bool(sup_fn(mode=mode))
                except Exception:  # noqa: BLE001
                    supports_occ = False
            cap_fn = getattr(self._scope, "occurrence_exception_capability", None)
            if callable(cap_fn):
                try:
                    info = cap_fn(mode=mode)
                    if isinstance(info, Mapping) and info.get("user_message"):
                        occ_notice = _safe_str(info.get("user_message"))
                except Exception:  # noqa: BLE001
                    pass

        notices: list[CalendarCapabilityNoticeView] = []
        get_caps = getattr(self._scope, "get_capabilities", None)
        if callable(get_caps):
            try:
                raw_caps = get_caps(mode=mode) or ()
                for entry in raw_caps[:_MAX_CAPABILITY_NOTICES]:
                    if not isinstance(entry, Mapping):
                        continue
                    notices.append(
                        CalendarCapabilityNoticeView(
                            operation_id=_safe_str(entry.get("operation_id")),
                            source=_safe_str(entry.get("source"), mode),
                            supported=bool(entry.get("supported", False)),
                            reason_code=_safe_str(entry.get("reason_code")),
                            user_message=_sanitize_error_message(
                                _safe_str(entry.get("user_message")),
                                "Capability notice",
                            ),
                        )
                    )
            except Exception:  # noqa: BLE001
                pass

        return CalendarCapabilitiesView(
            local_available=local_available,
            server_available=server_available,
            server_configured=server_configured,
            supports_occurrence_exceptions=supports_occ,
            occurrence_exception_notice=occ_notice,
            can_switch_source=can_switch,
            auto_sync_on_open=self._read_auto_sync_on_open(),
            notices=tuple(notices),
        )

    def _current_filters(self) -> CalendarFilterStateView:
        return CalendarFilterStateView(
            calendar_ids=self._selected_calendar_ids,
            show_local=self._show_local,
            show_provider=self._show_provider,
            show_scheduled=self._show_scheduled,
            show_events=self._show_events,
            show_todos=self._show_todos,
            query=self._query,
        )

    def _filter_items(
        self, items: Sequence[CalendarViewItemResponse]
    ) -> list[CalendarViewItemResponse]:
        allowed = (
            frozenset(self._selected_calendar_ids)
            if self._selected_calendar_ids
            else None
        )
        needle = self._query.strip().casefold()
        out: list[CalendarViewItemResponse] = []
        for item in items:
            if allowed is not None:
                if item.calendar_id is not None:
                    if item.calendar_id not in allowed:
                        continue
                elif item.source_owner != "linked_projection":
                    continue
            if item.source_owner == "tldw" and not self._show_local:
                continue
            if item.source_owner == "provider" and not self._show_provider:
                continue
            if item.source_owner == "linked_projection" and not self._show_scheduled:
                continue
            if item.kind == "event" and not self._show_events:
                continue
            if item.kind == "todo" and not self._show_todos:
                continue
            if needle:
                haystack: list[str] = [item.title]
                if item.description:
                    haystack.append(item.description)
                if item.location:
                    haystack.append(item.location)
                haystack.extend(item.local_tags)
                if not any(needle in value.casefold() for value in haystack if value):
                    continue
            out.append(item)
        return out

    def _compute_day_buckets(
        self,
        view_mode: CalendarViewMode,
        visible_items: Sequence[CalendarViewItemResponse],
        tz_name: str,
    ) -> tuple[CalendarDayBucketView, ...]:
        if view_mode == "sync":
            return ()
        target_tz = _resolve_tz(tz_name)
        today = self._current_today()
        anchor = self._anchor_date
        week_start = _week_start_for(anchor)

        if view_mode == "agenda":
            grouped: dict[date, list[tuple[tuple[int, datetime, str], str]]] = {}
            for item in visible_items:
                day = _item_primary_day(item, target_tz)
                if day is None:
                    continue
                if _is_all_day_item(item):
                    sort_dt = _normalize_wall_in_zone(
                        day, time.min, target_tz
                    ).astimezone(timezone.utc)
                    sort_key = (0, sort_dt, item.id)
                else:
                    raw = item.start_at or item.due_at or ""
                    dt = _parse_timed_in_zone(raw, target_tz, item.metadata)
                    sort_dt = (
                        dt.astimezone(timezone.utc)
                        if dt is not None
                        else _normalize_wall_in_zone(
                            day, time.min, target_tz
                        ).astimezone(timezone.utc)
                    )
                    sort_key = (1, sort_dt, item.id)
                grouped.setdefault(day, []).append((sort_key, item.id))
            buckets: list[CalendarDayBucketView] = []
            for day in sorted(grouped):
                ordered_ids = tuple(
                    item_id
                    for _, item_id in sorted(grouped[day], key=lambda pair: pair[0])
                )
                buckets.append(
                    CalendarDayBucketView(
                        day=day.isoformat(),
                        in_month=(day.year == anchor.year and day.month == anchor.month),
                        is_today=(day == today),
                        is_anchor=(day == anchor),
                        item_ids=ordered_ids,
                        busy_minutes=0,
                        free_minutes=0,
                        all_day_count=0,
                        free_slots=(),
                    )
                )
            return tuple(buckets)

        if view_mode == "week":
            range_start = week_start
            range_end = week_start + timedelta(days=6)
        elif view_mode == "month":
            range_start, range_end = _month_grid_bounds(anchor)
        elif view_mode == "day":
            range_start = anchor
            range_end = anchor
        else:  # free_busy
            range_start = week_start
            range_end = week_start + timedelta(days=6)

        by_day: dict[date, list[tuple[tuple[int, datetime, str], str]]] = {}
        busy_by_day: dict[date, list[tuple[datetime, datetime]]] = {}
        all_day_counts: dict[date, int] = {}

        for item in visible_items:
            covered = _expand_item_days_in_range(
                item, range_start, range_end, target_tz
            )
            if not covered:
                continue
            for covered_day, sort_key in covered:
                by_day.setdefault(covered_day, []).append((sort_key, item.id))

            if _is_cancelled_item(item):
                continue
            if item.kind == "todo" and not item.start_at and not item.end_at:
                continue
            if _is_all_day_item(item):
                for covered_day, _ in covered:
                    all_day_counts[covered_day] = all_day_counts.get(covered_day, 0) + 1
                continue
            if not item.start_at:
                continue
            raw_start_dt = _parse_timed_in_zone(item.start_at, target_tz, item.metadata)
            if raw_start_dt is None:
                continue
            raw_start_utc = raw_start_dt.astimezone(timezone.utc)
            raw_end_dt = (
                _parse_timed_in_zone(item.end_at, target_tz, item.metadata)
                if item.end_at
                else None
            )
            raw_end_utc = (
                raw_end_dt.astimezone(timezone.utc) if raw_end_dt is not None else None
            )
            if raw_end_utc is None or raw_end_utc <= raw_start_utc:
                raw_end_utc = raw_start_utc + timedelta(
                    minutes=_DEFAULT_TIMED_DURATION_MINUTES
                )
            for covered_day, _ in covered:
                d_start, d_end = _day_bounds_in_zone(covered_day, target_tz)
                clamped_start = max(raw_start_utc, d_start.astimezone(timezone.utc))
                clamped_end = min(raw_end_utc, d_end.astimezone(timezone.utc))
                if clamped_end > clamped_start:
                    busy_by_day.setdefault(covered_day, []).append(
                        (clamped_start, clamped_end)
                    )

        total_days = (range_end - range_start).days + 1
        out_buckets: list[CalendarDayBucketView] = []
        min_gap = _DAY_FREE_GAP_MIN_MINUTES if view_mode == "day" else 1
        for offset in range(total_days):
            current_day = range_start + timedelta(days=offset)
            day_entries = sorted(
                by_day.get(current_day, ()), key=lambda pair: pair[0]
            )
            item_ids = tuple(item_id for _, item_id in day_entries)
            merged_busy = _merge_utc_intervals(busy_by_day.get(current_day, ()))
            busy_minutes = sum(
                int((seg_end - seg_start).total_seconds() // 60)
                for seg_start, seg_end in merged_busy
            )
            work_start_dt, work_end_dt = _work_window_bounds_in_zone(
                current_day, target_tz
            )
            work_start_utc = work_start_dt.astimezone(timezone.utc)
            work_end_utc = work_end_dt.astimezone(timezone.utc)
            _, day_end_dt = _day_bounds_in_zone(current_day, target_tz)
            day_end_utc = day_end_dt.astimezone(timezone.utc)

            free_minutes = 0
            free_slots: list[str] = []
            if work_end_utc > work_start_utc:
                cursor_utc = work_start_utc
                for seg_start, seg_end in merged_busy:
                    clip_start = max(seg_start, work_start_utc)
                    clip_end = min(seg_end, work_end_utc)
                    if clip_end <= clip_start:
                        continue
                    if clip_start > cursor_utc:
                        gap = int((clip_start - cursor_utc).total_seconds() // 60)
                        if gap >= min_gap:
                            free_minutes += gap
                            s_lbl = cursor_utc.astimezone(target_tz).strftime("%H:%M")
                            e_lbl = (
                                "24:00"
                                if clip_start == day_end_utc
                                else clip_start.astimezone(target_tz).strftime("%H:%M")
                            )
                            free_slots.append(f"{s_lbl}-{e_lbl} ({gap}m)")
                    if clip_end > cursor_utc:
                        cursor_utc = clip_end
                if work_end_utc > cursor_utc:
                    gap = int((work_end_utc - cursor_utc).total_seconds() // 60)
                    if gap >= min_gap:
                        free_minutes += gap
                        s_lbl = cursor_utc.astimezone(target_tz).strftime("%H:%M")
                        e_lbl = (
                            "24:00"
                            if work_end_utc == day_end_utc
                            else work_end_utc.astimezone(target_tz).strftime("%H:%M")
                        )
                        free_slots.append(f"{s_lbl}-{e_lbl} ({gap}m)")

            out_buckets.append(
                CalendarDayBucketView(
                    day=current_day.isoformat(),
                    in_month=(
                        current_day.year == anchor.year
                        and current_day.month == anchor.month
                    ),
                    is_today=(current_day == today),
                    is_anchor=(current_day == anchor),
                    item_ids=item_ids,
                    busy_minutes=busy_minutes,
                    free_minutes=free_minutes,
                    all_day_count=all_day_counts.get(current_day, 0),
                    free_slots=tuple(free_slots),
                )
            )
        return tuple(out_buckets)

    def _window_for_view(
        self, view_mode: CalendarViewMode, tz_name: str
    ) -> tuple[datetime, datetime, str, str]:
        tz_obj = _resolve_tz(tz_name)
        week_start = _week_start_for(self._anchor_date)
        if view_mode == "week":
            start_dt = _local_midnight(week_start, tz_obj)
            end_dt = _local_midnight(week_start + timedelta(days=7), tz_obj)
            return (
                start_dt,
                end_dt,
                week_start.isoformat(),
                (week_start + timedelta(days=6)).isoformat(),
            )
        if view_mode == "month":
            grid_start, grid_end = _month_grid_bounds(self._anchor_date)
            start_dt = _local_midnight(grid_start, tz_obj)
            end_dt = _local_midnight(grid_end + timedelta(days=1), tz_obj)
            return start_dt, end_dt, grid_start.isoformat(), grid_end.isoformat()
        if view_mode == "day":
            start_dt = _local_midnight(self._anchor_date, tz_obj)
            end_dt = _local_midnight(self._anchor_date + timedelta(days=1), tz_obj)
            return (
                start_dt,
                end_dt,
                self._anchor_date.isoformat(),
                self._anchor_date.isoformat(),
            )
        if view_mode == "free_busy":
            start_dt = _local_midnight(week_start, tz_obj)
            end_dt = _local_midnight(week_start + timedelta(days=7), tz_obj)
            return (
                start_dt,
                end_dt,
                week_start.isoformat(),
                (week_start + timedelta(days=6)).isoformat(),
            )
        # agenda or sync
        start_dt = _local_midnight(week_start, tz_obj)
        end_dt = _local_midnight(
            week_start + timedelta(days=_AGENDA_WINDOW_DAYS), tz_obj
        )
        return (
            start_dt,
            end_dt,
            week_start.isoformat(),
            (week_start + timedelta(days=_AGENDA_WINDOW_DAYS - 1)).isoformat(),
        )

    def _build_header_line(
        self,
        *,
        mode: str,
        view_mode: CalendarViewMode,
        win_start_label: str,
        win_end_label: str,
        visible_count: int,
        sync_overview: CalendarSyncOverviewView,
    ) -> str:
        mode_tag = "Local" if mode == "local" else "Server"
        view_label = view_mode.replace("_", "-").title()
        if view_mode == "sync":
            return (
                f"Calendar · {mode_tag} · Sync · "
                f"{len(sync_overview.accounts)} account(s), "
                f"{len(sync_overview.bindings)} binding(s)"
            )
        if win_start_label == win_end_label:
            span = win_start_label
        else:
            span = f"{win_start_label}..{win_end_label}"
        return f"Calendar · {mode_tag} · {view_label} · {span} ({visible_count} items)"

    async def _load_snapshot_locked(self, *, bump_revision: bool) -> CalendarViewSnapshot:
        mode = self._source_mode
        view_mode = self._view_mode
        tz_name = self._timezone
        start_dt, end_dt, win_start_label, win_end_label = self._window_for_view(
            view_mode, tz_name
        )
        capabilities = self._build_capabilities(mode)
        filters = self._current_filters()
        empty_sync = CalendarSyncOverviewView(
            accounts=(),
            bindings=(),
            sync_events=(),
            discovered_calendars=(),
            selected_account_id=None,
            selected_binding_id=None,
        )

        if self._scope is None or not self._has_active_backend(mode):
            err = (
                "Calendar service is unavailable."
                if self._scope is None
                else f"{mode.title()} Calendar backend is unavailable."
            )
            if bump_revision or self._revision == 0:
                self._revision += 1
            snap = CalendarViewSnapshot(
                revision=self._revision,
                source_mode=mode,
                view_mode=view_mode,
                anchor_date=self._anchor_date.isoformat(),
                window_start=win_start_label,
                window_end=win_end_label,
                timezone=tz_name,
                header_line=self._build_header_line(
                    mode=mode,
                    view_mode=view_mode,
                    win_start_label=win_start_label,
                    win_end_label=win_end_label,
                    visible_count=0,
                    sync_overview=empty_sync,
                ),
                status_line=err,
                route_disabled=False,
                partial=False,
                error_message=err,
                warnings=(),
                filters=filters,
                capabilities=capabilities,
                calendars=(),
                items=(),
                selected_item_id="",
                selected_item=None,
                day_buckets=(),
                sync=empty_sync,
                total_items_in_window=0,
                visible_item_count=0,
                truncated=False,
            )
            self._last_snapshot = snap
            return snap

        route_disabled = False
        partial = False
        error_message = ""
        warnings: list[str] = []
        raw_calendars: list[Any] = []
        raw_items: list[CalendarViewItemResponse] = []
        sync_overview = empty_sync

        try:
            cal_resp = await _maybe_await(self._scope.list_calendars(mode=mode))
            raw_calendars = list(getattr(cal_resp, "items", ()) or ())
            if view_mode == "sync":
                sync_overview = await self._load_sync_overview_locked(mode)
            else:
                if view_mode == "week":
                    week_start = _week_start_for(self._anchor_date)
                    view_resp = await _maybe_await(
                        self._scope.get_week(
                            week_start.isoformat(),
                            timezone=tz_name,
                            include_scheduled_tasks=True,
                            mode=mode,
                        )
                    )
                else:
                    view_resp = await _maybe_await(
                        self._scope.get_agenda(
                            start_dt.isoformat(),
                            end_dt.isoformat(),
                            include_scheduled_tasks=True,
                            mode=mode,
                        )
                    )
                raw_items = list(getattr(view_resp, "items", ()) or ())
                partial = bool(getattr(view_resp, "partial", False))
                warnings = [
                    _sanitize_error_message(str(w), "Calendar warning")
                    for w in (getattr(view_resp, "warnings", ()) or ())[:_MAX_WARNINGS]
                    if str(w).strip()
                ]
        except CalendarRouteDisabledError:
            route_disabled = mode == "server"
            error_message = (
                _ROUTE_DISABLED_RECOVERY_MESSAGE
                if mode == "server"
                else "Calendar route disabled."
            )
        except (PolicyDeniedError, CalendarError) as exc:
            error_message = _sanitize_error_message(exc, "Calendar request failed.")
        except Exception as exc:  # noqa: BLE001
            error_message = _sanitize_error_message(exc, "Calendar refresh failed.")

        cal_name_by_id: dict[int, str] = {}
        cal_item_counts: dict[int, int] = {}
        for item in raw_items:
            if item.calendar_id is not None:
                cal_item_counts[item.calendar_id] = (
                    cal_item_counts.get(item.calendar_id, 0) + 1
                )

        calendar_rows: list[CalendarSummaryRowView] = []
        for cal in raw_calendars[:_MAX_CALENDARS]:
            cid = int(cal.id)
            cname = _safe_str(cal.name, f"Calendar #{cid}")
            cal_name_by_id[cid] = cname
            calendar_rows.append(
                CalendarSummaryRowView(
                    calendar_id=cid,
                    name=cname,
                    description=_safe_str(cal.description),
                    color=_safe_str(cal.color),
                    timezone=_safe_str(cal.timezone, "UTC"),
                    visibility=_safe_str(cal.visibility, "private"),
                    item_count=cal_item_counts.get(cid, 0),
                )
            )

        filtered_items = self._filter_items(raw_items)
        total_visible = len(filtered_items)
        truncated = total_visible > _MAX_ITEMS
        capped_items = filtered_items[:_MAX_ITEMS]

        target_tz = _resolve_tz(tz_name)
        item_rows: list[CalendarItemRowView] = []
        raw_by_id: dict[str, CalendarViewItemResponse] = {}
        for item in capped_items:
            raw_by_id[item.id] = item
            primary_day = _item_primary_day(item, target_tz)
            link_target = resolve_internal_link_target(item)
            link_count = len(item.links) + (1 if item.link is not None and not item.links else 0)
            item_rows.append(
                CalendarItemRowView(
                    item_id=item.id,
                    calendar_id=item.calendar_id,
                    calendar_item_id=item.calendar_item_id,
                    title=_safe_str(item.title, "(untitled)"),
                    kind=_safe_str(item.kind, "event"),
                    source_owner=_safe_str(item.source_owner, "tldw"),
                    ownership_label=_ownership_label(
                        item.source_owner, item.read_only_reason
                    ),
                    start_at=_safe_str(item.start_at),
                    end_at=_safe_str(item.end_at),
                    due_at=_safe_str(item.due_at),
                    day_key=primary_day.isoformat() if primary_day is not None else "",
                    time_label=_format_item_time_label(item, tz_name),
                    all_day=bool(item.all_day),
                    status=_safe_str(item.status, "confirmed"),
                    location=_safe_str(item.location),
                    local_tags=tuple(str(t) for t in item.local_tags[:_MAX_TAGS]),
                    is_editable=_is_item_editable(item),
                    is_recurring=(
                        item.recurrence_id is not None
                        or item.occurrence_index is not None
                    ),
                    occurrence_index=item.occurrence_index,
                    read_only_reason=_safe_str(item.read_only_reason),
                    link_count=link_count,
                    has_internal_link=link_target is not None,
                )
            )

        selected_id = self._reconcile_selected_item(capped_items)
        selected_detail: CalendarItemDetailView | None = None
        if selected_id and selected_id in raw_by_id:
            selected_detail = await self._build_item_detail_locked(
                raw_by_id[selected_id],
                cal_name_by_id=cal_name_by_id,
                mode=mode,
                tz_name=tz_name,
            )

        day_buckets = self._compute_day_buckets(view_mode, capped_items, tz_name)

        if error_message:
            status_line = error_message
        elif partial and warnings:
            status_line = f"Partial view: {warnings[0]}"
        elif view_mode == "sync":
            status_line = (
                f"{len(sync_overview.accounts)} account(s) · "
                f"{len(sync_overview.bindings)} binding(s) · "
                f"{len(sync_overview.sync_events)} recent event(s)"
            )
        elif total_visible == 0:
            status_line = "No calendar items in this window."
        elif truncated:
            status_line = f"Showing {len(item_rows)} of {total_visible} items."
        else:
            status_line = f"{total_visible} item(s) in window · {tz_name}"

        if bump_revision or self._revision == 0:
            self._revision += 1

        snapshot = CalendarViewSnapshot(
            revision=self._revision,
            source_mode=mode,
            view_mode=view_mode,
            anchor_date=self._anchor_date.isoformat(),
            window_start=win_start_label,
            window_end=win_end_label,
            timezone=tz_name,
            header_line=self._build_header_line(
                mode=mode,
                view_mode=view_mode,
                win_start_label=win_start_label,
                win_end_label=win_end_label,
                visible_count=len(item_rows),
                sync_overview=sync_overview,
            ),
            status_line=status_line,
            route_disabled=route_disabled,
            partial=partial,
            error_message=error_message,
            warnings=tuple(warnings),
            filters=filters,
            capabilities=capabilities,
            calendars=tuple(calendar_rows),
            items=tuple(item_rows),
            selected_item_id=selected_id,
            selected_item=selected_detail,
            day_buckets=day_buckets,
            sync=sync_overview,
            total_items_in_window=len(raw_items),
            visible_item_count=len(item_rows),
            truncated=truncated,
        )
        self._last_snapshot = snapshot
        return snapshot

    def _reconcile_selected_item(
        self, visible_items: Sequence[CalendarViewItemResponse]
    ) -> str:
        pending_id = self._pending_reselect_item_id
        pending_cal_id = self._pending_reselect_calendar_item_id
        self._pending_reselect_item_id = None
        self._pending_reselect_calendar_item_id = None

        if pending_id:
            for item in visible_items:
                if item.id == pending_id:
                    self._selected_item_id = item.id
                    return item.id
        if pending_cal_id is not None:
            if self._selected_item_id:
                for item in visible_items:
                    if (
                        item.id == self._selected_item_id
                        and item.calendar_item_id == pending_cal_id
                    ):
                        return item.id
            for item in visible_items:
                if item.calendar_item_id == pending_cal_id:
                    self._selected_item_id = item.id
                    return item.id
        if self._selected_item_id:
            for item in visible_items:
                if item.id == self._selected_item_id:
                    return item.id
        if visible_items:
            self._selected_item_id = visible_items[0].id
            return self._selected_item_id
        self._selected_item_id = ""
        return ""

    async def _build_item_detail_locked(
        self,
        item: CalendarViewItemResponse,
        *,
        cal_name_by_id: Mapping[int, str],
        mode: str,
        tz_name: str,
    ) -> CalendarItemDetailView:
        annotations: list[CalendarAnnotationRowView] = []
        if item.calendar_item_id is not None:
            try:
                ann_resp = await _maybe_await(
                    self._scope.list_annotations(item.calendar_item_id, mode=mode)
                )
                for ann in (getattr(ann_resp, "items", ()) or ())[:_MAX_ANNOTATIONS]:
                    annotations.append(
                        CalendarAnnotationRowView(
                            annotation_id=int(ann.id),
                            body=_safe_str(ann.body),
                            tags=tuple(str(t) for t in (ann.tags or ())[:_MAX_TAGS]),
                            created_at=_safe_str(ann.created_at),
                            updated_at=_safe_str(ann.updated_at),
                        )
                    )
            except Exception:  # noqa: BLE001
                annotations = []

        links: list[CalendarLinkRowView] = []
        seen_link_keys: set[tuple[str, str]] = set()
        if item.link is not None:
            t_type = _safe_str(item.link.target_type)
            t_id = _safe_str(item.link.target_id)
            seen_link_keys.add((t_type, t_id))
            links.append(
                CalendarLinkRowView(
                    link_id=0,
                    target_type=t_type,
                    target_id=t_id,
                    label=_safe_str(item.link.label),
                    safe_internal=_resolve_single_link_candidate(item.link) is not None,
                )
            )
        for lnk in item.links:
            if len(links) >= _MAX_LINKS:
                break
            t_type = _safe_str(lnk.target_type)
            t_id = _safe_str(lnk.target_id)
            if (t_type, t_id) in seen_link_keys:
                continue
            seen_link_keys.add((t_type, t_id))
            links.append(
                CalendarLinkRowView(
                    link_id=int(lnk.id),
                    target_type=t_type,
                    target_id=t_id,
                    label=_safe_str(lnk.label),
                    safe_internal=_resolve_single_link_candidate(lnk) is not None,
                )
            )

        open_target = resolve_internal_link_target(item)
        editable = _is_item_editable(item)
        has_cal_item_id = item.calendar_item_id is not None
        cal_name = (
            cal_name_by_id.get(item.calendar_id, f"Calendar #{item.calendar_id}")
            if item.calendar_id is not None
            else (
                "Scheduled Tasks"
                if item.source_owner == "linked_projection"
                else ""
            )
        )
        meta_tz = (
            _safe_str(item.metadata.get("timezone"))
            if isinstance(item.metadata, Mapping)
            else ""
        )
        return CalendarItemDetailView(
            item_id=item.id,
            calendar_id=item.calendar_id,
            calendar_item_id=item.calendar_item_id,
            calendar_name=cal_name,
            title=_safe_str(item.title, "(untitled)"),
            kind=_safe_str(item.kind, "event"),
            source_owner=_safe_str(item.source_owner, "tldw"),
            ownership_label=_ownership_label(
                item.source_owner, item.read_only_reason
            ),
            description=_safe_str(item.description),
            location=_safe_str(item.location),
            start_at=_safe_str(item.start_at),
            end_at=_safe_str(item.end_at),
            due_at=_safe_str(item.due_at),
            time_label=_format_item_time_label(item, tz_name),
            timezone=meta_tz or tz_name,
            all_day=bool(item.all_day),
            status=_safe_str(item.status, "confirmed"),
            local_tags=tuple(str(t) for t in item.local_tags[:_MAX_TAGS]),
            is_editable=editable,
            is_recurring=(
                item.recurrence_id is not None or item.occurrence_index is not None
            ),
            occurrence_index=item.occurrence_index,
            read_only_reason=_safe_str(item.read_only_reason),
            annotations=tuple(annotations),
            links=tuple(links),
            can_edit=editable and has_cal_item_id,
            can_delete=editable and has_cal_item_id,
            can_copy_local=has_cal_item_id,
            can_annotate=has_cal_item_id,
            can_edit_tags=has_cal_item_id,
            can_manage_links=has_cal_item_id,
            can_create_reminder=has_cal_item_id,
            can_open_link=open_target is not None,
            open_link_target_route=open_target[0] if open_target is not None else "",
            open_link_label=open_target[2] if open_target is not None else "",
        )

    async def _load_sync_overview_locked(self, mode: str) -> CalendarSyncOverviewView:
        acct_resp = await _maybe_await(
            self._scope.list_external_calendar_accounts(mode=mode)
        )
        raw_accounts = list(getattr(acct_resp, "items", ()) or ())[:_MAX_SYNC_ACCOUNTS]
        accounts: list[CalendarExternalAccountRowView] = []
        valid_account_ids: set[int] = set()
        for acct in raw_accounts:
            aid = int(acct.id)
            valid_account_ids.add(aid)
            meta = (
                acct.account_metadata
                if isinstance(acct.account_metadata, Mapping)
                else {}
            )
            accounts.append(
                CalendarExternalAccountRowView(
                    account_id=aid,
                    provider=_safe_str(acct.provider, "caldav"),
                    display_name=_safe_str(acct.display_name, f"Account #{aid}"),
                    status=_safe_str(acct.status, "active"),
                    server_url=_safe_str(meta.get("server_url")),
                    username=_safe_str(meta.get("username")),
                    revoked=acct.revoked_at is not None,
                    updated_at=_safe_str(acct.updated_at),
                )
            )

        for stale_aid in list(self._discovered_by_account):
            if stale_aid not in valid_account_ids:
                self._discovered_by_account.pop(stale_aid, None)

        bindings: list[CalendarExternalBindingRowView] = []
        seen_binding_ids: set[int] = set()
        for acct in accounts:
            if len(bindings) >= _MAX_SYNC_BINDINGS:
                break
            bind_resp = await _maybe_await(
                self._scope.list_external_calendar_bindings(acct.account_id, mode=mode)
            )
            for b in getattr(bind_resp, "items", ()) or ():
                bid = int(b.id)
                if bid in seen_binding_ids:
                    continue
                seen_binding_ids.add(bid)
                bindings.append(
                    CalendarExternalBindingRowView(
                        binding_id=bid,
                        account_id=int(b.account_id),
                        calendar_id=int(b.calendar_id),
                        remote_calendar_id=_safe_str(b.remote_calendar_id),
                        remote_display_name=_safe_str(b.remote_display_name),
                        sync_enabled=bool(b.sync_enabled),
                        sync_interval_minutes=b.sync_interval_minutes,
                        last_sync_at=_safe_str(b.last_sync_at),
                        last_error=_sanitize_error_message(
                            _safe_str(b.last_error), ""
                        )
                        if b.last_error
                        else "",
                    )
                )
                if len(bindings) >= _MAX_SYNC_BINDINGS:
                    break

        raw_events: list[Any] = []
        seen_event_ids: set[int] = set()
        for b in bindings:
            ev_resp = await _maybe_await(
                self._scope.list_external_calendar_binding_sync_events(
                    b.binding_id, limit=10, mode=mode
                )
            )
            for ev in getattr(ev_resp, "items", ()) or ():
                eid = int(ev.id)
                if eid in seen_event_ids:
                    continue
                seen_event_ids.add(eid)
                raw_events.append(ev)

        raw_events.sort(
            key=lambda ev: (
                ev.finished_at or ev.started_at or ev.created_at or "",
                int(ev.id),
            ),
            reverse=True,
        )
        sync_events = tuple(
            CalendarSyncEventRowView(
                event_id=int(ev.id),
                binding_id=int(ev.binding_id) if ev.binding_id is not None else None,
                account_id=int(ev.account_id) if ev.account_id is not None else None,
                event_type=_safe_str(ev.event_type),
                status=_safe_str(ev.status),
                items_seen=int(ev.items_seen or 0),
                items_upserted=int(ev.items_upserted or 0),
                items_tombstoned=int(ev.items_tombstoned or 0),
                error_message=_sanitize_error_message(
                    _safe_str(ev.error_message), ""
                )
                if ev.error_message
                else "",
                timestamp=_safe_str(
                    ev.finished_at or ev.started_at or ev.created_at
                ),
            )
            for ev in raw_events[:_MAX_SYNC_EVENTS]
        )

        if self._selected_account_id not in valid_account_ids:
            self._selected_account_id = (
                accounts[0].account_id if accounts else None
            )
        if self._selected_binding_id not in seen_binding_ids:
            self._selected_binding_id = (
                bindings[0].binding_id if bindings else None
            )

        discovered: list[CalendarExternalDiscoveryRowView] = []
        for aid in sorted(self._discovered_by_account):
            for entry in self._discovered_by_account[aid]:
                discovered.append(entry)
                if len(discovered) >= _MAX_DISCOVERED:
                    break
            if len(discovered) >= _MAX_DISCOVERED:
                break

        return CalendarSyncOverviewView(
            accounts=tuple(accounts),
            bindings=tuple(bindings),
            sync_events=sync_events,
            discovered_calendars=tuple(discovered),
            selected_account_id=self._selected_account_id,
            selected_binding_id=self._selected_binding_id,
        )

    def _closed_snapshot(self) -> CalendarViewSnapshot:
        if self._last_snapshot is not None:
            return self._last_snapshot
        _, _, win_start_label, win_end_label = self._window_for_view(
            self._view_mode, self._timezone
        )
        empty_sync = CalendarSyncOverviewView(
            accounts=(),
            bindings=(),
            sync_events=(),
            discovered_calendars=(),
            selected_account_id=None,
            selected_binding_id=None,
        )
        return CalendarViewSnapshot(
            revision=self._revision,
            source_mode=self._source_mode,
            view_mode=self._view_mode,
            anchor_date=self._anchor_date.isoformat(),
            window_start=win_start_label,
            window_end=win_end_label,
            timezone=self._timezone,
            header_line=self._build_header_line(
                mode=self._source_mode,
                view_mode=self._view_mode,
                win_start_label=win_start_label,
                win_end_label=win_end_label,
                visible_count=0,
                sync_overview=empty_sync,
            ),
            status_line="Calendar service is closed.",
            route_disabled=False,
            partial=False,
            error_message="Calendar service is closed.",
            warnings=(),
            filters=self._current_filters(),
            capabilities=CalendarCapabilitiesView(
                local_available=False,
                server_available=False,
                server_configured=False,
                supports_occurrence_exceptions=False,
                occurrence_exception_notice="",
                can_switch_source=False,
                auto_sync_on_open=False,
                notices=(),
            ),
            calendars=(),
            items=(),
            selected_item_id="",
            selected_item=None,
            day_buckets=(),
            sync=empty_sync,
            total_items_in_window=0,
            visible_item_count=0,
            truncated=False,
        )

    async def get_snapshot(self, *, refresh: bool = False) -> CalendarViewSnapshot:
        """Return the current or refreshed ``CalendarViewSnapshot``."""
        async with self._mutation_lock:
            if self._closed:
                return self._closed_snapshot()
            if not refresh and self._last_snapshot is not None:
                return self._last_snapshot
            snapshot = await self._load_snapshot_locked(
                bump_revision=refresh or self._revision == 0
            )
        if refresh:
            self._notify_listeners(snapshot)
        return snapshot

    def _declined(
        self,
        action: str,
        message: str,
        snapshot: CalendarViewSnapshot,
        *,
        severity: Literal["warning", "error"] = "warning",
    ) -> CalendarCommandResult:
        return CalendarCommandResult(
            action=action,
            status="declined",
            accepted=False,
            revision=snapshot.revision,
            message=message,
            severity=severity,
            snapshot=snapshot,
        )

    def _error_result(
        self,
        action: str,
        exc: BaseException,
        snapshot: CalendarViewSnapshot,
    ) -> CalendarCommandResult:
        if isinstance(exc, CalendarRouteDisabledError):
            msg = (
                _ROUTE_DISABLED_RECOVERY_MESSAGE
                if self._source_mode == "server"
                else "Calendar API route is disabled."
            )
            return CalendarCommandResult(
                action=action,
                status="declined",
                accepted=False,
                revision=snapshot.revision,
                message=msg,
                severity="warning",
                snapshot=snapshot,
            )
        if isinstance(
            exc,
            (
                CalendarReadOnlyError,
                CalendarRateLimitError,
                PolicyDeniedError,
                CalendarValidationError,
                CalendarNotFound,
                CalendarItemNotFound,
                ValidationError,
            ),
        ):
            return CalendarCommandResult(
                action=action,
                status="declined",
                accepted=False,
                revision=snapshot.revision,
                message=_sanitize_error_message(exc, "Calendar request declined."),
                severity="warning",
                snapshot=snapshot,
            )
        if isinstance(exc, (CalendarPermissionDenied, CalendarSyncError, CalendarError)):
            return CalendarCommandResult(
                action=action,
                status="error",
                accepted=False,
                revision=snapshot.revision,
                message=_sanitize_error_message(exc, "Calendar operation failed."),
                severity="error",
                snapshot=snapshot,
            )
        return CalendarCommandResult(
            action=action,
            status="error",
            accepted=False,
            revision=snapshot.revision,
            message=_sanitize_error_message(exc, "Calendar operation failed."),
            severity="error",
            snapshot=snapshot,
        )

    async def apply_command(
        self, action: str, payload: Mapping[str, Any] | None = None
    ) -> CalendarCommandResult:
        """Execute one Calendar workbench command under the serialized mutation lock."""
        args = dict(payload or {})
        should_notify = False
        async with self._mutation_lock:
            if self._closed:
                snap = self._closed_snapshot()
                return self._declined(action, "Calendar service is closed.", snap)
            if self._last_snapshot is None:
                await self._load_snapshot_locked(bump_revision=False)

            result, should_notify = await self._dispatch_command_locked(action, args)

        if should_notify:
            self._notify_listeners(result.snapshot)
        return result

    async def _dispatch_command_locked(
        self, action: str, args: dict[str, Any]
    ) -> tuple[CalendarCommandResult, bool]:
        assert self._last_snapshot is not None
        mode = self._source_mode

        if action == "refresh":
            snap = await self._load_snapshot_locked(bump_revision=True)
            return (
                CalendarCommandResult(
                    action=action,
                    status="ok",
                    accepted=True,
                    revision=snap.revision,
                    message="Calendar refreshed.",
                    severity="information",
                    snapshot=snap,
                ),
                True,
            )

        if action == "set_view":
            target = str(args.get("view_mode") or "").strip().lower()
            if target not in CALENDAR_VIEW_MODES:
                return (
                    self._declined(
                        action,
                        f"Unsupported view mode: {target or '(empty)'}",
                        self._last_snapshot,
                    ),
                    False,
                )
            self._view_mode = target  # type: ignore[assignment]
            snap = await self._load_snapshot_locked(bump_revision=True)
            return (
                CalendarCommandResult(
                    action=action,
                    status="ok",
                    accepted=True,
                    revision=snap.revision,
                    message=f"Switched to {target.replace('_', '-')} view.",
                    severity="information",
                    snapshot=snap,
                ),
                True,
            )

        if action == "step_window":
            delta = str(args.get("delta") or "").strip().lower()
            if delta not in {"prev", "next"}:
                return (
                    self._declined(
                        action, "step_window delta must be 'prev' or 'next'.", self._last_snapshot
                    ),
                    False,
                )
            sign = -1 if delta == "prev" else 1
            if self._view_mode == "month":
                self._anchor_date = _shift_month(self._anchor_date, sign)
            elif self._view_mode == "day":
                self._anchor_date = self._anchor_date + timedelta(days=sign)
            else:
                self._anchor_date = self._anchor_date + timedelta(days=7 * sign)
            snap = await self._load_snapshot_locked(bump_revision=True)
            return (
                CalendarCommandResult(
                    action=action,
                    status="ok",
                    accepted=True,
                    revision=snap.revision,
                    message=f"Window moved to {snap.window_start}..{snap.window_end}.",
                    severity="information",
                    snapshot=snap,
                ),
                True,
            )

        if action == "step_day":
            delta = str(args.get("delta") or "").strip().lower()
            if delta not in {"prev", "next"}:
                return (
                    self._declined(
                        action, "step_day delta must be 'prev' or 'next'.", self._last_snapshot
                    ),
                    False,
                )
            sign = -1 if delta == "prev" else 1
            self._anchor_date = self._anchor_date + timedelta(days=sign)
            snap = await self._load_snapshot_locked(bump_revision=True)
            return (
                CalendarCommandResult(
                    action=action,
                    status="ok",
                    accepted=True,
                    revision=snap.revision,
                    message=f"Focused day {self._anchor_date.isoformat()}.",
                    severity="information",
                    snapshot=snap,
                ),
                True,
            )

        if action == "jump_today":
            self._anchor_date = self._current_today()
            snap = await self._load_snapshot_locked(bump_revision=True)
            return (
                CalendarCommandResult(
                    action=action,
                    status="ok",
                    accepted=True,
                    revision=snap.revision,
                    message=f"Jumped to today ({self._anchor_date.isoformat()}).",
                    severity="information",
                    snapshot=snap,
                ),
                True,
            )

        if action == "drill_into_day":
            raw_day = args.get("day")
            if raw_day is not None:
                parsed = _parse_civil_date(str(raw_day))
                if parsed is None:
                    return (
                        self._declined(
                            action, "Invalid ISO date for drill_into_day.", self._last_snapshot
                        ),
                        False,
                    )
                self._anchor_date = parsed
            self._view_mode = "day"
            snap = await self._load_snapshot_locked(bump_revision=True)
            return (
                CalendarCommandResult(
                    action=action,
                    status="ok",
                    accepted=True,
                    revision=snap.revision,
                    message=f"Opened Day view for {self._anchor_date.isoformat()}.",
                    severity="information",
                    snapshot=snap,
                ),
                True,
            )

        if action == "select_item":
            target_id = str(args.get("item_id") or "").strip()
            if not target_id:
                return (
                    self._declined(
                        action, "select_item requires non-empty item_id.", self._last_snapshot
                    ),
                    False,
                )
            if not any(row.item_id == target_id for row in self._last_snapshot.items):
                return (
                    self._declined(
                        action, "Requested item is not in the active view.", self._last_snapshot
                    ),
                    False,
                )
            self._selected_item_id = target_id
            snap = await self._load_snapshot_locked(bump_revision=True)
            return (
                CalendarCommandResult(
                    action=action,
                    status="ok",
                    accepted=True,
                    revision=snap.revision,
                    message="Item selected.",
                    severity="information",
                    snapshot=snap,
                ),
                True,
            )

        if action == "move_selection":
            direction = str(args.get("direction") or "").strip().lower()
            if direction not in {"up", "down"}:
                return (
                    self._declined(
                        action,
                        "move_selection direction must be 'up' or 'down'.",
                        self._last_snapshot,
                    ),
                    False,
                )
            step = -1 if direction == "up" else 1
            if self._view_mode == "sync":
                accts = self._last_snapshot.sync.accounts
                if not accts:
                    return (
                        self._declined(
                            action, "No external accounts to select.", self._last_snapshot
                        ),
                        False,
                    )
                ids = [a.account_id for a in accts]
                cur = (
                    ids.index(self._selected_account_id)
                    if self._selected_account_id in ids
                    else 0
                )
                nxt = (cur + step) % len(ids)
                self._selected_account_id = ids[nxt]
                snap = await self._load_snapshot_locked(bump_revision=True)
                return (
                    CalendarCommandResult(
                        action=action,
                        status="ok",
                        accepted=True,
                        revision=snap.revision,
                        message=f"Selected account #{self._selected_account_id}.",
                        severity="information",
                        snapshot=snap,
                    ),
                    True,
                )
            items = self._last_snapshot.items
            if not items:
                return (
                    self._declined(
                        action, "No visible items to select.", self._last_snapshot
                    ),
                    False,
                )
            item_ids = [row.item_id for row in items]
            cur_idx = (
                item_ids.index(self._selected_item_id)
                if self._selected_item_id in item_ids
                else 0
            )
            nxt_idx = (cur_idx + step) % len(item_ids)
            self._selected_item_id = item_ids[nxt_idx]
            snap = await self._load_snapshot_locked(bump_revision=True)
            return (
                CalendarCommandResult(
                    action=action,
                    status="ok",
                    accepted=True,
                    revision=snap.revision,
                    message="Selection moved.",
                    severity="information",
                    snapshot=snap,
                ),
                True,
            )

        if action == "set_filter":
            next_query = self._query
            next_cal_ids = self._selected_calendar_ids
            next_bools: dict[str, bool] = {}

            if "query" in args and args["query"] is not None:
                if type(args["query"]) is not str:
                    return (
                        self._declined(
                            action, "query must be a string.", self._last_snapshot
                        ),
                        False,
                    )
                next_query = args["query"][:_MAX_FILTER_QUERY_CHARS]
            if "calendar_ids" in args and args["calendar_ids"] is not None:
                raw_ids = args["calendar_ids"]
                if not isinstance(raw_ids, Sequence) or isinstance(raw_ids, (str, bytes)):
                    return (
                        self._declined(
                            action,
                            "calendar_ids must be a list of integers.",
                            self._last_snapshot,
                        ),
                        False,
                    )
                cleaned_ids: list[int] = []
                for entry in raw_ids:
                    if type(entry) is not int or entry <= 0:
                        return (
                            self._declined(
                                action,
                                "calendar_ids entries must be positive integers.",
                                self._last_snapshot,
                            ),
                            False,
                        )
                    if entry not in cleaned_ids:
                        cleaned_ids.append(entry)
                next_cal_ids = tuple(cleaned_ids)
            for attr in (
                "show_local",
                "show_provider",
                "show_scheduled",
                "show_events",
                "show_todos",
            ):
                if attr in args and args[attr] is not None:
                    if type(args[attr]) is not bool:
                        return (
                            self._declined(
                                action, f"{attr} must be a boolean.", self._last_snapshot
                            ),
                            False,
                        )
                    next_bools[attr] = args[attr]

            self._query = next_query
            self._selected_calendar_ids = next_cal_ids
            for attr, val in next_bools.items():
                setattr(self, f"_{attr}", val)
            snap = await self._load_snapshot_locked(bump_revision=True)
            return (
                CalendarCommandResult(
                    action=action,
                    status="ok",
                    accepted=True,
                    revision=snap.revision,
                    message="Calendar filters updated.",
                    severity="information",
                    snapshot=snap,
                ),
                True,
            )

        if action == "clear_filters":
            self._selected_calendar_ids = ()
            self._show_local = True
            self._show_provider = True
            self._show_scheduled = True
            self._show_events = True
            self._show_todos = True
            self._query = ""
            snap = await self._load_snapshot_locked(bump_revision=True)
            return (
                CalendarCommandResult(
                    action=action,
                    status="ok",
                    accepted=True,
                    revision=snap.revision,
                    message="Calendar filters cleared.",
                    severity="information",
                    snapshot=snap,
                ),
                True,
            )

        if action == "switch_source":
            target_source = str(args.get("source_mode") or "").strip().lower()
            if target_source not in CALENDAR_SOURCE_MODES:
                return (
                    self._declined(
                        action,
                        "source_mode must be 'local' or 'server'.",
                        self._last_snapshot,
                    ),
                    False,
                )
            if not self._has_active_backend(target_source):
                return (
                    self._declined(
                        action,
                        f"{target_source.title()} Calendar backend is unavailable.",
                        self._last_snapshot,
                    ),
                    False,
                )
            if target_source != self._source_mode:
                self._source_mode = target_source
                self._reset_source_scoped_state()
            snap = await self._load_snapshot_locked(bump_revision=True)
            return (
                CalendarCommandResult(
                    action=action,
                    status="ok",
                    accepted=True,
                    revision=snap.revision,
                    message=f"Switched Calendar source to {target_source}.",
                    severity="information",
                    snapshot=snap,
                ),
                True,
            )

        if action == "apply_nav_context":
            raw_source = args.get(CALENDAR_NAV_CONTEXT_SOURCE_MODE)
            if isinstance(raw_source, str):
                norm_source = raw_source.strip().lower()
                if norm_source in CALENDAR_SOURCE_MODES and self._has_active_backend(
                    norm_source
                ):
                    if norm_source != self._source_mode:
                        self._source_mode = norm_source
                        self._reset_source_scoped_state()

            raw_item_id = args.get(CALENDAR_NAV_CONTEXT_ITEM_ID)
            target_item_id = (
                raw_item_id.strip()
                if isinstance(raw_item_id, str) and raw_item_id.strip()
                else None
            )
            raw_cal_item_id = args.get(CALENDAR_NAV_CONTEXT_CALENDAR_ITEM_ID)
            target_cal_item_id = (
                raw_cal_item_id
                if type(raw_cal_item_id) is int and raw_cal_item_id > 0
                else None
            )
            targeting_item = target_item_id is not None or target_cal_item_id is not None

            raw_view = args.get(CALENDAR_NAV_CONTEXT_VIEW_MODE)
            norm_view = raw_view.strip().lower() if isinstance(raw_view, str) else ""
            if norm_view in CALENDAR_VIEW_MODES and not (
                targeting_item and norm_view == "sync"
            ):
                self._view_mode = norm_view  # type: ignore[assignment]
            elif targeting_item:
                self._view_mode = "agenda"

            raw_anchor = args.get(CALENDAR_NAV_CONTEXT_ANCHOR_DATE)
            if isinstance(raw_anchor, str) and raw_anchor.strip():
                parsed_anchor = _parse_civil_date(raw_anchor)
                if parsed_anchor is not None:
                    self._anchor_date = parsed_anchor

            if targeting_item:
                self._selected_calendar_ids = ()
                self._show_local = True
                self._show_provider = True
                self._show_scheduled = True
                self._show_events = True
                self._show_todos = True
                self._query = ""
                self._pending_reselect_item_id = target_item_id
                self._pending_reselect_calendar_item_id = target_cal_item_id

            snap = await self._load_snapshot_locked(bump_revision=True)
            return (
                CalendarCommandResult(
                    action=action,
                    status="ok",
                    accepted=True,
                    revision=snap.revision,
                    message="Applied Calendar navigation context.",
                    severity="information",
                    snapshot=snap,
                ),
                True,
            )

        if action == "open_linked":
            target_id = str(
                args.get("item_id") or self._selected_item_id or ""
            ).strip()
            target_row = next(
                (row for row in self._last_snapshot.items if row.item_id == target_id),
                None,
            )
            if target_row is None or not target_row.has_internal_link:
                return (
                    self._declined(
                        action,
                        "Selected item has no safe internal link to open.",
                        self._last_snapshot,
                    ),
                    False,
                )
            selection_changed = False
            if target_id != self._selected_item_id:
                self._selected_item_id = target_id
                await self._load_snapshot_locked(bump_revision=True)
                selection_changed = True
            detail = self._last_snapshot.selected_item
            if (
                detail is None
                or detail.item_id != target_id
                or not detail.can_open_link
            ):
                return (
                    self._declined(
                        action,
                        "Selected item has no safe internal link to open.",
                        self._last_snapshot,
                    ),
                    selection_changed,
                )
            # Reconstruct safe navigation payload from selected detail links
            nav_target: CalendarNavigationTargetView | None = None
            for lnk in detail.links:
                if not lnk.safe_internal:
                    continue
                if lnk.target_type == "scheduled_task":
                    nav_target = CalendarNavigationTargetView(
                        target_route=TAB_SCHEDULES,
                        screen_context={SCHEDULES_NAV_CONTEXT_TASK_ID: lnk.target_id},
                    )
                    break
                if lnk.target_type == "note":
                    nav_target = CalendarNavigationTargetView(
                        target_route=TAB_LIBRARY,
                        screen_context={
                            LIBRARY_NAV_CONTEXT_MODE: "notes",
                            LIBRARY_NAV_CONTEXT_NOTE_ID: lnk.target_id,
                        },
                    )
                    break
                if lnk.target_type == "media":
                    nav_target = CalendarNavigationTargetView(
                        target_route=TAB_LIBRARY,
                        screen_context={
                            LIBRARY_NAV_CONTEXT_OPEN_SOURCE_TYPE: "media",
                            LIBRARY_NAV_CONTEXT_OPEN_SOURCE_ID: lnk.target_id,
                        },
                    )
                    break
                if lnk.target_type == "conversation":
                    nav_target = CalendarNavigationTargetView(
                        target_route=TAB_LIBRARY,
                        screen_context={
                            LIBRARY_NAV_CONTEXT_CONVERSATION_ID: lnk.target_id
                        },
                    )
                    break
            if nav_target is None:
                return (
                    self._declined(
                        action,
                        "Selected item has no safe internal link to open.",
                        self._last_snapshot,
                    ),
                    selection_changed,
                )
            return (
                CalendarCommandResult(
                    action=action,
                    status="ok",
                    accepted=True,
                    revision=self._last_snapshot.revision,
                    message=f"Opening {detail.open_link_label}.",
                    severity="information",
                    snapshot=self._last_snapshot,
                    navigation=nav_target,
                ),
                selection_changed,
            )

        if self._scope is None or not self._has_active_backend(mode):
            return (
                self._declined(
                    action,
                    f"{mode.title()} Calendar backend is unavailable.",
                    self._last_snapshot,
                ),
                False,
            )

        try:
            return await self._dispatch_mutation_locked(action, args, mode)
        except Exception as exc:  # noqa: BLE001
            should_refresh = isinstance(
                exc,
                (CalendarRouteDisabledError, CalendarNotFound, CalendarItemNotFound),
            )
            snap = (
                await self._load_snapshot_locked(bump_revision=True)
                if should_refresh
                else self._last_snapshot
            )
            return (
                self._error_result(action, exc, snap),
                should_refresh,
            )

    async def _dispatch_mutation_locked(
        self, action: str, args: dict[str, Any], mode: str
    ) -> tuple[CalendarCommandResult, bool]:
        assert self._last_snapshot is not None

        if action == "create_calendar":
            name = str(args.get("name") or "").strip()
            if not name:
                return (
                    self._declined(action, "Calendar name is required.", self._last_snapshot),
                    False,
                )
            req = CalendarCreateRequest(
                name=name,
                description=args.get("description") or None,
                color=args.get("color") or None,
                timezone=str(args.get("timezone") or self._timezone or "UTC").strip(),
            )
            created = await _maybe_await(self._scope.create_calendar(req, mode=mode))
            snap = await self._load_snapshot_locked(bump_revision=True)
            return (
                CalendarCommandResult(
                    action=action,
                    status="ok",
                    accepted=True,
                    revision=snap.revision,
                    message=f"Created calendar '{getattr(created, 'name', name)}'.",
                    severity="information",
                    snapshot=snap,
                ),
                True,
            )

        if action == "create_item":
            cal_id = args.get("calendar_id")
            if cal_id is None:
                if self._last_snapshot.calendars:
                    cal_id = self._last_snapshot.calendars[0].calendar_id
                else:
                    default_cal = await _maybe_await(
                        self._scope.ensure_default_calendar(
                            timezone=self._timezone, mode=mode
                        )
                    )
                    cal_id = int(default_cal.id)
            if type(cal_id) is not int or cal_id <= 0:
                return (
                    self._declined(
                        action, "calendar_id must be a positive integer.", self._last_snapshot
                    ),
                    False,
                )
            kind = str(args.get("kind") or "event").strip().lower()
            if kind not in CALENDAR_ITEM_KINDS:
                return (
                    self._declined(
                        action, "kind must be 'event' or 'todo'.", self._last_snapshot
                    ),
                    False,
                )
            title = str(args.get("title") or "").strip()
            if not title:
                return (
                    self._declined(action, "Item title is required.", self._last_snapshot),
                    False,
                )
            rrule = str(args.get("rrule") or "").strip() or None
            rec = (
                CalendarRecurrenceRequest(
                    rrule=rrule,
                    timezone=args.get("timezone") or self._timezone,
                )
                if rrule
                else None
            )
            req = CalendarItemCreateRequest(
                calendar_id=cal_id,
                kind=kind,  # type: ignore[arg-type]
                title=title,
                description=args.get("description") or None,
                location=args.get("location") or None,
                start_at=args.get("start_at") or None,
                end_at=args.get("end_at") or None,
                due_at=args.get("due_at") or None,
                timezone=args.get("timezone") or self._timezone,
                all_day=bool(args.get("all_day", False)),
                status=str(args.get("status") or "confirmed").strip() or "confirmed",
                recurrence=rec,
            )
            created = await _maybe_await(self._scope.create_item(req, mode=mode))
            if getattr(created, "id", None) is not None:
                self._pending_reselect_calendar_item_id = int(created.id)
            snap = await self._load_snapshot_locked(bump_revision=True)
            return (
                CalendarCommandResult(
                    action=action,
                    status="ok",
                    accepted=True,
                    revision=snap.revision,
                    message=f"Created '{title}'.",
                    severity="information",
                    snapshot=snap,
                ),
                True,
            )

        if action == "update_item":
            item_id = args.get("calendar_item_id")
            if type(item_id) is not int or item_id <= 0:
                return (
                    self._declined(
                        action,
                        "calendar_item_id must be a positive integer.",
                        self._last_snapshot,
                    ),
                    False,
                )
            edit_scope = str(args.get("scope") or "series").strip().lower()
            if edit_scope not in CALENDAR_EDIT_SCOPES:
                return (
                    self._declined(
                        action,
                        "scope must be 'series', 'single', or 'following'.",
                        self._last_snapshot,
                    ),
                    False,
                )
            patch_data: dict[str, Any] = {}
            for field_name in (
                "title",
                "description",
                "location",
                "start_at",
                "end_at",
                "due_at",
                "timezone",
                "all_day",
                "status",
            ):
                if field_name in args and args[field_name] is not None:
                    patch_data[field_name] = args[field_name]
            if not patch_data:
                return (
                    self._declined(
                        action, "update_item requires at least one field.", self._last_snapshot
                    ),
                    False,
                )
            patch = CalendarItemUpdateRequest(**patch_data)
            if edit_scope == "series":
                await _maybe_await(self._scope.update_item(item_id, patch, mode=mode))
                self._pending_reselect_calendar_item_id = item_id
                msg = "Updated calendar item."
            else:
                occ_start = str(args.get("occurrence_start") or "").strip()
                if not occ_start:
                    return (
                        self._declined(
                            action,
                            "occurrence_start is required for single/following edits.",
                            self._last_snapshot,
                        ),
                        False,
                    )
                if edit_scope == "single":
                    created = await _maybe_await(
                        self._scope.edit_occurrence_single(
                            item_id, occ_start, patch, mode=mode
                        )
                    )
                    if getattr(created, "id", None) is not None:
                        self._pending_reselect_calendar_item_id = int(created.id)
                    msg = "Updated single occurrence."
                else:
                    created = await _maybe_await(
                        self._scope.edit_occurrence_following(
                            item_id, occ_start, patch, mode=mode
                        )
                    )
                    if getattr(created, "id", None) is not None:
                        self._pending_reselect_calendar_item_id = int(created.id)
                    msg = "Updated this and following occurrences."
            snap = await self._load_snapshot_locked(bump_revision=True)
            return (
                CalendarCommandResult(
                    action=action,
                    status="ok",
                    accepted=True,
                    revision=snap.revision,
                    message=msg,
                    severity="information",
                    snapshot=snap,
                ),
                True,
            )

        if action == "delete_item":
            item_id = args.get("calendar_item_id")
            if type(item_id) is not int or item_id <= 0:
                return (
                    self._declined(
                        action,
                        "calendar_item_id must be a positive integer.",
                        self._last_snapshot,
                    ),
                    False,
                )
            delete_scope = str(args.get("scope") or "series").strip().lower()
            if delete_scope not in CALENDAR_DELETE_SCOPES:
                return (
                    self._declined(
                        action,
                        "delete_item scope must be 'series' or 'single'.",
                        self._last_snapshot,
                    ),
                    False,
                )
            if delete_scope == "single":
                occ_start = str(args.get("occurrence_start") or "").strip()
                if not occ_start:
                    return (
                        self._declined(
                            action,
                            "occurrence_start is required for single-occurrence cancellation.",
                            self._last_snapshot,
                        ),
                        False,
                    )
                await _maybe_await(
                    self._scope.cancel_occurrence(item_id, occ_start, mode=mode)
                )
                msg = "Cancelled occurrence."
            else:
                await _maybe_await(self._scope.delete_item(item_id, mode=mode))
                msg = "Deleted calendar item."
            snap = await self._load_snapshot_locked(bump_revision=True)
            return (
                CalendarCommandResult(
                    action=action,
                    status="ok",
                    accepted=True,
                    revision=snap.revision,
                    message=msg,
                    severity="information",
                    snapshot=snap,
                ),
                True,
            )

        if action == "copy_item":
            item_id = args.get("calendar_item_id")
            if type(item_id) is not int or item_id <= 0:
                return (
                    self._declined(
                        action,
                        "calendar_item_id must be a positive integer.",
                        self._last_snapshot,
                    ),
                    False,
                )
            req = CalendarItemCopyRequest(
                target_calendar_id=args.get("target_calendar_id"),
                title=args.get("title") or None,
            )
            copied = await _maybe_await(self._scope.copy_item(item_id, req, mode=mode))
            if getattr(copied, "id", None) is not None:
                self._pending_reselect_calendar_item_id = int(copied.id)
            snap = await self._load_snapshot_locked(bump_revision=True)
            return (
                CalendarCommandResult(
                    action=action,
                    status="ok",
                    accepted=True,
                    revision=snap.revision,
                    message="Copied item to local calendar.",
                    severity="information",
                    snapshot=snap,
                ),
                True,
            )

        if action == "add_annotation":
            item_id = args.get("calendar_item_id")
            body = str(args.get("body") or "").strip()
            if type(item_id) is not int or item_id <= 0 or not body:
                return (
                    self._declined(
                        action,
                        "add_annotation requires positive calendar_item_id and non-empty body.",
                        self._last_snapshot,
                    ),
                    False,
                )
            raw_tags = args.get("tags")
            tags_list = (
                [str(t).strip() for t in raw_tags if str(t).strip()]
                if isinstance(raw_tags, Sequence) and not isinstance(raw_tags, (str, bytes))
                else None
            )
            req = CalendarAnnotationCreateRequest(body=body, tags=tags_list)
            await _maybe_await(self._scope.create_annotation(item_id, req, mode=mode))
            self._pending_reselect_calendar_item_id = item_id
            snap = await self._load_snapshot_locked(bump_revision=True)
            return (
                CalendarCommandResult(
                    action=action,
                    status="ok",
                    accepted=True,
                    revision=snap.revision,
                    message="Annotation added.",
                    severity="information",
                    snapshot=snap,
                ),
                True,
            )

        if action == "update_tags":
            item_id = args.get("calendar_item_id")
            raw_tags = args.get("tags")
            if (
                type(item_id) is not int
                or item_id <= 0
                or not isinstance(raw_tags, Sequence)
                or isinstance(raw_tags, (str, bytes))
            ):
                return (
                    self._declined(
                        action,
                        "update_tags requires positive calendar_item_id and tags list.",
                        self._last_snapshot,
                    ),
                    False,
                )
            tags_list = [str(t).strip() for t in raw_tags if str(t).strip()]
            req = CalendarLocalTagsUpdateRequest(tags=tags_list)
            await _maybe_await(self._scope.update_local_tags(item_id, req, mode=mode))
            self._pending_reselect_calendar_item_id = item_id
            snap = await self._load_snapshot_locked(bump_revision=True)
            return (
                CalendarCommandResult(
                    action=action,
                    status="ok",
                    accepted=True,
                    revision=snap.revision,
                    message="Local tags updated.",
                    severity="information",
                    snapshot=snap,
                ),
                True,
            )

        if action == "create_link":
            item_id = args.get("calendar_item_id")
            target_type = str(args.get("target_type") or "").strip()
            target_id = str(args.get("target_id") or "").strip()
            if (
                type(item_id) is not int
                or item_id <= 0
                or _is_safe_link_target(target_type, target_id) is None
            ):
                return (
                    self._declined(
                        action,
                        "create_link requires positive calendar_item_id, allowlisted target_type, and safe internal target_id.",
                        self._last_snapshot,
                    ),
                    False,
                )
            req = CalendarLinkCreateRequest(
                target_type=target_type,
                target_id=target_id,
                label=args.get("label") or None,
            )
            await _maybe_await(self._scope.create_link(item_id, req, mode=mode))
            self._pending_reselect_calendar_item_id = item_id
            snap = await self._load_snapshot_locked(bump_revision=True)
            return (
                CalendarCommandResult(
                    action=action,
                    status="ok",
                    accepted=True,
                    revision=snap.revision,
                    message="Internal link added.",
                    severity="information",
                    snapshot=snap,
                ),
                True,
            )

        if action == "delete_link":
            item_id = args.get("calendar_item_id")
            link_id = args.get("link_id")
            if (
                type(item_id) is not int
                or item_id <= 0
                or type(link_id) is not int
                or link_id <= 0
            ):
                return (
                    self._declined(
                        action,
                        "delete_link requires positive calendar_item_id and link_id.",
                        self._last_snapshot,
                    ),
                    False,
                )
            await _maybe_await(self._scope.delete_link(item_id, link_id, mode=mode))
            self._pending_reselect_calendar_item_id = item_id
            snap = await self._load_snapshot_locked(bump_revision=True)
            return (
                CalendarCommandResult(
                    action=action,
                    status="ok",
                    accepted=True,
                    revision=snap.revision,
                    message="Internal link removed.",
                    severity="information",
                    snapshot=snap,
                ),
                True,
            )

        if action == "create_reminder":
            item_id = args.get("calendar_item_id")
            title = str(args.get("title") or "").strip()
            schedule_kind = str(args.get("schedule_kind") or "one_time").strip().lower()
            if (
                type(item_id) is not int
                or item_id <= 0
                or not title
                or schedule_kind not in {"one_time", "recurring"}
            ):
                return (
                    self._declined(
                        action,
                        "create_reminder requires positive calendar_item_id, title, and valid schedule_kind.",
                        self._last_snapshot,
                    ),
                    False,
                )
            req = CalendarReminderCreateRequest(
                calendar_item_id=item_id,
                title=title,
                body=args.get("body") or None,
                schedule_kind=schedule_kind,  # type: ignore[arg-type]
                run_at=args.get("run_at") or None,
                cron=args.get("cron") or None,
                timezone=args.get("timezone") or self._timezone,
            )
            await _maybe_await(self._scope.create_reminder(req, mode=mode))
            self._pending_reselect_calendar_item_id = item_id
            snap = await self._load_snapshot_locked(bump_revision=True)
            return (
                CalendarCommandResult(
                    action=action,
                    status="ok",
                    accepted=True,
                    revision=snap.revision,
                    message="Reminder scheduled.",
                    severity="information",
                    snapshot=snap,
                ),
                True,
            )

        if action == "sync_action":
            return await self._dispatch_sync_action_locked(args, mode)

        return (
            self._declined(
                action, f"Unknown Calendar command: {action}", self._last_snapshot
            ),
            False,
        )

    async def _dispatch_sync_action_locked(
        self, args: dict[str, Any], mode: str
    ) -> tuple[CalendarCommandResult, bool]:
        assert self._last_snapshot is not None
        op = str(args.get("sync_op") or "").strip().lower()
        if op not in CALENDAR_SYNC_OPS:
            return (
                self._declined(
                    "sync_action",
                    f"Unsupported sync_op: {op or '(empty)'}",
                    self._last_snapshot,
                ),
                False,
            )

        if op == "toggle_auto_sync":
            enabled = args.get("enabled")
            if type(enabled) is not bool:
                return (
                    self._declined(
                        "sync_action",
                        "toggle_auto_sync requires boolean enabled.",
                        self._last_snapshot,
                    ),
                    False,
                )
            if not self._write_auto_sync_on_open(enabled):
                return (
                    self._declined(
                        "sync_action",
                        "Failed to save auto-sync preference.",
                        self._last_snapshot,
                    ),
                    False,
                )
            snap = await self._load_snapshot_locked(bump_revision=True)
            return (
                CalendarCommandResult(
                    action="sync_action",
                    status="ok",
                    accepted=True,
                    revision=snap.revision,
                    message=f"Auto-sync on open {'enabled' if enabled else 'disabled'}.",
                    severity="information",
                    snapshot=snap,
                ),
                True,
            )

        if op in {
            "select_account",
            "verify_account",
            "discover_account",
            "revoke_account",
            "delete_account",
        }:
            account_id = args.get("account_id")
            if type(account_id) is not int or account_id <= 0:
                return (
                    self._declined(
                        "sync_action",
                        f"{op} requires a positive account_id.",
                        self._last_snapshot,
                    ),
                    False,
                )
            if op == "select_account":
                if not any(
                    a.account_id == account_id
                    for a in self._last_snapshot.sync.accounts
                ):
                    return (
                        self._declined(
                            "sync_action",
                            f"Account #{account_id} is not in the active sync view.",
                            self._last_snapshot,
                        ),
                        False,
                    )
                self._selected_account_id = account_id
                snap = await self._load_snapshot_locked(bump_revision=True)
                return (
                    CalendarCommandResult(
                        action="sync_action",
                        status="ok",
                        accepted=True,
                        revision=snap.revision,
                        message=f"Selected account #{account_id}.",
                        severity="information",
                        snapshot=snap,
                    ),
                    True,
                )
            if op == "verify_account":
                res = await _maybe_await(
                    self._scope.verify_external_calendar_account(account_id, mode=mode)
                )
                verified = bool(getattr(res, "verified", False))
                status_txt = _safe_str(getattr(res, "status", None), "unknown")
                err_txt = _safe_str(getattr(res, "error", None))
                snap = await self._load_snapshot_locked(bump_revision=True)
                if verified:
                    return (
                        CalendarCommandResult(
                            action="sync_action",
                            status="ok",
                            accepted=True,
                            revision=snap.revision,
                            message=f"Account #{account_id} verified ({status_txt}).",
                            severity="information",
                            snapshot=snap,
                        ),
                        True,
                    )
                return (
                    CalendarCommandResult(
                        action="sync_action",
                        status="declined",
                        accepted=False,
                        revision=snap.revision,
                        message=f"Account #{account_id} verification failed: {_sanitize_error_message(err_txt or status_txt, status_txt)}",
                        severity="warning",
                        snapshot=snap,
                    ),
                    True,
                )
            if op == "discover_account":
                res = await _maybe_await(
                    self._scope.discover_external_calendars(account_id, mode=mode)
                )
                items = list(getattr(res, "items", ()) or ())[:_MAX_DISCOVERED]
                self._discovered_by_account[account_id] = tuple(
                    CalendarExternalDiscoveryRowView(
                        account_id=account_id,
                        remote_calendar_id=_safe_str(item.remote_calendar_id),
                        remote_display_name=_safe_str(item.remote_display_name),
                    )
                    for item in items
                )
                snap = await self._load_snapshot_locked(bump_revision=True)
                return (
                    CalendarCommandResult(
                        action="sync_action",
                        status="ok",
                        accepted=True,
                        revision=snap.revision,
                        message=f"Discovered {len(items)} remote calendar(s) for account #{account_id}.",
                        severity="information",
                        snapshot=snap,
                    ),
                    True,
                )
            if op == "revoke_account":
                await _maybe_await(
                    self._scope.revoke_external_calendar_account(account_id, mode=mode)
                )
                snap = await self._load_snapshot_locked(bump_revision=True)
                return (
                    CalendarCommandResult(
                        action="sync_action",
                        status="ok",
                        accepted=True,
                        revision=snap.revision,
                        message=f"Revoked account #{account_id}.",
                        severity="information",
                        snapshot=snap,
                    ),
                    True,
                )
            # delete_account
            await _maybe_await(
                self._scope.delete_external_calendar_account(account_id, mode=mode)
            )
            self._discovered_by_account.pop(account_id, None)
            if self._selected_account_id == account_id:
                self._selected_account_id = None
            snap = await self._load_snapshot_locked(bump_revision=True)
            return (
                CalendarCommandResult(
                    action="sync_action",
                    status="ok",
                    accepted=True,
                    revision=snap.revision,
                    message=f"Deleted account #{account_id}.",
                    severity="information",
                    snapshot=snap,
                ),
                True,
            )

        if op == "bind_remote":
            account_id = args.get("account_id")
            calendar_id = args.get("calendar_id")
            remote_calendar_id = str(args.get("remote_calendar_id") or "").strip()
            if (
                type(account_id) is not int
                or account_id <= 0
                or type(calendar_id) is not int
                or calendar_id <= 0
                or not remote_calendar_id
            ):
                return (
                    self._declined(
                        "sync_action",
                        "bind_remote requires positive account_id, calendar_id, and remote_calendar_id.",
                        self._last_snapshot,
                    ),
                    False,
                )
            req = ExternalCalendarBindingCreateRequest(
                account_id=account_id,
                calendar_id=calendar_id,
                remote_calendar_id=remote_calendar_id,
                remote_display_name=args.get("remote_display_name") or None,
            )
            await _maybe_await(
                self._scope.create_external_calendar_binding(req, mode=mode)
            )
            snap = await self._load_snapshot_locked(bump_revision=True)
            return (
                CalendarCommandResult(
                    action="sync_action",
                    status="ok",
                    accepted=True,
                    revision=snap.revision,
                    message="Bound remote CalDAV calendar.",
                    severity="information",
                    snapshot=snap,
                ),
                True,
            )

        # binding actions
        binding_id = args.get("binding_id")
        if type(binding_id) is not int or binding_id <= 0:
            return (
                self._declined(
                    "sync_action",
                    f"{op} requires a positive binding_id.",
                    self._last_snapshot,
                ),
                False,
            )
        if op == "select_binding":
            if not any(
                b.binding_id == binding_id for b in self._last_snapshot.sync.bindings
            ):
                return (
                    self._declined(
                        "sync_action",
                        f"Binding #{binding_id} is not in the active sync view.",
                        self._last_snapshot,
                    ),
                    False,
                )
            self._selected_binding_id = binding_id
            snap = await self._load_snapshot_locked(bump_revision=True)
            return (
                CalendarCommandResult(
                    action="sync_action",
                    status="ok",
                    accepted=True,
                    revision=snap.revision,
                    message=f"Selected binding #{binding_id}.",
                    severity="information",
                    snapshot=snap,
                ),
                True,
            )
        if op == "trigger_sync":
            res = await _maybe_await(
                self._scope.trigger_external_calendar_sync(binding_id, mode=mode)
            )
            status_txt = _safe_str(getattr(res, "status", None), "queued")
            msg = f"Sync {status_txt} for binding #{binding_id}."
        elif op == "enable_binding":
            await _maybe_await(
                self._scope.enable_external_calendar_binding(binding_id, mode=mode)
            )
            msg = f"Enabled binding #{binding_id}."
        elif op == "disable_binding":
            await _maybe_await(
                self._scope.disable_external_calendar_binding(binding_id, mode=mode)
            )
            msg = f"Disabled binding #{binding_id}."
        else:  # delete_binding
            await _maybe_await(
                self._scope.delete_external_calendar_binding(binding_id, mode=mode)
            )
            if self._selected_binding_id == binding_id:
                self._selected_binding_id = None
            msg = f"Deleted binding #{binding_id}."

        snap = await self._load_snapshot_locked(bump_revision=True)
        return (
            CalendarCommandResult(
                action="sync_action",
                status="ok",
                accepted=True,
                revision=snap.revision,
                message=msg,
                severity="information",
                snapshot=snap,
            ),
            True,
        )


__all__ = [
    "CALENDAR_DELETE_SCOPES",
    "CALENDAR_EDIT_SCOPES",
    "CALENDAR_ITEM_KINDS",
    "CALENDAR_SOURCE_MODES",
    "CALENDAR_SYNC_OPS",
    "CALENDAR_VIEW_MODES",
    "CalendarAnnotationRowView",
    "CalendarCapabilitiesView",
    "CalendarCapabilityNoticeView",
    "CalendarChangeNotification",
    "CalendarCommandResult",
    "CalendarDayBucketView",
    "CalendarExternalAccountRowView",
    "CalendarExternalBindingRowView",
    "CalendarExternalDiscoveryRowView",
    "CalendarFilterStateView",
    "CalendarItemDetailView",
    "CalendarItemRowView",
    "CalendarLinkRowView",
    "CalendarNavigationTargetView",
    "CalendarSummaryRowView",
    "CalendarSyncEventRowView",
    "CalendarSyncOverviewView",
    "CalendarViewMode",
    "CalendarViewSnapshot",
    "CalendarWorkbenchService",
    "resolve_internal_link_target",
]
