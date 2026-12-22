"""Pure Python Calendar view-models, filtering, bucketing, and safe link helpers.

Zero Textual imports by design: all screen/widget presentation lives in
``calendar_widgets.py`` and ``calendar_screen.py``.
"""

from __future__ import annotations

import calendar
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone, tzinfo
from typing import Any, Literal
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from tldw_chatbook.Constants import (
    LIBRARY_NAV_CONTEXT_CONVERSATION_ID,
    LIBRARY_NAV_CONTEXT_MODE,
    LIBRARY_NAV_CONTEXT_NOTE_ID,
    LIBRARY_NAV_CONTEXT_OPEN_SOURCE_ID,
    LIBRARY_NAV_CONTEXT_OPEN_SOURCE_TYPE,
    SCHEDULES_NAV_CONTEXT_TASK_ID,
    TAB_LIBRARY,
    TAB_SCHEDULES,
)
from tldw_chatbook.tldw_api.calendar_schemas import (
    CalendarLinkResponse,
    CalendarResponse,
    CalendarViewItemResponse,
    CalendarViewLinkResponse,
)

CalendarViewMode = Literal["agenda", "week", "month", "day", "free_busy", "sync"]

_CANCELLED_STATUSES = frozenset({"cancelled", "canceled"})
_DAY_FREE_GAP_MIN_MINUTES = 15
_DEFAULT_TIMED_DURATION_MINUTES = 30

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


@dataclass(frozen=True, slots=True)
class CalendarFilterState:
    """Client-side filter parameters applied over a loaded calendar view."""

    calendar_ids: Collection[int] | None = None
    show_local: bool = True
    show_provider: bool = True
    show_scheduled: bool = True
    show_events: bool = True
    show_todos: bool = True
    query: str = ""


@dataclass(frozen=True, slots=True)
class CalendarSnapshot:
    """Immutable snapshot representing the loaded Calendar screen state."""

    source_mode: str
    view_mode: CalendarViewMode
    window_start: date | datetime | str
    window_end: date | datetime | str
    timezone: str
    calendars: Sequence[CalendarResponse] = ()
    items: Sequence[CalendarViewItemResponse] = ()
    partial: bool = False
    warnings: Sequence[str] = ()
    capabilities: Sequence[Mapping[str, Any]] = ()
    route_disabled: bool = False
    error_message: str | None = None


def is_item_editable(item: CalendarViewItemResponse) -> bool:
    """Return True only when the view item is owned by tldw and not read-only."""
    return (
        item.source_owner == "tldw"
        and getattr(item, "read_only_reason", None) is None
        and not bool(getattr(item, "provider_owned", False))
    )


def is_occurrence_edit_locked(item: CalendarViewItemResponse) -> bool:
    """Return True when editing an expanded recurrence occurrence locks time/kind."""
    return getattr(item, "occurrence_index", None) is not None


def ownership_badge_info(
    source_owner: str,
    *,
    read_only_reason: str | None = None,
) -> tuple[str, str]:
    """Return ``(badge_label, css_class)`` for an item's ownership provenance."""
    if source_owner == "tldw":
        if read_only_reason is not None:
            return ("Local (Read-only)", "calendar-badge-local")
        return ("Local", "calendar-badge-local")
    if source_owner == "provider":
        return ("Provider", "calendar-badge-provider")
    if source_owner == "linked_projection":
        return ("Scheduled", "calendar-badge-scheduled")
    return (str(source_owner or "Unknown"), "calendar-badge-local")


def filter_calendar_items(
    items: Sequence[CalendarViewItemResponse],
    filters: CalendarFilterState,
) -> list[CalendarViewItemResponse]:
    """Filter calendar view items by calendar, source owner, kind, and search query."""
    allowed_calendars = (
        {int(cid) for cid in filters.calendar_ids}
        if filters.calendar_ids is not None
        else None
    )
    needle = filters.query.strip().casefold()
    filtered: list[CalendarViewItemResponse] = []

    for item in items:
        if allowed_calendars is not None:
            if item.calendar_id is not None:
                if item.calendar_id not in allowed_calendars:
                    continue
            elif item.source_owner != "linked_projection":
                continue

        if item.source_owner == "tldw" and not filters.show_local:
            continue
        if item.source_owner == "provider" and not filters.show_provider:
            continue
        if item.source_owner == "linked_projection" and not filters.show_scheduled:
            continue

        if item.kind == "event" and not filters.show_events:
            continue
        if item.kind == "todo" and not filters.show_todos:
            continue

        if needle and not _matches_query(item, needle):
            continue

        filtered.append(item)

    return filtered


def _matches_query(item: CalendarViewItemResponse, needle: str) -> bool:
    haystack: list[str] = [item.title]
    if item.description:
        haystack.append(item.description)
    if item.location:
        haystack.append(item.location)
    haystack.extend(item.local_tags)
    return any(needle in value.casefold() for value in haystack if value)


def _resolve_tz(tz_name: str | None) -> ZoneInfo:
    return ZoneInfo(tz_name or "UTC")


def _has_time_component(raw: str) -> bool:
    return "T" in raw or "t" in raw or " " in raw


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
        meta_tz = item_metadata.get("timezone") if isinstance(item_metadata, Mapping) else None
        if isinstance(meta_tz, str) and meta_tz.strip():
            try:
                fallback_tz = ZoneInfo(meta_tz.strip())
            except (ZoneInfoNotFoundError, ValueError):
                fallback_tz = target_tz
        parsed = parsed.replace(tzinfo=fallback_tz)
    return parsed.astimezone(target_tz)


def _item_day_and_sort_key(
    item: CalendarViewItemResponse,
    target_tz: tzinfo,
) -> tuple[date, tuple[int, datetime, str]] | None:
    raw = item.start_at or item.due_at
    if not raw:
        return None
    text = raw.strip()
    if not text:
        return None

    try:
        if item.all_day or not _has_time_component(text):
            civil_date = (
                datetime.fromisoformat(text).date()
                if _has_time_component(text)
                else date.fromisoformat(text)
            )
            sort_dt = datetime.combine(civil_date, time.min, tzinfo=target_tz).astimezone(
                timezone.utc
            )
            return civil_date, (0, sort_dt, item.id)

        local_dt = _parse_timed_in_zone(text, target_tz, item.metadata)
        if local_dt is None:
            return None
        return local_dt.date(), (1, local_dt.astimezone(timezone.utc), item.id)
    except ValueError:
        return None


def format_item_time_label(item: CalendarViewItemResponse, tz_name: str) -> str:
    """Format a compact display time string for an item in ``tz_name``."""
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


def group_items_by_day(
    items: Sequence[CalendarViewItemResponse],
    tz_name: str,
) -> list[tuple[date, list[CalendarViewItemResponse]]]:
    """Group items by civil day, converting timed items into ``tz_name``.

    All-day items preserve their civil date directly without timezone shifts.
    """
    target_tz = _resolve_tz(tz_name)
    grouped: dict[date, list[tuple[tuple[int, datetime, str], CalendarViewItemResponse]]] = {}

    for item in items:
        resolved = _item_day_and_sort_key(item, target_tz)
        if resolved is None:
            continue
        day, sort_key = resolved
        grouped.setdefault(day, []).append((sort_key, item))

    result: list[tuple[date, list[CalendarViewItemResponse]]] = []
    for day in sorted(grouped):
        entries = sorted(grouped[day], key=lambda pair: pair[0])
        result.append((day, [item for _, item in entries]))
    return result


def build_week_buckets(
    week_start: date,
    items: Sequence[CalendarViewItemResponse],
    tz_name: str,
) -> list[tuple[date, list[CalendarViewItemResponse]]]:
    """Return 7 ordered ``(date, items)`` buckets from ``week_start`` to ``week_start + 6d``."""
    start_day = week_start.date() if isinstance(week_start, datetime) else week_start
    by_day = dict(group_items_by_day(items, tz_name))
    return [
        (day, list(by_day.get(day, ())))
        for offset in range(7)
        for day in (start_day + timedelta(days=offset),)
    ]


@dataclass(frozen=True, slots=True)
class MonthDayCell:
    """Single day cell inside a Monday-to-Sunday month calendar grid."""

    day: date
    in_month: bool
    is_today: bool
    items: tuple[CalendarViewItemResponse, ...]


@dataclass(frozen=True, slots=True)
class DayScheduleSlot:
    """Single chronological item or free-gap row in a single-day schedule."""

    kind: Literal["item", "free"]
    start_time: str
    end_time: str | None
    duration_minutes: int | None
    item: CalendarViewItemResponse | None = None


@dataclass(frozen=True, slots=True)
class DaySchedule:
    """Single-day schedule split into all-day items and timed/free slots."""

    day: date
    all_day_items: tuple[CalendarViewItemResponse, ...]
    slots: tuple[DayScheduleSlot, ...]


@dataclass(frozen=True, slots=True)
class BusyInterval:
    """Merged non-cancelled busy interval for a civil day in the active timezone."""

    start_dt: datetime
    end_dt: datetime
    items: tuple[CalendarViewItemResponse, ...]
    out_of_hours: bool


@dataclass(frozen=True, slots=True)
class FreeInterval:
    """Available free window within working hours for a civil day."""

    start_dt: datetime
    end_dt: datetime
    duration_minutes: int


@dataclass(frozen=True, slots=True)
class FreeBusyDaySummary:
    """Daily availability summary containing all-day busy items, busy blocks, and free windows."""

    day: date
    all_day_busy: tuple[CalendarViewItemResponse, ...]
    busy_intervals: tuple[BusyInterval, ...]
    free_intervals: tuple[FreeInterval, ...]
    total_busy_minutes: int
    total_free_minutes: int


def _is_cancelled_item(item: CalendarViewItemResponse) -> bool:
    return str(item.status or "").strip().lower() in _CANCELLED_STATUSES


def _is_all_day_item(item: CalendarViewItemResponse) -> bool:
    raw = (item.start_at or item.due_at or "").strip()
    return bool(item.all_day or (raw and not _has_time_component(raw)))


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
    work_start_hour: int,
    work_end_hour: int,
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


def _expand_item_days_in_range(
    item: CalendarViewItemResponse,
    range_start: date,
    range_end: date,
    target_tz: tzinfo,
) -> list[tuple[date, tuple[int, datetime, str]]]:
    """Expand an item across every civil day it covers within ``[range_start, range_end]``.

    All-day items follow RFC 5545 half-open ``[start_date, end_date)`` semantics
    (matching ``recurrence.py::all_day_overlaps_window``), where ``end_at is None``
    or ``end_at <= start_at`` covers a single day. Timed items span every civil day
    intersecting ``[start_dt, end_dt)`` in ``target_tz`` (an event ending at exact
    ``00:00:00`` of the next day does not spill onto that next day).
    """
    raw = (item.start_at or item.due_at or "").strip()
    if not raw:
        return []

    if _is_all_day_item(item):
        start_date = _parse_civil_date(raw)
        if start_date is None:
            return []
        end_date = _parse_civil_date(item.end_at) if (item.start_at and item.end_at) else None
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
            sort_dt = _normalize_wall_in_zone(cur, time.min, target_tz).astimezone(timezone.utc)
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
    intervals: Sequence[tuple[datetime, datetime, CalendarViewItemResponse]],
) -> list[tuple[datetime, datetime, tuple[CalendarViewItemResponse, ...]]]:
    if not intervals:
        return []
    ordered = sorted(intervals, key=lambda row: (row[0], row[1], row[2].id))
    merged: list[tuple[datetime, datetime, tuple[CalendarViewItemResponse, ...]]] = []
    cur_start, cur_end, first_item = ordered[0]
    cur_items: list[CalendarViewItemResponse] = [first_item]
    cur_ids: set[str] = {first_item.id}

    for seg_start, seg_end, item in ordered[1:]:
        if seg_start <= cur_end:
            if seg_end > cur_end:
                cur_end = seg_end
            if item.id not in cur_ids:
                cur_ids.add(item.id)
                cur_items.append(item)
        else:
            merged.append((cur_start, cur_end, tuple(cur_items)))
            cur_start, cur_end = seg_start, seg_end
            cur_items = [item]
            cur_ids = {item.id}

    merged.append((cur_start, cur_end, tuple(cur_items)))
    return merged


def month_grid_bounds(anchor: date) -> tuple[date, date]:
    """Return inclusive ``(grid_start, grid_end)`` Monday..Sunday bounds covering ``anchor``'s month."""
    anchor_day = anchor.date() if isinstance(anchor, datetime) else anchor
    first_of_month = date(anchor_day.year, anchor_day.month, 1)
    last_day = calendar.monthrange(anchor_day.year, anchor_day.month)[1]
    last_of_month = date(anchor_day.year, anchor_day.month, last_day)
    grid_start = first_of_month - timedelta(days=first_of_month.weekday())
    grid_end = last_of_month + timedelta(days=6 - last_of_month.weekday())
    return grid_start, grid_end


def shift_month(anchor: date, delta_months: int) -> date:
    """Shift ``anchor`` by ``delta_months``, clamping day to the target month's length."""
    anchor_day = anchor.date() if isinstance(anchor, datetime) else anchor
    total_months = anchor_day.year * 12 + (anchor_day.month - 1) + int(delta_months)
    year, month_zero = divmod(total_months, 12)
    month = month_zero + 1
    clamped_day = min(anchor_day.day, calendar.monthrange(year, month)[1])
    return date(year, month, clamped_day)


def build_month_grid(
    anchor: date,
    items: Sequence[CalendarViewItemResponse],
    tz_name: str,
    *,
    today: date | None = None,
) -> list[list[MonthDayCell]]:
    """Build 4..6 Monday-to-Sunday weeks of :class:`MonthDayCell` entries for ``anchor``'s month."""
    anchor_day = anchor.date() if isinstance(anchor, datetime) else anchor
    target_tz = _resolve_tz(tz_name)
    grid_start, grid_end = month_grid_bounds(anchor_day)
    resolved_today = (
        today.date()
        if isinstance(today, datetime)
        else (today if today is not None else datetime.now(target_tz).date())
    )

    by_day: dict[date, list[tuple[tuple[int, datetime, str], CalendarViewItemResponse]]] = {}
    for item in items:
        for covered_day, sort_key in _expand_item_days_in_range(
            item, grid_start, grid_end, target_tz
        ):
            by_day.setdefault(covered_day, []).append((sort_key, item))

    total_days = (grid_end - grid_start).days + 1
    weeks: list[list[MonthDayCell]] = []
    for week_offset in range(0, total_days, 7):
        week_cells: list[MonthDayCell] = []
        for day_offset in range(7):
            current_day = grid_start + timedelta(days=week_offset + day_offset)
            day_entries = sorted(by_day.get(current_day, ()), key=lambda pair: pair[0])
            week_cells.append(
                MonthDayCell(
                    day=current_day,
                    in_month=(
                        current_day.year == anchor_day.year
                        and current_day.month == anchor_day.month
                    ),
                    is_today=(current_day == resolved_today),
                    items=tuple(item for _, item in day_entries),
                )
            )
        weeks.append(week_cells)
    return weeks


def build_day_schedule(
    day: date,
    items: Sequence[CalendarViewItemResponse],
    tz_name: str,
    *,
    work_start_hour: int = 8,
    work_end_hour: int = 20,
) -> DaySchedule:
    """Build a single-day schedule with an all-day strip and chronological item/free slots."""
    target_day = day.date() if isinstance(day, datetime) else day
    target_tz = _resolve_tz(tz_name)
    day_start_dt, day_end_dt = _day_bounds_in_zone(target_day, target_tz)
    day_start_utc = day_start_dt.astimezone(timezone.utc)
    day_end_utc = day_end_dt.astimezone(timezone.utc)
    work_start_dt, work_end_dt = _work_window_bounds_in_zone(
        target_day, target_tz, work_start_hour, work_end_hour
    )
    work_start_utc = work_start_dt.astimezone(timezone.utc)
    work_end_utc = work_end_dt.astimezone(timezone.utc)

    all_day_entries: list[tuple[tuple[int, datetime, str], CalendarViewItemResponse]] = []
    slot_entries: list[tuple[tuple[datetime, int, str], DayScheduleSlot]] = []
    blocking_work_intervals: list[tuple[datetime, datetime, CalendarViewItemResponse]] = []

    for item in items:
        covered = _expand_item_days_in_range(item, target_day, target_day, target_tz)
        if not covered:
            continue
        _, sort_key = covered[0]
        if _is_all_day_item(item):
            all_day_entries.append((sort_key, item))
            continue

        raw = (item.start_at or item.due_at or "").strip()
        raw_start_dt = _parse_timed_in_zone(raw, target_tz, item.metadata)
        if raw_start_dt is None:
            continue
        raw_start_utc = raw_start_dt.astimezone(timezone.utc)
        raw_end_dt = (
            _parse_timed_in_zone(item.end_at, target_tz, item.metadata)
            if (item.start_at and item.end_at)
            else None
        )
        raw_end_utc = raw_end_dt.astimezone(timezone.utc) if raw_end_dt is not None else None

        if raw_end_utc is not None and raw_end_utc > raw_start_utc:
            clamped_start_utc = max(raw_start_utc, day_start_utc)
            clamped_end_utc = min(raw_end_utc, day_end_utc)
            start_label = clamped_start_utc.astimezone(target_tz).strftime("%H:%M")
            end_label: str | None = (
                "24:00"
                if clamped_end_utc == day_end_utc
                else clamped_end_utc.astimezone(target_tz).strftime("%H:%M")
            )
            duration_mins: int | None = int(
                (clamped_end_utc - clamped_start_utc).total_seconds() // 60
            )
            if not _is_cancelled_item(item):
                clip_start = max(clamped_start_utc, work_start_utc)
                clip_end = min(clamped_end_utc, work_end_utc)
                if clip_end > clip_start:
                    blocking_work_intervals.append((clip_start, clip_end, item))
        else:
            clamped_start_utc = max(raw_start_utc, day_start_utc)
            start_label = clamped_start_utc.astimezone(target_tz).strftime("%H:%M")
            end_label = None
            duration_mins = None
            if item.start_at and not _is_cancelled_item(item):
                default_end_utc = min(
                    clamped_start_utc + timedelta(minutes=_DEFAULT_TIMED_DURATION_MINUTES),
                    day_end_utc,
                )
                clip_start = max(clamped_start_utc, work_start_utc)
                clip_end = min(default_end_utc, work_end_utc)
                if clip_end > clip_start:
                    blocking_work_intervals.append((clip_start, clip_end, item))

        slot_entries.append(
            (
                (clamped_start_utc, 0, item.id),
                DayScheduleSlot(
                    kind="item",
                    start_time=start_label,
                    end_time=end_label,
                    duration_minutes=duration_mins,
                    item=item,
                ),
            )
        )

    if work_end_utc > work_start_utc:
        merged_blocking = _merge_utc_intervals(blocking_work_intervals)
        cursor_utc = work_start_utc
        for seg_start, seg_end, _ in merged_blocking:
            if seg_start > cursor_utc:
                gap_mins = int((seg_start - cursor_utc).total_seconds() // 60)
                if gap_mins >= _DAY_FREE_GAP_MIN_MINUTES:
                    slot_entries.append(
                        (
                            (cursor_utc, 1, ""),
                            DayScheduleSlot(
                                kind="free",
                                start_time=cursor_utc.astimezone(target_tz).strftime("%H:%M"),
                                end_time=(
                                    "24:00"
                                    if seg_start == day_end_utc
                                    else seg_start.astimezone(target_tz).strftime("%H:%M")
                                ),
                                duration_minutes=gap_mins,
                                item=None,
                            ),
                        )
                    )
            if seg_end > cursor_utc:
                cursor_utc = seg_end

        if work_end_utc > cursor_utc:
            gap_mins = int((work_end_utc - cursor_utc).total_seconds() // 60)
            if gap_mins >= _DAY_FREE_GAP_MIN_MINUTES:
                slot_entries.append(
                    (
                        (cursor_utc, 1, ""),
                        DayScheduleSlot(
                            kind="free",
                            start_time=cursor_utc.astimezone(target_tz).strftime("%H:%M"),
                            end_time=(
                                "24:00"
                                if work_end_utc == day_end_utc
                                else work_end_utc.astimezone(target_tz).strftime("%H:%M")
                            ),
                            duration_minutes=gap_mins,
                            item=None,
                        ),
                    )
                )

    all_day_sorted = tuple(
        item for _, item in sorted(all_day_entries, key=lambda pair: pair[0])
    )
    slots_sorted = tuple(
        slot for _, slot in sorted(slot_entries, key=lambda pair: pair[0])
    )
    return DaySchedule(
        day=target_day,
        all_day_items=all_day_sorted,
        slots=slots_sorted,
    )


def build_free_busy_week(
    week_start: date,
    items: Sequence[CalendarViewItemResponse],
    tz_name: str,
    *,
    work_start_hour: int = 8,
    work_end_hour: int = 20,
) -> list[FreeBusyDaySummary]:
    """Compute 7 ordered daily free-busy availability summaries across ``[week_start, week_start + 6d]``."""
    start_day = week_start.date() if isinstance(week_start, datetime) else week_start
    end_day = start_day + timedelta(days=6)
    target_tz = _resolve_tz(tz_name)

    all_day_by_day: dict[
        date, list[tuple[tuple[int, datetime, str], CalendarViewItemResponse]]
    ] = {}
    busy_by_day: dict[date, list[tuple[datetime, datetime, CalendarViewItemResponse]]] = {}

    for item in items:
        if _is_cancelled_item(item):
            continue
        if item.kind == "todo" and not item.start_at and not item.end_at:
            continue

        covered_days = _expand_item_days_in_range(item, start_day, end_day, target_tz)
        if not covered_days:
            continue

        if _is_all_day_item(item):
            for covered_day, sort_key in covered_days:
                all_day_by_day.setdefault(covered_day, []).append((sort_key, item))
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
        raw_end_utc = raw_end_dt.astimezone(timezone.utc) if raw_end_dt is not None else None
        if raw_end_utc is None or raw_end_utc <= raw_start_utc:
            raw_end_utc = raw_start_utc + timedelta(minutes=_DEFAULT_TIMED_DURATION_MINUTES)

        for covered_day, _ in covered_days:
            day_start_dt, day_end_dt = _day_bounds_in_zone(covered_day, target_tz)
            day_start_utc = day_start_dt.astimezone(timezone.utc)
            day_end_utc = day_end_dt.astimezone(timezone.utc)
            clamped_start = max(raw_start_utc, day_start_utc)
            clamped_end = min(raw_end_utc, day_end_utc)
            if clamped_end > clamped_start:
                busy_by_day.setdefault(covered_day, []).append(
                    (clamped_start, clamped_end, item)
                )

    summaries: list[FreeBusyDaySummary] = []
    for offset in range(7):
        current_day = start_day + timedelta(days=offset)
        work_start_dt, work_end_dt = _work_window_bounds_in_zone(
            current_day, target_tz, work_start_hour, work_end_hour
        )
        work_start_utc = work_start_dt.astimezone(timezone.utc)
        work_end_utc = work_end_dt.astimezone(timezone.utc)

        merged_busy = _merge_utc_intervals(busy_by_day.get(current_day, ()))
        busy_intervals = tuple(
            BusyInterval(
                start_dt=seg_start.astimezone(target_tz),
                end_dt=seg_end.astimezone(target_tz),
                items=seg_items,
                out_of_hours=(seg_start < work_start_utc or seg_end > work_end_utc),
            )
            for seg_start, seg_end, seg_items in merged_busy
        )
        total_busy_minutes = sum(
            int((seg_end - seg_start).total_seconds() // 60)
            for seg_start, seg_end, _ in merged_busy
        )

        free_list: list[FreeInterval] = []
        if work_end_utc > work_start_utc:
            cursor_utc = work_start_utc
            for seg_start, seg_end, _ in merged_busy:
                clip_start = max(seg_start, work_start_utc)
                clip_end = min(seg_end, work_end_utc)
                if clip_end <= clip_start:
                    continue
                if clip_start > cursor_utc:
                    gap_mins = int((clip_start - cursor_utc).total_seconds() // 60)
                    if gap_mins > 0:
                        free_list.append(
                            FreeInterval(
                                start_dt=cursor_utc.astimezone(target_tz),
                                end_dt=clip_start.astimezone(target_tz),
                                duration_minutes=gap_mins,
                            )
                        )
                if clip_end > cursor_utc:
                    cursor_utc = clip_end
            if work_end_utc > cursor_utc:
                gap_mins = int((work_end_utc - cursor_utc).total_seconds() // 60)
                if gap_mins > 0:
                    free_list.append(
                        FreeInterval(
                            start_dt=cursor_utc.astimezone(target_tz),
                            end_dt=work_end_utc.astimezone(target_tz),
                            duration_minutes=gap_mins,
                        )
                    )

        free_intervals = tuple(free_list)
        total_free_minutes = sum(fi.duration_minutes for fi in free_intervals)
        all_day_busy = tuple(
            item
            for _, item in sorted(
                all_day_by_day.get(current_day, ()), key=lambda pair: pair[0]
            )
        )
        summaries.append(
            FreeBusyDaySummary(
                day=current_day,
                all_day_busy=all_day_busy,
                busy_intervals=busy_intervals,
                free_intervals=free_intervals,
                total_busy_minutes=total_busy_minutes,
                total_free_minutes=total_free_minutes,
            )
        )

    return summaries


def resolve_internal_link_target(
    item: CalendarViewItemResponse,
    selected_link: CalendarLinkResponse | CalendarViewLinkResponse | None = None,
) -> tuple[str, dict[str, Any]] | None:
    """Resolve an item's link to a whitelisted internal app route and context.

    Returns ``None`` for unknown target types, empty target IDs, or links with
    external/script URL schemes.
    """
    if selected_link is not None:
        candidate = selected_link
    elif item.link is not None:
        candidate = item.link
    elif item.links:
        candidate = item.links[0]
    else:
        return None

    target_type = getattr(candidate, "target_type", None)
    if not isinstance(target_type, str) or target_type not in _SAFE_LINK_TARGETS:
        return None

    raw_url = getattr(candidate, "url", None)
    if raw_url is not None:
        url_text = str(raw_url).strip()
        if url_text:
            if any(ord(ch) < 32 for ch in url_text):
                return None
            parsed_url = urlsplit(url_text)
            if parsed_url.scheme or parsed_url.netloc or url_text.startswith("//"):
                return None

    raw_target_id = getattr(candidate, "target_id", None)
    target_id = str(raw_target_id).strip() if raw_target_id is not None else ""
    if not target_id or any(ord(ch) < 32 for ch in target_id):
        return None

    parsed_id = urlsplit(target_id)
    if (
        parsed_id.netloc
        or "://" in target_id
        or parsed_id.scheme.lower() in _UNSAFE_LINK_SCHEMES
    ):
        return None

    if target_type == "scheduled_task":
        return (TAB_SCHEDULES, {SCHEDULES_NAV_CONTEXT_TASK_ID: target_id})
    if target_type == "note":
        return (
            TAB_LIBRARY,
            {
                LIBRARY_NAV_CONTEXT_MODE: "notes",
                LIBRARY_NAV_CONTEXT_NOTE_ID: target_id,
            },
        )
    if target_type == "media":
        return (
            TAB_LIBRARY,
            {
                LIBRARY_NAV_CONTEXT_OPEN_SOURCE_TYPE: "media",
                LIBRARY_NAV_CONTEXT_OPEN_SOURCE_ID: target_id,
            },
        )
    if target_type == "conversation":
        return (TAB_LIBRARY, {LIBRARY_NAV_CONTEXT_CONVERSATION_ID: target_id})
    return None
