"""Pure Python Calendar view-models, filtering, bucketing, and safe link helpers.

Zero Textual imports by design: all screen/widget presentation lives in
``calendar_widgets.py`` and ``calendar_screen.py``.
"""

from __future__ import annotations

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

CalendarViewMode = Literal["agenda", "week", "sync"]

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
