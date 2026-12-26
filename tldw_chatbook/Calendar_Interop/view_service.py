"""Pure-stdlib Agenda and Week view expansion service for LocalCalendarDB."""

from __future__ import annotations

import inspect
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone, tzinfo

from tldw_chatbook.Calendar_Interop.constants import (
    CALENDAR_SOURCE_OWNER_LINKED_PROJECTION,
    CALENDAR_SOURCE_OWNER_PROVIDER,
    LOCAL_OWNER_USER_ID,
    MAX_EXPANDED_OCCURRENCES,
)
from tldw_chatbook.Calendar_Interop.errors import CalendarValidationError
from tldw_chatbook.Calendar_Interop.local_calendar_db import (
    CalendarAnnotationRow,
    CalendarItemRow,
    CalendarLinkRow,
    CalendarRecurrenceRow,
    CalendarRow,
    LocalCalendarDB,
)
from tldw_chatbook.Calendar_Interop.recurrence import (
    all_day_overlaps_window,
    expand_recurrence_set,
    parse_temporal_value,
    resolve_all_day_civil_tz,
    resolve_timed_temporal,
    timed_overlaps_window,
    validate_query_window,
    validate_timezone_name,
)
from tldw_chatbook.tldw_api.calendar_schemas import (
    CalendarLinkResponse,
    CalendarViewItemResponse,
    CalendarViewResponse,
)

ScheduledTasksLoader = Callable[
    [datetime, datetime],
    Awaitable[tuple[list[CalendarViewItemResponse], list[str]]]
    | tuple[list[CalendarViewItemResponse], list[str]],
]


@dataclass(frozen=True, slots=True)
class CalendarViewFilters:
    """Filter options for Agenda and Week Calendar view expansion."""

    calendar_ids: Sequence[int] | None = None
    include_scheduled_tasks: bool = True
    include_provider_tombstones: bool = False


def _merge_tags(
    base_tags: Sequence[str],
    overlays: Sequence[CalendarAnnotationRow],
) -> list[str]:
    """Merge item base local tags with actor-local empty-body tag overlays."""
    seen: set[str] = set()
    merged: list[str] = []
    for raw in base_tags:
        tag = str(raw).strip()
        if tag and tag not in seen:
            seen.add(tag)
            merged.append(tag)
    for overlay in overlays:
        for raw in overlay.tags:
            tag = str(raw).strip()
            if tag and tag not in seen:
                seen.add(tag)
                merged.append(tag)
    return merged


def _link_row_to_response(row: CalendarLinkRow) -> CalendarLinkResponse:
    return CalendarLinkResponse(
        id=row.id,
        calendar_item_id=row.calendar_item_id,
        target_type=row.target_type,
        target_id=row.target_id,
        label=row.label,
        url=row.url,
        metadata=dict(row.metadata),
        created_at=row.created_at,
        updated_at=row.updated_at,
    )


def _resolve_read_only_reason(item: CalendarItemRow) -> str | None:
    if item.provider_owned or item.source_owner == CALENDAR_SOURCE_OWNER_PROVIDER:
        return "provider"
    if item.source_owner == CALENDAR_SOURCE_OWNER_LINKED_PROJECTION:
        return "linked_projection"
    return None


def _resolve_recurrence_tz_name(
    item: CalendarItemRow,
    rec: CalendarRecurrenceRow,
    cal_tz_name: str,
) -> str | None:
    """Select effective timezone name for recurrence expansion while preserving explicit offsets."""
    if rec.timezone:
        return rec.timezone
    if item.timezone:
        return item.timezone
    if item.all_day:
        return cal_tz_name
    anchor = item.start_at or item.due_at
    if not anchor:
        return cal_tz_name
    parsed, is_date_only = parse_temporal_value(anchor)
    if is_date_only or not isinstance(parsed, datetime) or parsed.tzinfo is None:
        return cal_tz_name
    cal_tz = validate_timezone_name(cal_tz_name)
    if parsed.astimezone(cal_tz).utcoffset() == parsed.utcoffset():
        return cal_tz_name
    return None


def _append_unique_warning(warnings: list[str], message: str) -> None:
    if message and message not in warnings:
        warnings.append(message)


def _parse_all_day_date(value: str, fallback_tz: tzinfo) -> date:
    parsed, is_date_only = parse_temporal_value(value)
    if is_date_only:
        assert isinstance(parsed, date)
        return parsed
    assert isinstance(parsed, datetime)
    aware = parsed if parsed.tzinfo else parsed.replace(tzinfo=fallback_tz)
    return aware.astimezone(fallback_tz).date()


def _sort_key_for_view_item(
    item: CalendarViewItemResponse,
    view_tz: tzinfo,
) -> tuple[datetime, str]:
    raw = item.start_at or item.due_at
    if not raw:
        return (datetime.max.replace(tzinfo=timezone.utc), item.id)
    parsed, is_date_only = parse_temporal_value(raw)
    if item.all_day or is_date_only:
        if isinstance(parsed, datetime):
            civil_date = parsed.date()
        else:
            civil_date = parsed
        return (datetime.combine(civil_date, time.min, tzinfo=view_tz).astimezone(timezone.utc), item.id)
    assert isinstance(parsed, datetime)
    aware = parsed if parsed.tzinfo else parsed.replace(tzinfo=view_tz)
    return (aware.astimezone(timezone.utc), item.id)


class CalendarViewService:
    """Expands local Calendar items, recurrences, overlays, links, and task projections."""

    def __init__(
        self,
        db: LocalCalendarDB,
        scheduled_tasks_loader: ScheduledTasksLoader | None = None,
        *,
        author_user_id: int = LOCAL_OWNER_USER_ID,
    ) -> None:
        self.db = db
        self.scheduled_tasks_loader = scheduled_tasks_loader
        self.author_user_id = int(author_user_id)

    async def agenda(
        self,
        start_at: str | date | datetime,
        end_at: str | date | datetime,
        filters: CalendarViewFilters | None = None,
    ) -> CalendarViewResponse:
        """Expand an Agenda view over ``[start_at, end_at)``."""
        win_start_dt, win_end_dt = validate_query_window(start_at, end_at)
        return await self._build_view(
            win_start_dt,
            win_end_dt,
            filters=filters,
            view_timezone=None,
        )

    async def week(
        self,
        week_start: str | date | datetime,
        timezone: str = "UTC",
        filters: CalendarViewFilters | None = None,
    ) -> CalendarViewResponse:
        """Expand a 7-day Week view starting at ``week_start`` in ``timezone``."""
        tz = validate_timezone_name(timezone)
        parsed, is_date_only = parse_temporal_value(week_start)
        if is_date_only:
            assert isinstance(parsed, date)
            start_date = parsed
        else:
            assert isinstance(parsed, datetime)
            aware = parsed if parsed.tzinfo else parsed.replace(tzinfo=tz)
            start_date = aware.astimezone(tz).date()
        end_date = start_date + timedelta(days=7)
        win_start_dt = datetime.combine(start_date, time.min, tzinfo=tz)
        win_end_dt = datetime.combine(end_date, time.min, tzinfo=tz)
        return await self._build_view(
            win_start_dt,
            win_end_dt,
            filters=filters,
            view_timezone=timezone,
        )

    def _build_non_recurring_view_item(
        self,
        item: CalendarItemRow,
        *,
        cal_tz_name: str,
        win_start_dt: datetime,
        win_end_dt: datetime,
        civil_tz: tzinfo,
        merged_tags: list[str],
        item_links: list[CalendarLinkResponse],
        read_only_reason: str | None,
        metadata: dict[str, object],
    ) -> CalendarViewItemResponse | None:
        anchor = item.start_at or item.due_at
        if not anchor:
            return None
        fallback_tz_name = item.timezone or cal_tz_name or "UTC"
        fallback_tz = validate_timezone_name(fallback_tz_name)

        if item.all_day:
            anchor_date = _parse_all_day_date(anchor, fallback_tz)
            end_date = _parse_all_day_date(item.end_at, fallback_tz) if item.end_at else None
            due_date = _parse_all_day_date(item.due_at, fallback_tz) if item.due_at else None
            overlaps = all_day_overlaps_window(
                anchor_date,
                end_date,
                win_start_dt,
                win_end_dt,
                civil_tz=civil_tz,
            )
            if not overlaps and item.end_at is None and due_date is not None and due_date != anchor_date:
                overlaps = all_day_overlaps_window(
                    due_date,
                    None,
                    win_start_dt,
                    win_end_dt,
                    civil_tz=civil_tz,
                )
            if not overlaps:
                return None
            out_start = (
                _parse_all_day_date(item.start_at, fallback_tz).isoformat()
                if item.start_at is not None
                else None
            )
            out_end = end_date.isoformat() if end_date is not None else None
            out_due = due_date.isoformat() if due_date is not None else None
        else:
            anchor_dt = resolve_timed_temporal(anchor, fallback_tz)
            end_dt = resolve_timed_temporal(item.end_at, fallback_tz) if item.end_at else None
            due_dt = resolve_timed_temporal(item.due_at, fallback_tz) if item.due_at else None
            overlaps = timed_overlaps_window(anchor_dt, end_dt, win_start_dt, win_end_dt)
            if not overlaps and item.end_at is None and due_dt is not None and item.start_at is not None:
                overlaps = timed_overlaps_window(due_dt, None, win_start_dt, win_end_dt)
            if not overlaps:
                return None
            out_start = (
                resolve_timed_temporal(item.start_at, fallback_tz).isoformat()
                if item.start_at is not None
                else None
            )
            out_end = end_dt.isoformat() if end_dt is not None else None
            out_due = due_dt.isoformat() if due_dt is not None else None

        return CalendarViewItemResponse(
            id=f"calendar_item:{item.id}",
            title=item.title,
            kind=item.kind,
            source_owner=item.source_owner,
            start_at=out_start,
            end_at=out_end,
            due_at=out_due,
            calendar_id=item.calendar_id,
            calendar_item_id=item.id,
            description=item.description,
            location=item.location,
            all_day=item.all_day,
            status=item.status,
            local_tags=merged_tags,
            read_only_reason=read_only_reason,
            recurrence_id=None,
            occurrence_index=None,
            link=None,
            links=item_links,
            metadata=metadata,
        )

    async def _build_view(
        self,
        win_start_dt: datetime,
        win_end_dt: datetime,
        *,
        filters: CalendarViewFilters | None,
        view_timezone: str | None,
    ) -> CalendarViewResponse:
        active_filters = filters or CalendarViewFilters()
        calendars = self.db.list_calendars(include_archived=True)
        cal_by_id: dict[int, CalendarRow] = {cal.id: cal for cal in calendars}

        if active_filters.calendar_ids is not None:
            target_calendar_ids: list[int] | None = list(
                dict.fromkeys(int(cid) for cid in active_filters.calendar_ids)
            )
        else:
            target_calendar_ids = [cal.id for cal in calendars if cal.archived_at is None]

        candidate_items = self.db.list_items_in_window(
            target_calendar_ids,
            win_start_dt.isoformat(),
            win_end_dt.isoformat(),
            include_provider_tombstones=active_filters.include_provider_tombstones,
        )

        item_ids = [item.id for item in candidate_items]
        recurrences = self.db.list_recurrences_for_items(item_ids)
        tag_overlays = self.db.list_tag_overlays_for_items(item_ids, self.author_user_id)
        links_map = self.db.list_links_for_items(item_ids)

        view_items: list[CalendarViewItemResponse] = []
        warnings: list[str] = []
        partial = False
        expanded_count = 0

        for item in candidate_items:
            anchor = item.start_at or item.due_at
            if not anchor:
                continue
            cal = cal_by_id.get(item.calendar_id)
            cal_tz_name = cal.timezone if cal is not None else "UTC"
            fallback_tz_name = item.timezone or cal_tz_name or "UTC"
            item_civil_tz = resolve_all_day_civil_tz(fallback_tz_name, win_start_dt, view_timezone)
            merged_tags = _merge_tags(item.local_tags, tag_overlays.get(item.id, ()))
            item_links = [_link_row_to_response(lnk) for lnk in links_map.get(item.id, ())]
            read_only_reason = _resolve_read_only_reason(item)
            metadata = dict(item.metadata)
            metadata.setdefault("timezone", fallback_tz_name)
            if item.start_at is not None:
                metadata.setdefault("item_start_at", item.start_at)
            elif item.due_at is not None:
                metadata.setdefault("item_due_at", item.due_at)

            rec = recurrences.get(item.id)
            if rec is None:
                built = self._build_non_recurring_view_item(
                    item,
                    cal_tz_name=cal_tz_name,
                    win_start_dt=win_start_dt,
                    win_end_dt=win_end_dt,
                    civil_tz=item_civil_tz,
                    merged_tags=merged_tags,
                    item_links=item_links,
                    read_only_reason=read_only_reason,
                    metadata=metadata,
                )
                if built is not None:
                    view_items.append(built)
                continue

            rec_tz_name = _resolve_recurrence_tz_name(item, rec, cal_tz_name)
            remaining = MAX_EXPANDED_OCCURRENCES - expanded_count
            if remaining <= 0:
                try:
                    probe = expand_recurrence_set(
                        item_start=anchor,
                        item_end=item.end_at,
                        all_day=item.all_day,
                        timezone_name=rec_tz_name,
                        rrule=rec.rrule,
                        rdate=rec.rdate,
                        exdate=rec.exdate,
                        window_start=win_start_dt,
                        window_end=win_end_dt,
                        max_occurrences=1,
                        window_timezone=view_timezone,
                    )
                    if probe.occurrences or probe.partial:
                        partial = True
                        _append_unique_warning(
                            warnings,
                            f"Occurrence expansion reached limit of {MAX_EXPANDED_OCCURRENCES} items",
                        )
                except (CalendarValidationError, OverflowError, ValueError) as exc:
                    partial = True
                    _append_unique_warning(
                        warnings,
                        f"Skipped invalid recurrence for item {item.id}: {exc}",
                    )
                continue

            try:
                expansion = expand_recurrence_set(
                    item_start=anchor,
                    item_end=item.end_at,
                    all_day=item.all_day,
                    timezone_name=rec_tz_name,
                    rrule=rec.rrule,
                    rdate=rec.rdate,
                    exdate=rec.exdate,
                    window_start=win_start_dt,
                    window_end=win_end_dt,
                    max_occurrences=remaining,
                    window_timezone=view_timezone,
                )
            except (CalendarValidationError, OverflowError, ValueError) as exc:
                partial = True
                _append_unique_warning(
                    warnings,
                    f"Invalid recurrence for item {item.id}: {exc}",
                )
                try:
                    fallback_item = self._build_non_recurring_view_item(
                        item,
                        cal_tz_name=cal_tz_name,
                        win_start_dt=win_start_dt,
                        win_end_dt=win_end_dt,
                        civil_tz=item_civil_tz,
                        merged_tags=merged_tags,
                        item_links=item_links,
                        read_only_reason=read_only_reason,
                        metadata=metadata,
                    )
                except (CalendarValidationError, OverflowError, ValueError):
                    fallback_item = None
                if fallback_item is not None:
                    view_items.append(fallback_item)
                continue

            if expansion.partial:
                partial = True
            for warning in expansion.warnings:
                if remaining < MAX_EXPANDED_OCCURRENCES and f"limit of {remaining} items" in warning:
                    _append_unique_warning(
                        warnings,
                        f"Occurrence expansion reached limit of {MAX_EXPANDED_OCCURRENCES} items",
                    )
                else:
                    _append_unique_warning(warnings, warning)

            due_delta_days: timedelta | None = None
            due_delta_time: timedelta | None = None
            if item.start_at is not None and item.due_at is not None:
                if item.all_day:
                    fallback_tz = validate_timezone_name(fallback_tz_name)
                    s_d = _parse_all_day_date(item.start_at, fallback_tz)
                    d_d = _parse_all_day_date(item.due_at, fallback_tz)
                    due_delta_days = d_d - s_d
                else:
                    fallback_tz = validate_timezone_name(fallback_tz_name)
                    s_dt = resolve_timed_temporal(item.start_at, fallback_tz)
                    d_dt = resolve_timed_temporal(item.due_at, fallback_tz)
                    due_delta_time = d_dt.astimezone(timezone.utc) - s_dt.astimezone(timezone.utc)

            for occ in expansion.occurrences:
                occ_start_str = occ.start_at.isoformat()
                occ_end_str = occ.end_at.isoformat() if occ.end_at is not None else None
                if item.start_at is None:
                    out_start = None
                    out_end = occ_end_str
                    out_due = occ_start_str
                else:
                    out_start = occ_start_str
                    out_end = occ_end_str
                    if item.due_at is None:
                        out_due = None
                    elif item.all_day and due_delta_days is not None:
                        assert isinstance(occ.start_at, date)
                        try:
                            out_due = (occ.start_at + due_delta_days).isoformat()
                        except OverflowError:
                            out_due = None
                    elif not item.all_day and due_delta_time is not None:
                        assert isinstance(occ.start_at, datetime)
                        tz = occ.start_at.tzinfo or timezone.utc
                        try:
                            out_due = (
                                occ.start_at.astimezone(timezone.utc) + due_delta_time
                            ).astimezone(tz).isoformat()
                        except OverflowError:
                            out_due = None
                    else:
                        out_due = item.due_at

                view_items.append(
                    CalendarViewItemResponse(
                        id=f"calendar_item:{item.id}:occurrence:{occ.occurrence_index}:{occ_start_str}",
                        title=item.title,
                        kind=item.kind,
                        source_owner=item.source_owner,
                        start_at=out_start,
                        end_at=out_end,
                        due_at=out_due,
                        calendar_id=item.calendar_id,
                        calendar_item_id=item.id,
                        description=item.description,
                        location=item.location,
                        all_day=item.all_day,
                        status=item.status,
                        local_tags=merged_tags,
                        read_only_reason=read_only_reason,
                        recurrence_id=rec.id,
                        occurrence_index=occ.occurrence_index,
                        link=None,
                        links=item_links,
                        metadata=dict(metadata),
                    )
                )
                expanded_count += 1

        if active_filters.include_scheduled_tasks and self.scheduled_tasks_loader is not None:
            try:
                loaded = self.scheduled_tasks_loader(win_start_dt, win_end_dt)
                if inspect.isawaitable(loaded):
                    proj_items, proj_warnings = await loaded
                else:
                    proj_items, proj_warnings = loaded
                view_items.extend(proj_items)
                if proj_warnings:
                    partial = True
                    for warning in proj_warnings:
                        _append_unique_warning(warnings, warning)
            except Exception as exc:
                partial = True
                _append_unique_warning(
                    warnings,
                    f"Scheduled tasks unavailable: {exc}",
                )

        sort_tz = (
            validate_timezone_name(view_timezone)
            if view_timezone is not None
            else (win_start_dt.tzinfo or timezone.utc)
        )
        view_items.sort(key=lambda item: _sort_key_for_view_item(item, sort_tz))

        return CalendarViewResponse(
            start_at=win_start_dt.isoformat(),
            end_at=win_end_dt.isoformat(),
            items=view_items,
            partial=partial,
            warnings=warnings,
        )
