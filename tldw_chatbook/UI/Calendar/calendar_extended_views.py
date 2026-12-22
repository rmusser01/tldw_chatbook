"""Lazily-imported Month, Day, and Free-busy Textual view widgets for CalendarScreen.

Kept separate from ``calendar_screen.py`` so startup/background pre-import
payload remains untouched (ADR-097, ADR-418). Uses zero repeating timers and
sets ``markup=False`` on all user-sourced text widgets.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date, timedelta
from typing import Any

from textual import events
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.css.query import NoMatches, QueryError
from textual.message import Message
from textual.widgets import Static

from tldw_chatbook.UI.Calendar.calendar_models import (
    BusyInterval,
    DaySchedule,
    DayScheduleSlot,
    FreeBusyDaySummary,
    MonthDayCell,
    build_day_schedule,
    build_free_busy_week,
    build_month_grid,
    format_item_time_label,
    ownership_badge_info,
)
from tldw_chatbook.UI.Calendar.calendar_widgets import ItemSelected
from tldw_chatbook.tldw_api.calendar_schemas import CalendarViewItemResponse

_UNSET: Any = object()
_WEEKDAY_LABELS: tuple[str, ...] = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
_CANCELLED_STATUSES = frozenset({"cancelled", "canceled"})


def _combine_classes(base: str, extra: str | None) -> str:
    if extra and extra.strip():
        return f"{base} {extra.strip()}"
    return base


def _format_gap_duration(minutes: int | None) -> str:
    if minutes is None:
        return ""
    mins = max(0, int(minutes))
    if mins <= 90:
        return f"{mins}m"
    hours, rem = divmod(mins, 60)
    if rem == 0:
        return f"{hours}h"
    return f"{hours}h {rem:02d}m"


def _format_hours_minutes(minutes: int) -> str:
    mins = max(0, int(minutes))
    hours, rem = divmod(mins, 60)
    return f"{hours}h {rem:02d}m"


def _truncate_label(text: str, limit: int = 16) -> str:
    cleaned = " ".join(text.split())
    if len(cleaned) <= limit:
        return cleaned
    return f"{cleaned[: max(1, limit - 1)]}…"


def _format_item_summary_row(
    item: CalendarViewItemResponse,
    *,
    timezone: str,
    selected: bool,
    time_override: str | None = None,
) -> str:
    marker = "> " if selected else "  "
    time_label = (
        time_override
        if time_override is not None
        else format_item_time_label(item, timezone)
    )
    badge_label, _ = ownership_badge_info(
        item.source_owner, read_only_reason=item.read_only_reason
    )
    parts = [f"{marker}{time_label}" if time_label else marker.rstrip()]
    parts.append(f"[{badge_label}]")
    parts.append(item.title)
    if str(item.status or "").strip().lower() in _CANCELLED_STATUSES:
        parts.append("[Cancelled]")
    if item.location:
        parts.append(f"@ {item.location}")
    if item.local_tags:
        parts.append(" ".join(f"#{tag}" for tag in item.local_tags))
    return " ".join(part for part in parts if part)


# -- Month view --------------------------------------------------------------


def _format_month_cell_text(cell: MonthDayCell, *, focused: bool) -> str:
    prefix = ">" if focused else " "
    count_suffix = f" ({len(cell.items)})" if cell.items else ""
    lines = [f"{prefix}{cell.day.day:02d}{count_suffix}"]
    for item in cell.items[:2]:
        lines.append(_truncate_label(item.title, limit=14))
    if len(cell.items) > 2:
        lines.append(f"+{len(cell.items) - 2} more")
    return "\n".join(lines)


class _MonthDayCellWidget(Static):
    """Clickable day cell inside ``CalendarMonthView``."""

    def __init__(self, cell: MonthDayCell, *, focused: bool) -> None:
        classes = ["calendar-month-cell"]
        if not cell.in_month:
            classes.append("calendar-month-cell-muted")
        if cell.is_today:
            classes.append("calendar-month-cell-today")
        if focused:
            classes.append("calendar-selected")
        super().__init__(
            _format_month_cell_text(cell, focused=focused),
            id=f"calendar-month-cell-{cell.day.isoformat()}",
            classes=" ".join(classes),
            markup=False,
        )
        self.cell = cell
        self._focused = focused

    def set_focused(self, focused: bool) -> None:
        self._focused = focused
        self.set_class(focused, "calendar-selected")
        self.update(_format_month_cell_text(self.cell, focused=focused))

    def on_click(self, event: events.Click) -> None:
        event.stop()
        for ancestor in self.ancestors:
            if isinstance(ancestor, CalendarMonthView):
                ancestor._handle_cell_click(self.cell.day, chain=event.chain)
                return


class _MonthDayItemRow(Static):
    """Selectable item row inside the focused-day item list below the Month grid."""

    def __init__(
        self,
        item: CalendarViewItemResponse,
        *,
        timezone: str,
        selected: bool,
        row_index: int,
    ) -> None:
        classes = "ds-event-row calendar-month-day-item"
        if selected:
            classes = f"{classes} calendar-selected"
        super().__init__(
            _format_item_summary_row(item, timezone=timezone, selected=selected),
            id=f"calendar-month-day-item-{row_index}",
            classes=classes,
            markup=False,
        )
        self.item = item
        self._timezone = timezone

    def set_selected(self, selected: bool) -> None:
        self.set_class(selected, "calendar-selected")
        self.update(
            _format_item_summary_row(
                self.item, timezone=self._timezone, selected=selected
            )
        )

    def on_click(self, event: events.Click) -> None:
        event.stop()
        for ancestor in self.ancestors:
            if isinstance(ancestor, CalendarMonthView):
                ancestor.select_item(self.item.id, emit=True)
                return


class _MonthDayItemList(Vertical):
    """Compact item list for the focused day in ``CalendarMonthView``."""

    def __init__(
        self,
        day: date,
        items: Sequence[CalendarViewItemResponse],
        *,
        timezone: str,
        selected_item_id: str | None,
    ) -> None:
        super().__init__(
            id="calendar-month-day-list",
            classes="calendar-month-day-list",
        )
        self._day = day
        self._items: list[CalendarViewItemResponse] = list(items)
        self._timezone = timezone
        self._selected_item_id = selected_item_id

    def compose(self) -> ComposeResult:
        count = len(self._items)
        noun = "item" if count == 1 else "items"
        yield Static(
            f"{self._day.strftime('%a %Y-%m-%d')} · {count} {noun} (Enter opens Day)",
            id="calendar-month-day-header",
            classes="section-header calendar-month-day-header",
            markup=False,
        )
        if not self._items:
            yield Static(
                "No items on this day.",
                id="calendar-month-day-empty",
                classes="status-label",
                markup=False,
            )
            return
        for idx, item in enumerate(self._items):
            yield _MonthDayItemRow(
                item,
                timezone=self._timezone,
                selected=item.id == self._selected_item_id,
                row_index=idx,
            )

    def update_day(
        self,
        day: date,
        items: Sequence[CalendarViewItemResponse],
        *,
        timezone: str,
        selected_item_id: str | None,
    ) -> None:
        self._day = day
        self._items = list(items)
        self._timezone = timezone
        self._selected_item_id = selected_item_id
        if self.is_mounted:
            self.refresh(recompose=True)

    def sync_selection(self, selected_item_id: str | None) -> None:
        self._selected_item_id = selected_item_id
        if not self.is_mounted:
            return
        for row in self.query(_MonthDayItemRow):
            is_sel = row.item.id == selected_item_id
            row.set_selected(is_sel)
            if is_sel:
                row.scroll_visible(animate=False)


class CalendarMonthView(VerticalScroll):
    """Monday-to-Sunday Month calendar grid with focused-day item list and Day drill-down."""

    class DayFocused(Message):
        """Emitted when the focused day changes inside ``CalendarMonthView``."""

        def __init__(self, day: date, selected_item_id: str | None) -> None:
            self.day = day
            self.selected_item_id = selected_item_id
            super().__init__()

    class DayDrillRequested(Message):
        """Emitted when the user requests drilling from a month cell into Day view."""

        def __init__(self, day: date) -> None:
            self.day = day
            super().__init__()

    def __init__(
        self,
        anchor_date: date | None = None,
        items: Sequence[CalendarViewItemResponse] = (),
        *,
        timezone: str = "UTC",
        selected_item_id: str | None = None,
        today: date | None = None,
        id: str | None = "calendar-month-view",
        classes: str | None = None,
    ) -> None:
        super().__init__(
            id=id,
            classes=_combine_classes("calendar-month-view", classes),
        )
        self._anchor_date: date = anchor_date or date.today()
        self._focused_day: date = self._anchor_date
        self._today: date | None = today
        self._items: list[CalendarViewItemResponse] = list(items)
        self._timezone: str = timezone or "UTC"
        self._weeks: list[list[MonthDayCell]] = []
        self._cells_by_day: dict[date, MonthDayCell] = {}
        self._selected_item_id: str | None = selected_item_id
        self._rebuild_grid(selected_item_id)

    def _rebuild_grid(
        self, desired_id: Any = _UNSET, *, follow_selected: bool = True
    ) -> None:
        self._weeks = build_month_grid(
            self._anchor_date, self._items, self._timezone, today=self._today
        )
        self._cells_by_day = {
            cell.day: cell for week in self._weeks for cell in week
        }
        if self._focused_day not in self._cells_by_day:
            self._focused_day = self._anchor_date
        focused_items = self._focused_day_items()
        candidate = self._selected_item_id if desired_id is _UNSET else desired_id
        if candidate is not None:
            if any(i.id == candidate for i in focused_items):
                self._selected_item_id = candidate
                return
            if follow_selected:
                for cell in self._cells_by_day.values():
                    if any(i.id == candidate for i in cell.items):
                        self._focused_day = cell.day
                        self._selected_item_id = candidate
                        return
        self._selected_item_id = focused_items[0].id if focused_items else None

    def _focused_day_items(self) -> tuple[CalendarViewItemResponse, ...]:
        cell = self._cells_by_day.get(self._focused_day)
        return cell.items if cell is not None else ()

    @property
    def focused_day(self) -> date:
        return self._focused_day

    @property
    def weeks(self) -> list[list[MonthDayCell]]:
        return [list(week) for week in self._weeks]

    @property
    def selected_item_id(self) -> str | None:
        return self._selected_item_id

    @property
    def selected_item(self) -> CalendarViewItemResponse | None:
        if self._selected_item_id is None:
            return None
        for item in self._focused_day_items():
            if item.id == self._selected_item_id:
                return item
        return None

    def compose(self) -> ComposeResult:
        with Horizontal(classes="calendar-month-weekdays"):
            for label in _WEEKDAY_LABELS:
                yield Static(
                    label,
                    classes="calendar-month-weekday",
                    markup=False,
                )
        for week_idx, week in enumerate(self._weeks):
            with Horizontal(
                id=f"calendar-month-week-{week_idx}",
                classes="calendar-month-week",
            ):
                for cell in week:
                    yield _MonthDayCellWidget(
                        cell,
                        focused=(cell.day == self._focused_day),
                    )
        yield _MonthDayItemList(
            self._focused_day,
            self._focused_day_items(),
            timezone=self._timezone,
            selected_item_id=self._selected_item_id,
        )

    def update_items(
        self,
        anchor_date: date,
        items: Sequence[CalendarViewItemResponse],
        *,
        timezone: str | None = None,
        selected_item_id: Any = _UNSET,
        today: date | None = None,
        follow_selected: bool = True,
    ) -> None:
        """Replace month anchor and items, recomposing the grid and day list."""
        self._anchor_date = anchor_date
        self._focused_day = anchor_date
        self._items = list(items)
        if timezone is not None:
            self._timezone = timezone or "UTC"
        if today is not None:
            self._today = today
        self._rebuild_grid(selected_item_id, follow_selected=follow_selected)
        if self.is_mounted:
            self.refresh(recompose=True)

    def _sync_focused_day_dom(self) -> None:
        if not self.is_mounted:
            return
        for cell_widget in self.query(_MonthDayCellWidget):
            is_foc = cell_widget.cell.day == self._focused_day
            cell_widget.set_focused(is_foc)
            if is_foc:
                cell_widget.scroll_visible(animate=False)
        try:
            day_list = self.query_one("#calendar-month-day-list", _MonthDayItemList)
            day_list.update_day(
                self._focused_day,
                self._focused_day_items(),
                timezone=self._timezone,
                selected_item_id=self._selected_item_id,
            )
        except (NoMatches, QueryError):
            pass

    def _handle_cell_click(self, clicked_day: date, *, chain: int = 1) -> None:
        if chain >= 2:
            self._focused_day = clicked_day
            self.post_message(self.DayDrillRequested(clicked_day))
            return
        self.focus_day(clicked_day, emit=True)

    def focus_day(self, day: date, *, emit: bool = True) -> date:
        """Focus a specific day present in the current month grid."""
        if day in self._cells_by_day:
            self._focused_day = day
            day_items = self._focused_day_items()
            self._selected_item_id = day_items[0].id if day_items else None
            self._sync_focused_day_dom()
            if emit:
                self.post_message(self.DayFocused(self._focused_day, self._selected_item_id))
        return self._focused_day

    def move_day(self, delta_days: int) -> date:
        """Move focused day by ``delta_days``, updating in place if within the same month."""
        target = self._focused_day + timedelta(days=delta_days)
        same_month = (
            target.year == self._anchor_date.year
            and target.month == self._anchor_date.month
        )
        if same_month and target in self._cells_by_day:
            self._focused_day = target
            day_items = self._focused_day_items()
            self._selected_item_id = day_items[0].id if day_items else None
            self._sync_focused_day_dom()
            self.post_message(self.DayFocused(target, self._selected_item_id))
        return target

    def select_item(
        self,
        item_id: str | None,
        *,
        emit: bool = False,
    ) -> CalendarViewItemResponse | None:
        """Select an item by ID within the month grid (focusing its day if needed)."""
        if item_id is None:
            self._selected_item_id = None
            if self.is_mounted:
                try:
                    self.query_one(
                        "#calendar-month-day-list", _MonthDayItemList
                    ).sync_selection(None)
                except (NoMatches, QueryError):
                    pass
            if emit:
                self.post_message(ItemSelected(None, None))
            return None

        # Check focused day first to avoid moving focused_day unnecessarily
        for item in self._focused_day_items():
            if item.id == item_id:
                self._selected_item_id = item.id
                if self.is_mounted:
                    try:
                        self.query_one(
                            "#calendar-month-day-list", _MonthDayItemList
                        ).sync_selection(item.id)
                    except (NoMatches, QueryError):
                        pass
                if emit:
                    self.post_message(ItemSelected(item.id, item))
                return item

        # Otherwise locate the item in the grid and focus its owning day
        for cell in self._cells_by_day.values():
            for item in cell.items:
                if item.id == item_id:
                    self._focused_day = cell.day
                    self._selected_item_id = item.id
                    self._sync_focused_day_dom()
                    if emit:
                        self.post_message(ItemSelected(item.id, item))
                    return item

        self._selected_item_id = None
        if emit:
            self.post_message(ItemSelected(None, None))
        return None

    def move_selection(
        self,
        delta: int,
        *,
        emit: bool = True,
    ) -> CalendarViewItemResponse | None:
        """Cycle selection among items on the focused day."""
        day_items = self._focused_day_items()
        if not day_items:
            return None
        current_idx = 0
        if self._selected_item_id is not None:
            for idx, item in enumerate(day_items):
                if item.id == self._selected_item_id:
                    current_idx = idx
                    break
        target_idx = max(0, min(len(day_items) - 1, current_idx + delta))
        return self.select_item(day_items[target_idx].id, emit=emit)


# -- Day schedule view -------------------------------------------------------


class _DayItemRow(Static):
    """Selectable item row inside ``CalendarDayView``."""

    def __init__(
        self,
        item: CalendarViewItemResponse,
        *,
        timezone: str,
        selected: bool,
        row_index: int,
        time_override: str | None = None,
    ) -> None:
        classes = "ds-event-row calendar-day-item"
        if selected:
            classes = f"{classes} calendar-selected"
        super().__init__(
            _format_item_summary_row(
                item,
                timezone=timezone,
                selected=selected,
                time_override=time_override,
            ),
            id=f"calendar-day-item-{row_index}",
            classes=classes,
            markup=False,
        )
        self.item = item
        self._timezone = timezone
        self._time_override = time_override

    def set_selected(self, selected: bool) -> None:
        self.set_class(selected, "calendar-selected")
        self.update(
            _format_item_summary_row(
                self.item,
                timezone=self._timezone,
                selected=selected,
                time_override=self._time_override,
            )
        )

    def on_click(self, event: events.Click) -> None:
        event.stop()
        for ancestor in self.ancestors:
            if isinstance(ancestor, CalendarDayView):
                ancestor.select_item(self.item.id, emit=True)
                return


class CalendarDayView(VerticalScroll):
    """Single-day schedule showing an All-day strip, timed items, and explicit Free gaps."""

    def __init__(
        self,
        day: date | None = None,
        items: Sequence[CalendarViewItemResponse] = (),
        *,
        timezone: str = "UTC",
        selected_item_id: str | None = None,
        id: str | None = "calendar-day-view",
        classes: str | None = None,
    ) -> None:
        super().__init__(
            id=id,
            classes=_combine_classes("calendar-day-view", classes),
        )
        self._day: date = day or date.today()
        self._items: list[CalendarViewItemResponse] = list(items)
        self._timezone: str = timezone or "UTC"
        self._schedule: DaySchedule = DaySchedule(
            day=self._day, all_day_items=(), slots=()
        )
        self._ordered_items: list[CalendarViewItemResponse] = []
        self._selected_item_id: str | None = selected_item_id
        self._rebuild_schedule(selected_item_id)

    def _rebuild_schedule(self, desired_id: Any = _UNSET) -> None:
        self._schedule = build_day_schedule(self._day, self._items, self._timezone)
        ordered: list[CalendarViewItemResponse] = list(self._schedule.all_day_items)
        for slot in self._schedule.slots:
            if slot.kind == "item" and slot.item is not None:
                ordered.append(slot.item)
        self._ordered_items = ordered
        candidate = self._selected_item_id if desired_id is _UNSET else desired_id
        if candidate is not None and any(i.id == candidate for i in self._ordered_items):
            self._selected_item_id = candidate
        elif self._ordered_items:
            self._selected_item_id = self._ordered_items[0].id
        else:
            self._selected_item_id = None

    @property
    def day(self) -> date:
        return self._day

    @property
    def schedule(self) -> DaySchedule:
        return self._schedule

    @property
    def ordered_items(self) -> list[CalendarViewItemResponse]:
        return list(self._ordered_items)

    @property
    def selected_item_id(self) -> str | None:
        return self._selected_item_id

    @property
    def selected_item(self) -> CalendarViewItemResponse | None:
        if self._selected_item_id is None:
            return None
        for item in self._ordered_items:
            if item.id == self._selected_item_id:
                return item
        return None

    def _slot_time_label(self, slot: DayScheduleSlot) -> str:
        if slot.end_time:
            return f"{slot.start_time}-{slot.end_time}"
        return slot.start_time

    def compose(self) -> ComposeResult:
        yield Static(
            f"{self._day.isoformat()} · {self._day.strftime('%A')} ({self._timezone})",
            id="calendar-day-heading",
            classes="section-header calendar-day-heading",
            markup=False,
        )
        row_idx = 0
        if self._schedule.all_day_items:
            with Vertical(id="calendar-day-all-day", classes="calendar-day-all-day"):
                yield Static(
                    "All day",
                    classes="section-title calendar-day-all-day-title",
                    markup=False,
                )
                for item in self._schedule.all_day_items:
                    yield _DayItemRow(
                        item,
                        timezone=self._timezone,
                        selected=item.id == self._selected_item_id,
                        row_index=row_idx,
                        time_override="All day",
                    )
                    row_idx += 1

        if not self._schedule.slots and not self._schedule.all_day_items:
            yield Static(
                "No scheduled items for this day.",
                id="calendar-day-empty",
                classes="status-label",
                markup=False,
            )
            return

        for slot in self._schedule.slots:
            if slot.kind == "item" and slot.item is not None:
                yield _DayItemRow(
                    slot.item,
                    timezone=self._timezone,
                    selected=slot.item.id == self._selected_item_id,
                    row_index=row_idx,
                    time_override=self._slot_time_label(slot),
                )
                row_idx += 1
            elif slot.kind == "free":
                dur = _format_gap_duration(slot.duration_minutes)
                end_part = f"-{slot.end_time}" if slot.end_time else ""
                dur_part = f" ({dur})" if dur else ""
                yield Static(
                    f"  {slot.start_time}{end_part} · Free{dur_part}",
                    classes="calendar-day-free-gap",
                    markup=False,
                )

    def update_items(
        self,
        day: date,
        items: Sequence[CalendarViewItemResponse],
        *,
        timezone: str | None = None,
        selected_item_id: Any = _UNSET,
    ) -> None:
        """Replace displayed day and items, recomposing the schedule."""
        self._day = day
        self._items = list(items)
        if timezone is not None:
            self._timezone = timezone or "UTC"
        self._rebuild_schedule(selected_item_id)
        if self.is_mounted:
            self.refresh(recompose=True)

    def select_item(
        self,
        item_id: str | None,
        *,
        emit: bool = False,
    ) -> CalendarViewItemResponse | None:
        """Select a specific item in the day schedule."""
        matched = (
            next((i for i in self._ordered_items if i.id == item_id), None)
            if item_id is not None
            else None
        )
        self._selected_item_id = matched.id if matched is not None else None
        if self.is_mounted:
            for row in self.query(_DayItemRow):
                is_sel = row.item.id == self._selected_item_id
                row.set_selected(is_sel)
                if is_sel:
                    row.scroll_visible(animate=False)
        if emit:
            self.post_message(ItemSelected(self._selected_item_id, matched))
        return matched

    def move_selection(
        self,
        delta: int,
        *,
        emit: bool = True,
    ) -> CalendarViewItemResponse | None:
        """Move item selection up or down across selectable Day items."""
        if not self._ordered_items:
            return None
        current_idx = 0
        if self._selected_item_id is not None:
            for idx, item in enumerate(self._ordered_items):
                if item.id == self._selected_item_id:
                    current_idx = idx
                    break
        target_idx = max(0, min(len(self._ordered_items) - 1, current_idx + delta))
        return self.select_item(self._ordered_items[target_idx].id, emit=emit)


# -- Free-busy availability view ---------------------------------------------


def _format_busy_block_text(
    interval: BusyInterval,
    *,
    selected: bool,
    selected_item_id: str | None = None,
) -> str:
    marker = "> " if selected else "  "
    start_str = interval.start_dt.strftime("%H:%M")
    end_str = (
        "24:00"
        if interval.end_dt.date() > interval.start_dt.date()
        and interval.end_dt.hour == 0
        and interval.end_dt.minute == 0
        else interval.end_dt.strftime("%H:%M")
    )
    show_active_cue = (
        selected and len(interval.items) > 1 and selected_item_id is not None
    )
    titles = ", ".join(
        f"*{item.title}"
        if show_active_cue and item.id == selected_item_id
        else item.title
        for item in interval.items
    )
    ooh = " [Out of hours]" if interval.out_of_hours else ""
    return f"{marker}{start_str}-{end_str} · Busy · {titles}{ooh}"


def _format_all_day_busy_text(
    item: CalendarViewItemResponse, *, selected: bool
) -> str:
    marker = "> " if selected else "  "
    return f"{marker}All day · Busy · {item.title}"


class _FreeBusyItemRow(Static):
    """Selectable busy block row inside a ``CalendarFreeBusyView`` day card."""

    def __init__(
        self,
        primary_item: CalendarViewItemResponse,
        *,
        member_ids: frozenset[str],
        day_index: int,
        row_index: int,
        selected: bool,
        selected_item_id: str | None = None,
        interval: BusyInterval | None = None,
    ) -> None:
        classes = "ds-event-row calendar-freebusy-busy"
        if interval is None:
            classes = f"{classes} calendar-freebusy-all-day"
        if selected:
            classes = f"{classes} calendar-selected"
        text = (
            _format_busy_block_text(
                interval,
                selected=selected,
                selected_item_id=selected_item_id,
            )
            if interval is not None
            else _format_all_day_busy_text(primary_item, selected=selected)
        )
        super().__init__(
            text,
            id=f"calendar-freebusy-item-{day_index}-{row_index}",
            classes=classes,
            markup=False,
        )
        self.item = primary_item
        self.member_ids = member_ids
        self.day_index = day_index
        self._interval = interval

    def set_selected(
        self, selected: bool, *, selected_item_id: str | None = None
    ) -> None:
        self.set_class(selected, "calendar-selected")
        text = (
            _format_busy_block_text(
                self._interval,
                selected=selected,
                selected_item_id=selected_item_id,
            )
            if self._interval is not None
            else _format_all_day_busy_text(self.item, selected=selected)
        )
        self.update(text)

    def on_click(self, event: events.Click) -> None:
        event.stop()
        for ancestor in self.ancestors:
            if isinstance(ancestor, CalendarFreeBusyView):
                target_id = self.item.id
                if self._interval is not None and len(self._interval.items) > 1:
                    current_id = ancestor.selected_item_id
                    if (
                        ancestor.active_day_index == self.day_index
                        and current_id is not None
                        and current_id in self.member_ids
                    ):
                        member_list = self._interval.items
                        cur_idx = next(
                            (
                                idx
                                for idx, member in enumerate(member_list)
                                if member.id == current_id
                            ),
                            0,
                        )
                        target_id = member_list[(cur_idx + 1) % len(member_list)].id
                ancestor.select_item(target_id, emit=True, day_index=self.day_index)
                return


class _FreeBusyDayCard(Vertical):
    """Single day availability card inside ``CalendarFreeBusyView``."""

    def __init__(
        self,
        summary: FreeBusyDaySummary,
        *,
        day_index: int,
        active: bool,
        selected_item_id: str | None,
    ) -> None:
        classes = "calendar-freebusy-day"
        if active:
            classes = f"{classes} calendar-selected"
        super().__init__(id=f"calendar-freebusy-day-{day_index}", classes=classes)
        self.summary = summary
        self.day_index = day_index
        self._active = active
        self._selected_item_id = selected_item_id

    def _header_text(self, active: bool) -> str:
        prefix = "> " if active else ""
        busy_str = _format_hours_minutes(self.summary.total_busy_minutes)
        free_str = _format_hours_minutes(self.summary.total_free_minutes)
        return (
            f"{prefix}{self.summary.day.strftime('%a %m-%d')} "
            f"· Busy {busy_str} · Free {free_str}"
        )

    def compose(self) -> ComposeResult:
        yield Static(
            self._header_text(self._active),
            id=f"calendar-freebusy-day-header-{self.day_index}",
            classes="section-title calendar-freebusy-day-header",
            markup=False,
        )
        row_idx = 0
        for item in self.summary.all_day_busy:
            yield _FreeBusyItemRow(
                item,
                member_ids=frozenset({item.id}),
                day_index=self.day_index,
                row_index=row_idx,
                selected=item.id == self._selected_item_id,
                interval=None,
            )
            row_idx += 1

        for interval in self.summary.busy_intervals:
            member_ids = frozenset(i.id for i in interval.items)
            primary = interval.items[0]
            is_sel = bool(
                self._selected_item_id is not None
                and self._selected_item_id in member_ids
            )
            yield _FreeBusyItemRow(
                primary,
                member_ids=member_ids,
                day_index=self.day_index,
                row_index=row_idx,
                selected=is_sel,
                selected_item_id=self._selected_item_id if is_sel else None,
                interval=interval,
            )
            row_idx += 1

        if self.summary.free_intervals:
            windows = ", ".join(
                f"{fi.start_dt.strftime('%H:%M')}-{fi.end_dt.strftime('%H:%M')} "
                f"({_format_gap_duration(fi.duration_minutes)})"
                for fi in self.summary.free_intervals
            )
            yield Static(
                f"  Free: {windows}",
                classes="calendar-freebusy-free",
                markup=False,
            )
        else:
            yield Static(
                "  Free: none in 08:00-20:00",
                classes="calendar-freebusy-free status-label",
                markup=False,
            )

    def set_active(self, active: bool) -> None:
        self._active = active
        self.set_class(active, "calendar-selected")
        if self.is_mounted:
            try:
                header = self.query_one(
                    f"#calendar-freebusy-day-header-{self.day_index}", Static
                )
                header.update(self._header_text(active))
            except (NoMatches, QueryError):
                pass

    def on_click(self, event: events.Click) -> None:
        event.stop()
        for ancestor in self.ancestors:
            if isinstance(ancestor, CalendarFreeBusyView):
                ancestor.select_day_column(self.day_index, emit=True)
                return


class CalendarFreeBusyView(VerticalScroll):
    """Seven-day Free-busy availability overview with selectable busy blocks."""

    class DayFocused(Message):
        """Emitted when the focused day changes inside ``CalendarFreeBusyView``."""

        def __init__(self, day: date, selected_item_id: str | None) -> None:
            self.day = day
            self.selected_item_id = selected_item_id
            super().__init__()

    def __init__(
        self,
        week_start: date | None = None,
        items: Sequence[CalendarViewItemResponse] = (),
        *,
        timezone: str = "UTC",
        selected_item_id: str | None = None,
        active_day_index: int = 0,
        id: str | None = "calendar-free-busy-view",
        classes: str | None = None,
    ) -> None:
        super().__init__(
            id=id,
            classes=_combine_classes("calendar-freebusy-view", classes),
        )
        self._week_start: date = week_start or date.today()
        self._items: list[CalendarViewItemResponse] = list(items)
        self._timezone: str = timezone or "UTC"
        self._active_day_index: int = max(0, min(6, active_day_index))
        self._summaries: list[FreeBusyDaySummary] = []
        self._day_selectable_items: list[list[CalendarViewItemResponse]] = []
        self._selected_item_id: str | None = selected_item_id
        self._rebuild_summaries(selected_item_id)

    def _collect_day_items(
        self, summary: FreeBusyDaySummary
    ) -> list[CalendarViewItemResponse]:
        items: list[CalendarViewItemResponse] = []
        seen: set[str] = set()
        for item in summary.all_day_busy:
            if item.id not in seen:
                seen.add(item.id)
                items.append(item)
        for interval in summary.busy_intervals:
            for item in interval.items:
                if item.id not in seen:
                    seen.add(item.id)
                    items.append(item)
        return items

    def _rebuild_summaries(self, desired_id: Any = _UNSET) -> None:
        self._summaries = build_free_busy_week(
            self._week_start, self._items, self._timezone
        )
        self._day_selectable_items = [
            self._collect_day_items(summary) for summary in self._summaries
        ]
        candidate = self._selected_item_id if desired_id is _UNSET else desired_id
        active_items = self._day_selectable_items[self._active_day_index]
        if candidate is not None:
            if any(item.id == candidate for item in active_items):
                self._selected_item_id = candidate
                return
            for idx, day_items in enumerate(self._day_selectable_items):
                if any(item.id == candidate for item in day_items):
                    self._active_day_index = idx
                    self._selected_item_id = candidate
                    return
        self._selected_item_id = active_items[0].id if active_items else None

    @property
    def week_start(self) -> date:
        return self._week_start

    @property
    def active_day_index(self) -> int:
        return self._active_day_index

    @property
    def active_day(self) -> date:
        return self._summaries[self._active_day_index].day

    @property
    def summaries(self) -> list[FreeBusyDaySummary]:
        return list(self._summaries)

    @property
    def selected_item_id(self) -> str | None:
        return self._selected_item_id

    @property
    def selected_item(self) -> CalendarViewItemResponse | None:
        if self._selected_item_id is None:
            return None
        for day_items in self._day_selectable_items:
            for item in day_items:
                if item.id == self._selected_item_id:
                    return item
        return None

    def compose(self) -> ComposeResult:
        for idx, summary in enumerate(self._summaries):
            yield _FreeBusyDayCard(
                summary,
                day_index=idx,
                active=(idx == self._active_day_index),
                selected_item_id=(
                    self._selected_item_id if idx == self._active_day_index else None
                ),
            )

    def update_items(
        self,
        week_start: date,
        items: Sequence[CalendarViewItemResponse],
        *,
        timezone: str | None = None,
        selected_item_id: Any = _UNSET,
    ) -> None:
        """Replace week window and items, recomposing the 7 availability day cards."""
        self._week_start = week_start
        self._items = list(items)
        if timezone is not None:
            self._timezone = timezone or "UTC"
        self._rebuild_summaries(selected_item_id)
        if self.is_mounted:
            self.refresh(recompose=True)

    def _sync_mounted_selection(self) -> None:
        if not self.is_mounted:
            return
        for card in self.query(_FreeBusyDayCard):
            is_active = card.day_index == self._active_day_index
            card.set_active(is_active)
            if is_active:
                card.scroll_visible(animate=False)
        for row in self.query(_FreeBusyItemRow):
            is_sel = bool(
                row.day_index == self._active_day_index
                and self._selected_item_id is not None
                and self._selected_item_id in row.member_ids
            )
            row.set_selected(
                is_sel,
                selected_item_id=self._selected_item_id if is_sel else None,
            )
            if is_sel:
                row.scroll_visible(animate=False)

    def select_day_column(self, day_index: int, *, emit: bool = True) -> date:
        """Focus day card ``day_index`` (0..6) and select its first busy item if any."""
        self._active_day_index = max(0, min(6, day_index))
        day_items = self._day_selectable_items[self._active_day_index]
        chosen = day_items[0] if day_items else None
        self._selected_item_id = chosen.id if chosen is not None else None
        self._sync_mounted_selection()
        if emit:
            self.post_message(
                self.DayFocused(self.active_day, self._selected_item_id)
            )
        return self.active_day

    def move_day_column(self, delta: int, *, emit: bool = True) -> date:
        """Move active day card backward (``h``, -1) or forward (``l``, +1)."""
        return self.select_day_column(self._active_day_index + delta, emit=emit)

    def select_item(
        self,
        item_id: str | None,
        *,
        emit: bool = False,
        day_index: int | None = None,
    ) -> CalendarViewItemResponse | None:
        """Select a busy item by ID and focus its owning day card."""
        chosen: CalendarViewItemResponse | None = None
        if item_id is not None:
            if day_index is not None and 0 <= day_index < len(self._day_selectable_items):
                for item in self._day_selectable_items[day_index]:
                    if item.id == item_id:
                        self._active_day_index = day_index
                        chosen = item
                        break
            if chosen is None:
                for item in self._day_selectable_items[self._active_day_index]:
                    if item.id == item_id:
                        chosen = item
                        break
            if chosen is None:
                for idx, day_items in enumerate(self._day_selectable_items):
                    for item in day_items:
                        if item.id == item_id:
                            self._active_day_index = idx
                            chosen = item
                            break
                    if chosen is not None:
                        break
        self._selected_item_id = chosen.id if chosen is not None else None
        self._sync_mounted_selection()
        if emit:
            self.post_message(ItemSelected(self._selected_item_id, chosen))
        return chosen

    def move_selection(
        self,
        delta: int,
        *,
        emit: bool = True,
    ) -> CalendarViewItemResponse | None:
        """Move selection up or down among busy items in the active day card."""
        day_items = self._day_selectable_items[self._active_day_index]
        if not day_items:
            return None
        current_idx = 0
        if self._selected_item_id is not None:
            for idx, item in enumerate(day_items):
                if item.id == self._selected_item_id:
                    current_idx = idx
                    break
        target_idx = max(0, min(len(day_items) - 1, current_idx + delta))
        return self.select_item(day_items[target_idx].id, emit=emit)


__all__ = [
    "CalendarDayView",
    "CalendarFreeBusyView",
    "CalendarMonthView",
]
