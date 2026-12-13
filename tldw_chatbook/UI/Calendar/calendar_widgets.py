"""Presentational Textual widgets and typed messages for the Calendar UI."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date
from typing import Any

from textual import events, on
from textual.app import ComposeResult
from textual.containers import Horizontal, HorizontalScroll, Vertical, VerticalScroll
from textual.content import Content
from textual.message import Message
from textual.widgets import Button, Checkbox, Input, Label, Static

from tldw_chatbook.UI.Calendar.calendar_models import (
    CalendarFilterState,
    build_week_buckets,
    format_item_time_label,
    group_items_by_day,
    is_item_editable,
    is_occurrence_edit_locked,
    ownership_badge_info,
    resolve_internal_link_target,
)
from tldw_chatbook.tldw_api.calendar_schemas import (
    CalendarAnnotationResponse,
    CalendarResponse,
    CalendarViewItemResponse,
)

_UNSET: Any = object()

_INSPECTOR_ACTION_BUTTONS: tuple[tuple[tuple[str, str, str], ...], ...] = (
    (
        ("calendar-action-edit", "Edit", "edit_item"),
        ("calendar-action-delete", "Delete", "delete_item"),
    ),
    (
        ("calendar-action-copy", "Copy to Local", "copy_item"),
        ("calendar-action-remind", "Remind", "create_reminder"),
    ),
    (
        ("calendar-action-tags", "Tags", "edit_tags"),
        ("calendar-action-annotate", "Annotate", "add_annotation"),
    ),
    (
        ("calendar-action-links", "Links", "manage_links"),
        ("calendar-action-open-linked", "Open Linked", "open_linked"),
    ),
)


class ItemSelected(Message):
    """Emitted when a calendar item selection changes in Agenda or Week view."""

    def __init__(
        self,
        item_id: str | None,
        item: CalendarViewItemResponse | None = None,
    ) -> None:
        self.item_id = item_id
        self.item = item
        super().__init__()


class FilterChanged(Message):
    """Emitted when filter rail selections or search text change."""

    def __init__(self, filter_state: CalendarFilterState) -> None:
        self.filter_state = filter_state
        super().__init__()


class NewCalendarRequested(Message):
    """Emitted when the user presses the '+ New Calendar' button."""


class ItemActionRequested(Message):
    """Emitted when an inspector action button is activated."""

    def __init__(self, action: str, item_id: str | None = None) -> None:
        self.action = action
        self.item_id = item_id
        super().__init__()


def _combine_classes(base: str, extra: str | None) -> str:
    if extra and extra.strip():
        return f"{base} {extra.strip()}"
    return base


class CalendarOwnershipBadge(Static):
    """Compact provenance badge indicating Local, Provider, or Scheduled ownership."""

    _BADGE_CLASSES = (
        "calendar-badge-local",
        "calendar-badge-provider",
        "calendar-badge-scheduled",
    )

    def __init__(
        self,
        source_owner: str = "tldw",
        *,
        read_only_reason: str | None = None,
        id: str | None = None,
        classes: str | None = None,
    ) -> None:
        label, badge_cls = ownership_badge_info(
            source_owner, read_only_reason=read_only_reason
        )
        super().__init__(
            label,
            id=id,
            classes=_combine_classes(f"ds-status-badge {badge_cls}", classes),
            markup=False,
        )
        self.source_owner = source_owner
        self.read_only_reason = read_only_reason

    @classmethod
    def from_item(
        cls,
        item: CalendarViewItemResponse,
        *,
        id: str | None = None,
        classes: str | None = None,
    ) -> CalendarOwnershipBadge:
        """Create a provenance badge directly from a view item."""
        return cls(
            item.source_owner,
            read_only_reason=item.read_only_reason,
            id=id,
            classes=classes,
        )

    def set_ownership(
        self,
        source_owner: str,
        *,
        read_only_reason: str | None = None,
    ) -> None:
        """Update the badge text and semantic provenance class."""
        self.source_owner = source_owner
        self.read_only_reason = read_only_reason
        label, badge_cls = ownership_badge_info(
            source_owner, read_only_reason=read_only_reason
        )
        for cls_name in self._BADGE_CLASSES:
            self.set_class(cls_name == badge_cls, cls_name)
        self.update(label)


class _CalendarChecklist(Vertical):
    """Dynamic list of calendar toggle checkboxes inside ``CalendarFilterRail``."""

    def __init__(
        self,
        calendars: Sequence[CalendarResponse],
        selected_ids: set[int] | None,
    ) -> None:
        super().__init__(id="calendar-filter-calendars")
        self._calendars: list[CalendarResponse] = list(calendars)
        self._selected_ids: set[int] | None = (
            set(selected_ids) if selected_ids is not None else None
        )

    def compose(self) -> ComposeResult:
        if not self._calendars:
            yield Static(
                "No calendars yet",
                id="calendar-filter-empty-calendars",
                classes="status-label",
                markup=False,
            )
            return
        for cal in self._calendars:
            checked = (
                True if self._selected_ids is None else (cal.id in self._selected_ids)
            )
            yield Checkbox(
                Content(cal.name),
                value=checked,
                id=f"calendar-filter-cal-{cal.id}",
                compact=True,
                classes="form-checkbox",
            )

    def set_calendars(
        self,
        calendars: Sequence[CalendarResponse],
        selected_ids: set[int] | None,
    ) -> None:
        new_list = list(calendars)
        old_sig = [(c.id, c.name) for c in self._calendars]
        new_sig = [(c.id, c.name) for c in new_list]
        self._calendars = new_list
        self._selected_ids = set(selected_ids) if selected_ids is not None else None

        if not self.is_mounted:
            return
        if old_sig != new_sig:
            self.refresh(recompose=True)
            return
        for cal in self._calendars:
            cb = self.query_one(f"#calendar-filter-cal-{cal.id}", Checkbox)
            target_val = (
                True if self._selected_ids is None else (cal.id in self._selected_ids)
            )
            if cb.value != target_val:
                with cb.prevent(Checkbox.Changed):
                    cb.value = target_val


class CalendarFilterRail(Vertical):
    """Left sidebar rail holding calendar toggles, source/kind filters, and search."""

    def __init__(
        self,
        calendars: Sequence[CalendarResponse] = (),
        filter_state: CalendarFilterState | None = None,
        *,
        id: str | None = "calendar-filter-rail",
        classes: str | None = None,
    ) -> None:
        super().__init__(id=id, classes=classes)
        self._calendars: list[CalendarResponse] = list(calendars)
        self._filter_state = filter_state or CalendarFilterState()

    @property
    def filter_state(self) -> CalendarFilterState:
        return self._filter_state

    def compose(self) -> ComposeResult:
        selected_ids = (
            {int(cid) for cid in self._filter_state.calendar_ids}
            if self._filter_state.calendar_ids is not None
            else None
        )
        yield Label("Search", classes="form-label", markup=False)
        yield Input(
            value=self._filter_state.query,
            placeholder="Filter title, location, #tag...",
            id="calendar-filter-query",
            classes="form-input",
        )

        yield Label("Calendars", classes="form-section-title", markup=False)
        yield _CalendarChecklist(self._calendars, selected_ids)
        yield Button(
            Content("+ New Calendar"),
            id="calendar-new-calendar-btn",
            classes="action-button",
        )

        yield Label("Sources", classes="form-section-title", markup=False)
        yield Checkbox(
            Content("Local items"),
            value=self._filter_state.show_local,
            id="calendar-filter-source-local",
            compact=True,
            classes="form-checkbox",
        )
        yield Checkbox(
            Content("Provider synced"),
            value=self._filter_state.show_provider,
            id="calendar-filter-source-provider",
            compact=True,
            classes="form-checkbox",
        )
        yield Checkbox(
            Content("Scheduled tasks"),
            value=self._filter_state.show_scheduled,
            id="calendar-filter-source-scheduled",
            compact=True,
            classes="form-checkbox",
        )

        yield Label("Kinds", classes="form-section-title", markup=False)
        yield Checkbox(
            Content("Events"),
            value=self._filter_state.show_events,
            id="calendar-filter-kind-events",
            compact=True,
            classes="form-checkbox",
        )
        yield Checkbox(
            Content("Todos"),
            value=self._filter_state.show_todos,
            id="calendar-filter-kind-todos",
            compact=True,
            classes="form-checkbox",
        )

    def focus_search(self) -> None:
        """Move keyboard focus to the search input field."""
        if self.is_mounted:
            self.query_one("#calendar-filter-query", Input).focus()

    def update_state(
        self,
        calendars: Sequence[CalendarResponse],
        filter_state: CalendarFilterState | None = None,
    ) -> None:
        """Synchronize displayed calendars and filter controls without emitting FilterChanged."""
        self._calendars = list(calendars)
        if filter_state is not None:
            self._filter_state = filter_state

        selected_ids = (
            {int(cid) for cid in self._filter_state.calendar_ids}
            if self._filter_state.calendar_ids is not None
            else None
        )
        if not self.is_mounted:
            return

        checklist = self.query_one("#calendar-filter-calendars", _CalendarChecklist)
        checklist.set_calendars(self._calendars, selected_ids)

        query_input = self.query_one("#calendar-filter-query", Input)
        if query_input.value != self._filter_state.query:
            with query_input.prevent(Input.Changed):
                query_input.value = self._filter_state.query

        toggle_map = {
            "#calendar-filter-source-local": self._filter_state.show_local,
            "#calendar-filter-source-provider": self._filter_state.show_provider,
            "#calendar-filter-source-scheduled": self._filter_state.show_scheduled,
            "#calendar-filter-kind-events": self._filter_state.show_events,
            "#calendar-filter-kind-todos": self._filter_state.show_todos,
        }
        for selector, target_val in toggle_map.items():
            cb = self.query_one(selector, Checkbox)
            if cb.value != target_val:
                with cb.prevent(Checkbox.Changed):
                    cb.value = target_val

    def _collect_filter_state(self) -> CalendarFilterState:
        query = self.query_one("#calendar-filter-query", Input).value
        show_local = self.query_one("#calendar-filter-source-local", Checkbox).value
        show_provider = self.query_one("#calendar-filter-source-provider", Checkbox).value
        show_scheduled = self.query_one("#calendar-filter-source-scheduled", Checkbox).value
        show_events = self.query_one("#calendar-filter-kind-events", Checkbox).value
        show_todos = self.query_one("#calendar-filter-kind-todos", Checkbox).value

        calendar_ids = self._filter_state.calendar_ids
        if self._calendars:
            checked: set[int] = set()
            all_found = True
            for cal in self._calendars:
                matches = self.query(f"#calendar-filter-cal-{cal.id}")
                if not matches:
                    all_found = False
                    break
                cb = matches.first(Checkbox)
                if cb.value:
                    checked.add(cal.id)
            if all_found:
                calendar_ids = (
                    None if len(checked) == len(self._calendars) else frozenset(checked)
                )

        return CalendarFilterState(
            calendar_ids=calendar_ids,
            show_local=show_local,
            show_provider=show_provider,
            show_scheduled=show_scheduled,
            show_events=show_events,
            show_todos=show_todos,
            query=query,
        )

    @on(Input.Changed, "#calendar-filter-query")
    def _on_query_changed(self, event: Input.Changed) -> None:
        event.stop()
        self._filter_state = self._collect_filter_state()
        self.post_message(FilterChanged(self._filter_state))

    @on(Checkbox.Changed)
    def _on_checkbox_changed(self, event: Checkbox.Changed) -> None:
        event.stop()
        self._filter_state = self._collect_filter_state()
        self.post_message(FilterChanged(self._filter_state))

    @on(Button.Pressed, "#calendar-new-calendar-btn")
    def _on_new_calendar_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        self.post_message(NewCalendarRequested())


def _format_agenda_row_text(
    item: CalendarViewItemResponse,
    *,
    timezone: str,
    selected: bool,
) -> str:
    marker = "> " if selected else "  "
    time_label = format_item_time_label(item, timezone)
    badge_label, _ = ownership_badge_info(
        item.source_owner, read_only_reason=item.read_only_reason
    )
    parts = [f"{marker}{time_label}" if time_label else marker.rstrip()]
    parts.append(f"[{badge_label}]")
    parts.append(item.title)
    if item.location:
        parts.append(f"@ {item.location}")
    if item.local_tags:
        parts.append(" ".join(f"#{tag}" for tag in item.local_tags))
    return " ".join(part for part in parts if part)


class _AgendaItemRow(Static):
    """Single clickable row representing one item inside ``CalendarAgendaView``."""

    def __init__(
        self,
        item: CalendarViewItemResponse,
        *,
        timezone: str,
        selected: bool,
        row_index: int,
    ) -> None:
        classes = "ds-event-row calendar-agenda-item"
        if selected:
            classes = f"{classes} calendar-selected"
        super().__init__(
            _format_agenda_row_text(item, timezone=timezone, selected=selected),
            id=f"calendar-agenda-row-{row_index}",
            classes=classes,
            markup=False,
        )
        self.item = item
        self._timezone = timezone

    def set_selected(self, selected: bool) -> None:
        self.set_class(selected, "calendar-selected")
        self.update(
            _format_agenda_row_text(
                self.item, timezone=self._timezone, selected=selected
            )
        )

    def on_click(self, event: events.Click) -> None:
        event.stop()
        for ancestor in self.ancestors:
            if isinstance(ancestor, CalendarAgendaView):
                ancestor.select_item(self.item.id, emit=True)
                return


class CalendarAgendaView(VerticalScroll):
    """Date-grouped selectable Agenda view of calendar items."""

    def __init__(
        self,
        items: Sequence[CalendarViewItemResponse] = (),
        *,
        timezone: str = "UTC",
        selected_item_id: str | None = None,
        id: str | None = "calendar-agenda-view",
        classes: str | None = None,
    ) -> None:
        super().__init__(id=id, classes=classes)
        self._items: list[CalendarViewItemResponse] = list(items)
        self._timezone = timezone or "UTC"
        self._ordered_items: list[CalendarViewItemResponse] = []
        self._selected_item_id: str | None = selected_item_id
        self._recompute_order(selected_item_id)

    def _recompute_order(self, desired_id: Any = _UNSET) -> None:
        grouped = group_items_by_day(self._items, self._timezone)
        self._ordered_items = [item for _, day_items in grouped for item in day_items]
        candidate = self._selected_item_id if desired_id is _UNSET else desired_id
        if candidate is not None and any(i.id == candidate for i in self._ordered_items):
            self._selected_item_id = candidate
        elif self._ordered_items:
            self._selected_item_id = self._ordered_items[0].id
        else:
            self._selected_item_id = None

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

    def compose(self) -> ComposeResult:
        grouped = group_items_by_day(self._items, self._timezone)
        if not grouped:
            yield Static(
                "No calendar items match the current view and filters.",
                id="calendar-agenda-empty",
                classes="status-label",
                markup=False,
            )
            return
        row_idx = 0
        for day, day_items in grouped:
            yield Static(
                day.strftime("%a %Y-%m-%d"),
                classes="section-header calendar-agenda-day",
                markup=False,
            )
            for item in day_items:
                yield _AgendaItemRow(
                    item,
                    timezone=self._timezone,
                    selected=item.id == self._selected_item_id,
                    row_index=row_idx,
                )
                row_idx += 1

    def update_items(
        self,
        items: Sequence[CalendarViewItemResponse],
        *,
        timezone: str | None = None,
        selected_item_id: Any = _UNSET,
    ) -> None:
        """Replace displayed items and refresh selection cleanly."""
        self._items = list(items)
        if timezone is not None:
            self._timezone = timezone or "UTC"
        self._recompute_order(selected_item_id)
        if self.is_mounted:
            self.refresh(recompose=True)

    def select_item(
        self,
        item_id: str | None,
        *,
        emit: bool = True,
    ) -> CalendarViewItemResponse | None:
        """Select a specific item by ID, updating visual markers and optionally emitting."""
        matched = (
            next((item for item in self._ordered_items if item.id == item_id), None)
            if item_id is not None
            else None
        )
        self._selected_item_id = matched.id if matched is not None else None
        if self.is_mounted:
            for row in self.query(_AgendaItemRow):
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
        """Move item selection by ``delta`` rows within the Agenda list."""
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


def _format_week_card_text(
    item: CalendarViewItemResponse,
    *,
    timezone: str,
    selected: bool,
) -> str:
    marker = "> " if selected else ""
    time_label = format_item_time_label(item, timezone)
    badge_label, _ = ownership_badge_info(
        item.source_owner, read_only_reason=item.read_only_reason
    )
    header = f"{marker}{time_label} [{badge_label}]".strip()
    return f"{header}\n{item.title}"


class _WeekItemCard(Static):
    """Clickable item card inside one day column of ``CalendarWeekView``."""

    def __init__(
        self,
        item: CalendarViewItemResponse,
        *,
        timezone: str,
        selected: bool,
        day_index: int,
        row_index: int,
    ) -> None:
        classes = "ds-panel calendar-week-card"
        if selected:
            classes = f"{classes} calendar-selected"
        super().__init__(
            _format_week_card_text(item, timezone=timezone, selected=selected),
            id=f"calendar-week-item-{day_index}-{row_index}",
            classes=classes,
            markup=False,
        )
        self.item = item
        self.day_index = day_index
        self._timezone = timezone

    def set_selected(self, selected: bool) -> None:
        self.set_class(selected, "calendar-selected")
        self.update(
            _format_week_card_text(
                self.item, timezone=self._timezone, selected=selected
            )
        )

    def on_click(self, event: events.Click) -> None:
        event.stop()
        for ancestor in self.ancestors:
            if isinstance(ancestor, CalendarWeekView):
                ancestor.select_item(self.item.id, emit=True)
                return


class _WeekDayColumn(VerticalScroll):
    """Single day column inside ``CalendarWeekView``."""

    def __init__(
        self,
        day: date,
        items: Sequence[CalendarViewItemResponse],
        *,
        day_index: int,
        active: bool,
        selected_item_id: str | None,
        timezone: str,
    ) -> None:
        classes = "calendar-week-column"
        if active:
            classes = f"{classes} calendar-selected"
        super().__init__(id=f"calendar-week-col-{day_index}", classes=classes)
        self.day = day
        self.day_index = day_index
        self._items = list(items)
        self._active = active
        self._selected_item_id = selected_item_id
        self._timezone = timezone

    def _header_text(self, active: bool) -> str:
        prefix = "> " if active else ""
        return f"{prefix}{self.day.strftime('%a %m/%d')}"

    def compose(self) -> ComposeResult:
        yield Static(
            self._header_text(self._active),
            id=f"calendar-week-col-header-{self.day_index}",
            classes="section-title",
            markup=False,
        )
        if not self._items:
            yield Static("Empty", classes="status-label", markup=False)
            return
        for row_idx, item in enumerate(self._items):
            yield _WeekItemCard(
                item,
                timezone=self._timezone,
                selected=item.id == self._selected_item_id,
                day_index=self.day_index,
                row_index=row_idx,
            )

    def set_active(self, active: bool) -> None:
        self._active = active
        self.set_class(active, "calendar-selected")
        if self.is_mounted:
            header = self.query_one(
                f"#calendar-week-col-header-{self.day_index}", Static
            )
            header.update(self._header_text(active))

    def on_click(self, event: events.Click) -> None:
        event.stop()
        for ancestor in self.ancestors:
            if isinstance(ancestor, CalendarWeekView):
                ancestor.select_day_column(self.day_index, emit=True)
                return


class CalendarWeekView(HorizontalScroll):
    """Seven-column Week strip with active day (h/l) and item (j/k) selection."""

    def __init__(
        self,
        week_start: date | None = None,
        items: Sequence[CalendarViewItemResponse] = (),
        *,
        timezone: str = "UTC",
        selected_item_id: str | None = None,
        active_day_index: int = 0,
        id: str | None = "calendar-week-view",
        classes: str | None = None,
    ) -> None:
        super().__init__(
            id=id,
            classes=_combine_classes("calendar-week-strip", classes),
        )
        self._week_start = week_start or date.today()
        self._items: list[CalendarViewItemResponse] = list(items)
        self._timezone = timezone or "UTC"
        self._active_day_index = max(0, min(6, active_day_index))
        self._selected_item_id: str | None = selected_item_id
        self._buckets: list[tuple[date, list[CalendarViewItemResponse]]] = []
        self._rebuild_buckets(selected_item_id)

    def _rebuild_buckets(self, desired_id: Any = _UNSET) -> None:
        self._buckets = build_week_buckets(self._week_start, self._items, self._timezone)
        candidate = self._selected_item_id if desired_id is _UNSET else desired_id
        if candidate is not None:
            for idx, (_, day_items) in enumerate(self._buckets):
                if any(item.id == candidate for item in day_items):
                    self._active_day_index = idx
                    self._selected_item_id = candidate
                    return
        active_items = self._buckets[self._active_day_index][1]
        self._selected_item_id = active_items[0].id if active_items else None

    @property
    def week_start(self) -> date:
        return self._week_start

    @property
    def active_day_index(self) -> int:
        return self._active_day_index

    @property
    def buckets(self) -> list[tuple[date, list[CalendarViewItemResponse]]]:
        return [(day, list(day_items)) for day, day_items in self._buckets]

    @property
    def selected_item_id(self) -> str | None:
        return self._selected_item_id

    @property
    def selected_item(self) -> CalendarViewItemResponse | None:
        if self._selected_item_id is None:
            return None
        for _, day_items in self._buckets:
            for item in day_items:
                if item.id == self._selected_item_id:
                    return item
        return None

    def compose(self) -> ComposeResult:
        for idx, (day, day_items) in enumerate(self._buckets):
            yield _WeekDayColumn(
                day,
                day_items,
                day_index=idx,
                active=(idx == self._active_day_index),
                selected_item_id=self._selected_item_id,
                timezone=self._timezone,
            )

    def update_items(
        self,
        week_start: date,
        items: Sequence[CalendarViewItemResponse],
        *,
        timezone: str | None = None,
        selected_item_id: Any = _UNSET,
    ) -> None:
        """Replace week window and items, recomposing the 7 day columns."""
        self._week_start = week_start
        self._items = list(items)
        if timezone is not None:
            self._timezone = timezone or "UTC"
        self._rebuild_buckets(selected_item_id)
        if self.is_mounted:
            self.refresh(recompose=True)

    def _sync_mounted_selection(self) -> None:
        if not self.is_mounted:
            return
        for col in self.query(_WeekDayColumn):
            is_active = col.day_index == self._active_day_index
            col.set_active(is_active)
            if is_active:
                col.scroll_visible(animate=False)
        for card in self.query(_WeekItemCard):
            is_sel = card.item.id == self._selected_item_id
            card.set_selected(is_sel)
            if is_sel:
                card.scroll_visible(animate=False)

    def select_day_column(
        self,
        day_index: int,
        *,
        emit: bool = True,
    ) -> CalendarViewItemResponse | None:
        """Focus day column ``day_index`` (0..6) and select its first item if any."""
        self._active_day_index = max(0, min(6, day_index))
        day_items = self._buckets[self._active_day_index][1]
        chosen = day_items[0] if day_items else None
        self._selected_item_id = chosen.id if chosen is not None else None
        self._sync_mounted_selection()
        if emit:
            self.post_message(ItemSelected(self._selected_item_id, chosen))
        return chosen

    def move_day_column(
        self,
        delta: int,
        *,
        emit: bool = True,
    ) -> CalendarViewItemResponse | None:
        """Move active day column left (``h``, -1) or right (``l``, +1)."""
        return self.select_day_column(self._active_day_index + delta, emit=emit)

    def select_item(
        self,
        item_id: str | None,
        *,
        emit: bool = True,
    ) -> CalendarViewItemResponse | None:
        """Select an item within the 7-day strip and focus its owning day column."""
        chosen: CalendarViewItemResponse | None = None
        if item_id is not None:
            for idx, (_, day_items) in enumerate(self._buckets):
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
        """Move selection up (``k``, -1) or down (``j``, +1) within the active column."""
        day_items = self._buckets[self._active_day_index][1]
        if not day_items:
            return None
        current_idx = 0
        if self._selected_item_id is not None:
            for idx, item in enumerate(day_items):
                if item.id == self._selected_item_id:
                    current_idx = idx
                    break
        target_idx = max(0, min(len(day_items) - 1, current_idx + delta))
        chosen = day_items[target_idx]
        self._selected_item_id = chosen.id
        self._sync_mounted_selection()
        if emit:
            self.post_message(ItemSelected(chosen.id, chosen))
        return chosen


class CalendarItemInspector(VerticalScroll):
    """Right-hand inspector displaying item metadata, overlays, links, and valid actions."""

    def __init__(
        self,
        item: CalendarViewItemResponse | None = None,
        *,
        annotations: Sequence[CalendarAnnotationResponse] = (),
        timezone: str = "UTC",
        id: str | None = "calendar-inspector",
        classes: str | None = None,
    ) -> None:
        super().__init__(id=id, classes=classes)
        self._item = item
        self._annotations: list[CalendarAnnotationResponse] = list(annotations)
        self._timezone = timezone or "UTC"
        self._rendered_item_id: str | None = item.id if item is not None else None

    @property
    def item(self) -> CalendarViewItemResponse | None:
        return self._item

    def compose(self) -> ComposeResult:
        item = self._item
        if item is None:
            yield Static(
                "Select an item to inspect its details.",
                id="calendar-inspector-empty",
                classes="status-label",
                markup=False,
            )
            return

        yield Static(
            item.title,
            id="calendar-inspector-title",
            classes="section-header",
            markup=False,
        )
        yield CalendarOwnershipBadge.from_item(item, id="calendar-inspector-badge")

        editable = is_item_editable(item)
        if not editable:
            reason = item.read_only_reason or item.source_owner
            if item.source_owner == "provider":
                notice = "Provider-owned item (read-only)."
            elif item.source_owner == "linked_projection":
                notice = "Scheduled Tasks projection (read-only; open in Schedules)."
            else:
                notice = f"Read-only ({reason})."
            yield Static(
                notice,
                id="calendar-inspector-readonly-note",
                classes="calendar-readonly-field status-label",
                markup=False,
            )
        elif is_occurrence_edit_locked(item):
            yield Static(
                "Recurring occurrence: time/kind edits locked; text/tags update series.",
                id="calendar-inspector-occurrence-note",
                classes="calendar-warning-banner",
                markup=False,
            )

        yield Label("Details", classes="form-label", markup=False)
        yield Static(
            self._build_meta_text(item),
            id="calendar-inspector-meta",
            classes="ds-panel",
            markup=False,
        )

        yield Label("Tags", classes="form-label", markup=False)
        yield Static(
            ", ".join(item.local_tags) if item.local_tags else "None",
            id="calendar-inspector-tags",
            markup=False,
        )

        yield Label("Annotations", classes="form-label", markup=False)
        active_annotations = [ann for ann in self._annotations if ann.deleted_at is None]
        if not active_annotations:
            yield Static(
                "No annotations",
                id="calendar-inspector-no-annotations",
                classes="status-label",
                markup=False,
            )
        else:
            for ann in active_annotations:
                tag_suffix = (
                    " [" + ", ".join(ann.tags) + "]" if ann.tags else ""
                )
                yield Static(
                    f"{ann.body}{tag_suffix}",
                    classes="ds-event-row",
                    markup=False,
                )

        yield Label("Links", classes="form-label", markup=False)
        collected_links: list[Any] = []
        if item.link is not None:
            collected_links.append(item.link)
        collected_links.extend(item.links)
        if not collected_links:
            yield Static(
                "No links",
                id="calendar-inspector-no-links",
                classes="status-label",
                markup=False,
            )
        else:
            for lnk in collected_links:
                safe = resolve_internal_link_target(item, lnk) is not None
                label = getattr(lnk, "label", None) or getattr(lnk, "target_id", "")
                target_type = getattr(lnk, "target_type", "unknown")
                target_id = getattr(lnk, "target_id", "")
                safety_note = "" if safe else " (blocked external/unsupported target)"
                yield Static(
                    f"{label} [{target_type}:{target_id}]{safety_note}",
                    classes="ds-event-row",
                    markup=False,
                )

        yield Label("Actions", classes="form-label", markup=False)
        can_overlay = item.calendar_item_id is not None
        has_safe_link = resolve_internal_link_target(item) is not None
        enabled_map = {
            "edit_item": editable,
            "delete_item": editable,
            "copy_item": can_overlay,
            "create_reminder": can_overlay,
            "edit_tags": can_overlay,
            "add_annotation": can_overlay,
            "manage_links": can_overlay,
            "open_linked": has_safe_link,
        }
        with Vertical(classes="button-group"):
            for row in _INSPECTOR_ACTION_BUTTONS:
                with Horizontal(classes="h-auto"):
                    for btn_id, btn_label, action_name in row:
                        yield Button(
                            Content(btn_label),
                            id=btn_id,
                            classes="action-button",
                            disabled=not enabled_map[action_name],
                        )

    def _build_meta_text(self, item: CalendarViewItemResponse) -> str:
        lines = [
            f"Kind: {item.kind} | Status: {item.status or '-'}",
            f"When: {format_item_time_label(item, self._timezone) or '-'} ({self._timezone})",
        ]
        if item.start_at:
            lines.append(f"Start: {item.start_at}")
        if item.end_at:
            lines.append(f"End: {item.end_at}")
        if item.due_at:
            lines.append(f"Due: {item.due_at}")
        lines.append(f"All day: {'Yes' if item.all_day else 'No'}")
        if item.location:
            lines.append(f"Location: {item.location}")
        if item.description:
            lines.append(f"Description: {item.description}")
        return "\n".join(lines)

    def update_item(
        self,
        item: CalendarViewItemResponse | None,
        *,
        annotations: Sequence[CalendarAnnotationResponse] = (),
        timezone: str | None = None,
    ) -> None:
        """Update inspected item, annotations, and action availability."""
        self._item = item
        self._annotations = list(annotations)
        if timezone is not None:
            self._timezone = timezone or "UTC"
        next_id = item.id if item is not None else None
        id_changed = next_id != self._rendered_item_id
        self._rendered_item_id = next_id
        if self.is_mounted:
            self.refresh(recompose=True)
            if id_changed:
                self.scroll_home(animate=False)

    @on(Button.Pressed)
    def _on_action_button_pressed(self, event: Button.Pressed) -> None:
        btn_id = event.button.id
        if not btn_id:
            return
        for row in _INSPECTOR_ACTION_BUTTONS:
            for candidate_id, _, action_name in row:
                if candidate_id == btn_id:
                    event.stop()
                    self.post_message(
                        ItemActionRequested(
                            action=action_name,
                            item_id=self._item.id if self._item is not None else None,
                        )
                    )
                    return
