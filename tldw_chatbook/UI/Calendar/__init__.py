"""Calendar UI package: pure view-models, widgets, modals, sync view, and screen."""

from __future__ import annotations

from tldw_chatbook.UI.Calendar.calendar_models import (
    CalendarFilterState,
    CalendarSnapshot,
    CalendarViewMode,
    build_week_buckets,
    filter_calendar_items,
    format_item_time_label,
    group_items_by_day,
    is_item_editable,
    is_occurrence_edit_locked,
    ownership_badge_info,
    resolve_internal_link_target,
)
from tldw_chatbook.UI.Calendar.calendar_screen import CalendarScreen
from tldw_chatbook.UI.Calendar.calendar_widgets import (
    CalendarAgendaView,
    CalendarFilterRail,
    CalendarItemInspector,
    CalendarOwnershipBadge,
    CalendarWeekView,
    FilterChanged,
    ItemActionRequested,
    ItemSelected,
    NewCalendarRequested,
)

__all__ = [
    "CalendarAgendaView",
    "CalendarFilterRail",
    "CalendarFilterState",
    "CalendarItemInspector",
    "CalendarOwnershipBadge",
    "CalendarScreen",
    "CalendarSnapshot",
    "CalendarViewMode",
    "CalendarWeekView",
    "FilterChanged",
    "ItemActionRequested",
    "ItemSelected",
    "NewCalendarRequested",
    "build_week_buckets",
    "filter_calendar_items",
    "format_item_time_label",
    "group_items_by_day",
    "is_item_editable",
    "is_occurrence_edit_locked",
    "ownership_badge_info",
    "resolve_internal_link_target",
]
