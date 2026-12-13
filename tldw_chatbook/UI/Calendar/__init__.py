"""Calendar UI package: pure view-models, widgets, modals, sync view, and screen."""

from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    "CalendarAgendaView": (".calendar_widgets", "CalendarAgendaView"),
    "CalendarFilterRail": (".calendar_widgets", "CalendarFilterRail"),
    "CalendarFilterState": (".calendar_models", "CalendarFilterState"),
    "CalendarItemInspector": (".calendar_widgets", "CalendarItemInspector"),
    "CalendarOwnershipBadge": (".calendar_widgets", "CalendarOwnershipBadge"),
    "CalendarScreen": (".calendar_screen", "CalendarScreen"),
    "CalendarSnapshot": (".calendar_models", "CalendarSnapshot"),
    "CalendarViewMode": (".calendar_models", "CalendarViewMode"),
    "CalendarWeekView": (".calendar_widgets", "CalendarWeekView"),
    "FilterChanged": (".calendar_widgets", "FilterChanged"),
    "ItemActionRequested": (".calendar_widgets", "ItemActionRequested"),
    "ItemSelected": (".calendar_widgets", "ItemSelected"),
    "NewCalendarRequested": (".calendar_widgets", "NewCalendarRequested"),
    "build_week_buckets": (".calendar_models", "build_week_buckets"),
    "filter_calendar_items": (".calendar_models", "filter_calendar_items"),
    "format_item_time_label": (".calendar_models", "format_item_time_label"),
    "group_items_by_day": (".calendar_models", "group_items_by_day"),
    "is_item_editable": (".calendar_models", "is_item_editable"),
    "is_occurrence_edit_locked": (".calendar_models", "is_occurrence_edit_locked"),
    "ownership_badge_info": (".calendar_models", "ownership_badge_info"),
    "resolve_internal_link_target": (".calendar_models", "resolve_internal_link_target"),
}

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


def __getattr__(name: str) -> Any:
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module, symbol = _EXPORTS[name]
    value = getattr(import_module(module, __name__), symbol)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
