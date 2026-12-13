"""Calendar interoperability package for local storage, server API, and TUI views."""

from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    "CalendarBackend": (".calendar_scope_service", "CalendarBackend"),
    "CalendarScopeService": (".calendar_scope_service", "CalendarScopeService"),
    "LocalCalendarDB": (".local_calendar_db", "LocalCalendarDB"),
    "LocalCalendarService": (".local_calendar_service", "LocalCalendarService"),
    "ServerCalendarService": (".server_calendar_service", "ServerCalendarService"),
}

__all__ = [
    "CalendarBackend",
    "CalendarScopeService",
    "LocalCalendarDB",
    "LocalCalendarService",
    "ServerCalendarService",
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
