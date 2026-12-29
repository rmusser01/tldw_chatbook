"""Lazily-imported view composition, rendering, and action-gating helpers for CalendarScreen.

Kept in a separate module so importing ``CalendarScreen`` during the background
screen-module pre-import pass stays small and defers DOM composition, rendering,
and action-gating payload until the user opens Calendar.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import date, timedelta
from typing import TYPE_CHECKING, Any

from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalGroup
from textual.css.query import NoMatches, QueryError
from textual.widgets import Button, Checkbox, Input, Select, Static

if TYPE_CHECKING:
    from tldw_chatbook.UI.Calendar.calendar_models import CalendarSnapshot
    from tldw_chatbook.UI.Calendar.calendar_screen import CalendarScreen
    from tldw_chatbook.UI.Calendar.calendar_widgets import (
        FilterChanged,
        ItemActionRequested,
    )
    from tldw_chatbook.tldw_api.calendar_schemas import CalendarViewItemResponse

#: Sentinel returned by ``check_action`` to signal fallthrough to ``super().check_action``.
UNHANDLED_ACTION = object()

_ITEM_VIEW_MODES: frozenset[str] = frozenset(
    {"agenda", "week", "month", "day", "free_busy"}
)
_ALL_VIEW_MODES: frozenset[str] = _ITEM_VIEW_MODES | {"sync"}

_INPUT_BLOCKED_ACTIONS: frozenset[str] = frozenset(
    {
        "select_next_item",
        "select_prev_item",
        "prev_day_column",
        "next_day_column",
        "prev_window",
        "next_window",
        "jump_today",
        "drill_into_day",
        "set_view",
        "toggle_filter_rail",
        "toggle_inspector",
        "focus_filter",
        "refresh_calendar",
        "switch_source",
        "new_item",
        "new_calendar",
        "edit_item",
        "delete_item",
        "copy_item",
        "add_annotation",
        "edit_tags",
        "manage_links",
        "create_reminder",
        "open_linked",
    }
)


# -- compose -----------------------------------------------------------------


def compose_content(screen: CalendarScreen) -> ComposeResult:
    """Compose the CalendarScreen toolbar, banners, filter rail, main pane, and inspector."""
    from tldw_chatbook.UI.Calendar.calendar_extended_views import (
        CalendarDayView,
        CalendarFreeBusyView,
        CalendarMonthView,
    )
    from tldw_chatbook.UI.Calendar.calendar_screen import _CalendarMainPane
    from tldw_chatbook.UI.Calendar.calendar_sync_view import CalendarSyncView
    from tldw_chatbook.UI.Calendar.calendar_widgets import (
        CalendarAgendaView,
        CalendarFilterRail,
        CalendarItemInspector,
        CalendarWeekView,
    )

    with Vertical(id="calendar-root"):
        with Vertical(id="calendar-header", classes="ds-toolbar h-auto"):
            with Horizontal(id="calendar-header-top", classes="calendar-header-row"):
                yield Static(
                    "Calendar",
                    id="calendar-header-title",
                    classes="w-auto calendar-header-title",
                    markup=False,
                )
                yield Static(
                    "Local",
                    id="calendar-source-badge",
                    classes="ds-status-badge calendar-badge-local",
                    markup=False,
                )
                yield Static(
                    "",
                    id="calendar-range-label",
                    classes="w-fill status-label",
                    markup=False,
                )
                yield Button(
                    "Source",
                    id="calendar-btn-source",
                    compact=True,
                    classes="calendar-toolbar-btn",
                )
                yield Button(
                    "+ Item",
                    id="calendar-btn-new-item",
                    variant="primary",
                    compact=True,
                    classes="calendar-toolbar-btn",
                )
                yield Button(
                    "Refresh",
                    id="calendar-btn-refresh",
                    compact=True,
                    classes="calendar-toolbar-btn calendar-toolbar-btn-last",
                )
            with Horizontal(id="calendar-header-views", classes="calendar-header-row"):
                yield Button(
                    "Agenda",
                    id="calendar-btn-agenda",
                    variant="primary",
                    compact=True,
                    classes="calendar-toolbar-btn",
                )
                yield Button(
                    "Week",
                    id="calendar-btn-week",
                    compact=True,
                    classes="calendar-toolbar-btn",
                )
                yield Button(
                    "Month",
                    id="calendar-btn-month",
                    compact=True,
                    classes="calendar-toolbar-btn",
                )
                yield Button(
                    "Day",
                    id="calendar-btn-day",
                    compact=True,
                    classes="calendar-toolbar-btn",
                )
                yield Button(
                    "Free",
                    id="calendar-btn-free-busy",
                    compact=True,
                    classes="calendar-toolbar-btn",
                )
                yield Button(
                    "Sync",
                    id="calendar-btn-sync",
                    compact=True,
                    classes="calendar-toolbar-btn",
                )
                yield Button(
                    "<",
                    id="calendar-btn-prev",
                    compact=True,
                    classes="calendar-toolbar-btn",
                )
                yield Button(
                    "Today",
                    id="calendar-btn-today",
                    compact=True,
                    classes="calendar-toolbar-btn",
                )
                yield Button(
                    ">",
                    id="calendar-btn-next",
                    compact=True,
                    classes="calendar-toolbar-btn calendar-toolbar-btn-last",
                )

        with VerticalGroup(
            id="calendar-recovery-callout",
            classes="ds-recovery-callout calendar-pane-hidden",
        ):
            yield Static("", id="calendar-recovery-text", markup=False)
            yield Button(
                "Switch to Local mode",
                id="calendar-recovery-local-btn",
                classes="action-button",
            )

        yield Static(
            "",
            id="calendar-partial-banner",
            classes="calendar-warning-banner calendar-pane-hidden",
            markup=False,
        )

        with Horizontal(id="calendar-body"):
            yield CalendarFilterRail(id="calendar-filter-rail")
            with _CalendarMainPane(id="calendar-main-pane"):
                yield CalendarAgendaView(
                    id="calendar-agenda-view", timezone=screen._timezone
                )
                yield CalendarWeekView(
                    week_start=screen._week_start(),
                    timezone=screen._timezone,
                    id="calendar-week-view",
                    classes="calendar-pane-hidden",
                )
                yield CalendarMonthView(
                    anchor_date=screen._anchor_date,
                    timezone=screen._timezone,
                    id="calendar-month-view",
                    classes="calendar-pane-hidden",
                )
                yield CalendarDayView(
                    day=screen._anchor_date,
                    timezone=screen._timezone,
                    id="calendar-day-view",
                    classes="calendar-pane-hidden",
                )
                yield CalendarFreeBusyView(
                    week_start=screen._week_start(),
                    timezone=screen._timezone,
                    id="calendar-free-busy-view",
                    classes="calendar-pane-hidden",
                )
                yield CalendarSyncView(
                    source_mode=screen._effective_source_mode(),
                    auto_sync_on_open=screen._auto_sync_on_open,
                    id="calendar-sync-view",
                    classes="calendar-pane-hidden",
                )
            yield CalendarItemInspector(
                id="calendar-inspector", timezone=screen._timezone
            )


# -- snapshot application & DOM rendering ------------------------------------


def apply_snapshot(screen: CalendarScreen, snapshot: CalendarSnapshot) -> None:
    """Apply a freshly loaded CalendarSnapshot to screen state and DOM."""
    from tldw_chatbook.UI.Calendar.calendar_models import filter_calendar_items
    from tldw_chatbook.UI.Calendar.calendar_screen import (
        _ROUTE_DISABLED_RECOVERY_MESSAGE,
    )

    screen._snapshot = snapshot
    screen._calendars = list(snapshot.calendars)
    screen._capabilities = [dict(cap) for cap in snapshot.capabilities]
    screen._visible_items = filter_calendar_items(
        snapshot.items, screen._filter_state
    )
    screen._resolve_reselection()
    if screen._route_disabled:
        screen._render_recovery_callout(_ROUTE_DISABLED_RECOVERY_MESSAGE)
    elif snapshot.error_message:
        screen._render_recovery_callout(snapshot.error_message)
    else:
        screen._hide_recovery_callout()

    screen._sync_partial_banner(snapshot.partial, snapshot.warnings)
    screen._sync_header()
    screen._sync_views_and_inspector()
    screen._sync_pane_visibility()
    screen._sync_footer_shortcuts()


def resolve_reselection(screen: CalendarScreen) -> None:
    """Choose the next selected item ID after a snapshot or filter update."""
    screen._reselect_follow_day = False
    target_item_id = screen._reselect_item_id
    target_cal_item_id = screen._reselect_calendar_item_id
    screen._reselect_item_id = None
    screen._reselect_calendar_item_id = None
    if target_item_id is not None and any(
        i.id == target_item_id for i in screen._visible_items
    ):
        screen._selected_item_id = target_item_id
        screen._reselect_follow_day = True
        return
    if target_cal_item_id is not None:
        matched = next(
            (
                i
                for i in screen._visible_items
                if i.calendar_item_id == target_cal_item_id
            ),
            None,
        )
        if matched is not None:
            screen._selected_item_id = matched.id
            screen._reselect_follow_day = True
            return
    if screen._selected_item_id is not None and any(
        i.id == screen._selected_item_id for i in screen._visible_items
    ):
        return
    screen._selected_item_id = (
        screen._visible_items[0].id if screen._visible_items else None
    )


def handle_route_disabled(screen: CalendarScreen, detail: str) -> None:
    """Clear server data and surface the explicit route-disabled recovery callout."""
    from tldw_chatbook.UI.Calendar.calendar_screen import (
        _ROUTE_DISABLED_RECOVERY_MESSAGE,
    )

    screen._route_disabled = True
    screen._last_error = detail or _ROUTE_DISABLED_RECOVERY_MESSAGE
    screen._calendars = []
    screen._visible_items = []
    screen._selected_item_id = None
    screen._selected_annotations = []
    screen._sync_accounts = []
    screen._sync_bindings = []
    screen._sync_events = []
    screen._render_recovery_callout(_ROUTE_DISABLED_RECOVERY_MESSAGE)
    screen._sync_partial_banner(False, ())
    screen._sync_header()
    screen._sync_views_and_inspector()
    screen._sync_pane_visibility()
    screen._sync_footer_shortcuts()


def render_error_state(screen: CalendarScreen, message: str) -> None:
    """Show an error recovery callout and refresh header/footer affordances."""
    screen._render_recovery_callout(message)
    screen._sync_header()
    screen._sync_footer_shortcuts()


def render_recovery_callout(screen: CalendarScreen, message: str) -> None:
    """Display the recovery callout banner with an optional Local fallback button."""
    if not screen.is_mounted:
        return
    try:
        callout = screen.query_one("#calendar-recovery-callout", VerticalGroup)
        text_widget = screen.query_one("#calendar-recovery-text", Static)
        local_btn = screen.query_one("#calendar-recovery-local-btn", Button)
    except (NoMatches, QueryError):
        return
    text_widget.update(message)
    callout.remove_class("calendar-pane-hidden")
    callout.display = True
    scope = screen._get_scope_service()
    can_switch_local = (
        screen._effective_source_mode() == "server"
        and scope is not None
        and getattr(scope, "local_service", None) is not None
    )
    local_btn.display = can_switch_local


def hide_recovery_callout(screen: CalendarScreen) -> None:
    """Hide the recovery callout banner."""
    if not screen.is_mounted:
        return
    try:
        callout = screen.query_one("#calendar-recovery-callout", VerticalGroup)
    except (NoMatches, QueryError):
        return
    callout.add_class("calendar-pane-hidden")
    callout.display = False


def sync_partial_banner(
    screen: CalendarScreen, partial: bool, warnings: Any
) -> None:
    """Show or hide the partial-view/warning banner."""
    if not screen.is_mounted:
        return
    try:
        banner = screen.query_one("#calendar-partial-banner", Static)
    except (NoMatches, QueryError):
        return
    warning_list = [str(w).strip() for w in (warnings or ()) if str(w).strip()]
    if partial or warning_list:
        prefix = "Partial view: " if partial else "Warning: "
        banner.update(prefix + "; ".join(warning_list or ["Some sources degraded."]))
        banner.remove_class("calendar-pane-hidden")
        banner.display = True
    else:
        banner.update("")
        banner.add_class("calendar-pane-hidden")
        banner.display = False


def sync_header(screen: CalendarScreen) -> None:
    """Synchronize source badge, range label, and toolbar button states."""
    if not screen.is_mounted:
        return
    from tldw_chatbook.UI.Calendar.calendar_screen import _AGENDA_WINDOW_DAYS

    mode = screen._effective_source_mode()
    try:
        badge = screen.query_one("#calendar-source-badge", Static)
        badge.update("Server" if mode == "server" else "Local")
        badge.set_class(mode == "local", "calendar-badge-local")
        badge.set_class(mode == "server", "calendar-badge-provider")

        range_label = screen.query_one("#calendar-range-label", Static)
        week_start = screen._week_start()
        if screen._view_mode == "sync":
            range_label.update(
                f"External CalDAV Sync · {'Server' if mode == 'server' else 'Local'}"
            )
        elif screen._view_mode == "week":
            week_end = week_start + timedelta(days=6)
            range_label.update(
                f"Week · {week_start.isoformat()} .. {week_end.isoformat()} ({screen._timezone})"
            )
        elif screen._view_mode == "month":
            range_label.update(
                f"Month · {screen._anchor_date.strftime('%Y-%m')} ({screen._timezone})"
            )
        elif screen._view_mode == "day":
            range_label.update(
                f"Day · {screen._anchor_date.strftime('%a %Y-%m-%d')} ({screen._timezone})"
            )
        elif screen._view_mode == "free_busy":
            week_end = week_start + timedelta(days=6)
            range_label.update(
                f"Free-busy · {week_start.isoformat()} .. {week_end.isoformat()} ({screen._timezone})"
            )
        else:
            agenda_end = week_start + timedelta(days=_AGENDA_WINDOW_DAYS - 1)
            range_label.update(
                f"Agenda · {week_start.isoformat()} .. {agenda_end.isoformat()} ({screen._timezone})"
            )

        btn_map = {
            "agenda": "#calendar-btn-agenda",
            "week": "#calendar-btn-week",
            "month": "#calendar-btn-month",
            "day": "#calendar-btn-day",
            "free_busy": "#calendar-btn-free-busy",
            "sync": "#calendar-btn-sync",
        }
        for v_mode, sel in btn_map.items():
            btn = screen.query_one(sel, Button)
            btn.variant = "primary" if screen._view_mode == v_mode else "default"

        src_btn = screen.query_one("#calendar-btn-source", Button)
        server_ok = screen._is_server_configured()
        src_btn.disabled = not server_ok
        src_btn.display = server_ok
        src_btn.label = "Local" if mode == "server" else "Server"

        nav_disabled = (
            screen._view_mode not in _ITEM_VIEW_MODES or screen._route_disabled
        )
        for nav_sel in (
            "#calendar-btn-prev",
            "#calendar-btn-today",
            "#calendar-btn-next",
        ):
            screen.query_one(nav_sel, Button).disabled = nav_disabled
        screen.query_one("#calendar-btn-new-item", Button).disabled = (
            nav_disabled or not screen._has_active_backend()
        )
    except (NoMatches, QueryError):
        pass


def sync_pane_visibility(screen: CalendarScreen) -> None:
    """Toggle visibility of filter rail, all Calendar views, and inspector."""
    if not screen.is_mounted:
        return
    from tldw_chatbook.UI.Calendar.calendar_extended_views import (
        CalendarDayView,
        CalendarFreeBusyView,
        CalendarMonthView,
    )
    from tldw_chatbook.UI.Calendar.calendar_sync_view import CalendarSyncView
    from tldw_chatbook.UI.Calendar.calendar_widgets import (
        CalendarAgendaView,
        CalendarFilterRail,
        CalendarItemInspector,
        CalendarWeekView,
    )

    is_sync = screen._view_mode == "sync"
    show_rail = screen._filter_rail_open and not is_sync
    show_inspector = screen._inspector_open and not is_sync

    try:
        rail = screen.query_one("#calendar-filter-rail", CalendarFilterRail)
        rail.set_class(not show_rail, "calendar-pane-hidden")
        rail.display = show_rail

        inspector = screen.query_one("#calendar-inspector", CalendarItemInspector)
        inspector.set_class(not show_inspector, "calendar-pane-hidden")
        inspector.display = show_inspector

        agenda = screen.query_one("#calendar-agenda-view", CalendarAgendaView)
        agenda.set_class(screen._view_mode != "agenda", "calendar-pane-hidden")
        agenda.display = screen._view_mode == "agenda"

        week = screen.query_one("#calendar-week-view", CalendarWeekView)
        week.set_class(screen._view_mode != "week", "calendar-pane-hidden")
        week.display = screen._view_mode == "week"

        month = screen.query_one("#calendar-month-view", CalendarMonthView)
        month.set_class(screen._view_mode != "month", "calendar-pane-hidden")
        month.display = screen._view_mode == "month"

        day_view = screen.query_one("#calendar-day-view", CalendarDayView)
        day_view.set_class(screen._view_mode != "day", "calendar-pane-hidden")
        day_view.display = screen._view_mode == "day"

        free_busy = screen.query_one("#calendar-free-busy-view", CalendarFreeBusyView)
        free_busy.set_class(screen._view_mode != "free_busy", "calendar-pane-hidden")
        free_busy.display = screen._view_mode == "free_busy"

        sync_view = screen.query_one("#calendar-sync-view", CalendarSyncView)
        sync_view.set_class(not is_sync, "calendar-pane-hidden")
        sync_view.display = is_sync
    except (NoMatches, QueryError):
        pass


def sync_views_and_inspector(screen: CalendarScreen) -> None:
    """Push current calendars, visible items, and sync state into child widgets."""
    if not screen.is_mounted:
        return
    from tldw_chatbook.UI.Calendar.calendar_extended_views import (
        CalendarDayView,
        CalendarFreeBusyView,
        CalendarMonthView,
    )
    from tldw_chatbook.UI.Calendar.calendar_sync_view import CalendarSyncView
    from tldw_chatbook.UI.Calendar.calendar_widgets import (
        CalendarAgendaView,
        CalendarFilterRail,
        CalendarWeekView,
    )

    try:
        rail = screen.query_one("#calendar-filter-rail", CalendarFilterRail)
        rail.update_state(screen._calendars, screen._filter_state)

        follow_selected = bool(getattr(screen, "_reselect_follow_day", False))
        screen._reselect_follow_day = False

        if screen._view_mode == "agenda":
            agenda = screen.query_one("#calendar-agenda-view", CalendarAgendaView)
            agenda.update_items(
                screen._visible_items,
                timezone=screen._timezone,
                selected_item_id=screen._selected_item_id,
            )
            screen._selected_item_id = agenda.selected_item_id
        elif screen._view_mode == "week":
            week = screen.query_one("#calendar-week-view", CalendarWeekView)
            week.update_items(
                screen._week_start(),
                screen._visible_items,
                timezone=screen._timezone,
                selected_item_id=screen._selected_item_id,
            )
            screen._selected_item_id = week.selected_item_id
        elif screen._view_mode == "month":
            month = screen.query_one("#calendar-month-view", CalendarMonthView)
            month.update_items(
                screen._anchor_date,
                screen._visible_items,
                timezone=screen._timezone,
                selected_item_id=screen._selected_item_id,
                follow_selected=follow_selected,
            )
            if month.focused_day != screen._anchor_date:
                screen._anchor_date = month.focused_day
                screen._sync_header()
            screen._selected_item_id = month.selected_item_id
        elif screen._view_mode == "day":
            day_view = screen.query_one("#calendar-day-view", CalendarDayView)
            day_view.update_items(
                screen._anchor_date,
                screen._visible_items,
                timezone=screen._timezone,
                selected_item_id=screen._selected_item_id,
            )
            screen._selected_item_id = day_view.selected_item_id
        elif screen._view_mode == "free_busy":
            free_busy = screen.query_one(
                "#calendar-free-busy-view", CalendarFreeBusyView
            )
            free_busy.update_items(
                screen._week_start(),
                screen._visible_items,
                timezone=screen._timezone,
                selected_item_id=screen._selected_item_id,
            )
            screen._selected_item_id = free_busy.selected_item_id
        elif screen._view_mode == "sync":
            sync_view = screen.query_one("#calendar-sync-view", CalendarSyncView)
            sync_view.update_state(
                source_mode=screen._effective_source_mode(),
                accounts=screen._sync_accounts,
                bindings=screen._sync_bindings,
                sync_events=screen._sync_events,
                discovered_by_account=screen._discovered_by_account,
                capabilities=screen._capabilities,
                auto_sync_on_open=screen._auto_sync_on_open,
            )
        screen._update_inspector(load_annotations=True)
    except (NoMatches, QueryError):
        pass


def selected_item(screen: CalendarScreen) -> CalendarViewItemResponse | None:
    """Return the currently selected visible CalendarViewItemResponse, if any."""
    if screen._selected_item_id is None:
        return None
    for item in screen._visible_items:
        if item.id == screen._selected_item_id:
            return item
    return None


def select_item(
    screen: CalendarScreen,
    item_id: str | None,
    *,
    load_annotations: bool = True,
) -> None:
    """Update item selection across all item views, inspector, and footer."""
    previous_id = screen._selected_item_id
    screen._selected_item_id = item_id
    if item_id != previous_id:
        screen._selected_annotations = []
    if screen.is_mounted:
        from tldw_chatbook.UI.Calendar.calendar_extended_views import (
            CalendarDayView,
            CalendarFreeBusyView,
            CalendarMonthView,
        )
        from tldw_chatbook.UI.Calendar.calendar_widgets import (
            CalendarAgendaView,
            CalendarWeekView,
        )

        try:
            if screen._view_mode == "agenda":
                screen.query_one(
                    "#calendar-agenda-view", CalendarAgendaView
                ).select_item(item_id, emit=False)
            elif screen._view_mode == "week":
                screen.query_one(
                    "#calendar-week-view", CalendarWeekView
                ).select_item(item_id, emit=False)
            elif screen._view_mode == "month":
                screen.query_one(
                    "#calendar-month-view", CalendarMonthView
                ).select_item(item_id, emit=False)
            elif screen._view_mode == "day":
                screen.query_one(
                    "#calendar-day-view", CalendarDayView
                ).select_item(item_id, emit=False)
            elif screen._view_mode == "free_busy":
                screen.query_one(
                    "#calendar-free-busy-view", CalendarFreeBusyView
                ).select_item(item_id, emit=False)
        except (NoMatches, QueryError):
            pass
    screen._update_inspector(load_annotations=load_annotations)
    screen._sync_footer_shortcuts()


def update_inspector(
    screen: CalendarScreen, *, load_annotations: bool = False
) -> None:
    """Refresh the Item Inspector widget and optionally fetch annotations."""
    if not screen.is_mounted:
        return
    item = screen._selected_item()
    if item is None or item.calendar_item_id is None:
        screen._selected_annotations = []
    from tldw_chatbook.UI.Calendar.calendar_widgets import CalendarItemInspector

    try:
        inspector = screen.query_one("#calendar-inspector", CalendarItemInspector)
        inspector.update_item(
            item,
            annotations=screen._selected_annotations,
            timezone=screen._timezone,
        )
    except (NoMatches, QueryError):
        pass
    if load_annotations and item is not None and item.calendar_item_id is not None:
        screen._load_annotations_worker(item.id, item.calendar_item_id)


def sync_footer_shortcuts(screen: CalendarScreen) -> None:
    """Publish truthful ``check_action``-gated footer shortcuts (ADR-299)."""
    from tldw_chatbook.UI.Calendar.calendar_screen import _CALENDAR_SHORTCUT_SPECS

    shortcuts = tuple(
        (key, label, bool(screen.check_action(action_name, ())))
        for key, label, action_name in _CALENDAR_SHORTCUT_SPECS
    )
    screen.register_footer_shortcuts(source="calendar", shortcuts=shortcuts)


# -- check_action (ADR-299 truthful footer & binding gating) -----------------


def check_action(
    screen: CalendarScreen, action: str, parameters: tuple[object, ...]
) -> bool | None | object:
    """Evaluate Calendar-specific action gating; return ``UNHANDLED_ACTION`` to delegate."""
    del parameters
    focused = screen._safe_focused()
    if isinstance(focused, Input):
        if action == "focus_main_pane":
            return True
        if action in _INPUT_BLOCKED_ACTIONS:
            return False

    if action == "drill_into_day":
        return (
            screen._view_mode == "month"
            and not screen._route_disabled
            and not any(
                isinstance(widget, (Input, Button, Select, Checkbox))
                for widget in (focused, *getattr(focused, "ancestors", ()))
            )
        )
    if action in {"refresh_calendar", "focus_main_pane", "set_view"}:
        return True
    if action == "switch_source":
        return screen._is_server_configured()
    if action in {"toggle_filter_rail", "toggle_inspector", "focus_filter"}:
        return screen._view_mode in _ITEM_VIEW_MODES
    if action in {"prev_day_column", "next_day_column"}:
        return (
            screen._view_mode in {"week", "month", "day", "free_busy"}
            and not screen._route_disabled
        )
    if action in {"prev_window", "next_window", "jump_today"}:
        return screen._view_mode in _ITEM_VIEW_MODES and not screen._route_disabled
    if action in {"select_next_item", "select_prev_item"}:
        return (
            screen._view_mode in _ITEM_VIEW_MODES
            and not screen._route_disabled
            and bool(screen._visible_items)
        )
    if action == "new_calendar":
        return not screen._route_disabled and screen._has_active_backend()
    if action == "new_item":
        return (
            screen._view_mode in _ITEM_VIEW_MODES
            and not screen._route_disabled
            and screen._has_active_backend()
        )

    item = screen._selected_item()
    in_item_view = (
        screen._view_mode in _ITEM_VIEW_MODES and not screen._route_disabled
    )
    if action in {"edit_item", "delete_item"}:
        from tldw_chatbook.UI.Calendar.calendar_models import is_item_editable

        return (
            in_item_view
            and item is not None
            and item.calendar_item_id is not None
            and is_item_editable(item)
        )
    if action in {
        "copy_item",
        "add_annotation",
        "edit_tags",
        "manage_links",
        "create_reminder",
    }:
        return (
            in_item_view
            and item is not None
            and item.calendar_item_id is not None
        )
    if action == "open_linked":
        from tldw_chatbook.UI.Calendar.calendar_models import (
            resolve_internal_link_target,
        )

        return (
            in_item_view
            and item is not None
            and resolve_internal_link_target(item) is not None
        )
    return UNHANDLED_ACTION


# -- navigation & widget event helpers ---------------------------------------


def set_view(screen: CalendarScreen, mode: str) -> None:
    """Switch active view mode and refresh."""
    if mode not in _ALL_VIEW_MODES or screen._view_mode == mode:
        return
    from tldw_chatbook.UI.Calendar import calendar_screen_runtime

    screen._view_mode = mode  # type: ignore[assignment]
    calendar_screen_runtime.sync_responsive_panes(screen)
    screen._sync_header()
    screen._sync_pane_visibility()
    screen._sync_footer_shortcuts()
    screen.refresh_calendar()


def move_item_selection(screen: CalendarScreen, delta: int) -> None:
    """Move item selection up or down inside the active item view."""
    from tldw_chatbook.UI.Calendar.calendar_extended_views import (
        CalendarDayView,
        CalendarFreeBusyView,
        CalendarMonthView,
    )
    from tldw_chatbook.UI.Calendar.calendar_widgets import (
        CalendarAgendaView,
        CalendarWeekView,
    )

    if screen._view_mode == "agenda":
        screen.query_one("#calendar-agenda-view", CalendarAgendaView).move_selection(
            delta, emit=True
        )
    elif screen._view_mode == "week":
        screen.query_one("#calendar-week-view", CalendarWeekView).move_selection(
            delta, emit=True
        )
    elif screen._view_mode == "month":
        screen.query_one("#calendar-month-view", CalendarMonthView).move_selection(
            delta, emit=True
        )
    elif screen._view_mode == "day":
        screen.query_one("#calendar-day-view", CalendarDayView).move_selection(
            delta, emit=True
        )
    elif screen._view_mode == "free_busy":
        screen.query_one(
            "#calendar-free-busy-view", CalendarFreeBusyView
        ).move_selection(delta, emit=True)


def move_day_column(screen: CalendarScreen, delta: int) -> None:
    """Move the active day focus in Week, Month, Day, or Free-busy view."""
    if screen._route_disabled:
        return
    if screen._view_mode == "week":
        from tldw_chatbook.UI.Calendar.calendar_widgets import CalendarWeekView

        screen.query_one("#calendar-week-view", CalendarWeekView).move_day_column(
            delta, emit=True
        )
    elif screen._view_mode == "month":
        from tldw_chatbook.UI.Calendar.calendar_extended_views import CalendarMonthView

        month_view = screen.query_one("#calendar-month-view", CalendarMonthView)
        prev_day = month_view.focused_day
        next_day = month_view.move_day(delta)
        if next_day.year != prev_day.year or next_day.month != prev_day.month:
            screen._anchor_date = next_day
            screen._sync_header()
            screen.refresh_calendar()
    elif screen._view_mode == "day":
        screen._anchor_date += timedelta(days=delta)
        screen._sync_header()
        screen.refresh_calendar()
    elif screen._view_mode == "free_busy":
        from tldw_chatbook.UI.Calendar.calendar_extended_views import (
            CalendarFreeBusyView,
        )

        screen.query_one(
            "#calendar-free-busy-view", CalendarFreeBusyView
        ).move_day_column(delta, emit=True)


def step_window(screen: CalendarScreen, delta_days: int) -> None:
    """Shift the anchor date window forward or backward and refresh."""
    if screen._view_mode not in _ITEM_VIEW_MODES or screen._route_disabled:
        return
    if screen._view_mode == "month":
        from tldw_chatbook.UI.Calendar.calendar_models import shift_month

        direction = -1 if delta_days < 0 else 1
        screen._anchor_date = shift_month(screen._anchor_date, direction)
    elif screen._view_mode == "day":
        direction = -1 if delta_days < 0 else 1
        screen._anchor_date += timedelta(days=direction)
    else:
        screen._anchor_date += timedelta(days=delta_days)
    screen._sync_header()
    screen.refresh_calendar()


def jump_today(screen: CalendarScreen) -> None:
    """Reset the anchor date to today and refresh."""
    if screen._view_mode not in _ITEM_VIEW_MODES or screen._route_disabled:
        return
    screen._anchor_date = date.today()
    screen._sync_header()
    screen.refresh_calendar()


def drill_into_day(screen: CalendarScreen) -> None:
    """Open Day view for the currently focused Month cell."""
    if screen._view_mode != "month" or screen._route_disabled:
        return
    focused_day = screen._anchor_date
    if screen.is_mounted:
        from tldw_chatbook.UI.Calendar.calendar_extended_views import CalendarMonthView

        try:
            focused_day = screen.query_one(
                "#calendar-month-view", CalendarMonthView
            ).focused_day
        except (NoMatches, QueryError):
            pass
    screen._anchor_date = focused_day
    screen._view_mode = "day"
    screen._sync_header()
    screen._sync_pane_visibility()
    screen._sync_footer_shortcuts()
    screen.refresh_calendar()


def focus_filter(screen: CalendarScreen) -> None:
    """Open the filter rail if needed and focus the search input."""
    if screen._view_mode not in _ITEM_VIEW_MODES:
        return
    from tldw_chatbook.UI.Calendar.calendar_widgets import CalendarFilterRail

    if not screen._filter_rail_open:
        screen.filter_rail_open = True
    screen.query_one("#calendar-filter-rail", CalendarFilterRail).focus_search()
    screen._sync_footer_shortcuts()


def focus_main_pane(screen: CalendarScreen) -> None:
    """Focus ``#calendar-main-pane`` and refresh footer shortcuts."""
    if screen.is_mounted:
        screen.set_focus(
            screen.query_one("#calendar-main-pane"), scroll_visible=False
        )
        screen._sync_footer_shortcuts()


def handle_filter_changed(screen: CalendarScreen, event: FilterChanged) -> None:
    """Re-filter visible items in place when filter rail controls change."""
    from tldw_chatbook.UI.Calendar.calendar_models import filter_calendar_items

    event.stop()
    screen._filter_state = event.filter_state
    if screen._snapshot is not None:
        screen._visible_items = filter_calendar_items(
            screen._snapshot.items, screen._filter_state
        )
        screen._resolve_reselection()
        screen._sync_views_and_inspector()
        screen._sync_footer_shortcuts()


def handle_item_action_requested(
    screen: CalendarScreen, event: ItemActionRequested
) -> None:
    """Dispatch an item-scoped action button clicked in the inspector."""
    event.stop()
    if event.item_id is not None and event.item_id != screen._selected_item_id:
        screen._select_item(event.item_id, load_annotations=False)
    dispatch = {
        "edit_item": screen.action_edit_item,
        "delete_item": screen.action_delete_item,
        "copy_item": screen.action_copy_item,
        "create_reminder": screen.action_create_reminder,
        "edit_tags": screen.action_edit_tags,
        "add_annotation": screen.action_add_annotation,
        "manage_links": screen.action_manage_links,
        "open_linked": screen.action_open_linked,
    }
    handler = dispatch.get(event.action)
    if handler is not None:
        handler()


def handle_month_day_focused(screen: CalendarScreen, event: Any) -> None:
    """Update anchor date and item selection when a Month day cell is focused."""
    event.stop()
    prev_anchor = screen._anchor_date
    screen._anchor_date = event.day
    if event.day.year != prev_anchor.year or event.day.month != prev_anchor.month:
        screen._sync_header()
        screen.refresh_calendar()
        return
    screen._sync_header()
    screen._select_item(event.selected_item_id, load_annotations=True)


def handle_month_day_drill_requested(screen: CalendarScreen, event: Any) -> None:
    """Drill from a Month day cell directly into Day view on that date."""
    event.stop()
    if screen._route_disabled:
        return
    screen._anchor_date = event.day
    screen._view_mode = "day"
    screen._sync_header()
    screen._sync_pane_visibility()
    screen._sync_footer_shortcuts()
    screen.refresh_calendar()


def handle_free_busy_day_focused(screen: CalendarScreen, event: Any) -> None:
    """Sync item selection when a Free-busy day card receives focus."""
    event.stop()
    screen._select_item(event.selected_item_id, load_annotations=True)


def handle_header_button_pressed(
    screen: CalendarScreen, event: Button.Pressed
) -> None:
    """Dispatch toolbar and recovery-callout button presses."""
    btn_id = event.button.id
    if not btn_id:
        return
    handlers: dict[str, Callable[[], None]] = {
        "calendar-btn-agenda": lambda: screen.action_set_view("agenda"),
        "calendar-btn-week": lambda: screen.action_set_view("week"),
        "calendar-btn-month": lambda: screen.action_set_view("month"),
        "calendar-btn-day": lambda: screen.action_set_view("day"),
        "calendar-btn-free-busy": lambda: screen.action_set_view("free_busy"),
        "calendar-btn-sync": lambda: screen.action_set_view("sync"),
        "calendar-btn-prev": screen.action_prev_window,
        "calendar-btn-today": screen.action_jump_today,
        "calendar-btn-next": screen.action_next_window,
        "calendar-btn-source": screen.action_switch_source,
        "calendar-btn-new-item": screen.action_new_item,
        "calendar-btn-refresh": screen.action_refresh_calendar,
        "calendar-recovery-local-btn": lambda: screen._switch_source_worker(
            "local"
        ),
    }
    handler = handlers.get(btn_id)
    if handler is not None:
        event.stop()
        handler()
