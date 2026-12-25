"""Calendar workbench screen (Agenda, Week, CalDAV Sync, and Inspector).

Heavy view rendering, runtime/state helpers, and async/CRUD/CalDAV sync flows
live in lazily-imported sibling modules (``calendar_screen_view``,
``calendar_screen_runtime``, ``calendar_screen_ops``, and
``calendar_screen_sync_ops``) so the background screen pre-import pass stays
lean (ADR-097).
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
from datetime import date, timedelta
from typing import TYPE_CHECKING, Any, ClassVar

from textual import events, on, work
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Vertical
from textual.events import Resize
from textual.widgets import Button

from tldw_chatbook.Constants import TAB_CALENDAR
from tldw_chatbook.UI.Navigation.base_app_screen import BaseAppScreen

if TYPE_CHECKING:
    from tldw_chatbook.UI.Calendar.calendar_models import (
        CalendarSnapshot,
        CalendarViewMode,
    )
    from tldw_chatbook.tldw_api.calendar_schemas import (
        CalendarAnnotationResponse,
        CalendarResponse,
        CalendarSyncEventResponse,
        CalendarViewItemResponse,
        ExternalCalendarAccountResponse,
        ExternalCalendarBindingResponse,
        ExternalCalendarDiscoveryItem,
    )

SnapshotLoader = Callable[[], Awaitable["CalendarSnapshot"]]

_NARROW_FILTER_COLLAPSE_WIDTH = 110
_GRID_VIEW_INSPECTOR_COLLAPSE_WIDTH = 130
_GRID_VIEW_MODES: frozenset[str] = frozenset({"month", "week"})
_AGENDA_WINDOW_DAYS = 14
_ROUTE_DISABLED_RECOVERY_MESSAGE = (
    "Server Calendar API is disabled (/api/v1/calendar returned 404). "
    "Enable `calendar` in `[API-Routes] enable` or switch to Local mode."
)

_CALENDAR_SHORTCUT_SPECS: tuple[tuple[str, str, str], ...] = (
    ("1-6", "view", "set_view"),
    ("enter", "open day", "drill_into_day"),
    ("j/k", "item", "select_next_item"),
    ("h/l", "day", "next_day_column"),
    ("[ / ]", "window", "next_window"),
    ("g", "today", "jump_today"),
    ("f", "rail", "toggle_filter_rail"),
    ("i", "inspector", "toggle_inspector"),
    ("/", "search", "focus_filter"),
    ("r", "refresh", "refresh_calendar"),
    ("s", "source", "switch_source"),
    ("n", "new", "new_item"),
    ("c", "new cal", "new_calendar"),
    ("e", "edit", "edit_item"),
    ("d", "delete", "delete_item"),
    ("y", "copy", "copy_item"),
    ("a", "annotate", "add_annotation"),
    ("t", "tags", "edit_tags"),
    ("u", "links", "manage_links"),
    ("m", "remind", "create_reminder"),
    ("o", "open link", "open_linked"),
)


def _runtime() -> Any:
    from tldw_chatbook.UI.Calendar import calendar_screen_runtime

    return calendar_screen_runtime


def _view() -> Any:
    from tldw_chatbook.UI.Calendar import calendar_screen_view

    return calendar_screen_view


def _ops() -> Any:
    from tldw_chatbook.UI.Calendar import calendar_screen_ops

    return calendar_screen_ops


def _sync_ops() -> Any:
    from tldw_chatbook.UI.Calendar import calendar_screen_sync_ops

    return calendar_screen_sync_ops


class _CalendarMainPane(Vertical):
    """Focusable main pane container holding Agenda, Week, and Sync views."""

    can_focus = True


class CalendarScreen(BaseAppScreen):
    """Unified Calendar destination supporting Agenda, Week, and CalDAV Sync views."""

    BINDINGS: ClassVar[list[Binding]] = [
        Binding("j", "select_next_item", "Next item", show=False),
        Binding("down", "select_next_item", "Next item", show=False),
        Binding("k", "select_prev_item", "Prev item", show=False),
        Binding("up", "select_prev_item", "Prev item", show=False),
        Binding("h", "prev_day_column", "Prev day", show=False),
        Binding("left", "prev_day_column", "Prev day", show=False),
        Binding("l", "next_day_column", "Next day", show=False),
        Binding("right", "next_day_column", "Next day", show=False),
        Binding("[", "prev_window", "Prev window"),
        Binding("]", "next_window", "Next window"),
        Binding("g", "jump_today", "Today"),
        Binding("1", "set_view('agenda')", "Agenda"),
        Binding("2", "set_view('week')", "Week"),
        Binding("3", "set_view('sync')", "Sync"),
        Binding("4", "set_view('month')", "Month"),
        Binding("5", "set_view('day')", "Day"),
        Binding("6", "set_view('free_busy')", "Free-busy"),
        Binding("enter", "drill_into_day", "Open day", show=False),
        Binding("f", "toggle_filter_rail", "Filter rail"),
        Binding("i", "toggle_inspector", "Inspector"),
        Binding("slash", "focus_filter", "Search", key_display="/"),
        Binding("r", "refresh_calendar", "Refresh"),
        Binding("s", "switch_source", "Switch source"),
        Binding("n", "new_item", "New item"),
        Binding("c", "new_calendar", "New calendar"),
        Binding("e", "edit_item", "Edit"),
        Binding("d", "delete_item", "Delete"),
        Binding("y", "copy_item", "Copy local"),
        Binding("a", "add_annotation", "Annotate"),
        Binding("t", "edit_tags", "Tags"),
        Binding("u", "manage_links", "Links"),
        Binding("m", "create_reminder", "Remind"),
        Binding("o", "open_linked", "Open linked"),
        Binding("escape", "focus_main_pane", "Back", show=False),
    ]

    def __init__(
        self,
        app_instance: Any | None = None,
        screen_name: str = TAB_CALENDAR,
        *,
        scope_service: Any | None = None,
        snapshot_loader: SnapshotLoader | None = None,
        initial_date: date | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(app_instance, screen_name, **kwargs)
        from tldw_chatbook.UI.Calendar.calendar_models import CalendarFilterState

        self._injected_scope_service = scope_service
        self.snapshot_loader = snapshot_loader
        self._view_mode: CalendarViewMode = "agenda"
        self._anchor_date: date = initial_date or date.today()
        self._timezone: str = self._default_timezone_name()
        self._filter_state = CalendarFilterState()
        self._filter_rail_open = True
        self._inspector_open = True
        self._inspector_user_toggled = False
        self._inspector_auto_collapsed_for_grid = False
        self._last_width = 0
        self._source_mode_override: str | None = None
        self._runtime_identity_key: tuple[str, str | None] | None = None
        self._snapshot: CalendarSnapshot | None = None
        self._calendars: list[CalendarResponse] = []
        self._visible_items: list[CalendarViewItemResponse] = []
        self._selected_item_id: str | None = None
        self._selected_annotations: list[CalendarAnnotationResponse] = []
        self._route_disabled = False
        self._last_error: str | None = None
        self._sync_accounts: list[ExternalCalendarAccountResponse] = []
        self._sync_bindings: list[ExternalCalendarBindingResponse] = []
        self._sync_events: list[CalendarSyncEventResponse] = []
        self._discovered_by_account: dict[
            int, list[ExternalCalendarDiscoveryItem]
        ] = {}
        self._capabilities: list[dict[str, Any]] = []
        self._auto_sync_on_open = False
        self._reselect_item_id: str | None = None
        self._reselect_calendar_item_id: int | None = None
        self._reselect_follow_day: bool = False

    # -- public properties & test helpers ------------------------------------

    @property
    def view_mode(self) -> CalendarViewMode:
        return self._view_mode

    @property
    def filter_rail_open(self) -> bool:
        return self._filter_rail_open

    @filter_rail_open.setter
    def filter_rail_open(self, value: bool) -> None:
        self._filter_rail_open = bool(value)
        if self.is_mounted:
            self._sync_pane_visibility()

    @property
    def inspector_open(self) -> bool:
        return self._inspector_open

    @inspector_open.setter
    def inspector_open(self, value: bool) -> None:
        self._inspector_open = bool(value)
        self._inspector_auto_collapsed_for_grid = False
        if self.is_mounted:
            self._sync_pane_visibility()

    @property
    def effective_source_mode(self) -> str:
        return self._effective_source_mode()

    def select_item_by_title(self, title: str) -> bool:
        """Select the first visible item matching ``title`` synchronously."""
        return _runtime().select_item_by_title(self, title)

    # -- compose & lifecycle -------------------------------------------------

    def compose_content(self) -> ComposeResult:
        yield from _view().compose_content(self)

    def on_mount(self) -> None:
        # Do not call super().on_mount(): BaseAppScreen.on_mount runs separately via Textual MRO.
        _runtime().on_mount(self)

    def on_resize(self, event: Resize) -> None:
        _runtime().on_resize(self, event)

    def on_screen_resume(self) -> None:
        _runtime().on_screen_resume(self)

    async def handle_runtime_backend_changed(self, runtime_backend: str) -> None:
        """Reset source-scoped UI state when global runtime source flips."""
        await _runtime().handle_runtime_backend_changed(self, runtime_backend)

    def on_runtime_source_changed(self, *_args: Any, **_kwargs: Any) -> None:
        """Handle runtime source notifications by resetting source-scoped state."""
        _runtime().on_runtime_source_changed(self)

    def save_state(self) -> dict[str, Any]:
        return _runtime().save_state(self)

    def restore_state(self, state: Mapping[str, Any]) -> None:
        _runtime().restore_state(self, state)

    def apply_navigation_context(self, context: Mapping[str, Any]) -> None:
        """Apply incoming navigation context (pre-mount or live)."""
        _runtime().apply_navigation_context(self, context)

    # -- service & runtime helpers -------------------------------------------

    def _safe_app(self) -> Any | None:
        try:
            return self.app
        except Exception:  # noqa: BLE001
            return None

    def _app_owner(self) -> Any | None:
        return self.app_instance or self._safe_app()

    def _get_scope_service(self) -> Any | None:
        if self._injected_scope_service is not None:
            return self._injected_scope_service
        owner = self._app_owner()
        return getattr(owner, "calendar_scope_service", None) if owner else None

    def _default_timezone_name(self) -> str:
        return _runtime().default_timezone_name()

    def _current_runtime_identity_key(self) -> tuple[str, str | None]:
        return _runtime().current_runtime_identity_key(self)

    def _is_server_configured(self) -> bool:
        return _runtime().is_server_configured(self)

    def _has_active_backend(self) -> bool:
        return _runtime().has_active_backend(self)

    def _effective_source_mode(self) -> str:
        return _runtime().effective_source_mode(self)

    def _resolve_server_base_url(self) -> str | None:
        return _runtime().resolve_server_base_url(self)

    def _reset_for_source_change(self, next_source: str) -> None:
        _runtime().reset_for_source_change(self, next_source)

    def _week_start(self) -> date:
        return self._anchor_date - timedelta(days=self._anchor_date.weekday())

    def _safe_focused(self) -> Any | None:
        try:
            return self.focused
        except Exception:  # noqa: BLE001
            return None

    def _focus_main_pane_if_unfocused(self) -> None:
        _runtime().focus_main_pane_if_unfocused(self)

    # -- data loading & rendering --------------------------------------------

    def refresh_calendar(self) -> None:
        """Schedule an exclusive refresh of calendar data or CalDAV sync state."""
        if self.is_mounted:
            self._load_snapshot_worker()

    @work(exclusive=True, group="calendar-refresh")
    async def _load_snapshot_worker(self) -> None:
        await _ops().run_load_snapshot(self)

    async def _default_snapshot_loader(self) -> Any:
        return await _ops().load_default_snapshot(self)

    def _apply_snapshot(self, snapshot: CalendarSnapshot) -> None:
        _view().apply_snapshot(self, snapshot)

    def _resolve_reselection(self) -> None:
        _view().resolve_reselection(self)

    def _handle_route_disabled(self, detail: str) -> None:
        _view().handle_route_disabled(self, detail)

    def _render_error_state(self, message: str) -> None:
        _view().render_error_state(self, message)

    def _render_recovery_callout(self, message: str) -> None:
        _view().render_recovery_callout(self, message)

    def _hide_recovery_callout(self) -> None:
        _view().hide_recovery_callout(self)

    def _sync_partial_banner(self, partial: bool, warnings: Any) -> None:
        _view().sync_partial_banner(self, partial, warnings)

    def _sync_header(self) -> None:
        _view().sync_header(self)

    def _sync_pane_visibility(self) -> None:
        _view().sync_pane_visibility(self)

    def _sync_views_and_inspector(self) -> None:
        _view().sync_views_and_inspector(self)

    def _selected_item(self) -> CalendarViewItemResponse | None:
        return _view().selected_item(self)

    def _select_item(
        self, item_id: str | None, *, load_annotations: bool = True
    ) -> None:
        _view().select_item(self, item_id, load_annotations=load_annotations)

    def _update_inspector(self, *, load_annotations: bool = False) -> None:
        _view().update_inspector(self, load_annotations=load_annotations)

    @work(exclusive=True, group="calendar-inspector-annotations")
    async def _load_annotations_worker(
        self, view_item_id: str, calendar_item_id: int
    ) -> None:
        await _ops().run_load_annotations(self, view_item_id, calendar_item_id)

    def _sync_footer_shortcuts(self) -> None:
        _view().sync_footer_shortcuts(self)

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        view = _view()
        verdict = view.check_action(self, action, parameters)
        if verdict is view.UNHANDLED_ACTION:
            return super().check_action(action, parameters)
        return verdict

    # -- navigation & view actions -------------------------------------------

    def action_set_view(self, mode: str) -> None:
        _view().set_view(self, mode)

    def action_select_next_item(self) -> None:
        self._move_item_selection(1)

    def action_select_prev_item(self) -> None:
        self._move_item_selection(-1)

    def _move_item_selection(self, delta: int) -> None:
        _view().move_item_selection(self, delta)

    def action_prev_day_column(self) -> None:
        _view().move_day_column(self, -1)

    def action_next_day_column(self) -> None:
        _view().move_day_column(self, 1)

    def action_prev_window(self) -> None:
        _view().step_window(self, -7)

    def action_next_window(self) -> None:
        _view().step_window(self, 7)

    def action_jump_today(self) -> None:
        _view().jump_today(self)

    def action_drill_into_day(self) -> None:
        _view().drill_into_day(self)

    def action_toggle_filter_rail(self) -> None:
        self.filter_rail_open = not self._filter_rail_open
        self._sync_footer_shortcuts()

    def action_toggle_inspector(self) -> None:
        self._inspector_user_toggled = True
        self.inspector_open = not self._inspector_open
        self._sync_footer_shortcuts()

    def action_focus_filter(self) -> None:
        _view().focus_filter(self)

    def action_focus_main_pane(self) -> None:
        _view().focus_main_pane(self)

    def action_focus_next_workbench_pane(self) -> None:
        """Cycle F6 across visible Calendar panes: filter rail -> main pane -> inspector."""
        focus_chain = tuple(self.focus_chain)
        focus_set = set(focus_chain)

        def _pane_entry(
            container_sel: str, preferred_sel: str | None = None
        ) -> tuple[Any, Any] | None:
            try:
                container = self.query_one(container_sel)
            except Exception:  # noqa: BLE001
                return None
            if not container.display or container.styles.display == "none":
                return None
            if preferred_sel is not None:
                try:
                    preferred = self.query_one(preferred_sel)
                except Exception:  # noqa: BLE001
                    preferred = None
                if preferred is not None and preferred in focus_set:
                    return (container, preferred)
            if container in focus_set:
                return (container, container)
            for widget in focus_chain:
                if container in getattr(widget, "ancestors", ()):
                    return (container, widget)
            return None

        resolved: list[tuple[Any, Any]] = []
        if self._filter_rail_open and self._view_mode != "sync":
            entry = _pane_entry("#calendar-filter-rail", "#calendar-filter-query")
            if entry is not None:
                resolved.append(entry)
        main_entry = _pane_entry("#calendar-main-pane", "#calendar-main-pane")
        if main_entry is not None:
            resolved.append(main_entry)
        if self._inspector_open and self._view_mode != "sync":
            entry = _pane_entry("#calendar-inspector", "#calendar-inspector")
            if entry is not None:
                resolved.append(entry)
        if len(resolved) < 2:
            header_entry = _pane_entry("#calendar-header", "#calendar-btn-agenda")
            if header_entry is not None:
                resolved.insert(0, header_entry)
        if not resolved:
            return
        focused = self._safe_focused()
        current_index = -1
        if focused is not None:
            ancestors = getattr(focused, "ancestors", ())
            for idx, (container, target) in enumerate(resolved):
                if (
                    focused is target
                    or focused is container
                    or container in ancestors
                ):
                    current_index = idx
                    break
        next_target = resolved[(current_index + 1) % len(resolved)][1]
        self.set_focus(next_target, scroll_visible=False)
        self._sync_footer_shortcuts()

    def action_refresh_calendar(self) -> None:
        self.refresh_calendar()

    def action_switch_source(self) -> None:
        if not self._is_server_configured():
            return
        target = "local" if self._effective_source_mode() == "server" else "server"
        self._switch_source_worker(target)

    @work(exclusive=True, group="calendar-source-switch")
    async def _switch_source_worker(self, target_mode: str) -> None:
        await _ops().run_switch_source(self, target_mode)

    # -- CRUD, overlay & CalDAV sync actions ---------------------------------

    def action_new_calendar(self) -> None:
        _ops().action_new_calendar(self)

    def action_new_item(self) -> None:
        _ops().action_new_item(self)

    @work(exclusive=True, group="calendar-open-modal")
    async def _open_new_item_worker(self) -> None:
        await _ops().open_new_item_flow(self)

    def action_edit_item(self) -> None:
        _ops().action_edit_item(self)

    def action_delete_item(self) -> None:
        _ops().action_delete_item(self)

    def action_copy_item(self) -> None:
        _ops().action_copy_item(self)

    def action_edit_tags(self) -> None:
        _ops().action_edit_tags(self)

    def action_add_annotation(self) -> None:
        _ops().action_add_annotation(self)

    def action_manage_links(self) -> None:
        _ops().action_manage_links(self)

    @work(exclusive=True, group="calendar-open-modal")
    async def _open_links_modal_worker(self, item: Any) -> None:
        await _ops().open_links_modal_flow(self, item)

    def action_create_reminder(self) -> None:
        _ops().action_create_reminder(self)

    def action_open_linked(self) -> None:
        _ops().action_open_linked(self)

    def on_add_account_requested(self, event: Any) -> None:
        _sync_ops().on_add_account_requested(self, event)

    def on_account_action_requested(self, event: Any) -> None:
        _sync_ops().on_account_action_requested(self, event)

    @work(exclusive=False, group="calendar-mutation")
    async def _account_action_worker(
        self,
        action: str,
        account_id: int,
        expected_mode: str | None = None,
    ) -> None:
        await _sync_ops().execute_account_action(
            self, action, account_id, expected_mode=expected_mode
        )

    def on_bind_remote_calendar_requested(self, event: Any) -> None:
        _sync_ops().on_bind_remote_calendar_requested(self, event)

    def on_binding_action_requested(self, event: Any) -> None:
        _sync_ops().on_binding_action_requested(self, event)

    @work(exclusive=False, group="calendar-mutation")
    async def _binding_action_worker(
        self,
        action: str,
        binding_id: int,
        expected_mode: str | None = None,
    ) -> None:
        await _sync_ops().execute_binding_action(
            self, action, binding_id, expected_mode=expected_mode
        )

    def on_auto_sync_on_open_toggled(self, event: Any) -> None:
        _sync_ops().on_auto_sync_on_open_toggled(self, event)

    def _maybe_auto_sync_on_open(self) -> None:
        _sync_ops().maybe_trigger_auto_sync_on_open(self)

    @work(exclusive=True, group="calendar-auto-sync")
    async def _run_auto_sync_due_bindings(self) -> None:
        await _sync_ops().run_auto_sync_due_bindings(self)

    # -- shared mutation runner & error formatting ---------------------------

    def _run_mutation(
        self,
        operation_factory: Callable[[], Awaitable[Any]],
        *,
        reselect_item_id: str | None = None,
        success_message: str | None = None,
        expected_mode: str | None = None,
    ) -> None:
        if not self.is_mounted or not getattr(self, "is_running", True):
            return
        if expected_mode is not None and self._effective_source_mode() != expected_mode:
            return
        self._run_mutation_worker(
            operation_factory, reselect_item_id, success_message, expected_mode
        )

    @work(exclusive=False, group="calendar-mutation")
    async def _run_mutation_worker(
        self,
        operation_factory: Callable[[], Awaitable[Any]],
        reselect_item_id: str | None,
        success_message: str | None,
        expected_mode: str | None = None,
    ) -> None:
        await _ops().run_mutation_worker(
            self,
            operation_factory,
            reselect_item_id,
            success_message,
            expected_mode=expected_mode,
        )

    def _handle_operation_error(self, exc: Exception) -> None:
        _ops().handle_operation_error(self, exc)

    # -- widget event handlers -----------------------------------------------

    def on_filter_changed(self, event: Any) -> None:
        _view().handle_filter_changed(self, event)

    def on_new_calendar_requested(self, event: Any) -> None:
        event.stop()
        self.action_new_calendar()

    def on_item_selected(self, event: Any) -> None:
        event.stop()
        self._select_item(event.item_id, load_annotations=True)

    def on_item_action_requested(self, event: Any) -> None:
        _view().handle_item_action_requested(self, event)

    def on_calendar_month_view_day_focused(self, event: Any) -> None:
        _view().handle_month_day_focused(self, event)

    def on_calendar_month_view_day_drill_requested(self, event: Any) -> None:
        _view().handle_month_day_drill_requested(self, event)

    def on_calendar_free_busy_view_day_focused(self, event: Any) -> None:
        _view().handle_free_busy_day_focused(self, event)

    @on(Button.Pressed)
    def _on_header_button_pressed(self, event: Button.Pressed) -> None:
        _view().handle_header_button_pressed(self, event)

    def on_descendant_focus(self, event: events.DescendantFocus) -> None:
        del event
        if self.is_mounted:
            self._sync_footer_shortcuts()

    def on_descendant_blur(self, event: events.DescendantBlur) -> None:
        del event
        if self.is_mounted:
            self._sync_footer_shortcuts()


__all__ = ["CalendarScreen"]
