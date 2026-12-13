"""Calendar workbench screen (Agenda, Week, CalDAV Sync, and Inspector)."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
from datetime import date, datetime, time, timedelta
from typing import TYPE_CHECKING, Any, ClassVar
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from loguru import logger
from textual import events, on, work
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalGroup
from textual.css.query import NoMatches, QueryError
from textual.events import Resize
from textual.widgets import Button, Input, Static

from tldw_chatbook.Constants import TAB_CALENDAR
from tldw_chatbook.UI.Navigation.base_app_screen import BaseAppScreen
from tldw_chatbook.UI.Navigation.main_navigation import MainNavigationBar, NavigateToScreen
from tldw_chatbook.UI.Navigation.screen_state_store import RuntimeIdentity
from tldw_chatbook.Widgets.confirmation_dialog import ConfirmationDialog
from tldw_chatbook.runtime_policy.types import PolicyDeniedError

if TYPE_CHECKING:
    from tldw_chatbook.UI.Calendar.calendar_models import (
        CalendarSnapshot,
        CalendarViewMode,
    )
    from tldw_chatbook.UI.Calendar.calendar_sync_view import (
        AccountActionRequested,
        AddAccountRequested,
        BindRemoteCalendarRequested,
        BindingActionRequested,
    )
    from tldw_chatbook.UI.Calendar.calendar_widgets import (
        FilterChanged,
        ItemActionRequested,
        ItemSelected,
        NewCalendarRequested,
    )
    from tldw_chatbook.tldw_api.calendar_schemas import (
        CalendarAnnotationCreateRequest,
        CalendarAnnotationResponse,
        CalendarCreateRequest,
        CalendarItemCreateRequest,
        CalendarItemUpdateRequest,
        CalendarLinkResponse,
        CalendarReminderCreateRequest,
        CalendarResponse,
        CalendarSyncEventResponse,
        CalendarViewItemResponse,
        ExternalCalendarAccountCreateRequest,
        ExternalCalendarAccountResponse,
        ExternalCalendarBindingCreateRequest,
        ExternalCalendarBindingResponse,
        ExternalCalendarDiscoveryItem,
    )

SnapshotLoader = Callable[[], Awaitable["CalendarSnapshot"]]

_NARROW_FILTER_COLLAPSE_WIDTH = 110
_AGENDA_WINDOW_DAYS = 14
_ROUTE_DISABLED_RECOVERY_MESSAGE = (
    "Server Calendar API is disabled (/api/v1/calendar returned 404). "
    "Enable `calendar` in `[API-Routes] enable` or switch to Local mode."
)

_CALENDAR_SHORTCUT_SPECS: tuple[tuple[str, str, str], ...] = (
    ("1-3", "view", "set_view"),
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
        self._discovered_by_account: dict[int, list[ExternalCalendarDiscoveryItem]] = {}
        self._capabilities: list[dict[str, Any]] = []
        self._reselect_item_id: str | None = None
        self._reselect_calendar_item_id: int | None = None

    # -- public properties & test helpers ---------------------------------------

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
        if self.is_mounted:
            self._sync_pane_visibility()

    @property
    def effective_source_mode(self) -> str:
        return self._effective_source_mode()

    def select_item_by_title(self, title: str) -> bool:
        """Select the first visible item matching ``title`` synchronously."""
        needle = title.strip()
        if not needle:
            return False
        matched = next(
            (item for item in self._visible_items if item.title == needle),
            None,
        )
        if matched is None:
            lowered = needle.casefold()
            matched = next(
                (
                    item
                    for item in self._visible_items
                    if item.title.strip().casefold() == lowered
                ),
                None,
            )
        if matched is None:
            return False
        self._select_item(matched.id, load_annotations=True)
        return True

    # -- compose & lifecycle --------------------------------------------------

    def compose_content(self) -> ComposeResult:
        with Vertical(id="calendar-root"):
            with Horizontal(id="calendar-header", classes="ds-toolbar h-auto"):
                yield Static(
                    "Calendar",
                    id="calendar-header-title",
                    classes="w-auto",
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
                    classes="calendar-toolbar-btn",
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
                    classes="calendar-toolbar-btn",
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
                from tldw_chatbook.UI.Calendar.calendar_sync_view import CalendarSyncView
                from tldw_chatbook.UI.Calendar.calendar_widgets import (
                    CalendarAgendaView,
                    CalendarFilterRail,
                    CalendarItemInspector,
                    CalendarWeekView,
                )

                yield CalendarFilterRail(id="calendar-filter-rail")
                with _CalendarMainPane(id="calendar-main-pane"):
                    yield CalendarAgendaView(
                        id="calendar-agenda-view", timezone=self._timezone
                    )
                    yield CalendarWeekView(
                        week_start=self._week_start(),
                        timezone=self._timezone,
                        id="calendar-week-view",
                        classes="calendar-pane-hidden",
                    )
                    yield CalendarSyncView(
                        source_mode=self._effective_source_mode(),
                        id="calendar-sync-view",
                        classes="calendar-pane-hidden",
                    )
                yield CalendarItemInspector(
                    id="calendar-inspector", timezone=self._timezone
                )

    def on_mount(self) -> None:
        # Do not call super().on_mount(): BaseAppScreen.on_mount runs separately via Textual MRO.
        self._runtime_identity_key = self._current_runtime_identity_key()
        width = self.size.width
        if width > 0:
            self._last_width = width
            if width < _NARROW_FILTER_COLLAPSE_WIDTH:
                self._filter_rail_open = False
        self._sync_header()
        self._sync_pane_visibility()
        self._sync_footer_shortcuts()
        self.call_after_refresh(self._focus_main_pane_if_unfocused)
        self.refresh_calendar()

    def on_resize(self, event: Resize) -> None:
        width = event.size.width
        if width > 0:
            if width < _NARROW_FILTER_COLLAPSE_WIDTH and (
                self._last_width == 0 or self._last_width >= _NARROW_FILTER_COLLAPSE_WIDTH
            ):
                self._filter_rail_open = False
            self._last_width = width
        if self.is_mounted:
            self._sync_pane_visibility()

    def on_screen_resume(self) -> None:
        current_identity = self._current_runtime_identity_key()
        if (
            self._runtime_identity_key is not None
            and current_identity != self._runtime_identity_key
        ):
            self._reset_for_source_change(current_identity[0])
        self._runtime_identity_key = current_identity
        self.refresh_calendar()

    async def handle_runtime_backend_changed(self, runtime_backend: str) -> None:
        """Reset source-scoped UI state when global runtime source flips."""
        normalized = str(runtime_backend or "").strip().lower()
        if normalized not in {"local", "server"}:
            return
        self._reset_for_source_change(normalized)
        self._runtime_identity_key = (normalized, self._current_runtime_identity_key()[1])
        if self.is_mounted:
            self._sync_header()
            self._sync_pane_visibility()
            self._sync_footer_shortcuts()
            self.refresh_calendar()

    def on_runtime_source_changed(self, *_args: Any, **_kwargs: Any) -> None:
        """Handle runtime source notifications by resetting source-scoped state."""
        current = self._current_runtime_identity_key()
        self._reset_for_source_change(current[0])
        self._runtime_identity_key = current
        if self.is_mounted:
            self._sync_header()
            self._sync_pane_visibility()
            self._sync_footer_shortcuts()
            self.refresh_calendar()

    def save_state(self) -> dict[str, Any]:
        return {
            "view_mode": self._view_mode,
            "anchor_date": self._anchor_date.isoformat(),
            "filter_rail_open": self._filter_rail_open,
            "inspector_open": self._inspector_open,
            "selected_item_id": self._selected_item_id,
        }

    def restore_state(self, state: Mapping[str, Any]) -> None:
        if not isinstance(state, Mapping):
            return
        view_mode = state.get("view_mode")
        if view_mode in {"agenda", "week", "sync"}:
            self._view_mode = view_mode  # type: ignore[assignment]
        raw_anchor = state.get("anchor_date")
        if isinstance(raw_anchor, str) and raw_anchor.strip():
            try:
                self._anchor_date = date.fromisoformat(raw_anchor.strip())
            except ValueError:
                pass
        if isinstance(state.get("filter_rail_open"), bool):
            self._filter_rail_open = bool(state["filter_rail_open"])
        if isinstance(state.get("inspector_open"), bool):
            self._inspector_open = bool(state["inspector_open"])
        raw_selected = state.get("selected_item_id")
        self._selected_item_id = str(raw_selected) if raw_selected else None
        if self.is_mounted:
            self._sync_header()
            self._sync_pane_visibility()
            self._sync_footer_shortcuts()

    # -- service & runtime helpers -------------------------------------------

    def _safe_app(self) -> Any | None:
        try:
            return self.app
        except Exception:
            return None

    def _app_owner(self) -> Any | None:
        return self.app_instance or self._safe_app()

    def _get_scope_service(self) -> Any | None:
        if self._injected_scope_service is not None:
            return self._injected_scope_service
        owner = self._app_owner()
        if owner is None:
            return None
        return getattr(owner, "calendar_scope_service", None)

    def _default_timezone_name(self) -> str:
        try:
            tzinfo = datetime.now().astimezone().tzinfo
            key = getattr(tzinfo, "key", None)
            if isinstance(key, str) and key.strip():
                ZoneInfo(key.strip())
                return key.strip()
        except (ZoneInfoNotFoundError, ValueError):
            pass
        return "UTC"

    def _current_runtime_identity_key(self) -> tuple[str, str | None]:
        owner = self._app_owner()
        runtime_policy = getattr(owner, "runtime_policy", None)
        runtime_state = getattr(runtime_policy, "state", None)
        if runtime_state is not None:
            try:
                ident = RuntimeIdentity.from_state(runtime_state)
                return (ident.active_source, ident.active_server_id)
            except Exception:
                pass
        scope = self._get_scope_service()
        if scope is not None:
            provider = getattr(scope, "active_source_provider", None)
            if callable(provider):
                raw = provider()
                if hasattr(raw, "active_source"):
                    raw = raw.active_source
                normalized = str(raw or "local").strip().lower()
                if normalized in {"local", "server"}:
                    return (normalized, None)
        return ("local", None)

    def _is_server_configured(self) -> bool:
        scope = self._get_scope_service()
        if scope is None:
            return False
        server_svc = getattr(scope, "server_service", None)
        if server_svc is None:
            return False
        owner = self._app_owner()
        runtime_policy = getattr(owner, "runtime_policy", None)
        runtime_state = getattr(runtime_policy, "state", None)
        if runtime_state is not None and hasattr(runtime_state, "server_configured"):
            return bool(runtime_state.server_configured)
        client = getattr(server_svc, "client", None)
        provider = getattr(server_svc, "client_provider", None)
        if client is None and provider is None:
            return False
        if provider is not None and hasattr(provider, "server_configured"):
            return bool(provider.server_configured)
        return True

    def _has_active_backend(self) -> bool:
        scope = self._get_scope_service()
        if scope is None:
            return False
        mode = self._effective_source_mode()
        if mode == "server":
            return self._is_server_configured()
        return getattr(scope, "local_service", None) is not None

    def _effective_source_mode(self) -> str:
        if self._source_mode_override in {"local", "server"}:
            if self._source_mode_override == "server" and not self._is_server_configured():
                return "local"
            return self._source_mode_override
        scope = self._get_scope_service()
        if scope is not None:
            provider = getattr(scope, "active_source_provider", None)
            if callable(provider):
                raw = provider()
                if hasattr(raw, "active_source"):
                    raw = raw.active_source
                normalized = str(raw or "local").strip().lower()
                if normalized in {"local", "server"}:
                    if normalized == "server" and not self._is_server_configured():
                        return "local"
                    return normalized
        return "local"

    def _resolve_server_base_url(self) -> str | None:
        scope = self._get_scope_service()
        server_svc = getattr(scope, "server_service", None) if scope is not None else None
        client = getattr(server_svc, "client", None)
        if client is not None and getattr(client, "base_url", None):
            return str(client.base_url)
        owner = self._app_owner()
        provider = getattr(owner, "server_context_provider", None)
        if provider is not None and getattr(provider, "base_url", None):
            return str(provider.base_url)
        cfg = getattr(owner, "app_config", None)
        if isinstance(cfg, Mapping):
            tldw_api = cfg.get("tldw_api")
            if isinstance(tldw_api, Mapping) and tldw_api.get("base_url"):
                return str(tldw_api["base_url"])
        return None

    def _reset_for_source_change(self, next_source: str) -> None:
        del next_source
        from tldw_chatbook.UI.Calendar.calendar_models import CalendarFilterState

        self._source_mode_override = None
        self._filter_state = CalendarFilterState()
        self._discovered_by_account.clear()
        self._route_disabled = False
        self._last_error = None
        self._selected_item_id = None
        self._selected_annotations = []
        self._sync_accounts = []
        self._sync_bindings = []
        self._sync_events = []
        self._snapshot = None
        self._calendars = []
        self._visible_items = []

    def _week_start(self) -> date:
        return self._anchor_date - timedelta(days=self._anchor_date.weekday())

    def _safe_focused(self) -> Any | None:
        try:
            return self.focused
        except Exception:
            return None

    def _focus_main_pane_if_unfocused(self) -> None:
        if not self.is_mounted or not self.is_running:
            return
        focused = self._safe_focused()
        if isinstance(focused, Input):
            return
        try:
            main_pane = self.query_one("#calendar-main-pane")
        except QueryError:
            return
        if focused is None or any(
            isinstance(anc, MainNavigationBar) for anc in getattr(focused, "ancestors", ())
        ):
            self.set_focus(main_pane, scroll_visible=False)

    # -- data loading & rendering --------------------------------------------

    def refresh_calendar(self) -> None:
        """Schedule an exclusive refresh of calendar data or CalDAV sync state."""
        if not self.is_mounted:
            return
        self._load_snapshot_worker()

    @work(exclusive=True, group="calendar-refresh")
    async def _load_snapshot_worker(self) -> None:
        from tldw_chatbook.Calendar_Interop.errors import (
            CalendarError,
            CalendarRouteDisabledError,
        )

        try:
            if self.snapshot_loader is not None:
                snapshot = await self.snapshot_loader()
                accounts: list[ExternalCalendarAccountResponse] = []
                bindings: list[ExternalCalendarBindingResponse] = []
                sync_events: list[CalendarSyncEventResponse] = []
            else:
                snapshot, accounts, bindings, sync_events = (
                    await self._default_snapshot_loader()
                )
        except CalendarRouteDisabledError as exc:
            self._handle_route_disabled(str(exc))
            return
        except (PolicyDeniedError, CalendarError) as exc:
            self._route_disabled = False
            self._last_error = str(exc) or type(exc).__name__
            self._render_error_state(self._last_error)
            self.notify(self._last_error, severity="warning", markup=False)
            return
        except Exception as exc:  # noqa: BLE001 - load errors surface in callout, never crash
            logger.warning("Calendar refresh failed ({})", type(exc).__name__)
            self._route_disabled = False
            self._last_error = f"Calendar refresh failed: {exc}"
            self._render_error_state(self._last_error)
            self.notify(self._last_error, severity="error", markup=False)
            return

        self._route_disabled = bool(snapshot.route_disabled)
        self._last_error = snapshot.error_message
        self._sync_accounts = accounts
        self._sync_bindings = bindings
        self._sync_events = sync_events
        self._apply_snapshot(snapshot)

    async def _default_snapshot_loader(
        self,
    ) -> tuple[
        CalendarSnapshot,
        list[ExternalCalendarAccountResponse],
        list[ExternalCalendarBindingResponse],
        list[CalendarSyncEventResponse],
    ]:
        from tldw_chatbook.UI.Calendar.calendar_models import CalendarSnapshot

        scope = self._get_scope_service()
        mode = self._effective_source_mode()
        tz_name = self._timezone or "UTC"
        week_start = self._week_start()
        if scope is None:
            return (
                CalendarSnapshot(
                    source_mode=mode,
                    view_mode=self._view_mode,
                    window_start=week_start,
                    window_end=week_start + timedelta(days=6),
                    timezone=tz_name,
                    error_message="Calendar service is unavailable.",
                ),
                [],
                [],
                [],
            )

        if not self._has_active_backend():
            return (
                CalendarSnapshot(
                    source_mode=mode,
                    view_mode=self._view_mode,
                    window_start=week_start,
                    window_end=week_start + timedelta(days=6),
                    timezone=tz_name,
                    error_message=f"{mode.title()} Calendar backend is unavailable.",
                ),
                [],
                [],
                [],
            )

        calendars_resp = await scope.list_calendars(mode=mode)
        calendars = list(getattr(calendars_resp, "items", ()) or ())
        capabilities: list[dict[str, Any]] = []
        if hasattr(scope, "get_capabilities"):
            capabilities = list(scope.get_capabilities(mode=mode) or ())

        if self._view_mode == "sync":
            accounts: list[ExternalCalendarAccountResponse] = []
            bindings: list[ExternalCalendarBindingResponse] = []
            sync_events: list[CalendarSyncEventResponse] = []
            if mode == "server":
                acct_resp = await scope.list_external_calendar_accounts(mode="server")
                accounts = list(getattr(acct_resp, "items", ()) or ())
                seen_binding_ids: set[int] = set()
                for acct in accounts:
                    bind_resp = await scope.list_external_calendar_bindings(
                        acct.id, mode="server"
                    )
                    for binding in getattr(bind_resp, "items", ()) or ():
                        if binding.id not in seen_binding_ids:
                            seen_binding_ids.add(binding.id)
                            bindings.append(binding)
                seen_event_ids: set[int] = set()
                for binding in bindings:
                    ev_resp = await scope.list_external_calendar_binding_sync_events(
                        binding.id, limit=10, mode="server"
                    )
                    for ev in getattr(ev_resp, "items", ()) or ():
                        if ev.id not in seen_event_ids:
                            seen_event_ids.add(ev.id)
                            sync_events.append(ev)
                sync_events.sort(
                    key=lambda ev: (
                        ev.finished_at or ev.started_at or ev.created_at or "",
                        ev.id,
                    ),
                    reverse=True,
                )
            return (
                CalendarSnapshot(
                    source_mode=mode,
                    view_mode="sync",
                    window_start=week_start,
                    window_end=week_start + timedelta(days=6),
                    timezone=tz_name,
                    calendars=calendars,
                    items=(),
                    capabilities=capabilities,
                ),
                accounts,
                bindings,
                sync_events,
            )

        if self._view_mode == "week":
            view_resp = await scope.get_week(
                week_start.isoformat(),
                timezone=tz_name,
                include_scheduled_tasks=True,
                mode=mode,
            )
            win_start: date | datetime | str = (
                getattr(view_resp, "start_at", None) or week_start
            )
            win_end: date | datetime | str = (
                getattr(view_resp, "end_at", None) or (week_start + timedelta(days=6))
            )
        else:
            tz_obj = ZoneInfo(tz_name)
            start_dt = datetime.combine(week_start, time.min, tzinfo=tz_obj)
            end_dt = start_dt + timedelta(days=_AGENDA_WINDOW_DAYS)
            view_resp = await scope.get_agenda(
                start_dt.isoformat(),
                end_dt.isoformat(),
                include_scheduled_tasks=True,
                mode=mode,
            )
            win_start = getattr(view_resp, "start_at", None) or start_dt
            win_end = getattr(view_resp, "end_at", None) or end_dt

        return (
            CalendarSnapshot(
                source_mode=mode,
                view_mode=self._view_mode,
                window_start=win_start,
                window_end=win_end,
                timezone=tz_name,
                calendars=calendars,
                items=list(getattr(view_resp, "items", ()) or ()),
                partial=bool(getattr(view_resp, "partial", False)),
                warnings=list(getattr(view_resp, "warnings", ()) or ()),
                capabilities=capabilities,
            ),
            [],
            [],
            [],
        )

    def _apply_snapshot(self, snapshot: CalendarSnapshot) -> None:
        from tldw_chatbook.UI.Calendar.calendar_models import filter_calendar_items

        self._snapshot = snapshot
        self._calendars = list(snapshot.calendars)
        self._capabilities = [dict(cap) for cap in snapshot.capabilities]
        self._visible_items = filter_calendar_items(snapshot.items, self._filter_state)
        self._resolve_reselection()
        if self._route_disabled:
            self._render_recovery_callout(_ROUTE_DISABLED_RECOVERY_MESSAGE)
        elif snapshot.error_message:
            self._render_recovery_callout(snapshot.error_message)
        else:
            self._hide_recovery_callout()

        self._sync_partial_banner(snapshot.partial, snapshot.warnings)
        self._sync_header()
        self._sync_views_and_inspector()
        self._sync_pane_visibility()
        self._sync_footer_shortcuts()

    def _resolve_reselection(self) -> None:
        if self._reselect_calendar_item_id is not None:
            target_cal_item_id = self._reselect_calendar_item_id
            self._reselect_calendar_item_id = None
            matched = next(
                (
                    item
                    for item in self._visible_items
                    if item.calendar_item_id == target_cal_item_id
                ),
                None,
            )
            if matched is not None:
                self._selected_item_id = matched.id
                self._reselect_item_id = None
                return

        desired = self._reselect_item_id or self._selected_item_id
        self._reselect_item_id = None
        if desired is not None and any(i.id == desired for i in self._visible_items):
            self._selected_item_id = desired
        elif self._visible_items:
            self._selected_item_id = self._visible_items[0].id
        else:
            self._selected_item_id = None

    def _handle_route_disabled(self, detail: str) -> None:
        self._route_disabled = True
        self._last_error = detail or _ROUTE_DISABLED_RECOVERY_MESSAGE
        self._calendars = []
        self._visible_items = []
        self._selected_item_id = None
        self._selected_annotations = []
        self._sync_accounts = []
        self._sync_bindings = []
        self._sync_events = []
        self._render_recovery_callout(_ROUTE_DISABLED_RECOVERY_MESSAGE)
        self._sync_partial_banner(False, ())
        self._sync_header()
        self._sync_views_and_inspector()
        self._sync_pane_visibility()
        self._sync_footer_shortcuts()

    def _render_error_state(self, message: str) -> None:
        self._render_recovery_callout(message)
        self._sync_header()
        self._sync_footer_shortcuts()

    def _render_recovery_callout(self, message: str) -> None:
        if not self.is_mounted:
            return
        try:
            callout = self.query_one("#calendar-recovery-callout", VerticalGroup)
            text_widget = self.query_one("#calendar-recovery-text", Static)
            local_btn = self.query_one("#calendar-recovery-local-btn", Button)
        except (NoMatches, QueryError):
            return
        text_widget.update(message)
        callout.remove_class("calendar-pane-hidden")
        callout.display = True
        scope = self._get_scope_service()
        can_switch_local = (
            self._effective_source_mode() == "server"
            and scope is not None
            and getattr(scope, "local_service", None) is not None
        )
        local_btn.display = can_switch_local

    def _hide_recovery_callout(self) -> None:
        if not self.is_mounted:
            return
        try:
            callout = self.query_one("#calendar-recovery-callout", VerticalGroup)
        except (NoMatches, QueryError):
            return
        callout.add_class("calendar-pane-hidden")
        callout.display = False

    def _sync_partial_banner(self, partial: bool, warnings: Any) -> None:
        if not self.is_mounted:
            return
        try:
            banner = self.query_one("#calendar-partial-banner", Static)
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

    def _sync_header(self) -> None:
        if not self.is_mounted:
            return
        mode = self._effective_source_mode()
        try:
            badge = self.query_one("#calendar-source-badge", Static)
            badge.update("Server" if mode == "server" else "Local")
            badge.set_class(mode == "local", "calendar-badge-local")
            badge.set_class(mode == "server", "calendar-badge-provider")

            range_label = self.query_one("#calendar-range-label", Static)
            week_start = self._week_start()
            if self._view_mode == "sync":
                range_label.update(
                    f"External CalDAV Sync · {'Server' if mode == 'server' else 'Local'}"
                )
            elif self._view_mode == "week":
                week_end = week_start + timedelta(days=6)
                range_label.update(
                    f"Week · {week_start.isoformat()} .. {week_end.isoformat()} ({self._timezone})"
                )
            else:
                agenda_end = week_start + timedelta(days=_AGENDA_WINDOW_DAYS - 1)
                range_label.update(
                    f"Agenda · {week_start.isoformat()} .. {agenda_end.isoformat()} ({self._timezone})"
                )

            btn_map = {
                "agenda": "#calendar-btn-agenda",
                "week": "#calendar-btn-week",
                "sync": "#calendar-btn-sync",
            }
            for v_mode, sel in btn_map.items():
                btn = self.query_one(sel, Button)
                btn.variant = "primary" if self._view_mode == v_mode else "default"

            src_btn = self.query_one("#calendar-btn-source", Button)
            server_ok = self._is_server_configured()
            src_btn.disabled = not server_ok
            src_btn.display = server_ok
            src_btn.label = "Local" if mode == "server" else "Server"

            nav_disabled = self._view_mode not in {"agenda", "week"} or self._route_disabled
            for nav_sel in ("#calendar-btn-prev", "#calendar-btn-today", "#calendar-btn-next"):
                self.query_one(nav_sel, Button).disabled = nav_disabled
            self.query_one("#calendar-btn-new-item", Button).disabled = (
                nav_disabled or not self._has_active_backend()
            )
        except (NoMatches, QueryError):
            pass

    def _sync_pane_visibility(self) -> None:
        if not self.is_mounted:
            return
        from tldw_chatbook.UI.Calendar.calendar_sync_view import CalendarSyncView
        from tldw_chatbook.UI.Calendar.calendar_widgets import (
            CalendarAgendaView,
            CalendarFilterRail,
            CalendarItemInspector,
            CalendarWeekView,
        )

        is_sync = self._view_mode == "sync"
        show_rail = self._filter_rail_open and not is_sync
        show_inspector = self._inspector_open and not is_sync

        try:
            rail = self.query_one("#calendar-filter-rail", CalendarFilterRail)
            rail.set_class(not show_rail, "calendar-pane-hidden")
            rail.display = show_rail

            inspector = self.query_one("#calendar-inspector", CalendarItemInspector)
            inspector.set_class(not show_inspector, "calendar-pane-hidden")
            inspector.display = show_inspector

            agenda = self.query_one("#calendar-agenda-view", CalendarAgendaView)
            agenda.set_class(self._view_mode != "agenda", "calendar-pane-hidden")
            agenda.display = self._view_mode == "agenda"

            week = self.query_one("#calendar-week-view", CalendarWeekView)
            week.set_class(self._view_mode != "week", "calendar-pane-hidden")
            week.display = self._view_mode == "week"

            sync_view = self.query_one("#calendar-sync-view", CalendarSyncView)
            sync_view.set_class(not is_sync, "calendar-pane-hidden")
            sync_view.display = is_sync
        except (NoMatches, QueryError):
            pass

    def _sync_views_and_inspector(self) -> None:
        if not self.is_mounted:
            return
        from tldw_chatbook.UI.Calendar.calendar_sync_view import CalendarSyncView
        from tldw_chatbook.UI.Calendar.calendar_widgets import (
            CalendarAgendaView,
            CalendarFilterRail,
            CalendarWeekView,
        )

        try:
            rail = self.query_one("#calendar-filter-rail", CalendarFilterRail)
            rail.update_state(self._calendars, self._filter_state)

            agenda = self.query_one("#calendar-agenda-view", CalendarAgendaView)
            agenda.update_items(
                self._visible_items,
                timezone=self._timezone,
                selected_item_id=self._selected_item_id,
            )

            week = self.query_one("#calendar-week-view", CalendarWeekView)
            week.update_items(
                self._week_start(),
                self._visible_items,
                timezone=self._timezone,
                selected_item_id=self._selected_item_id,
            )

            if self._view_mode == "agenda":
                self._selected_item_id = agenda.selected_item_id
            elif self._view_mode == "week":
                self._selected_item_id = week.selected_item_id

            sync_view = self.query_one("#calendar-sync-view", CalendarSyncView)
            sync_view.update_state(
                source_mode=self._effective_source_mode(),
                accounts=self._sync_accounts,
                bindings=self._sync_bindings,
                sync_events=self._sync_events,
                discovered_by_account=self._discovered_by_account,
                capabilities=self._capabilities,
            )
            self._update_inspector(load_annotations=True)
        except (NoMatches, QueryError):
            pass

    def _selected_item(self) -> CalendarViewItemResponse | None:
        if self._selected_item_id is None:
            return None
        for item in self._visible_items:
            if item.id == self._selected_item_id:
                return item
        return None

    def _select_item(self, item_id: str | None, *, load_annotations: bool = True) -> None:
        previous_id = self._selected_item_id
        self._selected_item_id = item_id
        if item_id != previous_id:
            self._selected_annotations = []
        if self.is_mounted:
            from tldw_chatbook.UI.Calendar.calendar_widgets import (
                CalendarAgendaView,
                CalendarWeekView,
            )

            try:
                agenda = self.query_one("#calendar-agenda-view", CalendarAgendaView)
                agenda.select_item(item_id, emit=False)
                week = self.query_one("#calendar-week-view", CalendarWeekView)
                week.select_item(item_id, emit=False)
            except (NoMatches, QueryError):
                pass
        self._update_inspector(load_annotations=load_annotations)
        self._sync_footer_shortcuts()

    def _update_inspector(self, *, load_annotations: bool = False) -> None:
        if not self.is_mounted:
            return
        item = self._selected_item()
        if item is None or item.calendar_item_id is None:
            self._selected_annotations = []
        from tldw_chatbook.UI.Calendar.calendar_widgets import CalendarItemInspector

        try:
            inspector = self.query_one("#calendar-inspector", CalendarItemInspector)
            inspector.update_item(
                item,
                annotations=self._selected_annotations,
                timezone=self._timezone,
            )
        except (NoMatches, QueryError):
            pass
        if load_annotations and item is not None and item.calendar_item_id is not None:
            self._load_annotations_worker(item.id, item.calendar_item_id)

    @work(exclusive=True, group="calendar-inspector-annotations")
    async def _load_annotations_worker(self, view_item_id: str, calendar_item_id: int) -> None:
        scope = self._get_scope_service()
        if scope is None:
            return
        mode = self._effective_source_mode()
        try:
            resp = await scope.list_annotations(calendar_item_id, mode=mode)
            annotations = list(getattr(resp, "items", ()) or ())
        except Exception:  # noqa: BLE001 - inspector keeps showing metadata without crashing
            return
        if self._selected_item_id != view_item_id or not self.is_mounted:
            return
        self._selected_annotations = annotations
        from tldw_chatbook.UI.Calendar.calendar_widgets import CalendarItemInspector

        try:
            inspector = self.query_one("#calendar-inspector", CalendarItemInspector)
            inspector.update_item(
                self._selected_item(),
                annotations=self._selected_annotations,
                timezone=self._timezone,
            )
        except (NoMatches, QueryError):
            pass

    def _sync_footer_shortcuts(self) -> None:
        shortcuts = tuple(
            (key, label, bool(self.check_action(action_name, ())))
            for key, label, action_name in _CALENDAR_SHORTCUT_SPECS
        )
        self.register_footer_shortcuts(source="calendar", shortcuts=shortcuts)

    # -- check_action (ADR-299 truthful footer & binding gating) --------------

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        focused = self._safe_focused()
        if isinstance(focused, Input):
            if action == "focus_main_pane":
                return True
            if action in {
                "select_next_item",
                "select_prev_item",
                "prev_day_column",
                "next_day_column",
                "prev_window",
                "next_window",
                "jump_today",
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
            }:
                return False

        if action == "refresh_calendar":
            return True
        if action == "focus_main_pane":
            return True
        if action == "set_view":
            return True
        if action == "switch_source":
            return self._is_server_configured()
        if action in {"toggle_filter_rail", "toggle_inspector", "focus_filter"}:
            return self._view_mode in {"agenda", "week"}
        if action in {"prev_day_column", "next_day_column"}:
            return self._view_mode == "week" and not self._route_disabled
        if action in {"prev_window", "next_window", "jump_today"}:
            return self._view_mode in {"agenda", "week"} and not self._route_disabled
        if action in {"select_next_item", "select_prev_item"}:
            return (
                self._view_mode in {"agenda", "week"}
                and not self._route_disabled
                and bool(self._visible_items)
            )
        if action == "new_calendar":
            return not self._route_disabled and self._has_active_backend()
        if action == "new_item":
            return (
                self._view_mode in {"agenda", "week"}
                and not self._route_disabled
                and self._has_active_backend()
            )

        item = self._selected_item()
        in_item_view = self._view_mode in {"agenda", "week"} and not self._route_disabled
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
        return super().check_action(action, parameters)

    # -- navigation & view actions -------------------------------------------

    def action_set_view(self, mode: str) -> None:
        if mode not in {"agenda", "week", "sync"}:
            return
        if self._view_mode == mode:
            return
        self._view_mode = mode  # type: ignore[assignment]
        self._sync_header()
        self._sync_pane_visibility()
        self._sync_footer_shortcuts()
        self.refresh_calendar()

    def action_select_next_item(self) -> None:
        self._move_item_selection(1)

    def action_select_prev_item(self) -> None:
        self._move_item_selection(-1)

    def _move_item_selection(self, delta: int) -> None:
        from tldw_chatbook.UI.Calendar.calendar_widgets import (
            CalendarAgendaView,
            CalendarWeekView,
        )

        if self._view_mode == "agenda":
            view = self.query_one("#calendar-agenda-view", CalendarAgendaView)
            view.move_selection(delta, emit=True)
        elif self._view_mode == "week":
            view = self.query_one("#calendar-week-view", CalendarWeekView)
            view.move_selection(delta, emit=True)

    def action_prev_day_column(self) -> None:
        if self._view_mode != "week":
            return
        from tldw_chatbook.UI.Calendar.calendar_widgets import CalendarWeekView

        self.query_one("#calendar-week-view", CalendarWeekView).move_day_column(-1, emit=True)

    def action_next_day_column(self) -> None:
        if self._view_mode != "week":
            return
        from tldw_chatbook.UI.Calendar.calendar_widgets import CalendarWeekView

        self.query_one("#calendar-week-view", CalendarWeekView).move_day_column(1, emit=True)

    def action_prev_window(self) -> None:
        if self._view_mode not in {"agenda", "week"} or self._route_disabled:
            return
        self._anchor_date -= timedelta(days=7)
        self._sync_header()
        self.refresh_calendar()

    def action_next_window(self) -> None:
        if self._view_mode not in {"agenda", "week"} or self._route_disabled:
            return
        self._anchor_date += timedelta(days=7)
        self._sync_header()
        self.refresh_calendar()

    def action_jump_today(self) -> None:
        if self._view_mode not in {"agenda", "week"} or self._route_disabled:
            return
        self._anchor_date = date.today()
        self._sync_header()
        self.refresh_calendar()

    def action_toggle_filter_rail(self) -> None:
        self.filter_rail_open = not self._filter_rail_open
        self._sync_footer_shortcuts()

    def action_toggle_inspector(self) -> None:
        self.inspector_open = not self._inspector_open
        self._sync_footer_shortcuts()

    def action_focus_filter(self) -> None:
        if self._view_mode not in {"agenda", "week"}:
            return
        from tldw_chatbook.UI.Calendar.calendar_widgets import CalendarFilterRail

        if not self._filter_rail_open:
            self.filter_rail_open = True
        self.query_one("#calendar-filter-rail", CalendarFilterRail).focus_search()
        self._sync_footer_shortcuts()

    def action_focus_main_pane(self) -> None:
        if self.is_mounted:
            self.set_focus(self.query_one("#calendar-main-pane"), scroll_visible=False)
            self._sync_footer_shortcuts()

    def action_refresh_calendar(self) -> None:
        self.refresh_calendar()

    def action_switch_source(self) -> None:
        if not self._is_server_configured():
            return
        current = self._effective_source_mode()
        target = "local" if current == "server" else "server"
        self._switch_source_worker(target)

    @work(exclusive=True, group="calendar-source-switch")
    async def _switch_source_worker(self, target_mode: str) -> None:
        owner = self._app_owner()
        app_switch = getattr(owner, "handle_runtime_backend_changed", None)
        if callable(app_switch):
            await app_switch(target_mode)
            return
        self._reset_for_source_change(target_mode)
        self._source_mode_override = target_mode
        self._sync_header()
        self._sync_pane_visibility()
        self._sync_footer_shortcuts()
        self.refresh_calendar()

    # -- CRUD & overlay actions ----------------------------------------------

    def action_new_calendar(self) -> None:
        if not self._has_active_backend():
            return
        from tldw_chatbook.UI.Calendar.calendar_modals import CalendarCreateModal

        mode = self._effective_source_mode()
        self.app.push_screen(
            CalendarCreateModal(default_timezone=self._timezone, source_mode=mode),
            callback=lambda req: self._on_create_calendar_modal(req, mode),
        )

    def _on_create_calendar_modal(
        self, request: CalendarCreateRequest | None, mode: str
    ) -> None:
        if request is None:
            return
        self._run_mutation(
            lambda: self._create_calendar_op(request, mode),
            success_message=f"Created calendar '{request.name}'",
        )

    async def _create_calendar_op(
        self, request: CalendarCreateRequest, mode: str
    ) -> None:
        scope = self._get_scope_service()
        if scope is not None:
            await scope.create_calendar(request, mode=mode)

    def action_new_item(self) -> None:
        if (
            self._view_mode not in {"agenda", "week"}
            or self._route_disabled
            or not self._has_active_backend()
        ):
            return
        self._open_new_item_worker()

    @work(exclusive=True, group="calendar-open-modal")
    async def _open_new_item_worker(self) -> None:
        from tldw_chatbook.Calendar_Interop.errors import CalendarRouteDisabledError
        from tldw_chatbook.UI.Calendar.calendar_modals import CalendarItemModal
        from tldw_chatbook.UI.Calendar.calendar_widgets import CalendarWeekView

        scope = self._get_scope_service()
        if scope is None:
            return
        mode = self._effective_source_mode()
        calendars = list(self._calendars)
        if not calendars:
            try:
                default_cal = await scope.ensure_default_calendar(
                    timezone=self._timezone, mode=mode
                )
                calendars = [default_cal]
                self._calendars = calendars
            except CalendarRouteDisabledError as exc:
                self._handle_route_disabled(str(exc))
                return
            except Exception as exc:  # noqa: BLE001
                self.notify(f"Cannot prepare calendar: {exc}", severity="error", markup=False)
                return

        if not self.is_mounted:
            return

        default_day = self._anchor_date
        if self._view_mode == "week" and self.is_mounted:
            try:
                week_view = self.query_one("#calendar-week-view", CalendarWeekView)
            except (NoMatches, QueryError):
                week_view = None
            if week_view is not None and week_view.buckets:
                default_day = week_view.buckets[week_view.active_day_index][0]

        self.app.push_screen(
            CalendarItemModal(
                calendars=calendars,
                default_calendar_id=calendars[0].id,
                default_timezone=self._timezone,
                default_date=default_day.isoformat(),
            ),
            callback=lambda req: self._on_create_item_modal(req, mode),
        )

    def _on_create_item_modal(
        self, request: CalendarItemCreateRequest | CalendarItemUpdateRequest | None, mode: str
    ) -> None:
        from tldw_chatbook.tldw_api.calendar_schemas import CalendarItemCreateRequest

        if not isinstance(request, CalendarItemCreateRequest):
            return
        self._run_mutation(
            lambda: self._create_item_op(request, mode),
            success_message=f"Created '{request.title}'",
        )

    async def _create_item_op(
        self, request: CalendarItemCreateRequest, mode: str
    ) -> None:
        scope = self._get_scope_service()
        if scope is not None:
            created = await scope.create_item(request, mode=mode)
            self._reselect_calendar_item_id = created.id

    def action_edit_item(self) -> None:
        from tldw_chatbook.UI.Calendar.calendar_modals import CalendarItemModal
        from tldw_chatbook.UI.Calendar.calendar_models import is_item_editable

        item = self._selected_item()
        if item is None or item.calendar_item_id is None or not is_item_editable(item):
            return
        mode = self._effective_source_mode()
        self.app.push_screen(
            CalendarItemModal(
                calendars=self._calendars,
                editing_item=item,
                default_timezone=self._timezone,
            ),
            callback=lambda patch: self._on_edit_item_modal(item, patch, mode),
        )

    def _on_edit_item_modal(
        self,
        item: CalendarViewItemResponse,
        patch: CalendarItemCreateRequest | CalendarItemUpdateRequest | None,
        mode: str,
    ) -> None:
        from tldw_chatbook.tldw_api.calendar_schemas import CalendarItemUpdateRequest

        if not isinstance(patch, CalendarItemUpdateRequest) or not patch.model_fields_set:
            return
        item_id = item.calendar_item_id
        if item_id is None:
            return
        self._run_mutation(
            lambda: self._update_item_op(item_id, patch, mode),
            reselect_item_id=item.id,
            success_message=f"Updated '{item.title}'",
        )

    async def _update_item_op(
        self, item_id: int, patch: CalendarItemUpdateRequest, mode: str
    ) -> None:
        scope = self._get_scope_service()
        if scope is not None:
            await scope.update_item(item_id, patch, mode=mode)

    def action_delete_item(self) -> None:
        from tldw_chatbook.UI.Calendar.calendar_models import is_item_editable

        item = self._selected_item()
        if item is None or item.calendar_item_id is None or not is_item_editable(item):
            return
        mode = self._effective_source_mode()
        self.app.push_screen(
            ConfirmationDialog(
                title="Delete Calendar Item",
                message=f"Delete '{item.title}'?",
                confirm_label="Delete",
                cancel_label="Cancel",
            ),
            callback=lambda confirmed: self._on_delete_confirmed(item, confirmed, mode),
        )

    def _on_delete_confirmed(
        self, item: CalendarViewItemResponse, confirmed: bool | None, mode: str
    ) -> None:
        item_id = item.calendar_item_id
        if confirmed is not True or item_id is None:
            return
        self._run_mutation(
            lambda: self._delete_item_op(item_id, mode),
            success_message=f"Deleted '{item.title}'",
        )

    async def _delete_item_op(self, item_id: int, mode: str) -> None:
        scope = self._get_scope_service()
        if scope is not None:
            await scope.delete_item(item_id, mode=mode)

    def action_copy_item(self) -> None:
        item = self._selected_item()
        if item is None or item.calendar_item_id is None:
            return
        item_id = item.calendar_item_id
        mode = self._effective_source_mode()
        self._run_mutation(
            lambda: self._copy_item_op(item_id, mode),
            success_message=f"Copied '{item.title}' to local calendar",
        )

    async def _copy_item_op(self, item_id: int, mode: str) -> None:
        from tldw_chatbook.tldw_api.calendar_schemas import CalendarItemCopyRequest

        scope = self._get_scope_service()
        if scope is not None:
            copied = await scope.copy_item(item_id, CalendarItemCopyRequest(), mode=mode)
            self._reselect_calendar_item_id = copied.id

    def action_edit_tags(self) -> None:
        from tldw_chatbook.UI.Calendar.calendar_modals import CalendarTagsModal

        item = self._selected_item()
        if item is None or item.calendar_item_id is None:
            return
        mode = self._effective_source_mode()
        self.app.push_screen(
            CalendarTagsModal(item_title=item.title, current_tags=item.local_tags),
            callback=lambda tags: self._on_tags_modal(item, tags, mode),
        )

    def _on_tags_modal(
        self, item: CalendarViewItemResponse, tags: list[str] | None, mode: str
    ) -> None:
        item_id = item.calendar_item_id
        if tags is None or item_id is None:
            return
        self._run_mutation(
            lambda: self._update_tags_op(item_id, tags, mode),
            reselect_item_id=item.id,
            success_message="Local tags updated",
        )

    async def _update_tags_op(
        self, item_id: int, tags: list[str], mode: str
    ) -> None:
        from tldw_chatbook.tldw_api.calendar_schemas import (
            CalendarLocalTagsUpdateRequest,
        )

        scope = self._get_scope_service()
        if scope is not None:
            await scope.update_local_tags(
                item_id, CalendarLocalTagsUpdateRequest(tags=tags), mode=mode
            )

    def action_add_annotation(self) -> None:
        from tldw_chatbook.UI.Calendar.calendar_modals import CalendarAnnotationModal

        item = self._selected_item()
        if item is None or item.calendar_item_id is None:
            return
        mode = self._effective_source_mode()
        self.app.push_screen(
            CalendarAnnotationModal(item_title=item.title),
            callback=lambda req: self._on_annotation_modal(item, req, mode),
        )

    def _on_annotation_modal(
        self,
        item: CalendarViewItemResponse,
        req: CalendarAnnotationCreateRequest | None,
        mode: str,
    ) -> None:
        item_id = item.calendar_item_id
        if req is None or item_id is None:
            return
        self._run_mutation(
            lambda: self._create_annotation_op(item_id, req, mode),
            reselect_item_id=item.id,
            success_message="Annotation added",
        )

    async def _create_annotation_op(
        self, item_id: int, req: CalendarAnnotationCreateRequest, mode: str
    ) -> None:
        scope = self._get_scope_service()
        if scope is not None:
            await scope.create_annotation(item_id, req, mode=mode)

    def action_manage_links(self) -> None:
        item = self._selected_item()
        if item is None or item.calendar_item_id is None:
            return
        self._open_links_modal_worker(item)

    @work(exclusive=True, group="calendar-open-modal")
    async def _open_links_modal_worker(self, item: CalendarViewItemResponse) -> None:
        from tldw_chatbook.Calendar_Interop.errors import CalendarRouteDisabledError
        from tldw_chatbook.UI.Calendar.calendar_modals import CalendarLinksModal

        if item.calendar_item_id is None:
            return
        scope = self._get_scope_service()
        mode = self._effective_source_mode()
        links: list[CalendarLinkResponse] = []
        if scope is not None:
            try:
                resp = await scope.list_links(item.calendar_item_id, mode=mode)
                links = list(getattr(resp, "items", ()) or ())
            except CalendarRouteDisabledError as exc:
                self._handle_route_disabled(str(exc))
                return
            except Exception:  # noqa: BLE001 - fall back to opening modal with view links
                links = []
        if not self.is_mounted:
            return
        self.app.push_screen(
            CalendarLinksModal(item_title=item.title, links=links),
            callback=lambda res: self._on_links_modal(item, res, mode),
        )

    def _on_links_modal(
        self,
        item: CalendarViewItemResponse,
        result: Mapping[str, Any] | None,
        mode: str,
    ) -> None:
        item_id = item.calendar_item_id
        if not result or item_id is None:
            return
        action = result.get("action")
        if action == "create" and result.get("payload") is not None:
            payload = result["payload"]
            self._run_mutation(
                lambda: self._create_link_op(item_id, payload, mode),
                reselect_item_id=item.id,
                success_message="Internal link added",
            )
        elif action == "delete" and result.get("link_id") is not None:
            link_id = int(result["link_id"])
            self._run_mutation(
                lambda: self._delete_link_op(item_id, link_id, mode),
                reselect_item_id=item.id,
                success_message="Internal link removed",
            )

    async def _create_link_op(self, item_id: int, payload: Any, mode: str) -> None:
        scope = self._get_scope_service()
        if scope is not None:
            await scope.create_link(item_id, payload, mode=mode)

    async def _delete_link_op(self, item_id: int, link_id: int, mode: str) -> None:
        scope = self._get_scope_service()
        if scope is not None:
            await scope.delete_link(item_id, link_id, mode=mode)

    def action_create_reminder(self) -> None:
        from tldw_chatbook.UI.Calendar.calendar_modals import CalendarReminderModal

        item = self._selected_item()
        if item is None or item.calendar_item_id is None:
            return
        mode = self._effective_source_mode()
        default_run = item.start_at or item.due_at or ""
        if default_run and "T" not in default_run and len(default_run) == 10:
            default_run = f"{default_run}T09:00:00+00:00"
        self.app.push_screen(
            CalendarReminderModal(
                calendar_item_id=item.calendar_item_id,
                default_title=item.title,
                default_run_at=default_run or None,
                default_timezone=self._timezone,
            ),
            callback=lambda req: self._on_reminder_modal(item, req, mode),
        )

    def _on_reminder_modal(
        self,
        item: CalendarViewItemResponse,
        req: CalendarReminderCreateRequest | None,
        mode: str,
    ) -> None:
        if req is None:
            return
        self._run_mutation(
            lambda: self._create_reminder_op(req, mode),
            reselect_item_id=item.id,
            success_message="Reminder scheduled",
        )

    async def _create_reminder_op(
        self, req: CalendarReminderCreateRequest, mode: str
    ) -> None:
        scope = self._get_scope_service()
        if scope is not None:
            await scope.create_reminder(req, mode=mode)

    def action_open_linked(self) -> None:
        from tldw_chatbook.UI.Calendar.calendar_models import (
            resolve_internal_link_target,
        )

        item = self._selected_item()
        if item is None:
            return
        target = resolve_internal_link_target(item)
        if target is None:
            return
        tab_id, context = target
        app_obj = self._app_owner()
        nav_fn = getattr(app_obj, "navigate_to_tab", None)
        if callable(nav_fn):
            nav_fn(tab_id, context)
            return
        self.post_message(NavigateToScreen(tab_id, context))

    # -- CalDAV sync message handlers ----------------------------------------

    def on_add_account_requested(self, event: AddAccountRequested) -> None:
        from tldw_chatbook.UI.Calendar.calendar_modals import CalDavAccountModal

        event.stop()
        if self._effective_source_mode() != "server":
            self.notify(
                "External CalDAV requires Server mode.",
                severity="warning",
                markup=False,
            )
            return
        self.app.push_screen(
            CalDavAccountModal(server_base_url=self._resolve_server_base_url()),
            callback=self._on_caldav_account_modal,
        )

    def _on_caldav_account_modal(
        self, req: ExternalCalendarAccountCreateRequest | None
    ) -> None:
        if req is None:
            return
        self._run_mutation(
            lambda: self._create_caldav_account_op(req),
            success_message=f"Added CalDAV account '{req.display_name}'",
        )

    async def _create_caldav_account_op(
        self, req: ExternalCalendarAccountCreateRequest
    ) -> None:
        scope = self._get_scope_service()
        if scope is not None:
            await scope.create_external_calendar_account(req, mode="server")

    def on_account_action_requested(self, event: AccountActionRequested) -> None:
        event.stop()
        if event.action == "delete":
            self.app.push_screen(
                ConfirmationDialog(
                    title="Delete CalDAV Account",
                    message=f"Delete external CalDAV account #{event.account_id}?",
                    confirm_label="Delete",
                    cancel_label="Cancel",
                ),
                callback=lambda ok: self._on_delete_account_confirmed(event.account_id, ok),
            )
            return
        self._account_action_worker(event.action, event.account_id)

    def _on_delete_account_confirmed(self, account_id: int, confirmed: bool | None) -> None:
        if confirmed is True:
            self._account_action_worker("delete", account_id)

    @work(exclusive=False, group="calendar-mutation")
    async def _account_action_worker(self, action: str, account_id: int) -> None:
        scope = self._get_scope_service()
        if scope is None:
            return
        try:
            if action == "verify":
                res = await scope.verify_external_calendar_account(
                    account_id, mode="server"
                )
                if getattr(res, "verified", False):
                    self.notify(
                        f"Account #{account_id} verified ({res.status})",
                        markup=False,
                    )
                else:
                    self.notify(
                        f"Account #{account_id} verification failed: {getattr(res, 'error', None) or res.status}",
                        severity="warning",
                        markup=False,
                    )
                self.refresh_calendar()
            elif action == "discover":
                res = await scope.discover_external_calendars(account_id, mode="server")
                if (
                    not self.is_mounted
                    or self._effective_source_mode() != "server"
                    or not any(a.id == account_id for a in self._sync_accounts)
                ):
                    return
                discovered = list(getattr(res, "items", ()) or ())
                self._discovered_by_account[account_id] = discovered
                self._sync_views_and_inspector()
                self.notify(
                    f"Discovered {len(discovered)} remote calendar(s) for account #{account_id}",
                    markup=False,
                )
            elif action == "revoke":
                await scope.revoke_external_calendar_account(account_id, mode="server")
                self.notify(f"Revoked account #{account_id}", markup=False)
                self.refresh_calendar()
            elif action == "delete":
                await scope.delete_external_calendar_account(account_id, mode="server")
                self._sync_accounts = [
                    a for a in self._sync_accounts if a.id != account_id
                ]
                self._discovered_by_account.pop(account_id, None)
                self.notify(f"Deleted account #{account_id}", markup=False)
                self.refresh_calendar()
        except Exception as exc:  # noqa: BLE001
            self._handle_operation_error(exc)

    def on_bind_remote_calendar_requested(
        self, event: BindRemoteCalendarRequested
    ) -> None:
        from tldw_chatbook.UI.Calendar.calendar_modals import CalDavBindingModal

        event.stop()
        self.app.push_screen(
            CalDavBindingModal(
                account_id=event.account_id,
                remote_calendar_id=event.remote_calendar_id,
                remote_display_name=event.remote_display_name,
                calendars=self._calendars,
                provider_capabilities=event.provider_capabilities,
            ),
            callback=self._on_caldav_binding_modal,
        )

    def _on_caldav_binding_modal(
        self, req: ExternalCalendarBindingCreateRequest | None
    ) -> None:
        if req is None:
            return
        self._run_mutation(
            lambda: self._create_caldav_binding_op(req),
            success_message="Bound remote CalDAV calendar",
        )

    async def _create_caldav_binding_op(
        self, req: ExternalCalendarBindingCreateRequest
    ) -> None:
        scope = self._get_scope_service()
        if scope is not None:
            await scope.create_external_calendar_binding(req, mode="server")

    def on_binding_action_requested(self, event: BindingActionRequested) -> None:
        event.stop()
        if event.action == "delete":
            self.app.push_screen(
                ConfirmationDialog(
                    title="Delete Calendar Binding",
                    message=f"Delete CalDAV binding #{event.binding_id}?",
                    confirm_label="Delete",
                    cancel_label="Cancel",
                ),
                callback=lambda ok: self._on_delete_binding_confirmed(event.binding_id, ok),
            )
            return
        self._binding_action_worker(event.action, event.binding_id)

    def _on_delete_binding_confirmed(self, binding_id: int, confirmed: bool | None) -> None:
        if confirmed is True:
            self._binding_action_worker("delete", binding_id)

    @work(exclusive=False, group="calendar-mutation")
    async def _binding_action_worker(self, action: str, binding_id: int) -> None:
        scope = self._get_scope_service()
        if scope is None:
            return
        try:
            if action == "sync":
                res = await scope.trigger_external_calendar_sync(
                    binding_id, mode="server"
                )
                self.notify(
                    f"Sync {getattr(res, 'status', 'queued')} for binding #{binding_id}",
                    markup=False,
                )
            elif action == "enable":
                await scope.enable_external_calendar_binding(binding_id, mode="server")
                self.notify(f"Enabled binding #{binding_id}", markup=False)
            elif action == "disable":
                await scope.disable_external_calendar_binding(binding_id, mode="server")
                self.notify(f"Disabled binding #{binding_id}", markup=False)
            elif action == "delete":
                await scope.delete_external_calendar_binding(binding_id, mode="server")
                self.notify(f"Deleted binding #{binding_id}", markup=False)
            self.refresh_calendar()
        except Exception as exc:  # noqa: BLE001
            self._handle_operation_error(exc)

    # -- shared mutation runner & error formatting ---------------------------

    def _run_mutation(
        self,
        operation_factory: Callable[[], Awaitable[Any]],
        *,
        reselect_item_id: str | None = None,
        success_message: str | None = None,
    ) -> None:
        if not self.is_mounted:
            return
        self._run_mutation_worker(operation_factory, reselect_item_id, success_message)

    @work(exclusive=False, group="calendar-mutation")
    async def _run_mutation_worker(
        self,
        operation_factory: Callable[[], Awaitable[Any]],
        reselect_item_id: str | None,
        success_message: str | None,
    ) -> None:
        if not self.is_mounted:
            return
        try:
            await operation_factory()
        except Exception as exc:  # noqa: BLE001
            if self.is_mounted:
                self._handle_operation_error(exc)
            return
        if not self.is_mounted:
            return
        if reselect_item_id is not None:
            self._reselect_item_id = reselect_item_id
        if success_message:
            self.notify(success_message, markup=False)
        self.refresh_calendar()

    def _handle_operation_error(self, exc: Exception) -> None:
        from tldw_chatbook.Calendar_Interop.errors import (
            CalendarError,
            CalendarItemNotFound,
            CalendarNotFound,
            CalendarPermissionDenied,
            CalendarRateLimitError,
            CalendarReadOnlyError,
            CalendarRouteDisabledError,
            CalendarSyncError,
            CalendarValidationError,
        )

        if isinstance(exc, CalendarRouteDisabledError):
            self._handle_route_disabled(str(exc))
            self.notify(_ROUTE_DISABLED_RECOVERY_MESSAGE, severity="warning", markup=False)
            return
        if isinstance(exc, (CalendarReadOnlyError, CalendarRateLimitError, PolicyDeniedError)):
            self.notify(str(exc), severity="warning", markup=False)
            return
        if isinstance(exc, (CalendarNotFound, CalendarItemNotFound)):
            self.notify(str(exc), severity="warning", markup=False)
            self.refresh_calendar()
            return
        if isinstance(
            exc,
            (
                CalendarValidationError,
                CalendarPermissionDenied,
                CalendarSyncError,
                CalendarError,
            ),
        ):
            self.notify(str(exc), severity="error", markup=False)
            return
        logger.warning("Calendar operation failed ({})", type(exc).__name__)
        self.notify(f"Calendar operation failed: {exc}", severity="error", markup=False)

    # -- widget event handlers -----------------------------------------------

    def on_filter_changed(self, event: FilterChanged) -> None:
        from tldw_chatbook.UI.Calendar.calendar_models import filter_calendar_items

        event.stop()
        self._filter_state = event.filter_state
        if self._snapshot is not None:
            self._visible_items = filter_calendar_items(
                self._snapshot.items, self._filter_state
            )
            self._resolve_reselection()
            self._sync_views_and_inspector()
            self._sync_footer_shortcuts()

    def on_new_calendar_requested(self, event: NewCalendarRequested) -> None:
        event.stop()
        self.action_new_calendar()

    def on_item_selected(self, event: ItemSelected) -> None:
        event.stop()
        self._select_item(event.item_id, load_annotations=True)

    def on_item_action_requested(self, event: ItemActionRequested) -> None:
        event.stop()
        if event.item_id is not None and event.item_id != self._selected_item_id:
            self._select_item(event.item_id, load_annotations=False)
        dispatch = {
            "edit_item": self.action_edit_item,
            "delete_item": self.action_delete_item,
            "copy_item": self.action_copy_item,
            "create_reminder": self.action_create_reminder,
            "edit_tags": self.action_edit_tags,
            "add_annotation": self.action_add_annotation,
            "manage_links": self.action_manage_links,
            "open_linked": self.action_open_linked,
        }
        handler = dispatch.get(event.action)
        if handler is not None:
            handler()

    @on(Button.Pressed)
    def _on_header_button_pressed(self, event: Button.Pressed) -> None:
        btn_id = event.button.id
        if not btn_id:
            return
        handlers: dict[str, Callable[[], None]] = {
            "calendar-btn-agenda": lambda: self.action_set_view("agenda"),
            "calendar-btn-week": lambda: self.action_set_view("week"),
            "calendar-btn-sync": lambda: self.action_set_view("sync"),
            "calendar-btn-prev": self.action_prev_window,
            "calendar-btn-today": self.action_jump_today,
            "calendar-btn-next": self.action_next_window,
            "calendar-btn-source": self.action_switch_source,
            "calendar-btn-new-item": self.action_new_item,
            "calendar-btn-refresh": self.action_refresh_calendar,
            "calendar-recovery-local-btn": lambda: self._switch_source_worker("local"),
        }
        handler = handlers.get(btn_id)
        if handler is not None:
            event.stop()
            handler()

    def on_descendant_focus(self, event: events.DescendantFocus) -> None:
        del event
        if self.is_mounted:
            self._sync_footer_shortcuts()

    def on_descendant_blur(self, event: events.DescendantBlur) -> None:
        del event
        if self.is_mounted:
            self._sync_footer_shortcuts()


__all__ = ["CalendarScreen"]
