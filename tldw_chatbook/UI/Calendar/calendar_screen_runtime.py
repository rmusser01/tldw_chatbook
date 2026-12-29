"""Lazily-imported lifecycle, state persistence, and runtime/source helpers for CalendarScreen."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import date, datetime
from typing import TYPE_CHECKING, Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from textual.css.query import QueryError
from textual.events import Resize
from textual.widgets import Input

from tldw_chatbook.UI.Navigation.main_navigation import MainNavigationBar
from tldw_chatbook.UI.Navigation.screen_state_store import RuntimeIdentity

if TYPE_CHECKING:
    from tldw_chatbook.UI.Calendar.calendar_screen import CalendarScreen


# -- selection & lifecycle ---------------------------------------------------


def select_item_by_title(screen: CalendarScreen, title: str) -> bool:
    """Select the first visible item matching ``title`` synchronously."""
    needle = title.strip()
    if not needle:
        return False
    matched = next(
        (item for item in screen._visible_items if item.title == needle),
        None,
    )
    if matched is None:
        lowered = needle.casefold()
        matched = next(
            (
                item
                for item in screen._visible_items
                if item.title.strip().casefold() == lowered
            ),
            None,
        )
    if matched is None:
        return False
    screen._select_item(matched.id, load_annotations=True)
    return True


def _current_width(screen: CalendarScreen) -> int:
    width = screen.size.width if screen.size is not None else 0
    if width <= 0:
        width = screen._last_width
    if width <= 0:
        app = screen._safe_app()
        if app is not None:
            try:
                app_size = app.size
            except Exception:  # noqa: BLE001
                app_size = None
            if app_size is not None:
                width = app_size.width
    return max(0, int(width))


def sync_responsive_panes(
    screen: CalendarScreen,
    *,
    width: int | None = None,
    initial: bool = False,
) -> None:
    """Auto-collapse Calendar sidebars at narrow widths and on grid views below 130 cols."""
    from tldw_chatbook.UI.Calendar.calendar_screen import (
        _GRID_VIEW_INSPECTOR_COLLAPSE_WIDTH,
        _GRID_VIEW_MODES,
        _NARROW_FILTER_COLLAPSE_WIDTH,
    )

    resolved_width = _current_width(screen) if width is None else int(width)
    if resolved_width <= 0:
        return
    prev_width = screen._last_width
    crossed_narrow = resolved_width < _NARROW_FILTER_COLLAPSE_WIDTH and (
        initial or prev_width == 0 or prev_width >= _NARROW_FILTER_COLLAPSE_WIDTH
    )
    if crossed_narrow:
        screen._filter_rail_open = False
        if screen._inspector_open and not screen._inspector_user_toggled:
            screen._inspector_auto_collapsed_for_grid = True
        screen._inspector_open = False
    elif (
        resolved_width < _GRID_VIEW_INSPECTOR_COLLAPSE_WIDTH
        and screen._view_mode in _GRID_VIEW_MODES
        and not screen._inspector_user_toggled
    ):
        if screen._inspector_open:
            screen._inspector_open = False
            screen._inspector_auto_collapsed_for_grid = True
    elif (
        screen._inspector_auto_collapsed_for_grid
        and not screen._inspector_user_toggled
        and (
            resolved_width >= _GRID_VIEW_INSPECTOR_COLLAPSE_WIDTH
            or (
                resolved_width >= _NARROW_FILTER_COLLAPSE_WIDTH
                and screen._view_mode not in _GRID_VIEW_MODES
            )
        )
    ):
        screen._inspector_open = True
        screen._inspector_auto_collapsed_for_grid = False
    screen._last_width = resolved_width


def on_mount(screen: CalendarScreen) -> None:
    """Initialize layout responsiveness, header, footer, focus, and initial refresh."""
    screen._runtime_identity_key = screen._current_runtime_identity_key()
    sync_responsive_panes(screen, initial=True)
    screen._sync_header()
    screen._sync_pane_visibility()
    screen._sync_footer_shortcuts()
    screen.call_after_refresh(screen._focus_main_pane_if_unfocused)
    screen.refresh_calendar()
    screen._maybe_auto_sync_on_open()


def on_resize(screen: CalendarScreen, event: Resize) -> None:
    """Auto-collapse sidebars when crossing below the narrow or grid-view thresholds."""
    width = event.size.width
    if width > 0:
        sync_responsive_panes(screen, width=width)
    if screen.is_mounted:
        screen._sync_pane_visibility()


def on_screen_resume(screen: CalendarScreen) -> None:
    """Reset source-scoped state if runtime identity changed while inactive, then refresh."""
    current_identity = screen._current_runtime_identity_key()
    if (
        screen._runtime_identity_key is not None
        and current_identity != screen._runtime_identity_key
    ):
        screen._reset_for_source_change(current_identity[0])
    screen._runtime_identity_key = current_identity
    screen.refresh_calendar()
    screen._maybe_auto_sync_on_open()


async def handle_runtime_backend_changed(
    screen: CalendarScreen, runtime_backend: str
) -> None:
    """Reset source-scoped UI state when global runtime source flips."""
    normalized = str(runtime_backend or "").strip().lower()
    if normalized not in {"local", "server"}:
        return
    screen._reset_for_source_change(normalized)
    screen._runtime_identity_key = (
        normalized,
        screen._current_runtime_identity_key()[1],
    )
    if screen.is_mounted:
        screen._sync_header()
        screen._sync_pane_visibility()
        screen._sync_footer_shortcuts()
        screen.refresh_calendar()


def on_runtime_source_changed(screen: CalendarScreen) -> None:
    """Handle runtime source notifications by resetting source-scoped state."""
    current = screen._current_runtime_identity_key()
    screen._reset_for_source_change(current[0])
    screen._runtime_identity_key = current
    if screen.is_mounted:
        screen._sync_header()
        screen._sync_pane_visibility()
        screen._sync_footer_shortcuts()
        screen.refresh_calendar()


def save_state(screen: CalendarScreen) -> dict[str, Any]:
    """Serialize lightweight screen navigation state."""
    return {
        "view_mode": screen._view_mode,
        "anchor_date": screen._anchor_date.isoformat(),
        "filter_rail_open": screen._filter_rail_open,
        "inspector_open": screen._inspector_open,
        "selected_item_id": screen._selected_item_id,
    }


def restore_state(screen: CalendarScreen, state: Mapping[str, Any]) -> None:
    """Restore lightweight screen navigation state."""
    if not isinstance(state, Mapping):
        return
    view_mode = state.get("view_mode")
    if view_mode in {"agenda", "week", "month", "day", "free_busy", "sync"}:
        screen._view_mode = view_mode  # type: ignore[assignment]
    raw_anchor = state.get("anchor_date")
    if isinstance(raw_anchor, str) and raw_anchor.strip():
        try:
            screen._anchor_date = date.fromisoformat(raw_anchor.strip())
        except ValueError:
            pass
    if isinstance(state.get("filter_rail_open"), bool):
        screen._filter_rail_open = bool(state["filter_rail_open"])
    if isinstance(state.get("inspector_open"), bool):
        screen._inspector_open = bool(state["inspector_open"])
    raw_selected = state.get("selected_item_id")
    screen._selected_item_id = str(raw_selected) if raw_selected else None
    if screen.is_mounted:
        screen._sync_header()
        screen._sync_pane_visibility()
        screen._sync_footer_shortcuts()


def apply_navigation_context(
    screen: CalendarScreen, context: Mapping[str, Any]
) -> None:
    """Apply incoming cross-screen navigation context (pre-mount or live)."""
    if not isinstance(context, Mapping):
        return

    from tldw_chatbook.Constants import (
        CALENDAR_NAV_CONTEXT_ANCHOR_DATE,
        CALENDAR_NAV_CONTEXT_CALENDAR_ITEM_ID,
        CALENDAR_NAV_CONTEXT_ITEM_ID,
        CALENDAR_NAV_CONTEXT_SOURCE_MODE,
        CALENDAR_NAV_CONTEXT_VIEW_MODE,
    )
    from tldw_chatbook.UI.Calendar.calendar_models import CalendarFilterState

    raw_item_id = context.get(CALENDAR_NAV_CONTEXT_ITEM_ID)
    target_item_id = (
        raw_item_id.strip()
        if isinstance(raw_item_id, str) and raw_item_id.strip()
        else None
    )

    raw_cal_item_id = context.get(CALENDAR_NAV_CONTEXT_CALENDAR_ITEM_ID)
    target_calendar_item_id = (
        raw_cal_item_id
        if (
            isinstance(raw_cal_item_id, int)
            and not isinstance(raw_cal_item_id, bool)
            and raw_cal_item_id > 0
        )
        else None
    )

    targeting_item = (
        target_item_id is not None or target_calendar_item_id is not None
    )
    changed = False
    source_changed = False

    raw_view_mode = context.get(CALENDAR_NAV_CONTEXT_VIEW_MODE)
    normalized_view = (
        raw_view_mode.strip().lower() if isinstance(raw_view_mode, str) else ""
    )
    if normalized_view in {"agenda", "week"}:
        screen._view_mode = normalized_view  # type: ignore[assignment]
        changed = True
    elif targeting_item:
        screen._view_mode = "agenda"
        changed = True

    raw_anchor = context.get(CALENDAR_NAV_CONTEXT_ANCHOR_DATE)
    if isinstance(raw_anchor, str) and raw_anchor.strip():
        try:
            screen._anchor_date = date.fromisoformat(raw_anchor.strip())
            changed = True
        except ValueError:
            pass

    raw_source = context.get(CALENDAR_NAV_CONTEXT_SOURCE_MODE)
    if isinstance(raw_source, str):
        normalized_source = raw_source.strip().lower()
        if normalized_source in {"local", "server"} and (
            normalized_source != "server" or screen._is_server_configured()
        ):
            prev_mode = screen._effective_source_mode()
            active_source = screen._current_runtime_identity_key()[0]
            desired_override = (
                None if normalized_source == active_source else normalized_source
            )
            screen._source_mode_override = desired_override
            source_changed = screen._effective_source_mode() != prev_mode
            if source_changed:
                screen._reset_for_source_change(normalized_source)
                screen._source_mode_override = desired_override
            changed = True

    if targeting_item:
        screen._filter_state = CalendarFilterState()
        screen._reselect_item_id = target_item_id
        screen._reselect_calendar_item_id = target_calendar_item_id
        changed = True

    if not changed or not screen.is_mounted:
        return

    if targeting_item or source_changed:
        try:
            from tldw_chatbook.UI.Calendar.calendar_widgets import (
                CalendarFilterRail,
            )

            rail = screen.query_one("#calendar-filter-rail", CalendarFilterRail)
            rail.update_state(screen._calendars, screen._filter_state)
        except QueryError:
            pass

    screen._sync_header()
    screen._sync_pane_visibility()
    screen._sync_footer_shortcuts()
    screen.refresh_calendar()


# -- service & runtime helpers -----------------------------------------------


def default_timezone_name() -> str:
    """Resolve the local system IANA timezone name, falling back to UTC."""
    try:
        tzinfo = datetime.now().astimezone().tzinfo
        key = getattr(tzinfo, "key", None)
        if isinstance(key, str) and key.strip():
            ZoneInfo(key.strip())
            return key.strip()
    except (ZoneInfoNotFoundError, ValueError):
        pass
    return "UTC"


def current_runtime_identity_key(screen: CalendarScreen) -> tuple[str, str | None]:
    """Return ``(active_source, active_server_id)`` from runtime policy or scope."""
    owner = screen._app_owner()
    runtime_policy = getattr(owner, "runtime_policy", None)
    runtime_state = getattr(runtime_policy, "state", None)
    if runtime_state is not None:
        try:
            ident = RuntimeIdentity.from_state(runtime_state)
            return (ident.active_source, ident.active_server_id)
        except Exception:  # noqa: BLE001
            pass
    scope = screen._get_scope_service()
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


def is_server_configured(screen: CalendarScreen) -> bool:
    """Return True when a server Calendar backend is configured and reachable."""
    scope = screen._get_scope_service()
    if scope is None:
        return False
    server_svc = getattr(scope, "server_service", None)
    if server_svc is None:
        return False
    owner = screen._app_owner()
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


def has_active_backend(screen: CalendarScreen) -> bool:
    """Return True when the effective source mode has an available backend."""
    scope = screen._get_scope_service()
    if scope is None:
        return False
    mode = screen._effective_source_mode()
    if mode == "server":
        return screen._is_server_configured()
    return getattr(scope, "local_service", None) is not None


def effective_source_mode(screen: CalendarScreen) -> str:
    """Resolve the active Calendar source mode (``local`` or ``server``)."""
    if screen._source_mode_override in {"local", "server"}:
        if (
            screen._source_mode_override == "server"
            and not screen._is_server_configured()
        ):
            return "local"
        return screen._source_mode_override
    scope = screen._get_scope_service()
    if scope is not None:
        provider = getattr(scope, "active_source_provider", None)
        if callable(provider):
            raw = provider()
            if hasattr(raw, "active_source"):
                raw = raw.active_source
            normalized = str(raw or "local").strip().lower()
            if normalized in {"local", "server"}:
                if normalized == "server" and not screen._is_server_configured():
                    return "local"
                return normalized
    return "local"


def resolve_server_base_url(screen: CalendarScreen) -> str | None:
    """Resolve the configured companion tldw_server base URL if available."""
    scope = screen._get_scope_service()
    server_svc = (
        getattr(scope, "server_service", None) if scope is not None else None
    )
    client = getattr(server_svc, "client", None)
    if client is not None and getattr(client, "base_url", None):
        return str(client.base_url)
    owner = screen._app_owner()
    provider = getattr(owner, "server_context_provider", None)
    if provider is not None and getattr(provider, "base_url", None):
        return str(provider.base_url)
    cfg = getattr(owner, "app_config", None)
    if isinstance(cfg, Mapping):
        tldw_api = cfg.get("tldw_api")
        if isinstance(tldw_api, Mapping) and tldw_api.get("base_url"):
            return str(tldw_api["base_url"])
    return None


def reset_for_source_change(screen: CalendarScreen, next_source: str) -> None:
    """Clear source-scoped caches, selections, and filter state on source flip."""
    del next_source
    from tldw_chatbook.UI.Calendar.calendar_models import CalendarFilterState

    screen._source_mode_override = None
    screen._filter_state = CalendarFilterState()
    screen._discovered_by_account.clear()
    screen._route_disabled = False
    screen._last_error = None
    screen._selected_item_id = None
    screen._reselect_item_id = None
    screen._reselect_calendar_item_id = None
    screen._reselect_follow_day = False
    screen._selected_annotations = []
    screen._sync_accounts = []
    screen._sync_bindings = []
    screen._sync_events = []
    screen._snapshot = None
    screen._calendars = []
    screen._visible_items = []


def focus_main_pane_if_unfocused(screen: CalendarScreen) -> None:
    """Move focus onto ``#calendar-main-pane`` if unfocused or on top nav bar."""
    if not screen.is_mounted or not screen.is_running:
        return
    focused = screen._safe_focused()
    if isinstance(focused, Input):
        return
    try:
        main_pane = screen.query_one("#calendar-main-pane")
    except QueryError:
        return
    if focused is None or any(
        isinstance(anc, MainNavigationBar)
        for anc in getattr(focused, "ancestors", ())
    ):
        screen.set_focus(main_pane, scroll_visible=False)
