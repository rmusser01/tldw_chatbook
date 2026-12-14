"""Lazily-imported async/sync operations backing CalendarScreen.

Kept in a separate module so importing ``CalendarScreen`` during the background
screen-module pre-import pass does not pay the LOC cost of snapshot loading,
CalDAV sync actions, or error translation until the user opens Calendar.
"""

from __future__ import annotations

from datetime import date, datetime, time, timedelta
from typing import TYPE_CHECKING, Any
from zoneinfo import ZoneInfo

from loguru import logger
from textual.css.query import NoMatches, QueryError

from tldw_chatbook.runtime_policy.types import PolicyDeniedError

if TYPE_CHECKING:
    from tldw_chatbook.UI.Calendar.calendar_models import CalendarSnapshot
    from tldw_chatbook.UI.Calendar.calendar_screen import CalendarScreen
    from tldw_chatbook.tldw_api.calendar_schemas import (
        CalendarLinkResponse,
        CalendarSyncEventResponse,
        CalendarViewItemResponse,
        ExternalCalendarAccountResponse,
        ExternalCalendarBindingResponse,
    )

async def load_default_snapshot(
    screen: CalendarScreen,
) -> tuple[
    CalendarSnapshot,
    list[ExternalCalendarAccountResponse],
    list[ExternalCalendarBindingResponse],
    list[CalendarSyncEventResponse],
]:
    """Load the active Calendar view snapshot and optional CalDAV sync state."""
    from tldw_chatbook.UI.Calendar.calendar_models import CalendarSnapshot
    from tldw_chatbook.UI.Calendar.calendar_screen import _AGENDA_WINDOW_DAYS

    scope = screen._get_scope_service()
    mode = screen._effective_source_mode()
    view_mode = screen._view_mode
    tz_name = screen._timezone or "UTC"
    week_start = screen._week_start()
    if scope is None:
        return (
            CalendarSnapshot(
                source_mode=mode,
                view_mode=view_mode,
                window_start=week_start,
                window_end=week_start + timedelta(days=6),
                timezone=tz_name,
                error_message="Calendar service is unavailable.",
            ),
            [],
            [],
            [],
        )

    if not screen._has_active_backend():
        return (
            CalendarSnapshot(
                source_mode=mode,
                view_mode=view_mode,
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

    if view_mode == "sync":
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

    if view_mode == "week":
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
            view_mode=view_mode,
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


async def open_new_item_flow(screen: CalendarScreen) -> None:
    """Prepare calendars if needed and open the CalendarItemModal."""
    from tldw_chatbook.Calendar_Interop.errors import CalendarRouteDisabledError
    from tldw_chatbook.UI.Calendar.calendar_modals import CalendarItemModal
    from tldw_chatbook.UI.Calendar.calendar_widgets import CalendarWeekView

    scope = screen._get_scope_service()
    if scope is None:
        return
    mode = screen._effective_source_mode()
    calendars = list(screen._calendars)
    if not calendars:
        try:
            default_cal = await scope.ensure_default_calendar(
                timezone=screen._timezone, mode=mode
            )
            if not screen.is_mounted or screen._effective_source_mode() != mode:
                return
            calendars = [default_cal]
            screen._calendars = calendars
        except CalendarRouteDisabledError as exc:
            if screen.is_mounted and screen._effective_source_mode() == mode:
                screen._handle_route_disabled(str(exc))
            return
        except Exception as exc:  # noqa: BLE001
            if screen.is_mounted and screen._effective_source_mode() == mode:
                screen.notify(
                    f"Cannot prepare calendar: {exc}", severity="error", markup=False
                )
            return

    if not screen.is_mounted or screen._effective_source_mode() != mode:
        return

    default_day = screen._anchor_date
    if screen._view_mode == "week":
        try:
            week_view = screen.query_one("#calendar-week-view", CalendarWeekView)
        except (NoMatches, QueryError):
            week_view = None
        if week_view is not None and week_view.buckets:
            default_day = week_view.buckets[week_view.active_day_index][0]

    screen.app.push_screen(
        CalendarItemModal(
            calendars=calendars,
            default_calendar_id=calendars[0].id,
            default_timezone=screen._timezone,
            default_date=default_day.isoformat(),
        ),
        callback=lambda req: screen._on_create_item_modal(req, mode),
    )


async def open_links_modal_flow(
    screen: CalendarScreen, item: CalendarViewItemResponse
) -> None:
    """Fetch current internal links and open CalendarLinksModal."""
    from tldw_chatbook.Calendar_Interop.errors import CalendarRouteDisabledError
    from tldw_chatbook.UI.Calendar.calendar_modals import CalendarLinksModal

    if item.calendar_item_id is None:
        return
    scope = screen._get_scope_service()
    mode = screen._effective_source_mode()
    links: list[CalendarLinkResponse] = []
    if scope is not None:
        try:
            resp = await scope.list_links(item.calendar_item_id, mode=mode)
            links = list(getattr(resp, "items", ()) or ())
        except CalendarRouteDisabledError as exc:
            if screen.is_mounted and screen._effective_source_mode() == mode:
                screen._handle_route_disabled(str(exc))
            return
        except Exception:  # noqa: BLE001 - fall back to opening modal with empty links list
            links = []
    if not screen.is_mounted or screen._effective_source_mode() != mode:
        return
    screen.app.push_screen(
        CalendarLinksModal(item_title=item.title, links=links),
        callback=lambda res: screen._on_links_modal(item, res, mode),
    )


async def execute_account_action(
    screen: CalendarScreen, action: str, account_id: int
) -> None:
    """Execute a server-mode CalDAV account action (verify/discover/revoke/delete)."""
    scope = screen._get_scope_service()
    if scope is None:
        return
    try:
        if action == "verify":
            res = await scope.verify_external_calendar_account(
                account_id, mode="server"
            )
            if not screen.is_mounted:
                return
            if getattr(res, "verified", False):
                screen.notify(
                    f"Account #{account_id} verified ({res.status})",
                    markup=False,
                )
            else:
                screen.notify(
                    f"Account #{account_id} verification failed: {getattr(res, 'error', None) or res.status}",
                    severity="warning",
                    markup=False,
                )
            screen.refresh_calendar()
        elif action == "discover":
            res = await scope.discover_external_calendars(account_id, mode="server")
            if (
                not screen.is_mounted
                or screen._effective_source_mode() != "server"
                or not any(a.id == account_id for a in screen._sync_accounts)
            ):
                return
            discovered = list(getattr(res, "items", ()) or ())
            screen._discovered_by_account[account_id] = discovered
            screen._sync_views_and_inspector()
            screen.notify(
                f"Discovered {len(discovered)} remote calendar(s) for account #{account_id}",
                markup=False,
            )
        elif action == "revoke":
            await scope.revoke_external_calendar_account(account_id, mode="server")
            if not screen.is_mounted:
                return
            screen.notify(f"Revoked account #{account_id}", markup=False)
            screen.refresh_calendar()
        elif action == "delete":
            await scope.delete_external_calendar_account(account_id, mode="server")
            if not screen.is_mounted:
                return
            screen._sync_accounts = [
                a for a in screen._sync_accounts if a.id != account_id
            ]
            screen._discovered_by_account.pop(account_id, None)
            screen.notify(f"Deleted account #{account_id}", markup=False)
            screen.refresh_calendar()
    except Exception as exc:  # noqa: BLE001
        if screen.is_mounted:
            screen._handle_operation_error(exc)


async def execute_binding_action(
    screen: CalendarScreen, action: str, binding_id: int
) -> None:
    """Execute a server-mode CalDAV binding action (sync/enable/disable/delete)."""
    scope = screen._get_scope_service()
    if scope is None:
        return
    try:
        if action == "sync":
            res = await scope.trigger_external_calendar_sync(
                binding_id, mode="server"
            )
            if not screen.is_mounted:
                return
            screen.notify(
                f"Sync {getattr(res, 'status', 'queued')} for binding #{binding_id}",
                markup=False,
            )
        elif action == "enable":
            await scope.enable_external_calendar_binding(binding_id, mode="server")
            if not screen.is_mounted:
                return
            screen.notify(f"Enabled binding #{binding_id}", markup=False)
        elif action == "disable":
            await scope.disable_external_calendar_binding(binding_id, mode="server")
            if not screen.is_mounted:
                return
            screen.notify(f"Disabled binding #{binding_id}", markup=False)
        elif action == "delete":
            await scope.delete_external_calendar_binding(binding_id, mode="server")
            if not screen.is_mounted:
                return
            screen.notify(f"Deleted binding #{binding_id}", markup=False)
        else:
            return
        screen.refresh_calendar()
    except Exception as exc:  # noqa: BLE001
        if screen.is_mounted:
            screen._handle_operation_error(exc)


def handle_operation_error(screen: CalendarScreen, exc: Exception) -> None:
    """Format and surface Calendar operation exceptions on the screen."""
    if not screen.is_mounted:
        return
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
    from tldw_chatbook.UI.Calendar.calendar_screen import (
        _ROUTE_DISABLED_RECOVERY_MESSAGE,
    )

    if isinstance(exc, CalendarRouteDisabledError):
        screen._handle_route_disabled(str(exc))
        screen.notify(
            _ROUTE_DISABLED_RECOVERY_MESSAGE, severity="warning", markup=False
        )
        return
    if isinstance(
        exc, (CalendarReadOnlyError, CalendarRateLimitError, PolicyDeniedError)
    ):
        screen.notify(str(exc), severity="warning", markup=False)
        return
    if isinstance(exc, (CalendarNotFound, CalendarItemNotFound)):
        screen.notify(str(exc), severity="warning", markup=False)
        screen.refresh_calendar()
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
        screen.notify(str(exc), severity="error", markup=False)
        return
    logger.warning("Calendar operation failed ({})", type(exc).__name__)
    screen.notify(f"Calendar operation failed: {exc}", severity="error", markup=False)
