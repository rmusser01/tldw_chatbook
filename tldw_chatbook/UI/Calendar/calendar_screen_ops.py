"""Lazily-imported async/CRUD/modal/sync operations backing CalendarScreen.

Kept in a separate module so importing ``CalendarScreen`` during the background
screen-module pre-import pass does not pay the LOC cost of snapshot loading,
CRUD modal callbacks, CalDAV sync actions, or error translation until the user
opens Calendar.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
from datetime import date, datetime, time, timedelta, timezone
from typing import TYPE_CHECKING, Any
from zoneinfo import ZoneInfo

from loguru import logger
from textual.css.query import NoMatches, QueryError

from tldw_chatbook.UI.Navigation.main_navigation import NavigateToScreen
from tldw_chatbook.Widgets.confirmation_dialog import ConfirmationDialog
from tldw_chatbook.runtime_policy.types import PolicyDeniedError

if TYPE_CHECKING:
    from tldw_chatbook.UI.Calendar.calendar_models import CalendarSnapshot
    from tldw_chatbook.UI.Calendar.calendar_screen import CalendarScreen
    from tldw_chatbook.tldw_api.calendar_schemas import (
        CalendarAnnotationCreateRequest,
        CalendarCreateRequest,
        CalendarItemCreateRequest,
        CalendarItemUpdateRequest,
        CalendarLinkResponse,
        CalendarReminderCreateRequest,
        CalendarSyncEventResponse,
        CalendarViewItemResponse,
        ExternalCalendarAccountResponse,
        ExternalCalendarBindingResponse,
    )


def _local_midnight(day: date, tz_obj: ZoneInfo) -> datetime:
    """Return DST-normalized local midnight for ``day`` in ``tz_obj``."""
    wall = datetime.combine(day, time.min, tzinfo=tz_obj)
    return wall.astimezone(timezone.utc).astimezone(tz_obj)


def is_screen_active(
    screen: CalendarScreen, expected_mode: str | None = None
) -> bool:
    """Return True when ``screen`` is mounted, running, and still on ``expected_mode``."""
    if not screen.is_mounted or not getattr(screen, "is_running", True):
        return False
    if expected_mode is not None and screen._effective_source_mode() != expected_mode:
        return False
    return True


def scope_call(
    screen: CalendarScreen,
    method_name: str,
    *args: Any,
    **kwargs: Any,
) -> Callable[[], Awaitable[Any]]:
    """Build a lazy mutation thunk calling ``scope.<method_name>(*args, **kwargs)``."""

    async def _op() -> Any:
        scope = screen._get_scope_service()
        if scope is None:
            return None
        return await getattr(scope, method_name)(*args, **kwargs)

    return _op


# -- snapshot, annotation, source-switch, and mutation workers ---------------


async def run_load_snapshot(screen: CalendarScreen) -> None:
    """Execute the CalendarScreen refresh worker body."""
    from tldw_chatbook.Calendar_Interop.errors import (
        CalendarError,
        CalendarRouteDisabledError,
    )

    mode = screen._effective_source_mode()
    try:
        if screen.snapshot_loader is not None:
            snapshot = await screen.snapshot_loader()
            accounts: list[ExternalCalendarAccountResponse] = []
            bindings: list[ExternalCalendarBindingResponse] = []
            sync_events: list[CalendarSyncEventResponse] = []
        else:
            snapshot, accounts, bindings, sync_events = (
                await screen._default_snapshot_loader()
            )
    except CalendarRouteDisabledError as exc:
        if mode == "server" and is_screen_active(screen, mode):
            screen._handle_route_disabled(str(exc))
        return
    except (PolicyDeniedError, CalendarError) as exc:
        if not is_screen_active(screen, mode):
            return
        screen._route_disabled = False
        screen._last_error = str(exc) or type(exc).__name__
        screen._render_error_state(screen._last_error)
        screen.notify(screen._last_error, severity="warning", markup=False)
        return
    except Exception as exc:  # noqa: BLE001 - load errors surface in callout, never crash
        logger.warning("Calendar refresh failed ({})", type(exc).__name__)
        if not is_screen_active(screen, mode):
            return
        screen._route_disabled = False
        screen._last_error = f"Calendar refresh failed: {exc}"
        screen._render_error_state(screen._last_error)
        screen.notify(screen._last_error, severity="error", markup=False)
        return

    if not is_screen_active(screen):
        return
    if screen.snapshot_loader is None and screen._effective_source_mode() != mode:
        return
    screen._route_disabled = bool(snapshot.route_disabled)
    screen._last_error = snapshot.error_message
    screen._sync_accounts = accounts
    screen._sync_bindings = bindings
    screen._sync_events = sync_events
    screen._apply_snapshot(snapshot)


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
        acct_resp = await scope.list_external_calendar_accounts(mode=mode)
        accounts = list(getattr(acct_resp, "items", ()) or ())
        seen_binding_ids: set[int] = set()
        for acct in accounts:
            bind_resp = await scope.list_external_calendar_bindings(
                acct.id, mode=mode
            )
            for binding in getattr(bind_resp, "items", ()) or ():
                if binding.id not in seen_binding_ids:
                    seen_binding_ids.add(binding.id)
                    bindings.append(binding)
        seen_event_ids: set[int] = set()
        for binding in bindings:
            ev_resp = await scope.list_external_calendar_binding_sync_events(
                binding.id, limit=10, mode=mode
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
        if mode == "local" and screen._effective_source_mode() == "local":
            from tldw_chatbook.Calendar_Interop.calendar_config import (
                get_auto_sync_caldav_on_open,
            )

            screen._auto_sync_on_open = get_auto_sync_caldav_on_open()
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
        from tldw_chatbook.UI.Calendar.calendar_models import month_grid_bounds

        tz_obj = ZoneInfo(tz_name)
        if view_mode == "month":
            grid_start, grid_end = month_grid_bounds(screen._anchor_date)
            start_dt = _local_midnight(grid_start, tz_obj)
            end_dt = _local_midnight(grid_end + timedelta(days=1), tz_obj)
        elif view_mode == "day":
            start_dt = _local_midnight(screen._anchor_date, tz_obj)
            end_dt = _local_midnight(screen._anchor_date + timedelta(days=1), tz_obj)
        elif view_mode == "free_busy":
            start_dt = _local_midnight(week_start, tz_obj)
            end_dt = _local_midnight(week_start + timedelta(days=7), tz_obj)
        else:
            start_dt = _local_midnight(week_start, tz_obj)
            end_dt = _local_midnight(
                week_start + timedelta(days=_AGENDA_WINDOW_DAYS), tz_obj
            )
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


async def run_load_annotations(
    screen: CalendarScreen, view_item_id: str, calendar_item_id: int
) -> None:
    """Fetch authored annotations for the selected item and update the inspector."""
    scope = screen._get_scope_service()
    if scope is None:
        return
    mode = screen._effective_source_mode()
    try:
        resp = await scope.list_annotations(calendar_item_id, mode=mode)
        annotations = list(getattr(resp, "items", ()) or ())
    except Exception:  # noqa: BLE001 - inspector keeps showing metadata without crashing
        return
    if screen._selected_item_id != view_item_id or not is_screen_active(screen, mode):
        return
    screen._selected_annotations = annotations
    from tldw_chatbook.UI.Calendar.calendar_widgets import CalendarItemInspector

    try:
        inspector = screen.query_one("#calendar-inspector", CalendarItemInspector)
        inspector.update_item(
            screen._selected_item(),
            annotations=screen._selected_annotations,
            timezone=screen._timezone,
        )
    except (NoMatches, QueryError):
        pass


async def run_switch_source(screen: CalendarScreen, target_mode: str) -> None:
    """Switch active runtime backend via the app owner or local override."""
    owner = screen._app_owner()
    app_switch = getattr(owner, "handle_runtime_backend_changed", None)
    if callable(app_switch):
        await app_switch(target_mode)
        return
    if not screen.is_mounted:
        return
    screen._reset_for_source_change(target_mode)
    screen._source_mode_override = target_mode
    screen._sync_header()
    screen._sync_pane_visibility()
    screen._sync_footer_shortcuts()
    screen.refresh_calendar()


async def run_mutation_worker(
    screen: CalendarScreen,
    operation_factory: Callable[[], Awaitable[Any]],
    reselect_item_id: str | None,
    success_message: str | None,
    *,
    expected_mode: str | None = None,
) -> None:
    """Run a Calendar mutation thunk with post-await mount/source checks and refresh."""
    if not is_screen_active(screen, expected_mode):
        return
    mode = expected_mode or screen._effective_source_mode()
    try:
        await operation_factory()
    except Exception as exc:  # noqa: BLE001
        if is_screen_active(screen, mode):
            screen._handle_operation_error(exc)
        return
    if not is_screen_active(screen, mode):
        return
    if reselect_item_id is not None:
        screen._reselect_item_id = reselect_item_id
    if success_message:
        screen.notify(success_message, markup=False)
    screen.refresh_calendar()


# -- CRUD & overlay flows ----------------------------------------------------


def action_new_calendar(screen: CalendarScreen) -> None:
    """Open CalendarCreateModal when a backend is available."""
    if not screen._has_active_backend():
        return
    from tldw_chatbook.UI.Calendar.calendar_modals import CalendarCreateModal

    mode = screen._effective_source_mode()

    def _on_dismiss(request: CalendarCreateRequest | None) -> None:
        if request is None or not is_screen_active(screen, mode):
            return
        screen._run_mutation(
            scope_call(screen, "create_calendar", request, mode=mode),
            success_message=f"Created calendar '{request.name}'",
            expected_mode=mode,
        )

    screen.app.push_screen(
        CalendarCreateModal(default_timezone=screen._timezone, source_mode=mode),
        callback=_on_dismiss,
    )


def action_new_item(screen: CalendarScreen) -> None:
    """Guard and launch the new-item modal worker."""
    from tldw_chatbook.UI.Calendar.calendar_screen_view import _ITEM_VIEW_MODES

    if (
        screen._view_mode not in _ITEM_VIEW_MODES
        or screen._route_disabled
        or not screen._has_active_backend()
    ):
        return
    screen._open_new_item_worker()


async def open_new_item_flow(screen: CalendarScreen) -> None:
    """Prepare calendars if needed and open the CalendarItemModal."""
    from tldw_chatbook.Calendar_Interop.errors import CalendarRouteDisabledError
    from tldw_chatbook.UI.Calendar.calendar_extended_views import (
        CalendarFreeBusyView,
        CalendarMonthView,
    )
    from tldw_chatbook.UI.Calendar.calendar_modals import CalendarItemModal
    from tldw_chatbook.UI.Calendar.calendar_widgets import CalendarWeekView
    from tldw_chatbook.tldw_api.calendar_schemas import CalendarItemCreateRequest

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
            if not is_screen_active(screen, mode):
                return
            calendars = [default_cal]
            screen._calendars = calendars
        except CalendarRouteDisabledError as exc:
            if mode == "server" and is_screen_active(screen, mode):
                screen._handle_route_disabled(str(exc))
            return
        except Exception as exc:  # noqa: BLE001
            if is_screen_active(screen, mode):
                screen.notify(
                    f"Cannot prepare calendar: {exc}",
                    severity="error",
                    markup=False,
                )
            return

    if not is_screen_active(screen, mode):
        return

    default_day = screen._anchor_date
    if screen._view_mode == "week":
        try:
            week_view = screen.query_one("#calendar-week-view", CalendarWeekView)
        except (NoMatches, QueryError):
            week_view = None
        if week_view is not None and week_view.buckets:
            default_day = week_view.buckets[week_view.active_day_index][0]
    elif screen._view_mode == "month":
        try:
            default_day = screen.query_one(
                "#calendar-month-view", CalendarMonthView
            ).focused_day
        except (NoMatches, QueryError):
            pass
    elif screen._view_mode == "free_busy":
        try:
            default_day = screen.query_one(
                "#calendar-free-busy-view", CalendarFreeBusyView
            ).active_day
        except (NoMatches, QueryError):
            pass

    def _on_dismiss(
        request: CalendarItemCreateRequest | CalendarItemUpdateRequest | None,
    ) -> None:
        if not isinstance(request, CalendarItemCreateRequest) or not is_screen_active(
            screen, mode
        ):
            return

        async def _create_op() -> None:
            if not is_screen_active(screen, mode):
                return
            svc = screen._get_scope_service()
            if svc is not None:
                created = await svc.create_item(request, mode=mode)
                if is_screen_active(screen, mode):
                    screen._reselect_calendar_item_id = created.id

        screen._run_mutation(
            _create_op,
            success_message=f"Created '{request.title}'",
            expected_mode=mode,
        )

    screen.app.push_screen(
        CalendarItemModal(
            calendars=calendars,
            default_calendar_id=calendars[0].id,
            default_timezone=screen._timezone,
            default_date=default_day.isoformat(),
        ),
        callback=_on_dismiss,
    )


def action_edit_item(screen: CalendarScreen) -> None:
    """Open CalendarItemModal (or occurrence scope selector) for the selected editable item."""
    from tldw_chatbook.UI.Calendar.calendar_modals import (
        CalendarItemModal,
        CalendarOccurrenceScopeModal,
    )
    from tldw_chatbook.UI.Calendar.calendar_models import (
        is_item_editable,
        is_occurrence_edit_locked,
    )
    from tldw_chatbook.tldw_api.calendar_schemas import CalendarItemUpdateRequest

    item = screen._selected_item()
    if item is None or item.calendar_item_id is None or not is_item_editable(item):
        return
    item_id = item.calendar_item_id
    mode = screen._effective_source_mode()
    scope = screen._get_scope_service()

    def _push_series_modal(*, capability_notice: str | None = None) -> None:
        def _on_dismiss(
            patch: CalendarItemCreateRequest | CalendarItemUpdateRequest | None,
        ) -> None:
            if (
                not isinstance(patch, CalendarItemUpdateRequest)
                or not patch.model_fields_set
                or not is_screen_active(screen, mode)
            ):
                return
            screen._run_mutation(
                scope_call(screen, "update_item", item_id, patch, mode=mode),
                reselect_item_id=item.id,
                success_message=f"Updated '{item.title}'",
                expected_mode=mode,
            )

        screen.app.push_screen(
            CalendarItemModal(
                calendars=screen._calendars,
                editing_item=item,
                edit_scope="series",
                capability_notice=capability_notice,
                default_timezone=screen._timezone,
            ),
            callback=_on_dismiss,
        )

    if not is_occurrence_edit_locked(item):
        _push_series_modal()
        return

    occ_start = item.start_at or item.due_at
    supports_exceptions = bool(
        scope is not None
        and hasattr(scope, "supports_occurrence_exceptions")
        and scope.supports_occurrence_exceptions(mode=mode)
    )
    if not supports_exceptions:
        cap_notice = (
            "Connected server does not support per-occurrence recurrence "
            "exceptions; edits apply to the entire series."
        )
        if scope is not None and hasattr(scope, "occurrence_exception_capability"):
            cap_info = scope.occurrence_exception_capability(mode=mode)
            if isinstance(cap_info, Mapping) and cap_info.get("user_message"):
                cap_notice = str(cap_info["user_message"])
        _push_series_modal(capability_notice=cap_notice)
        return
    if not occ_start:
        _push_series_modal(
            capability_notice=(
                "Occurrence start timestamp is unavailable; edits apply to the entire series."
            )
        )
        return

    def _on_scope_selected(chosen_scope: str | None) -> None:
        if not screen.is_mounted or screen._effective_source_mode() != mode:
            return
        if chosen_scope not in {"single", "following", "series"}:
            return
        if chosen_scope == "series":
            _push_series_modal()
            return

        edit_scope = chosen_scope  # "single" or "following"

        def _on_scoped_edit_dismiss(
            patch: CalendarItemCreateRequest | CalendarItemUpdateRequest | None,
        ) -> None:
            if not screen.is_mounted or screen._effective_source_mode() != mode:
                return
            if not isinstance(patch, CalendarItemUpdateRequest) or not patch.model_fields_set:
                return

            if edit_scope == "single":

                async def _single_op() -> None:
                    if not screen.is_mounted or screen._effective_source_mode() != mode:
                        return
                    svc = screen._get_scope_service()
                    if svc is None:
                        return
                    created = await svc.edit_occurrence_single(
                        item_id, occ_start, patch, mode=mode
                    )
                    if (
                        screen.is_mounted
                        and screen._effective_source_mode() == mode
                        and getattr(created, "id", None) is not None
                    ):
                        screen._reselect_calendar_item_id = created.id

                screen._run_mutation(
                    _single_op,
                    success_message=f"Updated occurrence of '{item.title}'",
                )
            else:

                async def _following_op() -> None:
                    if not screen.is_mounted or screen._effective_source_mode() != mode:
                        return
                    svc = screen._get_scope_service()
                    if svc is None:
                        return
                    created = await svc.edit_occurrence_following(
                        item_id, occ_start, patch, mode=mode
                    )
                    if (
                        screen.is_mounted
                        and screen._effective_source_mode() == mode
                        and getattr(created, "id", None) is not None
                    ):
                        screen._reselect_calendar_item_id = created.id

                screen._run_mutation(
                    _following_op,
                    success_message=(
                        f"Updated this and following occurrences of '{item.title}'"
                    ),
                )

        screen.app.push_screen(
            CalendarItemModal(
                calendars=screen._calendars,
                editing_item=item,
                edit_scope=edit_scope,  # type: ignore[arg-type]
                default_timezone=screen._timezone,
            ),
            callback=_on_scoped_edit_dismiss,
        )

    screen.app.push_screen(
        CalendarOccurrenceScopeModal(
            mode="edit",
            item_title=item.title,
            occurrence_label=occ_start,
        ),
        callback=_on_scope_selected,
    )


def action_delete_item(screen: CalendarScreen) -> None:
    """Prompt scope modal or ConfirmationDialog before deleting an editable calendar item."""
    from tldw_chatbook.UI.Calendar.calendar_modals import CalendarOccurrenceScopeModal
    from tldw_chatbook.UI.Calendar.calendar_models import (
        is_item_editable,
        is_occurrence_edit_locked,
    )

    item = screen._selected_item()
    if item is None or item.calendar_item_id is None or not is_item_editable(item):
        return
    item_id = item.calendar_item_id
    mode = screen._effective_source_mode()
    scope = screen._get_scope_service()

    def _on_confirm_series(confirmed: bool | None) -> None:
        if not screen.is_mounted or screen._effective_source_mode() != mode:
            return
        if confirmed is True and is_screen_active(screen, mode):
            screen._run_mutation(
                scope_call(screen, "delete_item", item_id, mode=mode),
                success_message=f"Deleted '{item.title}'",
                expected_mode=mode,
            )

    if not is_occurrence_edit_locked(item):
        screen.app.push_screen(
            ConfirmationDialog(
                title="Delete Calendar Item",
                message=f"Delete '{item.title}'?",
                confirm_label="Delete",
                cancel_label="Cancel",
            ),
            callback=_on_confirm_series,
        )
        return

    occ_start = item.start_at or item.due_at
    supports_exceptions = bool(
        scope is not None
        and hasattr(scope, "supports_occurrence_exceptions")
        and scope.supports_occurrence_exceptions(mode=mode)
    )
    if not supports_exceptions:
        delete_notice = (
            "Connected server does not support cancelling a single occurrence."
        )
        if scope is not None and hasattr(scope, "occurrence_exception_capability"):
            cap_info = scope.occurrence_exception_capability(mode=mode)
            if isinstance(cap_info, Mapping) and cap_info.get("user_message"):
                delete_notice = str(cap_info["user_message"])
        screen.app.push_screen(
            ConfirmationDialog(
                title="Delete Recurring Series",
                message=f"Delete entire recurring series '{item.title}'? {delete_notice}",
                confirm_label="Delete Series",
                cancel_label="Cancel",
            ),
            callback=_on_confirm_series,
        )
        return
    if not occ_start:
        screen.app.push_screen(
            ConfirmationDialog(
                title="Delete Recurring Series",
                message=(
                    f"Delete entire recurring series '{item.title}'? "
                    "Occurrence start timestamp is unavailable; delete the entire series instead."
                ),
                confirm_label="Delete Series",
                cancel_label="Cancel",
            ),
            callback=_on_confirm_series,
        )
        return

    def _on_delete_scope(chosen_scope: str | None) -> None:
        if not screen.is_mounted or screen._effective_source_mode() != mode:
            return
        if chosen_scope == "single":
            screen._run_mutation(
                scope_call(screen, "cancel_occurrence", item_id, occ_start, mode=mode),
                success_message=f"Cancelled occurrence of '{item.title}'",
            )
        elif chosen_scope == "series":
            screen._run_mutation(
                scope_call(screen, "delete_item", item_id, mode=mode),
                success_message=f"Deleted series '{item.title}'",
            )

    screen.app.push_screen(
        CalendarOccurrenceScopeModal(
            mode="delete",
            item_title=item.title,
            occurrence_label=occ_start,
        ),
        callback=_on_delete_scope,
    )


def action_copy_item(screen: CalendarScreen) -> None:
    """Copy the currently selected calendar item to the local calendar."""
    from tldw_chatbook.tldw_api.calendar_schemas import CalendarItemCopyRequest

    item = screen._selected_item()
    if item is None or item.calendar_item_id is None:
        return
    item_id = item.calendar_item_id
    mode = screen._effective_source_mode()

    async def _copy_op() -> None:
        if not is_screen_active(screen, mode):
            return
        scope = screen._get_scope_service()
        if scope is not None:
            copied = await scope.copy_item(
                item_id, CalendarItemCopyRequest(), mode=mode
            )
            if is_screen_active(screen, mode):
                screen._reselect_calendar_item_id = copied.id

    screen._run_mutation(
        _copy_op,
        success_message=f"Copied '{item.title}' to local calendar",
        expected_mode=mode,
    )


def action_edit_tags(screen: CalendarScreen) -> None:
    """Open CalendarTagsModal for the selected item."""
    from tldw_chatbook.UI.Calendar.calendar_modals import CalendarTagsModal
    from tldw_chatbook.tldw_api.calendar_schemas import (
        CalendarLocalTagsUpdateRequest,
    )

    item = screen._selected_item()
    if item is None or item.calendar_item_id is None:
        return
    item_id = item.calendar_item_id
    mode = screen._effective_source_mode()

    def _on_dismiss(tags: list[str] | None) -> None:
        if tags is None or not is_screen_active(screen, mode):
            return
        screen._run_mutation(
            scope_call(
                screen,
                "update_local_tags",
                item_id,
                CalendarLocalTagsUpdateRequest(tags=tags),
                mode=mode,
            ),
            reselect_item_id=item.id,
            success_message="Local tags updated",
            expected_mode=mode,
        )

    screen.app.push_screen(
        CalendarTagsModal(item_title=item.title, current_tags=item.local_tags),
        callback=_on_dismiss,
    )


def action_add_annotation(screen: CalendarScreen) -> None:
    """Open CalendarAnnotationModal for the selected item."""
    from tldw_chatbook.UI.Calendar.calendar_modals import CalendarAnnotationModal

    item = screen._selected_item()
    if item is None or item.calendar_item_id is None:
        return
    item_id = item.calendar_item_id
    mode = screen._effective_source_mode()

    def _on_dismiss(req: CalendarAnnotationCreateRequest | None) -> None:
        if req is None or not is_screen_active(screen, mode):
            return
        screen._run_mutation(
            scope_call(screen, "create_annotation", item_id, req, mode=mode),
            reselect_item_id=item.id,
            success_message="Annotation added",
            expected_mode=mode,
        )

    screen.app.push_screen(
        CalendarAnnotationModal(item_title=item.title),
        callback=_on_dismiss,
    )


def action_manage_links(screen: CalendarScreen) -> None:
    """Launch the worker that opens CalendarLinksModal for the selected item."""
    item = screen._selected_item()
    if item is None or item.calendar_item_id is None:
        return
    screen._open_links_modal_worker(item)


async def open_links_modal_flow(
    screen: CalendarScreen, item: CalendarViewItemResponse
) -> None:
    """Fetch current internal links and open CalendarLinksModal."""
    from tldw_chatbook.Calendar_Interop.errors import CalendarRouteDisabledError
    from tldw_chatbook.UI.Calendar.calendar_modals import CalendarLinksModal

    item_id = item.calendar_item_id
    if item_id is None:
        return
    scope = screen._get_scope_service()
    mode = screen._effective_source_mode()
    links: list[CalendarLinkResponse] = []
    if scope is not None:
        try:
            resp = await scope.list_links(item_id, mode=mode)
            links = list(getattr(resp, "items", ()) or ())
        except CalendarRouteDisabledError as exc:
            if mode == "server" and is_screen_active(screen, mode):
                screen._handle_route_disabled(str(exc))
            return
        except Exception:  # noqa: BLE001 - fall back to opening modal with empty links list
            links = []
    if not is_screen_active(screen, mode):
        return

    def _on_dismiss(result: Mapping[str, Any] | None) -> None:
        if not result or not is_screen_active(screen, mode):
            return
        action = result.get("action")
        if action == "create" and result.get("payload") is not None:
            screen._run_mutation(
                scope_call(
                    screen, "create_link", item_id, result["payload"], mode=mode
                ),
                reselect_item_id=item.id,
                success_message="Internal link added",
                expected_mode=mode,
            )
        elif action == "delete" and result.get("link_id") is not None:
            screen._run_mutation(
                scope_call(
                    screen,
                    "delete_link",
                    item_id,
                    int(result["link_id"]),
                    mode=mode,
                ),
                reselect_item_id=item.id,
                success_message="Internal link removed",
                expected_mode=mode,
            )

    screen.app.push_screen(
        CalendarLinksModal(item_title=item.title, links=links),
        callback=_on_dismiss,
    )


def action_create_reminder(screen: CalendarScreen) -> None:
    """Open CalendarReminderModal prefilled from the selected item."""
    from tldw_chatbook.UI.Calendar.calendar_modals import CalendarReminderModal

    item = screen._selected_item()
    if item is None or item.calendar_item_id is None:
        return
    mode = screen._effective_source_mode()
    default_run = item.start_at or item.due_at or ""
    if default_run and "T" not in default_run and len(default_run) == 10:
        default_run = f"{default_run}T09:00:00+00:00"

    def _on_dismiss(req: CalendarReminderCreateRequest | None) -> None:
        if req is None or not is_screen_active(screen, mode):
            return
        screen._run_mutation(
            scope_call(screen, "create_reminder", req, mode=mode),
            reselect_item_id=item.id,
            success_message="Reminder scheduled",
            expected_mode=mode,
        )

    screen.app.push_screen(
        CalendarReminderModal(
            calendar_item_id=item.calendar_item_id,
            default_title=item.title,
            default_run_at=default_run or None,
            default_timezone=screen._timezone,
        ),
        callback=_on_dismiss,
    )


def action_open_linked(screen: CalendarScreen) -> None:
    """Navigate to an allowlisted internal deep-link target for the selected item."""
    from tldw_chatbook.UI.Calendar.calendar_models import (
        resolve_internal_link_target,
    )

    item = screen._selected_item()
    if item is None:
        return
    target = resolve_internal_link_target(item)
    if target is None:
        return
    tab_id, context = target
    app_obj = screen._app_owner()
    nav_fn = getattr(app_obj, "navigate_to_tab", None)
    if callable(nav_fn):
        nav_fn(tab_id, context)
        return
    screen.post_message(NavigateToScreen(tab_id, context))


# -- error translation -------------------------------------------------------


def handle_operation_error(screen: CalendarScreen, exc: Exception) -> None:
    """Format and surface Calendar operation exceptions on the screen."""
    if not is_screen_active(screen):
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
        if screen._effective_source_mode() != "server":
            return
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
    screen.notify(
        f"Calendar operation failed: {exc}", severity="error", markup=False
    )
