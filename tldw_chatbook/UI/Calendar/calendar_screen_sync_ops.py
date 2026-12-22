"""Lazily-imported local and server CalDAV sync flows for CalendarScreen."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from typing import TYPE_CHECKING

from loguru import logger

from tldw_chatbook.Widgets.confirmation_dialog import ConfirmationDialog

if TYPE_CHECKING:
    from tldw_chatbook.UI.Calendar.calendar_screen import CalendarScreen
    from tldw_chatbook.UI.Calendar.calendar_sync_view import (
        AccountActionRequested,
        AddAccountRequested,
        AutoSyncOnOpenToggled,
        BindRemoteCalendarRequested,
        BindingActionRequested,
    )
    from tldw_chatbook.tldw_api.calendar_schemas import (
        CalDavAccountVerifyRequest,
        ExternalCalendarAccountCreateRequest,
        ExternalCalendarBindingCreateRequest,
    )


def on_add_account_requested(
    screen: CalendarScreen, event: AddAccountRequested
) -> None:
    """Open CalDavAccountModal for the active Calendar source mode."""
    from tldw_chatbook.UI.Calendar.calendar_modals import CalDavAccountModal
    from tldw_chatbook.UI.Calendar.calendar_screen_ops import (
        is_screen_active,
        scope_call,
    )

    event.stop()
    mode = screen._effective_source_mode()

    def _on_dismiss(req: ExternalCalendarAccountCreateRequest | None) -> None:
        if req is None or not is_screen_active(screen, mode):
            return
        screen._run_mutation(
            scope_call(
                screen,
                "create_external_calendar_account",
                req,
                mode=mode,
            ),
            success_message=f"Added CalDAV account '{req.display_name}'",
        )

    screen.app.push_screen(
        CalDavAccountModal(
            server_base_url=screen._resolve_server_base_url() if mode == "server" else None,
            source_mode=mode,
        ),
        callback=_on_dismiss,
    )


def on_account_action_requested(
    screen: CalendarScreen, event: AccountActionRequested
) -> None:
    """Confirm deletion, open re-auth modal, or dispatch verify/discover/revoke."""
    from tldw_chatbook.UI.Calendar.calendar_screen_ops import is_screen_active

    event.stop()
    mode = screen._effective_source_mode()
    if event.action == "delete":
        def _on_delete_confirm(ok: bool | None) -> None:
            if ok is True and is_screen_active(screen, mode):
                screen._account_action_worker(
                    "delete", event.account_id, expected_mode=mode
                )

        screen.app.push_screen(
            ConfirmationDialog(
                title="Delete CalDAV Account",
                message=f"Delete external CalDAV account #{event.account_id}?",
                confirm_label="Delete",
                cancel_label="Cancel",
            ),
            callback=_on_delete_confirm,
        )
        return
    if event.action == "reauth":
        if mode != "local":
            return
        from tldw_chatbook.UI.Calendar.calendar_modals import CalDavReauthModal
        from tldw_chatbook.UI.Calendar.calendar_screen_ops import scope_call

        account = next(
            (a for a in screen._sync_accounts if a.id == event.account_id), None
        )
        display_name = (
            account.display_name
            if account is not None
            else f"Account #{event.account_id}"
        )
        meta = (
            account.account_metadata
            if account is not None and isinstance(account.account_metadata, Mapping)
            else {}
        )
        server_url = (
            str(meta.get("server_url")).strip() or None
            if meta.get("server_url")
            else None
        )
        username = (
            str(meta.get("username")).strip() or None
            if meta.get("username")
            else None
        )

        def _on_reauth_dismiss(req: CalDavAccountVerifyRequest | None) -> None:
            if req is None or not is_screen_active(screen, mode):
                return
            screen._run_mutation(
                scope_call(
                    screen,
                    "update_external_calendar_account_credentials",
                    event.account_id,
                    req,
                    mode=mode,
                ),
                success_message=f"Updated credentials for account #{event.account_id}",
            )

        screen.app.push_screen(
            CalDavReauthModal(
                event.account_id,
                display_name,
                server_url=server_url,
                username=username,
            ),
            callback=_on_reauth_dismiss,
        )
        return
    screen._account_action_worker(event.action, event.account_id)


async def execute_account_action(
    screen: CalendarScreen,
    action: str,
    account_id: int,
    *,
    expected_mode: str | None = None,
) -> None:
    """Execute a CalDAV account action (verify/discover/revoke/delete) in active mode."""
    from tldw_chatbook.UI.Calendar.calendar_screen_ops import is_screen_active

    if not is_screen_active(screen, expected_mode):
        return
    scope = screen._get_scope_service()
    if scope is None:
        return
    mode = screen._effective_source_mode()
    try:
        if action == "verify":
            res = await scope.verify_external_calendar_account(account_id, mode=mode)
            if not screen.is_mounted or screen._effective_source_mode() != mode:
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
            res = await scope.discover_external_calendars(account_id, mode=mode)
            if (
                not screen.is_mounted
                or screen._effective_source_mode() != mode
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
            await scope.revoke_external_calendar_account(account_id, mode=mode)
            if not screen.is_mounted or screen._effective_source_mode() != mode:
                return
            screen.notify(f"Revoked account #{account_id}", markup=False)
            screen.refresh_calendar()
        elif action == "delete":
            await scope.delete_external_calendar_account(account_id, mode=mode)
            if not screen.is_mounted or screen._effective_source_mode() != mode:
                return
            screen._sync_accounts = [
                a for a in screen._sync_accounts if a.id != account_id
            ]
            screen._discovered_by_account.pop(account_id, None)
            screen.notify(f"Deleted account #{account_id}", markup=False)
            screen.refresh_calendar()
    except Exception as exc:  # noqa: BLE001
        if screen.is_mounted and screen._effective_source_mode() == mode:
            screen._handle_operation_error(exc)


def on_bind_remote_calendar_requested(
    screen: CalendarScreen, event: BindRemoteCalendarRequested
) -> None:
    """Open CalDavBindingModal for a discovered remote calendar."""
    from tldw_chatbook.UI.Calendar.calendar_modals import CalDavBindingModal
    from tldw_chatbook.UI.Calendar.calendar_screen_ops import (
        is_screen_active,
        scope_call,
    )

    event.stop()
    mode = screen._effective_source_mode()

    def _on_dismiss(req: ExternalCalendarBindingCreateRequest | None) -> None:
        if req is None or not is_screen_active(screen, mode):
            return
        screen._run_mutation(
            scope_call(
                screen,
                "create_external_calendar_binding",
                req,
                mode=mode,
            ),
            success_message="Bound remote CalDAV calendar",
        )

    screen.app.push_screen(
        CalDavBindingModal(
            account_id=event.account_id,
            remote_calendar_id=event.remote_calendar_id,
            remote_display_name=event.remote_display_name,
            calendars=screen._calendars,
            provider_capabilities=event.provider_capabilities,
        ),
        callback=_on_dismiss,
    )


def on_binding_action_requested(
    screen: CalendarScreen, event: BindingActionRequested
) -> None:
    """Confirm destructive binding deletion or dispatch sync/enable/disable."""
    from tldw_chatbook.UI.Calendar.calendar_screen_ops import is_screen_active

    event.stop()
    mode = screen._effective_source_mode()
    if event.action == "delete":
        def _on_delete_confirm(ok: bool | None) -> None:
            if ok is True and is_screen_active(screen, mode):
                screen._binding_action_worker(
                    "delete", event.binding_id, expected_mode=mode
                )

        screen.app.push_screen(
            ConfirmationDialog(
                title="Delete Calendar Binding",
                message=f"Delete CalDAV binding #{event.binding_id}?",
                confirm_label="Delete",
                cancel_label="Cancel",
            ),
            callback=_on_delete_confirm,
        )
        return
    screen._binding_action_worker(event.action, event.binding_id, expected_mode=mode)


async def execute_binding_action(
    screen: CalendarScreen,
    action: str,
    binding_id: int,
    *,
    expected_mode: str | None = None,
) -> None:
    """Execute a CalDAV binding action (sync/enable/disable/delete) in active mode."""
    from tldw_chatbook.UI.Calendar.calendar_screen_ops import is_screen_active

    if not is_screen_active(screen, expected_mode):
        return
    scope = screen._get_scope_service()
    if scope is None:
        return
    mode = screen._effective_source_mode()
    try:
        if action == "sync":
            res = await scope.trigger_external_calendar_sync(binding_id, mode=mode)
            if not screen.is_mounted or screen._effective_source_mode() != mode:
                return
            screen.notify(
                f"Sync {getattr(res, 'status', 'queued')} for binding #{binding_id}",
                markup=False,
            )
        elif action == "enable":
            await scope.enable_external_calendar_binding(binding_id, mode=mode)
            if not screen.is_mounted or screen._effective_source_mode() != mode:
                return
            screen.notify(f"Enabled binding #{binding_id}", markup=False)
        elif action == "disable":
            await scope.disable_external_calendar_binding(binding_id, mode=mode)
            if not screen.is_mounted or screen._effective_source_mode() != mode:
                return
            screen.notify(f"Disabled binding #{binding_id}", markup=False)
        elif action == "delete":
            await scope.delete_external_calendar_binding(binding_id, mode=mode)
            if not screen.is_mounted or screen._effective_source_mode() != mode:
                return
            screen.notify(f"Deleted binding #{binding_id}", markup=False)
        else:
            return
        screen.refresh_calendar()
    except Exception as exc:  # noqa: BLE001
        if screen.is_mounted and screen._effective_source_mode() == mode:
            screen._handle_operation_error(exc)


def on_auto_sync_on_open_toggled(
    screen: CalendarScreen, event: AutoSyncOnOpenToggled
) -> None:
    """Persist the opt-in local overdue auto-sync-on-open preference."""
    from tldw_chatbook.Calendar_Interop.calendar_config import (
        set_auto_sync_caldav_on_open,
    )

    event.stop()
    enabled = bool(event.enabled)
    saved = set_auto_sync_caldav_on_open(enabled)
    if saved:
        screen._auto_sync_on_open = enabled
        return
    screen.notify(
        "Failed to save auto-sync preference.",
        severity="warning",
        markup=False,
    )
    from textual.css.query import NoMatches, QueryError

    from tldw_chatbook.UI.Calendar.calendar_sync_view import CalendarSyncView

    try:
        sync_view = screen.query_one("#calendar-sync-view", CalendarSyncView)
    except (NoMatches, QueryError):
        return
    sync_view.set_auto_sync_on_open(screen._auto_sync_on_open)


def maybe_trigger_auto_sync_on_open(screen: CalendarScreen) -> None:
    """Dispatch one non-blocking overdue auto-sync worker when opted in (no timers)."""
    if not screen.is_mounted or screen._effective_source_mode() != "local":
        return
    if getattr(screen, "_auto_sync_in_flight", False):
        return
    from tldw_chatbook.Calendar_Interop.calendar_config import (
        get_auto_sync_caldav_on_open,
    )

    enabled = get_auto_sync_caldav_on_open()
    screen._auto_sync_on_open = enabled
    if not enabled:
        return
    screen._auto_sync_in_flight = True
    try:
        screen._run_auto_sync_due_bindings()
    except Exception:
        screen._auto_sync_in_flight = False
        raise


async def run_auto_sync_due_bindings(screen: CalendarScreen) -> None:
    """Execute due local CalDAV binding syncs in a worker thread once."""
    from tldw_chatbook.Calendar_Interop.errors import CalendarError

    if not screen.is_mounted or screen._effective_source_mode() != "local":
        screen._auto_sync_in_flight = False
        return
    scope = screen._get_scope_service()
    local_service = getattr(scope, "local_service", None) if scope is not None else None
    sync_fn = getattr(local_service, "sync_due_external_bindings", None)
    if not callable(sync_fn):
        screen._auto_sync_in_flight = False
        return
    screen._auto_sync_in_flight = True
    try:
        outcomes = await asyncio.to_thread(sync_fn, reason="auto_sync_on_open")
    except CalendarError as exc:
        logger.warning(
            "Auto-sync of overdue CalDAV bindings failed ({})", type(exc).__name__
        )
        if screen.is_mounted and screen._effective_source_mode() == "local":
            screen.notify(
                f"Auto-sync failed: {exc}",
                severity="warning",
                markup=False,
            )
        return
    except Exception as exc:  # noqa: BLE001 - background auto-sync must never crash screen
        logger.warning(
            "Auto-sync of overdue CalDAV bindings failed ({})", type(exc).__name__
        )
        if screen.is_mounted and screen._effective_source_mode() == "local":
            screen.notify(
                f"Auto-sync failed ({type(exc).__name__}).",
                severity="warning",
                markup=False,
            )
        return
    finally:
        screen._auto_sync_in_flight = False
    if not screen.is_mounted or screen._effective_source_mode() != "local":
        return
    if outcomes:
        screen.refresh_calendar()
