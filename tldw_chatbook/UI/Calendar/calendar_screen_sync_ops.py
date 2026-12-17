"""Lazily-imported server-mode CalDAV sync flows for CalendarScreen."""

from __future__ import annotations

from typing import TYPE_CHECKING

from tldw_chatbook.Widgets.confirmation_dialog import ConfirmationDialog

if TYPE_CHECKING:
    from tldw_chatbook.UI.Calendar.calendar_screen import CalendarScreen
    from tldw_chatbook.UI.Calendar.calendar_sync_view import (
        AccountActionRequested,
        AddAccountRequested,
        BindRemoteCalendarRequested,
        BindingActionRequested,
    )
    from tldw_chatbook.tldw_api.calendar_schemas import (
        ExternalCalendarAccountCreateRequest,
        ExternalCalendarBindingCreateRequest,
    )


def on_add_account_requested(
    screen: CalendarScreen, event: AddAccountRequested
) -> None:
    """Open CalDavAccountModal when in Server mode."""
    from tldw_chatbook.UI.Calendar.calendar_modals import CalDavAccountModal
    from tldw_chatbook.UI.Calendar.calendar_screen_ops import scope_call

    event.stop()
    if screen._effective_source_mode() != "server":
        screen.notify(
            "External CalDAV requires Server mode.",
            severity="warning",
            markup=False,
        )
        return

    def _on_dismiss(req: ExternalCalendarAccountCreateRequest | None) -> None:
        if req is not None:
            screen._run_mutation(
                scope_call(
                    screen,
                    "create_external_calendar_account",
                    req,
                    mode="server",
                ),
                success_message=f"Added CalDAV account '{req.display_name}'",
            )

    screen.app.push_screen(
        CalDavAccountModal(server_base_url=screen._resolve_server_base_url()),
        callback=_on_dismiss,
    )


def on_account_action_requested(
    screen: CalendarScreen, event: AccountActionRequested
) -> None:
    """Confirm destructive account deletion or dispatch verify/discover/revoke."""
    event.stop()
    if event.action == "delete":
        screen.app.push_screen(
            ConfirmationDialog(
                title="Delete CalDAV Account",
                message=f"Delete external CalDAV account #{event.account_id}?",
                confirm_label="Delete",
                cancel_label="Cancel",
            ),
            callback=lambda ok: (
                screen._account_action_worker("delete", event.account_id)
                if ok is True
                else None
            ),
        )
        return
    screen._account_action_worker(event.action, event.account_id)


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


def on_bind_remote_calendar_requested(
    screen: CalendarScreen, event: BindRemoteCalendarRequested
) -> None:
    """Open CalDavBindingModal for a discovered remote calendar."""
    from tldw_chatbook.UI.Calendar.calendar_modals import CalDavBindingModal
    from tldw_chatbook.UI.Calendar.calendar_screen_ops import scope_call

    event.stop()

    def _on_dismiss(req: ExternalCalendarBindingCreateRequest | None) -> None:
        if req is not None:
            screen._run_mutation(
                scope_call(
                    screen,
                    "create_external_calendar_binding",
                    req,
                    mode="server",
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
    event.stop()
    if event.action == "delete":
        screen.app.push_screen(
            ConfirmationDialog(
                title="Delete Calendar Binding",
                message=f"Delete CalDAV binding #{event.binding_id}?",
                confirm_label="Delete",
                cancel_label="Cancel",
            ),
            callback=lambda ok: (
                screen._binding_action_worker("delete", event.binding_id)
                if ok is True
                else None
            ),
        )
        return
    screen._binding_action_worker(event.action, event.binding_id)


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
