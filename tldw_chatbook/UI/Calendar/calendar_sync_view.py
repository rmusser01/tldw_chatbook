"""External CalDAV Sync view for Local and Server modes."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from typing import Any

from textual import on
from textual.app import ComposeResult
from textual.containers import HorizontalGroup, VerticalGroup, VerticalScroll
from textual.content import Content
from textual.css.query import NoMatches, QueryError
from textual.message import Message
from textual.widgets import Button, Checkbox, Static

from tldw_chatbook.tldw_api.calendar_schemas import (
    CalendarSyncEventResponse,
    ExternalCalendarAccountResponse,
    ExternalCalendarBindingResponse,
    ExternalCalendarDiscoveryItem,
)


class AddAccountRequested(Message):
    """Emitted when the user presses '+ Add Account' in CalDAV Sync view."""


class AccountActionRequested(Message):
    """Emitted when a CalDAV account action button is activated."""

    def __init__(self, action: str, account_id: int) -> None:
        self.action = action
        self.account_id = account_id
        super().__init__()


class BindRemoteCalendarRequested(Message):
    """Emitted when the user requests binding a discovered remote CalDAV calendar."""

    def __init__(
        self,
        account_id: int,
        remote_calendar_id: str,
        remote_display_name: str | None = None,
        provider_capabilities: dict[str, Any] | None = None,
    ) -> None:
        self.account_id = account_id
        self.remote_calendar_id = remote_calendar_id
        self.remote_display_name = remote_display_name
        self.provider_capabilities = provider_capabilities
        super().__init__()


class BindingActionRequested(Message):
    """Emitted when a CalDAV binding action button is activated."""

    def __init__(self, action: str, binding_id: int) -> None:
        self.action = action
        self.binding_id = binding_id
        super().__init__()


class AutoSyncOnOpenToggled(Message):
    """Emitted when the local-mode auto-sync-on-open checkbox is toggled."""

    def __init__(self, enabled: bool) -> None:
        self.enabled = bool(enabled)
        super().__init__()


def _is_binding_overdue(binding: ExternalCalendarBindingResponse) -> bool:
    """Return True when an enabled binding's ``next_scan_at`` is at or before UTC now."""
    if not binding.sync_enabled or binding.disabled_at is not None:
        return False
    raw = binding.next_scan_at
    if not raw:
        return False
    normalized = str(raw).strip()
    if normalized.endswith("Z"):
        normalized = normalized[:-1] + "+00:00"
    try:
        due_at = datetime.fromisoformat(normalized)
    except ValueError:
        return False
    if due_at.tzinfo is None:
        due_at = due_at.replace(tzinfo=timezone.utc)
    return due_at.astimezone(timezone.utc) <= datetime.now(timezone.utc)


class CalendarSyncView(VerticalScroll):
    """View displaying the External CalDAV Sync workbench in local or server mode."""

    def __init__(
        self,
        *,
        source_mode: str = "local",
        accounts: Sequence[ExternalCalendarAccountResponse] = (),
        bindings: Sequence[ExternalCalendarBindingResponse] = (),
        sync_events: Sequence[CalendarSyncEventResponse] = (),
        discovered_by_account: Mapping[int, Sequence[ExternalCalendarDiscoveryItem]]
        | None = None,
        capabilities: Sequence[Mapping[str, Any]] = (),
        auto_sync_on_open: bool = False,
        id: str | None = "calendar-sync-view",
        classes: str | None = None,
    ) -> None:
        super().__init__(id=id, classes=classes)
        self._source_mode = source_mode or "local"
        self._accounts: list[ExternalCalendarAccountResponse] = list(accounts)
        self._bindings: list[ExternalCalendarBindingResponse] = list(bindings)
        self._sync_events: list[CalendarSyncEventResponse] = list(sync_events)
        self._discovered_by_account: dict[int, list[ExternalCalendarDiscoveryItem]] = {
            int(k): list(v) for k, v in (discovered_by_account or {}).items()
        }
        self._capabilities: list[Mapping[str, Any]] = list(capabilities)
        self._auto_sync_on_open = bool(auto_sync_on_open)
        self._bind_targets: dict[str, tuple[int, ExternalCalendarDiscoveryItem]] = {}

    def compose(self) -> ComposeResult:
        self._bind_targets.clear()
        is_local = self._source_mode != "server"
        mode_label = "Local" if is_local else "Server"
        with VerticalGroup(classes="calendar-sync-section h-auto"):
            yield Static(
                f"External CalDAV Sync ({mode_label})",
                classes="section-header",
                markup=False,
            )
            yield Button(
                Content("+ Add Account"),
                id="calendar-sync-add-account",
                variant="primary",
                classes="action-button primary",
            )
            if is_local:
                yield Checkbox(
                    Content("Auto-sync overdue bindings on open"),
                    value=self._auto_sync_on_open,
                    compact=True,
                    id="calendar-sync-auto-open-checkbox",
                    classes="form-checkbox",
                )

        yield Static("CalDAV Accounts", classes="form-section-title", markup=False)
        if not self._accounts:
            yield Static(
                "No external CalDAV accounts configured.",
                id="calendar-sync-no-accounts",
                classes="status-label",
                markup=False,
            )
        else:
            for account in self._accounts:
                yield from self._compose_account_row(account)

        yield Static("Calendar Bindings", classes="form-section-title", markup=False)
        if not self._bindings:
            yield Static(
                "No calendar bindings configured.",
                id="calendar-sync-no-bindings",
                classes="status-label",
                markup=False,
            )
        else:
            for binding in self._bindings:
                yield from self._compose_binding_row(binding)

        yield Static("Sync Event Log", classes="form-section-title", markup=False)
        if not self._sync_events:
            yield Static(
                "No sync events recorded yet.",
                id="calendar-sync-no-events",
                classes="status-label",
                markup=False,
            )
        else:
            for ev in self._sync_events:
                err_part = f" · Error: {ev.error_message}" if ev.error_message else ""
                when = ev.finished_at or ev.started_at or ev.created_at
                summary = (
                    f"[{ev.status}] {ev.event_type} "
                    f"(binding={ev.binding_id if ev.binding_id is not None else '-'}, "
                    f"seen={ev.items_seen}, upserted={ev.items_upserted}, "
                    f"tombstoned={ev.items_tombstoned}) @ {when}{err_part}"
                )
                yield Static(
                    summary,
                    id=f"calendar-sync-event-{ev.id}",
                    classes="ds-event-row",
                    markup=False,
                )

    def _compose_account_row(
        self, account: ExternalCalendarAccountResponse
    ) -> ComposeResult:
        meta = account.account_metadata or {}
        server_url = (
            str(meta.get("server_url")).strip()
            if isinstance(meta, Mapping) and meta.get("server_url")
            else ""
        )
        url_suffix = f" · {server_url}" if server_url else ""
        revoked_suffix = (
            f" · Revoked: {account.revoked_at}" if account.revoked_at else ""
        )
        is_revoked = account.status == "revoked" or account.revoked_at is not None
        needs_reauth = (
            self._source_mode != "server"
            and account.status in {"reauth_required", "revoked", "error"}
        )

        with VerticalGroup(
            id=f"calendar-sync-account-{account.id}", classes="calendar-sync-row"
        ):
            yield Static(
                f"#{account.id} {account.display_name} [{account.provider}] "
                f"({account.status}){url_suffix}{revoked_suffix}",
                id=f"calendar-sync-account-{account.id}-summary",
                markup=False,
            )
            with HorizontalGroup(classes="calendar-sync-actions h-auto"):
                yield Button(
                    Content("Verify"),
                    id=f"calendar-sync-account-verify-{account.id}",
                    classes="action-button",
                )
                yield Button(
                    Content("Discover"),
                    id=f"calendar-sync-account-discover-{account.id}",
                    classes="action-button",
                )
                if needs_reauth:
                    yield Button(
                        Content("Re-auth"),
                        id=f"calendar-sync-account-reauth-{account.id}",
                        variant="warning",
                        classes="action-button",
                    )
                yield Button(
                    Content("Revoke"),
                    id=f"calendar-sync-account-revoke-{account.id}",
                    disabled=is_revoked,
                    classes="action-button",
                )
                yield Button(
                    Content("Delete"),
                    id=f"calendar-sync-account-delete-{account.id}",
                    variant="error",
                    classes="action-button",
                )

            discovered = self._discovered_by_account.get(account.id, ())
            if discovered:
                yield Static(
                    "Discovered Remote Calendars",
                    classes="form-label",
                    markup=False,
                )
                for idx, remote in enumerate(discovered):
                    btn_id = f"calendar-sync-bind-{account.id}-{idx}"
                    self._bind_targets[btn_id] = (account.id, remote)
                    label = remote.remote_display_name or remote.remote_calendar_id
                    with HorizontalGroup(classes="ds-event-row h-auto"):
                        yield Button(
                            Content("Bind"),
                            id=btn_id,
                            variant="primary",
                            classes="action-button",
                        )
                        yield Static(
                            f"{label} ({remote.remote_calendar_id})",
                            classes="w-fill",
                            markup=False,
                        )

    def _compose_binding_row(
        self, binding: ExternalCalendarBindingResponse
    ) -> ComposeResult:
        label = binding.remote_display_name or binding.remote_calendar_id
        state = "Enabled" if binding.sync_enabled else "Disabled"
        due_tag = " [Due]" if _is_binding_overdue(binding) else ""
        last_sync = binding.last_sync_at or "Never"
        interval = (
            f"{binding.sync_interval_minutes}m"
            if binding.sync_interval_minutes is not None
            else "-"
        )
        with VerticalGroup(
            id=f"calendar-sync-binding-{binding.id}", classes="calendar-sync-row"
        ):
            yield Static(
                f"#{binding.id} {label} [{state}]{due_tag} · Calendar #{binding.calendar_id} · "
                f"Interval: {interval} · Last sync: {last_sync}",
                id=f"calendar-sync-binding-{binding.id}-summary",
                markup=False,
            )
            if binding.last_error:
                yield Static(
                    f"Last error: {binding.last_error}",
                    id=f"calendar-sync-binding-{binding.id}-error",
                    classes="calendar-modal-error",
                    markup=False,
                )
            with HorizontalGroup(classes="calendar-sync-actions h-auto"):
                yield Button(
                    Content("Sync Now"),
                    id=f"calendar-sync-binding-sync-{binding.id}",
                    variant="primary",
                    classes="action-button",
                )
                if binding.sync_enabled:
                    yield Button(
                        Content("Disable"),
                        id=f"calendar-sync-binding-disable-{binding.id}",
                        classes="action-button",
                    )
                else:
                    yield Button(
                        Content("Enable"),
                        id=f"calendar-sync-binding-enable-{binding.id}",
                        classes="action-button",
                    )
                yield Button(
                    Content("Delete"),
                    id=f"calendar-sync-binding-delete-{binding.id}",
                    variant="error",
                    classes="action-button",
                )

    def update_state(
        self,
        source_mode: str = "local",
        accounts: Sequence[ExternalCalendarAccountResponse] = (),
        bindings: Sequence[ExternalCalendarBindingResponse] = (),
        sync_events: Sequence[CalendarSyncEventResponse] = (),
        *,
        discovered_by_account: Mapping[int, Sequence[ExternalCalendarDiscoveryItem]]
        | None = None,
        capabilities: Sequence[Mapping[str, Any]] = (),
        auto_sync_on_open: bool | None = None,
    ) -> None:
        """Replace displayed sync state and recompose cleanly."""
        self._source_mode = source_mode or "local"
        self._accounts = list(accounts)
        self._bindings = list(bindings)
        self._sync_events = list(sync_events)
        if discovered_by_account is not None:
            self._discovered_by_account = {
                int(k): list(v) for k, v in discovered_by_account.items()
            }
        self._capabilities = list(capabilities)
        if auto_sync_on_open is not None:
            self._auto_sync_on_open = bool(auto_sync_on_open)
        if self.is_mounted:
            self.refresh(recompose=True)

    def set_auto_sync_on_open(self, enabled: bool) -> None:
        """Synchronize the local auto-sync checkbox without emitting a toggle event."""
        value = bool(enabled)
        self._auto_sync_on_open = value
        if not self.is_mounted:
            return
        try:
            checkbox = self.query_one("#calendar-sync-auto-open-checkbox", Checkbox)
        except (NoMatches, QueryError):
            return
        with checkbox.prevent(Checkbox.Changed):
            checkbox.value = value

    @on(Checkbox.Changed, "#calendar-sync-auto-open-checkbox")
    def _on_auto_sync_changed(self, event: Checkbox.Changed) -> None:
        event.stop()
        enabled = bool(event.value)
        if enabled == self._auto_sync_on_open:
            return
        self._auto_sync_on_open = enabled
        self.post_message(AutoSyncOnOpenToggled(enabled))

    @on(Button.Pressed)
    def _on_sync_button_pressed(self, event: Button.Pressed) -> None:
        btn_id = event.button.id or ""
        if not btn_id:
            return
        if btn_id == "calendar-sync-add-account":
            event.stop()
            self.post_message(AddAccountRequested())
            return

        if btn_id in self._bind_targets:
            event.stop()
            account_id, remote = self._bind_targets[btn_id]
            self.post_message(
                BindRemoteCalendarRequested(
                    account_id=account_id,
                    remote_calendar_id=remote.remote_calendar_id,
                    remote_display_name=remote.remote_display_name,
                    provider_capabilities=remote.provider_capabilities,
                )
            )
            return

        for action in ("verify", "discover", "reauth", "revoke", "delete"):
            prefix = f"calendar-sync-account-{action}-"
            if btn_id.startswith(prefix):
                try:
                    account_id = int(btn_id.removeprefix(prefix))
                except ValueError:
                    return
                event.stop()
                self.post_message(AccountActionRequested(action, account_id))
                return

        for action in ("sync", "enable", "disable", "delete"):
            prefix = f"calendar-sync-binding-{action}-"
            if btn_id.startswith(prefix):
                try:
                    binding_id = int(btn_id.removeprefix(prefix))
                except ValueError:
                    return
                event.stop()
                self.post_message(BindingActionRequested(action, binding_id))
                return


__all__ = [
    "AccountActionRequested",
    "AddAccountRequested",
    "AutoSyncOnOpenToggled",
    "BindRemoteCalendarRequested",
    "BindingActionRequested",
    "CalendarSyncView",
]
