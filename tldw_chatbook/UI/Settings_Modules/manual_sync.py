"""Run and prepare Settings Manual Sync after server activation."""

from __future__ import annotations

import asyncio
import platform
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from loguru import logger
from textual.containers import Horizontal, VerticalGroup
from textual.css.query import QueryError
from textual.widgets import Button

from ...Sync_Interop.sync_state import SERVER_TRUSTED_SYNC_POLICY, SyncV2EnrollmentError
from ...Workspaces.registry_service import DEFAULT_WORKSPACE_ID

if TYPE_CHECKING:
    from ...Sync_Interop.manual_sync_control import (
        ManualSyncControlService,
        ManualSyncPreview,
    )
    from ..Screens.settings_screen import SettingsScreen


def product_rows(preview: ManualSyncPreview) -> tuple[tuple[str, str], ...]:
    """Show each native library's independent selection."""
    rows = []
    if getattr(preview, "notes_enabled", False):
        state = "Enabled" if preview.can_run else "Paused"
        rows.append(("Database Notes sync", state))
    elif getattr(preview, "can_enable_notes", False):
        rows.append(("Database Notes sync", "Available to enable"))
    automatic = getattr(preview, "automatic_notes_target", None)
    if automatic is not None:
        current = (
            preview.can_run
            and preview.notes_enabled
            and preview.notes_target == automatic
        )
        rows.append(("Automatic Notes sync", "On" if current else "Paused"))
        if current and preview.automatic_notes_result:
            rows.append(("Last automatic Notes run", preview.automatic_notes_result))
    elif getattr(preview, "notes_enabled", False) and preview.can_run:
        rows.append(("Automatic Notes sync", "Off"))
    if getattr(preview, "can_prepare_notes_organization", False):
        rows.append(("Notes organization", "Available to prepare"))
    if getattr(preview, "chat_reason", None):
        rows.append(("Chat sync", "Paused" if preview.chat_enabled else "Unavailable"))
    elif getattr(preview, "chat_enabled", False):
        rows.append(("Chat sync", "Enabled"))
    elif getattr(preview, "can_enable_chat", False):
        rows.append(("Chat sync", "Available to enable"))
    automatic = getattr(preview, "automatic_chat_target", None)
    if automatic is not None:
        current = (
            preview.chat_enabled
            and not preview.chat_reason
            and preview.chat_target == automatic
        )
        rows.append(("Automatic Chat sync", "On" if current else "Paused"))
        if current and preview.automatic_chat_result:
            rows.append(("Last automatic Chat run", preview.automatic_chat_result))
    elif getattr(preview, "chat_enabled", False) and not getattr(
        preview, "chat_reason", None
    ):
        rows.append(("Automatic Chat sync", "Off"))
    if getattr(preview, "chat_attachments_enabled", False):
        rows.append(("Chat attachments", "Included"))
    elif getattr(preview, "can_enable_chat_attachments", False):
        rows.append(("Chat attachments", "Available to include"))
    if getattr(preview, "media_reason", None):
        from ...Sync_Interop.manual_media import reason_message as media_reason_message

        rows.append(("Media file sync", "Paused" if preview.media_enabled else "Unavailable"))
        rows.append(("Media file sync details", media_reason_message(preview.media_reason)))
    elif getattr(preview, "media_enabled", False):
        rows.append(("Media file sync", "Enabled"))
    elif getattr(preview, "can_enable_media", False):
        rows.append(("Media file sync", "Available to enable"))
    automatic = getattr(preview, "automatic_media_target", None)
    if automatic is not None:
        current = (
            preview.media_enabled
            and not preview.media_reason
            and preview.media_target == automatic
        )
        rows.append(("Automatic Media sync", "On" if current else "Paused"))
        if current and preview.automatic_media_result:
            rows.append(("Last automatic Media run", preview.automatic_media_result))
    elif getattr(preview, "media_enabled", False) and not getattr(
        preview, "media_reason", None
    ):
        rows.append(("Automatic Media sync", "Off"))
    reason = getattr(preview, "chat_reason", None) or getattr(
        preview, "chat_hold", None
    )
    if reason:
        from ...Sync_Interop.manual_chat import reason_message

        rows.append(("Chat sync details", reason_message(reason)))
    return tuple(rows)


SyncAction = Literal[
    "enable_notes",
    "sync_notes",
    "start_automatic_notes",
    "stop_automatic_notes",
    "enable_chat",
    "sync_chat",
    "start_automatic_chat",
    "stop_automatic_chat",
    "include_attachments",
    "enable_media",
    "sync_media",
    "start_automatic_media",
    "stop_automatic_media",
    "organization",
    "manual",
]


def _configure_buttons(
    notes: Button, chat: Button, organization: Button, rows: dict[str, str], label: str
) -> bool:
    state = rows.get("Chat sync")
    chat.display = state in ("Available to enable", "Enabled", "Paused")
    chat.disabled = state != "Available to enable" and state != "Enabled"
    chat.label = (
        "Enable Chat sync" if state == "Available to enable" else "Sync Chat now"
    )
    notes.display = rows.get("Database Notes sync") == "Available to enable"
    organization.display = (
        label != "Prepare Notes organization"
        and rows.get("Notes organization") == "Available to prepare"
    )
    return notes.display or chat.display or organization.display


def _configure_file_buttons(attachments: Button, media: Button, rows: dict[str, str]) -> bool:
    attachments.display = rows.get("Chat attachments") == "Available to include"
    state = rows.get("Media file sync")
    media.display = state in ("Available to enable", "Enabled", "Paused")
    media.disabled = state not in ("Available to enable", "Enabled")
    media.label = "Enable Media file sync" if state == "Available to enable" else "Sync Media files now"
    return attachments.display or media.display


def _configure_automatic(notes: Button, chat: Button, rows: dict[str, str]) -> bool:
    notes_state = rows.get("Automatic Notes sync")
    chat_state = rows.get("Automatic Chat sync")
    notes.label = (
        "Start automatic Notes sync"
        if notes_state == "Off"
        else "Stop automatic Notes sync"
    )
    chat.label = (
        "Start automatic Chat sync"
        if chat_state == "Off"
        else "Stop automatic Chat sync"
    )
    notes.display = notes_state in ("On", "Off", "Paused")
    chat.display = chat_state in ("On", "Off", "Paused")
    return notes.display or chat.display


def _configure_automatic_media(button: Button, rows: dict[str, str]) -> bool:
    state = rows.get("Automatic Media sync")
    button.label = (
        "Start automatic Media sync" if state == "Off" else "Stop automatic Media sync"
    )
    button.display = state in ("On", "Off", "Paused")
    return button.display


def product_buttons(rows: dict[str, str], label: str) -> VerticalGroup:
    notes = Button("Enable Notes sync", id="settings-manual-sync-enable-notes")
    chat = Button(id="settings-manual-sync-chat")
    organization = Button(
        "Prepare Notes organization", id="settings-manual-sync-prepare-organization"
    )
    actions = Horizontal(notes, chat, organization, classes="settings-action-row")
    actions.display = _configure_buttons(notes, chat, organization, rows, label)
    attachments = Button("Include Chat attachments", id="settings-manual-sync-attachments")
    media = Button(id="settings-manual-sync-media")
    files = Horizontal(attachments, media, classes="settings-action-row")
    files.display = _configure_file_buttons(attachments, media, rows)
    automatic = Button(id="settings-automatic-notes")
    automatic_chat = Button(id="settings-automatic-chat")
    schedule = Horizontal(automatic, automatic_chat, classes="settings-action-row")
    schedule.display = _configure_automatic(automatic, automatic_chat, rows)
    automatic_media = Button(id="settings-automatic-media")
    media_schedule = Horizontal(automatic_media, classes="settings-action-row")
    media_schedule.display = _configure_automatic_media(automatic_media, rows)
    return VerticalGroup(actions, files, schedule, media_schedule)


def refresh_product_buttons(screen: SettingsScreen, label: str) -> None:
    """Update the retained controls after a new preview or a completed transfer."""
    try:
        notes = screen.query_one("#settings-manual-sync-enable-notes", Button)
        chat = screen.query_one("#settings-manual-sync-chat", Button)
        organization = screen.query_one(
            "#settings-manual-sync-prepare-organization", Button
        )
        attachments = screen.query_one("#settings-manual-sync-attachments", Button)
        media = screen.query_one("#settings-manual-sync-media", Button)
        automatic = screen.query_one("#settings-automatic-notes", Button)
        automatic_chat = screen.query_one("#settings-automatic-chat", Button)
        automatic_media = screen.query_one("#settings-automatic-media", Button)
    except QueryError:
        return
    notes.parent.display = _configure_buttons(
        notes, chat, organization, dict(screen.manual_sync_rows), label
    )
    attachments.parent.display = _configure_file_buttons(attachments, media, dict(screen.manual_sync_rows))
    automatic.parent.display = _configure_automatic(
        automatic, automatic_chat, dict(screen.manual_sync_rows)
    )
    automatic_media.parent.display = _configure_automatic_media(
        automatic_media, dict(screen.manual_sync_rows)
    )


@dataclass(frozen=True, slots=True, repr=False)
class ManualSyncRequest:
    """Keep the operation, account and enrollment selected in the dialog."""

    action: SyncAction
    control: ManualSyncControlService
    scope: dict[str, str | None]
    target: tuple


def selection_changed(screen: SettingsScreen) -> None:
    screen._manual_sync_adoption_review_id = None
    screen._manual_sync_adoption_request = None
    screen._apply_manual_sync_rows(
        (
            ("Manual sync status", "blocked"),
            (
                "Manual sync result",
                "The selected account or library changed. Preview sync again.",
            ),
            ("Pending outgoing", "unknown"),
        )
    )


async def active_scope(screen: SettingsScreen) -> dict[str, str | None]:
    from ..Screens.settings_screen import _workspace_worker_connection

    def read():
        with _workspace_worker_connection(screen):
            return screen._active_sync_scope()

    return await asyncio.to_thread(read)


async def confirm_action(screen: SettingsScreen, action: SyncAction) -> None:
    """Pin the operation and its current enrollment before opening the dialog."""
    from ...Widgets.confirmation_dialog import ConfirmationDialog

    try:
        control = screen.app_instance.manual_sync_control_service
    except AttributeError:
        control = None
    if control is None or screen._manual_sync_run_in_flight:
        return
    try:
        scope = await active_scope(screen)
        preview = await asyncio.to_thread(control.preview, **scope)
    except Exception:
        selection_changed(screen)
        return
    if screen.app.screen is not screen:
        return
    home = scope["server_profile_id"]
    if not home:
        selection_changed(screen)
        return
    if action == "enable_notes":
        available = preview.can_enable_notes
        target = preview.notes_target
        title = "Enable Notes sync"
        message = (
            f"Link Database Notes on this device to your personal Notes library on {home}? "
            "Setup exchanges enrollment information. Use Sync Notes now to exchange Note contents."
        )
    elif action == "start_automatic_notes":
        available = (
            preview.notes_enabled
            and preview.can_run
            and preview.automatic_notes_target is None
        )
        target = preview.notes_target
        title = "Start automatic Notes sync"
        message = (
            f"Send and receive Database Notes with {home} after startup and every minute? "
            "This includes existing Notes, future edits and Trash. The server can read them. "
            "Runs while Chatbook is open in Server mode in the Default workspace. "
            "Stop at any time in Settings."
        )
    elif action == "stop_automatic_notes":
        target = preview.automatic_notes_target
        available = target is not None
        title = "Stop automatic Notes sync"
        message = (
            f"Stop automatic Notes sync with {home} on this device? "
            "An active pass may finish. Manual sync and confirmed permanent deletions remain enabled."
        )
    elif action == "sync_notes":
        available = preview.notes_enabled and preview.can_run
        target = preview.notes_target
        title = "Sync Notes now"
        message = (
            f"Send and receive Database Notes with {home}?\n\n{preview.user_message}"
        )
    elif action == "start_automatic_chat":
        target = preview.chat_target
        available = (
            preview.chat_enabled
            and not preview.chat_reason
            and preview.automatic_chat_target is None
        )
        title = "Start automatic Chat sync"
        files = " and their attached files" if preview.chat_attachments_enabled else ""
        message = (
            f"Send and receive saved personal Chat conversations and messages{files} "
            f"with {home} after startup and every minute? The server can read them. "
            "Message deletions wait until Undo closes. Runs while Chatbook is open "
            "in Server mode in the Default workspace. Stop at any time in Settings."
        )
    elif action == "stop_automatic_chat":
        target = preview.automatic_chat_target
        available = target is not None
        title = "Stop automatic Chat sync"
        message = (
            f"Stop automatic Chat sync with {home} on this device? "
            "An active pass may finish. Sync Chat now remains available."
        )
    elif action == "include_attachments":
        available, target = preview.can_enable_chat_attachments, preview.chat_target
        title = "Include Chat attachments"
        message = f"Include saved images and attached files when you sync Chat with {home}?"
        if getattr(preview, "automatic_chat_target", None):
            message += (
                " This stops automatic Chat sync. Start it again to include files."
            )
    elif action == "start_automatic_media":
        available = (
            preview.media_enabled
            and not preview.media_reason
            and preview.automatic_media_target is None
        )
        target = preview.media_target
        title = "Start automatic Media sync"
        message = (
            f"Send and receive Library Media records and managed original files with {home} "
            "after startup and every minute? This includes existing and future files. "
            "The server can read them. Large transfers use bandwidth and storage. "
            "Runs while Chatbook is open in Server mode in the Default workspace. "
            "Stop at any time in Settings."
        )
    elif action == "stop_automatic_media":
        target = preview.automatic_media_target
        available = target is not None
        title = "Stop automatic Media sync"
        message = (
            f"Stop automatic Media sync with {home} on this device? "
            "An active transfer may finish. Sync Media files now remains available."
        )
    elif action in ("enable_media", "sync_media"):
        target = preview.media_target
        if action == "enable_media":
            available, title = preview.can_enable_media, "Enable Media file sync"
            message = f"Link this device's Media library to {home}? Use Sync Media files now to exchange records and their managed original files."
        else:
            available, title = preview.media_enabled and not preview.media_reason, "Sync Media files now"
            message = f"Send and receive Media records and their managed original files with {home}?"
    elif action in ("enable_chat", "sync_chat"):
        target = preview.chat_target
        if action == "enable_chat":
            available = preview.can_enable_chat
            title = "Enable Chat sync"
            message = (
                f"Link Chat conversations and messages on this device to your personal library on {home}? "
                "Use Sync Chat now to send and receive their contents."
            )
        else:
            available = preview.chat_enabled and not preview.chat_reason
            title = "Sync Chat now"
            contents = "conversations, messages and their attached files" if getattr(preview, "chat_attachments_enabled", False) else "conversations and messages"
            message = f"Send and receive Chat {contents} with {home}?"
    elif action == "organization":
        available = preview.can_prepare_notes_organization or preview.status == "setup"
        target = preview.profile_target
        title = "Prepare Notes organization"
        message = (
            f"Set up Notes organization with {home} and check for adoption conflicts?"
        )
    else:
        available = preview.can_run and not preview.notes_enabled
        target = preview.profile_target
        title = "Run manual sync"
        visible_count = dict(screen.manual_sync_rows).get("Pending outgoing", "unknown")
        if visible_count.strip().lower() in {"", "loading", "refreshing", "unknown"}:
            pending_line = "Sync will push all pending changes."
        else:
            pending_line = (
                f"Pending outgoing: {screen._pending_copy(preview.pending_by_domain)}"
            )
        message = f"Push pending Notes/Chat changes to {home}?\n\n{pending_line}"
    if not available:
        screen._apply_manual_sync_rows(screen._manual_sync_rows_from_preview(preview))
        return
    if target is None:
        selection_changed(screen)
        return
    request = ManualSyncRequest(action, control, scope, target)

    async def confirmed() -> None:
        if screen._manual_sync_run_in_flight:
            return
        screen._manual_sync_run_token += 1
        screen._manual_sync_run_in_flight = True
        screen._apply_manual_sync_rows(
            (
                ("Manual sync status", "running"),
                (
                    "Manual sync result",
                    {
                        "enable_notes": "Enabling Database Notes sync…",
                        "sync_notes": "Syncing Database Notes…",
                        "start_automatic_notes": "Starting automatic Notes sync…",
                        "stop_automatic_notes": "Stopping automatic Notes sync…",
                        "enable_chat": "Enabling Chat sync…",
                        "include_attachments": "Including Chat attachments…",
                        "enable_media": "Enabling Media file sync…",
                        "sync_media": "Syncing Media records and files…",
                        "start_automatic_media": "Starting automatic Media sync…",
                        "stop_automatic_media": "Stopping automatic Media sync…",
                        "sync_chat": "Syncing Chat conversations and messages…",
                        "start_automatic_chat": "Starting automatic Chat sync…",
                        "stop_automatic_chat": "Stopping automatic Chat sync…",
                        "organization": "Preparing Notes organization…",
                        "manual": "Running manual sync…",
                    }[action],
                ),
                ("Pending outgoing", "Refreshing"),
            )
        )
        try:
            screen._manual_sync_run_worker(
                screen._manual_sync_run_token, request=request
            )
        except Exception:
            screen._manual_sync_run_in_flight = False
            selection_changed(screen)

    screen.app.push_screen(
        ConfirmationDialog(
            title=title,
            message=message,
            confirm_label={"manual": "Push to server", "organization": "Prepare"}.get(
                action, title
            ),
            cancel_label="Cancel",
            confirm_callback=confirmed,
        )
    )


async def execute_action(screen: SettingsScreen, request: ManualSyncRequest) -> None:
    """Dispatch the operation against the product and account the user confirmed."""
    if request.action in ("manual", "organization"):
        await run_once(
            screen,
            prepare_notes_organization_only=request.action == "organization",
            request=request,
        )
        return
    try:
        scope = await active_scope(screen)
        if (
            scope != request.scope
            or screen.app_instance.manual_sync_control_service is not request.control
        ):
            selection_changed(screen)
            return
        if request.action == "enable_notes":
            preview = await request.control.enable_notes(
                **scope, expected_notes_target=request.target
            )
            rows = screen._manual_sync_rows_from_preview(preview)
        elif request.action in ("start_automatic_notes", "stop_automatic_notes"):
            preview = await request.control.configure_automatic_notes(
                **scope,
                expected_notes_target=request.target,
                enabled=request.action == "start_automatic_notes",
            )
            rows = screen._manual_sync_rows_from_preview(preview)
        elif request.action in ("start_automatic_chat", "stop_automatic_chat"):
            preview = await request.control.configure_automatic_chat(
                **scope,
                expected_chat_target=request.target,
                enabled=request.action == "start_automatic_chat",
            )
            rows = screen._manual_sync_rows_from_preview(preview)
        elif request.action in ("enable_chat", "include_attachments"):
            preview = await request.control.enable_chat(
                **scope, expected_chat_target=request.target,
                **({"include_attachments": True} if request.action == "include_attachments" else {}),
            )
            rows = screen._manual_sync_rows_from_preview(preview)
        elif request.action in ("start_automatic_media", "stop_automatic_media"):
            preview = await request.control.configure_automatic_media(
                **scope,
                expected_media_target=request.target,
                enabled=request.action == "start_automatic_media",
            )
            rows = screen._manual_sync_rows_from_preview(preview)
        elif request.action == "enable_media":
            preview = await request.control.enable_media(**scope, expected_media_target=request.target)
            rows = screen._manual_sync_rows_from_preview(preview)
        elif request.action == "sync_media":
            result = await request.control.run_media(**scope, expected_media_target=request.target)
        elif request.action == "sync_chat":
            result = await request.control.run_chat(
                **scope, expected_chat_target=request.target
            )
        else:
            result = await request.control.run_once(
                **scope,
                require_database_notes=True,
                expected_notes_target=request.target,
            )
        if (
            scope != await active_scope(screen)
            or screen.app_instance.manual_sync_control_service is not request.control
        ):
            selection_changed(screen)
        elif request.action in (
            "enable_notes",
            "enable_chat",
            "include_attachments",
            "enable_media",
            "start_automatic_notes",
            "stop_automatic_notes",
            "start_automatic_chat",
            "stop_automatic_chat",
            "start_automatic_media",
            "stop_automatic_media",
        ):
            screen._apply_manual_sync_rows(rows)
        else:
            screen._apply_manual_sync_result(result)
    except Exception:
        logger.warning(
            "Settings manual sync operation failed (manual_sync_unavailable)."
        )
        screen._apply_manual_sync_rows(
            (
                ("Manual sync status", "failed"),
                (
                    "Manual sync result",
                    "Sync is unavailable. Preview again to retry.",
                ),
                ("Pending outgoing", "unknown"),
            )
        )


async def prepare_after_activation(
    screen: SettingsScreen, server_id: str, *, approved: bool
) -> None:
    """Enroll the approved account and workspace, then refresh preview."""
    if not approved:
        screen.app.notify(
            "Server activated. To set up Manual Sync, opt in under Switch Source / Server.",
            severity="information",
        )
        screen._refresh_manual_sync_rows()
        return

    sync_scope = await active_scope(screen)
    sync_scope_service = getattr(screen.app_instance, "sync_scope_service", None)
    prepare = getattr(sync_scope_service, "prepare_sync_v2_profile_mode", None)
    try:
        if (
            sync_scope["server_profile_id"] != server_id
            or not sync_scope["authenticated_principal_id"]
        ):
            raise SyncV2EnrollmentError(
                "Manual Sync setup requires an authenticated server account."
            )
        if sync_scope["workspace_scope"] not in (None, DEFAULT_WORKSPACE_ID):
            raise SyncV2EnrollmentError(
                "Switch to the Default workspace to set up personal Manual Sync."
            )
        if not callable(prepare):
            raise SyncV2EnrollmentError(
                "Manual Sync setup is unavailable in this runtime."
            )

        await prepare(
            **sync_scope,
            profile_mode="local_first_sync",
            display_name=platform.node() or "tldw_chatbook",
            domains=["notes.note", "chat.conversation", "chat.message"],
            encryption_policy=SERVER_TRUSTED_SYNC_POLICY,
            enrollment_only=True,
        )
    except SyncV2EnrollmentError as exc:
        screen._manual_sync_setup_issue = (sync_scope, str(exc))
        screen.app.notify(str(exc), severity="warning")
    except Exception as exc:
        logger.warning(
            "Sync v2 profile preparation failed "
            "(mode=local_first_sync, exception_category={}).",
            type(exc).__name__,
        )
        message = "Server activated, but Sync v2 setup could not be completed."
        screen._manual_sync_setup_issue = (sync_scope, message)
        screen.app.notify(message, severity="warning")
    else:
        screen._manual_sync_setup_issue = None
        screen.app.notify("Server activated. Manual Sync preview is available.")
    screen._refresh_manual_sync_rows()


async def run_once(
    screen: SettingsScreen,
    *,
    prepare_notes_organization_only: bool = False,
    request: ManualSyncRequest | None = None,
) -> None:
    control = getattr(screen.app_instance, "manual_sync_control_service", None)
    if control is None:
        screen._apply_manual_sync_rows(
            (
                ("Manual sync status", "blocked"),
                ("Manual sync result", "Manual Sync control is not available."),
                ("Pending outgoing", "unknown"),
            ),
        )
        return
    # TASK-32926: the principal scope reads the auth token, which can
    # be an OS-keyring read -- never on the event loop.
    sync_scope = await active_scope(screen)
    if request is not None and (
        sync_scope != request.scope or control is not request.control
    ):
        selection_changed(screen)
        return
    server_profile_id = sync_scope["server_profile_id"]
    if not server_profile_id:
        screen._apply_manual_sync_rows(
            (
                ("Manual sync status", "blocked"),
                (
                    "Manual sync result",
                    "Manual Sync requires an active server profile.",
                ),
                ("Pending outgoing", "none"),
            ),
        )
        return
    try:
        issue = screen._manual_sync_setup_issue
        if issue is not None and issue[0] == sync_scope:
            screen._apply_manual_sync_rows(
                (
                    ("Manual sync status", "blocked"),
                    ("Manual sync result", issue[1]),
                    ("Pending outgoing", "unknown"),
                )
            )
            return
        preview = await asyncio.to_thread(control.preview, **sync_scope)
        if request is not None and preview.profile_target != request.target:
            selection_changed(screen)
            return
        if not preview.can_run and not (
            prepare_notes_organization_only
            and (
                preview.status == "setup"
                or getattr(preview, "can_prepare_notes_organization", False)
            )
        ):
            screen._apply_manual_sync_rows(
                screen._manual_sync_rows_from_preview(preview)
            )
            return
        options = (
            {"prepare_notes_organization_only": True}
            if prepare_notes_organization_only
            else {}
        )
        if request is not None:
            options["expected_profile_target"] = request.target
        if getattr(control, "notes_organization_sync_service", None) is not None:
            options["require_approved_notes_organization"] = True
        result = await control.run_once(**sync_scope, **options)
    except Exception as exc:
        logger.warning("Settings manual sync run failed (manual_sync_run_failed).")
        screen._apply_manual_sync_rows(
            (
                ("Manual sync status", "failed"),
                ("Manual sync result", f"Manual Sync failed: {type(exc).__name__}"),
                ("Pending outgoing", "unknown"),
            ),
        )
        return
    if request is not None and (
        sync_scope != await active_scope(screen)
        or control is not screen.app_instance.manual_sync_control_service
    ):
        selection_changed(screen)
        return
    screen._apply_manual_sync_result(result)
