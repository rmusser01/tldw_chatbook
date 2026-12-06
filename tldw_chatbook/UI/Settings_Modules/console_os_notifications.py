"""Settings Console Behavior OS notifications helpers.

Kept in ``UI/Settings_Modules/`` and imported lazily by ``SettingsScreen`` to
keep ``settings_screen.py`` within its module size and pre-import budgets.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from textual.css.query import QueryError
from textual.widgets import Checkbox, Static

from ...state.settings_config_models import SettingsCategoryId, SettingsDraft

if TYPE_CHECKING:
    from textual.app import ComposeResult

    from ..Screens.settings_screen import SettingsScreen

CONSOLE_OS_NOTIFICATION_SAVE_ORDER = (
    "os_notifications.enabled",
    "os_notifications.run_finished",
    "os_notifications.run_failed",
    "os_notifications.needs_approval",
)
CONSOLE_OS_NOTIFICATION_KEYS = frozenset(CONSOLE_OS_NOTIFICATION_SAVE_ORDER)


def loaded_console_os_notifications(screen: SettingsScreen) -> dict[str, object]:
    """Return normalized ``[console] os_notifications`` values (draft-agnostic)."""
    from ...Utils.os_notifications import normalize_console_os_notifications

    return normalize_console_os_notifications(
        screen._console_settings().get("os_notifications")
    ).to_config()


def console_os_notification_value(screen: SettingsScreen, key: str) -> bool:
    """Draft-first read backing the four OS-notification checkboxes."""
    draft_key = f"os_notifications.{key}"
    draft = screen._settings_drafts.get(SettingsCategoryId.CONSOLE_BEHAVIOR)
    if draft is not None and draft_key in draft.values:
        return bool(draft.values[draft_key])
    return bool(loaded_console_os_notifications(screen).get(key, True))


def stage_console_os_notification_value(
    screen: SettingsScreen, key: str, value: bool
) -> None:
    """Stage one OS-notification toggle into the Console Behavior draft."""
    category = SettingsCategoryId.CONSOLE_BEHAVIOR
    draft = screen._settings_drafts.setdefault(
        category, SettingsDraft(category=category)
    )
    draft.set_value(
        f"os_notifications.{key}",
        loaded_console_os_notifications(screen).get(key),
        value,
    )
    if not draft.is_dirty:
        screen._settings_drafts.pop(category, None)


def compose_console_os_notifications(screen: SettingsScreen) -> ComposeResult:
    """Yield the Console Behavior OS notifications toggles."""
    from ...Widgets.state_checkbox import StateCheckbox

    yield Static("OS notifications", classes="destination-section")
    yield StateCheckbox(
        "Enable OS notifications",
        value=console_os_notification_value(screen, "enabled"),
        id="settings-console-os-notifications-enabled",
        tooltip=(
            "Desktop notifications for background Console events when "
            "the terminal is buried. Off by default; the body carries "
            "only the conversation name and outcome category."
        ),
    )
    yield StateCheckbox(
        "Notify: run finished",
        value=console_os_notification_value(screen, "run_finished"),
        id="settings-console-os-notifications-run-finished",
        tooltip="OS notification when a background run finishes.",
    )
    yield StateCheckbox(
        "Notify: run failed",
        value=console_os_notification_value(screen, "run_failed"),
        id="settings-console-os-notifications-run-failed",
        tooltip="OS notification when a run fails.",
    )
    yield StateCheckbox(
        "Notify: needs approval",
        value=console_os_notification_value(screen, "needs_approval"),
        id="settings-console-os-notifications-needs-approval",
        tooltip="OS notification when a background run parks an approval.",
    )


def sync_console_os_notifications(screen: SettingsScreen) -> None:
    """Sync mounted OS-notification checkboxes from loaded/draft state."""
    screen._syncing_console_os_notifications = True
    try:
        for key, suffix in (
            ("enabled", "enabled"),
            ("run_finished", "run-finished"),
            ("run_failed", "run-failed"),
            ("needs_approval", "needs-approval"),
        ):
            try:
                screen.query_one(
                    f"#settings-console-os-notifications-{suffix}", Checkbox
                ).value = console_os_notification_value(screen, key)
            except QueryError:
                pass
    finally:
        screen._syncing_console_os_notifications = False


def handle_os_notifications_checkbox_changed(
    screen: SettingsScreen, event: Checkbox.Changed
) -> None:
    """Stage one OS-notification checkbox toggle."""
    event.stop()
    if screen._syncing_console_os_notifications:
        return
    widget_id = getattr(event.checkbox, "id", None)
    if isinstance(widget_id, str):
        key = widget_id.removeprefix("settings-console-os-notifications-").replace(
            "-", "_"
        )
        stage_console_os_notification_value(screen, key, bool(event.value))
        screen._mark_console_behavior_settings_staged()


def prepare_console_os_notifications_save(
    screen: SettingsScreen, dirty_values: dict[str, object]
) -> dict[str, object] | None:
    """Normalize staged OS notification toggles for Console Behavior save."""
    if not any(
        key.startswith("os_notifications.") and key in CONSOLE_OS_NOTIFICATION_KEYS
        for key in dirty_values
    ):
        return None
    from ...Utils.os_notifications import normalize_console_os_notifications

    merged = loaded_console_os_notifications(screen)
    for key in CONSOLE_OS_NOTIFICATION_SAVE_ORDER:
        if key in dirty_values:
            merged[key.removeprefix("os_notifications.")] = bool(dirty_values[key])
    return normalize_console_os_notifications(merged).to_config()
