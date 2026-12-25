"""Responsive layout, focus, and 1-4 mode-key helpers for Settings Tools & MCP."""

from __future__ import annotations

from typing import TYPE_CHECKING

from textual.css.query import QueryError
from textual.widgets import Select

from ...state.settings_config_models import SettingsCategoryId

if TYPE_CHECKING:
    from ..Screens.settings_screen import SettingsScreen

# WF5 (F1): Tools & MCP embeds its own 3-pane MCPWorkbench; switching to
# single-pane mode at <=84 cols gives it the full 80-col width at 80x24
# while keeping the 70-col contract unchanged for every other category.
SETTINGS_TOOLS_SINGLE_PANE_MAX_WIDTH = 84
SETTINGS_COMPACT_HEIGHT_MAX = 28

_TOOLS_MODE_BY_KEY: dict[str, str] = {
    "1": "servers",
    "2": "tools",
    "3": "permissions",
    "4": "audit",
}


def is_tools_category_active(screen: SettingsScreen) -> bool:
    """Return True when the Tools & MCP category is currently active."""
    return screen.active_category == SettingsCategoryId.TOOLS.value


def single_pane_width_threshold(
    screen: SettingsScreen, default_threshold: int
) -> int:
    """Return the width threshold below which Settings uses single-pane layout."""
    return (
        SETTINGS_TOOLS_SINGLE_PANE_MAX_WIDTH
        if is_tools_category_active(screen)
        else default_threshold
    )


def compact_height_now(screen: SettingsScreen) -> bool:
    """Return True when the attached Settings screen has compact terminal height."""
    height = screen.size.height if screen.is_attached else 0
    return 0 < height <= SETTINGS_COMPACT_HEIGHT_MAX


def shell_layout_classes(screen: SettingsScreen) -> str:
    """Compute initial CSS classes for ``#settings-shell``."""
    shell_classes: list[str] = []
    if compact_height_now(screen):
        shell_classes.append("settings-compact-height")
    if is_tools_category_active(screen):
        shell_classes.append("settings-tools-active")
    return " ".join(shell_classes)


def sync_tools_shell_classes(screen: SettingsScreen) -> None:
    """Keep compact-height and Tools-active classes synced on ``#settings-shell``."""
    try:
        shell = screen.query_one("#settings-shell")
    except QueryError:
        return
    shell.set_class(compact_height_now(screen), "settings-compact-height")
    shell.set_class(is_tools_category_active(screen), "settings-tools-active")


def sync_tools_mounted_chrome(screen: SettingsScreen) -> None:
    """Sync Tools-active and detail-hold classes when the screen is mounted."""
    if not getattr(screen, "is_mounted", False):
        return
    try:
        screen.query_one("#settings-shell").set_class(
            is_tools_category_active(screen),
            "settings-tools-active",
        )
        screen.query_one("#settings-detail-pane").set_class(
            screen._detail_holds_now(), "settings-detail-holds"
        )
    except QueryError:
        pass


def focus_tools_hub_pane(screen: SettingsScreen) -> None:
    """Move focus into ToolsHubPanel after deep-linking to Tools & MCP.

    Leaves focus untouched if the user or a mode-specific handoff (such as
    Permissions mode focusing its matrix) already placed focus inside the
    Tools & MCP pane.
    """
    if not screen._tools_hub_focus_pending:
        return
    screen._tools_hub_focus_pending = False
    if not is_tools_category_active(screen):
        return
    pane = screen._tools_hub_pane()
    if pane is None:
        return
    focused = screen.focused
    if focused is not None and pane in getattr(focused, "ancestors_with_self", ()):
        return
    pane.focus_active_mode_chip()


def tools_mode_shortcut_blocked(screen: SettingsScreen) -> bool:
    """Return True when text entry or an open Select overlay should keep 1-4 keys."""
    if screen._settings_text_entry_has_focus():
        return True
    focused = screen._focused_widget()
    if isinstance(focused, Select):
        return True
    return any(select.expanded for select in screen.query(Select))


def activate_tools_mode_shortcut(screen: SettingsScreen, mode: str) -> bool:
    """Forward a Tools & MCP mode switch shortcut when not blocked by text/Select."""
    if not is_tools_category_active(screen) or tools_mode_shortcut_blocked(screen):
        return False
    pane = screen._tools_hub_pane()
    if pane is None:
        return False
    pane.activate_mode(mode)
    return True


def handle_tools_mode_key(screen: SettingsScreen, key: str) -> bool:
    """Handle top-level 1-4 mode keys on SettingsScreen for Tools & MCP."""
    target_mode = _TOOLS_MODE_BY_KEY.get(key)
    if target_mode is None:
        return False
    return activate_tools_mode_shortcut(screen, target_mode)
