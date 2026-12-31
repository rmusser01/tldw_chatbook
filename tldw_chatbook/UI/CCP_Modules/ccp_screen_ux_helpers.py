"""Extracted WF9 UX helpers for PersonasScreen.

Covers compact-inspector auto-collapse, Dictionary/Lore Settings Ctrl+S gating,
ancestor-display focus visibility checks, and live footer shortcut syncing.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from loguru import logger
from textual.css.query import QueryError
from textual.widget import Widget
from textual.widgets import Button, Input, TabbedContent, TextArea

from ...Widgets.Persona_Widgets.roleplay_item_list import RoleplayItemList
from ..Navigation.shortcut_context import ShortcutAction, ShortcutContext

if TYPE_CHECKING:
    from ..Screens.personas_screen import PersonasScreen

_DETAIL_SETTINGS_SAVE_TARGETS: tuple[tuple[str, str, str, str], ...] = (
    (
        "#personas-dictionary-detail",
        "#personas-dict-tabs",
        "personas-dict-tab-settings",
        "#personas-dict-settings-save",
    ),
    (
        "#personas-lore-detail",
        "#personas-lore-tabs",
        "personas-lore-tab-settings",
        "#personas-lore-settings-save",
    ),
)


def sync_compact_inspector_collapse(
    screen: "PersonasScreen", compact: bool, narrow: bool
) -> None:
    """Auto-collapse the Inspector rail in compact widths unless user-expanded."""
    if compact and not narrow:
        if (
            not screen._inspector_rail_collapsed
            and not screen._inspector_compact_user_expanded
        ):
            screen._inspector_rail_collapsed = True
            screen._inspector_auto_collapsed_for_compact = True
    elif not compact:
        if screen._inspector_auto_collapsed_for_compact:
            screen._inspector_rail_collapsed = False
            screen._inspector_auto_collapsed_for_compact = False
        screen._inspector_compact_user_expanded = False


def _active_detail_settings_save_button(screen: "PersonasScreen") -> Button | None:
    """Return the Save settings Button when a Dictionary/Lore Settings tab is active."""
    for view_id, tabs_id, settings_tab_id, button_id in _DETAIL_SETTINGS_SAVE_TARGETS:
        try:
            view = screen.query_one(view_id)
        except QueryError:
            continue
        if not view.display:
            continue
        try:
            tabs = view.query_one(tabs_id, TabbedContent)
        except QueryError:
            continue
        if tabs.active != settings_tab_id:
            continue
        try:
            button = view.query_one(button_id, Button)
        except QueryError:
            logger.warning(f"Save button {button_id} is not mounted.")
            return None
        if button.disabled:
            return None
        return button
    return None


def can_save_current_view(screen: "PersonasScreen") -> bool:
    """True when Ctrl+S has an active editor or detail Settings tab to save."""
    if screen._edit_mode in ("create", "edit"):
        return True
    return _active_detail_settings_save_button(screen) is not None


def trigger_personas_save(screen: "PersonasScreen") -> None:
    """Trigger the visible editor or active detail Settings Save button."""
    if screen._edit_mode in ("create", "edit"):
        for view_id, button_id in (
            ("#ccp-character-editor-view", "#personas-char-editor-save"),
            ("#ccp-persona-editor-view", "#personas-editor-save"),
        ):
            try:
                view = screen.query_one(view_id)
            except QueryError:
                continue
            if view.display:
                try:
                    button = view.query_one(button_id, Button)
                except QueryError:
                    logger.warning(f"Save button {button_id} is not mounted.")
                    return
                if not button.disabled:
                    button.press()
                return
    button = _active_detail_settings_save_button(screen)
    if button is not None:
        button.press()


def widget_effectively_displayed(
    screen: "PersonasScreen", widget: Widget | None
) -> bool:
    """True when ``widget`` and every ancestor up to ``screen`` are displayed."""
    if widget is None or not widget.is_attached:
        return False
    node: Any = widget
    while node is not None:
        if getattr(node, "display", True) is False:
            return False
        if node is screen:
            break
        node = getattr(node, "parent", None)
    return True


def focus_in_text_input(screen: "PersonasScreen") -> bool:
    """True when focus sits inside a visible text input or text area."""
    if not screen.is_attached:
        return False
    focused = screen.app.focused
    return isinstance(focused, (Input, TextArea)) and widget_effectively_displayed(
        screen, focused
    )


def focus_is_library_list(screen: "PersonasScreen") -> bool:
    """True when focus is on the visible library RoleplayItemList."""
    if not screen.is_attached:
        return False
    focused = screen.app.focused
    return (
        isinstance(focused, RoleplayItemList)
        and focused.id == "personas-library-rows"
        and widget_effectively_displayed(screen, focused)
    )


def focus_steal_blocked(screen: "PersonasScreen") -> bool:
    """True when focus sits in an active, visible text input outside editors."""
    if not screen.is_attached:
        return False
    focused = screen.app.focused
    if not isinstance(focused, (Input, TextArea)):
        return False
    if not widget_effectively_displayed(screen, focused):
        return False
    return not any(
        getattr(node, "id", None)
        in ("ccp-character-editor-view", "ccp-persona-editor-view")
        for node in focused.ancestors
    )


def build_shortcut_context(
    screen: "PersonasScreen", conversation_view_id: str
) -> ShortcutContext:
    """Build truthful footer shortcut hints from live workbench state."""
    editing = screen._edit_mode in ("create", "edit")
    can_save = screen._can_save_current_view()
    in_text_input = screen._focus_in_text_input()
    list_focused = screen._focus_is_library_list()
    try:
        transcript_open = bool(screen.query_one(conversation_view_id).display)
    except QueryError:
        transcript_open = False
    new_action = ShortcutAction(
        "ctrl+n",
        "new",
        available=(
            screen.state.active_mode != "characters"
            or screen._local_character_actions_allowed()
        ),
    )
    search_action = ShortcutAction("ctrl+f", "search")
    save_action = ShortcutAction("ctrl+s", "save", available=can_save)
    back_action = ShortcutAction("esc", "back", available=editing or transcript_open)
    leading = (
        (save_action, back_action, new_action, search_action)
        if editing
        else (new_action, search_action, save_action, back_action)
    )
    return ShortcutContext(
        source="personas",
        actions=(
            *leading,
            ShortcutAction(
                "ctrl+enter",
                "to Console",
                available=screen._console_action_allowed(),
            ),
            ShortcutAction("m", "mark", available=list_focused),
            ShortcutAction("f6", "pane"),
            ShortcutAction("c/p/d/l", "mode"),
            ShortcutAction("[ ]", "mode"),
            ShortcutAction(
                "s",
                "sort",
                available=(
                    (
                        screen.state.active_mode in ("characters", "personas")
                        and not in_text_input
                    )
                    or (
                        screen.state.active_mode in ("dictionaries", "lore")
                        and list_focused
                    )
                ),
            ),
            ShortcutAction(
                "space",
                "toggle",
                available=(
                    screen.state.active_mode in ("dictionaries", "lore")
                    and list_focused
                ),
            ),
        ),
    )


def sync_footer_shortcuts(screen: "PersonasScreen") -> None:
    """Push the live shortcut context to AppFooterStatus when it changed."""
    if not screen.is_attached:
        return
    try:
        footer = screen.query_one("AppFooterStatus")
    except QueryError:
        return
    ctx = screen._shortcut_context()
    if ctx == screen._last_shortcut_context:
        return
    screen._last_shortcut_context = ctx
    set_ctx = getattr(footer, "set_shortcut_context", None)
    if callable(set_ctx):
        set_ctx(ctx)


def clear_footer_shortcuts(screen: "PersonasScreen") -> None:
    """Clear the personas footer shortcut registration."""
    try:
        footer = screen.query_one("AppFooterStatus")
    except QueryError:
        return
    clear_ctx = getattr(footer, "clear_shortcut_context", None)
    if callable(clear_ctx):
        clear_ctx(source="personas")
