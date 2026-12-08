"""Orchestration for anchored Stop/Voice/Overflow popovers and Command Drawer."""

from __future__ import annotations

from typing import Any

from textual.css.query import NoMatches, QueryError
from textual.widgets import Button

from ...Chat.console_ephemeral import ACTION_SAVE_CHAT
from ...Widgets.Console.console_action_popover import (
    ConsoleStatusOverflowPopover,
    ConsoleStopPopover,
    ConsoleVoicePopover,
)
from ...Widgets.Console.console_command_drawer import ConsoleCommandDrawer
from ...Widgets.Console.console_composer_bar import ConsoleComposerBar
from ...Widgets.Console.console_control_bar import (
    ConsoleAutoSpeakChanged,
    ConsoleHandsFreeToggleRequested,
)
from ...Widgets.Console.console_status_chips import ConsoleStatusChips


def _stop_popover_state(screen: Any) -> tuple[bool, str, bool, str]:
    """Compute live enablement + explanations for `#console-stop-popover`."""
    composer = screen._console_composer_or_none()
    has_draft = bool(composer is not None and composer.draft_text().strip())
    run_active = bool(composer is not None and composer.run_active)
    can_redirect = run_active and has_draft
    if not run_active:
        redirect_reason = "No active run to redirect."
    elif not has_draft:
        redirect_reason = "Type your correction in the composer, then press Redirect."
    else:
        redirect_reason = "Cut off the current turn and re-run it with your draft."

    agent = getattr(screen, "_agent", None)
    can_stop_subagents = bool(
        agent is not None and agent._console_agent_cancel_all_visible()
    )
    stop_reason = (
        "Cancel all running sub-agents for this conversation."
        if can_stop_subagents
        else "No active sub-agents to stop."
    )
    return can_redirect, redirect_reason, can_stop_subagents, stop_reason


def _widget_is_visible(widget: Any) -> bool:
    """Return True when ``widget`` is mounted, visible, and laid out with non-zero width."""
    if widget is None or not getattr(widget, "is_mounted", False):
        return False
    if not getattr(widget, "display", False):
        return False
    styles = getattr(widget, "styles", None)
    if getattr(styles, "display", None) == "none":
        return False
    region = getattr(widget, "region", None)
    return int(getattr(region, "width", 0) or 0) > 0


def sync_stop_popover_actions(screen: Any) -> None:
    """Refresh `#console-stop-popover` rows from live run and fleet state."""
    try:
        popover = screen.query_one("#console-stop-popover", ConsoleStopPopover)
    except (NoMatches, QueryError):
        return
    can_redirect, redirect_reason, can_sub, sub_reason = _stop_popover_state(screen)
    popover.sync_actions(
        can_redirect=can_redirect,
        redirect_reason=redirect_reason,
        can_stop_subagents=can_sub,
        stop_subagents_reason=sub_reason,
    )
    composer = screen._console_composer_or_none()
    stop_available = bool(
        composer is not None
        and (
            getattr(composer, "run_active", False)
            or getattr(composer, "_stop_available", False)
        )
    )
    if popover.is_open and not stop_available and not can_sub:
        try:
            focused = screen.app.focused
        except Exception:
            focused = None
        focused_inside = focused is not None and screen._is_descendant_or_self(
            focused, popover
        )
        popover.dismiss(restore_focus=focused_inside)


def command_drawer_or_none(screen: Any) -> ConsoleCommandDrawer | None:
    """Return `#console-command-drawer` if mounted on ``screen``, else None."""
    try:
        return screen.query_one("#console-command-drawer", ConsoleCommandDrawer)
    except (NoMatches, QueryError):
        return None


def dismiss_action_popovers(screen: Any, *, restore_focus: bool = True) -> bool:
    """Close any open Stop/Voice/Overflow popover or Command Drawer."""
    closed = False
    for selector, cls in (
        ("#console-command-drawer", ConsoleCommandDrawer),
        ("#console-stop-popover", ConsoleStopPopover),
        ("#console-voice-popover", ConsoleVoicePopover),
        ("#console-status-overflow-popover", ConsoleStatusOverflowPopover),
    ):
        try:
            popover = screen.query_one(selector, cls)
        except (NoMatches, QueryError):
            continue
        if popover.is_open:
            popover.dismiss(restore_focus=restore_focus)
            closed = True
    return closed


def toggle_stop_popover(screen: Any) -> None:
    """Toggle `#console-stop-popover` anchored to `#console-stop-menu-trigger`."""
    if screen._console_setup_modal_blocking():
        return
    try:
        stop_pop = screen.query_one("#console-stop-popover", ConsoleStopPopover)
    except (NoMatches, QueryError):
        return
    _dismiss_sibling_popovers(screen, "#console-stop-popover")
    composer = screen._console_composer_or_none()
    if stop_pop.is_open:
        stop_pop.dismiss(restore_focus=True)
        return
    try:
        trigger = screen.query_one("#console-stop-menu-trigger", Button)
    except (NoMatches, QueryError):
        trigger = composer
    sync_stop_popover_actions(screen)
    stop_pop.open_for(trigger, restore_target=composer)


def toggle_voice_popover(
    screen: Any,
    *,
    anchor: Any = None,
    restore_target: Any = None,
    prefer_status_anchor: bool = False,
) -> None:
    """Toggle `#console-voice-popover` anchored cleanly to a visible control."""
    if screen._console_setup_modal_blocking():
        return
    try:
        voice_pop = screen.query_one("#console-voice-popover", ConsoleVoicePopover)
    except (NoMatches, QueryError):
        return
    _dismiss_sibling_popovers(screen, "#console-voice-popover")
    composer = screen._console_composer_or_none()
    if voice_pop.is_open:
        voice_pop.dismiss(restore_focus=True)
        return
    trigger = anchor if _widget_is_visible(anchor) else None
    if trigger is None:
        try:
            dict_trigger = screen.query_one("#console-dictation-menu-trigger", Button)
        except (NoMatches, QueryError):
            dict_trigger = None
        if _widget_is_visible(dict_trigger):
            trigger = dict_trigger
    if trigger is None and prefer_status_anchor:
        try:
            status_text = screen.query_one("#console-status-chips #console-status-text")
        except (NoMatches, QueryError):
            status_text = None
        if _widget_is_visible(status_text):
            trigger = status_text
    if trigger is None:
        try:
            menu_trigger = screen.query_one("#console-composer-menu", Button)
        except (NoMatches, QueryError):
            menu_trigger = None
        if _widget_is_visible(menu_trigger):
            trigger = menu_trigger
    if trigger is None:
        trigger = composer
    effective_restore = (
        restore_target
        if restore_target is not None and _widget_is_visible(restore_target)
        else composer
    )
    if composer is not None:
        voice_pop.sync_auto_speak(
            enabled=getattr(composer, "_auto_speak_enabled", False),
            paused=getattr(composer, "_auto_speak_paused", False),
        )
        voice_pop.sync_hands_free_state(
            getattr(composer, "_hands_free_active", False),
            starting=getattr(composer, "_hands_free_starting", False),
        )
    voice_pop.open_for(trigger, restore_target=effective_restore)


def open_voice_popover_from_status(screen: Any) -> None:
    """Open `#console-voice-popover` from Slot 4 voice flags or overflow."""
    try:
        status_text = screen.query_one("#console-status-chips #console-status-text")
    except (NoMatches, QueryError):
        status_text = None
    composer = screen._console_composer_or_none()
    toggle_voice_popover(
        screen,
        restore_target=status_text or composer,
        prefer_status_anchor=True,
    )


def _dismiss_sibling_popovers(screen: Any, keep_id: str) -> None:
    for selector, cls in (
        ("#console-command-drawer", ConsoleCommandDrawer),
        ("#console-stop-popover", ConsoleStopPopover),
        ("#console-voice-popover", ConsoleVoicePopover),
        ("#console-status-overflow-popover", ConsoleStatusOverflowPopover),
    ):
        if selector == keep_id:
            continue
        try:
            other = screen.query_one(selector, cls)
        except (NoMatches, QueryError):
            continue
        if other.is_open:
            other.dismiss(restore_focus=False)


def open_command_drawer(screen: Any, *, check_setup_block: bool = True) -> bool:
    """Populate and open `#console-command-drawer` anchored above `[+ Menu]`."""
    if check_setup_block and screen._console_setup_modal_blocking():
        return False
    drawer = command_drawer_or_none(screen)
    if drawer is None:
        return False
    _dismiss_sibling_popovers(screen, "#console-command-drawer")
    dismiss_popup = getattr(screen, "_dismiss_console_command_popup", None)
    if callable(dismiss_popup):
        dismiss_popup()
    from . import composer_menu_entries as menu_entries
    from . import composer_run_controls as run_controls

    composer = screen._console_composer_or_none()
    try:
        trigger = screen.query_one("#console-composer-menu", Button)
    except (NoMatches, QueryError):
        trigger = composer
    store = screen._ensure_console_chat_store()
    screen._console_command_drawer_open_visit = (store, store.active_session_epoch())
    entries = menu_entries.build_composer_menu_entries(
        **run_controls.composer_menu_state(screen)
    )
    drawer.open_with_entries(entries, trigger=trigger, restore_target=composer)
    return True


def toggle_command_drawer(screen: Any, *, check_setup_block: bool = True) -> None:
    """Toggle `#console-command-drawer` from `[+ Menu]` or `Alt+.`."""
    try:
        active_screen = screen.app.screen
    except Exception:
        active_screen = screen
    if active_screen is not screen:
        return
    if check_setup_block and screen._console_setup_modal_blocking():
        return
    if getattr(screen, "_console_terminal_open", False):
        from .terminal import capturing_viewport

        if capturing_viewport(screen) is not None:
            return
    drawer = command_drawer_or_none(screen)
    if drawer is None:
        return
    if drawer.is_open:
        drawer.dismiss(restore_focus=True)
        return
    open_command_drawer(screen, check_setup_block=check_setup_block)


def handle_composer_menu_choice(screen: Any, action_id: str | None) -> None:
    """Route an activated drawer or legacy composer-menu action id."""
    if not action_id:
        return
    from . import composer_menu_entries as menu_entries
    if action_id == menu_entries.ACTION_BUDDY:
        from ..Navigation.buddy_management import open_buddy_management

        open_buddy_management(screen.app)
        return
    if action_id == ACTION_SAVE_CHAT:
        screen._session._dispatch_promote_console_temporary_session()
        return
    if action_id == menu_entries.ACTION_LIBRARY_ACCESS:
        screen._library_policy.open_access()
        return
    if action_id == menu_entries.ACTION_PROMPTS:
        screen._open_console_prompts_modal()
        return
    if action_id == menu_entries.ACTION_SIDE_QUESTION:
        open_visit = getattr(screen, "_console_command_drawer_open_visit", None)
        if open_visit is not None:
            open_store, open_epoch = open_visit
            if (
                getattr(screen, "_console_chat_store", None) is not open_store
                or open_store.active_session_epoch() != open_epoch
            ):
                screen.notify(
                    "The conversation changed. Reopen the composer menu.",
                    severity="warning",
                )
                return
        from . import composer_run_controls as run_controls

        run_controls.open_side_question(screen)
        return
    if action_id == menu_entries.ACTION_IMPROVE_CURRENT_DRAFT:
        screen._open_console_prompts_modal(initial_mode="improve")
        return
    if action_id == menu_entries.ACTION_SAVE_PROMPT_DRAFT:
        screen.action_save_console_prompt_draft()
        return
    if action_id == menu_entries.ACTION_UNDO_PROMPT_IMPROVEMENT:
        screen._undo_console_prompt_improvement()
        return
    if action_id == menu_entries.ACTION_ATTACH_CONTEXT:
        screen.run_worker(screen._handle_console_attach_context(), exclusive=False)
        return
    if action_id == menu_entries.ACTION_PASTE_IMAGE:
        screen.action_paste_clipboard_image()
        return
    if action_id == menu_entries.ACTION_SEARCH_LIBRARY:
        screen._open_console_library_search()
        return
    if action_id == menu_entries.ACTION_SAVE_CHATBOOK:
        screen._save_console_chatbook_from_visible_action()
        return
    if action_id == menu_entries.ACTION_DICTATE:
        screen._dictation._handle_console_dictation_button()
        return
    if action_id == menu_entries.ACTION_TOGGLE_AUTO_SPEAK:
        composer = screen._console_composer_or_none()
        enabled = bool(getattr(composer, "_auto_speak_enabled", False))
        screen.on_console_auto_speak_changed(ConsoleAutoSpeakChanged(not enabled))
        return
    if action_id == menu_entries.ACTION_TOGGLE_HANDS_FREE:
        composer = screen._console_composer_or_none()
        active = bool(getattr(composer, "_hands_free_active", False))
        screen.on_console_hands_free_toggle_requested(
            ConsoleHandsFreeToggleRequested(not active)
        )
        return
    if action_id == menu_entries.ACTION_GENERATE_IMAGE:
        screen.run_worker(screen._open_console_generate_image_modal(), exclusive=False)
        return
    if action_id == menu_entries.ACTION_GENERATE_CAPTION:
        screen._insert_console_caption_prompt()
        return
    if action_id == menu_entries.ACTION_GENERATE_VIDEO:
        screen._append_to_console_draft("/generate-video ")
        screen._sync_console_workbench_actions_from_draft()
        screen._focus_console_composer_if_needed(force=True)
        return
    if action_id == menu_entries.ACTION_IMPERSONATE:
        screen.run_worker(
            screen._run_console_impersonate(),
            exclusive=True,
            group="console-impersonate",
        )


def toggle_status_overflow_popover(screen: Any) -> None:
    """Toggle `#console-status-overflow-popover` anchored to `#console-status-text`."""
    if screen._console_setup_modal_blocking():
        return
    try:
        overflow_pop = screen.query_one(
            "#console-status-overflow-popover", ConsoleStatusOverflowPopover
        )
    except (NoMatches, QueryError):
        return
    _dismiss_sibling_popovers(screen, "#console-status-overflow-popover")
    try:
        status_chips = screen.query_one("#console-status-chips", ConsoleStatusChips)
        status_text = status_chips.query_one("#console-status-text")
    except (NoMatches, QueryError):
        status_chips = None
        status_text = screen._console_composer_or_none()
    if overflow_pop.is_open:
        overflow_pop.dismiss(restore_focus=True)
        return
    folded = tuple(
        (seg.name, seg.label)
        for seg in (getattr(status_chips, "folded_flags", ()) or ())
    )
    if not folded:
        return
    overflow_pop.sync_flags(folded)
    restore_target = status_text or screen._console_composer_or_none()
    overflow_pop.open_for(status_text, restore_target=restore_target)


def handle_overflow_flag_selected(screen: Any, segment_name: str) -> None:
    """Dispatch activation for a Slot 4 flag chosen inside the overflow popover."""
    if segment_name in {"voice-hands-free", "voice-auto-speak"}:
        open_voice_popover_from_status(screen)
        return
    try:
        status_chips = screen.query_one("#console-status-chips", ConsoleStatusChips)
        status_text = status_chips._status_text()
    except (NoMatches, QueryError):
        return
    status_text._post_for(segment_name)


def handle_popover_outside_mouse_down(screen: Any, target: Any) -> None:
    """Dismiss open action popovers or command drawer on outside click."""
    pairs = (
        ("#console-stop-popover", ConsoleStopPopover, "console-stop-menu-trigger"),
        ("#console-voice-popover", ConsoleVoicePopover, "console-dictation-menu-trigger"),
        ("#console-status-overflow-popover", ConsoleStatusOverflowPopover, "console-status-text"),
        ("#console-command-drawer", ConsoleCommandDrawer, "console-composer-menu"),
    )
    for selector, cls, trigger_id in pairs:
        try:
            popover = screen.query_one(selector, cls)
        except (NoMatches, QueryError):
            continue
        if not popover.is_open:
            continue
        if target is not None:
            if getattr(target, "id", None) == trigger_id:
                continue
            if screen._is_descendant_or_self(target, popover):
                continue
        if cls is ConsoleCommandDrawer:
            focused = getattr(screen, "focused", None)
            restore_focus = focused is None or screen._is_descendant_or_self(
                focused, popover
            )
            popover.dismiss(restore_focus=restore_focus)
        else:
            popover.dismiss(restore_focus=False)


def sync_composer_voice_options(
    screen: Any,
    *,
    auto_speak_enabled: bool | None = None,
    auto_speak_paused: bool | None = None,
    hands_free_active: bool | None = None,
    hands_free_starting: bool | None = None,
) -> None:
    """Keep `#console-voice-popover`, `#console-native-composer`, and status strip in sync."""
    composer = screen._console_composer_or_none()
    if composer is not None:
        composer.sync_voice_options_state(
            auto_speak_enabled=auto_speak_enabled,
            auto_speak_paused=auto_speak_paused,
            hands_free_active=hands_free_active,
            hands_free_starting=hands_free_starting,
        )
    eff_enabled = bool(
        getattr(composer, "_auto_speak_enabled", auto_speak_enabled)
        if composer is not None
        else auto_speak_enabled
    )
    eff_paused = bool(
        getattr(composer, "_auto_speak_paused", auto_speak_paused)
        if composer is not None
        else auto_speak_paused
    )
    eff_active = bool(
        getattr(composer, "_hands_free_active", hands_free_active)
        if composer is not None
        else hands_free_active
    )
    eff_starting = bool(
        getattr(composer, "_hands_free_starting", hands_free_starting)
        if composer is not None
        else hands_free_starting
    )
    try:
        status_chips = screen.query_one("#console-status-chips", ConsoleStatusChips)
    except (NoMatches, QueryError):
        status_chips = None
    if status_chips is not None:
        status_chips.sync_voice_flags(
            auto_speak_enabled=eff_enabled,
            auto_speak_paused=eff_paused,
            hands_free_active=eff_active,
            hands_free_starting=eff_starting,
        )
    try:
        voice_pop = screen.query_one("#console-voice-popover", ConsoleVoicePopover)
    except (NoMatches, QueryError):
        return
    if auto_speak_enabled is not None or auto_speak_paused is not None:
        voice_pop.sync_auto_speak(enabled=eff_enabled, paused=eff_paused)
    if hands_free_active is not None or hands_free_starting is not None:
        voice_pop.sync_hands_free_state(eff_active, starting=eff_starting)


def handle_stop_subagents_requested(screen: Any) -> None:
    """Execute `Stop all sub-agents` from `#console-stop-popover`."""
    if screen._console_setup_modal_blocking():
        return
    agent = getattr(screen, "_agent", None)
    if agent is None:
        return
    cancelled = agent._cancel_all_console_agents()
    if cancelled:
        screen._request_console_agent_fleet_sync()
    else:
        screen.app_instance.notify("No active sub-agents to stop.", severity="warning")


def composer_or_none(screen: Any) -> ConsoleComposerBar | None:
    try:
        return screen.query_one("#console-native-composer", ConsoleComposerBar)
    except (NoMatches, QueryError):
        return None
