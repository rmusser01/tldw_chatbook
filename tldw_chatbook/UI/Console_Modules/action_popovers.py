"""Orchestration for anchored Stop/Voice popovers and composer voice state."""

from __future__ import annotations

from typing import Any

from textual.css.query import NoMatches, QueryError
from textual.widgets import Button

from ...Widgets.Console.console_action_popover import (
    ConsoleStopPopover,
    ConsoleVoicePopover,
)
from ...Widgets.Console.console_composer_bar import ConsoleComposerBar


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


def dismiss_action_popovers(screen: Any, *, restore_focus: bool = True) -> bool:
    """Close any open Stop/Voice action popover; return True if one closed."""
    closed = False
    for selector, cls in (
        ("#console-stop-popover", ConsoleStopPopover),
        ("#console-voice-popover", ConsoleVoicePopover),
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
    try:
        voice_pop = screen.query_one("#console-voice-popover", ConsoleVoicePopover)
        if voice_pop.is_open:
            voice_pop.dismiss(restore_focus=False)
    except (NoMatches, QueryError):
        pass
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


def toggle_voice_popover(screen: Any) -> None:
    """Toggle `#console-voice-popover` anchored to `#console-dictation-menu-trigger`."""
    if screen._console_setup_modal_blocking():
        return
    try:
        voice_pop = screen.query_one("#console-voice-popover", ConsoleVoicePopover)
    except (NoMatches, QueryError):
        return
    try:
        stop_pop = screen.query_one("#console-stop-popover", ConsoleStopPopover)
        if stop_pop.is_open:
            stop_pop.dismiss(restore_focus=False)
    except (NoMatches, QueryError):
        pass
    composer = screen._console_composer_or_none()
    if voice_pop.is_open:
        voice_pop.dismiss(restore_focus=True)
        return
    try:
        trigger = screen.query_one("#console-dictation-menu-trigger", Button)
    except (NoMatches, QueryError):
        trigger = composer
    if composer is not None:
        voice_pop.sync_auto_speak(
            enabled=getattr(composer, "_auto_speak_enabled", False),
            paused=getattr(composer, "_auto_speak_paused", False),
        )
        voice_pop.sync_hands_free_state(
            getattr(composer, "_hands_free_active", False),
            starting=getattr(composer, "_hands_free_starting", False),
        )
    voice_pop.open_for(trigger, restore_target=composer)


def handle_popover_outside_mouse_down(screen: Any, target: Any) -> None:
    """Dismiss an open action popover on outside mouse click (leaving trigger toggle intact)."""
    pairs = (
        ("#console-stop-popover", ConsoleStopPopover, "console-stop-menu-trigger"),
        ("#console-voice-popover", ConsoleVoicePopover, "console-dictation-menu-trigger"),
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
        popover.dismiss(restore_focus=False)


def sync_composer_voice_options(
    screen: Any,
    *,
    auto_speak_enabled: bool | None = None,
    auto_speak_paused: bool | None = None,
    hands_free_active: bool | None = None,
    hands_free_starting: bool | None = None,
) -> None:
    """Keep `#console-voice-popover` and `#console-native-composer` in sync."""
    composer = screen._console_composer_or_none()
    if composer is not None:
        composer.sync_voice_options_state(
            auto_speak_enabled=auto_speak_enabled,
            auto_speak_paused=auto_speak_paused,
            hands_free_active=hands_free_active,
            hands_free_starting=hands_free_starting,
        )
    try:
        voice_pop = screen.query_one("#console-voice-popover", ConsoleVoicePopover)
    except (NoMatches, QueryError):
        return
    if auto_speak_enabled is not None or auto_speak_paused is not None:
        eff_enabled = (
            getattr(composer, "_auto_speak_enabled", auto_speak_enabled)
            if composer is not None
            else bool(auto_speak_enabled)
        )
        eff_paused = (
            getattr(composer, "_auto_speak_paused", auto_speak_paused)
            if composer is not None
            else bool(auto_speak_paused)
        )
        voice_pop.sync_auto_speak(enabled=bool(eff_enabled), paused=bool(eff_paused))
    if hands_free_active is not None or hands_free_starting is not None:
        eff_active = (
            getattr(composer, "_hands_free_active", hands_free_active)
            if composer is not None
            else bool(hands_free_active)
        )
        eff_starting = (
            getattr(composer, "_hands_free_starting", hands_free_starting)
            if composer is not None
            else bool(hands_free_starting)
        )
        voice_pop.sync_hands_free_state(bool(eff_active), starting=bool(eff_starting))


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
