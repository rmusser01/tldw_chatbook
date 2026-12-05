"""Console Workbench focus-ring traversal, target resolution, and deck palette actions."""

from __future__ import annotations

from typing import Any

from textual.css.query import QueryError

#: The panes `ChatScreen._restore_console_workbench_focus` tries, after the
#: pane the user last focused, when focus sits outside every Console pane.
_RESTORE_FALLBACK_PANES = ("console-native-composer", "console-transcript-surface")

#: Shell container IDs that must never become Workbench Tab/F6 targets.
_NON_FOCUSABLE_CONTAINER_IDS = frozenset(
    {
        "console-top-bar",
        "console-workbench-header",
        "console-control-bar",
        "console-native-tab-strip",
        "console-left-rail",
        "console-context-rail-handle",
        "console-transcript-region",
        "console-transcript-surface",
        "console-right-rail",
        "console-inspector-rail-handle",
        "console-deck-tray",
        "console-staged-evidence-strip",
        "console-dispatch-recovery",
        "console-prompt-queue",
        "console-attachment-block",
        "console-status-chips",
    }
)


def workbench_restore_target(screen: Any) -> str | None:
    """Return the pane the focus restore picks for focus outside the panes.

    One source for the restore and for `claim_arrival_key`, which must make
    the choice the restore is about to make.

    Args:
        screen: The Console screen.

    Returns:
        The first reachable/displayed of the last-focused pane, the composer
        and the transcript, or None when none of them is available.
    """

    is_reachable = getattr(screen, "_console_pane_is_reachable", None)
    for widget_id in (
        screen._last_console_workbench_focus_id,
        *_RESTORE_FALLBACK_PANES,
    ):
        if not widget_id:
            continue
        if callable(is_reachable):
            if is_reachable(widget_id):
                return widget_id
        elif screen._is_console_widget_displayed(widget_id):
            return widget_id
    return None


def tab_region_roots_for_widget(
    widget: Any,
    tab_regions: tuple[tuple[str, ...], ...],
) -> tuple[str, ...] | None:
    """Return the nearest-ancestor ``CONSOLE_TAB_REGIONS`` tuple for ``widget``."""

    current = widget
    while current is not None:
        current_id = getattr(current, "id", None)
        if current_id:
            for roots in tab_regions:
                if current_id in roots:
                    return roots
        current = getattr(current, "parent", None)
    return None


def step_console_tab_region(
    screen: Any,
    focused: Any,
    tab_regions: tuple[tuple[str, ...], ...],
    *,
    direction: int = 1,
) -> bool:
    """Move focus within ``focused``'s nearest-ancestor Console Tab region.

    Returns False when ``focused`` sits outside every Console region so the
    caller can fall back to the default screen focus chain (e.g. nav chrome).
    """

    owner = tab_region_roots_for_widget(focused, tab_regions)
    if owner is None:
        return False
    focus_chain = list(getattr(screen, "focus_chain", ()))
    maximized = getattr(screen, "maximized", None)
    if maximized is not None:
        visible_subtree = set(maximized.walk_children(with_self=True))
        focus_chain = [node for node in focus_chain if node in visible_subtree]
    if not focus_chain:
        return True
    try:
        current_index = focus_chain.index(focused)
    except ValueError:
        candidates = [
            node
            for node in focus_chain
            if tab_region_roots_for_widget(node, tab_regions) == owner
        ]
        if candidates:
            screen.set_focus(candidates[0] if direction >= 0 else candidates[-1])
        return True
    chain_length = len(focus_chain)
    for step in range(1, chain_length + 1):
        candidate = focus_chain[(current_index + direction * step) % chain_length]
        if tab_region_roots_for_widget(candidate, tab_regions) == owner:
            screen.set_focus(candidate)
            return True
    return True


def _focusable_target_widget(screen: Any, target_id: str) -> Any | None:
    """Return a displayed, enabled leaf widget for ``target_id``, or None."""

    if target_id in _NON_FOCUSABLE_CONTAINER_IDS:
        return None
    if not screen._is_console_widget_displayed(target_id):
        return None
    try:
        widget = screen.query_one(f"#{target_id}")
    except QueryError:
        return None
    if getattr(widget, "disabled", False):
        return None
    return widget


def console_pane_is_reachable(
    screen: Any,
    pane_id: str,
    stand_in: str | None,
) -> bool:
    """Return whether F6 can land on a Console Workbench pane right now."""

    if pane_id == "console-top-bar":
        return any(
            _focusable_target_widget(screen, target_id) is not None
            for target_id in screen._console_workbench_focus_targets(pane_id)
        )
    if screen._is_console_widget_displayed(pane_id):
        return True
    if pane_id == "console-transcript-surface" and getattr(
        screen, "_console_terminal_open", False
    ):
        return bool(screen._terminal.owns_widget(screen._console_terminal_workspace))
    return stand_in is not None and screen._is_console_widget_displayed(stand_in)


def focus_console_workbench_target(screen: Any, widget_id: str) -> None:
    """Focus the first displayed, enabled candidate target for ``widget_id``."""

    for target_id in screen._console_workbench_focus_targets(widget_id):
        widget = _focusable_target_widget(screen, target_id)
        if widget is None:
            continue
        widget.can_focus = True
        widget.focus()
        screen._last_console_workbench_focus_id = widget_id
        return


def ensure_console_workbench_targets_focusable(
    screen: Any,
    pane_order: tuple[str, ...],
) -> None:
    """Ensure displayed, enabled Console Workbench focus targets have can_focus."""

    for pane_id in pane_order:
        for widget_id in screen._console_workbench_focus_targets(pane_id):
            widget = _focusable_target_widget(screen, widget_id)
            if widget is not None:
                widget.can_focus = True


def _notify_console(screen: Any, message: str, *, severity: str = "warning") -> None:
    """Deliver a palette-route notice through app_instance or screen."""

    app_instance = getattr(screen, "app_instance", None)
    notifier = getattr(app_instance, "notify", None)
    if callable(notifier):
        notifier(message, severity=severity)
        return
    screen_notify = getattr(screen, "notify", None)
    if callable(screen_notify):
        screen_notify(message, severity=severity)


def clear_staged_evidence(screen: Any) -> None:
    """Clear staged live-work evidence from the Console (palette twin)."""

    if screen._console_setup_modal_blocking():
        return
    if getattr(screen, "_pending_console_launch_context", None) is None:
        _notify_console(screen, "No staged evidence to clear.", severity="information")
        return
    screen._pending_console_launch_context = None
    screen._pending_console_launch_auto_open_inspector = False
    screen._console_evidence_sent_notice = None
    if not screen._sync_console_pending_launch_surfaces():
        screen.refresh(recompose=True)
    _notify_console(screen, "Staged evidence cleared", severity="information")


def manage_prompt_queue(screen: Any) -> None:
    """Open the prompt queue manager for the active session (palette twin)."""

    if screen._console_setup_modal_blocking():
        return
    controller = getattr(screen, "_console_chat_controller", None)
    if controller is None:
        controller = screen._ensure_console_chat_controller()
    store = getattr(controller, "store", None)
    session_id = getattr(store, "active_session_id", None) if store is not None else None
    if not session_id:
        _notify_console(screen, "No active conversation for queue management.")
        return
    snapshot = controller.prompt_queue_registry.snapshot(session_id)
    screen._open_console_prompt_queue(session_id, snapshot.revision)


def _run_recovery_palette_action(screen: Any, *, retry: bool) -> None:
    """Dispatch Retry or Discard for the active session's recoverable turn."""

    if screen._console_setup_modal_blocking():
        return
    controller = getattr(screen, "_console_chat_controller", None)
    if controller is None:
        controller = screen._ensure_console_chat_controller()
    store = getattr(controller, "store", None)
    session_id = getattr(store, "active_session_id", None) if store is not None else None
    if not session_id:
        _notify_console(screen, "No active conversation.")
        return
    from .dispatch_recovery import derive_dispatch_recovery_presentation

    recovery = store.dispatch_recovery_for_presentation(session_id)
    presentation = derive_dispatch_recovery_presentation(recovery)
    if recovery is not None and presentation.visible:
        target_ids = ("retry_response", "retry_anyway") if retry else ("discard",)
        action = next(
            (item for item in presentation.actions if item.action_id in target_ids),
            None,
        )
        if action is None or not action.enabled:
            verb = "retried" if retry else "discarded"
            reason = (
                (action.disabled_reason if action is not None else "")
                or presentation.warning
                or presentation.visible_copy
                or f"Interrupted turn cannot be {verb} right now."
            )
            _notify_console(screen, reason)
            return
        screen._dispatch_console_recovery_action(
            session_id,
            recovery.assistant_message_id,
            action.action_id,
            lambda: None,
        )
        return
    prompt_queue = getattr(screen, "_prompt_queue", None)
    if prompt_queue is not None:
        queue_presentation = prompt_queue.presentation_for(session_id)
        if (
            queue_presentation.primary_action == "turn-recovery"
            and queue_presentation.turn_recovery_id
        ):
            operation = "restore" if retry else "discard"
            screen.app.run_worker(
                prompt_queue.handle_primary_intent(
                    session_id,
                    action=f"turn-recovery:{operation}:{queue_presentation.turn_recovery_id}",
                    expected_revision=queue_presentation.revision,
                ),
                group="console-prompt-queue-shelf",
            )
            return
    _notify_console(
        screen, f"No interrupted turn to {'retry' if retry else 'discard'}."
    )


def retry_interrupted_turn(screen: Any) -> None:
    """Retry the active session's interrupted or recoverable turn (palette twin)."""

    _run_recovery_palette_action(screen, retry=True)


def discard_interrupted_turn(screen: Any) -> None:
    """Discard the active session's interrupted or recoverable turn (palette twin)."""

    _run_recovery_palette_action(screen, retry=False)
