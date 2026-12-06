"""Console Workbench focus-ring traversal, target resolution, and deck palette actions."""

from __future__ import annotations

from typing import Any

from textual.app import ScreenStackError
from textual.css.query import NoMatches, QueryError
from textual.widget import Widget

from ...Chat.console_rail_state import CONSOLE_SINGLE_PANE_COLUMNS

CONSOLE_WORKBENCH_SHORTCUTS: tuple[tuple[str, str], ...] = (
    ("Enter", "send"),
    ("Ctrl+J", "newline"),
    ("/", "commands"),
    ("Alt+M", "model"),
    ("Ctrl+K", "chats"),
    ("F6", "pane"),
    ("Ctrl+P", "palette"),
    ("Alt+A", "approval"),
    ("Alt+I", "inspect"),
    ("Alt+C", "context"),
    ("Ctrl+O", "settings"),
    ("Ctrl+T", "new tab"),
    ("Shift+F6", "previous pane"),
    ("F1", "keys"),
)

CONSOLE_WORKBENCH_SHORTCUTS_SINGLE_PANE: tuple[tuple[str, str], ...] = (
    ("Alt+I", "inspect"),
    ("Alt+C", "context"),
    *(
        pair
        for pair in CONSOLE_WORKBENCH_SHORTCUTS
        if pair[0] not in ("Alt+I", "Alt+C")
    ),
)

CONSOLE_WORKBENCH_SHORTCUTS_SETUP_BLOCKED: tuple[
    tuple[str, str] | tuple[str, str, bool], ...
] = (
    ("Enter", "continue setup"),
    *(pair for pair in CONSOLE_WORKBENCH_SHORTCUTS if pair[0] in ("F1", "Ctrl+P")),
    ("F6", "pane", False),
)

CONSOLE_WORKBENCH_SHORTCUTS_COVERED: tuple[
    tuple[str, str] | tuple[str, str, bool], ...
] = (
    ("Ctrl+P", "palette"),
    ("F1", "keys", False),
    ("F6", "pane", False),
)

CONSOLE_WORKBENCH_SHORTCUTS_TERMINAL: tuple[tuple[str, str], ...] = (
    ("Ctrl+]", "release input"),
    ("F6", "pane"),
    ("Ctrl+P", "palette"),
    ("Shift+F6", "previous pane"),
    ("F1", "keys"),
)


def console_footer_is_single_pane(screen: Any) -> bool:
    """Return whether the shell is below the single-pane threshold."""
    try:
        available_columns = screen._console_rail_available_columns()
    except Exception:  # noqa: BLE001 - ordering hint only, never fatal
        return False
    return (
        available_columns is not None
        and available_columns < CONSOLE_SINGLE_PANE_COLUMNS
    )


def console_covered_by_dialog(screen: Any) -> bool:
    """Return whether a modal screen sits above this one in the stack."""
    stack = screen.app.screen_stack
    return screen in stack[:-1] and stack[-1].is_modal


def console_rail_focus_active(screen: Any) -> bool:
    """Return whether live focus is inside either mounted rail."""
    try:
        focused = screen.app.focused
    except ScreenStackError:
        return False
    if not isinstance(focused, Widget):
        return False
    for rail_id in ("console-left-rail", "console-right-rail"):
        try:
            rail = screen.query_one(f"#{rail_id}")
        except (NoMatches, QueryError):
            continue
        if focused is rail or rail in focused.ancestors:
            return True
    return False


def console_inspector_active(screen: Any) -> bool:
    """Return whether live focus is the Inspector rail or a descendant."""
    from .right_rail import ConsoleInspectorRail

    try:
        rail = screen.query_one("#console-right-rail", ConsoleInspectorRail)
    except (NoMatches, QueryError):
        return False
    try:
        focused = screen.app.focused
    except ScreenStackError:
        return False
    return isinstance(focused, Widget) and rail.inspector_active(focused)


def _deck_tray_visible(screen: Any) -> bool:
    """Return True when ``#console-deck-tray`` is mounted and displayed."""
    try:
        tray = screen.query_one("#console-deck-tray")
    except (NoMatches, QueryError):
        return False
    return bool(getattr(tray, "display", False))


def _active_send_verb(screen: Any) -> str:
    """Return live Enter action verb matching the composer's dispatch mode."""
    try:
        composer = screen._console_composer_or_none()
    except Exception:  # noqa: BLE001
        composer = None
    mode = str(getattr(composer, "_send_mode", "send") or "send")
    if mode == "raw_cli":
        return "run"
    if mode == "queue":
        return "queue"
    return "send"


def _pending_approvals_count(screen: Any) -> int:
    """Best-effort active approval count for Spec §8.4 state-critical ranking."""
    reader = getattr(screen, "_console_pending_approval_count", None)
    if callable(reader):
        try:
            return max(0, int(reader() or 0))
        except Exception:  # noqa: BLE001
            return 0
    return 0


def build_console_footer_shortcuts(
    screen: Any,
) -> tuple[tuple[str, str] | tuple[str, str, bool], ...]:
    """Build Console Workbench footer shortcuts strictly ranked per Spec §8.4."""
    from . import composer_run_controls as run_controls
    from .left_rail import rail_focus_shortcuts

    if console_covered_by_dialog(screen):
        return CONSOLE_WORKBENCH_SHORTCUTS_COVERED
    focus_mode = bool(getattr(getattr(screen, "app_instance", None), "focus_mode", False))
    if screen._console_setup_modal_blocking():
        if focus_mode:
            return (("Ctrl+Shift+F", "exit focus"), *CONSOLE_WORKBENCH_SHORTCUTS_SETUP_BLOCKED)
        by_key = {pair[0]: pair for pair in CONSOLE_WORKBENCH_SHORTCUTS_SETUP_BLOCKED}
        extra = tuple(
            pair
            for pair in CONSOLE_WORKBENCH_SHORTCUTS_SETUP_BLOCKED
            if pair[0] not in {"Enter", "Ctrl+P", "F1", "F6"}
        )
        return (
            by_key["Enter"],
            by_key["Ctrl+P"],
            *extra,
            ("Ctrl+Shift+F", "focus"),
            by_key["F1"],
            by_key["F6"],
        )

    inspector_focused = console_inspector_active(screen)
    rail_focused = console_rail_focus_active(screen)
    terminal_open = bool(getattr(screen, "_console_terminal_open", False))

    if terminal_open:
        shortcuts: tuple[tuple[str, str], ...] = CONSOLE_WORKBENCH_SHORTCUTS_TERMINAL
        focus_label = "exit focus" if focus_mode else "focus"
        shortcuts = (("Ctrl+Shift+F", focus_label), *shortcuts)
        if inspector_focused:
            shortcuts = (("n/p", "Sections"), *shortcuts)
        if rail_focused:
            shortcuts = rail_focus_shortcuts(shortcuts, home="terminal")
        shortcuts = run_controls.with_transcript_keys(screen, shortcuts)
        shortcuts = run_controls.with_stop_shortcut(screen, shortcuts)
        return tuple(
            pair for pair in shortcuts if pair[0] != "F1"
        ) + (("F1", "keys"),)

    try:
        focused_widget = screen.focused
    except ScreenStackError:
        focused_widget = None
    in_transcript = run_controls.focus_in_transcript(focused_widget)
    screen._console_transcript_keys_footer = in_transcript

    stop_active = run_controls.stop_available(screen)
    screen._console_stop_key_advertised = stop_active

    ranked: list[tuple[str, str]] = []
    if stop_active:
        ranked.append(("Ctrl+G", "stop run"))
    if _pending_approvals_count(screen) > 0:
        ranked.append(("Alt+A", "approval"))
    if focus_mode:
        ranked.append(("Ctrl+Shift+F", "exit focus"))

    if rail_focused:
        if inspector_focused:
            ranked.append(("n/p", "Sections"))
        ranked.append(("Esc", "composer · F6 panes"))
    elif in_transcript:
        ranked.extend(
            (
                ("", "Transcript keys · Esc to type"),
                ("j/k", "select"),
                ("Y", "trace"),
                ("U", "review reports"),
            )
        )
    else:
        ranked.extend(
            (
                ("Enter", _active_send_verb(screen)),
                ("Ctrl+J", "newline"),
                ("/", "commands"),
            )
        )
        if _deck_tray_visible(screen):
            ranked.append(("Tab", "deck"))

    single_pane = console_footer_is_single_pane(screen)
    if single_pane:
        ranked.extend((("Alt+I", "inspect"), ("Alt+C", "context")))
    ranked.extend((("Alt+M", "model"), ("Ctrl+K", "chats")))
    if not rail_focused:
        ranked.append(("F6", "pane"))

    ranked.append(("Ctrl+P", "palette"))
    if not focus_mode:
        ranked.append(("Ctrl+Shift+F", "focus"))
    if not single_pane:
        ranked.extend((("Alt+I", "inspect"), ("Alt+C", "context")))
    ranked.extend(
        (
            ("Ctrl+O", "settings"),
            ("Ctrl+T", "new tab"),
            ("Shift+F6", "previous pane"),
        )
    )

    ranked.append(("F1", "keys"))
    return tuple(ranked)


def register_console_footer_shortcuts(screen: Any) -> None:
    """Register the current Spec §8.4 ranked Console shortcuts with BaseAppScreen."""
    screen.register_footer_shortcuts(
        source="console",
        shortcuts=build_console_footer_shortcuts(screen),
    )


def rendered_footer_text(screen: Any) -> str:
    """Return the rendered single-line Footer / AppFooterStatus plain text."""
    from ...Widgets.AppFooterStatus import AppFooterStatus

    footer = None
    try:
        footer = screen.query_one(AppFooterStatus)
    except (NoMatches, QueryError):
        app = getattr(screen, "app", None)
        if app is not None:
            try:
                footer = app.query_one(AppFooterStatus)
            except (NoMatches, QueryError):
                footer = None
    if footer is None:
        return ""
    display = getattr(footer, "_shortcut_display", None)
    if display is None:
        return str(getattr(footer, "shortcut_text", "") or "")
    renderable = getattr(display, "renderable", None)
    if hasattr(renderable, "plain"):
        return str(renderable.plain)
    content = getattr(display, "content", None)
    if isinstance(content, str):
        return content
    return str(display.render())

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
        "console-native-composer",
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


def sync_console_setup_modal_presentation(
    screen: Any,
    modal: Any,
    card_state: Any,
    *,
    action_label: str,
    action_tooltip: str,
    staged_evidence_notice: str,
    detected_server_action: Any,
) -> None:
    """Sync setup modal state, composer lock, and focus across block transitions."""
    app = getattr(screen, "app", None)
    focused = getattr(app, "focused", None)
    was_blocking = bool(modal.is_blocking)
    focus_in_modal = was_blocking and (
        focused is None or screen._is_descendant_or_self(focused, modal)
    )
    modal.sync_card_state(
        card_state,
        action_label=action_label,
        action_tooltip=action_tooltip,
        staged_evidence_notice=staged_evidence_notice,
    )
    modal.sync_detected_server_action(detected_server_action)
    blocking = bool(modal.is_blocking)
    screen._apply_console_setup_block(blocking)
    if blocking:
        screen._maybe_start_console_local_discovery()
        if not screen._resume_navigation_startup_in_progress:
            screen.call_after_refresh(modal.focus_primary_action)
        return
    if (
        was_blocking
        and focus_in_modal
        and getattr(screen, "is_current", False)
        and not screen._resume_navigation_startup_in_progress
        and not screen._console_covered_by_dialog()
    ):
        screen._restore_console_workbench_focus()
