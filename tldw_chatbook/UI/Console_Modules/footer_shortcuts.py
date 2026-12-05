"""Ranked Console footer shortcut builder and layout helpers (ADR-210 / Spec §8.4)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from textual.app import ScreenStackError
from textual.css.query import NoMatches, QueryError
from textual.widget import Widget

from ...Chat.console_rail_state import CONSOLE_SINGLE_PANE_COLUMNS
from . import composer_run_controls as run_controls
from .left_rail import rail_focus_shortcuts

if TYPE_CHECKING:
    from ...Widgets.Console.console_deck_tray import ConsoleDeckTray  # noqa: F401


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

#: TASK-24703: below the single-pane threshold rail edge handles hide, so Alt+I /
#: Alt+C stay discoverable via keyboard navigation shortcuts.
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

    # 1. State-critical (only when active).
    ranked: list[tuple[str, str]] = []
    if stop_active:
        ranked.append(("Ctrl+G", "stop run"))
    if _pending_approvals_count(screen) > 0:
        ranked.append(("Alt+A", "approval"))
    if focus_mode:
        ranked.append(("Ctrl+Shift+F", "exit focus"))

    # 2. Focused-region active keys.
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

    # 3. Primary navigation.
    single_pane = console_footer_is_single_pane(screen)
    if single_pane:
        ranked.extend((("Alt+I", "inspect"), ("Alt+C", "context")))
    ranked.extend((("Alt+M", "model"), ("Ctrl+K", "chats")))
    if not rail_focused:
        ranked.append(("F6", "pane"))

    # 4. Palette & secondary.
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

    # 5. Always pinned last & visible.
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
