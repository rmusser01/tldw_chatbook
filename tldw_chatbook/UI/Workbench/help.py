"""Contextual help for visible Workbench actions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Button, Static

from tldw_chatbook.UI.Workbench.workbench_state import WorkbenchAction
from tldw_chatbook.Widgets.modal_dismissal import SafeModalDismissMixin


@dataclass(frozen=True)
class WorkbenchHelpState:
    """Plain-text help content for the current Workbench route."""

    route_id: str
    title: str
    actions: tuple[WorkbenchAction, ...] = ()
    shortcuts: tuple[tuple[str, str], ...] = ()
    #: TASK-362: grouped keyboard map (group name -> (key, label) pairs). When
    #: present it replaces the flat ``shortcuts`` list so the help can surface the
    #: full vocabulary (panes, transcript, composer, modals), not just the handful
    #: of top-level bindings.
    shortcut_groups: tuple[tuple[str, tuple[tuple[str, str], ...]], ...] = ()
    #: TASK-1232: an optional free-text section (e.g. Console's "Agents"
    #: primer) rendered between Actions and Shortcuts. Generic rather than
    #: Console-specific so any other route can reuse it the same way.
    notes_heading: str = ""
    notes: tuple[str, ...] = ()

    def render_text(self) -> str:
        """Render visible actions and explicit shortcuts as plain text."""
        lines = [self.title]
        visible_actions = tuple(
            action for action in self.actions if not action.disabled
        )
        if visible_actions:
            lines.append("Actions:")
            lines.extend(f"- {action.label}" for action in visible_actions)
        if self.notes:
            lines.append(f"{self.notes_heading}:" if self.notes_heading else "Notes:")
            lines.extend(f"- {note}" for note in self.notes)
        if self.shortcut_groups:
            lines.append("Shortcuts:")
            for group_name, group_shortcuts in self.shortcut_groups:
                lines.append(f"  {group_name}:")
                lines.extend(f"    {key}: {label}" for key, label in group_shortcuts)
        elif self.shortcuts:
            lines.append("Shortcuts:")
            lines.extend(f"- {key}: {label}" for key, label in self.shortcuts)
        return "\n".join(lines)


class WorkbenchHelpPanel(SafeModalDismissMixin, ModalScreen[None]):
    """Modal panel showing contextual Workbench help.

    Fleet-UX expert review F2 follow-up (task-1232 round 1, Critical): before
    this fix ``#workbench-help-panel`` was a plain ``Vertical`` with NO CSS
    anywhere, so it inherited Textual's ``Vertical`` defaults
    (``height: 1fr``, ``overflow: hidden hidden``) -- the panel silently
    filled and then HARD-CLIPPED at the screen edge with no scrollbar, so
    any help content past the fold (Console's new "Agents" section among
    it) was simply unreachable at ordinary terminal sizes. The body now
    lives in its own ``VerticalScroll`` (bounded height + a visible
    scrollbar via CSS -- see ``css/components/_workbench.tcss``) while the
    Close button stays outside it, pinned at the bottom of the bounded
    panel (mirrors ``ConsoleScopePickerModal``'s scroll-body-plus-fixed-
    footer structure).
    """

    BINDINGS = [
        Binding("escape", "request_safe_cancel", "Close", show=False),
        # task-4023 AC#4 (RC-10): F1 toggles the help CLOSED. With the
        # panel on top, the app-level F1 delegate finds no
        # ``action_show_workbench_help`` on this screen, so a second F1
        # previously changed nothing and the panel sat open. A screen
        # binding resolves before the app binding, so this wins while the
        # panel is up -- making F1 a true open/close toggle on every
        # screen that pushes this shared panel.
        Binding("f1", "request_safe_cancel", "Close", show=False),
    ]

    SAFE_MODAL_CONTENT = "#workbench-help-panel"

    # KEEP IN SYNC with the live bundle source
    # css/components/_workbench.tcss (the "task-1232 round 1" block): this
    # DEFAULT_CSS is a structural SUBSET using only built-in Textual theme
    # variables ($primary/$surface), so the panel is correctly bounded and
    # scrollable even in a stylesheet-less test harness that never loads the
    # app's CSS bundle (mirrors AppFooterStatus.BUNDLED_CSS's own rationale
    # -- WorkbenchHelpPanel is shared infra invoked from many screens'
    # lightweight test harnesses, not just Console's). The bundle's richer
    # `$ds-*`-token rule wins by origin in production for color/border
    # polish; this copy only has to get sizing/scrolling right.
    DEFAULT_CSS = """
    WorkbenchHelpPanel {
        align: center middle;
    }

    WorkbenchHelpPanel #workbench-help-panel {
        width: 76;
        max-width: 95%;
        height: auto;
        max-height: 90%;
        border: round $primary;
        background: $surface;
        padding: 1 2;
    }

    WorkbenchHelpPanel #workbench-help-scroll {
        height: 1fr;
        min-height: 3;
        overflow-y: auto;
        overflow-x: hidden;
        scrollbar-size: 1 1;
    }

    WorkbenchHelpPanel #workbench-help-body {
        width: 100%;
        height: auto;
    }

    WorkbenchHelpPanel #workbench-help-close {
        width: auto;
        height: auto;
        margin: 1 0 0 0;
    }
    """

    def __init__(self, state: WorkbenchHelpState) -> None:
        super().__init__()
        self.state = state

    def compose(self) -> ComposeResult:
        with Vertical(id="workbench-help-panel", classes="workbench-help-panel"):
            with VerticalScroll(id="workbench-help-scroll"):
                # markup=False (TASK-23110 review): help notes are plain
                # text that can contain literal brackets -- Settings ▸
                # Agents' "[tools] gates" was being eaten as a markup tag.
                yield Static(
                    self.state.render_text(),
                    id="workbench-help-body",
                    markup=False,
                )
            yield Button("Close", id="workbench-help-close", compact=True)

    async def on_button_pressed(self, event: Button.Pressed) -> None:
        """Dismiss the panel from its close button."""
        if event.button.id == "workbench-help-close":
            event.stop()
            await self.request_safe_cancel(source="button")


def binding_shortcuts(bindings: Any, *, display_key, binding_type) -> tuple[tuple[str, str], ...]:
    """Flatten BINDINGS entries into (key, description) pairs for help display.

    Accepts both Binding objects and the legacy tuple form so any screen's
    BINDINGS can be rendered as truthful shortcut help. Keys render as
    display glyphs (TASK-32887): the Evals help leaked the raw binding
    identifiers ``left_square_bracket``/``right_square_bracket`` as copy.
    """
    pairs: list[tuple[str, str]] = []
    for entry in bindings or ():
        if isinstance(entry, binding_type):
            pairs.append((display_key(entry.key), entry.description))
        elif isinstance(entry, (tuple, list)) and entry:
            key = display_key(str(entry[0]))
            description = str(entry[2]) if len(entry) > 2 else ""
            pairs.append((key, description))
    return tuple(pairs)


def generic_screen_help_title(screen: Any, current_tab: Any = "") -> str:
    """Return a human-readable F1 help title for a screen without custom help."""
    from ..Navigation.shell_destinations import (
        get_shell_destination,
        resolve_shell_route,
    )

    explicit_title = getattr(screen, "SCREEN_HELP_TITLE", None)
    if isinstance(explicit_title, str) and explicit_title.strip():
        return explicit_title.strip()
    screen_name = type(screen).__name__
    route_hint = str(
        getattr(screen, "screen_name", "") or current_tab or ""
    ).strip()
    help_label = ""
    if route_hint:
        resolved = resolve_shell_route(route_hint)
        try:
            help_label = get_shell_destination(
                resolved.destination_id
            ).accessible_label
        except KeyError:
            help_label = ""
    if not help_label:
        help_label = screen_name.removesuffix("Screen") or screen_name
    return f"{help_label} Shortcuts"
