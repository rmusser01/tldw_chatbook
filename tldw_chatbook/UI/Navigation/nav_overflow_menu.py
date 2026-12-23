"""Overflow destination menu for the main navigation bar (NV-01, TASK-2154.21).

The nav strip's static "More: Ctrl+P" hint used to be the only overflow
affordance: at widths where the destination buttons clip, the clipped
destinations (Lab/Logs/Settings at ~140 cols, more below that) had no
reachable home. This modal is that home -- every destination listed with the
same digit-prefixed label the strip shows (so the menu doubles as shortcut
documentation), a press navigating exactly like the strip button does.
"""

from __future__ import annotations

from typing import Any

from textual import events, on
from textual.app import ComposeResult
from textual.containers import VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Button, Static

from tldw_chatbook.Constants import CONSOLE_ATTENTION_ATTR
from .main_navigation import (
    CONSOLE_ATTENTION_TOOLTIP,
    NavigateToScreen,
    navigation_destination_label,
    navigation_destination_label_text,
)
from .shell_destinations import SHELL_DESTINATION_ORDER


class NavOverflowMenu(ModalScreen[None]):
    """List every shell destination; a press posts ``NavigateToScreen``."""

    DEFAULT_CSS = """
    NavOverflowMenu {
        align: center middle;
    }

    #nav-overflow-menu {
        width: 44;
        height: auto;
        max-height: 80%;
        border: tall $primary;
        background: $surface;
        padding: 1 2;
    }

    #nav-overflow-menu-title {
        text-style: bold;
        margin-bottom: 1;
    }

    .nav-overflow-destination {
        width: 100%;
        min-width: 0;
        height: 1;
        min-height: 1;
        border: none;
        background: $surface;
        content-align: left middle;
    }

    .nav-overflow-destination:hover,
    .nav-overflow-destination:focus {
        background: $primary-darken-1;
        text-style: bold;
    }
    """

    def __init__(self, active_destination_id: str | None = None, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._active_destination_id = active_destination_id

    def compose(self) -> ComposeResult:
        console_needs_attention = bool(
            getattr(self.app, "console_needs_attention", False)
        )
        # Keep focused destinations visible when the existing height cap binds.
        with VerticalScroll(id="nav-overflow-menu", can_focus=False):
            yield Static("All destinations", id="nav-overflow-menu-title")
            for destination in SHELL_DESTINATION_ORDER:
                # Same dimmed key-prefix label the strip shows (task-32458),
                # so the menu doubles as shortcut teaching; the "(current)"
                # marker is appended in plain style.
                label = navigation_destination_label_text(
                    destination.destination_id,
                    destination.accessible_label,
                    console_needs_attention=console_needs_attention,
                )
                if destination.destination_id == self._active_destination_id:
                    label = label.append(" (current)")
                button = Button(
                    label,
                    id=f"nav-overflow-{destination.destination_id}",
                    classes="nav-overflow-destination",
                    tooltip=(
                        CONSOLE_ATTENTION_TOOLTIP
                        if destination.destination_id == "console"
                        and console_needs_attention
                        else destination.tooltip
                    ),
                    compact=True,
                )
                button._overflow_target_route = destination.primary_route
                yield button

    def on_mount(self) -> None:
        """Refresh durable attention when this transient projection opens."""
        self.sync_console_attention(
            bool(getattr(self.app, "console_needs_attention", False))
        )
        runtime = getattr(self.app, "console_runtime", None)
        recompute = getattr(runtime, "request_console_attention_refresh", None)
        if not callable(recompute):
            recompute = getattr(runtime, "recompute_console_attention", None)
        if callable(recompute):
            recompute(force_projection=True)

    def sync_console_attention(self, needs_attention: bool) -> None:
        """Project the same fixed Console glyph used by the main strip."""
        needs_attention = bool(
            needs_attention or getattr(self.app, CONSOLE_ATTENTION_ATTR, 0)
        )
        try:
            button = self.query_one("#nav-overflow-console", Button)
        except Exception:
            return
        destination = next(
            item for item in SHELL_DESTINATION_ORDER if item.destination_id == "console"
        )
        label = navigation_destination_label(
            "console",
            destination.accessible_label,
            console_needs_attention=bool(needs_attention),
        )
        if destination.destination_id == self._active_destination_id:
            label = f"{label} (current)"
        button.label = label
        button.tooltip = (
            CONSOLE_ATTENTION_TOOLTIP if needs_attention else destination.tooltip
        )
        button.set_class(bool(needs_attention), "console-needs-attention")

    @on(Button.Pressed, ".nav-overflow-destination")
    def handle_destination(self, event: Button.Pressed) -> None:
        """Navigate exactly as the strip's own button would."""
        event.stop()
        route = getattr(event.button, "_overflow_target_route", None)
        if not route:
            return
        self.post_message(NavigateToScreen(route))
        self.dismiss()

    def on_resize(self, event: events.Resize) -> None:
        """Reveal the current destination after the viewport changes."""
        if self.focused is not None:
            self.focused.scroll_visible(animate=False)

    def on_key(self, event: events.Key) -> None:
        if event.key == "escape":
            event.stop()
            self.dismiss()


__all__ = ["NavOverflowMenu"]
