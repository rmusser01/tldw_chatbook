"""Console's rail handle: the shared base plus Console's own vocabulary."""

from __future__ import annotations

from typing import Any

from textual import events
from textual.app import ComposeResult
from textual.css.query import NoMatches
from textual.message_pump import active_message_pump
from textual.widgets import Button, Static

from tldw_chatbook.Chat.console_glyphs import (
    GLYPH_COLLAPSE_LEFT,
    GLYPH_COLLAPSE_RIGHT,
    GLYPH_COLLAPSED,
)
from tldw_chatbook.Chat.console_rail_state import (
    CONSOLE_RAIL_CONTEXT_LABEL,
    CONSOLE_RAIL_INSPECTOR_LABEL,
)
from tldw_chatbook.Widgets.destination_rail import DestinationRailHandle
from tldw_chatbook.Widgets.glyph_fallback import resolve_glyph


class ConsoleRailHandle(DestinationRailHandle):
    """Rail handle carrying Console's tooltips and compact vocabulary."""

    can_focus = True
    VERTICAL_WIDTH = 3
    VERTICAL_CONTENT_WIDTH = 1

    def __init__(
        self,
        *,
        label: str,
        badge: str = "",
        button_id: str,
        badge_id: str,
        side: str,
        vertical: bool = False,
        **kwargs: Any,
    ) -> None:
        """Create a Console rail handle.

        Args:
            label: Rail name shown on the handle button.
            badge: Optional secondary line under the button.
            button_id: DOM id for the open button.
            badge_id: DOM id for the badge static.
            side: ``"left"`` for Context or ``"right"`` for Inspector.
            vertical: Whether to stack the compact handle text top-to-bottom.
            kwargs: Forwarded to ``DestinationRailHandle``.
        """
        super().__init__(
            label=label,
            badge=badge,
            button_id=button_id,
            badge_id=badge_id,
            side=side,
            open_tooltip=(
                "Open Context rail" if side == "left" else "Open Inspector rail"
            ),
            **kwargs,
        )
        self.vertical = vertical
        if side == "right":
            self.add_class("console-inspector-rail-handle")
        if self.vertical:
            self.add_class("console-rail-handle-vertical")

            self.remove_class(*(name for name in self.classes if name.startswith("w-")))
            self.set_styles(width=None)
            self.add_class("w-3")
            self.styles.min_width = self.VERTICAL_WIDTH
            self.styles.max_width = self.VERTICAL_WIDTH

    def compose(self) -> ComposeResult:
        """Render the Inspector fill or opt-in vertical child geometry.

        Returns:
            Child widgets with Console-specific handle geometry.
        """
        for child in super().compose():
            if self.vertical and isinstance(child, Button):
                child.add_class("console-rail-handle-button-vertical")
                child.remove_class(*(name for name in child.classes if name.startswith("w-")))
                child.set_styles(width=None)
                child.add_class("w-1")
                child.remove_class(*(name for name in child.classes if name.startswith("h-")))
                child.set_styles(height=None)
                child.add_class("h-fill")
                child.styles.max_width = self.VERTICAL_CONTENT_WIDTH
                child.styles.clear_rule("min_height")
                child.styles.clear_rule("max_height")
                child.styles.line_pad = 0
            elif self.vertical and isinstance(child, Static):
                child.add_class("console-rail-handle-badge-vertical")
                child.remove_class(*(name for name in child.classes if name.startswith("w-")))
                child.set_styles(width=None)
                child.add_class("w-1")
                child.styles.min_width = 0
                child.styles.max_width = self.VERTICAL_CONTENT_WIDTH
            elif self.side == "right" and isinstance(child, Button):
                child.remove_class(*(name for name in child.classes if name.startswith("w-")))
                child.set_styles(width=None)
                child.add_class("w-full")
                child.remove_class(*(name for name in child.classes if name.startswith("h-")))
                child.set_styles(height=None)
                child.add_class("h-fill")
                child.styles.max_width = "100%"
                child.styles.min_height = 0
                child.styles.max_height = "100%"
                child.styles.line_pad = 0
            yield child

    def _activate_open_button(self) -> bool:
        """Press the inner open button so ``Button.Pressed`` bubbles cleanly.

        Mirrors ``DestinationRailSectionHeader._on_click``: resetting
        ``active_message_pump`` to the inner button ensures ``Message._sender``
        is the button rather than this container, so ``MessagePump`` does not
        stop propagation at the handle before the screen's handler sees it.
        """
        try:
            button = self.query_one(f"#{self.button_id}", Button)
        except NoMatches:
            return False
        if button.disabled:
            return False
        token = active_message_pump.set(button)
        try:
            button.press()
        finally:
            active_message_pump.reset(token)
        return True

    def _on_click(self, event: events.Click) -> None:
        """Route clicks anywhere on the collapsed handle to its open button.

        ``Button._on_click`` stops direct clicks on the button itself, so only
        clicks hitting the handle's frame, side columns, badge, or remaining
        container space reach here.
        """
        if self._activate_open_button():
            event.stop()

    async def _on_key(self, event: events.Key) -> None:
        """Activate the reopen button when the focused handle receives Enter/Space."""
        if self.has_focus and event.key in {"enter", "space"}:
            if self._activate_open_button():
                event.stop()
                event.prevent_default()
                return
        await super()._on_key(event)

    def _display_label(self) -> str:
        """Return compact visible text while preserving full tooltips.

        TASK-31665 AC#4: the compact forms used to spell their arrows in
        ASCII (``Context->`` / ``<-Inspect``) while the OPEN rails' own
        collapse controls used the glyph vocabulary (``Context ◂`` in
        `left_rail.py`, ``▸ Inspect`` in `right_rail.py`) -- so the same
        rail spoke two arrow languages depending on whether it was open.
        Both now use `console_glyphs`' arrows, resolved through
        ``resolve_glyph`` so ASCII-glyph mode still gets ``>``/``<``. The
        arrow points the way ACTIVATING the control moves the rail, which
        is why a collapsed rail's arrow is the mirror of its open one, not
        a copy. Widths are unchanged (9 cells either way), so the collapsed
        handle's fixed geometry is untouched.
        """
        if self.vertical:
            return self._stack_vertical_label(self.label)
        if self.side == "left":
            if self.label != CONSOLE_RAIL_CONTEXT_LABEL:
                return self.label
            return f"Context {resolve_glyph(GLYPH_COLLAPSE_RIGHT)}"
        if self.label != CONSOLE_RAIL_INSPECTOR_LABEL:
            return self.label
        return f"{resolve_glyph(GLYPH_COLLAPSE_LEFT)} Inspect"

    def _display_badge(self) -> str:
        """Return badge copy that fits the collapsed inspector affordance."""
        display_badge = self.badge
        if self.side == "right":
            if self.badge == "1 approval":
                display_badge = "1 appr"
            elif self.badge.endswith(" approvals"):
                count = self.badge.split(maxsplit=1)[0]
                display_badge = f"{count} appr"
            elif self.badge == "1 agent":
                display_badge = "1 agt"
            elif self.badge.endswith(" agents"):
                count = self.badge.split(maxsplit=1)[0]
                display_badge = f"{count} agt"
            elif self.badge == "artifact":
                display_badge = "art"
        if self.vertical:
            return self._stack_vertical_text(display_badge)
        return display_badge

    @staticmethod
    def _stack_vertical_label(label: str) -> str:
        """Normalize known rail labels before rendering them one cell per row."""
        normalized_label = " ".join(label.split())
        if normalized_label == " ".join(CONSOLE_RAIL_CONTEXT_LABEL.split()):
            normalized_label = normalized_label.removesuffix(GLYPH_COLLAPSED).rstrip()
        elif normalized_label == " ".join(CONSOLE_RAIL_INSPECTOR_LABEL.split()):
            normalized_label = normalized_label.removeprefix(
                GLYPH_COLLAPSE_LEFT
            ).lstrip()
        return ConsoleRailHandle._stack_vertical_text(normalized_label)

    @staticmethod
    def _stack_vertical_text(text: str) -> str:
        """Normalize whitespace and render each remaining character on its own row."""
        return "\n".join(" ".join(text.split()))
