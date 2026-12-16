"""Anchored screen-overlay popovers for composer split triggers (ADR-210 Step 1)."""

from __future__ import annotations

from typing import Any

from rich.markup import escape as escape_markup
from textual import on
from textual.app import ComposeResult
from textual.content import Content
from textual.css.query import NoMatches
from textual.events import Key
from textual.message import Message
from textual.widget import Widget
from textual.widgets import Button

from ..glyph_fallback import resolve_chrome_glyphs
from .console_control_bar import (
    AUTO_SPEAK_SWITCH_TOOLTIP,
    HANDS_FREE_STARTING_TOOLTIP,
    HANDS_FREE_SWITCH_TOOLTIP,
    STATE_OFF,
    STATE_ON,
    STATE_PAUSED,
    STATE_STARTING,
    ConsoleAutoSpeakChanged,
    ConsoleHandsFreeToggleRequested,
)


class ConsoleActionPopover(Widget):
    """Focusable screen overlay anchored above a composer split trigger."""

    can_focus = False
    POPOVER_WIDTH = 36

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.add_class("console-action-popover")
        self._anchor_widget: Widget | None = None
        self._restore_target: Widget | None = None
        self._anchor_offset_y = 0
        self._reposition_scheduled = False
        self.display = False
        self.styles.position = "absolute"
        self.styles.overlay = "screen"

    @property
    def is_open(self) -> bool:
        """Return whether this popover is currently visible."""
        return self.display

    def _item_buttons(self) -> list[Button]:
        return list(self.query(".console-action-popover-item").results(Button))

    def _focus_initial_item(self) -> None:
        if not self.display or not self.is_mounted:
            return
        enabled = [button for button in self._item_buttons() if not button.disabled]
        self.can_focus = not enabled
        if enabled:
            enabled[0].focus()
            return
        self.focus()

    def _schedule_reposition(self) -> None:
        if self._reposition_scheduled or not self.is_mounted:
            return
        self._reposition_scheduled = True
        self.call_after_refresh(self._run_scheduled_reposition)

    def _run_scheduled_reposition(self) -> None:
        self._reposition_scheduled = False
        self.reposition()

    def open_for(
        self,
        trigger: Widget | None,
        *,
        restore_target: Widget | None = None,
    ) -> None:
        """Display the popover above the composer deck, right-aligned to ``trigger``."""
        self._anchor_widget = trigger
        self._restore_target = restore_target
        self.display = True
        self.reposition()
        self._schedule_reposition()
        self.call_after_refresh(self._focus_initial_item)

    def dismiss(self, *, restore_focus: bool = True) -> bool:
        """Hide the popover and optionally return focus to the composer."""
        if not self.display:
            return False
        self.display = False
        self._reposition_scheduled = False
        target = self._restore_target
        self._anchor_widget = None
        self._restore_target = None
        if restore_focus:
            self._restore_focus(target)
        return True

    def _restore_focus(self, target: Widget | None) -> None:
        if target is None or not target.is_mounted:
            try:
                target = self.screen.query_one("#console-native-composer")
            except Exception:
                return
        try:
            self.screen.set_focus(target, scroll_visible=False)
        except Exception:
            if getattr(target, "can_focus", False):
                target.focus()

    def reposition(self) -> None:
        """Anchor bottom edge clear of `#console-native-composer` and deck strips."""
        if not self.display or self.parent is None:
            return
        try:
            composer = self.screen.query_one("#console-native-composer")
        except NoMatches:
            composer = self._anchor_widget
        if composer is None:
            return

        bottom_y = int(composer.region.y)
        for strip_id in (
            "#console-deck-tray",
            "#console-status-chips",
            "#console-staged-evidence-strip",
            "#console-dispatch-recovery",
            "#console-prompt-queue",
            "#console-attachment-block",
            "#console-workflow-line",
        ):
            try:
                strip = self.screen.query_one(strip_id)
            except NoMatches:
                continue
            if strip.display and strip.region.height > 0:
                bottom_y = min(bottom_y, int(strip.region.y))

        measured_h = int(self.region.height)
        measured_w = int(self.region.width)
        pop_h = measured_h if measured_h > 0 else (len(self._item_buttons()) + 2)
        pop_w = measured_w if measured_w > 0 else self.POPOVER_WIDTH
        trigger = self._anchor_widget or composer
        origin = self.parent.content_region
        screen_w = int(getattr(self.screen.size, "width", 0) or composer.region.right)
        target_x = min(
            max(int(trigger.region.right) - pop_w, int(origin.x)),
            max(screen_w - pop_w, int(origin.x)),
        )
        target_y = max(bottom_y - pop_h, 0)

        offset_x = max(target_x - int(origin.x), 0)
        if str(getattr(self.styles, "position", "")) == "absolute":
            offset_y = target_y - int(origin.y)
        else:
            flow_base_y = (
                int(self.region.y) - self._anchor_offset_y
                if measured_h > 0
                else int(origin.y)
            )
            offset_y = target_y - flow_base_y
            self._anchor_offset_y = offset_y
        self.styles.offset = (offset_x, offset_y)
        if measured_h <= 0 or measured_w <= 0:
            self._schedule_reposition()

    def on_resize(self) -> None:
        if self.is_open:
            self._schedule_reposition()

    def _move_item_focus(self, delta: int) -> None:
        enabled = [btn for btn in self._item_buttons() if not btn.disabled]
        if not enabled:
            return
        focused = self.app.focused if self.is_mounted else None
        if isinstance(focused, Button) and focused in enabled:
            next_index = (enabled.index(focused) + delta) % len(enabled)
        else:
            next_index = 0 if delta >= 0 else len(enabled) - 1
        enabled[next_index].focus()

    def on_key(self, event: Key) -> None:
        """Handle Escape dismissal and Up/Down/Space activation inside the popover."""
        if not self.is_open:
            return
        if event.key == "escape":
            self.dismiss(restore_focus=True)
            event.stop()
            event.prevent_default()
            return
        if event.key == "down":
            self._move_item_focus(1)
            event.stop()
            event.prevent_default()
            return
        if event.key == "up":
            self._move_item_focus(-1)
            event.stop()
            event.prevent_default()
            return
        if event.key == "space":
            focused = self.app.focused if self.is_mounted else None
            if isinstance(focused, Button) and focused in self._item_buttons():
                if not focused.disabled:
                    focused.press()
                event.stop()
                event.prevent_default()


class ConsoleStopPopover(ConsoleActionPopover):
    """Anchored action menu opened by `#console-stop-menu-trigger` (`■ Stop ▾`)."""

    POPOVER_WIDTH = 30

    class RedirectRequested(Message):
        """User chose `Redirect current turn` from `#console-stop-popover`."""

    class StopSubagentsRequested(Message):
        """User chose `Stop all sub-agents` from `#console-stop-popover`."""

    def __init__(self, **kwargs: Any) -> None:
        kwargs.setdefault("id", "console-stop-popover")
        super().__init__(**kwargs)
        self._redirect_enabled = False
        self._redirect_reason = "No active run to redirect."
        self._stop_subagents_enabled = False
        self._stop_subagents_reason = "No active sub-agents to stop."

    def compose(self) -> ComposeResult:
        redirect_btn = Button(
            "Redirect current turn",
            id="console-stop-popover-redirect",
            classes="console-action-popover-item",
            compact=True,
        )
        redirect_btn.disabled = not self._redirect_enabled
        redirect_btn.tooltip = escape_markup(self._redirect_reason)
        yield redirect_btn
        subagents_btn = Button(
            "Stop all sub-agents",
            id="console-stop-popover-stop-subagents",
            classes="console-action-popover-item",
            compact=True,
        )
        subagents_btn.disabled = not self._stop_subagents_enabled
        subagents_btn.tooltip = escape_markup(self._stop_subagents_reason)
        yield subagents_btn

    def sync_actions(
        self,
        *,
        can_redirect: bool,
        redirect_reason: str = "",
        can_stop_subagents: bool = False,
        stop_subagents_reason: str = "",
    ) -> None:
        """Update item enablement and disabled explanations."""
        self._redirect_enabled = bool(can_redirect)
        self._redirect_reason = redirect_reason or (
            "Cut off the current turn and re-run it with your draft."
            if self._redirect_enabled
            else "Type a correction in the composer to redirect this turn."
        )
        self._stop_subagents_enabled = bool(can_stop_subagents)
        self._stop_subagents_reason = stop_subagents_reason or (
            "Cancel all running sub-agents for this conversation."
            if self._stop_subagents_enabled
            else "No active sub-agents to stop."
        )
        self.can_focus = not (self._redirect_enabled or self._stop_subagents_enabled)
        try:
            redirect_btn = self.query_one("#console-stop-popover-redirect", Button)
            subagents_btn = self.query_one("#console-stop-popover-stop-subagents", Button)
        except NoMatches:
            return
        redirect_btn.disabled = not self._redirect_enabled
        redirect_btn.tooltip = escape_markup(self._redirect_reason)
        subagents_btn.disabled = not self._stop_subagents_enabled
        subagents_btn.tooltip = escape_markup(self._stop_subagents_reason)

    @on(Button.Pressed, "#console-stop-popover-redirect")
    def _handle_redirect_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        self.dismiss(restore_focus=True)
        self.post_message(self.RedirectRequested())

    @on(Button.Pressed, "#console-stop-popover-stop-subagents")
    def _handle_stop_subagents_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        self.dismiss(restore_focus=True)
        self.post_message(self.StopSubagentsRequested())


class ConsoleVoicePopover(ConsoleActionPopover):
    """Anchored voice-options menu opened by `#console-dictation-menu-trigger` (`Dictate ▾`)."""

    POPOVER_WIDTH = 44

    def __init__(self, **kwargs: Any) -> None:
        kwargs.setdefault("id", "console-voice-popover")
        super().__init__(**kwargs)
        self.auto_speak_enabled = False
        self.auto_speak_paused = False
        self.hands_free_active = False
        self.hands_free_starting = False

    def compose(self) -> ComposeResult:
        auto_btn = Button(
            self._auto_speak_label(),
            id="console-voice-popover-auto-speak",
            classes="console-action-popover-item",
            compact=True,
        )
        auto_btn.tooltip = escape_markup(self._auto_speak_tooltip())
        yield auto_btn
        hf_btn = Button(
            self._hands_free_label(),
            id="console-voice-popover-hands-free",
            classes="console-action-popover-item",
            compact=True,
        )
        hf_btn.tooltip = escape_markup(self._hands_free_tooltip())
        yield hf_btn

    def _auto_speak_label(self) -> str:
        paused = self.auto_speak_enabled and self.auto_speak_paused
        word = STATE_PAUSED if paused else STATE_ON if self.auto_speak_enabled else STATE_OFF
        return resolve_chrome_glyphs(f"Speak replies: {word}")

    def _auto_speak_tooltip(self) -> str:
        if self.auto_speak_enabled and self.auto_speak_paused:
            return "Automatic speech is paused after a failure."
        return AUTO_SPEAK_SWITCH_TOOLTIP

    def _hands_free_label(self) -> str:
        word = (
            STATE_STARTING
            if self.hands_free_starting
            else STATE_ON if self.hands_free_active else STATE_OFF
        )
        return resolve_chrome_glyphs(f"Hands-free: {word} · Ctrl+Shift+H")

    def _hands_free_tooltip(self) -> str:
        if self.hands_free_starting:
            return HANDS_FREE_STARTING_TOOLTIP
        return HANDS_FREE_SWITCH_TOOLTIP

    def sync_auto_speak(self, *, enabled: bool, paused: bool) -> None:
        """Silently mirror persisted reply-speech state."""
        self.auto_speak_enabled = enabled is True
        self.auto_speak_paused = self.auto_speak_enabled and (paused is True)
        try:
            btn = self.query_one("#console-voice-popover-auto-speak", Button)
        except NoMatches:
            return
        btn.label = self._auto_speak_label()
        btn.tooltip = escape_markup(self._auto_speak_tooltip())

    def sync_hands_free_state(self, active: bool, *, starting: bool = False) -> None:
        """Silently mirror live Hands-free loop state."""
        self.hands_free_active = active is True
        self.hands_free_starting = self.hands_free_active and (starting is True)
        try:
            btn = self.query_one("#console-voice-popover-hands-free", Button)
        except NoMatches:
            return
        btn.label = self._hands_free_label()
        btn.tooltip = escape_markup(self._hands_free_tooltip())

    def sync_voice_state(
        self,
        *,
        auto_speak_enabled: bool,
        auto_speak_paused: bool,
        hands_free_active: bool,
        hands_free_starting: bool = False,
    ) -> None:
        """Synchronize both Speak replies and Hands-free popover rows together."""
        self.sync_auto_speak(enabled=auto_speak_enabled, paused=auto_speak_paused)
        self.sync_hands_free_state(hands_free_active, starting=hands_free_starting)

    @on(Button.Pressed, "#console-voice-popover-auto-speak")
    def _handle_auto_speak_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        desired = not self.auto_speak_enabled
        self.dismiss(restore_focus=True)
        self.post_message(ConsoleAutoSpeakChanged(desired))

    @on(Button.Pressed, "#console-voice-popover-hands-free")
    def _handle_hands_free_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        desired = not self.hands_free_active
        self.dismiss(restore_focus=True)
        self.post_message(ConsoleHandsFreeToggleRequested(desired))


class ConsoleStatusOverflowPopover(ConsoleActionPopover):
    """Anchored popover opened by Slot 4 ``+N ▾`` status flags overflow."""

    POPOVER_WIDTH = 36

    class FlagSelected(Message):
        """User chose a folded Slot 4 flag from `#console-status-overflow-popover`."""

        def __init__(self, segment_name: str) -> None:
            super().__init__()
            self.segment_name = segment_name

    def __init__(self, **kwargs: Any) -> None:
        kwargs.setdefault("id", "console-status-overflow-popover")
        super().__init__(**kwargs)
        self._flags: tuple[tuple[str, str], ...] = ()

    def compose(self) -> ComposeResult:
        for name, label in self._flags:
            yield self._build_flag_button(name, label)

    @staticmethod
    def _build_flag_button(name: str, label: str) -> Button:
        return Button(
            Content(label),
            id=f"console-overflow-flag-{name}",
            classes="console-action-popover-item",
            compact=True,
        )

    def sync_flags(self, flags: Any) -> None:
        """Rebuild popover buttons when the folded Slot 4 flags change."""
        normalized = tuple(
            (str(name), str(label))
            for name, label in (flags or ())
            if str(name) and str(label)
        )
        if normalized == self._flags:
            return
        self._flags = normalized
        if not self.is_mounted:
            return
        self.refresh(recompose=True)
        if self.display:
            self._schedule_reposition()
            self.call_after_refresh(self._focus_initial_item)

    @on(Button.Pressed, ".console-action-popover-item")
    def _handle_flag_pressed(self, event: Button.Pressed) -> None:
        btn_id = str(getattr(event.button, "id", "") or "")
        prefix = "console-overflow-flag-"
        if not btn_id.startswith(prefix):
            return
        event.stop()
        segment_name = btn_id[len(prefix) :]
        self.dismiss(restore_focus=True)
        self.post_message(self.FlagSelected(segment_name))
