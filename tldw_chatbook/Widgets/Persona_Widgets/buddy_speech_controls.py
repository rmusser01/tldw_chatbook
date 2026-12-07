"""Reusable speech-only controls for both Buddy conversation and workspace modals."""

from __future__ import annotations

from typing import Any

from textual import on
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.widgets import Button, Static


class BuddySpeechControls(Vertical):
    """Project an app-owned queue; unmounting this widget never stops playback."""

    BUNDLED_CSS = """
    BuddySpeechControls { height: auto; }
    BuddySpeechControls Static.buddy-speech-controls-static { height: auto; }
    BuddySpeechControls Horizontal.buddy-speech-controls-horizontal { height: auto; }
    BuddySpeechControls Button.buddy-speech-controls-button { min-width: 8; }
    """

    def __init__(self, coordinator: Any, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.coordinator = coordinator
        # TASK-35028: the status copy this widget last wrote, so the 0.5 s
        # self-poll with an unchanged queue state costs a compare instead of
        # repainting the height:auto status line.
        self._last_speech_status: str | None = None

    def compose(self) -> ComposeResult:
        yield Static(
            "",
            id="buddy-speech-status",
            markup=False,
            classes="buddy-speech-controls-static",
        )
        with Horizontal(
            id="buddy-speech-actions", classes="buddy-speech-controls-horizontal"
        ):
            yield Button(
                "Pause",
                id="buddy-speech-pause",
                compact=True,
                classes="buddy-speech-controls-button",
            )
            yield Button(
                "Skip",
                id="buddy-speech-skip",
                compact=True,
                classes="buddy-speech-controls-button",
            )
            yield Button(
                "Mute",
                id="buddy-speech-mute",
                compact=True,
                classes="buddy-speech-controls-button",
            )
            yield Button(
                "Confirm speech",
                id="buddy-speech-confirm",
                compact=True,
                tooltip="Review and confirm your TTS destination before Buddy speaks responses aloud.",
                classes="buddy-speech-controls-button",
            )

    def on_mount(self) -> None:
        self.refresh_state()
        self.set_interval(0.5, self.refresh_state)

    def refresh_state(self) -> None:
        state = self.coordinator.queue.state
        active = bool(
            self.coordinator.enabled
            or self.coordinator.needs_consent
            or state.current_title
            or state.queued
            or state.error
            or self.coordinator.notice
            or state.paused
            or state.muted
            or state.input_active
        )
        status = self.coordinator.notice or state.error
        if state.input_active:
            status = "Microphone active; speech waits"
        if not status and active:
            status = (
                "Speech muted"
                if state.muted
                else "Speech paused · Resume restarts this update"
                if state.paused
                else f"Speaking: {state.current_title}"
                if state.current_title
                else "Buddy speech enabled"
                if self.coordinator.enabled
                else "Confirm speech playback destination to enable Buddy speech."
            )
        status_widget = self.query_one("#buddy-speech-status", Static)
        status_widget.display = active
        # TASK-35028: the queue state rarely moves, so an unchanged poll
        # tick must not repaint (and re-layout) the height:auto line.
        if active and status != self._last_speech_status:
            self._last_speech_status = status
            status_widget.update(status)
        elif not active:
            self._last_speech_status = None
        self.query_one("#buddy-speech-actions").display = active
        pause = self.query_one("#buddy-speech-pause", Button)
        pause.label = "Resume" if state.paused else "Pause"
        pause.disabled = not self.coordinator.enabled or state.input_active
        if state.input_active:
            pause.tooltip = "Speech waits while the microphone is active."
        elif not self.coordinator.enabled:
            pause.tooltip = "Enable Buddy speech in Buddy Management to pause or resume."
        else:
            pause.tooltip = None
        self.query_one("#buddy-speech-mute", Button).label = (
            "Unmute" if state.muted else "Mute"
        )
        skip = self.query_one("#buddy-speech-skip", Button)
        skip.disabled = not (state.current_title or state.queued)
        skip.tooltip = (
            "Nothing is currently speaking or queued to skip."
            if skip.disabled
            else None
        )
        self.query_one(
            "#buddy-speech-confirm", Button
        ).display = self.coordinator.needs_consent

    @on(Button.Pressed)
    def _control(self, event: Button.Pressed) -> None:
        action = event.button.id
        if not action or not action.startswith("buddy-speech-"):
            return
        event.stop()
        queue = self.coordinator.queue
        if action == "buddy-speech-pause":
            (queue.resume if queue.state.paused else queue.pause)()
        elif action == "buddy-speech-skip":
            queue.skip()
        elif action == "buddy-speech-mute":
            (queue.unmute if queue.state.muted else queue.mute)()
        elif action == "buddy-speech-confirm":
            self.coordinator.request_consent()
        self.refresh_state()
