"""Minimal streaming editorial assistant sidepanel for the Writing harness."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from rich.text import Text
from textual import on
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.css.query import NoMatches
from textual.message import Message
from textual.widgets import Button, Input, Static

from tldw_chatbook.UI.Writing_Modules.writing_assistant_controller import (
    WritingChatTurn,
)


class WritingAgentPanel(Vertical):
    """Slim streaming assistant sidepanel for the Writing Workbench mode.

    Displays the configured provider label, an optional inline unavailability
    notice, a scrollable ephemeral transcript for the active scene, keyboard-
    accessible reply actions (Copy reply, Clear, Open in Console), and a
    single-line composer input. Pressing ``Esc`` anywhere in the panel emits
    ``ReturnToEditorRequested``.
    """

    can_focus = True

    BINDINGS = [
        Binding("escape", "return_to_editor", "Back to editor", show=False),
    ]

    DEFAULT_CSS = """
    WritingAgentPanel {
        height: 1fr;
    }

    WritingAgentPanel #writing-agent-provider {
        height: auto;
        text-style: bold;
    }

    WritingAgentPanel #writing-agent-notice {
        height: auto;
        color: $warning;
        display: none;
    }

    WritingAgentPanel #writing-agent-transcript {
        height: 1fr;
        min-height: 1;
    }

    WritingAgentPanel #writing-agent-transcript-body {
        height: auto;
        width: 100%;
    }

    WritingAgentPanel #writing-agent-actions {
        height: auto;
        width: 100%;
    }

    WritingAgentPanel .writing-agent-actions-row {
        height: auto;
        width: 100%;
    }

    WritingAgentPanel #writing-agent-actions Button {
        width: auto;
        min-width: 5;
        height: 1;
        min-height: 1;
        border: none;
        padding: 0 1;
        margin-right: 1;
    }

    WritingAgentPanel #writing-agent-composer {
        width: 100%;
        height: 3;
    }
    """

    class PromptSubmitted(Message):
        """Emitted when the user submits a non-empty prompt from the composer."""

        def __init__(self, prompt: str) -> None:
            super().__init__()
            self.prompt = prompt

    class ClearRequested(Message):
        """Emitted when the user requests clearing the current scene's thread."""

    class CopyLastReplyRequested(Message):
        """Emitted when the user requests copying the latest assistant reply."""

        def __init__(self, text: str) -> None:
            super().__init__()
            self.text = text

    class OpenInConsoleRequested(Message):
        """Emitted when the user requests handing the scene and thread to Console."""

    class ReturnToEditorRequested(Message):
        """Emitted when ``Esc`` is pressed to return focus to the prose editor."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._provider_label: str = "Writing Assistant"
        self._block_reason: str | None = None
        self._turns: list[WritingChatTurn] = []
        self._streaming: bool = False
        self._stream_chunks: list[str] = []
        self._stream_error: str | None = None
        self._last_assistant_reply: str = ""

    def compose(self) -> ComposeResult:
        yield Static(
            self._provider_label,
            id="writing-agent-provider",
            classes="writing-agent-provider",
            markup=False,
        )
        yield Static(
            "",
            id="writing-agent-notice",
            classes="writing-agent-notice",
            markup=False,
        )
        with VerticalScroll(
            id="writing-agent-transcript",
            classes="writing-agent-transcript",
            can_focus=True,
        ):
            yield Static(
                "",
                id="writing-agent-transcript-body",
                classes="writing-agent-transcript-body",
                markup=False,
            )
        with Vertical(
            id="writing-agent-actions",
            classes="writing-agent-actions",
        ):
            with Horizontal(
                id="writing-agent-actions-primary",
                classes="writing-agent-actions-row",
            ):
                yield Button(
                    "Copy reply",
                    id="writing-agent-copy",
                    classes="writing-agent-action-btn",
                    disabled=True,
                )
                yield Button(
                    "Clear",
                    id="writing-agent-clear",
                    classes="writing-agent-action-btn",
                )
            with Horizontal(
                id="writing-agent-actions-secondary",
                classes="writing-agent-actions-row",
            ):
                yield Button(
                    "Open in Console",
                    id="writing-agent-handoff",
                    classes="writing-agent-action-btn",
                )
        yield Input(
            placeholder="Ask about this scene…",
            id="writing-agent-composer",
            classes="writing-agent-composer",
        )

    def on_mount(self) -> None:
        self._sync_provider_widgets()
        self._sync_copy_button()
        self._render_transcript()

    def focus_composer(self) -> None:
        """Focus the prompt composer input (or the panel when composer is blocked)."""
        if not self.is_mounted:
            return
        try:
            composer = self.query_one("#writing-agent-composer", Input)
        except NoMatches:
            self.focus()
            return
        if composer.disabled:
            self.focus()
        else:
            composer.focus()

    def set_provider_status(self, label: str, block_reason: str | None) -> None:
        """Update the provider header and optional unavailability notice.

        Args:
            label: Human-readable provider/model display label.
            block_reason: Inline notice explaining why sending is unavailable,
                or ``None`` when ready.
        """
        clean_label = str(label or "").strip() or "Writing Assistant"
        clean_reason = str(block_reason).strip() if block_reason else None
        self._provider_label = clean_label
        self._block_reason = clean_reason or None
        self._sync_provider_widgets()

    def render_thread(self, turns: Sequence[WritingChatTurn]) -> None:
        """Replace the displayed transcript with ``turns`` and reset stream state.

        Args:
            turns: Ordered conversation turns for the active scene.
        """
        self._turns = list(turns)
        self._streaming = False
        self._stream_chunks.clear()
        self._stream_error = None
        self._last_assistant_reply = self._find_last_assistant_reply(self._turns)
        self._sync_copy_button()
        self._render_transcript()

    def begin_assistant_stream(self) -> None:
        """Enter streaming state for a new assistant reply."""
        self._streaming = True
        self._stream_chunks = []
        self._stream_error = None
        self._render_transcript()

    def append_stream_chunk(self, chunk: str) -> None:
        """Append a streamed text chunk to the active assistant reply."""
        if not self._streaming:
            self._streaming = True
            self._stream_error = None
        if chunk:
            self._stream_chunks.append(str(chunk))
            self._render_transcript()

    def finish_assistant_stream(self, error: str | None = None) -> None:
        """Finalize the active assistant stream with optional error feedback.

        Args:
            error: Readable error message if streaming failed; keeps the
                previous completed reply intact for copying.
        """
        streamed = "".join(self._stream_chunks)
        self._streaming = False
        self._stream_chunks = []
        if error:
            self._stream_error = str(error).strip() or "Assistant request failed."
        else:
            self._stream_error = None
            if streamed:
                self._turns.append(WritingChatTurn(role="assistant", content=streamed))
                self._last_assistant_reply = streamed
        self._sync_copy_button()
        self._render_transcript()

    def last_assistant_reply(self) -> str:
        """Return the latest completed assistant reply text, or ``""``."""
        return self._last_assistant_reply

    def action_return_to_editor(self) -> None:
        """Emit ``ReturnToEditorRequested`` when ``Esc`` is pressed."""
        self.post_message(self.ReturnToEditorRequested())

    @on(Input.Submitted, "#writing-agent-composer")
    def _handle_composer_submitted(self, event: Input.Submitted) -> None:
        event.stop()
        if self._block_reason is not None:
            return
        prompt = event.value.strip()
        if not prompt:
            return
        event.input.value = ""
        self._stream_error = None
        self._turns.append(WritingChatTurn(role="user", content=prompt))
        self._render_transcript()
        self.post_message(self.PromptSubmitted(prompt))

    @on(Button.Pressed, "#writing-agent-copy")
    def _handle_copy_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        if self._last_assistant_reply:
            self.post_message(self.CopyLastReplyRequested(self._last_assistant_reply))

    @on(Button.Pressed, "#writing-agent-clear")
    def _handle_clear_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        self.post_message(self.ClearRequested())

    @on(Button.Pressed, "#writing-agent-handoff")
    def _handle_handoff_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        self.post_message(self.OpenInConsoleRequested())

    @staticmethod
    def _find_last_assistant_reply(turns: Sequence[WritingChatTurn]) -> str:
        for turn in reversed(turns):
            if turn.role == "assistant" and turn.content:
                return turn.content
        return ""

    def _sync_provider_widgets(self) -> None:
        if not self.is_mounted:
            return
        try:
            self.query_one("#writing-agent-provider", Static).update(
                Text(self._provider_label)
            )
        except NoMatches:
            pass
        try:
            notice = self.query_one("#writing-agent-notice", Static)
            if self._block_reason:
                notice.update(Text(self._block_reason))
                notice.display = True
            else:
                notice.update(Text(""))
                notice.display = False
        except NoMatches:
            pass
        try:
            composer = self.query_one("#writing-agent-composer", Input)
            composer.disabled = self._block_reason is not None
        except NoMatches:
            pass

    def _sync_copy_button(self) -> None:
        if not self.is_mounted:
            return
        try:
            copy_btn = self.query_one("#writing-agent-copy", Button)
            copy_btn.disabled = not bool(self._last_assistant_reply)
        except NoMatches:
            pass

    def _render_transcript(self) -> None:
        if not self.is_mounted:
            return
        doc = Text()
        if not self._turns and not self._streaming and not self._stream_error:
            doc.append(
                "Ask for feedback, tighten a selected passage, or hand off to Console.",
                style="dim",
            )
        else:
            for idx, turn in enumerate(self._turns):
                if idx:
                    doc.append("\n\n")
                speaker = "You" if turn.role == "user" else "Assistant"
                doc.append(f"{speaker}\n", style="bold")
                doc.append(turn.content)

            if self._streaming:
                if len(doc):
                    doc.append("\n\n")
                doc.append("Assistant\n", style="bold")
                live_text = "".join(self._stream_chunks)
                if live_text:
                    doc.append(live_text)
                else:
                    doc.append("…", style="dim")

            if self._stream_error:
                if len(doc):
                    doc.append("\n\n")
                doc.append("Error: ", style="bold")
                doc.append(self._stream_error)

        try:
            body = self.query_one("#writing-agent-transcript-body", Static)
            body.update(doc)
        except NoMatches:
            return
        try:
            scroller = self.query_one("#writing-agent-transcript", VerticalScroll)
            scroller.scroll_end(animate=False)
        except NoMatches:
            pass


__all__ = ["WritingAgentPanel"]
