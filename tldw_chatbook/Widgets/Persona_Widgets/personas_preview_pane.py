"""Ephemeral preview-conversation pane for the Personas workbench.

The pane renders a collapsible, in-memory transcript so a character or
persona can be test-driven without persisting anything. The owning screen
seeds the greeting, runs the provider call, and appends replies; nothing
here touches a database.
"""

from __future__ import annotations

import re

from rich.text import Text
from textual import on
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.content import Content
from textual.events import Resize
from textual.widgets import Button, Input, Select, Static

from ...Utils.input_validation import validate_text_input
from ..glyph_fallback import resolve_glyph
from .personas_pane_messages import (
    PreviewConfigureProviderRequested,
    PreviewGreetingSelected,
    PreviewOpenInConsoleRequested,
    PreviewReplyRequested,
    PreviewResetRequested,
)

#: Boundary cap for one preview test message; generous for a test exchange
#: while keeping pathological pastes out of the provider request.
PREVIEW_MESSAGE_MAX_CHARS = 4000

#: Below this body width the preview action buttons wrap onto two compact rows
#: so none of them overflow parent_right at 80x24 / 100x30 (RP-07).
_PREVIEW_ACTIONS_WRAP_BELOW_COLS = 46

#: The toggle's label states the payoff (task-2234) - what you get and that
#: it costs nothing - rather than the feature name. The ▸/▾ glyph still
#: tracks expand state.
PREVIEW_TOGGLE_LABEL = "Try a test chat (nothing saved)"

#: Neutral speaker labels used before and after a character is seeded.
_DEFAULT_CHARACTER_LABEL = "Character"
_DEFAULT_USER_LABEL = "User"


class PersonasPreviewPane(Vertical):
    """Collapsible test conversation: transcript, input, and actions."""

    BUNDLED_CSS = """
    PersonasPreviewPane {
        height: auto;
        max-height: 60%;
    }

    PersonasPreviewPane #personas-preview-toggle {
        width: 100%;
        min-width: 0;
        height: 1;
        min-height: 1;
        padding: 0 1;
        border: none;
    }

    PersonasPreviewPane #personas-preview-body {
        height: auto;
    }

    PersonasPreviewPane #personas-preview-status {
        height: 1;
        min-height: 1;
    }

    PersonasPreviewPane #personas-preview-provider {
        height: auto;
        min-height: 1;
        color: $text-muted;
    }

    PersonasPreviewPane #personas-preview-transcript {
        height: auto;
        max-height: 10;
        min-height: 2;
    }

    PersonasPreviewPane #personas-preview-greeting-row {
        height: auto;
        min-height: 1;
        align: left middle;
    }

    PersonasPreviewPane .ds-toolbar {
        height: auto;
        min-height: 1;
    }

    PersonasPreviewPane #personas-preview-actions {
        layout: horizontal;
        height: auto;
        min-height: 1;
    }

    PersonasPreviewPane #personas-preview-actions.personas-preview-actions-wrapped {
        layout: vertical;
    }

    PersonasPreviewPane .personas-preview-action-group {
        width: auto;
        height: 1;
        min-height: 1;
    }

    PersonasPreviewPane .ds-toolbar Button {
        width: auto;
        min-width: 0;
        height: 1;
        min-height: 1;
        padding: 0 1;
        border: none;
        margin-right: 1;
    }
    """

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self._greeting: str = ""
        # Rendered transcript line texts ("User: ..." / "character: ...");
        # the source of truth for transcript_text().
        self._lines: list[str] = []
        # In-progress streamed reply line (begin_reply/append_reply_chunk).
        # finalize_reply commits it; discard_partial_reply removes it.
        self._partial_widget: Static | None = None
        self._partial_index: int | None = None
        self._partial_text: str = ""
        self._character_label = _DEFAULT_CHARACTER_LABEL
        self._user_label = _DEFAULT_USER_LABEL

    @staticmethod
    def _toggle_label(expanded: bool) -> str:
        """Build the expand/collapse toggle label honoring ASCII glyph mode (RP-32)."""
        glyph = resolve_glyph("▾" if expanded else "▸")
        return f"{glyph} {PREVIEW_TOGGLE_LABEL}"

    def compose(self) -> ComposeResult:
        yield Button(
            self._toggle_label(False),
            id="personas-preview-toggle",
            tooltip="Test the selected character or persona in an ephemeral conversation; nothing is saved.",
            classes="console-action-subdued",
        )
        with VerticalScroll(id="personas-preview-body"):
            # Provider/model readout: which provider will answer a test reply.
            # Kept at the top of the body so it is the first thing seen when
            # the preview expands.
            # TASK-34400: provider and model names are config text; never markup.
            yield Static("", id="personas-preview-provider", markup=False)
            yield VerticalScroll(id="personas-preview-transcript")
            # The status line is a status region adjacent to the input, kept
            # BELOW the transcript so provider/error messages never render
            # above the chronological greeting -> User -> character history.
            yield Static("", id="personas-preview-status", markup=False)
            with Horizontal(id="personas-preview-greeting-row", classes="h-auto"):
                yield Static("Greeting:", classes="personas-preview-greeting-label")
                yield Select(
                    # A single placeholder option: this Textual version's
                    # Select requires allow_blank=False constructions to have
                    # at least one option. The row stays hidden (on_mount)
                    # until set_greetings() replaces this with the real list.
                    [("Greeting", 0)],
                    id="personas-preview-greeting-select",
                    classes="form-select",
                    allow_blank=False,
                    prompt="Greeting",
                )
            yield Input(placeholder="Test message...", id="personas-preview-input")
            with Horizontal(
                id="personas-preview-actions", classes="ds-toolbar h-auto"
            ):
                with Horizontal(
                    id="personas-preview-actions-primary",
                    classes="personas-preview-action-group w-auto h-1",
                ):
                    yield Button(
                        "Test Reply",
                        id="personas-preview-test-reply",
                        classes="console-action-secondary",
                        compact=True,
                    )
                    yield Button(
                        "Reset",
                        id="personas-preview-reset",
                        classes="console-action-subdued",
                        compact=True,
                    )
                with Horizontal(
                    id="personas-preview-actions-secondary",
                    classes="personas-preview-action-group w-auto h-1",
                ):
                    yield Button(
                        "To Console",
                        id="personas-preview-open-console",
                        classes="console-action-secondary",
                        tooltip=(
                            "Copy this preview (up to 6,000 chars) into a "
                            "Console composer draft without clearing Preview."
                        ),
                        compact=True,
                    )
                    yield Button(
                        "Settings",
                        id="personas-preview-configure",
                        classes="console-action-subdued",
                        tooltip="Open Settings > Providers & Models to change which "
                        "provider answers character chats.",
                        compact=True,
                    )

    def on_mount(self) -> None:
        self.query_one("#personas-preview-body").display = False
        self.query_one("#personas-preview-greeting-row").display = False
        self._sync_action_bar_wrap()

    def on_resize(self, event: Resize) -> None:
        self._sync_action_bar_wrap()

    def _sync_action_bar_wrap(self) -> None:
        """Wrap preview actions onto two compact rows on narrow terminals (RP-07)."""
        width = self.content_size.width
        if width <= 0:
            return
        try:
            bar = self.query_one("#personas-preview-actions", Horizontal)
        except Exception:
            return
        bar.set_class(
            width < _PREVIEW_ACTIONS_WRAP_BELOW_COLS,
            "personas-preview-actions-wrapped",
        )

    # ===== Public API =====

    def expand(self) -> None:
        """Show the collapsible body."""
        self.query_one("#personas-preview-body").display = True
        self.query_one("#personas-preview-toggle", Button).label = self._toggle_label(
            True
        )
        self._sync_action_bar_wrap()

    async def seed_greeting(self, text: str) -> None:
        """Store the greeting and restart the transcript from it.

        Also clears the status line: the greeting changes when the selection
        does, and any prior run status belongs to the old selection.
        """
        self._greeting = str(text or "")
        self.set_status("")
        await self._render_seed_lines()

    def refresh_greeting_seed(self, text: str) -> None:
        """Update the greeting Reset restores without changing the transcript.

        Args:
            text: Greeting text that future Reset actions should restore. Empty
                values clear the stored greeting seed.
        """
        self._greeting = str(text or "")

    @property
    def greeting_text(self) -> str:
        """The greeting a Reset restores (transcript line 0), for state capture."""
        return self._greeting

    def set_speakers(
        self, *, character: str | None = None, user: str | None = None
    ) -> None:
        """Set the character and/or user speaker labels; empty/None keeps current.

        When the character label changes, already-rendered character lines are
        relabelled too (e.g. a rename mid-conversation), so the transcript never
        shows stale or mixed speaker prefixes.

        Args:
            character: Display name for character/greeting lines (e.g. the card name).
            user: Display name for user lines (from ``[chat_defaults].user_display_name``).
        """
        old_character = self._character_label
        if character:
            self._character_label = character
        if user:
            self._user_label = user
        if character and character != old_character:
            self._relabel_character_lines(old_character, character)

    def reset_speakers(self) -> None:
        """Reset speaker labels to their neutral defaults (no character context).

        Called when the preview leaves a character context (mode switch, deleting
        the selected character) so a later reply never renders under a stale
        previous character's name.
        """
        self._character_label = _DEFAULT_CHARACTER_LABEL
        self._user_label = _DEFAULT_USER_LABEL

    def set_greetings(self, greetings: list[str], selected_index: int = 0) -> None:
        """Populate the greeting selector; show it only when alternates exist.

        Args:
            greetings: Processed greetings, ``greetings[0]`` the primary
                ``first_message`` and the rest alternates.
            selected_index: Index to point the Select at (bounds-checked); used
                to keep a chosen alternate on a same-character reload.
        """
        row = self.query_one("#personas-preview-greeting-row")
        if len(greetings) > 1:
            select = self.query_one("#personas-preview-greeting-select", Select)
            target = selected_index if 0 <= selected_index < len(greetings) else 0
            # Populate/repoint the Select WITHOUT firing Select.Changed. set_options
            # snaps value back to 0 and the explicit assignment would each post a
            # (spurious) Changed that _handle_greeting_selected would misread as a
            # user pick and re-seed — wiping an in-progress transcript on a
            # same-character reload (task-438 review). prevent() suppresses both.
            with self.prevent(Select.Changed):
                select.set_options(
                    [
                        # TASK-34400: greetings are card text; a str prompt is markup.
                        (Content(self._greeting_option_label(i, g)), i)
                        for i, g in enumerate(greetings)
                    ]
                )
                select.value = target
            row.display = True
        else:
            row.display = False

    def _greeting_option_label(self, index: int, text: str) -> str:
        """Dropdown label: 'Greeting N (default): <~40-char preview>'."""
        preview = " ".join(str(text).split())
        if len(preview) > 40:
            preview = preview[:39] + resolve_glyph("…")
        tag = " (default)" if index == 0 else ""
        base = f"Greeting {index + 1}{tag}"
        return f"{base}: {preview}" if preview else base

    def _relabel_character_lines(self, old_label: str, new_label: str) -> None:
        """Rewrite already-rendered character-role lines to a new speaker label.

        ``_lines`` is parallel (append order) to the mounted
        ``.personas-preview-line`` widgets; character lines are identified by
        their role class so a ``User:`` line that happens to start with the name
        is never touched.
        """
        full_old, bare_old = f"{old_label}: ", f"{old_label}:"
        widgets = list(self.query(".personas-preview-line"))
        for index, widget in enumerate(widgets):
            if index >= len(self._lines) or not widget.has_class(
                "personas-preview-line-character"
            ):
                continue
            line = self._lines[index]
            if line.startswith(full_old):
                new_line = f"{new_label}: {line[len(full_old) :]}"
            elif line == bare_old:
                new_line = f"{new_label}:"
            else:
                continue
            self._lines[index] = new_line
            widget.update(self._styled_line(new_line))

    def append_user(self, text: str) -> None:
        """Append a neutral ``User: ...`` transcript line."""
        self._append_line(f"{self._user_label}: {text}", "personas-preview-line-you")

    def append_reply(self, text: str) -> None:
        """Append a complete "character: ..." transcript line in one go."""
        self._append_line(
            f"{self._character_label}: {text}", "personas-preview-line-character"
        )

    def begin_reply(self) -> None:
        """Start a streamed "character: ..." line, grown by append_reply_chunk.

        Only one streamed line can be in progress; beginning a new one while
        another is open simply re-targets the partial tracking (the owner is
        expected to finalize or discard first).
        """
        self._partial_text = ""
        line = f"{self._character_label}:"
        widget = Static(
            self._styled_line(line),
            classes="personas-preview-line personas-preview-line-character",
            # markup=False: content is a pre-styled Text; Static must not
            # re-parse it as Rich markup.
            markup=False,
        )
        self._partial_widget = widget
        self._partial_index = len(self._lines)
        self._lines.append(line)
        self.query_one("#personas-preview-transcript", VerticalScroll).mount(widget)

    def append_reply_chunk(self, text: str) -> None:
        """Grow the in-progress streamed reply line in place."""
        if self._partial_widget is None:
            self.begin_reply()
        self._partial_text += str(text)
        line = f"{self._character_label}: {self._partial_text}"
        if self._partial_index is not None and self._partial_index < len(self._lines):
            self._lines[self._partial_index] = line
        self._partial_widget.update(self._styled_line(line))

    def finalize_reply(self) -> None:
        """Commit the streamed line: it is now a permanent transcript entry."""
        self._partial_widget = None
        self._partial_index = None
        self._partial_text = ""

    async def discard_partial_reply(self) -> None:
        """Remove an in-progress streamed line (stale/error); no-op otherwise."""
        widget, index = self._partial_widget, self._partial_index
        self.finalize_reply()
        if widget is None:
            return
        if index is not None and index < len(self._lines):
            del self._lines[index]
        try:
            await widget.remove()
        except Exception:
            # Tolerate a widget already removed by a transcript reseed.
            pass

    async def reset(self) -> None:
        """Drop the conversation back to the seeded greeting; clear status."""
        self.set_status("")
        await self._render_seed_lines()

    def set_status(self, text: str) -> None:
        """Update the readable status line."""
        self.query_one("#personas-preview-status", Static).update(str(text or ""))

    def set_provider_readout(self, text: str) -> None:
        """Update the provider/model readout line above the transcript.

        Args:
            text: Provider/model status text to display.
        """
        self.query_one("#personas-preview-provider", Static).update(str(text or ""))

    def transcript_text(self) -> str:
        """The visible transcript as plain text, one line per message."""
        return "\n".join(self._lines)

    # ===== Internals =====

    # RP-25: match single-asterisk *action* spans without mangling **bold** Markdown.
    _ACTION_SPAN = re.compile(r"(?<!\*)\*(?!\*)([^*\n]+?)(?<!\*)\*(?!\*)")

    def _styled_line(self, line: str) -> Text:
        """Render a transcript line literally, italicizing *action* spans.

        Built from plain segments, never parsed as markup (TASK-34400): names
        and replies are untrusted, and escaping for Rich's parser misses a
        backslash before ``[`` (``a\\[/]`` re-opened a live closing tag).

        Args:
            line: Plain transcript line (``"label: text"``).

        Returns:
            A Rich ``Text`` whose plain string equals the line with matched
            ``*...*`` asterisks removed, and with italic spans over those runs.
        """
        text = Text()
        start = 0
        for match in self._ACTION_SPAN.finditer(line):
            text.append(line[start : match.start()])
            text.append(match.group(1), style="italic")
            start = match.end()
        text.append(line[start:])
        return text

    async def _render_seed_lines(self) -> None:
        """Replace the transcript with the greeting line (or nothing)."""
        # remove_children below also removes any in-progress streamed line, so
        # the partial tracking must be dropped with it (a later discard must
        # not delete a line from the freshly seeded transcript).
        self.finalize_reply()
        self._lines = []
        container = self.query_one("#personas-preview-transcript", VerticalScroll)
        await container.remove_children()
        widgets: list[Static] = []
        if self._greeting:
            line = f"{self._character_label}: {self._greeting}"
            self._lines.append(line)
            widgets.append(
                # markup=False: content is a pre-styled Text; Static must not
                # re-parse it as Rich markup.
                Static(
                    self._styled_line(line),
                    classes="personas-preview-line personas-preview-line-character",
                    markup=False,
                )
            )
        if widgets:
            await container.mount_all(widgets)

    def _append_line(self, line: str, role_class: str) -> None:
        self._lines.append(line)
        # markup=False: content is a pre-styled Text; Static must not re-parse
        # it as Rich markup.
        self.query_one("#personas-preview-transcript", VerticalScroll).mount(
            Static(
                self._styled_line(line),
                classes=f"personas-preview-line {role_class}",
                markup=False,
            )
        )

    # ===== Events =====

    @on(Button.Pressed, "#personas-preview-toggle")
    def _handle_toggle(self, event: Button.Pressed) -> None:
        event.stop()
        body = self.query_one("#personas-preview-body")
        body.display = not body.display
        # The toggle doubles as the section header, so it carries the
        # expand/collapse state (F-039, RP-32).
        self.query_one("#personas-preview-toggle", Button).label = self._toggle_label(
            body.display
        )
        if body.display:
            self._sync_action_bar_wrap()

    def _submit_preview_message(self) -> None:
        """Shared Test Reply path: validate, clear, append, request a reply.

        Rejections keep the draft in the input (so it stays editable) and
        surface a readable status instead of posting the message.
        """
        field = self.query_one("#personas-preview-input", Input)
        text = field.value.strip()
        if not text:
            return
        if len(text) > PREVIEW_MESSAGE_MAX_CHARS:
            self.set_status(
                f"Message too long (max {PREVIEW_MESSAGE_MAX_CHARS} characters)."
            )
            return
        if not validate_text_input(
            text, max_length=PREVIEW_MESSAGE_MAX_CHARS, allow_html=False
        ):
            self.set_status("Message contains content that cannot be sent.")
            return
        field.value = ""
        self.set_status("")
        self.append_user(text)
        self.post_message(PreviewReplyRequested(text))

    @on(Button.Pressed, "#personas-preview-test-reply")
    def _handle_test_reply(self, event: Button.Pressed) -> None:
        event.stop()
        self._submit_preview_message()

    @on(Input.Submitted, "#personas-preview-input")
    def _handle_input_submitted(self, event: Input.Submitted) -> None:
        """Enter in the input submits exactly like the Test Reply button."""
        event.stop()
        self._submit_preview_message()

    @on(Button.Pressed, "#personas-preview-reset")
    async def _handle_reset(self, event: Button.Pressed) -> None:
        event.stop()
        await self.reset()
        self.post_message(PreviewResetRequested())

    @on(Button.Pressed, "#personas-preview-open-console")
    def _handle_open_console(self, event: Button.Pressed) -> None:
        event.stop()
        self.post_message(PreviewOpenInConsoleRequested())

    @on(Button.Pressed, "#personas-preview-configure")
    def _handle_configure(self, event: Button.Pressed) -> None:
        event.stop()
        self.post_message(PreviewConfigureProviderRequested())

    @on(Select.Changed, "#personas-preview-greeting-select")
    def _handle_greeting_selected(self, event: Select.Changed) -> None:
        event.stop()
        if isinstance(event.value, int):
            self.post_message(PreviewGreetingSelected(event.value))


__all__ = ["PersonasPreviewPane"]
