"""Borderless, detach-safe prose editor for the Writing harness screen."""

from __future__ import annotations

from typing import Any

from textual.binding import Binding, BindingType
from textual.message import Message
from textual.widgets import TextArea
from textual.widgets.text_area import LanguageDoesNotExist

from tldw_chatbook.Widgets.detach_safe_text_area import DetachSafeTextArea

_BLOCKED_APP_KEYS: frozenset[str] = frozenset({"f6", "f7"})


def _binding_uses_blocked_key(binding: BindingType) -> bool:
    """Return True if ``binding`` binds any key reserved by the app shell."""
    raw_key = binding.key if isinstance(binding, Binding) else binding[0]
    keys = {part.strip().lower() for part in str(raw_key).split(",") if part.strip()}
    return bool(keys & _BLOCKED_APP_KEYS)


def _build_editor_bindings() -> list[BindingType]:
    """Copy ``TextArea.BINDINGS`` without ``f6``/``f7`` and add editor-scoped ``ctrl+s``."""
    filtered: list[BindingType] = [
        binding
        for binding in TextArea.BINDINGS
        if not _binding_uses_blocked_key(binding)
    ]
    filtered.append(Binding("ctrl+s", "request_save", "Save", show=False))
    return filtered


class WritingProseEditor(DetachSafeTextArea):
    """Distractionless prose editor subclassing ``DetachSafeTextArea``.

    * Initializes Markdown syntax highlighting best-effort and falls back
      cleanly to plain text when ``tree-sitter-markdown`` is unavailable.
    * Releases ``f6`` and ``f7`` (both in ``BINDINGS`` and in the instance
      binding map merged from ``TextArea``) so app-global pane navigation and
      shell destination shortcuts always work while typing (ADR-299).
    * Guards programmatic scene loads via ``_hydrating_buffer`` so loading text
      never marks the buffer dirty or emits ``ProseEdited``.
    * Binds ``ctrl+s`` locally so explicit save flush fires only while the
      editor holds focus (ADR-299).
    """

    BINDINGS = _build_editor_bindings()

    class ProseEdited(Message):
        """Emitted when the user edits prose text inside the editor."""

        def __init__(self, text: str, word_count: int) -> None:
            super().__init__()
            self.text = text
            self.word_count = word_count

    class SaveRequested(Message):
        """Emitted when ``ctrl+s`` is pressed while the prose editor is focused."""

    def __init__(self, text: str = "", *args: Any, **kwargs: Any) -> None:
        requested_language = kwargs.pop("language", "markdown")
        kwargs.setdefault("soft_wrap", True)
        kwargs.setdefault("show_line_numbers", False)
        super().__init__(text, *args, language=None, **kwargs)
        self._hydrating_buffer: bool = False

        # Textual merges base TextArea.BINDINGS into self._bindings via MRO;
        # explicitly drop f6/f7 on this instance so they bubble to the app.
        for blocked_key in _BLOCKED_APP_KEYS:
            self._bindings.key_to_bindings.pop(blocked_key, None)

        if requested_language:
            try:
                self.language = requested_language
            except LanguageDoesNotExist:
                self.language = None

    def load_scene_text(self, text: str) -> None:
        """Load scene text programmatically without emitting ``ProseEdited``.

        Args:
            text: Replacement Markdown prose content.
        """
        self._hydrating_buffer = True
        try:
            with self.prevent(self.Changed):
                self.load_text(str(text or ""))
        finally:
            self._hydrating_buffer = False

    def has_selection(self) -> bool:
        """Return True when a non-empty text selection is active."""
        return bool(self.selection.start != self.selection.end)

    def selected_passage(self) -> str:
        """Return the currently selected text, or ``""`` if none is selected."""
        if not self.has_selection():
            return ""
        return str(self.selected_text or "")

    def cursor_character_offset(self) -> int:
        """Return the 0-based character offset of the cursor in ``self.text``."""
        try:
            return int(self.document.get_index_from_location(self.cursor_location))
        except Exception:
            row, col = self.cursor_location
            lines = self.text.splitlines(keepends=True)
            return sum(len(line) for line in lines[:row]) + col

    def clear_selection_keep_cursor(self) -> None:
        """Collapse any active text selection while keeping the cursor in place."""
        self.move_cursor(self.cursor_location)

    def action_request_save(self) -> None:
        """Emit ``SaveRequested`` for the owning Writing screen."""
        self.post_message(self.SaveRequested())

    def on_text_area_changed(self, event: TextArea.Changed) -> None:
        """Forward genuine user edits as ``ProseEdited`` with updated word count."""
        if event.text_area is not self or self._hydrating_buffer:
            return
        from tldw_chatbook.UI.Writing_Modules.writing_session_state import count_words

        current_text = self.text
        self.post_message(
            self.ProseEdited(
                text=current_text,
                word_count=count_words(current_text),
            )
        )


__all__ = ["WritingProseEditor"]
