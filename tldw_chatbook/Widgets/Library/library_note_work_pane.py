"""Permanent Database Notes work pane for Edit, Preview, Info, and tasks."""

from __future__ import annotations

from typing import Any

from textual.app import ComposeResult
from textual.message import Message
from textual.widgets import Static

from ..recompose_capture_guard import focus_owner, give_focus
from .library_notes_canvas import LibraryNotesCanvas

#: Modes whose child canvas paints its own header. The work pane adds no
#: authority line of its own for these -- stacking one produced four headers
#: over the same sentence on Add from files (task-32063).
_CHILD_OWNED_HEADER_MODES = frozenset({"import", "lasting_add", "lasting_roots"})


class LibraryNoteWorkPane(LibraryNotesCanvas):
    """Render non-list Notes content while the concrete list stays mounted."""

    class EditorReady(Message):
        """Notify the screen that mounted editor children are safe to arm."""

    def __init__(self, **kwargs: Any) -> None:
        kwargs["authority_id"] = "library-note-work-authority"
        super().__init__(**kwargs)
        self.remove_class("library-adaptive-reader-items")

    def _authority_prefix(self) -> str:
        """Never restate the authority the mounted list pane already names.

        task-32063: both panes painted "Library notes · Library database …",
        so a wide Notes session showed the same authority sentence twice.
        """
        return ""

    def compose(self) -> ComposeResult:
        """Compose the active task or a stable no-selection work surface."""
        if self.mode == "list":
            yield Static(
                "Press Enter on a note to edit it here.",
                id="library-note-work-empty",
                classes="destination-purpose",
                markup=False,
            )
            return
        if self.mode in _CHILD_OWNED_HEADER_MODES:
            composed = super().compose()
            next(composed, None)  # drop this pane's authority line
            yield from composed
            return
        yield from super().compose()

    def _after_recompose(self) -> None:
        """Apply presentation state, then announce a mounted editor subtree."""
        super()._after_recompose()
        if (
            self.mode == "editor"
            and self.query("#library-note-title")
            and self.query("#library-note-body")
        ):
            self.post_message(self.EditorReady())

    async def recompose(self) -> None:
        """Rebuild, then focus the task shown if it replaced the control in use.

        TASK-50217: a step can end on another task of this pane. A check from
        Manage sync folders opens its review, a failed Apply ends on the folder
        list, Import once opens its page. Their syncs restore no focus, and
        Textual leaves it on a neighbour outside the pane, where the next key
        acts. A follow-up, a click or a key that has moved it since wins.
        """
        used = focus_owner(self)
        if used is None or self not in used.ancestors:
            await super().recompose()
            return
        parked = self._predicted_reset_target(used)
        await super().recompose()
        if not self.is_attached or self._pruning:
            return
        if focus_owner(self) not in (None, used, parked):
            return
        self._focus_initial_lasting_sync_control()
        controls = self.query(
            "#notes-sync-roots-back, #note-import-body, #note-import-add-source"
        )
        if not controls:
            return
        for control in self.query(f"#{used.id}") if used.id else ():
            if control.focusable:
                # The folder list has only repainted. If another sync has come
                # meanwhile, its restore runs after the next rebuild and takes any
                # other control for a move by the reader.
                give_focus(control)
                return
        # The import page always has the body, and the button in its first step.
        give_focus(controls.last())
