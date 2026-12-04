"""A read-only Session Git diff dialog (TASK-34000.30, N-36).

Imported lazily by the Folder files workspace when View diff is pressed or a
commit review lands, so it never joins the Library route's pre-import pass
(ADR-097).

The diff is shown as plain text in a read-only ``TextArea``: no Rich markup
is parsed anywhere, and ``session_git_diff_display`` makes every
terminal-dangerous character a visible escape before it is painted.
"""

from __future__ import annotations

from collections.abc import Sequence

from textual import on
from textual.app import ComposeResult
from textual.containers import Vertical
from textual.screen import ModalScreen
from textual.widgets import Button, Static, TextArea

from tldw_chatbook.Notes.file_notes_git_diff import (
    SessionGitDiff,
    session_git_diff_display,
)
from tldw_chatbook.Widgets.modal_dismissal import SafeModalDismissMixin


def session_git_diff_text(diffs: Sequence[SessionGitDiff]) -> str:
    """Join one row's diffs under one heading per side, staged first.

    A diff cut at the display limit says so in its heading, whether or not
    the cut left the comparison's elision line in the text.
    """
    sections = []
    for diff in diffs:
        heading = "Staged changes" if diff.staged else "Unstaged changes"
        if diff.shortened:
            heading += " — shortened to the display limit"
        sections.append(f"{heading}\n{session_git_diff_display(diff)}")
    return "\n\n".join(sections)


class SessionGitDiffDialog(SafeModalDismissMixin, ModalScreen[None]):
    """Show one session group's staged and/or unstaged diff, read-only."""

    BINDINGS = [("escape", "request_safe_cancel", "Close")]
    SAFE_MODAL_CONTENT = "#file-notes-git-diff-dialog"

    # Rides the widget-defaults bundle (TASK-21115): no stylesheet source of
    # its own at first open. The wide tier (cap 170) lives with its siblings
    # in components/_agentic_terminal.tcss.
    BUNDLED_CSS = """
    SessionGitDiffDialog {
        align: center middle;
    }

    #file-notes-git-diff-dialog {
        width: 110;
        max-width: 95%;
        height: 90%;
        min-height: 12;
        max-height: 95%;
        border: round $primary;
        background: $surface;
        padding: 1 2;
    }

    #file-notes-git-diff-title {
        height: auto;
        text-style: bold;
    }

    #file-notes-git-diff-text {
        height: 1fr;
        min-height: 4;
        margin-top: 1;
    }

    #file-notes-git-diff-close {
        width: auto;
        height: 1;
        min-height: 1;
        margin-top: 1;
    }
    """

    def __init__(self, label: str, diffs: Sequence[SessionGitDiff]) -> None:
        """Hold one row's display label and its bounded diffs.

        Args:
            label: The row's display-only path copy.
            diffs: One result per side, staged first.
        """
        super().__init__(id="file-notes-git-diff-dialog-screen")
        self._label = label
        self._diffs = tuple(diffs)

    def compose(self) -> ComposeResult:
        with Vertical(id="file-notes-git-diff-dialog"):
            yield Static(
                f"Diff · {self._label}", id="file-notes-git-diff-title", markup=False
            )
            yield TextArea(
                session_git_diff_text(self._diffs),
                id="file-notes-git-diff-text",
                read_only=True,
                soft_wrap=False,
                tab_behavior="focus",
            )
            yield Button("Close", id="file-notes-git-diff-close", compact=True)

    def on_mount(self) -> None:
        """Focus the diff for immediate keyboard reading."""
        self.query_one("#file-notes-git-diff-text", TextArea).focus()

    @on(Button.Pressed, "#file-notes-git-diff-close")
    def _close(self, event: Button.Pressed) -> None:
        event.stop()
        self.dismiss_safe_once(None)
