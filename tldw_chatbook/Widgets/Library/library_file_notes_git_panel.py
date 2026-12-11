"""Presentation-only Session Git controls for the File Notes navigator."""

from __future__ import annotations

import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass, replace
from functools import partial
from typing import Literal

from rich.cells import cell_len, split_graphemes
from tldw_chatbook.Utils.input_validation import escape_markup
from textual import on
from textual.app import ComposeResult
from textual.await_complete import AwaitComplete
from textual.binding import Binding
from textual.containers import Container, Grid, Horizontal, Vertical, VerticalScroll
from textual.css.query import NoMatches
from textual.events import DescendantFocus, Resize
from textual.message import Message
from textual.screen import ModalScreen
from textual.widget import Widget
from textual.widgets import (
    Button,
    Collapsible,
    Input,
    Label,
    ListItem,
    ListView,
    Static,
    TextArea,
)

from tldw_chatbook.Library.library_shell_state import (
    LIBRARY_DISABLED_ACTION_MARKER,
    back_cue_label,
    library_disabled_action_label,
)
from tldw_chatbook.Notes.file_notes_git_commit import (
    session_note_count as _session_note_count,
    CommitIncludedNote,
    CommitOutcome,
    CommitRecoveryProjection,
    CommitReviewChangeType,
    CommitReviewProjection,
)
from tldw_chatbook.Notes.file_notes_git_push import (
    PushAuthorizationProjection,
    PushCandidateProjection,
    PushDestinationProjection,
    PushReviewProjection,
)
from tldw_chatbook.Notes.file_notes_session_owner import (
    FileSystemIdentity,
    HeadIdentity,
    PushCandidateAvailability,
    RepositoryIdentity,
    SessionGitRow,
    SessionGitStatus,
)
from tldw_chatbook.Utils.Utils import fold_path_lines
from tldw_chatbook.Widgets.confirmation_dialog import ConfirmationDialog
from tldw_chatbook.Widgets.modal_dismissal import SafeModalDismissMixin

_CHANGE_VERBS = {
    "created": "CREATED",
    "modified": "EDITED",
    "moved": "MOVED",
    "deleted": "DELETED",
    "restored": "RESTORED",
}

CommitPanelPhase = Literal[
    "list",
    "form",
    "checking",
    "review",
    "confirming",
    "executing",
    "result",
]

PushPanelPhase = Literal[
    "list",
    "checking_candidate",
    "checking_remote",
    "review",
    "pushing",
    "checking_uncertain",
    "result",
]
PushProgressPhase = Literal[
    "checking_candidate",
    "checking_remote",
    "checking_uncertain",
    "pushing",
]
PushResultAction = Literal[
    "back_to_session",
    "review_again",
    "check_remote_again",
]
PushOperationAction = Literal[
    "endpoint_details",
    "back_from_review",
    "push_reviewed_commit",
    "cancel_check",
    "back_to_files",
    "back_to_session",
    "review_again",
    "check_remote_again",
]
_PUSH_RESULT_ACTION_BUTTON: dict[PushResultAction, str] = {
    "back_to_session": "file-notes-git-push-back-session",
    "review_again": "file-notes-git-push-review-again",
    "check_remote_again": "file-notes-git-push-check-remote",
}
_PUSH_PROGRESS: dict[PushProgressPhase, tuple[str, str, str]] = {
    "checking_candidate": (
        "Checking push candidate…",
        "",
        "#file-notes-git-push-cancel",
    ),
    "checking_remote": (
        "Checking remote before push…",
        "",
        "#file-notes-git-push-cancel",
    ),
    "checking_uncertain": (
        "Checking uncertain outcome…",
        "This check does not push.",
        "#file-notes-git-push-back-to-files",
    ),
    "pushing": (
        "Pushing 1 reviewed commit…",
        "Cancellation is unavailable after the network push starts.",
        "#file-notes-git-push-back-to-files",
    ),
}


@dataclass(frozen=True, slots=True)
class CommitDraftProjection:
    """Binding-scoped, presentation-only commit draft."""

    binding_key: object
    branch: str
    staged_note_count: int
    subject: str = ""
    body: str = ""
    form_error: str | None = None
    subject_error: str | None = None
    body_error: str | None = None

    def __post_init__(self) -> None:
        if self.staged_note_count < 0:
            raise ValueError("staged_note_count must be non-negative")


@dataclass(frozen=True, slots=True)
class CommitReviewNoteProjection:
    """One sanitized included-note row for literal rendering."""

    note: CommitIncludedNote

    @property
    def group_id(self) -> int:
        """Return the exact reviewed session-group identity."""
        return self.note.group_id

    @property
    def change_type(self) -> CommitReviewChangeType:
        """Return the immutable Git-semantic review label."""
        return self.note.change_type

    @property
    def display_path(self) -> str:
        """Return the exact service-sanitized display text."""
        return self.note.display_text


@dataclass(frozen=True, slots=True)
class CommitPanelReviewProjection:
    """Sanitized review facts paired with explicit note change types."""

    review: CommitReviewProjection
    repository: RepositoryIdentity
    included_notes: tuple[CommitReviewNoteProjection, ...]

    def __post_init__(self) -> None:
        included_notes = tuple(self.included_notes)
        if (
            type(self.repository) is not RepositoryIdentity
            or tuple(item.note for item in included_notes) != self.review.included_notes
        ):
            raise ValueError("included note projections must exactly match the review")
        object.__setattr__(self, "included_notes", included_notes)

    @property
    def change_counts(self) -> tuple[tuple[str, int], ...]:
        """Return non-zero change counts in the stable review order."""
        counts = {
            change_type: sum(
                note.change_type == change_type for note in self.included_notes
            )
            for change_type in ("New", "Modified", "Deleted", "Moved")
        }
        return tuple((label, count) for label, count in counts.items() if count)


@dataclass(frozen=True, slots=True)
class CommitExecutionProjection:
    """Sanitized progress facts for one started commit."""

    staged_note_count: int

    def __post_init__(self) -> None:
        if self.staged_note_count < 0:
            raise ValueError("staged_note_count must be non-negative")


@dataclass(frozen=True, slots=True)
class CommitResultProjection:
    """Sanitized terminal or recoverable commit presentation."""

    outcome: CommitOutcome
    recovery: CommitRecoveryProjection | None = None


@dataclass(frozen=True, slots=True)
class PushPanelReviewProjection:
    """Immutable review paired with the exact owner provenance projection."""

    review: PushReviewProjection
    availability: PushCandidateAvailability
    repository: RepositoryIdentity

    def __post_init__(self) -> None:
        if (
            type(self.repository) is not RepositoryIdentity
            or self.review.candidate != self.availability.candidate
            or len(self.review.candidate.included_notes)
            != len(self.availability.change_types)
        ):
            raise ValueError("push review provenance must exactly match its candidate")


@dataclass(frozen=True, slots=True)
class PushPanelResultProjection:
    """Complete selectable outcome copy plus one explicit safe next action."""

    title: str
    message: str
    action: PushResultAction
    action_enabled: bool = True
    disabled_reason: str | None = None

    def __post_init__(self) -> None:
        if (
            not self.title
            or not self.message
            or (self.action_enabled and self.disabled_reason is not None)
            or (not self.action_enabled and not self.disabled_reason)
        ):
            raise ValueError("push result action state is incomplete")


def _repository_path_for_display(path: str, *, markup: bool = False) -> str:
    """Make path controls visible and optionally escape Rich markup."""
    parts: list[str] = []
    replacements = {"\n": r"\n", "\r": r"\r", "\t": r"\t"}
    for character in path:
        if character in replacements:
            parts.append(replacements[character])
            continue
        codepoint = ord(character)
        if 0xDC80 <= codepoint <= 0xDCFF:
            parts.append(f"\\x{codepoint - 0xDC00:02x}")
        elif unicodedata.category(character) in {"Cc", "Cf", "Cs"}:
            parts.append(
                f"\\x{codepoint:02x}"
                if codepoint <= 0xFF
                else (
                    f"\\u{codepoint:04x}"
                    if codepoint <= 0xFFFF
                    else f"\\U{codepoint:08x}"
                )
            )
        else:
            parts.append(character)
    display = "".join(parts)
    return escape_markup(display) if markup else display


#: Cells one Session Git row occupies (`.file-notes-git-row { height: 2 }`).
_ROW_CELLS = 2

#: Most rows the list shows before it scrolls its own overflow.
_ROW_LIST_MAX_CELLS = 12


def _branch_for_display(ref: str) -> str:
    """Render a branch ref the way a user names it: ``main``, not the ref.

    task-32265: the pre-commit disclosure is the most honest copy in the
    product and then said ``refs/heads/main``. The push panel already
    stripped the prefix inline; this is that same expression, named, for
    every place a branch is shown.
    """
    return _repository_path_for_display(ref.removeprefix("refs/heads/"))


def _grapheme_spans(text: str) -> list[tuple[int, int, int]]:
    """Return Rich spans with regional-indicator pairs kept together."""
    spans, _ = split_graphemes(text)
    grouped: list[tuple[int, int, int]] = []
    index = 0
    while index < len(spans):
        start, end, width = spans[index]
        if index + 1 < len(spans):
            next_start, next_end, next_width = spans[index + 1]
            current_is_indicator = (
                end == start + 1 and 0x1F1E6 <= ord(text[start]) <= 0x1F1FF
            )
            next_is_indicator = (
                next_end == next_start + 1
                and 0x1F1E6 <= ord(text[next_start]) <= 0x1F1FF
            )
            if current_is_indicator and next_is_indicator:
                grouped.append((start, next_end, width + next_width))
                index += 2
                continue
        grouped.append((start, end, width))
        index += 1
    return grouped


def _middle_elide_cells(text: str, width: int) -> str:
    """Middle-elide on grapheme boundaries without exceeding cell width."""
    if width <= 0:
        return ""
    if cell_len(text) <= width:
        return text
    if width <= 3:
        return "." * width

    graphemes = _grapheme_spans(text)
    remaining = width - 3
    left_budget = (remaining + 1) // 2
    right_budget = remaining - left_budget
    first_width = graphemes[0][2]
    last_width = graphemes[-1][2]
    if first_width > left_budget and first_width + last_width <= remaining:
        left_budget = first_width
        right_budget = remaining - left_budget
    if last_width > right_budget and first_width + last_width <= remaining:
        right_budget = last_width
        left_budget = remaining - right_budget

    left_end = 0
    used = 0
    for _start, end, grapheme_width in graphemes:
        if used + grapheme_width > left_budget:
            break
        left_end = end
        used += grapheme_width

    right_start = len(text)
    used = 0
    for start, _end, grapheme_width in reversed(graphemes):
        if used + grapheme_width > right_budget:
            break
        right_start = start
        used += grapheme_width

    return f"{text[:left_end]}...{text[right_start:]}"


def _fit_two_line_copy(text: str, width: int) -> str:
    """Fit copy to explicit lines so word wrapping cannot create a third."""
    text = text.replace("\r\n", r"\n").replace("\r", r"\r").replace("\n", r"\n")
    if width <= 0 or cell_len(text) <= width:
        return text

    fitted = _middle_elide_cells(text, max(width, width * 2 - 3))
    if cell_len(fitted) <= width:
        return fitted

    graphemes = _grapheme_spans(fitted)
    total_width = sum(grapheme_width for _, _, grapheme_width in graphemes)
    first_width = 0
    split_end = 0
    split_key = (2, total_width)
    ellipsis_start = fitted.find("...")
    for _start, end, grapheme_width in graphemes:
        first_width += grapheme_width
        if first_width > width:
            break
        if total_width - first_width <= width:
            if ellipsis_start >= 0 and ellipsis_start < end < ellipsis_start + 3:
                continue
            key = (
                0 if fitted[end - 1].isspace() else 1,
                abs(total_width - first_width * 2),
            )
            if key < split_key:
                split_key = key
                split_end = end
    if split_end:
        return f"{fitted[:split_end]}\n{fitted[split_end:]}"
    return _middle_elide_cells(fitted, width)


def _group_path_for_display(row: SessionGitRow) -> str:
    """Project one immutable group to display-only note path copy."""
    source = _repository_path_for_display(row.group.source_path)
    destination = row.group.destination_path
    if destination is None:
        return source
    return f"{source} -> {_repository_path_for_display(destination)}"


#: TASK-34000.30 (N-36): which sides of a row "View diff" reads -- staged
#: (True) then unstaged (False). A conflict row offers its worktree side:
#: Git shows the unmerged diff (pre-flight ruling R4, 2026-12-03).
_DIFF_SIDES_BY_ROW_STATE: dict[str, tuple[bool, ...]] = {
    "unstaged": (False,),
    "owned": (True,),
    "external_staged": (True,),
    "owned_newer_edits": (True, False),
    "owned_topology_changed": (True, False),
    "external_partial": (True, False),
    "conflict": (False,),
}
#: Rows Git cannot be asked to diff safely: a one-line reason takes View
#: diff's place (ruling R4). Other rows without a diff (clean, ignored,
#: unsafe_closure, ambiguous_lineage, unavailable, error) already state
#: their blocker on the row's own line and show neither.
_DIFF_UNAVAILABLE_ROW_STATES = frozenset({"nested_repository", "unsupported"})


def _push_destination_summary(destination: PushDestinationProjection) -> str:
    """Format only the sanitized projection without reconstructing a URL."""
    host = f"[{destination.host}]" if ":" in destination.host else destination.host
    principal = (
        host if destination.ssh_user is None else f"{destination.ssh_user}@{host}"
    )
    return (
        f"{destination.scheme} · {principal}:{destination.port} · "
        f"{destination.repository_path}"
    )


def _filesystem_identity_summary(identity: FileSystemIdentity) -> str:
    """Format one already-owned filesystem identity for audit display."""
    device = "?" if identity.device is None else str(identity.device)
    inode = "?" if identity.inode is None else str(identity.inode)
    return f"{device}:{inode}"


def _row_primary_copy(row: SessionGitRow) -> str:
    """Lead one row with the note intent represented by its latest change."""
    verb = _CHANGE_VERBS[row.group.latest_action]
    return f"{verb:<9} {_group_path_for_display(row)}"


def _row_secondary_parts(
    row: SessionGitRow,
) -> tuple[str, str, str, str]:
    """Return semantic prefix, detail, recovery, and narrow recovery."""
    state = row.state
    if state == "unstaged":
        return "READY TO STAGE · Git: unstaged", "", "", ""
    if state == "owned":
        return "STAGED · by Chatbook", "", "", ""
    if state == "owned_newer_edits":
        return (
            "UPDATE AVAILABLE · newer note edits are not staged",
            "",
            "",
            "",
        )
    if state == "owned_topology_changed":
        return (
            "UPDATE REQUIRED · stage the moved note before unstaging",
            "",
            "",
            "",
        )
    if state in {"external_staged", "external_partial"}:
        return (
            "BLOCKED · ",
            "already staged outside Chatbook",
            "; manage this path in Git, then Refresh",
            "; use Git, then Refresh",
        )
    if state == "clean":
        return "NO ACTION · matches HEAD", "", "", ""
    if state == "ignored":
        return (
            "BLOCKED · ",
            "ignored by Git",
            ("; change the ignore rule or stage outside Chatbook, then Refresh"),
            "; fix ignore, then Refresh",
        )

    reason = _repository_path_for_display(
        row.disabled_reason
        or {
            "conflict": "Git conflict",
            "unsupported": "unsupported Git index state",
            "nested_repository": "nested repository",
            "unsafe_closure": "unsafe session path closure",
            "ambiguous_lineage": "ambiguous session path lineage",
            "unavailable": "Git unavailable",
            "error": "Git status failed",
        }[state]
    )
    if state == "conflict":
        return (
            "BLOCKED · ",
            reason,
            "; resolve the Git conflict outside Chatbook, then Refresh",
            "Conflict: use Git; Refresh",
        )
    if state in {
        "unsupported",
        "nested_repository",
        "unsafe_closure",
        "ambiguous_lineage",
    }:
        return (
            "BLOCKED · ",
            reason,
            "; resolve it outside Chatbook, then Refresh",
            "; use Git, then Refresh",
        )
    if state == "unavailable":
        return (
            "BLOCKED · ",
            reason,
            "; restore Git, then Refresh",
            "Restore Git first; Refresh",
        )
    return (
        "FAILED · ",
        reason,
        "; retry Git status, then Refresh",
        "; retry, Refresh",
    )


def _row_secondary_copy(row: SessionGitRow, width: int | None = None) -> str:
    """Project Git state while reserving semantic and recovery cells."""
    prefix, detail, recovery, narrow_recovery = _row_secondary_parts(row)
    full = f"{prefix}{detail}{recovery}"
    if width is None or cell_len(full) <= width:
        return full
    if not detail:
        return _middle_elide_cells(full, width)

    suffix = recovery
    room = width - cell_len(prefix) - 4  # a reason needs one cell beside "..."
    # Narrow; then drop a reason that has no room or a standalone recovery replaces.
    if narrow_recovery and cell_len(suffix) > room:
        suffix = narrow_recovery
        if not suffix.startswith(";") or cell_len(suffix) > room:
            detail, suffix = "", suffix.removeprefix("; ")
    detail = _middle_elide_cells(detail, room + 4 - cell_len(suffix))
    fitted = f"{prefix}{detail}{suffix}"
    return fitted if cell_len(fitted) <= width else _middle_elide_cells(fitted, width)


class _SessionGitListItem(ListItem):
    """One selectable row whose action policy remains in ``SessionGitRow``."""

    def __init__(self, row: SessionGitRow) -> None:
        super().__init__(classes="file-notes-git-row")
        self.row = row

    def compose(self) -> ComposeResult:
        yield Static(
            _row_primary_copy(self.row),
            classes="file-notes-git-row-primary",
            markup=False,
        )
        yield Static(
            _row_secondary_copy(self.row),
            classes="file-notes-git-row-secondary",
            markup=False,
        )

    def on_mount(self) -> None:
        self.call_after_refresh(self._fit_copy)

    def on_resize(self, _event: Resize) -> None:
        """Reproject display-only labels against the mounted row width."""
        self.call_after_refresh(self._fit_copy)

    def _fit_copy(self) -> None:
        if not self.is_attached or self._pruning or not self.children:
            return
        primary = self.query_one(".file-notes-git-row-primary", Static)
        secondary = self.query_one(".file-notes-git-row-secondary", Static)
        width = primary.content_region.width
        if width <= 0:
            return
        primary.update(_middle_elide_cells(_row_primary_copy(self.row), width))
        secondary.update(_row_secondary_copy(self.row, width))


class _CommitIncludedNoteListItem(ListItem):
    """One review row with a stable change label and fitted path."""

    def __init__(self, note: CommitReviewNoteProjection) -> None:
        super().__init__(classes="file-notes-git-commit-included-row")
        self.note = note

    def compose(self) -> ComposeResult:
        yield Static(
            self._copy(),
            classes="file-notes-git-commit-included-copy",
            markup=False,
        )

    def on_mount(self) -> None:
        self.call_after_refresh(self._fit_copy)

    def on_resize(self, _event: Resize) -> None:
        self.call_after_refresh(self._fit_copy)

    def _copy(self, width: int | None = None) -> str:
        prefix = f"{self.note.change_type}: "
        path = _repository_path_for_display(self.note.display_path)
        if width is None:
            return f"{prefix}{path}"
        return f"{prefix}{_middle_elide_cells(path, max(0, width - cell_len(prefix)))}"

    def _fit_copy(self) -> None:
        if not self.is_mounted or not self.children:
            return
        copy = self.query_one(".file-notes-git-commit-included-copy", Static)
        width = copy.content_region.width
        if width > 0:
            copy.update(self._copy(width))


class _FixedRegionLine(Static):
    """One fixed-region line whose copy stays fitted to its own width.

    TASK-38755: the list surface's scrollbar can take a cell from this line
    without resizing the panel, so the panel's ``on_resize`` alone left the
    old fit showing. The line refits on its own ``Resize`` too.
    """

    def __init__(self, copy: str, *, id: str) -> None:
        super().__init__(copy, id=id, markup=False)
        self._copy = copy
        self._complete = False

    def show_copy(self, text: str, *, complete: bool, fallback_width: int) -> None:
        """Keep ``text`` as this line's copy and fit it to the current width."""
        self._copy = text
        self._complete = complete
        self.set_class(complete, "-complete-copy")
        width = self.content_region.width or fallback_width
        self.update(text if complete or width <= 0 else _fit_two_line_copy(text, width))

    def on_resize(self, _event: Resize) -> None:
        width = self.content_region.width
        if width > 0 and not self._complete:
            self.update(_fit_two_line_copy(self._copy, width))


class _WorkflowScroll(VerticalScroll):
    """Keyboard-scrollable focus target for constrained workflow states."""

    can_focus = True


class LibraryFileNotesGitPanel(Vertical):
    """Render immutable Session Git policy and emit typed user intent."""

    BINDINGS = [
        Binding("escape", "back_to_files", "Back to Files", show=False),
    ]

    DEFAULT_CSS = """
    LibraryFileNotesGitPanel {
        display: none;
        height: 1fr;
        min-height: 6;
        min-width: 0;
    }

    #file-notes-git-header,
    #file-notes-git-selected-actions,
    #file-notes-git-bulk-actions,
    #file-notes-git-commit-actions,
    #file-notes-git-push-actions {
        height: auto;
        min-height: 1;
    }

    #file-notes-git-repository,
    #file-notes-git-title,
    #file-notes-git-scope,
    #file-notes-git-guide,
    #file-notes-git-empty,
    #file-notes-git-status,
    #file-notes-git-selected-note,
    #file-notes-git-view-diff-reason,
    #file-notes-git-action-status {
        height: auto;
        min-height: 1;
    }

    #file-notes-git-repository,
    #file-notes-git-status,
    #file-notes-git-selected-note,
    #file-notes-git-view-diff-reason,
    #file-notes-git-action-status {
        max-height: 2;
        overflow: hidden hidden;
        text-wrap: nowrap;
    }

    #file-notes-git-repository {
        text-style: bold;
    }

    #file-notes-git-title {
        text-style: bold;
    }

    #file-notes-git-scope,
    #file-notes-git-guide,
    #file-notes-git-empty,
    #file-notes-git-status,
    #file-notes-git-selected-note,
    #file-notes-git-view-diff-reason,
    #file-notes-git-action-status {
        color: $text-muted;
    }

    #file-notes-git-action-status,
    #file-notes-git-selected-note,
    #file-notes-git-view-diff-reason {
        display: none;
    }

    #file-notes-git-status.-complete-copy,
    #file-notes-git-action-status.-complete-copy {
        max-height: 100%;
        text-wrap: wrap;
    }

    #file-notes-git-empty {
        display: none;
    }

    #file-notes-git-selected-actions,
    #file-notes-git-bulk-toggle,
    #file-notes-git-bulk-actions {
        display: none;
    }

    #file-notes-git-rows {
        /* task-32248 AC#3: a bare `1fr` made the list swallow every spare
           row of the surface, so Stage/Commit -- the actions for the
           SELECTED row -- rendered ~24 rows below it (live capture: row 20
           vs row 44 at 235x52). `1fr` is kept, because the list still has
           to SHRINK on a short pane (at 40x20 a fixed height pushes the
           status line off the bottom); the ceiling is set per render from
           the row count instead -- see `_sync_row_list_height`. */
        height: 1fr;
        min-height: 1;
    }

    .file-notes-git-row {
        height: 2;
        min-height: 2;
        padding: 0 1;
    }

    .file-notes-git-row:focus,
    .file-notes-git-row.-highlight {
        background: $primary-background;
        color: $text;
        text-style: bold underline;
        outline: none;
    }

    .file-notes-git-row-primary,
    .file-notes-git-row-secondary {
        height: 1;
        min-height: 1;
        overflow: hidden hidden;
    }

    /* TASK-38710: one row, so never wrap. A 1fr column measures a label at
       its width minus padding and Button's line-pad; at 0 Rich's fold
       raised and the app exited (49x24 list "Refresh", 50x44 result "Back
       to session"). Truncation is defined at every width. */
    LibraryFileNotesGitPanel Button {
        width: auto;
        min-width: 0;
        height: 1;
        min-height: 1;
        padding: 0 1;
        border: none;
        background: transparent;
        text-wrap: nowrap;
        text-overflow: ellipsis;
    }

    LibraryFileNotesGitPanel Button.-style-default:focus {
        background: $primary-background;
        color: $text;
        text-style: bold underline;
        outline: none;
    }

    LibraryFileNotesGitPanel.-stack-actions #file-notes-git-header,
    LibraryFileNotesGitPanel.-stack-actions #file-notes-git-selected-actions,
    LibraryFileNotesGitPanel.-stack-actions #file-notes-git-bulk-actions,
    LibraryFileNotesGitPanel.-stack-actions #file-notes-git-commit-actions,
    LibraryFileNotesGitPanel.-stack-actions #file-notes-git-push-actions {
        layout: vertical;
    }

    LibraryFileNotesGitPanel.-stack-actions Button {
        width: 1fr;
    }

    #file-notes-git-list-surface,
    #file-notes-git-commit-workflow,
    #file-notes-git-push-workflow {
        height: 1fr;
        min-height: 1;
        min-width: 0;
    }

    #file-notes-git-commit-workflow,
    #file-notes-git-push-workflow {
        display: none;
    }

    #file-notes-git-push-body {
        height: 1fr;
        min-height: 1;
        min-width: 0;
        scrollbar-size: 1 1;
    }

    #file-notes-git-push-body:focus {
        outline: heavy $primary;
    }

    .file-notes-git-push-phase {
        display: none;
        height: auto;
        min-height: 1;
        min-width: 0;
    }

    .file-notes-git-push-copy {
        height: auto;
        min-height: 1;
        text-wrap: wrap;
    }

    .file-notes-git-review-heading {
        text-style: bold;
        margin-top: 1;
    }

    #file-notes-git-commit-review-what-heading,
    #file-notes-git-push-review-what-heading {
        margin-top: 0;
    }

    #file-notes-git-push-review-notes {
        height: 4;
        min-height: 2;
        border: round $surface-lighten-1;
        background: $surface-darken-1;
    }

    #file-notes-git-commit-review-technical,
    #file-notes-git-push-review-technical {
        height: auto;
        min-height: 1;
        margin: 1 0 0 0;
        border: none;
        background: transparent;
    }

    #file-notes-git-commit-review-technical > CollapsibleTitle,
    #file-notes-git-push-review-technical > CollapsibleTitle {
        height: 1;
        min-height: 1;
        padding: 0 1;
        border: none;
        background: $surface-darken-1;
        color: $text;
    }

    #file-notes-git-commit-review-technical > CollapsibleTitle:focus,
    #file-notes-git-push-review-technical > CollapsibleTitle:focus {
        border: none;
        outline: heavy $accent;
        background: $accent 20%;
        color: $text;
        text-style: bold underline;
    }

    #file-notes-git-commit-review-technical > Contents,
    #file-notes-git-push-review-technical > Contents {
        height: auto;
        padding: 1 0 0 0;
        background: transparent;
    }

    #file-notes-git-push-review-details {
        width: auto;
        margin: 1 0 0 0;
    }

    #file-notes-git-push-result-title {
        text-style: bold;
    }

    #file-notes-git-push-result-copy {
        height: 8;
        min-height: 3;
        border: round $surface-lighten-1;
        background: $surface-darken-1;
    }

    #file-notes-git-push-result-reason {
        display: none;
        color: $text-muted;
    }

    #file-notes-git-push-footer {
        layout: grid;
        grid-size: 2 1;
        grid-columns: 1fr 1fr;
        grid-rows: 1;
        height: 1;
        min-height: 1;
        min-width: 0;
    }

    #file-notes-git-push-footer Button {
        display: none;
        width: 1fr;
    }

    LibraryFileNotesGitPanel.-push-footer-narrow
    #file-notes-git-push-footer {
        grid-size: 1 2;
        grid-columns: 1fr;
        grid-rows: 1 1;
        height: 2;
        min-height: 2;
    }

    #file-notes-git-push-cancel,
    #file-notes-git-push-back-to-files {
        column-span: 2;
    }

    #file-notes-git-commit-zero {
        display: none;
        height: auto;
        min-height: 1;
        color: $text-muted;
    }

    #file-notes-git-commit-staged {
        display: none;
    }

    #file-notes-git-push-review {
        display: none;
    }

    #file-notes-git-commit-body {
        height: 1fr;
        min-height: 1;
        min-width: 0;
        scrollbar-size: 1 1;
    }

    #file-notes-git-commit-body:focus {
        outline: heavy $primary;
    }

    .file-notes-git-commit-phase {
        display: none;
        height: auto;
        min-height: 1;
        min-width: 0;
    }

    .file-notes-git-commit-copy,
    .file-notes-git-commit-label,
    .file-notes-git-commit-error {
        height: auto;
        min-height: 1;
        text-wrap: wrap;
    }

    .file-notes-git-commit-label {
        text-style: bold;
    }

    .file-notes-git-commit-error {
        display: none;
        color: $error;
    }

    #file-notes-git-commit-subject {
        height: 3;
        min-height: 3;
        border: round $surface-lighten-1;
        background: $surface-darken-1;
    }

    #file-notes-git-commit-body-input {
        height: 5;
        min-height: 3;
        border: round $surface-lighten-1;
        background: $surface-darken-1;
    }

    #file-notes-git-commit-subject.-invalid,
    #file-notes-git-commit-body-input.-invalid {
        border: round $error;
        background: $error 10%;
    }

    #file-notes-git-commit-review-message {
        padding: 0 1;
        background: $surface-darken-1;
    }

    #file-notes-git-commit-review-promise,
    #file-notes-git-commit-result-state {
        text-style: bold;
    }

    #file-notes-git-commit-check-again-reason {
        display: none;
        color: $text-muted;
    }

    #file-notes-git-commit-included-toggle {
        display: none;
    }

    #file-notes-git-commit-included-notes {
        display: none;
        height: auto;
        min-height: 1;
        max-height: 8;
    }

    .file-notes-git-commit-included-row {
        height: 1;
        min-height: 1;
        padding: 0 1;
    }

    .file-notes-git-commit-included-row:focus,
    .file-notes-git-commit-included-row.-highlight {
        background: $primary-background;
        color: $text;
        text-style: bold underline;
        outline: none;
    }

    .file-notes-git-commit-included-copy {
        height: 1;
        min-height: 1;
        overflow: hidden hidden;
    }

    #file-notes-git-commit-included-selected {
        display: none;
    }

    #file-notes-git-commit-review-diff-toggle {
        display: none;
    }

    #file-notes-git-commit-review-diff {
        display: none;
        height: 14;
        min-height: 4;
        border: round $surface-lighten-1;
        background: $surface-darken-1;
    }

    #file-notes-git-commit-footer {
        layout: grid;
        grid-size: 3 1;
        grid-columns: 1fr 1fr 1fr;
        grid-rows: 1;
        height: 1;
        min-height: 1;
        min-width: 0;
    }

    #file-notes-git-commit-footer Button {
        display: none;
        width: 1fr;
    }

    LibraryFileNotesGitPanel.-commit-footer-narrow
    #file-notes-git-commit-footer {
        grid-size: 2 2;
        grid-columns: 1fr 1fr;
        grid-rows: 1 1;
        height: 2;
        min-height: 2;
    }

    LibraryFileNotesGitPanel.-commit-footer-narrow
    #file-notes-git-commit-confirm {
        column-span: 2;
    }
    """

    class BackRequested(Message):
        """Request return to the retained Files/search navigator."""

    class RefreshRequested(Message):
        """Request a visible Session Git status refresh."""

    class TrustRequested(Message):
        """Request process-only trust confirmation."""

    class StageRequested(Message):
        """Request Stage for exact stable session group identities."""

        def __init__(
            self,
            group_ids: tuple[int, ...],
            *,
            bulk: bool = False,
        ) -> None:
            self.group_ids = group_ids
            self.bulk = bulk
            super().__init__()

    class UnstageRequested(Message):
        """Request Unstage for exact stable session group identities."""

        def __init__(
            self,
            group_ids: tuple[int, ...],
            *,
            bulk: bool = False,
        ) -> None:
            self.group_ids = group_ids
            self.bulk = bulk
            super().__init__()

    class DiffRequested(Message):
        """Request a read-only diff of one session group (TASK-34000.30 N-36)."""

        def __init__(
            self, group_id: int, sides: tuple[bool, ...], label: str, state: str
        ) -> None:
            self.group_id = group_id
            self.sides = sides
            self.label = label
            #: The row state the sides were chosen for; a read that lands
            #: after it changed is dropped (review M2).
            self.state = state
            super().__init__()

    class CommitStagedRequested(Message):
        """Request entry into the guarded commit flow for one binding."""

        def __init__(self, binding_key: object) -> None:
            self.binding_key = binding_key
            super().__init__()

    class CommitDraftChanged(Message):
        """Publish literal draft edits back to their binding-scoped owner."""

        def __init__(
            self,
            binding_key: object,
            subject: str,
            body: str,
        ) -> None:
            self.binding_key = binding_key
            self.subject = subject
            self.body = body
            super().__init__()

    class ReviewCommitRequested(Message):
        """Request guarded preflight for the current literal draft."""

        def __init__(
            self,
            binding_key: object,
            subject: str,
            body: str,
        ) -> None:
            self.binding_key = binding_key
            self.subject = subject
            self.body = body
            super().__init__()

    class EditCommitMessageRequested(Message):
        """Request return from review or recovery to the draft form."""

    class CancelCommitRequested(Message):
        """Request cancellation before branch mutation starts."""

        def __init__(self, from_phase: CommitPanelPhase) -> None:
            self.from_phase = from_phase
            super().__init__()

    class ConfirmCommitRequested(Message):
        """Request confirmation of the workspace-owned review capability."""

    class CheckCommitAgainRequested(Message):
        """Request safe inspection of one retained uncertain attempt."""

    class ReviewPushRequested(Message):
        """Request local-only proof for one owner-projected candidate."""

        def __init__(self, availability: PushCandidateAvailability) -> None:
            self.availability = availability
            super().__init__()

    class PushOperationRequested(Message):
        """Request one typed action for an exact push operation generation."""

        def __init__(
            self,
            action: PushOperationAction,
            operation_id: int,
        ) -> None:
            self.action = action
            self.operation_id = operation_id
            super().__init__()

    def __init__(self, **kwargs: object) -> None:
        kwargs.setdefault("id", "file-notes-git-panel")
        super().__init__(**kwargs)
        self._rows: tuple[SessionGitRow, ...] = ()
        self._selected_group_id: int | None = None
        self._trusted = False
        self._trust_available = False
        self._status_ready = False
        self._mutating = False
        self._bulk_actions_expanded = False
        self._row_render_generation = 0
        self._replacing_rows = False
        self._repository_text = "Repository: not checked"
        self._current_status_text = "Status: NOT CHECKED"
        self._current_status_complete = False
        self._last_action_text = ""
        self._last_action_complete = False
        self._selected_note_text = ""
        self._commit_phase: CommitPanelPhase = "list"
        self._commit_availability: CommitDraftProjection | None = None
        self._active_commit_draft: CommitDraftProjection | None = None
        self._commit_review: CommitPanelReviewProjection | None = None
        self._commit_result: CommitResultProjection | None = None
        self._commit_notes: tuple[CommitReviewNoteProjection, ...] = ()
        self._commit_included_expanded = False
        self._commit_diff_expanded = False
        self._commit_note_render_generation = 0
        self._commit_list_focus_pending = False
        #: Set by the FIRST ready status, consumed once the rows mount
        #: (task-32248 AC#1).
        self._entry_focus_pending = False
        #: The exact widget that held focus when `_entry_focus_pending` was
        #: armed. The rows mount on a worker, and the user can move focus
        #: while they do -- including to another control INSIDE this panel,
        #: which a containment check cannot tell apart from not having moved
        #: at all. Identity can.
        self._entry_focus_anchor: Widget | None = None
        self._commit_list_preferred_group_id: int | None = None
        self._commit_list_focus_selector: str | None = None
        self._commit_entry_focus: tuple[object, str] | None = None
        self._push_availability: PushCandidateAvailability | None = None
        self._push_phase: PushPanelPhase = "list"
        self._push_operation_id: int | None = None
        self._push_result: PushPanelResultProjection | None = None

    @property
    def selected_group_id(self) -> int | None:
        """Return the stable identity of the currently selected row."""
        return self._selected_group_id

    @property
    def rows(self) -> tuple[SessionGitRow, ...]:
        """Return the immutable row snapshot currently presented to the user."""
        return self._rows

    @property
    def commit_phase(self) -> CommitPanelPhase:
        """Return the currently presented commit workflow phase."""
        return self._commit_phase

    @property
    def push_phase(self) -> PushPanelPhase:
        """Return the separate guarded-push presentation phase."""
        return self._push_phase

    def compose(self) -> ComposeResult:
        with VerticalScroll(id="file-notes-git-list-surface"):
            with Horizontal(id="file-notes-git-header"):
                yield Button(
                    back_cue_label("Files"),
                    id="file-notes-git-back",
                    compact=True,
                )
                yield Button(
                    "Refresh",
                    id="file-notes-git-refresh",
                    compact=True,
                )
                yield Button(
                    "Trust and check status",
                    id="file-notes-git-trust",
                    compact=True,
                )
            yield Static(
                "Review session changes",
                id="file-notes-git-title",
                markup=False,
            )
            yield _FixedRegionLine(
                "Repository: not checked", id="file-notes-git-repository"
            )
            yield Static(
                "Review and commit only notes changed during this Chatbook session.",
                id="file-notes-git-scope",
                markup=False,
            )
            yield Static(
                "Up/Down select · Tab actions · Enter run · Esc back",
                id="file-notes-git-guide",
                markup=False,
            )
            yield ListView(id="file-notes-git-rows")
            yield Static(
                "No current-session Git changes.",
                id="file-notes-git-empty",
                markup=False,
            )
            yield _FixedRegionLine("Status: NOT CHECKED", id="file-notes-git-status")
            yield _FixedRegionLine("", id="file-notes-git-action-status")
            yield _FixedRegionLine("", id="file-notes-git-selected-note")
            with Horizontal(id="file-notes-git-selected-actions"):
                yield Button(
                    "Stage",
                    id="file-notes-git-stage-selected",
                    compact=True,
                )
                yield Button(
                    "Unstage",
                    id="file-notes-git-unstage-selected",
                    compact=True,
                )
                yield Button(
                    "View diff",
                    id="file-notes-git-view-diff-selected",
                    compact=True,
                )
            # TASK-34000.30 (N-36, ruling R4): its own row, so it never
            # competes with the buttons for width.
            yield _FixedRegionLine("", id="file-notes-git-view-diff-reason")
            yield Button(
                "Show bulk actions",
                id="file-notes-git-bulk-toggle",
                compact=True,
            )
            with Horizontal(id="file-notes-git-bulk-actions"):
                yield Button(
                    "Stage all (0)",
                    id="file-notes-git-stage-all",
                    compact=True,
                )
                yield Button(
                    "Unstage all (0)",
                    id="file-notes-git-unstage-all",
                    compact=True,
                )
            with Horizontal(id="file-notes-git-commit-actions"):
                yield Button(
                    "Commit staged (0)",
                    id="file-notes-git-commit-staged",
                    compact=True,
                    disabled=True,
                )
            with Horizontal(id="file-notes-git-push-actions"):
                yield Button(
                    "Review push (1 commit)…",
                    id="file-notes-git-push-review",
                    compact=True,
                    disabled=True,
                )
            yield Static(
                "Stage at least one session note to commit",
                id="file-notes-git-commit-zero",
                markup=False,
            )

        with Vertical(id="file-notes-git-commit-workflow"):
            with _WorkflowScroll(id="file-notes-git-commit-body"):
                with Vertical(
                    id="file-notes-git-commit-form",
                    classes="file-notes-git-commit-phase",
                ):
                    yield Static(
                        "",
                        id="file-notes-git-commit-form-meta",
                        classes="file-notes-git-commit-copy",
                        markup=False,
                    )
                    yield Static(
                        "",
                        id="file-notes-git-commit-form-error",
                        classes="file-notes-git-commit-error",
                        markup=False,
                    )
                    yield Static(
                        "Subject",
                        classes="file-notes-git-commit-label",
                        markup=False,
                    )
                    yield Input(
                        id="file-notes-git-commit-subject",
                        placeholder="Required commit subject",
                    )
                    yield Static(
                        "",
                        id="file-notes-git-commit-subject-error",
                        classes="file-notes-git-commit-error",
                        markup=False,
                    )
                    yield Static(
                        "Body (optional)",
                        classes="file-notes-git-commit-label",
                        markup=False,
                    )
                    yield TextArea(
                        "",
                        id="file-notes-git-commit-body-input",
                        soft_wrap=True,
                        tab_behavior="focus",
                    )
                    yield Static(
                        "",
                        id="file-notes-git-commit-body-error",
                        classes="file-notes-git-commit-error",
                        markup=False,
                    )

                with Vertical(
                    id="file-notes-git-commit-checking",
                    classes="file-notes-git-commit-phase",
                ):
                    yield Static(
                        "Checking commit...",
                        id="file-notes-git-commit-checking-copy",
                        classes="file-notes-git-commit-copy",
                        markup=False,
                    )

                with Vertical(
                    id="file-notes-git-commit-review-surface",
                    classes="file-notes-git-commit-phase",
                ):
                    yield Static(
                        "What",
                        id="file-notes-git-commit-review-what-heading",
                        classes=(
                            "file-notes-git-commit-copy file-notes-git-review-heading"
                        ),
                        markup=False,
                    )
                    yield Static(
                        "Exact commit message",
                        classes="file-notes-git-commit-label",
                        markup=False,
                    )
                    yield Static(
                        "",
                        id="file-notes-git-commit-review-message",
                        classes="file-notes-git-commit-copy",
                        markup=False,
                    )
                    yield Static(
                        "Where",
                        id="file-notes-git-commit-review-where-heading",
                        classes=(
                            "file-notes-git-commit-copy file-notes-git-review-heading"
                        ),
                        markup=False,
                    )
                    yield Static(
                        "",
                        id="file-notes-git-commit-review-repository",
                        classes="file-notes-git-commit-copy",
                        markup=False,
                    )
                    yield Static(
                        "",
                        id="file-notes-git-commit-review-branch",
                        classes="file-notes-git-commit-copy",
                        markup=False,
                    )
                    yield Static(
                        "Impact",
                        id="file-notes-git-commit-review-impact-heading",
                        classes=(
                            "file-notes-git-commit-copy file-notes-git-review-heading"
                        ),
                        markup=False,
                    )
                    yield Static(
                        "",
                        id="file-notes-git-commit-review-identity-primary",
                        classes="file-notes-git-commit-copy",
                        markup=False,
                    )
                    yield Static(
                        "",
                        id="file-notes-git-commit-review-identity-secondary",
                        classes="file-notes-git-commit-copy",
                        markup=False,
                    )
                    yield Static(
                        "",
                        id="file-notes-git-commit-review-promise",
                        classes="file-notes-git-commit-copy",
                        markup=False,
                    )
                    yield Static(
                        "",
                        id="file-notes-git-commit-review-scope",
                        classes="file-notes-git-commit-copy",
                        markup=False,
                    )
                    yield Static(
                        "",
                        id="file-notes-git-commit-review-change-counts",
                        classes="file-notes-git-commit-copy",
                        markup=False,
                    )
                    yield Button(
                        "Show included notes (0)",
                        id="file-notes-git-commit-included-toggle",
                        compact=True,
                    )
                    yield ListView(
                        id="file-notes-git-commit-included-notes",
                    )
                    yield Static(
                        "",
                        id="file-notes-git-commit-included-selected",
                        classes="file-notes-git-commit-copy",
                        markup=False,
                    )
                    yield Button(
                        "Show staged diff",
                        id="file-notes-git-commit-review-diff-toggle",
                        compact=True,
                    )
                    yield TextArea(
                        "Loading the staged diff…",
                        id="file-notes-git-commit-review-diff",
                        read_only=True,
                        soft_wrap=False,
                        tab_behavior="focus",
                    )
                    yield Static(
                        "",
                        id="file-notes-git-commit-review-policy",
                        classes="file-notes-git-commit-copy",
                        markup=False,
                    )
                    yield Static(
                        "",
                        id="file-notes-git-commit-review-complete-state",
                        classes="file-notes-git-commit-copy",
                        markup=False,
                    )
                    yield Static(
                        "Recovery",
                        id="file-notes-git-commit-review-recovery-heading",
                        classes=(
                            "file-notes-git-commit-copy file-notes-git-review-heading"
                        ),
                        markup=False,
                    )
                    yield Static(
                        "",
                        id="file-notes-git-commit-review-recovery",
                        classes="file-notes-git-commit-copy",
                        markup=False,
                    )
                    with Collapsible(
                        title="Technical details",
                        collapsed=True,
                        id="file-notes-git-commit-review-technical",
                    ):
                        for widget_id in (
                            "worktree-identity",
                            "git-directory",
                            "git-common-directory",
                        ):
                            yield Static(
                                "",
                                id=f"file-notes-git-commit-review-{widget_id}",
                                classes="file-notes-git-commit-copy",
                                markup=False,
                            )

                with Vertical(
                    id="file-notes-git-commit-execution",
                    classes="file-notes-git-commit-phase",
                ):
                    yield Static(
                        "",
                        id="file-notes-git-commit-execution-title",
                        classes="file-notes-git-commit-copy",
                        markup=False,
                    )
                    yield Static(
                        "",
                        id="file-notes-git-commit-execution-detail",
                        classes="file-notes-git-commit-copy",
                        markup=False,
                    )

                with Vertical(
                    id="file-notes-git-commit-result",
                    classes="file-notes-git-commit-phase",
                ):
                    yield Static(
                        "",
                        id="file-notes-git-commit-result-state",
                        classes="file-notes-git-commit-copy",
                        markup=False,
                    )
                    yield Static(
                        "",
                        id="file-notes-git-commit-result-message",
                        classes="file-notes-git-commit-copy",
                        markup=False,
                    )
                    yield Static(
                        "",
                        id="file-notes-git-commit-result-qualification",
                        classes="file-notes-git-commit-copy",
                        markup=False,
                    )
                    yield Static(
                        "",
                        id="file-notes-git-commit-check-again-reason",
                        classes="file-notes-git-commit-copy",
                        markup=False,
                    )

            with Grid(id="file-notes-git-commit-footer"):
                yield Button(
                    "Edit message",
                    id="file-notes-git-commit-edit",
                    compact=True,
                )
                yield Button(
                    "Cancel commit",
                    id="file-notes-git-commit-cancel",
                    compact=True,
                )
                yield Button(
                    "Review commit",
                    id="file-notes-git-commit-review",
                    compact=True,
                )
                yield Button(
                    "Confirm commit",
                    id="file-notes-git-commit-confirm",
                    compact=True,
                )
                yield Button(
                    "Check again",
                    id="file-notes-git-commit-check-again",
                    compact=True,
                )

        with Vertical(id="file-notes-git-push-workflow"):
            with _WorkflowScroll(id="file-notes-git-push-body"):
                with Vertical(
                    id="file-notes-git-push-progress",
                    classes="file-notes-git-push-phase",
                ):
                    yield Static(
                        "",
                        id="file-notes-git-push-progress-copy",
                        classes="file-notes-git-push-copy",
                        markup=False,
                    )
                    yield Static(
                        "",
                        id="file-notes-git-push-progress-detail",
                        classes="file-notes-git-push-copy",
                        markup=False,
                    )
                with Vertical(
                    id="file-notes-git-push-review-surface",
                    classes="file-notes-git-push-phase",
                ):
                    yield Static(
                        "What",
                        id="file-notes-git-push-review-what-heading",
                        classes=(
                            "file-notes-git-push-copy file-notes-git-review-heading"
                        ),
                        markup=False,
                    )
                    for widget_id in (
                        "lead",
                        "subject",
                        "candidate",
                        "transition",
                        "counts",
                    ):
                        yield Static(
                            "",
                            id=f"file-notes-git-push-review-{widget_id}",
                            classes="file-notes-git-push-copy",
                            markup=False,
                        )
                    yield TextArea(
                        "",
                        id="file-notes-git-push-review-notes",
                        read_only=True,
                        soft_wrap=True,
                        tab_behavior="focus",
                    )
                    yield Static(
                        "Where",
                        id="file-notes-git-push-review-where-heading",
                        classes=(
                            "file-notes-git-push-copy file-notes-git-review-heading"
                        ),
                        markup=False,
                    )
                    for widget_id in (
                        "repository",
                        "local-branch",
                        "destination",
                        "remote",
                        "ref",
                        "endpoint",
                        "lease",
                        "transport",
                        "authentication",
                    ):
                        yield Static(
                            "",
                            id=f"file-notes-git-push-review-{widget_id}",
                            classes="file-notes-git-push-copy",
                            markup=False,
                        )
                    yield Button(
                        "Endpoint details",
                        id="file-notes-git-push-review-details",
                        compact=True,
                    )
                    yield Static(
                        "Impact",
                        id="file-notes-git-push-review-impact-heading",
                        classes=(
                            "file-notes-git-push-copy file-notes-git-review-heading"
                        ),
                        markup=False,
                    )
                    for widget_id in (
                        "effects",
                        "later-edits",
                        "local-hooks",
                        "objects",
                    ):
                        yield Static(
                            "",
                            id=f"file-notes-git-push-review-{widget_id}",
                            classes="file-notes-git-push-copy",
                            markup=False,
                        )
                    yield Static(
                        "Recovery",
                        id="file-notes-git-push-review-recovery-heading",
                        classes=(
                            "file-notes-git-push-copy file-notes-git-review-heading"
                        ),
                        markup=False,
                    )
                    yield Static(
                        "",
                        id="file-notes-git-push-review-recovery",
                        classes="file-notes-git-push-copy",
                        markup=False,
                    )
                    with Collapsible(
                        title="Technical details",
                        collapsed=True,
                        id="file-notes-git-push-review-technical",
                    ):
                        for widget_id in (
                            "worktree-identity",
                            "git-directory",
                            "git-common-directory",
                            "refspec-audit",
                        ):
                            yield Static(
                                "",
                                id=f"file-notes-git-push-review-{widget_id}",
                                classes="file-notes-git-push-copy",
                                markup=False,
                            )

                with Vertical(
                    id="file-notes-git-push-result",
                    classes="file-notes-git-push-phase",
                ):
                    yield Static(
                        "",
                        id="file-notes-git-push-result-title",
                        classes="file-notes-git-push-copy",
                        markup=False,
                    )
                    yield TextArea(
                        "",
                        id="file-notes-git-push-result-copy",
                        read_only=True,
                        soft_wrap=True,
                        tab_behavior="focus",
                    )
                    yield Static(
                        "",
                        id="file-notes-git-push-result-reason",
                        classes="file-notes-git-push-copy",
                        markup=False,
                    )

            with Grid(id="file-notes-git-push-footer"):
                yield Button(
                    "Back",
                    id="file-notes-git-push-back",
                    compact=True,
                )
                yield Button(
                    "Cancel check",
                    id="file-notes-git-push-cancel",
                    compact=True,
                )
                yield Button(
                    "Back to Files — push continues",
                    id="file-notes-git-push-back-to-files",
                    compact=True,
                )
                yield Button(
                    "Back to session",
                    id="file-notes-git-push-back-session",
                    compact=True,
                )
                yield Button(
                    "Review again",
                    id="file-notes-git-push-review-again",
                    compact=True,
                )
                yield Button(
                    "Check remote again — no push",
                    id="file-notes-git-push-check-remote",
                    compact=True,
                )
                yield Button(
                    "Push 1 commit",
                    id="file-notes-git-push-confirm",
                    compact=True,
                )

    def on_mount(self) -> None:
        self._sync_commit_footer_layout(self.size.width)
        self.call_after_refresh(self._finish_mount)

    def on_descendant_focus(self, event: DescendantFocus) -> None:
        """Keep expanded push-review controls inside the compact viewport."""
        if (
            self._push_phase == "review"
            and event.widget.id == "file-notes-git-push-review-details"
        ):
            event.widget.scroll_visible(
                animate=False,
                force=True,
                immediate=True,
            )

    def _finish_mount(self) -> None:
        """Project child-dependent state after the composed rows are mounted."""
        if not self.is_mounted or self._going_away():
            return
        self._sync_action_layout(self.size.width)
        self._show_commit_phase(self._commit_phase)
        self._sync_commit_availability()
        self._sync_push_availability()
        self._update_actions()
        self._fit_fixed_regions()

    def on_resize(self, event: Resize) -> None:
        """Recompute mounted copy and actions from real available geometry."""
        self._sync_action_layout(event.size.width)
        self._sync_commit_footer_layout(event.size.width)
        self._sync_push_footer_layout(event.size.width)
        self.call_after_refresh(self._fit_fixed_regions)
        # A narrower pane re-wraps the phase's copy, so its content height --
        # the commit scroll's ceiling (task-32615) -- moves with the width.
        self.call_after_refresh(self._sync_commit_body_height)

    def _sync_action_layout(self, width: int) -> None:
        """Stack only when a visible action row's real labels do not fit."""
        if not self.is_mounted:
            return
        selectors = (
            "#file-notes-git-header",
            "#file-notes-git-selected-actions",
            "#file-notes-git-bulk-actions",
            "#file-notes-git-commit-actions",
            "#file-notes-git-push-actions",
        )
        # TASK-32804.11: the existence probe (a self.query per selector,
        # ~1.4 ms) guarded ~0.03 ms of work and ran per keypress/resize and
        # 3x per set_mutating. Compute directly and let a missing selector
        # fall through NoMatches, as :2788 already does.
        try:
            needs_stack = any(
                self._visible_action_cells(selector)
                > self._action_row_width(selector, width)
                for selector in selectors
            )
        except NoMatches:
            return
        self.set_class(needs_stack, "-stack-actions")

    def _sync_commit_footer_layout(self, width: int) -> None:
        """Stack the guarded review footer when all three labels cannot fit."""
        required = sum(
            cell_len(label) + 2
            for label in ("Edit message", "Cancel commit", "Confirm commit")
        )
        self.set_class(width < required, "-commit-footer-narrow")

    def _sync_push_footer_layout(self, width: int) -> None:
        """Stack only when the complete visible push actions cannot fit."""
        if not self.is_mounted:
            return
        footer = self.query_one("#file-notes-git-push-footer")
        visible = tuple(button for button in footer.query(Button) if button.display)
        requirements = tuple(
            cell_len(str(button.label)) + button.styles.padding.width
            for button in visible
        )
        required = len(requirements) * max(requirements, default=0)
        available = footer.content_region.width or width
        self.set_class(
            len(visible) > 1 and required > available,
            "-push-footer-narrow",
        )

    def _visible_action_cells(self, selector: str) -> int:
        row = self.query_one(selector)
        return sum(
            cell_len(str(button.label)) + button.styles.padding.width
            for button in row.query(Button)
            if button.display
        )

    def _action_row_width(self, selector: str, fallback: int) -> int:
        row = self.query_one(selector)
        return row.content_region.width or fallback

    def _fit_fixed_regions(self) -> None:
        if self._going_away():
            return
        for selector, text, complete in (
            ("#file-notes-git-repository", self._repository_text, False),
            (
                "#file-notes-git-status",
                self._current_status_text,
                self._current_status_complete,
            ),
            (
                "#file-notes-git-action-status",
                self._last_action_text,
                self._last_action_complete,
            ),
            ("#file-notes-git-selected-note", self._selected_note_text, False),
        ):
            self.query_one(selector, _FixedRegionLine).show_copy(
                text,
                complete=complete,
                fallback_width=self.content_region.width,
            )

    def _set_repository_text(self, text: str) -> None:
        self._repository_text = text
        self._fit_fixed_regions()

    def render_commit_availability(
        self,
        projection: CommitDraftProjection,
    ) -> None:
        """Project list availability without replacing an active form draft."""
        self._commit_availability = projection
        self._sync_commit_availability()

    def clear_commit_availability(
        self,
        *,
        discard_draft: bool = False,
    ) -> None:
        """Remove a staged-count projection whose authority was invalidated."""
        self._commit_availability = None
        if discard_draft:
            self._active_commit_draft = None
        self._sync_commit_availability()

    def _sync_commit_availability(self) -> None:
        if not self.is_mounted or self._going_away():
            return
        focused = self.screen.focused
        available = self._commit_availability is not None
        count = self._commit_availability.staged_note_count if available else 0
        button = self.query_one("#file-notes-git-commit-staged", Button)
        zero = self.query_one("#file-notes-git-commit-zero", Static)
        button.label = f"Commit staged ({count})"
        show_action = available and count > 0 and not self._mutating
        button.disabled = not show_action
        button.display = show_action
        zero.display = available and count == 0
        self._sync_disabled_action_presentation()
        self._sync_action_layout(self.content_region.width)
        if focused is button and not show_action:
            self.screen.set_focus(
                self.query_one("#file-notes-git-back", Button),
                scroll_visible=False,
            )

    def render_push_availability(
        self,
        projection: PushCandidateAvailability,
    ) -> None:
        """Show the owner-projected guarded-push action independently."""
        self._push_availability = projection
        self._sync_push_availability()

    def clear_push_availability(self) -> None:
        """Hide only the guarded-push list action."""
        self._push_availability = None
        self._sync_push_availability()

    def _sync_push_availability(self) -> None:
        if self._going_away():
            return
        focused = self.screen.focused
        button = self.query_one("#file-notes-git-push-review", Button)
        available = self._push_availability is not None
        show_action = available and not self._mutating
        button.display = show_action
        button.disabled = not show_action
        self._sync_disabled_action_presentation()
        self._sync_action_layout(self.content_region.width)
        if focused is button and not show_action:
            self.screen.set_focus(
                self.query_one("#file-notes-git-back", Button),
                scroll_visible=False,
            )

    def return_to_push_list(self) -> None:
        """Clear workflow-only projections and restore the Session Git list."""
        self._push_result = None
        if self._going_away():
            self._push_phase, self._push_operation_id = "list", None
            return
        self._show_push_phase("list", None)
        target = (
            "#file-notes-git-push-review"
            if self._push_availability is not None and not self._mutating
            else "#file-notes-git-back"
        )
        self.call_after_refresh(self._focus_push_list_control, target)

    def _focus_push_list_control(self, selector: str) -> None:
        """Focus the requested list action or its first safe fallback."""
        if self._going_away() or self._push_phase != "list":
            return
        candidates = dict.fromkeys(
            (
                selector,
                "#file-notes-git-refresh",
                "#file-notes-git-back",
            )
        )
        for candidate in candidates:
            control = self.query_one(candidate, Button)
            hidden = any(
                isinstance(node, Widget) and not node.display
                for node in control.ancestors_with_self
            )
            if hidden or control.disabled:
                continue
            control.focus()
            return

    def restore_push_focus(
        self,
        phase: PushPanelPhase,
        operation_id: int,
        selector: str,
    ) -> None:
        """Restore modal-return focus only for the exact visible operation."""
        if self._going_away():
            return
        self.call_after_refresh(
            partial(
                self._focus_push_control_if_current,
                phase,
                operation_id,
                selector,
            )
        )

    def render_push_review(
        self,
        projection: PushPanelReviewProjection,
        *,
        operation_id: int,
    ) -> None:
        """Render one immutable projection without consulting live rows."""
        if self._going_away():
            self._push_phase, self._push_operation_id = "review", operation_id
            return
        review = projection.review
        candidate = review.candidate
        destination = review.destination
        repository = projection.repository
        branch = _branch_for_display(destination.destination_ref)
        values = {
            "lead": (
                "Pushes 1 reviewed commit created from "
                f"{_session_note_count(candidate.included_note_count)}."
            ),
            "subject": f"Commit subject: {candidate.subject}",
            "repository": (
                "Local repository: "
                f"{_repository_path_for_display(repository.worktree_root)}"
            ),
            "destination": f"{review.configured_remote_label}/{branch}",
            "counts": (
                f"{_session_note_count(candidate.included_note_count)}: "
                + " · ".join(
                    f"{change_type} {count}"
                    for change_type, count in projection.availability.change_counts
                )
            ),
            "effects": "Remote hooks, branch policy, CI, or mirrors may run.",
            "later-edits": (
                "Later note edits remain local and are not added to this commit."
            ),
            "candidate": f"Candidate OID: {candidate.candidate_oid}",
            "transition": f"Parent transition: {candidate.transition}",
            # NOT `_branch_for_display`: this line sits in the push panel's
            # Technical details beside "Full destination ref", where the
            # complete ref IS the audit evidence (task-32265 is scoped to
            # the pre-commit disclosure).
            "local-branch": f"Local branch: {candidate.local_branch_ref}",
            "remote": (f"Configured remote: {review.configured_remote_label}"),
            "ref": f"Full destination ref: {destination.destination_ref}",
            "endpoint": (
                f"Sanitized endpoint: {_push_destination_summary(destination)}"
            ),
            "lease": f"Expected-parent lease: {review.exact_lease}",
            "transport": (
                "Transport: HTTPS with certificate verification"
                if destination.certificate_verification_required
                else "Transport: SSH with strict snapshotted host trust"
            ),
            "authentication": (
                "Authentication: existing noninteractive credentials only; "
                "terminal prompts disabled"
                if destination.certificate_verification_required
                else (
                    "Authentication: existing SSH agent only; identity files "
                    "disabled; terminal prompts disabled"
                )
            ),
            "local-hooks": "Local pre-push hooks will not run",
            "objects": (
                "Git publishes the reviewed commit and required Git objects; "
                "this list is provenance, not a separate note-transfer selection"
            ),
            "recovery": (
                "Back leaves this review without pushing. If the result is "
                "uncertain, Check remote again never pushes."
            ),
            "worktree-identity": (
                "Worktree identity: "
                f"{_filesystem_identity_summary(repository.worktree_identity)}"
            ),
            "git-directory": (
                "Git directory: "
                f"{_repository_path_for_display(repository.git_dir)} · identity "
                f"{_filesystem_identity_summary(repository.git_dir_identity)}"
            ),
            "git-common-directory": (
                "Git common directory: "
                f"{_repository_path_for_display(repository.git_common_dir)} "
                "· identity "
                f"{_filesystem_identity_summary(repository.git_common_dir_identity)}"
            ),
            "refspec-audit": f"Exact refspec: {review.exact_refspec}",
        }
        for widget_id, copy in values.items():
            self.query_one(
                f"#file-notes-git-push-review-{widget_id}",
                Static,
            ).update(copy)
        notes = "\n".join(
            f"{change_type}: {note.display_text}"
            for note, change_type in zip(
                candidate.included_notes,
                projection.availability.change_types,
                strict=True,
            )
        )
        note_surface = self.query_one(
            "#file-notes-git-push-review-notes",
            TextArea,
        )
        note_surface.load_text(notes)
        # ds-runtime: included note count in the current push review
        note_surface.set_styles(height=max(2, min(8, len(candidate.included_notes))))
        self.query_one(
            "#file-notes-git-push-review-technical",
            Collapsible,
        ).collapsed = True
        self._show_push_phase("review", operation_id)
        self._focus_push_control("#file-notes-git-push-back")

    def render_push_progress(
        self,
        phase: PushProgressPhase,
        *,
        operation_id: int,
    ) -> None:
        """Render one typed guarded-push progress phase."""
        if self._going_away():
            self._push_phase, self._push_operation_id = phase, operation_id
            return
        copy, detail, focus = _PUSH_PROGRESS[phase]
        self.query_one(
            "#file-notes-git-push-progress-copy",
            Static,
        ).update(copy)
        self.query_one(
            "#file-notes-git-push-progress-detail",
            Static,
        ).update(detail)
        self._show_push_phase(phase, operation_id)
        self._focus_push_control(focus)

    def render_push_result(
        self,
        projection: PushPanelResultProjection,
        *,
        operation_id: int,
    ) -> None:
        """Render complete selectable outcome copy and one typed next action."""
        self._push_result = projection
        if self._going_away():
            self._push_phase, self._push_operation_id = "result", operation_id
            return
        self.query_one(
            "#file-notes-git-push-result-title",
            Static,
        ).update(projection.title)
        result_copy = self.query_one(
            "#file-notes-git-push-result-copy",
            TextArea,
        )
        result_copy.load_text(projection.message)
        reason = self.query_one(
            "#file-notes-git-push-result-reason",
            Static,
        )
        reason.update(projection.disabled_reason or "")
        reason.display = projection.disabled_reason is not None
        self._show_push_phase("result", operation_id)
        self._focus_push_control("#file-notes-git-push-back-session")

    def _show_push_phase(
        self,
        phase: PushPanelPhase,
        operation_id: int | None,
    ) -> None:
        """Switch only the independent guarded-push workflow presentation."""
        self._push_phase = phase
        self._push_operation_id = operation_id
        self._sync_workflow_surfaces()
        surface_id = (
            "file-notes-git-push-review-surface"
            if phase == "review"
            else (
                "file-notes-git-push-result"
                if phase == "result"
                else ("file-notes-git-push-progress" if phase != "list" else None)
            )
        )
        for widget in self.query(".file-notes-git-push-phase"):
            widget.display = widget.id == surface_id
        if phase == "review":
            visible = {
                "file-notes-git-push-back",
                "file-notes-git-push-confirm",
            }
        elif phase in {"checking_candidate", "checking_remote"}:
            visible = {"file-notes-git-push-cancel"}
        elif phase in {"checking_uncertain", "pushing"}:
            visible = {"file-notes-git-push-back-to-files"}
        elif phase == "result" and self._push_result is not None:
            action_id = _PUSH_RESULT_ACTION_BUTTON[self._push_result.action]
            visible = {"file-notes-git-push-back-session", action_id}
        else:
            visible = set()
        for button in self.query_one("#file-notes-git-push-footer").query(Button):
            button.display = button.id in visible
            button.disabled = False
        self.query_one("#file-notes-git-push-back-to-files", Button).label = (
            "Back to Files — check continues"
            if phase == "checking_uncertain"
            else "Back to Files — push continues"
        )
        if phase == "result" and self._push_result is not None:
            action_id = _PUSH_RESULT_ACTION_BUTTON[self._push_result.action]
            self.query_one(
                f"#{action_id}", Button
            ).disabled = not self._push_result.action_enabled
        self._sync_disabled_action_presentation()
        self._sync_push_footer_layout(self.size.width)

    def _sync_workflow_surfaces(self) -> None:
        """Resolve list/commit/push visibility from two independent phases."""
        if not self.is_mounted:
            return
        push_active = self._push_phase != "list"
        commit_active = self._commit_phase != "list"
        commit_workflow = self.query_one("#file-notes-git-commit-workflow")
        push_workflow = self.query_one("#file-notes-git-push-workflow")
        self.query_one("#file-notes-git-list-surface").display = (
            not push_active and not commit_active
        )
        commit_workflow.display = not push_active and commit_active
        push_workflow.display = push_active
        # task-32608 AC#2: an open commit (or push) workflow is a modal form
        # -- its own subject/body/Cancel/Confirm and nothing else. Without a
        # trap, Tab out of the subject field walked the LIBRARY SCREEN's
        # focus chain, which Textual orders by screen POSITION
        # (``Widget._focus_sort_key``), so the next stop from a field at the
        # top of the pane was whatever sat below it anywhere on the screen
        # and the form's own footer -- 30 rows down -- was not reached in
        # four presses (assessor B, caps 42/43, K18: "only reachable by a
        # computed mouse click at row 48"). ``trap_focus`` is Textual's own
        # containment for exactly this shape, so no second Tab mechanism is
        # invented here; Escape still leaves (the screen's binding chain is
        # not focus-scoped) and so does the form's Cancel.
        commit_workflow.trap_focus(commit_workflow.display)
        push_workflow.trap_focus(push_workflow.display)

    def _focus_push_control(self, selector: str) -> None:
        operation_id = self._push_operation_id
        if operation_id is None:
            return
        self.call_after_refresh(
            partial(
                self._focus_push_control_if_current,
                self._push_phase,
                operation_id,
                selector,
            )
        )

    def _focus_push_control_if_current(
        self,
        phase: PushPanelPhase,
        operation_id: int,
        selector: str,
    ) -> None:
        """Reject stale focus repair across either phase or operation ID."""
        if (
            self._going_away()
            or self._push_phase != phase
            or self._push_operation_id != operation_id
        ):
            return
        control = self.query_one(selector, Widget)
        if any(
            isinstance(node, Widget) and not node.display
            for node in control.ancestors_with_self
        ):
            return
        control.focus()

    def render_commit_form(self, projection: CommitDraftProjection) -> None:
        """Render the literal binding-scoped draft and its inline errors."""
        self._active_commit_draft = projection
        if self._going_away():
            self._commit_phase = "form"
            return
        branch = _branch_for_display(projection.branch)
        self.query_one(
            "#file-notes-git-commit-form-meta",
            Static,
        ).update(
            f"Branch: {branch} · "
            f"{_session_note_count(projection.staged_note_count)} staged"
        )
        subject = self.query_one("#file-notes-git-commit-subject", Input)
        body = self.query_one("#file-notes-git-commit-body-input", TextArea)
        subject.value = projection.subject
        body.load_text(projection.body)
        form_error = self.query_one(
            "#file-notes-git-commit-form-error",
            Static,
        )
        form_error.update(projection.form_error or "")
        form_error.display = projection.form_error is not None
        self._render_commit_form_error(
            "#file-notes-git-commit-subject-error",
            subject,
            projection.subject_error,
        )
        self._render_commit_form_error(
            "#file-notes-git-commit-body-error",
            body,
            projection.body_error,
        )
        self._show_commit_phase("form")
        if projection.body_error is not None:
            target_selector = "#file-notes-git-commit-body-input"
        elif projection.subject_error is not None:
            target_selector = "#file-notes-git-commit-subject"
        elif projection.form_error is not None:
            target_selector = "#file-notes-git-commit-review"
        else:
            target_selector = "#file-notes-git-commit-subject"
        self._focus_commit_control(target_selector)

    def _render_commit_form_error(
        self,
        selector: str,
        field: Widget,
        detail: str | None,
    ) -> None:
        error = self.query_one(selector, Static)
        error.update(detail or "")
        error.display = detail is not None
        field.set_class(detail is not None, "-invalid")

    def render_commit_checking(self) -> None:
        """Render cancelable read-only preflight progress."""
        if self._going_away():
            self._commit_phase = "checking"
            return
        self.query_one(
            "#file-notes-git-commit-checking-copy",
            Static,
        ).update("Checking commit...")
        self._show_commit_phase("checking")
        self._focus_commit_control("#file-notes-git-commit-cancel")

    def render_commit_review(
        self,
        projection: CommitPanelReviewProjection,
    ) -> None:
        """Render one immutable, literal review without owning its authority."""
        self._commit_review = projection
        self._commit_notes = projection.included_notes
        self._commit_included_expanded = False
        self._commit_diff_expanded = False
        if self._going_away():
            self._commit_phase = "review"
            return
        # TASK-34000.30 (N-36): the workspace loads this review's staged diff
        # and fills the collapsed disclosure (``render_commit_review_diff``).
        self.query_one("#file-notes-git-commit-review-diff", TextArea).load_text(
            "Loading the staged diff…"
        )
        self.query_one(
            "#file-notes-git-commit-review-diff-toggle", Button
        ).label = "Show staged diff"
        review = projection.review
        repository = projection.repository
        branch = _branch_for_display(review.branch)
        self.query_one(
            "#file-notes-git-commit-review-repository",
            Static,
        ).update(
            f"Repository: {_repository_path_for_display(repository.worktree_root)}"
        )
        self.query_one(
            "#file-notes-git-commit-review-branch",
            Static,
        ).update(f"Branch: {branch} · Parent: {review.old_commit}")
        self.query_one(
            "#file-notes-git-commit-review-message",
            Static,
        ).update(review.message)

        identities = review.identity_display
        primary_label, primary_value = identities[0]
        primary = self.query_one(
            "#file-notes-git-commit-review-identity-primary",
            Static,
        )
        primary.update(f"{primary_label}: {primary_value}")
        secondary = self.query_one(
            "#file-notes-git-commit-review-identity-secondary",
            Static,
        )
        if len(identities) > 1:
            secondary_label, secondary_value = identities[1]
            secondary.update(f"{secondary_label}: {secondary_value}")
            secondary.display = True
        else:
            secondary.update("")
            secondary.display = False

        count = review.included_note_count
        self.query_one(
            "#file-notes-git-commit-review-promise",
            Static,
        ).update(
            f"{_session_note_count(count)} will be committed; "
            "unrelated changes untouched"
        )
        self.query_one(
            "#file-notes-git-commit-review-scope",
            Static,
        ).update(
            "No unrelated staged content will be committed; "
            "Chatbook will select no unrelated worktree paths"
        )
        counts = " · ".join(
            f"{label} {amount}" for label, amount in projection.change_counts
        )
        self.query_one(
            "#file-notes-git-commit-review-change-counts",
            Static,
        ).update(f"Changes: {counts}")
        hook_copy = (
            "Git hooks will not run"
            if review.hooks_bypassed
            else "Git hook behavior is not confirmed"
        )
        signing_copy = (
            "Commit will be unsigned"
            if review.unsigned
            else "Commit signing is not confirmed"
        )
        self.query_one(
            "#file-notes-git-commit-review-policy",
            Static,
        ).update(f"Commit policy: {hook_copy} · {signing_copy}")
        self.query_one(
            "#file-notes-git-commit-review-complete-state",
            Static,
        ).update(
            "Included notes use their complete staged file state, "
            "not only edits made in Chatbook"
        )
        self.query_one(
            "#file-notes-git-commit-review-recovery",
            Static,
        ).update(
            "Edit message or cancel before the commit starts. If the result "
            "is uncertain, Check again verifies without retrying."
        )
        self.query_one(
            "#file-notes-git-commit-review-worktree-identity",
            Static,
        ).update(
            "Worktree identity: "
            f"{_filesystem_identity_summary(repository.worktree_identity)}"
        )
        self.query_one(
            "#file-notes-git-commit-review-git-directory",
            Static,
        ).update(
            "Git directory: "
            f"{_repository_path_for_display(repository.git_dir)} · identity "
            f"{_filesystem_identity_summary(repository.git_dir_identity)}"
        )
        self.query_one(
            "#file-notes-git-commit-review-git-common-directory",
            Static,
        ).update(
            "Git common directory: "
            f"{_repository_path_for_display(repository.git_common_dir)} "
            "· identity "
            f"{_filesystem_identity_summary(repository.git_common_dir_identity)}"
        )
        self.query_one(
            "#file-notes-git-commit-review-technical",
            Collapsible,
        ).collapsed = True

        disclosure = self.query_one(
            "#file-notes-git-commit-included-toggle",
            Button,
        )
        disclosure.label = f"Show included notes ({count})"
        self._replace_commit_review_notes()
        self._show_commit_phase("review")
        self._focus_commit_control("#file-notes-git-commit-edit")

    def render_commit_confirming(self) -> None:
        """Render cancelable final checking before the commit child starts."""
        if self._going_away():
            self._commit_phase = "confirming"
            return
        self.query_one(
            "#file-notes-git-commit-checking-copy",
            Static,
        ).update("Checking commit...")
        self._show_commit_phase("confirming")
        self._focus_commit_control("#file-notes-git-commit-cancel")

    def render_commit_executing(
        self,
        projection: CommitExecutionProjection,
    ) -> None:
        """Render non-cancelable branch mutation progress."""
        if self._going_away():
            self._commit_phase = "executing"
            return
        self.query_one(
            "#file-notes-git-commit-execution-title",
            Static,
        ).update(f"Committing {_session_note_count(projection.staged_note_count)}...")
        self.query_one(
            "#file-notes-git-commit-execution-detail",
            Static,
        ).update("Git is updating the branch; cancellation is unavailable.")
        self._show_commit_phase("executing")

    def render_commit_recovery_checking(self) -> None:
        """Render non-cancelable proof-only recovery without implying a commit."""
        if self._going_away():
            self._commit_phase = "executing"
            return
        self.query_one(
            "#file-notes-git-commit-execution-title",
            Static,
        ).update("Checking the retained commit attempt...")
        self.query_one(
            "#file-notes-git-commit-execution-detail",
            Static,
        ).update("No new commit will be started.")
        self._show_commit_phase("executing")

    def render_commit_result(
        self,
        projection: CommitResultProjection,
    ) -> None:
        """Render a complete typed outcome without fixed-region elision."""
        self._commit_result = projection
        if self._going_away():
            self._commit_phase = "result"
            return
        outcome = projection.outcome
        state_labels = {
            "cancelled": "Cancelled",
            "blocked": "Blocked",
            "succeeded": "Succeeded",
            "failed_unchanged": "Failed unchanged",
            "uncertain": "Uncertain",
        }
        self.query_one(
            "#file-notes-git-commit-result-state",
            Static,
        ).update(state_labels[outcome.state])
        self.query_one(
            "#file-notes-git-commit-result-message",
            Static,
        ).update(outcome.message)
        qualification = self.query_one(
            "#file-notes-git-commit-result-qualification",
            Static,
        )
        qualification.update(outcome.qualification or "")
        qualification.display = outcome.qualification is not None
        recovery_unavailable = (
            outcome.state == "uncertain"
            and projection.recovery is not None
            and not projection.recovery.can_check_again
        )
        recovery_reason = self.query_one(
            "#file-notes-git-commit-check-again-reason",
            Static,
        )
        recovery_reason.update(
            (
                "Check again performs a proof-only recheck and never starts "
                "a new commit. If the exact Git child is still settling or "
                "Git has a relevant lock or operation, the result remains "
                "uncertain."
            )
            if recovery_unavailable
            else ""
        )
        recovery_reason.display = recovery_unavailable
        self._show_commit_phase("result")
        if outcome.state in {"blocked", "failed_unchanged"}:
            self._focus_commit_control("#file-notes-git-commit-edit")
        elif outcome.state == "uncertain" and projection.recovery is not None:
            self._focus_commit_control("#file-notes-git-commit-check-again")

    def return_to_commit_list(
        self,
        *,
        preferred_group_id: int | None = None,
        restore_entry_focus: bool = False,
    ) -> None:
        """Leave a retained result/workflow and focus a stable list target."""
        self._commit_review = None
        self._commit_result = None
        self._commit_notes = ()
        self._commit_included_expanded = False
        if self._going_away():  # focus requests below are DOM work too
            self._commit_phase = "list"
            return
        self._commit_list_focus_pending = True
        self._commit_list_preferred_group_id = preferred_group_id
        self._commit_list_focus_selector = None
        if restore_entry_focus:
            active = self._active_commit_draft
            entry_focus = self._commit_entry_focus
            if (
                active is not None
                and entry_focus is not None
                and entry_focus[0] == active.binding_key
            ):
                self._commit_list_focus_selector = entry_focus[1]
            self._commit_entry_focus = None
        self._show_commit_phase("list")
        if not self._replacing_rows:
            self._settle_commit_list_focus()

    def invalidate_commit_binding(self) -> None:
        """Discard both binding-scoped projections and leave the workflow."""
        self._commit_availability = None
        self._active_commit_draft = None
        self._commit_entry_focus = None
        self._sync_commit_availability()
        self.return_to_commit_list()

    def _show_commit_phase(self, phase: CommitPanelPhase) -> None:
        """Switch between retained list and workflow surfaces without remount."""
        self._commit_phase = phase
        self._sync_workflow_surfaces()

        phase_selectors = {
            "form": "#file-notes-git-commit-form",
            "checking": "#file-notes-git-commit-checking",
            "confirming": "#file-notes-git-commit-checking",
            "review": "#file-notes-git-commit-review-surface",
            "executing": "#file-notes-git-commit-execution",
            "result": "#file-notes-git-commit-result",
        }
        visible_selector = phase_selectors.get(phase)
        for widget in self.query(".file-notes-git-commit-phase"):
            widget.display = (
                visible_selector is not None and f"#{widget.id}" == visible_selector
            )

        disclosure = self.query_one(
            "#file-notes-git-commit-included-toggle",
            Button,
        )
        included = self.query_one(
            "#file-notes-git-commit-included-notes",
            ListView,
        )
        selected = self.query_one(
            "#file-notes-git-commit-included-selected",
            Static,
        )
        disclosure.display = phase == "review"
        included.display = phase == "review" and self._commit_included_expanded
        selected.display = included.display and bool(self._commit_notes)
        diff_toggle = self.query_one(
            "#file-notes-git-commit-review-diff-toggle",
            Button,
        )
        diff_view = self.query_one("#file-notes-git-commit-review-diff", TextArea)
        diff_toggle.display = phase == "review"
        diff_view.display = phase == "review" and self._commit_diff_expanded

        visible_footer: tuple[str, ...]
        if phase == "form":
            visible_footer = (
                "#file-notes-git-commit-cancel",
                "#file-notes-git-commit-review",
            )
        elif phase in {"checking", "confirming"}:
            visible_footer = ("#file-notes-git-commit-cancel",)
        elif phase == "review":
            visible_footer = (
                "#file-notes-git-commit-edit",
                "#file-notes-git-commit-cancel",
                "#file-notes-git-commit-confirm",
            )
        elif (
            phase == "result"
            and self._commit_result is not None
            and self._commit_result.outcome.state in {"blocked", "failed_unchanged"}
        ):
            visible_footer = (
                "#file-notes-git-commit-edit",
                "#file-notes-git-commit-cancel",
            )
        elif (
            phase == "result"
            and self._commit_result is not None
            and self._commit_result.outcome.state == "uncertain"
        ):
            visible_footer = ("#file-notes-git-commit-check-again",)
        else:
            visible_footer = ()
        self._set_commit_footer_buttons(visible_footer)
        self._sync_commit_footer_layout(self.content_region.width or self.size.width)
        self.call_after_refresh(self._sync_commit_body_height)

    def _sync_commit_body_height(self) -> None:
        """Cap the commit scroll at the phase it is showing.

        task-32615 AC#1, and the same defect ``_sync_row_list_height`` fixed
        one surface over: the ``1fr`` scroll takes every spare row of the
        pane, so Cancel/Review painted at row 48 under fields that ended at
        row 27 -- twenty blank rows between an action and the thing it acts
        on, at 235x52 (B caps 42-44). The ``1fr`` stays, because it is what
        lets the scroll SHRINK on a short pane and keeps the footer on
        screen; the ceiling is the visible phase's own settled height, which
        Textual leaves at its content height whatever the scroll is capped
        to. Deferred one refresh because the phase's display was only just
        switched -- its region is still the previous phase's.
        """
        if not self.is_mounted or self._going_away():
            return
        try:
            body = self.query_one("#file-notes-git-commit-body", _WorkflowScroll)
        except NoMatches:
            return
        phase = next(
            (
                widget
                for widget in body.query(".file-notes-git-commit-phase")
                if widget.display
            ),
            None,
        )
        body.styles.max_height = (
            max(phase.outer_size.height, 1) if phase is not None else None
        )

    def _set_commit_footer_buttons(
        self,
        visible_selectors: tuple[str, ...],
    ) -> None:
        for button in self.query_one("#file-notes-git-commit-footer").query(Button):
            selector = f"#{button.id}"
            button.display = selector in visible_selectors
            button.disabled = False
        if (
            "#file-notes-git-commit-check-again" in visible_selectors
            and self._commit_result is not None
        ):
            recovery = self._commit_result.recovery
            self.query_one(
                "#file-notes-git-commit-check-again",
                Button,
            ).disabled = recovery is None
        self._sync_disabled_action_presentation()

    def _going_away(self) -> bool:
        """Quit's `App._exit` fence, or a removal (it prunes the children first)."""
        return not self.is_attached or self._pruning

    def _focus_commit_control(self, selector: str) -> None:
        self.call_after_refresh(
            partial(
                self._focus_commit_control_if_current,
                self._commit_phase,
                selector,
            )
        )

    def _focus_commit_control_if_current(
        self,
        phase: CommitPanelPhase,
        selector: str,
    ) -> None:
        """Ignore deferred focus after its workflow phase became stale."""
        if self._commit_phase != phase or self._going_away():
            return
        control = self.query_one(selector, Widget)
        if any(
            isinstance(node, Widget) and not node.display
            for node in control.ancestors_with_self
        ):
            return
        control.focus()

    def _replace_commit_review_notes(self) -> None:
        self._commit_note_render_generation += 1
        generation = self._commit_note_render_generation
        notes = self._commit_notes
        self.run_worker(
            partial(
                self._render_commit_review_notes,
                generation,
                notes,
            ),
            name="file-notes-git-render-commit-notes",
            group="file-notes-git-render-commit-notes",
            exclusive=True,
        )

    async def _render_commit_review_notes(
        self,
        generation: int,
        notes: tuple[CommitReviewNoteProjection, ...],
    ) -> None:
        # Worker body, exit_on_error=True: a raise exits the app. "Too late" is a
        # no-op: a missing subtree (TASK-32800.5), or a newer generation or
        # `_going_away()` after an await (TASK-36527).
        found = self.query("#file-notes-git-commit-included-notes")
        if not found:
            return
        list_view = found.first(ListView)
        await list_view.clear()
        if generation != self._commit_note_render_generation or self._going_away():
            return
        await list_view.extend(_CommitIncludedNoteListItem(note) for note in notes)
        if generation != self._commit_note_render_generation or self._going_away():
            return
        list_view.index = 0 if notes else None
        self._update_commit_included_selection()

    def _update_commit_included_selection(self) -> None:
        selected = self.query_one(
            "#file-notes-git-commit-included-selected",
            Static,
        )
        list_view = self.query_one(
            "#file-notes-git-commit-included-notes",
            ListView,
        )
        index = list_view.index
        if index is None or not 0 <= index < len(self._commit_notes):
            selected.update("")
            selected.display = False
            return
        note = self._commit_notes[index]
        path = _repository_path_for_display(note.display_path)
        selected.update(f"{note.change_type}: {path}")
        selected.display = (
            self._commit_phase == "review" and self._commit_included_expanded
        )

    def render_status(
        self,
        status: SessionGitStatus,
        *,
        retain_rows: bool = False,
    ) -> None:
        """Render one immutable owner-published status result.

        Args:
            status: Owner-published status to project.
            retain_rows: Whether the caller has proved that stale or failed
                status still belongs to the currently trusted authority.
        """
        prior_group_id = self._selected_group_id
        # task-32248 AC#1: the panel advertises "Up/Down select · Tab
        # actions · Enter run" and then, after Trust, left focus on
        # Refresh (the trust button hides and `_repair_hidden_focus`
        # rescues focus onto it) -- so Down did nothing, Tab reached the
        # list, and Enter ran nothing. The status list is the only
        # actionable thing on this panel, so the FIRST ready status
        # focuses it. Only the first: a Refresh or a post-stage
        # re-render must not yank focus off whatever the user is on.
        was_ready = self._status_ready
        authority_available = status.repository is not None
        self._trusted = authority_available
        self._trust_available = False
        self._status_ready = status.state == "ready" and authority_available
        self._mutating = False
        if not authority_available:
            repository_text = "Repository: unavailable"
        else:
            assert status.repository is not None
            repository_text = (
                "Repository: "
                f"{_repository_path_for_display(status.repository.worktree_root)}"
                f" · {self._head_label(status.head)}"
            )
        self._set_repository_text(repository_text)

        if self._status_ready:
            self._rows = status.rows
            if not was_ready and status.rows and self._focus_is_inside():
                self._entry_focus_pending = True
                self._entry_focus_anchor = self.screen.focused
            self._replace_rows(prior_group_id)
            stage_count = sum(row.stage_eligible for row in self._rows)
            unstage_count = sum(row.unstage_eligible for row in self._rows)
            self.set_current_status(
                "Status: CURRENT · READY — "
                f"{stage_count} can be staged · "
                f"{unstage_count} can be unstaged."
            )
        elif authority_available and status.state in {"stale", "error"} and retain_rows:
            if status.rows:
                self._rows = status.rows
            self._replace_rows(prior_group_id)
            token = "STALE" if status.state == "stale" else "STALE · ERROR"
            detail = status.message or (
                "Session notes changed; Refresh before staging."
                if status.state == "stale"
                else "Git status failed. Retry Refresh."
            )
            self.set_current_status(
                f"Status: {token} — {detail}",
                complete=True,
            )
        else:
            self.clear_commit_availability()
            self._clear_rows()
            if not authority_available or status.state == "unavailable":
                detail = status.message or "Restore Git, then Refresh."
                self.set_current_status(
                    f"Status: UNAVAILABLE — {detail}",
                    complete=True,
                )
                self.clear_last_action()
            elif status.state == "stale":
                detail = (
                    status.message or "Session notes changed; Refresh before staging."
                )
                self.set_current_status(
                    f"Status: STALE — {detail}",
                    complete=True,
                )
            elif status.state == "error":
                detail = status.message or "Git status failed. Retry Refresh."
                self.set_current_status(
                    f"Status: STALE · ERROR — {detail}",
                    complete=True,
                )

        self._sync_empty_state()
        self._update_actions()

    def render_untrusted(self, repository_path: str) -> None:
        """Render the pre-trust state without implying status was executed."""
        self._trusted = False
        self._trust_available = True
        self._status_ready = False
        self._mutating = False
        self.clear_commit_availability()
        self._clear_rows()
        self.clear_last_action()
        self._set_repository_text(
            f"Repository: {_repository_path_for_display(repository_path)}"
        )
        self.set_current_status(
            "Status: TRUST REQUIRED — Trust this repository to check "
            "current session notes.",
            complete=True,
        )
        self._sync_empty_state()
        self._update_actions()

    def render_checking(
        self,
        repository_path: str,
        *,
        retain_rows: bool = False,
    ) -> None:
        """Render status checking with only explicitly authorized old rows.

        Args:
            repository_path: Worktree path to display while checking status.
            retain_rows: Whether the caller has proved previously rendered rows
                still belong to the current trusted repository authority.
        """
        self._trusted = True
        self._trust_available = False
        self._status_ready = False
        self._mutating = False
        self.clear_commit_availability()
        if not retain_rows:
            self._clear_rows()
        self._set_repository_text(
            f"Repository: {_repository_path_for_display(repository_path)}"
        )
        self.set_current_status("Status: CHECKING — Checking current session notes…")
        self._sync_empty_state()
        self._update_actions()

    def set_mutating(self, active: bool, detail: str = "") -> None:
        """Render transient mutation state without owning its lifecycle."""
        self._mutating = active
        if active:
            status = "Status: UPDATING INDEX"
            if detail:
                status += f" · {detail}"
            self.set_current_status(
                status + ". Actions are unavailable until this operation finishes."
            )
        elif detail:
            self.set_current_status(detail)
        self._sync_commit_availability()
        self._sync_push_availability()
        self._update_actions()

    def set_current_status(self, detail: str, *, complete: bool = False) -> None:
        """Set repository freshness/recovery without changing last action.

        Args:
            detail: Status copy to render.
            complete: Preserve the complete copy instead of fitting two lines.
        """
        self._current_status_text = detail
        self._current_status_complete = complete
        self._fit_fixed_regions()

    def set_last_action(self, detail: str, *, complete: bool = False) -> None:
        """Set the latest action result independently of current freshness.

        Args:
            detail: Latest-action copy to render.
            complete: Preserve the complete copy instead of fitting two lines.
        """
        self._last_action_text = detail
        self._last_action_complete = complete
        if self._going_away():
            return
        widget = self.query_one("#file-notes-git-action-status", Static)
        self._fit_fixed_regions()
        widget.display = bool(detail)

    def clear_last_action(self) -> None:
        """Clear an obsolete latest-action presentation."""
        self._last_action_text = ""
        self._last_action_complete = False
        if self._going_away():
            return
        widget = self.query_one("#file-notes-git-action-status", Static)
        self._fit_fixed_regions()
        widget.display = False

    def set_action_status(self, detail: str) -> None:
        """Compatibility alias for the latest workspace-owned action result."""
        self.set_last_action(detail)

    def render_unavailable(self, detail: str) -> None:
        """Render a non-trustable discovery failure with Back as recovery."""
        self._trusted = False
        self._trust_available = False
        self._status_ready = False
        self._mutating = False
        self.clear_commit_availability()
        self._clear_rows()
        self.clear_last_action()
        self._set_repository_text("Repository: unavailable")
        self.set_current_status(
            f"Status: UNAVAILABLE — {detail}",
            complete=True,
        )
        self._sync_empty_state()
        self._update_actions()

    def mark_stale(
        self,
        detail: str = "Session notes changed; Refresh before staging.",
        *,
        retain_rows: bool = False,
        error: bool = False,
    ) -> None:
        """Disable mutations, retaining rows only under caller-proved authority."""
        self._status_ready = False
        self._mutating = False
        self.clear_commit_availability()
        if not retain_rows:
            self._clear_rows()
        token = "STALE · ERROR" if error else "STALE"
        self.set_current_status(
            f"Status: {token} — {detail}",
            complete=True,
        )
        self._sync_empty_state()
        self._update_actions()

    def _clear_rows(self) -> None:
        """Invalidate row presentation before scheduling the real list clear."""
        self._rows = ()
        self._selected_group_id = None
        self._replace_rows(None)

    def _sync_empty_state(self) -> None:
        if self._going_away():
            return
        ready_empty = not self._replacing_rows and self._status_ready and not self._rows
        self.query_one("#file-notes-git-empty", Static).display = ready_empty
        self.query_one("#file-notes-git-rows", ListView).display = (
            bool(self._rows) and not self._replacing_rows
        )
        self._sync_row_list_height()

    def _sync_row_list_height(self) -> None:
        """Cap the row list at its own content, and at six rows.

        task-32248 AC#3. Without a ceiling the `1fr` list takes every spare
        row of the surface and the actions it feeds render at the pane
        floor. Without the `1fr` it cannot shrink, and on a 40x20 pane the
        status line falls off the bottom. So: `1fr` for the shrink, this
        for the growth. Six rows because past that the bulk actions are the
        right tool anyway.
        """
        rows = max(1, len(self._rows))
        self.query_one("#file-notes-git-rows", ListView).styles.max_height = min(
            rows * _ROW_CELLS, _ROW_LIST_MAX_CELLS
        )

    def _settle_commit_list_focus(self) -> None:
        """Focus a requested row only after its mounted generation settles."""
        if (
            not self._commit_list_focus_pending
            or self._commit_phase != "list"
            or self._replacing_rows
        ):
            return
        self._commit_list_focus_pending = False
        list_view = self.query_one("#file-notes-git-rows", ListView)
        focus_selector = self._commit_list_focus_selector
        self._commit_list_focus_selector = None
        if focus_selector is not None:
            target = self.query_one(focus_selector)
            if (
                target.can_focus
                and not getattr(target, "disabled", False)
                and all(
                    not isinstance(node, Widget) or node.display
                    for node in target.ancestors_with_self
                )
            ):
                self.screen.set_focus(target, scroll_visible=False)
                self._commit_list_preferred_group_id = None
                return
        group_ids = tuple(row.group_id for row in self._rows)
        preferred_group_id = self._commit_list_preferred_group_id
        target_group_id = (
            preferred_group_id
            if preferred_group_id in group_ids
            else (group_ids[0] if group_ids else None)
        )
        self._commit_list_preferred_group_id = None
        if target_group_id is None:
            self._selected_group_id = None
            self._update_actions()
            self.screen.set_focus(
                self.query_one("#file-notes-git-back", Button),
                scroll_visible=False,
            )
            return
        self._selected_group_id = target_group_id
        list_view.index = group_ids.index(target_group_id)
        self._update_actions()
        self.screen.set_focus(list_view, scroll_visible=False)

    def _replace_rows(self, prior_group_id: int | None) -> None:
        rows = self._rows
        group_ids = tuple(row.group_id for row in rows)
        if prior_group_id in group_ids:
            self._selected_group_id = prior_group_id
        elif group_ids:
            self._selected_group_id = group_ids[0]
        else:
            self._selected_group_id = None
        self._row_render_generation += 1
        generation = self._row_render_generation
        group_id = self._selected_group_id
        self._replacing_rows = True
        if self._going_away():
            return
        self.query_one("#file-notes-git-rows", ListView).display = False
        self.run_worker(
            partial(
                self._render_rows,
                generation,
                group_id,
                rows,
            ),
            name="file-notes-git-render-rows",
            group="file-notes-git-render-rows",
            exclusive=True,
        )

    async def _render_rows(
        self,
        generation: int,
        group_id: int | None,
        rows: tuple[SessionGitRow, ...],
    ) -> None:
        # Worker body, exit_on_error=True: a raise exits the app. TASK-32800.5
        # guards the lookup; TASK-36527 each step after an await (`_going_away`).
        found = self.query("#file-notes-git-rows")
        if not found:
            return
        list_view = found.first(ListView)
        try:
            await list_view.clear()
            if generation != self._row_render_generation or self._going_away():
                return
            await list_view.extend(_SessionGitListItem(row) for row in rows)
            if generation != self._row_render_generation:
                return
            group_ids = tuple(row.group_id for row in rows)
            list_view.index = (
                group_ids.index(group_id)
                if group_id is not None and group_id in group_ids
                else None
            )
            self._selected_group_id = group_id
        finally:
            if generation == self._row_render_generation and not self._going_away():
                self._replacing_rows = False
                self._sync_empty_state()
                self._update_actions()
                if self._entry_focus_pending:
                    self._entry_focus_pending = False
                    anchor = self._entry_focus_anchor
                    self._entry_focus_anchor = None
                    # Checked HERE, and by IDENTITY: this runs on the far
                    # side of a worker, and any focus move during the mount
                    # -- to the editor, or to another control in this panel
                    # -- was the user's. Only an untouched focus is still
                    # ours to place.
                    if self._entry_focus_is_still_ours(anchor):
                        self._commit_list_focus_pending = True
                if self._commit_list_focus_pending:
                    self._settle_commit_list_focus()

    @staticmethod
    def _head_label(head: HeadIdentity | None) -> str:
        if head is None:
            return "HEAD unavailable"
        if head.kind == "detached":
            object_id = head.object_id or "unknown"
            return f"Detached HEAD {object_id[:12]}"
        if head.kind == "unborn":
            return f"Branch: {_branch_for_display(head.branch or 'unborn')} (unborn)"
        return f"Branch: {_branch_for_display(head.branch or 'unknown')}"

    def _selected_row(self) -> SessionGitRow | None:
        return next(
            (row for row in self._rows if row.group_id == self._selected_group_id),
            None,
        )

    def _update_actions(self) -> None:
        if not self.is_mounted or self._going_away():
            return
        focused = self.screen.focused
        back = self.query_one("#file-notes-git-back", Button)
        trust = self.query_one("#file-notes-git-trust", Button)
        refresh = self.query_one("#file-notes-git-refresh", Button)
        stage_selected = self.query_one(
            "#file-notes-git-stage-selected",
            Button,
        )
        unstage_selected = self.query_one(
            "#file-notes-git-unstage-selected",
            Button,
        )
        view_diff = self.query_one("#file-notes-git-view-diff-selected", Button)
        view_diff_reason = self.query_one(
            "#file-notes-git-view-diff-reason",
            _FixedRegionLine,
        )
        selected_actions = self.query_one("#file-notes-git-selected-actions")
        bulk_toggle = self.query_one("#file-notes-git-bulk-toggle", Button)
        bulk_actions = self.query_one("#file-notes-git-bulk-actions")
        stage_all = self.query_one("#file-notes-git-stage-all", Button)
        unstage_all = self.query_one("#file-notes-git-unstage-all", Button)
        selected_note = self.query_one(
            "#file-notes-git-selected-note",
            Static,
        )

        trust.display = self._trust_available and not self._trusted
        refresh.display = self._trusted
        refresh.disabled = self._mutating
        selected = self._selected_row()
        if selected is None:
            self._selected_note_text = ""
            self._fit_fixed_regions()
            selected_note.display = False
        else:
            self._selected_note_text = (
                f"Selected note: {_group_path_for_display(selected)}"
            )
            self._fit_fixed_regions()
            selected_note.display = True
        can_mutate = (
            self._status_ready and not self._mutating and not self._replacing_rows
        )
        show_stage = (
            self._trusted and selected is not None and selected.stage_action is not None
        )
        stage_selected.display = show_stage
        stage_selected.disabled = not can_mutate
        if selected is not None and selected.stage_action == "stage_update":
            stage_selected.label = "Stage update"
        else:
            stage_selected.label = "Stage"
        show_unstage = (
            self._trusted
            and selected is not None
            and selected.stage_action is None
            and selected.unstage_eligible
        )
        unstage_selected.display = show_unstage
        unstage_selected.label = "Unstage"
        unstage_selected.disabled = not can_mutate
        # TASK-34000.30 (N-36): any row with a staged or unstaged change can
        # be read as a diff, once its rows are current and no Stage/Unstage
        # is changing the index under it (review M2).
        show_diff = (
            self._trusted
            and selected is not None
            and selected.state in _DIFF_SIDES_BY_ROW_STATE
        )
        view_diff.display = show_diff
        view_diff.disabled = (
            not self._status_ready or self._replacing_rows or self._mutating
        )
        selected_actions.display = show_stage or show_unstage or show_diff
        # Ruling R4: a row Git cannot diff says why where View diff would be.
        diff_blocked = (
            self._trusted
            and selected is not None
            and selected.state in _DIFF_UNAVAILABLE_ROW_STATES
        )
        view_diff_reason.show_copy(
            "Diff unavailable — "
            f"{selected.disabled_reason or 'Git cannot show this path safely'}"
            if diff_blocked and selected is not None
            else "",
            complete=False,
            fallback_width=self.content_region.width,
        )
        view_diff_reason.display = diff_blocked
        stage_count = sum(row.stage_eligible for row in self._rows)
        unstage_count = sum(row.unstage_eligible for row in self._rows)
        stage_all.label = f"Stage all ({stage_count})"
        unstage_all.label = f"Unstage all ({unstage_count})"
        bulk_available = self._trusted and (stage_count > 0 or unstage_count > 0)
        if focused is not None and (
            (
                not (show_stage or show_unstage)
                and focused in {stage_selected, unstage_selected}
            )
            or (not show_diff and focused is view_diff)
            or (
                not bulk_available
                and (focused is bulk_toggle or focused in {stage_all, unstage_all})
            )
        ):
            if self._trust_available and trust.display:
                target = trust
            elif refresh.display and not refresh.disabled:
                target = refresh
            else:
                target = back
            self._repair_focus_to(target)
            self.call_after_refresh(partial(self._settle_action_focus, target))
            focused = target
        if not bulk_available:
            self._bulk_actions_expanded = False
        action_counts = []
        if stage_count:
            action_counts.append(f"{stage_count} stage")
        if unstage_count:
            action_counts.append(f"{unstage_count} unstage")
        toggle_verb = "Hide" if self._bulk_actions_expanded else "Show"
        bulk_toggle.label = f"{toggle_verb} bulk · {' · '.join(action_counts)}"
        bulk_toggle.display = bulk_available
        bulk_actions.display = bulk_available and self._bulk_actions_expanded
        stage_all.display = bulk_actions.display and stage_count > 0
        unstage_all.display = bulk_actions.display and unstage_count > 0
        stage_all.disabled = not (can_mutate and stage_count > 0)
        unstage_all.disabled = not (can_mutate and unstage_count > 0)
        self._sync_disabled_action_presentation()
        self._sync_action_layout(self.content_region.width)
        self._repair_hidden_focus(focused, back, trust, refresh)

    def _sync_disabled_action_presentation(self) -> None:
        """Mark disabled Session Git actions without relying on color alone."""
        prefix = f"{LIBRARY_DISABLED_ACTION_MARKER} "
        for button in self.query(Button):
            label = str(button.label)
            base_label = label.removeprefix(prefix)
            rendered_label = library_disabled_action_label(
                base_label,
                button.disabled,
            )
            if label != rendered_label:
                button.label = rendered_label

    def _focus_is_inside(self) -> bool:
        """Return whether focus currently sits on this panel.

        Guards ARMING the entry-focus move (task-32248 AC#1): a status
        result that lands while the user is somewhere else entirely must
        not pull focus into Session Git. Consuming the arm is guarded by
        identity instead -- see `_entry_focus_anchor`.
        """
        if self._going_away():
            return False
        focused = self.screen.focused
        return focused is not None and (focused is self or self in focused.ancestors)

    def _entry_focus_is_still_ours(self, anchor: Widget | None) -> bool:
        """Return whether the armed entry focus may still be taken.

        Two ways it is still ours, and no third (review F1):

        * nothing moved -- the exact widget focus was on when the status
          landed still holds it; or
        * the panel took that widget away AND focus is still in here.
          Trust landing hides the trust button, and Textual moves focus
          itself the moment the focused widget stops being focusable --
          onto this panel's own next control. The user's focus was yanked
          by US, so there is no deliberate choice left to protect. Asked
          HERE and not when the control was hidden, because Textual does
          not guarantee it moves focus inside the same call that flipped
          ``display`` -- and when it did not, AC#1 silently stopped firing
          (measured: 8 of 10 runs). Both halves are load-bearing: pressing
          Edit ALSO hides the anchor (the whole Manage surface goes), and
          that one is the user, which is why the landing place decides.

        Anything else -- the user Tabbed away, pressed Edit, focused
        another control in this panel -- is a focus move we must not undo.
        """
        if anchor is None:
            return False
        if self.screen.focused is anchor:
            return True
        # NOT `Widget.focusable`: it consults `visible` (the `visibility`
        # style) and never `display`, and this panel hides controls with
        # `display`, so a hidden button still reports focusable=True. The
        # ancestors walk is the idiom `_repair_hidden_focus` and
        # `_focus_push_list_control` already use here for exactly this.
        anchor_hidden = any(
            isinstance(node, Widget) and not node.display
            for node in anchor.ancestors_with_self
        )
        # A hidden anchor is not on its own enough: pressing Edit hides the
        # whole Manage surface the anchor sat on, and that IS the user
        # moving focus -- to the editor, outside this panel
        # (`test_deferred_git_row_focus_does_not_steal_retained_editor`).
        # When the panel displaced its own control, the focus it lost lands
        # on this panel's own fallback, which is still in here.
        return anchor_hidden and self._focus_is_inside()

    def _repair_focus_to(self, target: Widget) -> None:
        """Move focus for the PANEL's own reasons, keeping the anchor true.

        Trust landing hides the trust button, and this panel's repair then
        moves focus to Refresh -- but `_repair_hidden_focus` defers that
        while the rows mount, so it lands BETWEEN the entry focus being
        armed and the re-check that consumes it. A repair is not the user
        moving focus, so it must not read as one (review F1): re-point the
        anchor at whatever we just focused.

        Not merely a nicety over ``_entry_focus_is_still_ours``'s
        hidden-anchor branch: re-pointing at a LIVE widget is what keeps a
        user move made AFTER a repair detectable. Left on the hidden one,
        that branch would answer "still ours" for the rest of the mount,
        whatever the user did next.
        """
        self.screen.set_focus(target, scroll_visible=False)
        if self._entry_focus_pending:
            self._entry_focus_anchor = target

    def _settle_action_focus(self, target: Button) -> None:
        """Finish action focus repair without stealing focus outside the panel."""
        if self._going_away():
            return
        focused = self.screen.focused
        if focused is not None and self not in focused.ancestors:
            return
        if target.display and not target.disabled:
            self._repair_focus_to(target)

    def _repair_hidden_focus(
        self,
        focused: Widget | None,
        back: Button,
        trust: Button,
        refresh: Button,
    ) -> None:
        """Move hidden panel focus to one safe, visible recovery control."""
        if focused is None or self not in focused.ancestors:
            return
        # Authorized rows are only hidden while their new generation mounts.
        if self._replacing_rows and self._rows:
            return
        if all(
            not isinstance(node, Widget) or node.display
            for node in focused.ancestors_with_self
        ):
            return

        if self._trust_available and trust.display:
            target = trust
        elif not self._trusted:
            target = back
        elif refresh.display and not refresh.disabled:
            target = refresh
        else:
            target = back
        self._repair_focus_to(target)

    @on(ListView.Highlighted, "#file-notes-git-rows")
    def _row_highlighted(self, event: ListView.Highlighted) -> None:
        item = event.item
        if not self._replacing_rows and isinstance(item, _SessionGitListItem):
            self._selected_group_id = item.row.group_id
            self._update_actions()

    @on(Button.Pressed, "#file-notes-git-bulk-toggle")
    def _toggle_bulk_actions(self) -> None:
        """Expand or collapse the retained bulk Session Git actions."""
        self._bulk_actions_expanded = not self._bulk_actions_expanded
        self._update_actions()

    @on(ListView.Highlighted, "#file-notes-git-commit-included-notes")
    def _commit_note_highlighted(self, _event: ListView.Highlighted) -> None:
        self._update_commit_included_selection()

    @on(Input.Changed, "#file-notes-git-commit-subject")
    def _commit_subject_changed(self, _event: Input.Changed) -> None:
        if self._commit_phase != "form":
            return
        self._publish_commit_draft_change()

    @on(TextArea.Changed, "#file-notes-git-commit-body-input")
    def _commit_body_changed(self, _event: TextArea.Changed) -> None:
        if self._commit_phase != "form":
            return
        self._publish_commit_draft_change()

    def _publish_commit_draft_change(self) -> None:
        projection = self._active_commit_draft
        if projection is None:
            return
        subject = self.query_one(
            "#file-notes-git-commit-subject",
            Input,
        ).value
        body = self.query_one(
            "#file-notes-git-commit-body-input",
            TextArea,
        ).text
        if subject == projection.subject and body == projection.body:
            return
        self._active_commit_draft = replace(
            projection,
            subject=subject,
            body=body,
            form_error=None,
            subject_error=None,
            body_error=None,
        )
        form_error = self.query_one(
            "#file-notes-git-commit-form-error",
            Static,
        )
        form_error.update("")
        form_error.display = False
        self._render_commit_form_error(
            "#file-notes-git-commit-subject-error",
            self.query_one("#file-notes-git-commit-subject", Input),
            None,
        )
        self._render_commit_form_error(
            "#file-notes-git-commit-body-error",
            self.query_one("#file-notes-git-commit-body-input", TextArea),
            None,
        )
        self.post_message(
            self.CommitDraftChanged(
                projection.binding_key,
                subject,
                body,
            )
        )

    @on(Button.Pressed, "#file-notes-git-back")
    def _back_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        self.post_message(self.BackRequested())

    @on(Button.Pressed, "#file-notes-git-refresh")
    def _refresh_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        self.post_message(self.RefreshRequested())

    @on(Button.Pressed, "#file-notes-git-trust")
    def _trust_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        self.post_message(self.TrustRequested())

    @on(Button.Pressed, "#file-notes-git-stage-selected")
    def _stage_selected_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        row = self._selected_row()
        if row is not None and row.stage_eligible:
            self.post_message(self.StageRequested((row.group_id,)))

    @on(Button.Pressed, "#file-notes-git-unstage-selected")
    def _unstage_selected_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        row = self._selected_row()
        if row is not None and row.unstage_eligible:
            self.post_message(self.UnstageRequested((row.group_id,)))

    @on(Button.Pressed, "#file-notes-git-view-diff-selected")
    def _view_diff_selected_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        row = self._selected_row()
        sides = _DIFF_SIDES_BY_ROW_STATE.get(row.state, ()) if row is not None else ()
        if row is not None and sides:
            self.post_message(
                self.DiffRequested(
                    row.group_id, sides, _group_path_for_display(row), row.state
                )
            )

    @on(Button.Pressed, "#file-notes-git-stage-all")
    def _stage_all_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        group_ids = self._eligible_group_ids(
            row for row in self._rows if row.stage_eligible
        )
        if group_ids:
            self.post_message(self.StageRequested(group_ids, bulk=True))

    @on(Button.Pressed, "#file-notes-git-unstage-all")
    def _unstage_all_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        group_ids = self._eligible_group_ids(
            row for row in self._rows if row.unstage_eligible
        )
        if group_ids:
            self.post_message(self.UnstageRequested(group_ids, bulk=True))

    @on(Button.Pressed, "#file-notes-git-commit-staged")
    def _commit_staged_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        projection = self._commit_availability
        if projection is None or projection.staged_note_count == 0:
            return
        focused = self.screen.focused
        list_surface = self.query_one("#file-notes-git-list-surface")
        if (
            focused is not None
            and focused.id is not None
            and focused.can_focus
            and any(node is list_surface for node in focused.ancestors_with_self)
        ):
            self._commit_entry_focus = (
                projection.binding_key,
                f"#{focused.id}",
            )
        else:
            self._commit_entry_focus = None
        self.post_message(self.CommitStagedRequested(projection.binding_key))
        active = self._active_commit_draft
        if active is not None and active.binding_key == projection.binding_key:
            projection = replace(
                projection,
                subject=active.subject,
                body=active.body,
            )
        self.render_commit_form(
            replace(
                projection,
                form_error=None,
                subject_error=None,
                body_error=None,
            )
        )

    @on(Button.Pressed, "#file-notes-git-push-review")
    def _review_push_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        availability = self._push_availability
        if availability is not None:
            self.post_message(self.ReviewPushRequested(availability))

    @on(Button.Pressed, "#file-notes-git-push-review-details")
    def _push_endpoint_details_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        operation_id = self._push_operation_id
        if self._push_phase == "review" and operation_id is not None:
            self.post_message(
                self.PushOperationRequested("endpoint_details", operation_id)
            )

    @on(Button.Pressed, "#file-notes-git-push-back")
    def _back_from_push_review_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        operation_id = self._push_operation_id
        if self._push_phase == "review" and operation_id is not None:
            self.post_message(
                self.PushOperationRequested("back_from_review", operation_id)
            )

    @on(Button.Pressed, "#file-notes-git-push-confirm")
    def _push_reviewed_commit_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        operation_id = self._push_operation_id
        if self._push_phase == "review" and operation_id is not None:
            self.post_message(
                self.PushOperationRequested(
                    "push_reviewed_commit",
                    operation_id,
                )
            )

    @on(Button.Pressed, "#file-notes-git-push-cancel")
    def _cancel_push_check_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        operation_id = self._push_operation_id
        if (
            self._push_phase in {"checking_candidate", "checking_remote"}
            and operation_id is not None
        ):
            self.post_message(self.PushOperationRequested("cancel_check", operation_id))

    @on(Button.Pressed, "#file-notes-git-push-back-to-files")
    def _back_to_files_push_continues_pressed(
        self,
        event: Button.Pressed,
    ) -> None:
        event.stop()
        operation_id = self._push_operation_id
        if (
            self._push_phase in {"checking_uncertain", "pushing"}
            and operation_id is not None
        ):
            self.post_message(
                self.PushOperationRequested("back_to_files", operation_id)
            )

    def _post_push_result_intent(
        self,
        action: PushResultAction,
    ) -> None:
        operation_id = self._push_operation_id
        projection = self._push_result
        if (
            self._push_phase != "result"
            or operation_id is None
            or projection is None
            or (
                action != "back_to_session"
                and (projection.action != action or not projection.action_enabled)
            )
        ):
            return
        self.post_message(self.PushOperationRequested(action, operation_id))

    @on(Button.Pressed, "#file-notes-git-push-back-session")
    def _back_to_push_session_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        self._post_push_result_intent("back_to_session")

    @on(Button.Pressed, "#file-notes-git-push-review-again")
    def _review_push_again_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        self._post_push_result_intent("review_again")

    @on(Button.Pressed, "#file-notes-git-push-check-remote")
    def _check_remote_again_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        self._post_push_result_intent("check_remote_again")

    @on(Button.Pressed, "#file-notes-git-commit-review")
    def _review_commit_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        projection = self._active_commit_draft
        if projection is None or self._commit_phase != "form":
            return
        subject = self.query_one(
            "#file-notes-git-commit-subject",
            Input,
        ).value
        body = self.query_one(
            "#file-notes-git-commit-body-input",
            TextArea,
        ).text
        if not subject.strip():
            projection = replace(
                projection,
                subject=subject,
                body=body,
                form_error=None,
                subject_error="Commit subject is required.",
                body_error=None,
            )
            self.render_commit_form(projection)
            return
        projection = replace(
            projection,
            subject=subject,
            body=body,
            form_error=None,
            subject_error=None,
            body_error=None,
        )
        self._active_commit_draft = projection
        self.post_message(
            self.ReviewCommitRequested(
                projection.binding_key,
                subject,
                body,
            )
        )
        self.render_commit_checking()

    @on(Button.Pressed, "#file-notes-git-commit-edit")
    def _edit_commit_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        self._edit_commit_message()

    def _edit_commit_message(self) -> None:
        projection = self._active_commit_draft
        if projection is None:
            return
        self.render_commit_form(projection)
        self.post_message(self.EditCommitMessageRequested())

    @on(Button.Pressed, "#file-notes-git-commit-cancel")
    def _cancel_commit_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        self._cancel_commit()

    def _cancel_commit(self) -> None:
        from_phase = self._commit_phase
        if from_phase not in {
            "form",
            "checking",
            "review",
            "confirming",
            "result",
        }:
            return
        if from_phase != "confirming":
            self.return_to_commit_list(
                preferred_group_id=self._selected_group_id,
                restore_entry_focus=True,
            )
        self.post_message(self.CancelCommitRequested(from_phase))

    @on(Button.Pressed, "#file-notes-git-commit-confirm")
    def _confirm_commit_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        if self._commit_phase != "review":
            return
        self.post_message(self.ConfirmCommitRequested())
        self.render_commit_confirming()

    @on(Button.Pressed, "#file-notes-git-commit-check-again")
    def _check_commit_again_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        if (
            self._commit_phase == "result"
            and self._commit_result is not None
            and self._commit_result.outcome.state == "uncertain"
            and self._commit_result.recovery is not None
        ):
            self.post_message(self.CheckCommitAgainRequested())

    @on(Button.Pressed, "#file-notes-git-commit-included-toggle")
    def _included_notes_toggled(self, event: Button.Pressed) -> None:
        event.stop()
        if self._commit_phase != "review" or not self._commit_notes:
            return
        self._commit_included_expanded = not self._commit_included_expanded
        button = self.query_one(
            "#file-notes-git-commit-included-toggle",
            Button,
        )
        button.label = (
            "Hide included notes"
            if self._commit_included_expanded
            else f"Show included notes ({len(self._commit_notes)})"
        )
        list_view = self.query_one(
            "#file-notes-git-commit-included-notes",
            ListView,
        )
        list_view.display = self._commit_included_expanded
        if self._commit_included_expanded and list_view.index is None:
            list_view.index = 0
        self._update_commit_included_selection()

    @on(Button.Pressed, "#file-notes-git-commit-review-diff-toggle")
    def _commit_review_diff_toggled(self, event: Button.Pressed) -> None:
        event.stop()
        if self._commit_phase != "review":
            return
        self._commit_diff_expanded = not self._commit_diff_expanded
        event.button.label = (
            "Hide staged diff" if self._commit_diff_expanded else "Show staged diff"
        )
        self.query_one(
            "#file-notes-git-commit-review-diff", TextArea
        ).display = self._commit_diff_expanded
        # The review grew or shrank; the scroll's ceiling follows it.
        self.call_after_refresh(self._sync_commit_body_height)

    def render_commit_review_diff(self, text: str) -> None:
        """Show the reviewed commit's staged diff (TASK-34000.30 N-36).

        ``text`` is already terminal-safe (``session_git_diff_display``); the
        read-only ``TextArea`` paints it as plain text, never as markup.
        """
        if self._going_away() or self._commit_phase != "review":
            return
        self.query_one("#file-notes-git-commit-review-diff", TextArea).load_text(text)

    @staticmethod
    def _eligible_group_ids(rows: Iterable[SessionGitRow]) -> tuple[int, ...]:
        return tuple(row.group_id for row in rows)

    def action_back_to_files(self) -> None:
        """Apply the phase-specific safe Escape behavior."""
        operation_id = self._push_operation_id
        if self._push_phase != "list":
            if operation_id is None:
                return
            if self._push_phase == "review":
                self.post_message(
                    self.PushOperationRequested(
                        "back_from_review",
                        operation_id,
                    )
                )
            elif self._push_phase in {
                "checking_candidate",
                "checking_remote",
            }:
                self.post_message(
                    self.PushOperationRequested("cancel_check", operation_id)
                )
            elif self._push_phase in {"checking_uncertain", "pushing"}:
                self.post_message(
                    self.PushOperationRequested("back_to_files", operation_id)
                )
            elif self._push_phase == "result":
                self._post_push_result_intent("back_to_session")
            return
        if self._commit_phase == "list":
            self.post_message(self.BackRequested())
        elif self._commit_phase in {"form", "checking", "confirming"}:
            self._cancel_commit()
        elif self._commit_phase == "review":
            self._edit_commit_message()
        elif (
            self._commit_phase == "result"
            and self._commit_result is not None
            and self._commit_result.outcome.state in {"blocked", "failed_unchanged"}
        ):
            self._edit_commit_message()


#: Cells ``ConfirmationDialog`` leaves its message: a 60-cell container less
#: its one-cell border either side and its ``padding: 1 2`` (task-32615,
#: measured against the painted Label at 235x52, 100x30 and 60x24 -- the
#: container is a fixed width, so the number does not move with the
#: terminal).
_TRUST_DIALOG_MESSAGE_WIDTH = 54


class SessionGitTrustDialog(ConfirmationDialog):
    """Safe-focus process-only trust prompt for worktree-aware Git commands."""

    def __init__(self, repository_path: str) -> None:
        # task-32615 AC#2: the path is what this prompt asks consent FOR, so
        # it is the one string that may not be elided -- and Textual folded
        # it at whatever column ran out, painting ".../power/vaul" and "t"
        # (B cap 39). Broken at its own separators instead: complete, and
        # every component whole.
        # Folded AFTER the control-character pass, never before: that pass
        # turns a real newline into a literal "\n", so folding first would
        # have its own breaks escaped back out.
        display_path = fold_path_lines(
            _repository_path_for_display(repository_path, markup=True),
            _TRUST_DIALOG_MESSAGE_WIDTH,
        )
        super().__init__(
            title="Trust repository for session changes?",
            message=(
                f"Repository:\n{display_path}\n\n"
                "Trust lasts only for this application process. Git status "
                "and staging may execute configured Git filters, including "
                "arbitrary programs with side effects outside Chatbook.\n\n"
                "Continue only if you trust this repository and its Git "
                "configuration."
            ),
            confirm_label="Trust and check status",
            cancel_label="Cancel",
        )

    def on_mount(self) -> None:
        """Put the safe non-executing choice first in the focus order."""
        self.query_one("#cancel-button", Button).focus()


class PushEndpointDetailsDialog(SafeModalDismissMixin, ModalScreen[None]):
    """Show every sanitized endpoint field in a selectable read-only surface."""

    BINDINGS = [Binding("escape", "request_safe_cancel", "Close", show=False)]
    SAFE_MODAL_CONTENT = "#file-notes-push-endpoint-details-dialog"

    DEFAULT_CSS = """
    PushEndpointDetailsDialog {
        align: center middle;
    }

    #file-notes-push-endpoint-details-dialog {
        width: 76;
        max-width: 95%;
        height: 16;
        max-height: 90%;
        border: round $primary;
        background: $surface;
        padding: 1 2;
    }

    #file-notes-push-endpoint-details-title {
        height: 1;
        text-style: bold;
    }

    #file-notes-push-endpoint-details-text {
        height: 1fr;
        min-height: 4;
        border: round $surface-lighten-1;
        background: $surface-darken-1;
    }

    #file-notes-push-endpoint-details-close {
        width: auto;
        height: 1;
        min-height: 1;
        margin-top: 1;
    }
    """

    def __init__(
        self,
        destination: PushDestinationProjection,
        *,
        restore_focus: bool = True,
    ) -> None:
        super().__init__(id="file-notes-push-endpoint-details-screen")
        self.selectable_details = destination.selectable_details
        self.SAFE_MODAL_RESTORE_FOCUS = restore_focus

    def compose(self) -> ComposeResult:
        with Vertical(id="file-notes-push-endpoint-details-dialog"):
            yield Static(
                "Endpoint Details",
                id="file-notes-push-endpoint-details-title",
                markup=False,
            )
            yield TextArea(
                "\n".join(
                    f"{label}: {value}" for label, value in self.selectable_details
                ),
                id="file-notes-push-endpoint-details-text",
                read_only=True,
                soft_wrap=True,
                tab_behavior="focus",
            )
            yield Button(
                "Close",
                id="file-notes-push-endpoint-details-close",
                compact=True,
            )

    def on_mount(self) -> None:
        self.query_one(
            "#file-notes-push-endpoint-details-text",
            TextArea,
        ).focus()

    def action_close(self) -> None:
        self.dismiss_safe_once(None)

    @on(Button.Pressed, "#file-notes-push-endpoint-details-close")
    def _close_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        self.action_close()


class PushDestinationAuthorizationDialog(SafeModalDismissMixin, ModalScreen[bool]):
    """Authorize first contact with one configured sanitized destination."""

    BINDINGS = [Binding("escape", "request_safe_cancel", "Cancel", show=False)]
    SAFE_MODAL_CONTENT = "#file-notes-push-auth-dialog"

    DEFAULT_CSS = """
    PushDestinationAuthorizationDialog {
        align: center middle;
    }

    #file-notes-push-auth-dialog {
        width: 78;
        max-width: 95%;
        height: 24;
        max-height: 92%;
        border: round $primary;
        background: $surface;
        padding: 1 2;
    }

    #file-notes-push-auth-title {
        height: 1;
        text-style: bold;
        margin-bottom: 1;
    }

    #file-notes-push-auth-copy {
        width: 100%;
        height: auto;
        min-height: 8;
        text-wrap: wrap;
    }

    #file-notes-push-auth-body {
        width: 100%;
        height: 1fr;
        min-height: 4;
        scrollbar-size: 1 1;
    }

    #file-notes-push-auth-body:focus {
        outline: heavy $primary;
    }

    #file-notes-push-auth-actions {
        height: auto;
        min-height: 1;
        margin-top: 1;
    }

    #file-notes-push-auth-actions Button {
        width: auto;
        min-width: 0;
        height: 1;
        min-height: 1;
        padding: 0 1;
        border: none;
    }

    PushDestinationAuthorizationDialog.-compact-actions
    #file-notes-push-auth-actions {
        layout: vertical;
        height: 3;
        min-height: 3;
    }

    PushDestinationAuthorizationDialog.-compact-actions
    #file-notes-push-auth-actions Button {
        width: 1fr;
    }
    """

    def __init__(
        self,
        candidate: PushCandidateProjection,
        authorization: PushAuthorizationProjection,
    ) -> None:
        super().__init__(id="file-notes-push-auth-screen")
        self._candidate = candidate
        self._authorization = authorization
        self._action_required_width: int | None = None

    def compose(self) -> ComposeResult:
        destination = self._authorization.destination
        transport = "HTTPS" if destination.scheme == "https" else "SSH"
        ssh_policy_copy = (
            "SSH uses strict snapshotted host trust, the existing SSH agent "
            "only, and identity files are disabled.\n"
            if destination.scheme == "ssh"
            else ""
        )
        with Container(id="file-notes-push-auth-dialog"):
            yield Static(
                "Authorize configured destination",
                id="file-notes-push-auth-title",
                markup=False,
            )
            with _WorkflowScroll(id="file-notes-push-auth-body"):
                yield Label(
                    (
                        f"Endpoint: {_push_destination_summary(destination)}\n"
                        f"Local branch: {self._candidate.local_branch_ref}\n"
                        f"Full destination ref: {destination.destination_ref}\n"
                        f"Transport: {transport}\n\n"
                        "Scope: authorization lasts only for this application "
                        "process and this exact configured destination.\n"
                        "The existing SSH agent or an approved credential helper may run "
                        "after authorization. Terminal prompts are disabled.\n"
                        f"{ssh_policy_copy}"
                        "This authorization checks the destination and does not push."
                    ),
                    id="file-notes-push-auth-copy",
                    markup=False,
                )
            with Horizontal(id="file-notes-push-auth-actions"):
                yield Button(
                    "Cancel",
                    id="file-notes-push-auth-cancel",
                    compact=True,
                )
                yield Button(
                    "Endpoint Details",
                    id="file-notes-push-auth-details",
                    compact=True,
                )
                yield Button(
                    self._authorization.action_label,
                    id="file-notes-push-auth-confirm",
                    compact=True,
                )

    def on_mount(self) -> None:
        self.query_one("#file-notes-push-auth-cancel", Button).focus()
        self.call_after_refresh(self._sync_action_layout)

    def on_resize(self, _event: Resize) -> None:
        """Stack only when the complete authorization actions cannot fit."""
        self.call_after_refresh(self._sync_action_layout)

    def _sync_action_layout(self) -> None:
        """Preserve wide action order while protecting compact dialog geometry."""
        if not self.is_mounted:
            return
        actions = self.query_one("#file-notes-push-auth-actions")
        buttons = tuple(actions.query(Button))
        if self._action_required_width is None:
            widths = tuple(button.region.width for button in buttons)
            if not widths or any(width <= 0 for width in widths):
                return
            self._action_required_width = sum(widths)
        available = actions.content_region.width
        if available > 0:
            self.set_class(
                self._action_required_width > available,
                "-compact-actions",
            )

    def dismiss(self, result: bool | None = None) -> AwaitComplete:
        """Treat any close path without an affirmative result as decline."""
        return super().dismiss(False if result is None else result)

    async def _perform_safe_cancel(self, *, source: str) -> None:
        """Return the explicit non-authorizing result for generic cancellation."""
        del source
        self.dismiss_safe_once(False)

    def action_decline(self) -> None:
        self.dismiss_safe_once(False)

    @on(Button.Pressed, "#file-notes-push-auth-cancel")
    def _cancel_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        self.action_decline()

    @on(Button.Pressed, "#file-notes-push-auth-confirm")
    def _confirm_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        self.dismiss(True)

    @on(Button.Pressed, "#file-notes-push-auth-details")
    def _details_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        self.app.push_screen(PushEndpointDetailsDialog(self._authorization.destination))
