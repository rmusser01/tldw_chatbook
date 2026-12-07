"""Retained disk-backed File Notes workspace for Library."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Collection, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path, PurePosixPath
from threading import Event, Lock, RLock
from time import monotonic
from typing import TYPE_CHECKING, Any, Literal, Protocol, cast
from uuid import uuid4

from loguru import logger
from rich.cells import cell_len
from rich.text import Text
from textual import on
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.css.query import NoMatches
from textual.events import Hide, Resize
from textual.screen import ModalScreen
from textual.timer import Timer
from textual.widget import Widget
from textual.worker import Worker
from textual.widgets import Button, Input, ListView, OptionList, Static, TextArea, Tree
from textual.widgets.option_list import Option

from tldw_chatbook.config import (
    apply_settings_mutation_to_cli_config,
    get_cli_setting,
    get_user_data_dir,
)
from tldw_chatbook.Library.library_browse_location import (
    browse_start_directory,
    claim_browse_directory,
    picker_recent_context,
    remember_browse_directory,
)
from tldw_chatbook.Library.library_structural_wait import (
    STRUCTURAL_WAIT_PATIENCE_SECONDS,
    WAIT_OWNER_FILE_NOTES,
    StructuralWait,
)
from tldw_chatbook.Library.library_shell_state import (
    LIBRARY_DISABLED_ACTION_MARKER,
    LIBRARY_EDITOR_SAVE_NO_CHANGES,
    back_cue_label,
    library_disabled_action_label,
)
from tldw_chatbook.Notes.file_notes_git_service import (
    DiscoveryResult,
    GitActionResult,
    GitMutationAdmissionError,
    GitStatusAdmissionError,
    PushExecutionResult,
    PushPreflightResult,
    RetainedCommitOperation,
    RetainedPushOperation,
    coalesce_session_changes,
)
from tldw_chatbook.Notes.file_notes_conflict_compare import (
    ConflictComparison,
    ConflictSide,
    build_conflict_comparison,
)
from tldw_chatbook.Notes.file_notes_git_commit import (
    session_note_count,
    CommitOutcome,
    CommitRecoveryProjection,
    CommitReviewHandle,
    CommitReviewResult,
)
from tldw_chatbook.Notes.file_notes_git_push import (
    PushAuthorizationProjection,
    PushCandidateProjection,
    PushDestinationPolicyResult,
    PushReviewHandle,
    PushRecoveryProjection,
)
from tldw_chatbook.Notes.file_notes_replica import (
    FileNotesReplica,
    ReplicaRevisionInfo,
)
from tldw_chatbook.Notes.file_notes_session_owner import (
    FileNotesSessionOwner,
    FileNotesSessionSnapshot,
    PushCandidateAvailability,
    RepositoryIdentity,
    SequencedSessionChange,
    SessionBinding,
    SessionGitRow,
    SessionGitStatus,
    SessionTransitionKind,
)
from tldw_chatbook.Notes.file_notes_service import (
    ACTIVATION_WARNING,
    LARGE_FILE_EXCERPT_CHARS,
    FileNoteEntry,
    FileNotesService,
    OpenedFileNote,
    OperationResult,
    ReconcileResult,
    ScanCancelled,
    ScanResult,
)
from tldw_chatbook.Third_Party.textual_fspicker import SelectDirectory
from tldw_chatbook.Utils.adaptive_reader_state import (
    AdaptiveReaderEffectiveLayout,
    AdaptiveReaderLayoutPreferences,
    AdaptiveReaderLayoutProfile,
    PaneName,
    resolve_adaptive_reader_layout,
)
from tldw_chatbook.Utils.Utils import elide_path_middle
from tldw_chatbook.Utils.input_validation import escape_markup, validate_text_input
from tldw_chatbook.Utils.library_rail_width import LIBRARY_EMERGENCY_WIDTH
from tldw_chatbook.Utils.path_validation import (
    validate_existing_absolute_directory,
)
from tldw_chatbook.Widgets.Library.library_adaptive_reader_shell import (
    AdaptiveReaderShellResized,
    LibraryAdaptiveReaderShell,
)
from tldw_chatbook.Widgets.Library.library_notes_canvas import NotesStatusChannels
from tldw_chatbook.Widgets.modal_dismissal import SafeModalDismissMixin
from tldw_chatbook.Widgets.Library.library_file_notes_git_panel import (
    CommitDraftProjection,
    CommitExecutionProjection,
    CommitPanelReviewProjection,
    CommitResultProjection,
    CommitReviewNoteProjection,
    LibraryFileNotesGitPanel,
    PushDestinationAuthorizationDialog,
    PushEndpointDetailsDialog,
    PushPanelPhase,
    PushPanelResultProjection,
    PushPanelReviewProjection,
    PushResultAction,
    SessionGitTrustDialog,
    _middle_elide_cells,
)
from tldw_chatbook.Widgets.Library.library_file_notes_events import (
    FileNotesEditableOpened,
    FileNotesIdentityCleared,
    FileNotesReloadConfirmationChanged,
    FileNotesRootChanged,
    FileNotesSaveStateChanged,
)

if TYPE_CHECKING:
    # TASK-34000.30 (N-36): imported where used, never at boot (ADR-097).
    from tldw_chatbook.Notes.file_notes_git_diff import SessionGitDiff

FileNotesPathTask = Literal["none", "new", "move", "save_copy"]
FileNotesWorkMode = Literal["edit", "manage"]

#: TASK-34000.30 (N-36): Review commit's staged diff could not be read.
_REVIEW_DIFF_UNAVAILABLE = (
    "The staged diff isn't available right now. "
    "Cancel commit, Refresh, then review again."
)


def resolve_file_note_status_channels(
    *,
    root: str | Path | None,
    file_open: bool = True,
    conflict: bool = False,
    unavailable: bool = False,
    read_only: bool = False,
    exact_export_available: bool = False,
    save_failed: bool = False,
    saving: bool = False,
    dirty: bool = False,
    git_failure: str = "",
    git_uncertain: str = "",
    git_running: str = "",
    git_changes: int = 0,
    authority_failure: str = "",
    authority_uncertain: str = "",
    authority_running: str = "",
    repository_confirmed: bool = False,
) -> NotesStatusChannels:
    """Resolve Folder content and Git status without cross-channel masking.

    Args:
        root: Active Folder Files root, or ``None`` when no root is linked.
        file_open: Whether a file is actually open in the editor. task-32621
            AC#1 (A cap 29): with nothing selected every save-state input is
            False, so the final ``else`` asserted "Saved" over an empty
            editor -- a save state claimed for a file that does not exist,
            on the one surface whose whole promise is that it edits the real
            file.
        conflict: Whether disk and editor content conflict.
        unavailable: Whether the linked root cannot currently be reached.
        read_only: Whether the opened document cannot be edited.
        exact_export_available: Whether the exact read-only content can be exported.
        save_failed: Whether the latest save attempt failed.
        saving: Whether a save is currently running.
        dirty: Whether the editor contains unsaved changes.
        git_failure: Bounded detail for a failed Git operation.
        git_uncertain: Bounded detail for a Git operation with an uncertain outcome.
        git_running: Bounded detail for the active Git operation.
        git_changes: Number of observed repository changes.
        authority_failure: Bounded detail for a failed authority operation.
        authority_uncertain: Bounded detail for an uncertain authority operation.
        authority_running: Bounded detail for the active authority operation.
        repository_confirmed: Whether a repository check (``git rev-parse``)
            has succeeded for this root. task-32543: without it the change
            count is this session's edit count, never "Git" -- a plain
            folder read "Git · 1 change" after one edit (critique #3, A 57;
            B 40, 50), which the solo operator took as "version-controlled".

    Returns:
        The independent content, authority, and safe-action status channels.
    """
    if conflict:
        content = "Conflict — the disk file changed; your draft is preserved."
        safe = "Save Copy"
    elif unavailable:
        content = "Unavailable — the folder cannot be reached; your draft is preserved."
        safe = "Choose folder"
    elif read_only:
        content = (
            "Read-only — the file cannot be edited; the current text is preserved."
        )
        safe = "Export exact copy" if exact_export_available else "Open Manage"
    elif save_failed:
        content = "Save failed — your draft remains in the editor."
        safe = "Save Copy"
    elif saving:
        content, safe = "Saving…", None
    elif dirty:
        content, safe = "Unsaved changes", None
    elif not file_open:
        # No "Next:" clause: this pane's safe actions name CONTROLS ("Save
        # Copy", "Choose folder"), the tree is already the only thing to act
        # on, and at 60x20 a sentence here is three rows of a two-row box.
        content, safe = "No file open.", None
    else:
        content, safe = "Saved", None
    if unavailable and root is not None and (conflict or save_failed or saving or dirty):
        # TASK-38983: an unsaved draft refuses a folder change, and Save Copy
        # writes into the same unreachable folder, so neither step works.
        safe = "Reconnect the folder"

    if git_failure:
        failure_lower = git_failure.casefold()
        if "commit" in failure_lower:
            git_failure = "Commit failed"
        elif "push" in failure_lower:
            git_failure = "Push failed"
        elif "status" in failure_lower:
            git_failure = "Git status failed"
        elif "action" in failure_lower or "stage" in failure_lower:
            git_failure = "Git action failed"
        elif cell_len(git_failure) > 24:
            git_failure = "Git operation failed"
    if git_uncertain and cell_len(git_uncertain) > 24:
        git_uncertain = "Outcome uncertain"
    if git_running and cell_len(git_running) > 24:
        git_running = "Git operation running"

    status_copy = authority_failure or authority_uncertain or authority_running
    if not status_copy:
        status_copy = (
            (f"Git · {git_failure}" if git_failure else "")
            or (f"Git · {git_uncertain}" if git_uncertain else "")
            or (f"Git · {git_running}" if git_running else "")
        )
    if not status_copy and git_changes:
        change_word = "change" if git_changes == 1 else "changes"
        status_copy = (
            f"Git · {git_changes} {change_word}"
            if repository_confirmed
            else f"{git_changes} session {change_word}"
        )
    if cell_len(status_copy) > 34:
        status_copy = _middle_elide_cells(status_copy, 34)

    authority_suffix = f" · {status_copy}" if status_copy else ""
    if root is None:
        root_copy = "No folder selected"
    else:
        path = Path(root)
        folder_name = path.name or path.anchor or str(path)
        authority_prefix = "Folder files · Folder:"
        available = 60 - cell_len(authority_prefix + " " + authority_suffix)
        if available > 0:
            root_name = _middle_elide_cells(folder_name, min(14, available))
            root_copy = f"Folder: {root_name}"
        else:
            root_copy = "Folder:…"
    authority = f"Folder files · {root_copy}{authority_suffix}"
    if cell_len(authority) > 60:
        authority = _middle_elide_cells(authority, 60)
    return NotesStatusChannels(content, authority, safe)


SaveState = Literal["idle", "dirty", "saving", "saved", "conflict", "error"]
#: TASK-34000.40 (N-33): what Ctrl+S says on the action line when it cannot
#: write (ADR-299 rule (c): at the editor, no focus moved).
FILE_NOTES_KEY_SAVE_CONFLICT_COPY = "Save refused — resolve the conflict below."
FILE_NOTES_KEY_SAVE_ERROR_COPY = "Save refused — the last save failed; your draft is kept."
FILE_NOTES_KEY_SAVE_TRANSITION_COPY = (
    "Save refused — the folder is changing; try again in a moment."
)
_SAVE_STATE_COPY: dict[SaveState, str] = {
    "idle": "Auto-save to local folder: idle",
    "dirty": "Auto-save pending for local folder",
    "saving": "Saving to local folder…",
    "saved": "Saved to local folder",
    "conflict": "Conflict: draft preserved in editor",
    "error": "Save failed: draft preserved in editor",
}
_UNSET = object()
_SESSION_GIT_MUTATION_BUSY = "Git operation in progress; structural actions are busy."
#: task-32055: a folder change waits this long before it gives up. Read at
#: call time (never bound as a default argument) so tests can shorten it.
ROOT_CHANGE_TIMEOUT_SECONDS = 30.0
#: How often the scan thread looks up from waiting for the service lock to
#: ask whether its attempt has been abandoned. Short enough to be invisible
#: beside a folder change, long enough not to spin.
SERVICE_LOCK_POLL_SECONDS = 0.05
ROOT_CHANGE_CANCELLED_COPY = "Folder change cancelled · previous folder kept"
#: TASK-38983: the leave guard refused a folder change; it used to say nothing.
ROOT_CHANGE_DRAFT_COPY = "Folder not changed · your draft is not saved yet."
ROOT_CHANGE_TIMEOUT_COPY = (
    "Folder change timed out · previous folder kept. "
    "Try again or choose a different folder."
)
#: Root persistence past its atomic file replacement is deliberately
#: unstoppable: refusing to publish there would leave the on-disk config
#: pointing at a folder the UI never adopted. When a cancel or the deadline
#: loses that race, the receipt -- not the commit -- is what has to stay
#: honest.
ROOT_CHANGE_LANDED_COPY = (
    "Folder change finished before it could be stopped · now linked to the "
    "new folder."
)
#: task-32136: the empty state has to say what this MODE of Notes is before
#: it asks for a folder -- "Choose a notes folder." explained nothing.
FOLDER_FILES_EMPTY_COPY = (
    "Folder files edits Markdown files in a folder on disk, in place. "
    "Nothing is copied into the Library."
)
FILE_TREE_BATCH_SIZE = 100

#: TASK-34938: search-box debounce, matching the repo picker/filter family
#: (media 0.3s, artifacts 0.2s, emoji 0.3s).
FILE_NOTES_SEARCH_DEBOUNCE_SECONDS = 0.2


#: How many deferred re-fits one geometry change may queue before the path
#: lines keep whatever they last fitted (task-32614, review F6). Settling took
#: two passes in every size x mode combination measured; four is slack, and a
#: pair of widths that alternated would otherwise re-arm each other forever.
_PATH_FIT_ATTEMPT_LIMIT = 4

#: TASK-38757: the narrowest work pane the narrow navigator keeps: what it
#: leaves at 60 columns, where the save and recovery status is pinned to paint
#: whole (the 60x20 authority tests). Below it (2 cells at 44, none at 42) the
#: pane is a sliver whose controls Tab reached off screen, so it is hidden and
#: the Files pane takes its columns.
_NARROW_WORK_MIN_WIDTH = 18


#: task-11: poll backoff for the reconcile timer. The vault signature gate
#: makes quiet ticks nearly free (walk stats only), but the cadence itself
#: still costs wakeups; after four consecutive signature-unchanged ticks
#: the interval decays to the backoff ceiling and snaps back to the active
#: cadence on the first real change. The ceiling never overrides a slower
#: configured ``poll_interval``.
_POLL_BACKOFF_SECONDS = 6.0
_POLL_BACKOFF_AFTER_TICKS = 4


class _ServiceLockBusy(Exception):
    """An earlier File Notes operation still owns the service lock."""


#: task-32552 AC#1: the Folder files editor's own keys -- see
#: ``FileNotesEditorTextArea`` for why Textual supplies neither.
_FILE_NOTES_EDITOR_BINDINGS = [
    Binding("ctrl+end", "cursor_document_end", "End of file", show=False),
    Binding("ctrl+home", "cursor_document_start", "Start of file", show=False),
]
#: task-32552 AC#3: Escape in the editor steps back to the files tree; only
#: the next Escape (the screen's ``library_notes_files_back``) leaves the
#: mode. ``LibraryFileNotesWorkspace.check_action`` gates it to the focused
#: editor, so everywhere else the key falls through to the screen exactly
#: as before (critique #3, A 58: one press dropped the whole mode).
_FILE_NOTES_WORKSPACE_BINDINGS = [
    Binding("escape", "focus_tree", "Files", show=False),
]


class _FolderRowStatus(Static):
    """Folder-row status that fits itself again once layout changes its width.

    TASK-38710: the fit is deferred with ``call_after_refresh``, which runs no
    layout pass. When it ran before the layout that seats "Review…", it fitted
    the old width and nothing fitted again. Layout sets this width (``1fr``,
    one row, no wrap), so a refit cannot resize it. The prompt's
    ``-empty-root`` auto width is never fitted, but it is still recorded: a
    relink back to the old width must refit.
    """

    def __init__(self, *args: Any, refit: Callable[[], None], **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._refit = refit
        self._seen_width = -1

    def on_resize(self, event: Resize) -> None:
        if event.size.width == self._seen_width:
            return
        self._seen_width = event.size.width
        if not self.has_class("-empty-root"):
            self._refit()

    def on_hide(self, event: Hide) -> None:
        """Forget the width: the row is hidden before a folder is linked.

        TASK-34000.30 (N-37): a fit deferred while the row was hidden saw no
        width and did nothing, and the row shows again at the width it had,
        which ``on_resize`` would otherwise skip as already fitted.
        """
        self._seen_width = -1


class FileNotesEditorTextArea(TextArea):
    """The Folder files editor, with document-end and document-start keys.

    task-32552 AC#1: the same defect task-32247 fixed in the Library editor
    (``NoteEditorTextArea``): Textual 8's ``TextArea`` binds ``end``/``home``
    to the LINE ends and defines no ``ctrl+end`` binding or
    ``cursor_document_end`` action at all, so Ctrl+End here was not
    swallowed -- it did not exist, and the text typed after it landed at
    the click (critique #3, B D9: ``NoteTAILEDITs`` on disk). The four lines
    are copied rather than the class imported: that editor's priority Tab
    pair is namespaced to the Library screen and is not this widget's
    concern.
    """

    BINDINGS = _FILE_NOTES_EDITOR_BINDINGS

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        # TASK-34000.28 (N-32, fix round 1): the Library note body's F6
        # release, one widget over -- F6 leaves the file body for the next
        # pane instead of selecting the line. Imported here (ADR-097).
        from tldw_chatbook.Widgets.text_area_pane_key import release_pane_key

        release_pane_key(self)

    def action_cursor_document_end(self) -> None:
        """Move the caret to the end of the file body."""
        self.move_cursor(self.document.end)

    def action_cursor_document_start(self) -> None:
        """Move the caret to the start of the file body."""
        self.move_cursor((0, 0))


def _folder_label(path: Path) -> str:
    """Name one folder for a status line or a button (``/`` has no name)."""
    return path.name or path.anchor or str(path)


@dataclass(frozen=True, slots=True)
class _FolderNodeData:
    """One lazily materialized navigator folder."""

    relative_path: str


@dataclass(frozen=True, slots=True)
class _DeletedFolderData:
    """The virtual Recently deleted folder."""


@dataclass(frozen=True, slots=True)
class _TreePageData:
    """Cursor for one bounded navigator or search-result batch."""

    source: Literal["files", "deleted", "search"]
    folder_key: str
    offset: int


@dataclass(frozen=True, slots=True)
class _FolderItem:
    """One pure folder-index child awaiting Textual materialization."""

    kind: Literal["file", "folder", "deleted"]
    label: str
    value: str


@dataclass(frozen=True, slots=True)
class _GitActionSummaryContext:
    """Immutable presentation counts captured before one bulk action."""

    bulk: bool = False
    skipped: int = 0
    already_staged: int = 0
    clean: int = 0
    blocked: int = 0


@dataclass(frozen=True, slots=True)
class _GitLastAction:
    """One action presentation bound to exact owner authority and changes."""

    binding: SessionBinding
    repository: RepositoryIdentity
    changes: tuple[SequencedSessionChange, ...]
    text: str
    complete: bool = False


@dataclass(frozen=True, slots=True)
class _CommitBindingKey:
    """Exact root-generation and repository identity for one commit draft."""

    binding: SessionBinding
    repository: RepositoryIdentity


@dataclass(frozen=True, slots=True)
class _PushBindingKey:
    """Exact process-only owner candidate identity for push presentation."""

    binding: SessionBinding
    generation: int
    candidate: PushCandidateProjection


@dataclass(frozen=True, slots=True)
class _ReloadConfirmation:
    """Exact editor and disk identities captured before destructive reload."""

    service: FileNotesService
    binding: SessionBinding
    root_generation: int
    session_key: str
    opened: OpenedFileNote
    save_state: Literal["conflict", "error"]
    disk_content_hash: str
    opener_id: str


@dataclass(frozen=True, slots=True)
class _ConflictCompareRequest:
    """Exact editor identity captured before reading the latest disk side."""

    service: FileNotesService
    binding: SessionBinding
    root_generation: int
    session_key: str
    opened: OpenedFileNote
    draft: str


@dataclass(frozen=True, slots=True)
class _HistoryActionRequest:
    """One revision action chosen in the protected-file History dialog.

    The request carries the exact revision-row identity and the service and
    root generation that supplied the dialog's listing, so a dismissed
    dialog's worker can never act on a different root's same-named revision
    (PR #3016 review findings 2 and 13).
    """

    action: Literal["verify", "export", "restore"]
    relative_path: str
    kind: str
    session_key: str | None
    service: FileNotesService
    root_generation: int
    revision_id: int
    destination_path: str = ""


@dataclass(frozen=True, slots=True)
class _CommitDraftState:
    """Literal commit message retained only for one exact binding key."""

    key: _CommitBindingKey
    subject: str = ""
    body: str = ""


@dataclass(slots=True)
class _EditorReadOnlyLease:
    """Idempotent token for one exact editor and binding."""

    token: object
    editor: TextArea
    binding: SessionBinding
    _release_callback: Callable[["_EditorReadOnlyLease"], None]
    _released: bool = False

    def release(self) -> None:
        """Release only this exact reason once."""
        if self._released:
            return
        self._released = True
        self._release_callback(self)


class _SessionGitService(Protocol):
    """UI-facing service contract already implemented by FileNotesGitService."""

    async def discover(self, binding: SessionBinding) -> DiscoveryResult: ...

    async def revalidate_repository(
        self,
        binding: SessionBinding,
        repository: RepositoryIdentity,
    ) -> bool: ...

    def retained_status(
        self,
        binding: SessionBinding,
    ) -> asyncio.Task[SessionGitStatus] | None: ...

    def start_status(
        self,
        binding: SessionBinding,
        changes: tuple[SequencedSessionChange, ...],
    ) -> asyncio.Task[SessionGitStatus]: ...

    def start_stage(
        self,
        binding: SessionBinding,
        group_ids: Collection[int],
    ) -> asyncio.Task[GitActionResult]: ...

    def start_unstage(
        self,
        binding: SessionBinding,
        group_ids: Collection[int],
    ) -> asyncio.Task[GitActionResult]: ...

    def start_diff(
        self,
        binding: SessionBinding,
        group_ids: Collection[int],
        *,
        staged: bool,
    ) -> asyncio.Task[SessionGitDiff]: ...

    def start_commit_review(
        self,
        binding: SessionBinding,
        subject: str,
        body: str = "",
    ) -> asyncio.Task[CommitReviewResult]: ...

    def start_commit(
        self,
        binding: SessionBinding,
        handle: CommitReviewHandle,
        *,
        subject: str | None = None,
        body: str = "",
    ) -> asyncio.Task[CommitOutcome]: ...

    def retained_commit_operation(
        self,
        binding: SessionBinding,
    ) -> RetainedCommitOperation | None: ...

    def retained_push_operation(
        self,
        binding: SessionBinding,
    ) -> RetainedPushOperation | None: ...

    def start_push_review(
        self,
        binding: SessionBinding,
    ) -> asyncio.Task[PushDestinationPolicyResult]: ...

    def authorize_and_check_push(
        self,
        binding: SessionBinding,
        operation: RetainedPushOperation,
    ) -> asyncio.Task[PushPreflightResult]: ...

    def start_push(
        self,
        binding: SessionBinding,
        handle: PushReviewHandle,
    ) -> asyncio.Task[PushExecutionResult]: ...

    def cancel_push(
        self,
        binding: SessionBinding,
        operation: RetainedPushOperation,
    ) -> bool: ...

    def authorize_push_recovery(
        self,
        binding: SessionBinding,
        operation: RetainedPushOperation,
    ) -> bool: ...

    def check_push_again(
        self,
        binding: SessionBinding,
        operation: RetainedPushOperation,
    ) -> asyncio.Task[PushRecoveryProjection]: ...

    def cancel_commit(
        self,
        binding: SessionBinding,
    ) -> bool: ...

    def check_commit_again(
        self,
        binding: SessionBinding,
    ) -> asyncio.Task[CommitOutcome]: ...


class FileNotesRootDetailsDialog(SafeModalDismissMixin, ModalScreen[None]):
    """Show the exact linked-root state through a keyboard-readable surface."""

    BINDINGS = [("escape", "request_safe_cancel", "Close")]
    SAFE_MODAL_CONTENT = "#file-notes-root-details-dialog"

    DEFAULT_CSS = """
    FileNotesRootDetailsDialog {
        align: center middle;
    }

    #file-notes-root-details-dialog {
        width: 76;
        max-width: 95%;
        height: 12;
        max-height: 85%;
        border: round $primary;
        background: $surface;
        padding: 1 2;
    }

    #file-notes-root-details-title {
        height: 1;
        text-style: bold;
    }

    #file-notes-root-details-text {
        height: 1fr;
        min-height: 3;
    }

    #file-notes-root-details-close {
        width: auto;
        height: 1;
        min-height: 1;
        margin-top: 1;
    }
    """

    def __init__(self, detail: str) -> None:
        """Initialize the dialog with the exact linked-root detail.

        Args:
            detail: Full linked-root path or warning text to display.
        """
        super().__init__(id="file-notes-root-details-dialog-screen")
        self._detail = detail

    def compose(self) -> ComposeResult:
        """Compose the read-only detail surface and close control.

        Returns:
            The widgets that make up the dialog.
        """
        with Vertical(id="file-notes-root-details-dialog"):
            yield Static(
                "File Notes folder details",
                id="file-notes-root-details-title",
                markup=False,
            )
            yield TextArea(
                self._detail,
                id="file-notes-root-details-text",
                read_only=True,
                soft_wrap=True,
            )
            yield Button(
                "Close",
                id="file-notes-root-details-close",
                compact=True,
            )

    def on_mount(self) -> None:
        """Focus the detail text when the dialog opens."""
        self.query_one("#file-notes-root-details-text", TextArea).focus()

    @on(Button.Pressed, "#file-notes-root-details-close")
    def _close(self, event: Button.Pressed) -> None:
        event.stop()
        self.dismiss_safe_once(None)


class FileNotesHistoryDialog(
    SafeModalDismissMixin,
    ModalScreen[_HistoryActionRequest | None],
):
    """Browse one protected file's bounded revision history and act on it.

    task-34381: the dialog only PRESENTS the bounded listing and collects a
    chosen action; every service call runs in the workspace under the same
    transition guards as its other file actions, so a dialog opened against
    one root can never publish into a root that changed beneath it.

    TASK-36386 / ADR-097: the ``file-notes-history*`` rules in ``features/_notes.tcss``
    leave the boot path: ``build_css.py`` splits them into the sheet this ``CSS_PATH``
    loads on first open. Its ``App.-wide-viewport`` tier rule goes with them
    (TASK-38719).
    """

    BINDINGS = [("escape", "request_safe_cancel", "Close")]
    SAFE_MODAL_CONTENT = "#file-notes-history-dialog"
    CSS_PATH = str(
        Path(__file__).resolve().parents[2]
        / "css"
        / "screen_modal_file_notes_history.tcss"
    )

    def __init__(
        self,
        relative_path: str,
        revisions: tuple[ReplicaRevisionInfo, ...],
        suggested_destination: str,
        service: FileNotesService,
        root_generation: int,
    ) -> None:
        """Initialize the dialog with one file's bounded revision listing.

        Args:
            relative_path: Protected file path relative to the notes root.
            revisions: Bounded listing entries, most recent first.
            suggested_destination: Pre-filled absent destination suggestion.
            service: Service that supplied the listing; carried onto every
                action request so a root change cannot redirect it (PR
                #3016 review finding 13).
            root_generation: Root generation that supplied the listing.
        """
        super().__init__(id="file-notes-history-dialog-screen")
        self._relative_path = relative_path
        self._revisions = revisions
        self._suggested_destination = suggested_destination
        self._service = service
        self._root_generation = root_generation

    def compose(self) -> ComposeResult:
        """Compose the bounded listing, destination field, and actions."""
        with Vertical(id="file-notes-history-dialog"):
            yield Static(
                f"Revision history: {self._relative_path}",
                id="file-notes-history-title",
                markup=False,
            )
            yield OptionList(id="file-notes-history-list")
            yield Static(
                "New path for Export/Restore (never replaces a file)",
                id="file-notes-history-destination-label",
                markup=False,
            )
            yield Input(
                self._suggested_destination,
                id="file-notes-history-destination",
            )
            with Horizontal(id="file-notes-history-actions"):
                yield Button(
                    "Verify", id="file-notes-history-verify", compact=True
                )
                yield Button(
                    "Export", id="file-notes-history-export", compact=True
                )
                yield Button(
                    "Restore", id="file-notes-history-restore", compact=True
                )
                yield Button(
                    "Close", id="file-notes-history-close", compact=True
                )
            yield Static("", id="file-notes-history-status", markup=False)

    def on_mount(self) -> None:
        """Populate the bounded listing and focus it for keyboard selection."""
        option_list = self.query_one("#file-notes-history-list", OptionList)
        option_list.add_options(
            Option(_history_option_label(revision)) for revision in self._revisions
        )
        option_list.focus()

    def _selected_revision(self) -> ReplicaRevisionInfo | None:
        """Return the highlighted revision, or ``None`` with a reason shown."""
        option_list = self.query_one("#file-notes-history-list", OptionList)
        highlighted = option_list.highlighted
        if highlighted is None or not 0 <= highlighted < len(self._revisions):
            self._set_status("Select a revision first.")
            return None
        return self._revisions[highlighted]

    def _set_status(self, text: str) -> None:
        self.query_one("#file-notes-history-status", Static).update(text)

    def _destination(self) -> str | None:
        """Return the validated destination, or ``None`` with a reason.

        PR #3016 review finding 4: the destination passes the workspace's
        shared text validator (the same check ``#file-notes-path`` input
        gets) before it is carried onto an export or restore request; the
        service's own path-safety checks still apply afterwards.
        """
        raw_value = self.query_one("#file-notes-history-destination", Input).value
        destination = raw_value.strip()
        if not destination:
            self._set_status("Name a new path for this action.")
            return None
        if not validate_text_input(raw_value, max_length=4096, allow_html=True):
            self._set_status("Destination text is not supported.")
            return None
        return destination

    @on(Button.Pressed, "#file-notes-history-close")
    def _close(self, event: Button.Pressed) -> None:
        event.stop()
        self.dismiss_safe_once(None)

    @on(Button.Pressed, "#file-notes-history-verify")
    def _verify(self, event: Button.Pressed) -> None:
        event.stop()
        revision = self._selected_revision()
        if revision is None:
            return
        self.dismiss_safe_once(
            _HistoryActionRequest(
                action="verify",
                relative_path=self._relative_path,
                kind=revision.kind,
                session_key=revision.session_key,
                service=self._service,
                root_generation=self._root_generation,
                revision_id=revision.revision_id,
            )
        )

    @on(Button.Pressed, "#file-notes-history-export")
    def _export(self, event: Button.Pressed) -> None:
        event.stop()
        revision = self._selected_revision()
        if revision is None:
            return
        destination = self._destination()
        if destination is None:
            return
        self.dismiss_safe_once(
            _HistoryActionRequest(
                action="export",
                relative_path=self._relative_path,
                kind=revision.kind,
                session_key=revision.session_key,
                service=self._service,
                root_generation=self._root_generation,
                revision_id=revision.revision_id,
                destination_path=destination,
            )
        )

    @on(Button.Pressed, "#file-notes-history-restore")
    def _restore(self, event: Button.Pressed) -> None:
        event.stop()
        revision = self._selected_revision()
        if revision is None:
            return
        destination = self._destination()
        if destination is None:
            return
        self.dismiss_safe_once(
            _HistoryActionRequest(
                action="restore",
                relative_path=self._relative_path,
                kind=revision.kind,
                session_key=revision.session_key,
                service=self._service,
                root_generation=self._root_generation,
                revision_id=revision.revision_id,
                destination_path=destination,
            )
        )


def _history_option_label(revision: ReplicaRevisionInfo) -> str:
    """Return the bounded one-line label for one revision listing entry."""
    session = revision.session_key if revision.session_key else "deletion"
    stamp = revision.created_at[:16]
    return (
        f"{stamp}  {revision.kind}  {session}  {revision.size}B  "
        f"{revision.content_hash[:8]}"
    )


class FileNotesConflictCompareDialog(SafeModalDismissMixin, ModalScreen[None]):
    """Show one immutable, bounded Base/Draft/Disk comparison."""

    BINDINGS = [("escape", "request_safe_cancel", "Close")]
    SAFE_MODAL_CONTENT = "#file-notes-conflict-dialog"

    DEFAULT_CSS = """
    FileNotesConflictCompareDialog {
        align: center middle;
    }

    #file-notes-conflict-dialog {
        width: 110;
        max-width: 95%;
        height: 90%;
        min-height: 16;
        max-height: 95%;
        border: round $warning;
        background: $surface;
        padding: 1 2;
    }

    #file-notes-conflict-title {
        height: 1;
        color: $warning;
        text-style: bold;
    }

    #file-notes-conflict-path,
    #file-notes-conflict-help {
        height: auto;
        min-height: 1;
        color: $text-muted;
    }

    #file-notes-conflict-summary {
        height: 7;
        min-height: 4;
        margin-top: 1;
    }

    #file-notes-conflict-diff {
        height: 1fr;
        min-height: 4;
        margin-top: 1;
    }

    #file-notes-conflict-close {
        width: auto;
        height: 1;
        min-height: 1;
        margin-top: 1;
    }
    """

    def __init__(
        self,
        relative_path: str,
        comparison: ConflictComparison,
    ) -> None:
        """Initialize an immutable conflict comparison.

        Args:
            relative_path: Literal note path owning the conflict.
            comparison: Precomputed bounded comparison payload.
        """
        super().__init__(id="file-notes-conflict-dialog-screen")
        self._relative_path = relative_path
        self._comparison = comparison

    def compose(self) -> ComposeResult:
        """Compose labeled read-only side identities and diffs.

        Returns:
            The widgets that make up the comparison dialog.
        """
        with Vertical(id="file-notes-conflict-dialog"):
            yield Static(
                "Compare conflict",
                id="file-notes-conflict-title",
                markup=False,
            )
            yield Static(
                self._relative_path,
                id="file-notes-conflict-path",
                markup=False,
            )
            yield Static(
                (
                    "Base is the editor baseline. Draft is the current editor. "
                    "Disk is the latest captured file state. Comparing does not "
                    "resolve the conflict."
                ),
                id="file-notes-conflict-help",
                markup=False,
            )
            summary = TextArea(
                self._comparison.summary_text,
                id="file-notes-conflict-summary",
                read_only=True,
                soft_wrap=True,
            )
            summary.tooltip = "Base, Draft, and Disk identities"
            yield summary
            diff = TextArea(
                self._comparison.diff_text,
                id="file-notes-conflict-diff",
                read_only=True,
                soft_wrap=False,
            )
            diff.tooltip = "Base to Draft and Base to Disk unified comparisons"
            yield diff
            yield Button("Close", id="file-notes-conflict-close", compact=True)

    def on_mount(self) -> None:
        """Focus the comparison output for immediate keyboard reading."""
        self.query_one("#file-notes-conflict-diff", TextArea).focus()

    @on(Button.Pressed, "#file-notes-conflict-close")
    def _close(self, event: Button.Pressed) -> None:
        event.stop()
        self.dismiss_safe_once(None)


class LibraryFileNotesWorkspace(Vertical):
    """Browse and edit one disk-authoritative Markdown/text root."""

    ReloadConfirmationChanged = FileNotesReloadConfirmationChanged

    BINDINGS = _FILE_NOTES_WORKSPACE_BINDINGS

    DEFAULT_CSS = """
    LibraryFileNotesWorkspace {
        height: 1fr;
        min-height: 12;
        min-width: 0;
    }

    #file-notes-root-row {
        height: 1;
        min-height: 1;
        max-height: 1;
    }

    /* Pinned authority remains readable without consuming the editor's
       compact conflict controls. */
    #file-notes-authority {
        width: 100%;
        height: auto;
        min-height: 1;
        max-height: 2;
        color: $text-muted;
        text-wrap: wrap;
        overflow: hidden hidden;
    }

    #file-notes-root-status {
        width: 1fr;
        height: 1;
        min-height: 1;
        max-height: 1;
        color: $text-muted;
        text-wrap: nowrap;
        overflow: hidden hidden;
    }

    #file-notes-root-status.-warning,
    #file-notes-root-status.-offline,
    #file-notes-save-status.-conflict {
        color: $text;
        background: $warning 14%;
        text-style: bold;
    }

    #file-notes-save-status.-error {
        text-style: bold;
    }

    /* task-2850: the "no root chosen yet" empty state is a prompt +
       adjacent action, not a status toolbar -- the ``1fr`` above is
       correct once a root is linked (it reserves room for a Details/
       Change pair pinned to the right of a long elided path), but on the
       root-less first paint it shoved "Choose folder..." ~150 columns
       away from "Choose a notes folder.", reading as two unrelated,
       far-apart widgets. Hugging the prompt's own width keeps the two
       adjacent regardless of the workspace's mounted width. */
    #file-notes-root-status.-empty-root {
        width: auto;
    }

    /* task-32180: every optional control in the folder row, not just the
       two it shipped with. Textual's Button default is ``min-width: 16``,
       so "Cancel" reserved 16 cells and the row's three wait controls ran
       11 cells off the right edge of a 60-column terminal. */
    #file-notes-root-details,
    #file-notes-choose-root,
    #library-structural-wait-cancel,
    #file-notes-root-keep-waiting,
    #file-notes-root-choose-another,
    #file-notes-use-sync-folder {
        width: auto;
        min-width: 0;
        height: 1;
        min-height: 1;
        padding: 0 1;
        border: none;
        background: transparent;
    }

    #file-notes-root-details {
        display: none;
    }

    /* TASK-36513: "Review…" must not take Button's 16-cell floor. */
    #file-notes-recovery-review {
        width: auto;
        min-width: 0;
    }

    #file-notes-body {
        height: 1fr;
        min-height: 8;
    }

    /* task-32173: before a folder is linked the body holds the Library
       rail and the centred empty state (TASK-34000.30, N-37), so it must not
       claim eight rows back from the folder row a folder change shows on a
       short terminal. */
    #file-notes-body.-no-root {
        min-height: 0;
    }

    /* TASK-34000.30 (N-37): the one unlinked empty state, centred in the
       work column (the whole width where the rail is closed). */
    #file-notes-unlinked-empty {
        height: 1fr;
        width: 100%;
        align: center middle;
    }

    #file-notes-unlinked-empty > Static {
        width: 100%;
        height: auto;
        text-align: center;
    }

    #file-notes-unlinked-title {
        text-style: bold;
        margin-bottom: 1;
    }

    #file-notes-unlinked-reason {
        color: $warning;
        margin-top: 1;
    }

    #file-notes-unlinked-actions {
        width: 100%;
        height: auto;
        align: center middle;
        margin-top: 1;
    }

    #file-notes-empty-choose,
    #file-notes-empty-use-sync-folder {
        width: auto;
        min-width: 0;
        margin: 0 1;
    }

    #library-file-notes-reader-shell,
    #file-notes-work {
        height: 100%;
        min-width: 0;
    }

    #file-notes-navigator {
        width: 3fr;
        min-width: 24;
        height: 100%;
        padding-right: 1;
        border-right: solid $surface-lighten-1;
    }

    #file-notes-editor-pane {
        width: 100%;
        min-width: 0;
        height: 100%;
        padding-left: 1;
        overflow-x: hidden;
        overflow-y: auto;
    }

    /* task-32614: ``Horizontal`` defaults to ``height: 1fr``, so the
       navigator's own title row split the pane's spare rows with the tree
       -- measured 19 rows of it at 235x52 and 9 at 100x30, all but one of
       them blank, which is the "rows 6 through 26 are entirely blank, the
       Search box sits at row 27" capture (B cap 35). It holds a title and
       one button; it claims what that costs. */
    #file-notes-tree-header {
        height: auto;
        min-height: 1;
    }

    /* TASK-38757: the title took the whole row and Button's 16-cell floor
       pushed New past the row's clip at every width, so Tab focused a
       control nobody could see. */
    #file-notes-tree-header .destination-section {
        width: 1fr;
    }

    #file-notes-search-row,
    #file-notes-search,
    #file-notes-path {
        height: 3;
        min-height: 3;
    }

    #file-notes-tree-scope {
        width: 100%;
        height: auto;
        max-height: 3;
        color: $text-muted;
        text-wrap: wrap;
    }

    #file-notes-path-row {
        height: 4;
        min-height: 4;
    }

    #file-notes-path-task {
        height: 5;
        min-height: 5;
    }

    .file-notes-field-label {
        height: 3;
        min-height: 3;
        color: $text-muted;
        text-style: bold;
        content-align: left middle;
        padding-right: 1;
        text-wrap: nowrap;
    }

    #file-notes-search-label {
        width: 8;
        min-width: 8;
    }

    #file-notes-path-label {
        width: 100%;
        height: 1;
        min-height: 1;
        padding-right: 0;
        content-align: left top;
    }

    #file-notes-search,
    #file-notes-path {
        width: 1fr;
    }

    #file-notes-tree,
    #file-notes-search-results {
        height: 1fr;
        min-height: 4;
    }

    #file-notes-breadcrumb,
    #file-notes-save-status,
    #file-notes-preview-status,
    #file-notes-action-status {
        height: auto;
        min-height: 1;
    }

    /* task-32614: a path is one long token, and Textual folds a token that
       does not fit at the column it runs out of. At the 34 cells a 100x30
       terminal gave this pane, the breadcrumb broke at "2026"/"-09-14" and
       the absolute path painted over SIX rows, broken at
       "…m80n2j152t"/"9gw3w8qwk…" -- no separator, no ellipsis, nothing
       saying it was cut. One row each, and ``_fit_path_surfaces``
       middle-elides to it so the basename survives. */
    #file-notes-breadcrumb {
        width: 1fr;
        min-width: 0;
        text-style: bold;
    }

    #file-notes-breadcrumb,
    #file-notes-exact-path {
        height: 1;
        min-height: 1;
        max-height: 1;
        text-wrap: nowrap;
        overflow: hidden hidden;
    }

    #file-notes-exact-path {
        width: 100%;
    }

    #file-notes-work-header {
        height: auto;
        min-height: 1;
    }

    #file-notes-mode-controls {
        width: auto;
        min-width: 14;
    }

    #file-notes-save-status,
    #file-notes-save-detail,
    #file-notes-preview-status,
    #file-notes-action-status {
        color: $text-muted;
    }

    #file-notes-preview-status {
        max-height: 3;
        text-wrap: wrap;
        overflow: hidden hidden;
    }

    #file-notes-reload-confirm-copy {
        width: 100%;
        height: auto;
        min-height: 1;
        color: $warning;
        text-style: bold;
        text-wrap: wrap;
    }

    #file-notes-reload-confirm-copy,
    #file-notes-reload-confirm-actions {
        display: none;
    }

    #file-notes-resolution-copy {
        width: 100%;
        height: auto;
        min-height: 1;
        color: $warning;
        text-style: bold;
        text-wrap: wrap;
    }

    #file-notes-resolution-copy,
    #file-notes-resolution-actions {
        display: none;
    }

    #file-notes-reload-confirm {
        color: $error;
        text-style: bold;
    }

    #file-notes-editor {
        height: 1fr;
        min-height: 5;
    }

    #file-notes-edit-region,
    #file-notes-manage-region {
        height: 1fr;
        min-height: 0;
    }

    #file-notes-edit-region,
    #file-notes-manage-region {
        overflow-x: hidden;
        overflow-y: auto;
    }

    .file-notes-toolbar {
        height: auto;
        min-height: 1;
    }

    .file-notes-toolbar.-empty-actions {
        display: none;
    }

    /* TASK-38710: one row, so never wrap. A stacked toolbar's grid measures
       a label at its column width minus padding and Button's line-pad, and
       a 4-cell column made that 0: Rich's fold raised and the app exited.
       Truncation is defined at every width. */
    .file-notes-toolbar Button,
    #file-notes-new,
    #file-notes-navigator-manage,
    #file-notes-back,
    #file-notes-session-changes {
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

    #file-notes-session-changes {
        width: 1fr;
        padding: 0;
    }

    LibraryFileNotesWorkspace.-prepare-session-wide .file-notes-toolbar {
        display: none;
    }

    LibraryFileNotesWorkspace.-stack-editor-actions .file-notes-toolbar {
        layout: grid;
        grid-size: 2;
        grid-columns: 1fr 1fr;
        height: auto;
    }

    LibraryFileNotesWorkspace.-stack-editor-actions #file-notes-editor-pane {
        padding-left: 0;
    }

    LibraryFileNotesWorkspace.-stack-editor-actions #file-notes-work-header {
        layout: vertical;
    }

    LibraryFileNotesWorkspace.-stack-editor-actions #file-notes-mode-controls {
        width: 100%;
        min-width: 0;
    }

    LibraryFileNotesWorkspace.-stack-editor-actions .file-notes-toolbar Button {
        width: 1fr;
    }

    LibraryFileNotesWorkspace.-stack-editor-actions
    .file-notes-toolbar.-confirm-delete {
        grid-size: 2;
        grid-columns: 1fr 1fr;
        height: auto;
    }

    LibraryFileNotesWorkspace.-stack-editor-actions
    .file-notes-toolbar.-confirm-delete Button {
        padding: 0;
    }

    #file-notes-delete-spacer {
        width: 1fr;
        height: 1;
        min-height: 1;
    }

    LibraryFileNotesWorkspace.-stack-editor-actions
    #file-notes-delete-spacer {
        display: none;
    }

    LibraryFileNotesWorkspace.-stack-editor-actions #file-notes-delete {
        column-span: 2;
        width: 1fr;
    }

    LibraryFileNotesWorkspace.-stack-editor-actions #file-notes-save-copy {
        column-span: 2;
    }

    LibraryFileNotesWorkspace.-stack-editor-actions
    #file-notes-maintenance-toggle {
        column-span: 2;
    }

    LibraryFileNotesWorkspace.-single-editor-actions .file-notes-toolbar {
        grid-size: 1;
        grid-columns: 1fr;
    }

    LibraryFileNotesWorkspace.-single-editor-actions #file-notes-delete,
    LibraryFileNotesWorkspace.-single-editor-actions #file-notes-save-copy,
    LibraryFileNotesWorkspace.-single-editor-actions
    #file-notes-maintenance-toggle {
        column-span: 1;
    }

    LibraryFileNotesWorkspace.-stack-editor-actions
    #file-notes-resolution-actions {
        grid-size: 1;
        grid-columns: 1fr;
    }

    LibraryFileNotesWorkspace.-stack-editor-actions
    #file-notes-resolution-actions Button {
        width: 1fr;
        padding: 0;
    }

    LibraryFileNotesWorkspace.-stack-editor-actions #file-notes-editor {
        min-height: 3;
    }

    #file-notes-delete.-confirm-delete {
        color: $error;
        text-style: bold underline;
    }
    """

    def __init__(
        self,
        *,
        root: str | Path | None | object = _UNSET,
        replica: FileNotesReplica | None | object = _UNSET,
        replica_path: str | Path | None = None,
        session_owner: FileNotesSessionOwner | None = None,
        poll_interval: float = 1.5,
        autosave_delay: float = 2.0,
        **kwargs: Any,
    ) -> None:
        """Create a retained workspace.

        Args:
            root: Explicit root for tests/embedding. When omitted, the
                canonical persisted root is loaded from CLI config.
            replica: Optional injected replica. When omitted, the standard
                user-data replica is opened off the UI loop.
            replica_path: Optional persistent replica location.
            session_owner: Optional process owner retained across workspaces.
            poll_interval: Reconciliation cadence in seconds.
            autosave_delay: Debounce delay in seconds.
            **kwargs: Textual widget arguments.
        """
        kwargs.setdefault("id", "library-file-notes-workspace")
        super().__init__(**kwargs)
        self._root_seed = root
        self._root = None if root is _UNSET else self._configured_root(root)
        self._replica_seed = replica
        self._replica_path = Path(replica_path) if replica_path is not None else None
        self._replica: FileNotesReplica | None = (
            replica if isinstance(replica, FileNotesReplica) else None
        )
        self._owns_replica = replica is _UNSET
        # TASK-36531: a file-backed replica closes only on the thread that
        # opened its connection, so an owned one opens and closes here.
        self._replica_thread: ThreadPoolExecutor | None = None
        self._session_owner = (
            FileNotesSessionOwner() if session_owner is None else session_owner
        )
        self._owns_session_owner = session_owner is None
        self._initial_session_binding = self._session_owner.current_binding()
        self._session_binding: SessionBinding | None = None
        self._service: FileNotesService | None = None
        self._runtime_warning = ""
        self._root_status_detail = "Choose a notes folder."
        self._root_status_summary = "Choose a notes folder."
        # (state words, folder name) while the summary is the linked line.
        self._root_status_parts: tuple[str, str] | None = None

        self._poll_interval = max(0.02, poll_interval)
        self._poll_base_interval = self._poll_interval
        self._poll_backoff_interval = max(
            self._poll_base_interval,
            _POLL_BACKOFF_SECONDS,
        )
        self._poll_quiet_ticks = 0
        self._autosave_delay = max(0.01, autosave_delay)
        self._poll_timer: Timer | None = None
        self._autosave_timer: Timer | None = None
        self._poll_worker: Worker[Any] | None = None
        self._save_worker: Worker[Any] | None = None
        self._save_task: asyncio.Task[bool] | None = None
        self._git_status_worker: Worker[Any] | None = None
        self._git_action_worker: Worker[Any] | None = None
        # task-32543: the "repository confirmed" fact behind the header's
        # "Git · N change(s)" suffix -- one ``git rev-parse`` discovery per
        # session binding, or process trust already granted for it.
        self._repository_probe_binding: SessionBinding | None = None
        self._repository_confirmed = False
        self._repository_probe_worker: Worker[Any] | None = None
        self._git_status_task: asyncio.Task[SessionGitStatus] | None = None
        self._git_status_task_binding: SessionBinding | None = None
        self._git_status_failure = ""
        self._git_action_running = ""
        #: Counts admitted Stage/Unstage actions: a View diff read that a
        #: later action could have raced is dropped (TASK-34000.30 N-36, M2).
        self._git_index_serial = 0
        self._active = False
        self._refresh_lock = asyncio.Lock()
        self._save_lock = asyncio.Lock()
        self._runtime_lock = Lock()
        self._service_lock = RLock()
        self._root_generation = 0
        self._pairing_review_generation = 0
        self._pairing_review_task: asyncio.Task | None = None
        self._root_transitioning = False
        self._path_transitioning = False
        self._shutdown = False
        # task-32055: the one in-flight structural wait (a folder change),
        # its cancellable task, and the timer that repaints it once the
        # patience window closes.
        self._structural_wait: StructuralWait | None = None
        self._structural_wait_task: asyncio.Task[bool] | None = None
        self._structural_wait_timer: Timer | None = None
        # task-32121: cancelling the asyncio task left the SCAN THREAD
        # running under ``_service_lock``, so every later folder change
        # queued behind it. Each attempt now carries its own cancel Event
        # (created in ``_change_root_with_deadline``, handed to the thread
        # and to the abandon seam) -- deliberately NOT widget state, so a
        # superseding attempt can neither cancel itself nor miss its own
        # flag. The count and the extension drive the busy row's line.
        self._root_scan_entries = 0
        self._root_change_extension: float | None = None
        self._root_change_extension_used = False
        self._root_action_reason = ""
        # TASK-34000.30 (N-37) review I-1: a folder change started before a
        # link disabled the focused empty-state Choose folder…, so focus fell
        # to nothing; the change's way out, then that button, take it back.
        self._unlinked_focus_owed = False

        self._entries: dict[str, FileNoteEntry] = {}
        # TASK-34938: pre-folded entry paths for the replica-less search
        # fallback, rebuilt whenever _entries is assigned.
        self._entries_folded: tuple[str, ...] = ()
        self._deleted_paths: tuple[str, ...] = ()
        self._folder_children: dict[str, tuple[_FolderItem, ...]] = {}
        self._search_paths: tuple[str, ...] = ()
        # TASK-34938: debounced search execution + cached navigator refs.
        self._search_debounce_timer: Timer | None = None
        self._navigator_refs: Any = None
        self._restore_expanded_folders: set[str] = set()
        self._opened: OpenedFileNote | None = None
        self._current_path = ""
        self._selected_deleted_path = ""
        # task-34383: the tombstone whose restore was refused (occupied or
        # missing parent) and whose exact bytes the Export deleted copy
        # fallback can still publish to a new path.
        self._restore_refusal_path = ""
        self._session_key = ""
        self._save_state: SaveState = "idle"
        self._save_detail = ""
        self._reload_confirmation: _ReloadConfirmation | None = None
        self._conflict_resolution_active = False
        self._delete_confirmation_path = ""
        self._search_generation = 0
        self._search_query = ""
        self._action_detail = ""
        self._initialized = False
        self._root_offline: bool | None = None
        #: TASK-38982: a failed background reconcile, until the next healthy pass.
        self._refresh_failure = ""
        self._narrow = False
        self._narrow_view: Literal["navigator", "editor"] = "navigator"
        # TASK-38757: the user chose the narrow navigator (Back or the Files
        # grip) since the save state last changed, so a standing failure does
        # not pull the work pane back over that choice.
        self._navigator_chosen = False
        self._navigator_mode: Literal["files", "search", "git"] = "files"
        self._navigator_mode_before_git: Literal["files", "search"] = "files"
        self._editor_action_layout_sync_scheduled = False
        self._editor_action_focus_target: str | None = None
        # task-32614: one deferred re-fit is armed at a time, and it stops
        # as soon as two consecutive fits agree on the widths they used.
        # The attempt count is the cycle guard the flag alone is not (review
        # F6): the flag stops RE-ENTRY, but two widths that alternate would
        # re-arm each other forever. Converged in every size x mode measured;
        # this bounds the pathological case instead of trusting that.
        self._path_fit_scheduled = False
        self._path_fit_widths: tuple[int, ...] = ()
        self._path_fit_attempts = 0
        self._maintenance_expanded = False
        self._work_mode: FileNotesWorkMode = "edit"
        self._path_task: FileNotesPathTask = "none"
        self._path_task_opener_id = ""
        self._path_task_editor_lease: _EditorReadOnlyLease | None = None
        self._path_task_brought_work_forward = False
        self._git_observed_changes: tuple[SequencedSessionChange, ...] | None = None
        # task-11: the owner's session revision as of the last session
        # refresh. None forces the first refresh after every binding reset.
        self._git_observed_change_version: tuple[int, int] | None = None
        self._git_refresh_timer: Timer | None = None
        self._git_refresh_after_mutation = False
        self._git_last_action: _GitLastAction | None = None
        self._push_availability: PushCandidateAvailability | None = None
        self._push_key: _PushBindingKey | None = None
        self._push_operation: RetainedPushOperation | None = None
        self._push_operation_key: _PushBindingKey | None = None
        self._push_operation_admitted = False
        self._push_service_identity: object | None = None
        self._push_latest_service_operation_id = 0
        self._push_operation_id = 0
        self._push_phase: Literal[
            "idle",
            "checking",
            "pushing",
            "needs_attention",
        ] = "idle"
        self._push_view_phase: PushPanelPhase = "list"
        self._push_authorization_projection: PushAuthorizationProjection | None = None
        self._push_review_handle: PushReviewHandle | None = None
        self._push_review_projection: PushPanelReviewProjection | None = None
        self._push_result: object | None = None
        self._push_result_projection: PushPanelResultProjection | None = None
        # TASK-38700: attention only this workspace knows (no owner record).
        self._push_attention_projection: PushPanelResultProjection | None = None
        self._push_authorization_dialog_operation_id: int | None = None
        self._push_observer_task: asyncio.Task[None] | None = None
        self._push_settlement_tasks: set[asyncio.Task[None]] = set()
        self._commit_availability: CommitDraftProjection | None = None
        self._commit_draft: _CommitDraftState | None = None
        self._commit_view_phase: Literal[
            "list",
            "form",
            "checking",
            "review",
            "confirming",
            "executing",
            "result",
        ] = "list"
        self._commit_operation_id = 0
        self._commit_operation: RetainedCommitOperation | None = None
        self._commit_review_handle: CommitReviewHandle | None = None
        self._commit_review_projection: CommitPanelReviewProjection | None = None
        self._commit_result_projection: CommitResultProjection | None = None
        self._commit_editor_lease: _EditorReadOnlyLease | None = None
        self._commit_settlement_tasks: set[asyncio.Task[None]] = set()
        self._git_commit_worker: Worker[Any] | None = None
        self._git_commit_child_worker: Worker[Any] | None = None
        self._editor_read_only_leases: dict[object, _EditorReadOnlyLease] = {}
        self._git_panel_widget = LibraryFileNotesGitPanel()
        # The editor itself is retained across parent Library recompositions.
        # Textual calls ``compose`` again when this same workspace object is
        # remounted, so constructing it inside ``compose`` would silently
        # replace the user's draft with a new TextArea instance.
        self._editor_widget = FileNotesEditorTextArea(
            "",
            id="file-notes-editor",
            read_only=True,
        )
        self._search_widget = Input(
            placeholder="File contents…",
            id="file-notes-search",
            value=self._search_query,
        )
        self._tree_widget: Tree[object] = Tree("Files", id="file-notes-tree")
        self._search_results_widget: Tree[object] = Tree(
            "Search results",
            id="file-notes-search-results",
        )
        self._search_results_widget.display = False
        self._reader_items_widget = self._build_reader_items_pane()
        self._reader_work_widget = self._build_reader_work_pane()
        self._reader_shell: LibraryAdaptiveReaderShell | None = None
        self._reader_shell_external = False
        # Placeholder until the first resolve; its default `grip_width` is
        # `PANE_GRIP_WIDTH`, which is what LIBRARY_FILE_NOTES_READER_PROFILE
        # reserves today. It does not have to be kept in step by hand: the
        # shell re-applies `layout.grip_width` on every `sync_layout`, so the
        # first resolved layout corrects a stale grip (task-31952 AC#3).
        self._reader_layout = AdaptiveReaderEffectiveLayout(
            library_open=False,
            items_open=True,
            library_width=0,
            items_width=40,
            reader_width=30,
            priority_pane=None,
        )
        self._standalone_reader_preferences = AdaptiveReaderLayoutPreferences(
            library_open=False,
            items_open=True,
        )

    def _build_reader_items_pane(self) -> Widget:
        """Build the retained Folder navigator role once."""
        # TASK-38982: the hidden work pane's Manage (and Session Git), shown
        # only while the narrow navigator hides that pane.
        self._navigator_manage = Button(
            "Manage", id="file-notes-navigator-manage", compact=True
        )
        self._navigator_manage.display = False
        return Vertical(
            Horizontal(
                Static("Folder files", classes="destination-section", markup=False),
                Button("New", id="file-notes-new", compact=True),
                self._navigator_manage,
                id="file-notes-tree-header",
            ),
            # task-32621 AC#2 (A cap 29, B cap 35): the tree silently omitted
            # notes.csv, meta.yaml, a Canvas folder and an attachments folder.
            # The behaviour is right -- this workspace only ever edits note
            # files (``file_notes_service.SUPPORTED_EXTENSIONS``) -- and it
            # was the only thing on the pane not saying so, which reads as a
            # folder whose contents went missing.
            Static(
                "Lists .md, .markdown, .txt and .text. Other files stay on disk.",
                id="file-notes-tree-scope",
                markup=False,
            ),
            Horizontal(
                Static(
                    "Search",
                    id="file-notes-search-label",
                    classes="file-notes-field-label",
                    markup=False,
                ),
                self._search_widget,
                id="file-notes-search-row",
            ),
            self._tree_widget,
            self._search_results_widget,
            id="file-notes-navigator",
        )

    def _build_reader_work_pane(self) -> Widget:
        """Build the retained incumbent Folder work role once."""
        back = Button(
            back_cue_label("Files"),
            id="file-notes-back",
            compact=True,
        )
        back.display = False
        preview_status = Static(
            "",
            id="file-notes-preview-status",
            markup=False,
        )
        preview_status.display = False
        keep = Button(
            "Keep editing",
            id="file-notes-resolution-keep",
            compact=True,
        )
        keep.tooltip = "Close these choices and leave the conflict open"
        save_new = Button(
            "Save draft as new note",
            id="file-notes-resolution-save-new",
            compact=True,
        )
        save_new.tooltip = (
            "Write the complete draft to the Target path without replacing "
            "an existing file"
        )
        discard = Button(
            "Discard draft and load disk",
            id="file-notes-resolution-discard",
            compact=True,
        )
        discard.tooltip = (
            "Open a separate confirmation before replacing the editor with "
            "the current disk file"
        )
        path_task = Vertical(
            Static(
                self._path_field_label_copy(),
                id="file-notes-path-label",
                classes="file-notes-field-label",
                markup=False,
            ),
            Input(
                placeholder="relative/path.md",
                id="file-notes-path",
                value="",
            ),
            Horizontal(
                Button("Continue", id="file-notes-path-submit", compact=True),
                Button("Cancel", id="file-notes-path-cancel", compact=True),
                classes="file-notes-toolbar",
            ),
            id="file-notes-path-task",
        )
        path_task.display = False
        editor_pane = Vertical(
            back,
            Horizontal(
                Static(
                    "No file selected",
                    id="file-notes-breadcrumb",
                    markup=False,
                ),
                Horizontal(
                    Button("Edit", id="file-notes-edit", compact=True),
                    Button("Manage", id="file-notes-manage", compact=True),
                    id="file-notes-mode-controls",
                    classes="file-notes-toolbar",
                ),
                id="file-notes-work-header",
            ),
            Static(
                _SAVE_STATE_COPY["idle"],
                id="file-notes-save-status",
                markup=False,
            ),
            # task-32615 AC#3: this is where an action RECEIPT belongs -- it
            # was the pane's last child, so "Committed 1 session note as
            # c1db79e…; unrelated changes untouched." and "Commit review
            # ready." both painted directly under the Manage region's
            # "Danger" heading (B caps 44/47/48). Under the breadcrumb and
            # the save state, above both regions, it reads as what it is at
            # every one of the three sizes.
            Static("", id="file-notes-action-status", markup=False),
            preview_status,
            Vertical(
                self._editor_widget,
                Horizontal(
                    Button("Restore", id="file-notes-restore", compact=True),
                    Button(
                        "Export deleted copy",
                        id="file-notes-export-deleted",
                        compact=True,
                    ),
                    Button("Compare", id="file-notes-compare", compact=True),
                    Button(
                        "Resolve conflict",
                        id="file-notes-resolve-conflict",
                        compact=True,
                    ),
                    Button(
                        "Retry save",
                        id="file-notes-recovery-retry",
                        compact=True,
                    ),
                    Button(
                        "Reload from disk",
                        id="file-notes-recovery-reload",
                        compact=True,
                    ),
                    Button(
                        "Save Copy",
                        id="file-notes-recovery-save-copy",
                        compact=True,
                    ),
                    id="file-notes-contextual-actions",
                    classes="file-notes-toolbar",
                ),
                Static(
                    "Choose a safe next step. No option overwrites the disk file.",
                    id="file-notes-resolution-copy",
                    markup=False,
                ),
                Horizontal(
                    keep,
                    save_new,
                    discard,
                    id="file-notes-resolution-actions",
                    classes="file-notes-toolbar",
                ),
                Static(
                    (
                        self._reload_confirmation_copy()
                        if self.reload_confirmation_active
                        else ""
                    ),
                    id="file-notes-reload-confirm-copy",
                    markup=False,
                ),
                Horizontal(
                    Button("Cancel", id="file-notes-reload-cancel", compact=True),
                    Button(
                        "Discard draft and load disk",
                        id="file-notes-reload-confirm",
                        compact=True,
                    ),
                    id="file-notes-reload-confirm-actions",
                    classes="file-notes-toolbar",
                ),
                id="file-notes-edit-region",
            ),
            Vertical(
                Static(
                    "File details & path", classes="destination-section", markup=False
                ),
                Static("No file selected", id="file-notes-exact-path", markup=False),
                Static("", id="file-notes-save-detail", markup=False),
                Static("File actions", classes="destination-section", markup=False),
                Horizontal(
                    Button("Move", id="file-notes-move", compact=True),
                    Button("Reload", id="file-notes-reload", compact=True),
                    Button("Save copy", id="file-notes-save-copy", compact=True),
                    Button(
                        "More file actions",
                        id="file-notes-maintenance-toggle",
                        compact=True,
                    ),
                    id="file-notes-file-actions",
                    classes="file-notes-toolbar",
                ),
                Horizontal(
                    Button("Protect", id="file-notes-protect", compact=True),
                    Button("History", id="file-notes-history", compact=True),
                    Button("Refresh", id="file-notes-refresh", compact=True),
                    id="file-notes-maintenance-actions",
                    classes="file-notes-toolbar",
                ),
                Static("Session Git", classes="destination-section", markup=False),
                Button(
                    "Review session changes (0)",
                    id="file-notes-session-changes",
                    compact=True,
                ),
                self._git_panel_widget,
                Static("Danger", classes="destination-section", markup=False),
                Static("", id="file-notes-delete-confirm-copy", classes="hidden", markup=False),
                Horizontal(
                    Static("", id="file-notes-delete-spacer"),
                    Button(
                        "Cancel",
                        id="file-notes-delete-cancel",
                        classes="hidden",
                        compact=True,
                        disabled=True,
                    ),
                    Button("Delete", id="file-notes-delete", compact=True),
                    classes="file-notes-toolbar",
                ),
                id="file-notes-manage-region",
            ),
            path_task,
            id="file-notes-editor-pane",
        )
        # TASK-34000.30 (N-37, owner approval 2026-12-03, scope A): before a
        # folder is linked the work column holds one centred empty state in
        # place of the editor, beside the Library rail.
        editor_pane.display = self._root is not None
        self._unlinked_choose = Button(
            "Choose folder…",
            id="file-notes-empty-choose",
            classes="console-action-primary",
            compact=True,
        )
        use_configured = Button(
            "Use folder", id="file-notes-empty-use-sync-folder", compact=True
        )
        use_configured.display = False
        reason = Static("", id="file-notes-unlinked-reason", markup=False)
        reason.display = False
        unlinked = Vertical(
            Static("No folder linked", id="file-notes-unlinked-title", markup=False),
            Static(
                FOLDER_FILES_EMPTY_COPY,
                id="file-notes-unlinked-copy",
                classes="destination-purpose",
                markup=False,
            ),
            reason,
            Horizontal(
                self._unlinked_choose,
                use_configured,
                id="file-notes-unlinked-actions",
            ),
            id="file-notes-unlinked-empty",
        )
        unlinked.display = self._root is None
        return Vertical(editor_pane, unlinked, id="file-notes-work")

    def configure_reader_shell(
        self,
        *,
        library_pane: Widget,
        layout: AdaptiveReaderEffectiveLayout,
    ) -> None:
        """Attach the screen-owned Library rail before this workspace mounts."""
        if self.is_attached:
            raise RuntimeError("configure_reader_shell requires a detached workspace")
        self._reader_shell_external = True
        self._reader_layout = layout
        if self._reader_shell is None:
            self._reader_shell = LibraryAdaptiveReaderShell(
                library=library_pane,
                items=self._reader_items_widget,
                work=self._reader_work_widget,
                layout=layout,
                id_prefix="library-file-notes",
                library_label="Library",
                items_label="Folder files",
                id="library-file-notes-reader-shell",
            )
        else:
            self._reader_shell.sync_layout(layout)

    def sync_reader_layout(
        self,
        layout: AdaptiveReaderEffectiveLayout,
        *,
        manual_reopen: PaneName | None = None,
    ) -> None:
        """Patch the mounted shared shell without recomposing its roles."""
        if (
            self._narrow
            and self._narrow_view == "editor"
            and layout.items_open
            and layout.reader_width < _NARROW_WORK_MIN_WIDTH
        ):
            # TASK-38757 re-review: the Files grip reopened the navigator from
            # the narrow editor. That is the navigator view, chosen as Back
            # chooses it, so the work pane hides instead of keeping a sliver.
            self._narrow_view = "navigator"
            self._navigator_chosen = True
            self.query_one("#file-notes-back", Button).display = False
        if (
            self._navigator_hides_work(layout)
            and self._save_state in {"conflict", "error"}
            and not self._navigator_chosen
        ):
            # TASK-38757 re-review: a resize must not hide a failure; show the
            # work pane through the editor view (this re-resolves the layout).
            # An explicit navigator choice (Back, the Files grip) still wins.
            self._set_narrow_view("editor")
            return
        if self._navigator_hides_work(layout):
            layout = replace(
                layout,
                items_width=layout.items_width + layout.reader_width,
                reader_width=0,
            )
        self._reader_layout = layout
        shell = self._reader_shell
        if shell is not None:
            shell.sync_layout(layout, manual_reopen=manual_reopen)
            # task-32173: ``sync_layout`` restores ``items`` from the
            # resolved layout, which knows nothing about whether a folder
            # is linked. Re-assert the root gate here so a resize cannot
            # paint the file panes back into the empty state.
            self._sync_body_panes()
        self._schedule_editor_action_layout()

    def _request_layout_for_link_change(self) -> None:
        """Ask the screen to re-resolve the shared shell when the link changes.

        TASK-34000.30 (N-37, ruling R3): the unlinked layout budgets no file
        list, so once a folder is linked -- picked, or adopted from config
        at activation -- nothing else re-resolves it and the list would stay
        shut. The controller drops the unlinked layout as hysteresis
        (``_library_file_notes_layout_previous``).
        """
        if self._reader_shell_external:
            self.post_message(AdaptiveReaderShellResized())

    def _land_unlinked_focus(self) -> None:
        """Keep a keyboard user's focus on a control they can see pre-link.

        TASK-34000.30 (N-37) review I-1: before a folder is linked the rows
        above the body hide once a folder change ends, and hiding the focused
        Cancel or Choose another let Textual reset focus onto a sibling whose
        own display was on -- inside the hidden row. And the change disables
        the focused empty-state Choose folder…, which dropped focus to
        nothing for the whole wait. Focus in the hidden rows moves to the
        empty state's Choose folder…; focus the change dropped goes to its
        way out while it waits, then back to Choose folder…. A control the
        user moved to elsewhere is never taken. Marked as the app's move,
        so Library records no user focus intent.
        """
        if not self._active or not self.is_mounted or self._root is not None:
            return
        screen = self.screen
        focused = screen.focused
        in_rows = focused is not None and any(
            row is focused or row in focused.ancestors
            for row in self.query("#file-notes-authority, #file-notes-root-row")
        )
        if self._structural_wait is None:
            if not (in_rows or (focused is None and self._unlinked_focus_owed)):
                return
            candidates: tuple[Widget, ...] = (self._unlinked_choose,)
        else:
            if focused is not None or not self._unlinked_focus_owed:
                return
            candidates = tuple(
                self.query(
                    "#library-structural-wait-cancel, "
                    "#file-notes-root-keep-waiting, "
                    "#file-notes-root-choose-another"
                )
            )
        target = next(
            (
                candidate
                for candidate in candidates
                if candidate.focusable
                and all(
                    node.display
                    for node in candidate.ancestors_with_self
                    if isinstance(node, Widget)
                )
            ),
            None,
        )
        if target is None:
            return
        self._unlinked_focus_owed = False
        if hasattr(screen, "_library_notes_programmatic_focus_target"):
            screen._library_notes_programmatic_focus_target = target
        screen.set_focus(target, scroll_visible=False)

    def _navigator_hides_work(self, layout: AdaptiveReaderEffectiveLayout) -> bool:
        """Whether the narrow navigator's work pane would be a sliver."""
        return (
            self._narrow
            and self._narrow_view == "navigator"
            and layout.items_open
            and layout.reader_width < _NARROW_WORK_MIN_WIDTH
        )

    def _set_narrow_view(self, view: Literal["navigator", "editor"]) -> None:
        """Switch the narrow view and re-lay out whichever shell owns it.

        The Library screen resolves an external shell's layout, so it is
        asked to re-resolve: ``_apply_responsive_layout`` alone does not reach
        it (TASK-38757 review: a selected deleted note stayed hidden).
        """
        self._narrow_view = view
        if view == "editor":
            self._navigator_chosen = False
        self._apply_responsive_layout(self.size.width)
        if self._reader_shell_external:
            self._sync_body_panes()
            self.post_message(AdaptiveReaderShellResized())

    def _bring_work_forward(self) -> bool:
        """Show a hidden narrow work pane whose content must be seen.

        TASK-38757 review: below 60 columns the navigator hides the work pane,
        so a failure, a refusal or a path task written there showed nowhere.

        Returns:
            Whether the pane was hidden and is now brought forward.
        """
        if not self._navigator_hides_work(self._reader_layout):
            return False
        self._set_narrow_view("editor")
        return True

    def _focus_once_shown(self, widget: Widget, attempts: int = 20) -> None:
        """Focus ``widget`` once its pane shows again.

        The Library screen re-lays out an external shell a message later, so
        the navigator a cancelled New returns to is not displayed yet.
        """
        if not self._active or not self.is_mounted:
            return
        shown = all(node.display for node in widget.ancestors_with_self)
        if widget.focusable and shown:
            widget.focus()
        elif attempts:
            self.call_after_refresh(self._focus_once_shown, widget, attempts - 1)

    def _ensure_standalone_reader_shell(self) -> LibraryAdaptiveReaderShell:
        """Supply the shared structure for direct workspace harnesses."""
        if self._reader_shell is None:
            self._reader_shell = LibraryAdaptiveReaderShell(
                library=Static(id="file-notes-standalone-library"),
                items=self._reader_items_widget,
                work=self._reader_work_widget,
                layout=self._reader_layout,
                id_prefix="library-file-notes",
                library_label="Library",
                items_label="Folder files",
                id="library-file-notes-reader-shell",
            )
        return self._reader_shell

    @staticmethod
    def _configured_root(value: object) -> Path | None:
        if not isinstance(value, (str, Path)) or not str(value).strip():
            return None
        return Path(value).expanduser()

    @staticmethod
    def _canonical_root(value: object) -> Path | None:
        if not isinstance(value, (str, Path)) or not str(value).strip():
            return None
        return Path(value).expanduser().resolve(strict=False)

    @property
    def root(self) -> Path | None:
        """Return the canonical configured root."""
        return self._root

    @property
    def initialized(self) -> bool:
        """Return whether the initial background scan has completed."""
        return self._initialized

    @property
    def entries(self) -> dict[str, FileNoteEntry]:
        """Return a snapshot of visible active files keyed by relative path."""
        return dict(self._entries)

    @property
    def current_path(self) -> str:
        """Return the open relative path, if any."""
        return self._current_path

    @property
    def current_document(self) -> OpenedFileNote | None:
        """Return the exact-byte baseline for the open editor."""
        return self._opened

    @property
    def session_key(self) -> str:
        """Return the current open/reload editing-session key."""
        return self._session_key

    @property
    def save_state(self) -> SaveState:
        """Return the current editor save state."""
        return self._save_state

    def has_unsaved_editor_state(self) -> bool:
        """Whether the open file is unsaved, read from the live editor (TASK-41049).

        Raises:
            TypeError: An unknown save state, so the backup probe refuses.
        """
        unsaved = self.save_state in {"dirty", "saving", "conflict", "error"}
        if not unsaved and self.save_state not in {"idle", "saved"}:
            raise TypeError("unknown file notes state")
        body = "" if self._opened is None else self._opened.body
        return self._editor_widget.text != body or unsaved

    @property
    def reload_confirmation_active(self) -> bool:
        """Return whether destructive conflict reload awaits a decision."""
        return self._reload_confirmation is not None

    @property
    def conflict_resolution_active(self) -> bool:
        """Return whether the bounded conflict choices are disclosed."""
        return self._conflict_resolution_active

    @property
    def work_mode(self) -> FileNotesWorkMode:
        """Return the visible retained work presentation."""
        return self._work_mode

    @property
    def path_task(self) -> FileNotesPathTask:
        """Return the one active named target-path task."""
        return self._path_task

    @property
    def leave_allowed(self) -> bool:
        """Return whether the retained draft can be left without a flush."""
        binding = self._session_binding
        return (
            not self._root_transitioning
            and not self._path_transitioning
            and not (
                binding is not None and self._session_owner.mutation_active(binding)
            )
            and self._save_state not in {"dirty", "saving", "conflict", "error"}
        )

    def acquire_transition(
        self,
        kind: SessionTransitionKind,
    ) -> Callable[[], None] | Literal[False] | None:
        """Synchronously admit an exact-binding screen or source transition."""
        if kind not in {"screen", "source"}:
            raise ValueError(f"Unsupported workspace transition kind: {kind}")
        binding = self._session_binding
        if binding is None:
            return None
        lease = self._session_owner.try_acquire_transition(binding, kind)
        if lease is None:
            return False
        return lease.release

    @property
    def narrow(self) -> bool:
        """Return whether actual mounted width selected narrow navigation."""
        return self._narrow

    @property
    def navigator_visible(self) -> bool:
        """Return whether the navigator pane is currently displayed."""
        return not self._narrow or self._narrow_view == "navigator"

    @property
    def editor_visible(self) -> bool:
        """Return whether the editor pane is currently displayed."""
        return not self._narrow or self._narrow_view == "editor"

    def _path_field_label_copy(self) -> str:
        """Describe the action context currently represented by the path field."""
        return {
            "new": "New file path",
            "move": "Move file to",
            "save_copy": "Save copy as",
        }.get(self._path_task, "Target path · New / Move / Save copy")

    @staticmethod
    def _update_static_content(target: Static, content: str) -> None:
        """Preserve layout-aware updates while skipping identical timer copy."""
        if target.content != content:
            target.update(content)

    def _sync_work_mode(self) -> None:
        """Toggle retained Edit and Manage presentations without remounting."""
        if not self._active or not self.is_mounted:
            return
        edit = self.query_one("#file-notes-edit-region")
        manage = self.query_one("#file-notes-manage-region")
        edit.display = self._work_mode == "edit"
        manage.display = self._work_mode == "manage"
        edit_button = self.query_one("#file-notes-edit", Button)
        manage_button = self.query_one("#file-notes-manage", Button)
        edit_button.set_class(self._work_mode == "edit", "is-active")
        manage_button.set_class(self._work_mode == "manage", "is-active")
        for button in (edit_button, manage_button):
            # The app-wide active-state rule adds a physical border. These
            # compact mode chips are deliberately one row tall, so keep the
            # semantic class while preventing a selected chip from growing
            # to two rows and clipping its label.
            button.add_class("border-none")
        self._fit_path_surfaces()
        self._sync_editor_action_visibility()
        self._sync_navigator_mode()

    def _sync_path_task_surface(self, *, focus_target: bool = False) -> None:
        """Project the one named path task into the retained target row."""
        if not self._active or not self.is_mounted:
            return
        task = self.query_one("#file-notes-path-task")
        active = self._path_task != "none"
        task.display = active
        self._update_static_content(
            self.query_one("#file-notes-path-label", Static),
            self._path_field_label_copy(),
        )
        submit = self.query_one("#file-notes-path-submit", Button)
        submit.label = {
            "new": "Create",
            "move": "Move",
            "save_copy": (
                "Export exact copy"
                if self._opened is not None and self._opened.is_excerpt
                else "Save Copy"
            ),
        }.get(self._path_task, "Continue")
        submit.disabled = (
            not active or self._root_transitioning or self._path_transitioning
        )
        self.query_one("#file-notes-path-cancel", Button).disabled = not active
        if active and focus_target:
            self.call_after_refresh(self._focus_path_task_input)

    def _focus_path_task_input(self) -> None:
        """Reveal the complete named task before focusing its retained input."""
        task = self.query_one("#file-notes-path-task")
        task.scroll_visible(animate=False, top=True)
        self.query_one("#file-notes-path", Input).focus(scroll_visible=False)

    async def _open_path_task(
        self,
        task: FileNotesPathTask,
        *,
        opener_id: str,
    ) -> bool:
        """Open one guarded target-path task and remember its focus origin."""
        if task == "none":
            self._close_path_task(cancelled=True)
            return True
        if task not in {"new", "move", "save_copy"}:
            raise ValueError(f"Unsupported File Notes path task: {task}")
        service = self._service
        generation = self._root_generation
        binding = self._session_binding
        session_key = self._session_key
        if (
            not self._active
            or not self.is_mounted
            or not self.display
            or self._root_transitioning
            or self._path_transitioning
            or self._shutdown
            or service is None
        ):
            return False
        if task in {"move", "save_copy"} and self._opened is None:
            return False
        path_task_lease: _EditorReadOnlyLease | None = None
        if task in {"new", "move"} and self._opened is not None:
            if binding is None:
                return False
            path_task_lease = self._acquire_editor_read_only(binding)
            if path_task_lease is None:
                return False
            try:
                flushed = await self.flush_pending_work()
            except BaseException:
                path_task_lease.release()
                raise
            if (
                not flushed
                or not self._active
                or not self.is_mounted
                or not self.display
                or self._root_transitioning
                or self._path_transitioning
                or self._shutdown
                or generation != self._root_generation
                or service is not self._service
                or binding != self._session_binding
                or session_key != self._session_key
                or (task == "move" and self._opened is None)
            ):
                path_task_lease.release()
                return False
        if self._path_task != "none":
            self._close_path_task(restore_focus=False)
        self._path_task = task
        self._path_task_opener_id = opener_id
        self._path_task_editor_lease = path_task_lease
        path = self.query_one("#file-notes-path", Input)
        path.value = self._current_path if task == "move" else ""
        # New opens from the navigator; its form is in the work pane.
        self._path_task_brought_work_forward = self._bring_work_forward()
        self._sync_path_task_surface(focus_target=True)
        return True

    def _close_path_task(
        self,
        *,
        restore_focus: bool = True,
        cancelled: bool = False,
    ) -> None:
        """Close the named task and restore its actual invoking control."""
        closed_task = self._path_task
        opener_id = self._path_task_opener_id
        brought_forward = self._path_task_brought_work_forward
        self._path_task_brought_work_forward = False
        self._path_task = "none"
        self._path_task_opener_id = ""
        path_task_lease = self._path_task_editor_lease
        self._path_task_editor_lease = None
        if path_task_lease is not None:
            path_task_lease.release()
        self._sync_path_task_surface()
        returned = (
            cancelled
            and brought_forward
            and self._active
            and self._narrow
            and self._narrow_view == "editor"
        )
        if returned:
            # TASK-38757 re-review: the task brought the hidden work pane
            # forward from the navigator, so a cancel goes back there.
            self._set_narrow_view("navigator")
        if (
            not restore_focus
            or not opener_id
            or not self._active
            or not self.is_mounted
        ):
            return
        matches = self.query(f"#{opener_id}")
        if not matches:
            return
        opener = matches.first(Button)
        if returned:
            self.call_after_refresh(self._focus_once_shown, opener)
            return
        opener_is_visible = opener.display and all(
            ancestor.display for ancestor in opener.ancestors if ancestor is not self
        )
        if opener_is_visible and not opener.disabled:
            self.call_after_refresh(opener.focus)
            return
        if self._work_mode == "manage":
            fallback_ids = (
                ("file-notes-save-copy", "file-notes-manage")
                if closed_task == "save_copy"
                else ("file-notes-manage",)
            )
            for fallback_id in fallback_ids:
                fallback = self.query_one(f"#{fallback_id}", Button)
                if fallback.display and not fallback.disabled:
                    self.call_after_refresh(fallback.focus)
                    return
        editor = self.query_one("#file-notes-editor", TextArea)
        if self._work_mode == "edit" and editor.display:
            self.call_after_refresh(editor.focus)

    def cancel_path_task(self) -> bool:
        """Cancel a visible path task for the screen-level guarded Escape path."""
        if self._path_task == "none":
            return False
        self._close_path_task(restore_focus=True, cancelled=True)
        return True

    async def _submit_path_task(self) -> bool:
        """Execute the active task through its incumbent validation/service seam."""
        task = self._path_task
        if task == "none":
            return False
        if task == "new":
            succeeded = await self._execute_new_file()
        elif task == "move":
            succeeded = await self._execute_move_file()
        else:
            opened = self._opened
            action = (
                "Export exact copy"
                if opened is not None and opened.is_excerpt
                else "Save draft as copy"
            )
            succeeded = await self._save_editor_copy(action)
        if succeeded:
            self._close_path_task(restore_focus=True)
        return succeeded

    @staticmethod
    def _large_file_preview_copy(opened: OpenedFileNote) -> str:
        """Describe an exact-size preview without implying editable content."""
        return (
            f"Read-only excerpt: first {LARGE_FILE_EXCERPT_CHARS:,} body "
            f"characters. Exact size: {opened.character_count:,} characters · "
            f"{opened.size:,} bytes."
        )

    @staticmethod
    def _frontmatter_disclosure_copy(opened: OpenedFileNote) -> str:
        """Say that hidden frontmatter exists and survives an edit.

        task-32264: the editor shows the body only, and writes the
        frontmatter back byte-for-byte -- so an Obsidian user had no way
        to know whether their properties survived the round trip. The
        answer is that they do; this says so.
        """
        lines = opened.frontmatter_lines
        # Two whole sentences rather than interpolated fragments: three
        # words have to agree (line/lines, is/are, it/they), and the
        # plural wording is the one that ships (review F8).
        if lines == 1:
            return (
                "1 line of YAML frontmatter above this body is hidden here "
                "and kept exactly as it is on disk."
            )
        return (
            f"{lines} lines of YAML frontmatter above this body are hidden "
            "here and kept exactly as they are on disk."
        )

    def _sync_large_file_preview(self) -> None:
        """Render or hide what the editor is NOT showing of the open file.

        Two disclosures share the one line: the large-file excerpt, and
        the preserved-but-hidden YAML frontmatter (task-32264).
        """
        if not self._active or not self.is_mounted:
            return
        status = self.query_one("#file-notes-preview-status", Static)
        opened = self._opened
        disclosures = []
        if opened is not None and opened.is_excerpt:
            disclosures.append(self._large_file_preview_copy(opened))
        if opened is not None and opened.frontmatter_lines:
            disclosures.append(self._frontmatter_disclosure_copy(opened))
        if not disclosures:
            status.update("")
            status.display = False
            return
        status.update(" · ".join(disclosures))
        status.display = True

    def compose(self) -> ComposeResult:
        yield Static(
            self._authority_copy(),
            id="file-notes-authority",
            markup=False,
        )
        with Horizontal(id="file-notes-root-row"):
            root_status = _FolderRowStatus(
                "Choose a notes folder.",
                id="file-notes-root-status",
                markup=False,
                refit=self._fit_root_status,
            )
            # task-2850: match ``_update_root_surface``'s class so the very
            # first paint (before ``on_mount`` runs) already keeps the
            # prompt and its button adjacent when no root is configured.
            root_status.set_class(self._root is None, "-empty-root")
            yield root_status
            yield Button(
                "Details",
                id="file-notes-root-details",
                compact=True,
            )
            yield Button(
                "Choose folder…",
                id="file-notes-choose-root",
                compact=True,
            )
            # TASK-36513: shown only while a restored pairing awaits review
            # (``_update_root_surface``); always shown, it left a linked
            # folder's status 11 cells at 60 columns.
            review = Button("Review…", id="file-notes-recovery-review", compact=True)
            review.tooltip = "Review the recovered folder pairing"
            review.display = False
            yield review
            # task-32055: the way out of a structural wait, next to the
            # control that starts one. Display-toggled (never conditionally
            # yielded) so the in-place wait updates always find it.
            structural_cancel = Button(
                "Cancel",
                id="library-structural-wait-cancel",
                compact=True,
            )
            structural_cancel.display = False
            yield structural_cancel
            # task-32121: the two decisions a slow scan actually leaves the
            # user. task-32136: and the folder they already configured.
            # All display-toggled, like the Cancel above them.
            for label, button_id in (
                ("Keep waiting", "file-notes-root-keep-waiting"),
                ("Choose another", "file-notes-root-choose-another"),
                ("Use folder", "file-notes-use-sync-folder"),
            ):
                optional = Button(label, id=button_id, compact=True)
                optional.display = False
                yield optional
        # task-32136's purpose line moved into the unlinked empty state
        # (``#file-notes-unlinked-copy``, TASK-34000.30 N-37).
        with Horizontal(id="file-notes-body"):
            yield self._ensure_standalone_reader_shell()

    def _authority_copy(self, session_git_count: int | None = None) -> str:
        """Return the authority/Git channel only."""
        if session_git_count is None:
            binding = self._session_binding
            changes = (
                () if binding is None else self._session_owner.snapshot(binding).changes
            )
            session_git_count = len(coalesce_session_changes(changes))
        return self._status_channels(session_git_count).authority_git

    def _status_channels(
        self, session_git_count: int | None = None
    ) -> NotesStatusChannels:
        """Project current async inputs through the pure status resolver."""
        binding = self._session_binding
        if session_git_count is None:
            changes = (
                () if binding is None else self._session_owner.snapshot(binding).changes
            )
            session_git_count = len(coalesce_session_changes(changes))
        git_failure = ""
        git_uncertain = ""
        commit_result = self._commit_result_projection
        if self._commit_view_phase == "result" and commit_result is not None:
            if commit_result.outcome.state == "failed_unchanged":
                git_failure = "Commit failed"
            elif commit_result.outcome.state == "uncertain":
                git_uncertain = "Commit outcome uncertain"
        if self._git_last_action is not None and self._git_last_action.complete:
            git_failure = git_failure or self._git_last_action.text.removeprefix(
                "Last action: "
            )
        git_failure = git_failure or self._git_status_failure
        if not git_uncertain and self._push_phase == "needs_attention":
            git_uncertain = "Push outcome needs attention"
        commit_running = {
            "checking": "Checking commit…",
            "confirming": "Checking commit…",
            "executing": "Committing…",
        }.get(self._commit_view_phase, "")
        status_task = self._git_status_task
        status_checking = bool(
            status_task is not None
            and not status_task.done()
            and self._git_status_task_binding == self._session_binding
        )
        git_running = (
            commit_running
            or {
                "checking": "Checking push…",
                "pushing": "Pushing…",
            }.get(self._push_phase, "")
            or self._git_action_running
            or ("Checking Git…" if status_checking else "")
        )
        opened = self._opened
        authority_failure = ""
        authority_uncertain = ""
        authority_running = ""
        if self._root is not None and self._root_offline is True:
            authority_failure = "Folder unavailable"
        elif self._refresh_failure:
            authority_failure = "Refresh failed"
        elif self._runtime_warning:
            authority_uncertain = "Folder warning"
        elif self._root_transitioning:
            authority_running = "Changing folder…"
        elif self._path_transitioning:
            authority_running = "File operation…"
        elif self._root is not None and self._root_offline is None:
            authority_running = "Checking folder…"
        return resolve_file_note_status_channels(
            root=self._root,
            file_open=opened is not None,
            repository_confirmed=self._repository_confirmed_for(binding),
            conflict=self._save_state == "conflict",
            unavailable=self._root is None or self._root_offline is True,
            read_only=opened is not None and not opened.editable,
            exact_export_available=opened is not None and opened.is_excerpt,
            save_failed=self._save_state == "error",
            saving=self._save_state == "saving",
            dirty=self._save_state == "dirty",
            git_failure=git_failure,
            git_uncertain=git_uncertain,
            git_running=git_running,
            git_changes=session_git_count,
            authority_failure=authority_failure,
            authority_uncertain=authority_uncertain,
            authority_running=authority_running,
        )

    def _repository_confirmed_for(self, binding: SessionBinding | None) -> bool:
        """Return whether a repository check has succeeded for ``binding``."""
        if binding is None:
            return False
        if self._session_owner.snapshot(binding).trusted_repository is not None:
            return True
        return self._repository_probe_binding == binding and self._repository_confirmed

    def _ensure_repository_probe(self) -> None:
        """Run the one ``git rev-parse`` discovery this binding has not had."""
        binding = self._session_binding
        service = self._session_git_service()
        if (
            binding is None
            or service is None
            or self._repository_probe_binding == binding
        ):
            return
        self._repository_probe_binding = binding
        self._repository_confirmed = False
        self._repository_probe_worker = self.run_worker(
            self._probe_repository(binding, service),
            name="file-notes-repository-probe",
            group="file-notes-repository-probe",
            exclusive=True,
        )

    async def _probe_repository(
        self,
        binding: SessionBinding,
        service: _SessionGitService,
    ) -> None:
        try:
            discovery = await service.discover(binding)
        except RuntimeError as error:
            if type(error) is not RuntimeError or error.args != ("file_notes_maintenance_paused",):
                raise
            # A queued probe has not acquired a maintenance lifetime yet.
            # Let a later ordinary status refresh try this same binding again.
            if self._repository_probe_binding == binding:
                self._repository_probe_binding = None
                self._repository_confirmed = False
            return
        if self._repository_probe_binding != binding:
            return
        confirmed = discovery.state == "ready"
        if confirmed != self._repository_confirmed:
            self._repository_confirmed = confirmed
            self._render_status_channels()

    def _render_status_channels(self, session_git_count: int | None = None) -> None:
        """Render both header channels from one deterministic projection."""
        if not self._active or not self.is_mounted:
            return
        self._ensure_repository_probe()
        channels = self._status_channels(session_git_count)
        content = channels.content_recovery
        if channels.safe_next_action:
            content = f"{content} Next: {channels.safe_next_action}."
        detail = self._save_detail.strip()
        # task-32552: acquire the whole header or render none of it, as
        # ``_render_session_git_label`` already does. ``is_mounted`` above is
        # true before ``compose``'s children have all landed, so a call from
        # the initialize worker -- or from ``_probe_repository``, which this
        # task added as a second entry point -- could raise ``NoMatches`` out
        # of a worker and take the app down at teardown. Returning also keeps
        # the three Statics consistent: the old order updated save status and
        # then exploded on authority.
        try:
            status = self.query_one("#file-notes-save-status", Static)
            save_detail = self.query_one("#file-notes-save-detail", Static)
            authority = self.query_one("#file-notes-authority", Static)
        except NoMatches:
            return
        self._update_static_content(status, content)
        status.tooltip = detail or None
        self._update_static_content(
            save_detail, f"Content detail: {detail}" if detail else ""
        )
        save_detail.display = bool(detail)
        self._update_static_content(authority, channels.authority_git)

    def on_mount(self) -> None:
        """Start background initialization and polling for this mount."""
        if self._shutdown:
            return
        self._active = True
        self._apply_responsive_layout(self.size.width)
        self._fit_path_surfaces()
        self._set_save_state(self._save_state, self._save_detail)
        self._sync_large_file_preview()
        self._set_action_status(self._action_detail)
        self._sync_work_mode()
        self._sync_path_task_surface()
        self._update_root_surface()
        self._sync_navigator_mode()
        if self._search_paths:
            self._rebuild_search_results(self._search_paths)
        self._rehydrate_git_presentation()
        self._update_controls()
        self.run_worker(
            self._initialize(),
            name="file-notes-initialize",
            group="file-notes-initialize",
            exclusive=True,
        )
        self._poll_timer = self.set_interval(
            self._poll_interval,
            self._start_poll,
            pause=False,
        )
        if self._save_task is not None and not self._save_task.done():
            self._attach_save_observer(self._save_task)
        elif self._save_state == "saving":
            self._set_save_state("dirty", "save interrupted")
            self._arm_autosave()
        elif self._save_state == "dirty":
            self._arm_autosave()

    def on_unmount(self) -> None:
        """Pause timers; Textual cancels node workers during removal."""
        self._pairing_review_generation += 1
        self._active = False
        # Source and breakpoint transitions keep this workspace mounted, but
        # an explicit host removal still lets Textual prune the composed shell.
        # Rebuild that disposable shell wrapper on a later remount while
        # retaining the incumbent editor, navigator, Git, and recovery roles.
        self._reader_shell = None
        self._reader_items_widget = self._build_reader_items_pane()
        self._reader_work_widget = self._build_reader_work_pane()
        if self._save_state == "saving" and (
            self._save_task is None or self._save_task.done()
        ):
            self._save_state = "dirty"
            self._save_detail = "save interrupted"
        for timer in (
            self._poll_timer,
            self._autosave_timer,
            self._git_refresh_timer,
            # task-32121: the folder-change patience repaint repeats now,
            # and only the wait settling stops it -- which a scan parked in
            # an uninterruptible syscall never does (review round 2).
            self._structural_wait_timer,
        ):
            if timer is not None:
                timer.stop()
        self._poll_timer = None
        self._autosave_timer = None
        self._git_refresh_timer = None
        self._structural_wait_timer = None
        self._poll_worker = None
        self._save_worker = None
        self._git_status_worker = None
        self._git_action_worker = None
        self._git_commit_worker = None
        self._git_commit_child_worker = None
        self._editor_action_layout_sync_scheduled = False

    async def shutdown(self) -> None:
        """Permanently close this workspace's owned replica once."""
        with self._runtime_lock:
            if self._shutdown:
                return
            self._shutdown = True
            self._active = False
        for timer in (
            self._poll_timer,
            self._autosave_timer,
            self._git_refresh_timer,
            # task-32121: the folder-change patience repaint repeats now,
            # and only the wait settling stops it -- which a scan parked in
            # an uninterruptible syscall never does (review round 2).
            self._structural_wait_timer,
        ):
            if timer is not None:
                timer.stop()
        self._poll_timer = None
        self._autosave_timer = None
        self._git_refresh_timer = None
        self._structural_wait_timer = None
        save_task = self._save_task
        if save_task is not None and not save_task.done():
            try:
                await asyncio.shield(save_task)
            except (asyncio.CancelledError, Exception):
                pass
        # task-34382 (ADR-351): the session-end retention pass, after any
        # in-flight save settles and before the owner/replica retire.
        # PR #3016 review finding 10: the service reports replica cleanup
        # failures as results, so the result is inspected too -- a failed
        # session-end sweep must not leave zero trace. Both paths log via
        # the module logger: shutdown routinely runs after the Textual app
        # has exited, where the DOM ``self.log`` raises NoActiveAppError.
        service = self._service
        if service is not None:
            try:
                retention = await asyncio.to_thread(service.enforce_retention)
            except Exception as error:
                logger.warning(f"File Notes retention cleanup failed: {error}")
            else:
                if not retention.succeeded:
                    logger.warning(
                        "File Notes retention cleanup failed: {}",
                        retention.message or retention.status,
                    )
        if self._owns_session_owner:
            await asyncio.to_thread(self._session_owner.shutdown)
        elif self._owns_replica:
            await asyncio.to_thread(
                self._session_owner.wait_for_root_commit,
            )
        owner_thread = self._replica_thread
        if self._owns_replica and owner_thread is not None:
            try:
                await asyncio.get_running_loop().run_in_executor(
                    owner_thread, self._close_owned_replica
                )
            finally:
                owner_thread.shutdown(wait=False)

    def _close_owned_replica(self) -> None:
        with self._runtime_lock:
            replica = self._replica
            if replica is None:
                return
            service = self._service
            if service is not None:
                service.close()
            else:
                with self._service_lock:
                    replica.close()
            self._replica = None
            self._service = None

    def on_resize(self, event: Resize) -> None:
        """Choose wide or narrow panes from the mounted workspace width."""
        self._reset_path_fit_budget()
        self._apply_responsive_layout(event.size.width)
        self.call_after_refresh(self._fit_root_status)

    async def _initialize(self) -> None:
        generation = self._root_generation
        expected_binding = (
            self._session_binding
            if self._session_binding is not None
            else self._initial_session_binding
        )
        previous_service = self._service
        was_initialized = self._initialized
        # Read before the worker: ``_build_runtime`` adopts the root itself.
        was_linked = self._root is not None
        root, replica, service, warning = await asyncio.to_thread(
            self._build_runtime,
            generation,
            expected_binding,
        )
        if not self._active or generation != self._root_generation:
            return
        resuming = was_initialized and service is previous_service
        self._root = root
        self._replica = replica
        self._service = service
        self._runtime_warning = warning
        self._update_root_surface()
        self._update_controls()
        if (root is not None) != was_linked:
            # The configured folder is adopted here, after the screen's first
            # resolve already ran unlinked -- a link like any other.
            self._request_layout_for_link_change()
        if service is None:
            self._initialized = True
            self._update_root_surface()
            self._update_controls()
            return
        if resuming:
            result = await asyncio.to_thread(service.reconcile)
            deleted = await self._load_deleted_paths(
                replica=replica,
                service=service,
            )
            if (
                not self._active
                or generation != self._root_generation
                or service is not self._service
            ):
                return
            if not self._apply_reconcile(result, deleted):
                return
            await self._handle_open_external_change(result, resuming=True)
            if (
                self._active
                and generation == self._root_generation
                and service is self._service
                and self._save_state == "dirty"
            ):
                self._arm_autosave()
            return
        result = await asyncio.to_thread(service.scan)
        deleted = await self._load_deleted_paths(replica=replica, service=service)
        if (
            not self._active
            or generation != self._root_generation
            or service is not self._service
        ):
            return
        self._initialized = True
        self._apply_scan(result, deleted)

    def _build_runtime(
        self,
        expected_generation: int,
        _expected_binding: SessionBinding | None,
        *,
        bind_session: bool = True,
    ) -> tuple[
        Path | None,
        FileNotesReplica | None,
        FileNotesService | None,
        str,
    ]:
        with self._runtime_lock:
            if self._shutdown:
                return self._root, self._replica, None, ""
            configured_root = self._root
            if self._root_seed is _UNSET and configured_root is None:
                configured_root = get_cli_setting("file_notes", "root", None)
            root = self._canonical_root(configured_root)
            replica = self._replica
            previous_replica = replica
            warning = ""
            if self._replica_seed is _UNSET and replica is None:
                try:
                    replica_path = self._replica_path or (
                        get_user_data_dir() / "file_notes.sqlite"
                    )
                    if self._replica_thread is None:
                        self._replica_thread = ThreadPoolExecutor(
                            1, thread_name_prefix="file-notes-replica"
                        )
                    replica = self._replica_thread.submit(
                        FileNotesReplica, replica_path
                    ).result()
                    # Keep the handle even if the awaiting mount is cancelled.
                    # A rapid remount will reuse it instead of opening a second
                    # connection after the background thread completes.
                    self._replica = replica
                except Exception as error:
                    replica = None
                    warning = f"Recovery unavailable: {error}"
            generation_is_current = expected_generation == self._root_generation
            if not bind_session or not generation_is_current:
                return root, replica, self._service, warning

        stable_root = self._session_owner.acquire_stable_root(root)
        if stable_root is None:
            return root, replica, None, warning
        try:
            binding = stable_root.binding
            root = None if binding is None else Path(binding.root_key)
            with self._runtime_lock:
                if self._shutdown:
                    return self._root, self._replica, None, warning
                if expected_generation != self._root_generation:
                    return self._root, self._replica, self._service, warning
                service = self._service
                if root is None:
                    service = None
                elif (
                    service is None
                    or service.root_key != str(root)
                    or previous_replica is not replica
                    or self._session_binding != binding
                ):
                    assert binding is not None
                    service = FileNotesService(
                        root,
                        replica,
                        operation_lock=self._service_lock,
                        session_owner=self._session_owner,
                        session_binding=binding,
                    )
                self._root = root
                self._replica = replica
                self._service = service
                self._session_binding = binding
                self._runtime_warning = warning
                return root, replica, service, warning
        finally:
            stable_root.release()

    async def _commit_root_candidate(
        self,
        root: Path,
        service: FileNotesService,
        result: ScanResult,
        deleted: tuple[str, ...],
        generation: int,
        expected_binding: SessionBinding | None,
        *,
        persist: bool,
    ) -> bool:
        previous_root = self._root
        with self._runtime_lock:
            if (
                self._shutdown
                or not self._active
                or generation != self._root_generation
                or service.root_key != str(root)
            ):
                return False
            reservation = self._session_owner.try_reserve_root(
                root,
                expected_binding=expected_binding,
            )
        if reservation is None:
            return False

        cancellation: asyncio.CancelledError | None = None
        persistence_warning = ""
        try:
            if persist:
                persistence_task = asyncio.create_task(
                    asyncio.to_thread(
                        apply_settings_mutation_to_cli_config,
                        {"file_notes": {"root": str(root)}},
                    )
                )
                while not persistence_task.done():
                    try:
                        await asyncio.shield(persistence_task)
                    except asyncio.CancelledError as error:
                        if cancellation is None:
                            cancellation = error
                    except BaseException:
                        break
                try:
                    persistence = persistence_task.result()
                except BaseException as error:
                    if cancellation is not None:
                        raise cancellation from error
                    raise
                if not persistence.file_replaced:
                    if cancellation is not None:
                        raise cancellation
                    return False
                if persistence.failure_phase == "cache_reload":
                    persistence_warning = (
                        "Root saved, but configuration cache reload failed."
                    )

            def publish(binding: SessionBinding) -> None:
                binding_changed = binding != self._session_binding
                if binding_changed:
                    self._clear_git_last_action()
                    self._invalidate_commit_binding(
                        "Selected notes root changed; the commit draft was cleared."
                    )
                    self._git_observed_changes = None
                    # task-11: the new binding's log is a different fact
                    # stream; force its first refresh to run.
                    self._git_observed_change_version = None
                    self._git_status_task = None
                    self._git_status_task_binding = None
                    self._git_status_failure = ""
                    self._git_action_running = ""
                    if self._active and self.is_mounted:
                        self._git_panel_widget.render_unavailable(
                            "Selected notes root changed. Open Review session "
                            "changes to check the new root."
                        )
                service._bind_session_owner(self._session_owner, binding)
                self._root = root
                self._session_binding = binding
                self._service = service
                # PR #3016 review finding 8: the export-deleted fallback
                # belongs to THIS root's tombstone refusals only. A newly
                # adopted root never inherits the marker -- not even when
                # it carries a same-named tombstone.
                self._restore_refusal_path = ""
                self._clear_open_document(
                    announce_identity_cleared=previous_root == root
                )
                self._initialized = True
                self._apply_scan(
                    result,
                    deleted,
                    additional_warning=persistence_warning,
                )

            # Atomic file replacement is the point of no return. There is
            # deliberately no await between observing it and synchronously
            # aligning the owner, service, workspace, and scan projection under
            # this reservation.
            with self._runtime_lock:
                reservation.commit(publish)
            if previous_root != self._root:
                self.post_message(FileNotesRootChanged(root).set_sender(self))
                if previous_root is None:
                    self._request_layout_for_link_change()
            if cancellation is not None:
                raise cancellation
            return True
        finally:
            reservation.release()

    async def _enforce_retention(
        self,
        service: FileNotesService,
        generation: int,
    ) -> str | None:
        """Run one ADR-351 retention pass for a scanned root (task-34382).

        Args:
            service: Service bound to the root candidate just scanned.
            generation: Root generation the candidate belongs to.

        Returns:
            A warning to surface, or ``None`` when cleanup ran clean.
        """
        try:
            result = await asyncio.to_thread(service.enforce_retention)
        except Exception as error:
            return f"Retention cleanup failed: {error}"
        if self._path_result_is_stale(service, generation):
            return None
        if not result.succeeded:
            return f"Retention cleanup failed: {result.message or result.status}"
        return None

    async def _read_replica(self, read: Callable[..., Any], *args: object) -> Any:
        """Run one direct replica read that quit can close behind (TASK-38711).

        These reads skip the service lock. ``_core_closing`` silently refuses
        to close a file-backed replica while one is in flight, and a closed one
        reopens on its next use. So an owned replica's reads share its owner
        thread, where the close queues behind them, and a read that starts once
        quit has begun returns None without touching the replica.
        """

        def run() -> Any:
            return None if self._shutdown else read(*args)

        owner = self._replica_thread
        if self._shutdown:
            return None
        if owner is None:
            return await asyncio.to_thread(run)
        return await asyncio.get_running_loop().run_in_executor(owner, run)

    async def _load_deleted_paths(
        self,
        *,
        replica: FileNotesReplica | None = None,
        service: FileNotesService | None = None,
    ) -> tuple[str, ...]:
        replica = self._replica if replica is None else replica
        service = self._service if service is None else service
        if replica is None or service is None:
            return ()
        try:
            paths = await self._read_replica(replica.list_deleted, service.root_key)
        except Exception as error:
            self._runtime_warning = f"Recovery unavailable: {error}"
            return ()
        return tuple(paths or ())

    def _apply_scan(
        self,
        result: ScanResult,
        deleted: tuple[str, ...],
        *,
        additional_warning: str = "",
    ) -> bool:
        self._adopt_scan_state(
            result,
            deleted,
            additional_warning=additional_warning,
        )
        return self._render_scan_state()

    def _adopt_scan_state(
        self,
        result: ScanResult,
        deleted: tuple[str, ...],
        *,
        additional_warning: str = "",
    ) -> None:
        """Install a scan projection without requiring mounted widgets."""
        self._entries = {entry.relative_path: entry for entry in result.entries}
        self._entries_folded = tuple(
            path.casefold() for path in self._entries
        )
        self._deleted_paths = deleted
        self._root_offline = result.offline
        self._clear_refresh_failure()
        self._runtime_warning = "; ".join(
            warning
            for warning in (result.replica_warning, additional_warning)
            if warning
        )

    def _render_projection(
        self,
        *,
        offline: bool | None,
        rebuild_tree: bool,
    ) -> bool:
        """Best-effort render after state adoption across widget teardown."""
        if not self._active or not self.is_mounted or not self.children:
            return False
        try:
            self._update_root_surface(offline=offline)
            if rebuild_tree:
                self._rebuild_tree()
            self._refresh_active_search()
            self._refresh_session_changes()
            self._update_controls()
        except NoMatches:
            # Textual removes descendants before this widget's ``on_unmount``
            # flips ``_active``. A polling/scan worker may therefore pass its
            # lifecycle guard just before the projection nodes disappear.
            return False
        return True

    def _render_scan_state(self) -> bool:
        """Render the installed scan projection when the widget tree is live."""
        return self._render_projection(
            offline=self._root_offline,
            rebuild_tree=True,
        )

    def _apply_reconcile(
        self,
        result: ReconcileResult,
        deleted: tuple[str, ...],
    ) -> bool:
        new_entries = {entry.relative_path: entry for entry in result.entries}
        navigator_changed = (
            new_entries != self._entries or deleted != self._deleted_paths
        )
        self._entries = new_entries
        self._entries_folded = tuple(
            path.casefold() for path in self._entries
        )
        self._deleted_paths = deleted
        self._root_offline = result.offline
        self._runtime_warning = result.replica_warning or ""
        self._clear_refresh_failure()
        return self._render_projection(
            offline=result.offline,
            rebuild_tree=navigator_changed,
        )

    def _clear_refresh_failure(self) -> None:
        """A healthy pass ends a failed reconcile's report (TASK-38982)."""
        if self._refresh_failure:
            self._refresh_failure = ""
            if self._action_detail.startswith("Refresh failed:"):
                self._action_detail = ""

    def _show_root_row_button(
        self,
        selector: str,
        visible: bool,
        *,
        label: str | None = None,
    ) -> None:
        """Toggle one optional folder-row control without assuming it exists."""
        try:
            button = self.query_one(selector, Button)
        except NoMatches:
            return
        # Compared as painted: an escaped label (``Use \[b]vault``) never
        # equals its own rendering, and would relabel on every call.
        if label is not None and str(button.label) != str(
            button.validate_label(label)
        ):
            button.label = label
            # A label write repaints without re-layout (lessons-textual,
            # TASK-34000.22): "Change…" kept "Choose folder…"'s 18 cells.
            button.refresh(layout=True)
            if button.parent is not None:
                button.parent.refresh(layout=True)
        button.display = visible

    def _structural_wait_line(self, wait: StructuralWait) -> str:
        """Return the busy row's line for one in-flight folder change.

        task-32121: past the patience window the shared helper's line ends
        in ``· Cancel``, which sat beside the actual Cancel button and read
        as a second control with the same label. This surface reports how
        far the scan has actually got instead, and the decisions are the
        buttons in the same row -- measured, not stylistic: at 120 columns
        the row leaves the status 46 cells, so a line naming both choices
        as well elides to ``Changing folder… · sti...ting · Choose another``.
        """
        now = monotonic()
        if not wait.is_slow(now):
            return wait.status_line(now)
        entries = self._root_scan_entries
        progress = f"{entries:,} entries so far" if entries else "still working"
        return f"{wait.label}… · {progress}"

    def _configured_sync_folder(self) -> Path | None:
        """Return the configured notes folder to offer by name, when usable.

        task-32136: a user who already configured a notes folder should be
        offered it by name instead of being sent to a file picker that
        opens on their home directory.

        task-32180: ``[file_notes] root`` -- the key this mode itself writes
        on every successful folder change -- is read first; the legacy
        ``[notes] sync_directory`` (TASK-21112 calls it that) stays the
        fallback for a profile that has never linked a folder here.

        Both are config-derived input, so they go through
        ``path_validation`` (review round 2) rather than straight to
        ``is_dir()``: a relative spelling would otherwise resolve against
        whatever directory the app was launched from.
        """
        for section, key in (("file_notes", "root"), ("notes", "sync_directory")):
            raw = get_cli_setting(section, key, None)
            if not isinstance(raw, str) or not raw.strip():
                continue
            try:
                return validate_existing_absolute_directory(
                    Path(raw).expanduser()
                )
            except (OSError, ValueError):
                continue
        return None

    def _sync_body_panes(self) -> None:
        """Keep the Library rail; make only the file panes wait for a folder.

        task-32173: Folder files is a mode of Notes (task-32136 user
        decision), so its rail belongs on screen from the first frame, not
        after a folder is linked. The body itself stays mounted --
        display-gating it left the reader shell with zero width, so the
        adaptive layout never resolved at all and the rail could not open
        even at 235 columns.

        TASK-34000.30 (N-37, owner approval 2026-12-03, scope A): before a
        folder is linked the work column shows the one centred empty state
        in place of the editor, and the rail's grip shows wherever a rail
        can be seated, so the rail collapses and reopens as on every other
        Library route. Below that width the empty state takes the canvas.
        """
        linked = self._root is not None
        shell = self._reader_shell
        if shell is not None:
            # ``library`` is deliberately absent: the resolver owns it.
            shell.items.display = linked and shell.effective_layout.items_open
            shell.items_grip.display = linked
            # TASK-34000.30 (N-37): the rail's grip belongs to every width
            # that can seat a rail; below that the block takes the width.
            shell.library_grip.display = (
                linked or self.size.width >= LIBRARY_EMERGENCY_WIDTH
            )
            hides_work = linked and self._navigator_hides_work(shell.effective_layout)
            shell.work.display = not hides_work
            self._navigator_manage.display = linked and hides_work
        for selector, shown in (
            ("#file-notes-editor-pane", linked),
            ("#file-notes-unlinked-empty", not linked),
        ):
            try:
                self.query_one(selector).display = shown
            except NoMatches:
                pass
        try:
            body = self.query_one("#file-notes-body")
        except NoMatches:
            return
        # An unlinked body must not claim its ``min-height`` back from the
        # folder row a folder change shows on a short terminal.
        body.set_class(not linked, "-no-root")

    def _update_root_surface(self, *, offline: bool | None = None) -> None:
        if not self._active or not self.is_mounted or not self.children:
            return
        try:
            status = self.query_one("#file-notes-root-status", Static)
            details = self.query_one("#file-notes-root-details", Button)
            choose = self.query_one("#file-notes-choose-root", Button)
        except NoMatches:
            return
        self._sync_body_panes()
        binding = self._session_binding
        mutation_active = binding is not None and self._session_owner.mutation_active(
            binding
        )
        choose.disabled = (
            self._root_transitioning or self._path_transitioning or mutation_active
        )
        # TASK-34000.30 (N-37): pre-link, the empty state's Choose folder…
        # follows the row's own gate, and the rows above the body are hidden
        # -- except during a folder change, whose wait controls live there.
        focused = self.screen.focused
        if (
            self._root is None
            and (choose.disabled or self._structural_wait is not None)
            and focused is not None
            and any(
                empty in focused.ancestors_with_self
                for empty in self.query("#file-notes-unlinked-empty")
            )
        ):
            # Review I-1 / N-1: a change started from the empty state takes
            # both its buttons away (Choose folder… disabled, Use <folder>
            # hidden), so whichever held focus drops it to nothing.
            self._unlinked_focus_owed = True
        self._unlinked_choose.disabled = choose.disabled
        unlinked = self._root is None and self._structural_wait is None
        if unlinked:
            # Review I-1: off the rows BEFORE they hide. Hiding a focused
            # control let Textual pick a sibling whose own display was on,
            # inside the hidden row.
            self._land_unlinked_focus()
        elif self._root is not None:
            self._unlinked_focus_owed = False
        for selector in ("#file-notes-authority", "#file-notes-root-row"):
            try:
                self.query_one(selector).display = not unlinked
            except NoMatches:
                pass
        # Review Focus 5: so the reason a folder change ended shows in the
        # empty state, until the next attempt clears it (as on the row).
        try:
            unlinked_reason = self.query_one("#file-notes-unlinked-reason", Static)
        except NoMatches:
            pass
        else:
            self._update_static_content(unlinked_reason, self._root_action_reason)
            unlinked_reason.display = bool(self._root_action_reason)
        wait = self._structural_wait
        try:
            structural_cancel = self.query_one(
                "#library-structural-wait-cancel", Button
            )
        except NoMatches:
            structural_cancel = None
        slow = wait is not None and wait.is_slow(monotonic())
        if structural_cancel is not None:
            # task-32102: the way out arrives when the row first admits it
            # is slow -- the same patience boundary Keep waiting and Choose
            # another already use. Revealed at t=0 it offered an escape from
            # an operation that had not yet claimed to be stuck, while the
            # line still read a bare "Changing folder…".
            structural_cancel.display = (
                wait is not None and wait.cancel is not None and slow
            )
        self._show_root_row_button(
            "#file-notes-root-keep-waiting",
            slow and not self._root_change_extension_used,
        )
        self._show_root_row_button("#file-notes-root-choose-another", slow)
        sync_folder = None if self._root is not None else self._configured_sync_folder()
        # TASK-34000.30 (N-37, ruling R3): a Button label parses Rich markup,
        # and the folder name is the user's (CLAUDE.md, TASK-1513).
        use_label = (
            None
            if sync_folder is None
            else f"Use {escape_markup(_folder_label(sync_folder))}"
        )
        # The row's own Use never shows now: the row is hidden whenever a
        # folder could be offered, and the empty state's Use is the offer.
        # Review I-1: no control in a hidden row keeps its own display on,
        # or Textual's focus reset can land on it.
        self._show_root_row_button("#file-notes-use-sync-folder", False)
        self._show_root_row_button(
            "#file-notes-empty-use-sync-folder",
            wait is None and sync_folder is not None,
            label=use_label,
        )
        self._show_root_row_button(
            "#file-notes-recovery-review",
            wait is None
            and self._root is not None
            and ACTIVATION_WARNING in self._runtime_warning,
        )
        self._root_status_parts = None
        if wait is not None:
            # task-32055: the wait owns this slot while it runs -- the line
            # says what is happening, then that it is still working, and the
            # button beside it is the way out.
            self._root_status_detail = self._structural_wait_line(wait)
            self._root_status_summary = self._root_status_detail
            status.tooltip = None
            status.update(self._root_status_summary)
            # Never the empty state's hug (fix round 1): task-2850's
            # ``width: auto`` is for the short "Choose a notes folder."
            # prompt, and a wait line wearing it hugs its own full length
            # instead of eliding -- which pushed Keep waiting and Choose
            # another off a 60-column row whenever the change started from
            # an unlinked state. Same reasoning as the ``_root is None``
            # branch below, which already excludes its own reason line.
            status.set_class(False, "-empty-root")
            # task-32102: and never the tint of the state the wait replaced
            # -- this branch returns before the resets below, so a warning
            # or offline colour stayed under the wait line.
            status.set_class(False, "-warning")
            status.set_class(False, "-offline")
            # task-32180: the row belongs to the wait's own three controls
            # while it runs. Details would open a dialog showing this very
            # line, and Change… is disabled for the whole transition while
            # Choose another does exactly its job -- two dead controls that
            # pushed Choose another 11 cells off a 60-column row.
            details.display = False
            choose.display = False
            self._render_status_channels()
            self.call_after_refresh(self._fit_root_status)
            # Review I-1: the way out takes the focus the change dropped.
            self._land_unlinked_focus()
            return
        if self._root is None:
            reason = self._root_action_reason
            self._root_status_detail = "Choose a notes folder."
            self._root_status_summary = reason or self._root_status_detail
            status.tooltip = None
            status.update(self._root_status_summary)
            # task-2850's hug-your-own-width rule is right for the short
            # prompt and wrong for a folder-change reason four times its
            # length: that one has to elide rather than push Choose folder…
            # off the end of a narrow row.
            status.set_class(not reason, "-empty-root")
            status.set_class(False, "-warning")
            status.set_class(False, "-offline")
            details.display = False
            # Hidden with its row (review I-1: never a focus-reset landing);
            # the empty state's Choose folder… is the control here.
            self._show_root_row_button(
                "#file-notes-choose-root", False, label="Choose folder…"
            )
            self._render_status_channels()
            if reason:
                self.call_after_refresh(self._fit_root_status)
            self.call_after_refresh(self._land_unlinked_focus)
            return
        status.set_class(False, "-empty-root")
        is_offline = self._root_offline if offline is None else offline
        status.set_class(bool(self._runtime_warning), "-warning")
        status.set_class(is_offline is True, "-offline")
        state = (
            "Checking"
            if is_offline is None
            else ("Offline" if is_offline else "Linked")
        )
        detail = f"{state} — {self._root}"
        if self._runtime_warning:
            detail = f"{detail} · {self._runtime_warning}"
        self._root_status_detail = detail
        folder_name = _folder_label(self._root)
        display_state = (
            "Offline · Warning"
            if is_offline is True and self._runtime_warning
            else ("Warning" if self._runtime_warning else state)
        )
        self._root_status_summary = f"{display_state} · Local folder: {folder_name}"
        self._root_status_parts = (display_state, folder_name)
        if self._root_action_reason:
            # task-32121: the reason a folder change ended owns the row the
            # user was watching until they try again; the folder it kept
            # stays in the tooltip and in Details.
            self._root_status_summary = self._root_action_reason
            self._root_status_parts = None
        status.tooltip = Text(detail)
        status.update(self._root_status_summary)
        details.display = True
        self._show_root_row_button("#file-notes-choose-root", True, label="Change…")
        self._render_status_channels()
        self._apply_responsive_layout(self.size.width)
        self.call_after_refresh(self._fit_root_status)

    def _exact_path_copy(self) -> str:
        """Return the opened file's full identity, unfitted."""
        relative_path = self._current_path or self._selected_deleted_path
        if relative_path and self._root is not None:
            return str(self._root / relative_path)
        return relative_path or "No file selected"

    def _breadcrumb_copy(self) -> str:
        """Return the work header's identity line, unfitted."""
        if self._opened is not None:
            return self._opened.relative_path
        if self._selected_deleted_path:
            return f"Recently deleted: {self._selected_deleted_path}"
        return "No file selected"

    def _fit_path_surfaces(self, width: int = 0) -> None:
        """Keep both identity lines on one row instead of folding them.

        task-32614: a path is one long token, and Textual folds a token that
        does not fit at whatever column it runs out of -- at the 34 cells a
        100x30 terminal gave this pane, the breadcrumb broke at
        "2026"/"-09-14" and the absolute path took six rows broken at
        "…m80n2j152t"/"9gw3w8qwk…". ``elide_path_middle`` rather than a
        plain truncate for the reason it was written: the basename is the
        fragment the reader recognizes the file by, and a tail-cut spends
        the row on ``/private/var/folders/...`` and hides it.

        Args:
            width: Settled work-pane width to fall back on when a widget has
                not been laid out yet (``0`` to use its own region).

        Returns:
            None.
        """
        if not self._active or not self.is_mounted:
            return
        budgets: list[int] = []
        for selector, copy in (
            ("#file-notes-breadcrumb", self._breadcrumb_copy()),
            ("#file-notes-exact-path", self._exact_path_copy()),
        ):
            try:
                target = self.query_one(selector, Static)
            except NoMatches:
                continue
            # Each line's OWN width, not the pane's: the breadcrumb shares
            # its row with the Edit/Manage chips (31 of 49 cells at 60x24)
            # until ``-stack-editor-actions`` gives it the row to itself
            # (50), and a value fitted to the wrong one of those loses the
            # basename it exists to show. The pane width is only the
            # fallback for the paint that reveals a display-toggled region,
            # where the widget still measures zero.
            own_width = target.content_region.width
            budget = (
                own_width or width or max(self._reader_layout.reader_width - 1, 0)
            )
            budgets.append(budget)
            self._update_static_content(
                target,
                elide_path_middle(copy, budget=budget) if budget > 0 else copy,
            )
        settled = tuple(budgets)
        if (
            settled != self._path_fit_widths
            and not self._path_fit_scheduled
            and self._path_fit_attempts < _PATH_FIT_ATTEMPT_LIMIT
        ):
            # The width this fit used is not the width the last one used, so
            # the geometry is still moving (the stack class alone changes the
            # breadcrumb's row twice). Come back once it has settled; when
            # the same widths come round again this stops on its own.
            self._path_fit_scheduled = True
            self._path_fit_attempts += 1
            self.call_after_refresh(self._refit_path_surfaces)
        self._path_fit_widths = settled

    def _refit_path_surfaces(self) -> None:
        """Re-fit both identity lines against settled geometry."""
        self._path_fit_scheduled = False
        self._fit_path_surfaces()

    def _reset_path_fit_budget(self) -> None:
        """Give the settling loop its attempts back for a new geometry."""
        self._path_fit_attempts = 0

    def _fit_root_status(self) -> None:
        """Fit the friendly root summary while retaining exact detail."""
        if not self._active or not self.is_mounted or not self.children:
            return
        try:
            status = self.query_one("#file-notes-root-status", Static)
        except NoMatches:
            return
        width = status.content_region.width
        if width <= 0:
            return
        summary = self._root_status_summary
        if self._root_status_parts is not None and cell_len(summary) > width:
            # TASK-36513: the state words stay whole; "Local folder:" goes
            # first, then the folder name's middle, then the name itself.
            state, folder = self._root_status_parts
            room = width - cell_len(state) - 3
            if room >= 5:
                summary = f"{state} · {_middle_elide_cells(folder, room)}"
            elif cell_len(state) <= width:
                summary = state
            else:
                # "Offline · Warning": Offline outranks Warning in one word.
                summary = state.split(" · ")[0]
        status.update(_middle_elide_cells(summary, width))

    def _apply_responsive_layout(self, width: int) -> None:
        if not self._active or not self.is_mounted:
            return
        was_narrow = self._narrow
        self._narrow = width < 80
        if (
            self._narrow
            and not was_narrow
            and (self._opened is not None or self._selected_deleted_path)
        ):
            # task-15790 (bisected to 4202930d6's era, born-green then
            # regressed): `_narrow_view` was only ever set to "editor" when a
            # document was opened WHILE ALREADY NARROW, so opening on a wide
            # terminal and then shrinking routed the narrow shell to the
            # NAVIGATOR -- hiding the pane out from under its own focused
            # editor (the hide blurs it; focus fell to None). Entering narrow
            # with an open document means the user's context is that
            # document. Transition-only on purpose: while ALREADY narrow,
            # Back's explicit navigator choice must keep winning.
            self._narrow_view = "editor"
            if self._reader_shell_external:
                self.post_message(AdaptiveReaderShellResized())
        back = self.query_one("#file-notes-back", Button)
        back.display = self._narrow and self._narrow_view == "editor"
        if not self._reader_shell_external:
            preferences = self._standalone_reader_preferences
            priority: PaneName | None = None
            if self._narrow:
                if self._narrow_view == "navigator":
                    priority = "items"
                else:
                    preferences = replace(preferences, items_open=False)
            layout = resolve_adaptive_reader_layout(
                max(width, 0),
                preferences,
                # Same profile the screen resolves with
                # (``LIBRARY_FILE_NOTES_READER_PROFILE``); task-32614 dropped
                # this destination's 30-cell work-pane floor for the shared
                # default, so the two must not drift apart again.
                AdaptiveReaderLayoutProfile(),
                previous=self._reader_layout,
                priority=priority,
            )
            self.sync_reader_layout(layout)
        self._sync_navigator_mode()
        self._schedule_editor_action_layout()

    def _sync_navigator_mode(self) -> None:
        """Show one retained navigator surface without remounting its peers."""
        if not self._active or not self.is_mounted:
            return
        refs = self._navigator_surface_refs()
        git_visible = self._navigator_mode == "git" and self._work_mode == "manage"
        file_mode = (
            self._navigator_mode_before_git
            if self._navigator_mode == "git"
            else self._navigator_mode
        )
        refs.panel.display = git_visible
        refs.search_row.display = True
        refs.entry.display = not git_visible
        refs.tree.display = file_mode == "files"
        refs.results.display = file_mode == "search"
        self.set_class(
            git_visible and not self._narrow,
            "-prepare-session-wide",
        )

    def _schedule_editor_action_layout(self) -> None:
        """Coalesce editor-action measurements after Textual refreshes layout."""
        if not self._active or not self.is_mounted:
            return
        # Label/display changes can happen while an earlier resize measurement
        # is pending.  Fit the current settled pane synchronously so those
        # controls never keep stale off-pane geometry.
        self._apply_editor_action_layout()
        if self._editor_action_layout_sync_scheduled:
            return
        self._editor_action_layout_sync_scheduled = True
        self.refresh(layout=True)
        self.call_later(self._sync_editor_action_layout)

    def _set_delete_confirmation(self, relative_path: str = "") -> None:
        from tldw_chatbook.UI.Library_Modules.library_safety_helpers import sync_file_notes_delete_confirmation_ui
        sync_file_notes_delete_confirmation_ui(self, relative_path)

    @on(Button.Pressed, "#file-notes-delete-cancel")
    def _cancel_delete_file(self, event: Button.Pressed) -> None:
        event.stop()
        self._set_delete_confirmation("")
        self._set_action_status("Delete cancelled.")

    @staticmethod
    def _reload_confirmation_copy() -> str:
        """Return complete destructive reload copy."""
        return (
            "Discard the draft in the editor and load the current disk version? "
            "This cannot be undone."
        )

    def _reload_confirmation_is_current(
        self,
        confirmation: _ReloadConfirmation,
    ) -> bool:
        """Validate every retained identity before destructive replacement."""
        return (
            self._active
            and self.is_mounted
            and self._service is confirmation.service
            and self._root_generation == confirmation.root_generation
            and self._session_binding == confirmation.binding
            and self._session_owner.current_binding() == confirmation.binding
            and self._opened is confirmation.opened
            and self._current_path == confirmation.opened.relative_path
            and self._session_key == confirmation.session_key
            and self._save_state == confirmation.save_state
        )

    def _set_reload_confirmation(
        self,
        confirmation: _ReloadConfirmation,
    ) -> None:
        """Show the retained inline decision and focus the safe default."""
        was_active = self.reload_confirmation_active
        self._reload_confirmation = confirmation
        if self._active and self.is_mounted:
            self._work_mode = "edit"
            self._set_delete_confirmation("")
            self._sync_work_mode()
            self.query_one("#file-notes-reload-confirm-copy", Static).update(
                self._reload_confirmation_copy()
            )
            self._update_controls()
            cancel = self.query_one("#file-notes-reload-cancel", Button)
            # task-15790: `call_after_refresh` here NEVER FIRED -- it waits
            # for THIS widget's own refresh, and `_update_controls` patches
            # children in place, so no workspace-level refresh ever comes.
            # The cancel-first safety focus therefore never happened: the
            # feature's own test was born red at 1fbd46ec6 and nobody saw
            # it until the full-suite sweep. `call_later` orders on the
            # message queue instead, which needs no repaint to flush; focus
            # placement does not need paint.
            self.call_later(cancel.focus)
        if not was_active:
            self.post_message(self.ReloadConfirmationChanged(True))

    def _dismiss_reload_confirmation(self, *, focus_opener: bool) -> bool:
        """Close a pending reload decision without changing editor content."""
        confirmation = self._reload_confirmation
        if confirmation is None:
            return False
        self._reload_confirmation = None
        if self._active and self.is_mounted:
            if focus_opener and confirmation.opener_id == "file-notes-reload":
                self._work_mode = "manage"
                self._sync_work_mode()
            self.query_one("#file-notes-reload-confirm-copy", Static).update("")
            self._update_controls()
            if focus_opener:
                opener = self.query_one(f"#{confirmation.opener_id}", Button)
                if opener.display and not opener.disabled:
                    self.call_after_refresh(opener.focus)
        self.post_message(self.ReloadConfirmationChanged(False))
        return True

    def cancel_reload_confirmation(self) -> bool:
        """Cancel destructive reload and restore focus to its opener."""
        return self._dismiss_reload_confirmation(focus_opener=True)

    def _sync_editor_action_layout(self) -> None:
        """Stack current editor actions only when their labels need the space."""
        self._editor_action_layout_sync_scheduled = False
        self._apply_editor_action_layout()

    def _apply_editor_action_layout(self) -> None:
        """Fit actions to the currently settled retained work-pane geometry."""
        if not self._active or not self.is_mounted:
            return
        pane = self.query_one("#file-notes-editor-pane")
        if not pane.display:
            return
        settled_width = pane.content_region.width
        projected_width = self._reader_layout.reader_width
        available_width = (
            min(settled_width, projected_width)
            if settled_width > 0 and projected_width > 0
            else max(settled_width, projected_width)
        )
        if available_width <= 0:
            return
        single_column = available_width <= 40
        needs_stack = single_column or any(
            toolbar.display
            and sum(
                cell_len(str(button.label)) + 4
                for button in toolbar.query(Button)
                if button.display
            )
            > available_width
            for toolbar in pane.query(".file-notes-toolbar")
        )
        self.set_class(needs_stack, "-stack-editor-actions")
        self.set_class(single_column, "-single-editor-actions")
        for toolbar in pane.query(".file-notes-toolbar"):
            toolbar.styles.grid_size_columns = 1 if single_column else None
            toolbar.styles.grid_columns = "1fr" if single_column else None
            for button in toolbar.query(Button):
                button.styles.column_span = 1 if single_column else None
                button.set_class(single_column, "w-fill")
        delete = self.query_one("#file-notes-delete", Button)
        self.query_one("#file-notes-delete-spacer", Static).display = (
            delete.display and not needs_stack
        )
        # The settled work-pane width is what the path has to fit (task-32614);
        # this is the one hook that runs for a resize, a pane re-split and a
        # control change alike.
        self._fit_path_surfaces(available_width)

    def _rebuild_tree(self) -> None:
        if not self._active or not self.is_mounted:
            return
        tree = self.query_one("#file-notes-tree", Tree)
        expanded_folders: set[str] = set()

        def remember_expanded(node: Any) -> None:
            data = node.data
            if node.is_expanded and isinstance(data, _FolderNodeData):
                expanded_folders.add(data.relative_path)
            for child in node.children:
                remember_expanded(child)

        for child in tree.root.children:
            remember_expanded(child)
        self._folder_children = self._build_folder_index(tuple(self._entries))
        self._restore_expanded_folders = expanded_folders
        root_label = self._root.name if self._root is not None else "Files"
        tree.reset(Text(root_label or "Files"))
        self._append_tree_page(
            tree.root,
            _TreePageData("files", "", 0),
        )
        if self._deleted_paths:
            deleted = tree.root.add(
                Text("Recently deleted"),
                data=_DeletedFolderData(),
            )
            self._populate_folder_node(deleted)
            deleted.expand()
        tree.root.expand()

    @staticmethod
    def _build_folder_index(
        relative_paths: tuple[str, ...],
    ) -> dict[str, tuple[_FolderItem, ...]]:
        """Build a pure path index without constructing Textual nodes."""
        children: dict[str, dict[str, _FolderItem]] = {"": {}}
        for relative_path in sorted(relative_paths):
            parts = PurePosixPath(relative_path).parts
            parent_key = ""
            for part in parts[:-1]:
                key = f"{parent_key}/{part}".lstrip("/")
                children.setdefault(parent_key, {})[part] = _FolderItem(
                    "folder",
                    part,
                    key,
                )
                children.setdefault(key, {})
                parent_key = key
            children.setdefault(parent_key, {})[parts[-1]] = _FolderItem(
                "file",
                parts[-1],
                relative_path,
            )
        return {
            folder: tuple(
                sorted(
                    items.values(),
                    key=lambda item: (
                        item.kind != "folder",
                        item.label.casefold(),
                        item.label,
                    ),
                )
            )
            for folder, items in children.items()
        }

    def _page_items(self, page: _TreePageData) -> tuple[_FolderItem, ...]:
        """Return the immutable source rows represented by one page cursor."""
        if page.source == "files":
            return self._folder_children.get(page.folder_key, ())
        if page.source == "deleted":
            return tuple(
                _FolderItem("deleted", path, path) for path in self._deleted_paths
            )
        return tuple(_FolderItem("file", path, path) for path in self._search_paths)

    def _append_tree_page(
        self,
        parent: Any,
        page: _TreePageData,
        *,
        page_node: Any | None = None,
    ) -> Any | None:
        """Materialize at most one fixed batch before an optional cursor row."""
        items = self._page_items(page)
        end = min(page.offset + FILE_TREE_BATCH_SIZE, len(items))
        last_node: Any | None = None
        for item in items[page.offset : end]:
            if item.kind == "folder":
                last_node = parent.add(
                    Text(item.label),
                    data=_FolderNodeData(item.value),
                    before=page_node,
                    allow_expand=True,
                )
                if item.value in self._restore_expanded_folders:
                    self.call_later(self._restore_folder_expansion, last_node)
            else:
                last_node = parent.add_leaf(
                    Text(item.label),
                    data=(item.kind, item.value),
                    before=page_node,
                )

        remaining = len(items) - end
        if remaining > 0:
            next_page = _TreePageData(page.source, page.folder_key, end)
            label = Text(f"Load more ({remaining:,} remaining)")
            if page_node is None:
                parent.add_leaf(label, data=next_page)
            else:
                page_node.data = next_page
                page_node.set_label(label)
        elif page_node is not None:
            page_node.remove()
        return last_node

    def _restore_folder_expansion(self, node: Any) -> None:
        """Restore one expanded level in its own message-loop callback."""
        if not self._active or not self.is_mounted:
            return
        self._populate_folder_node(node)
        node.expand()

    def _populate_folder_node(self, node: Any) -> None:
        """Populate the first bounded batch for an expanded empty folder."""
        if node.children:
            return
        data = node.data
        if isinstance(data, _FolderNodeData):
            page = _TreePageData("files", data.relative_path, 0)
        elif isinstance(data, _DeletedFolderData):
            page = _TreePageData("deleted", "", 0)
        else:
            return
        self._append_tree_page(node, page)

    def _rebuild_search_results(self, paths: tuple[str, ...]) -> None:
        self._search_paths = paths
        if not self._active or not self.is_mounted:
            return
        matches = self.query("#file-notes-search-results")
        if not matches:
            return
        results = matches.first(Tree)
        results.reset(Text("Search results"))
        self._append_tree_page(
            results.root,
            _TreePageData("search", "", 0),
        )
        results.root.expand()

    def _refresh_active_search(self) -> None:
        if not self._active or not self.is_mounted:
            return
        query = self.query_one("#file-notes-search", Input).value.strip()
        if query:
            self._start_search(query)

    def _refresh_session_changes(self) -> None:
        if not self._active or not self.is_mounted:
            return
        binding = self._session_binding
        changes: tuple[SequencedSessionChange, ...] = ()
        if binding is not None:
            # task-11: one tuple compare decides whether anything was
            # appended, merged, retired, cleared, or re-trusted since the
            # last refresh. Equal means the snapshot below would be
            # bit-identical for everything this method reads, so the
            # coalesce, the tuple compare, the label validation, and the
            # push-state rehydrate are all provably no-ops -- skip them.
            # (Push operations have their own observer tasks; they do not
            # ride this refresh.)
            revision = self._session_owner.session_revision()
            if revision == self._git_observed_change_version:
                return
            self._git_observed_change_version = revision
            snapshot = self._session_owner.snapshot(binding)
            changes = snapshot.changes
            service = self._session_git_service()
            self._rehydrate_push_state(service, binding, snapshot)
        self._sync_git_last_action()
        count = len(coalesce_session_changes(changes))
        self._render_session_git_label(count)
        prior = self._git_observed_changes
        self._git_observed_changes = changes
        if prior is None or prior == changes or binding is None:
            return
        self._git_panel_widget.mark_stale(
            retain_rows=self._git_can_retain_rows(binding),
        )
        if self._navigator_mode == "git":
            self._schedule_git_refresh()

    def _schedule_git_refresh(self) -> None:
        """Debounce visible mutation-driven refresh requests."""
        if self._navigator_mode != "git":
            return
        if self._git_refresh_timer is not None:
            self._git_refresh_timer.stop()
        self._git_refresh_timer = self.set_timer(
            0.05,
            self._debounced_git_refresh,
        )

    def _debounced_git_refresh(self) -> None:
        self._git_refresh_timer = None
        self._start_git_refresh()

    def _session_git_service(self) -> _SessionGitService | None:
        service = self._session_owner.attached_git_service()
        return None if service is None else cast(_SessionGitService, service)

    def _render_session_git_label(self, count: int | None = None) -> None:
        """Compose the outcome-led Git entry from independent session state."""
        if not self._active or not self.is_mounted:
            return
        if count is None:
            binding = self._session_binding
            changes = (
                () if binding is None else self._session_owner.snapshot(binding).changes
            )
            count = len(coalesce_session_changes(changes))
        suffix = {
            "checking": " · Checking push",
            "pushing": " · Pushing",
            "needs_attention": " · Push needs attention",
        }.get(self._push_phase, "")
        try:
            entry = self.query_one("#file-notes-session-changes", Button)
        except NoMatches:
            return
        entry.label = f"Review session changes ({count}){suffix}"
        self._render_status_channels(count)

    def _clear_push_presentation(self) -> None:
        """Retire visible push state without canceling service-owned work."""
        self._push_operation_id += 1
        self._push_availability = None
        self._push_operation = None
        self._push_operation_key = None
        self._push_operation_admitted = False
        self._push_observer_task = None
        self._push_key = None
        self._push_result = None
        self._push_view_phase = "list"
        self._push_authorization_projection = None
        self._push_review_handle = None
        self._push_review_projection = None
        self._push_result_projection = None
        self._push_authorization_dialog_operation_id = None
        self._push_phase = "idle"
        if self._git_panel_widget.is_attached:
            self._git_panel_widget.clear_push_availability()
            self._git_panel_widget.return_to_push_list()
        self._render_session_git_label()

    @staticmethod
    def _push_key_for_availability(
        binding: SessionBinding,
        availability: PushCandidateAvailability | None,
    ) -> _PushBindingKey | None:
        """Build the push key without consulting commit draft or status state."""
        if availability is None:
            return None
        return _PushBindingKey(
            binding,
            availability.generation,
            availability.candidate,
        )

    @classmethod
    def _push_key_for_operation(
        cls,
        operation: RetainedPushOperation,
    ) -> _PushBindingKey:
        """Build the immutable identity carried by one retained operation."""
        key = cls._push_key_for_availability(
            operation.binding,
            operation.candidate,
        )
        assert key is not None
        return key

    def _push_operation_is_current(
        self,
        operation: RetainedPushOperation,
        key: _PushBindingKey,
        operation_id: int,
    ) -> bool:
        """Reject callbacks from any other binding, candidate, or operation."""
        return (
            self._push_operation is operation
            and self._push_operation_admitted
            and self._push_operation_id == operation_id
            and self._push_operation_key == key
            and self._push_key == key
            and operation.binding == key.binding
            and key.binding == self._session_binding
            and key.binding == self._session_owner.current_binding()
        )

    @staticmethod
    def _settled_push_phase(result: object) -> Literal["idle", "needs_attention"]:
        """Map typed service outcomes to the persistent indicator."""
        if isinstance(result, PushDestinationPolicyResult):
            return "needs_attention" if result.state != "ready" else "idle"
        if isinstance(result, PushPreflightResult):
            return "needs_attention" if result.state == "blocked" else "idle"
        if isinstance(result, PushExecutionResult):
            return (
                "needs_attention"
                if result.state in {"blocked", "failed_no_update_observed", "uncertain"}
                else "idle"
            )
        if isinstance(result, PushRecoveryProjection):
            return "idle" if result.state == "succeeded" else "needs_attention"
        return "needs_attention"

    def _sync_push_availability_projection(self) -> None:
        """Render only the current owner projection at the list-level seam."""
        if not self._active or not self._git_panel_widget.is_attached:
            return
        if self._push_availability is None:
            self._git_panel_widget.clear_push_availability()
        else:
            self._git_panel_widget.render_push_availability(self._push_availability)

    @staticmethod
    def _push_view_for_operation(
        operation: RetainedPushOperation,
    ) -> PushPanelPhase:
        if operation.kind == "local_proof":
            return "checking_candidate"
        if operation.kind == "recovery":
            return "checking_uncertain"
        if operation.kind == "push" and operation.child_started:
            return "pushing"
        return "checking_remote"

    def _render_current_push_view(self) -> None:
        """Render cached push state only when its Prepare panel is visible."""
        if (
            not self._active
            or not self._git_panel_widget.is_attached
            or self._navigator_mode != "git"
        ):
            return
        operation_id = self._push_operation_id
        phase = self._push_view_phase
        if phase == "list":
            self._git_panel_widget.return_to_push_list()
        elif phase in {
            "checking_candidate",
            "checking_remote",
            "checking_uncertain",
            "pushing",
        }:
            self._git_panel_widget.render_push_progress(
                phase, operation_id=operation_id
            )
        elif phase == "review" and self._push_review_projection is not None:
            self._git_panel_widget.render_push_review(
                self._push_review_projection,
                operation_id=operation_id,
            )
        elif phase == "result" and self._push_result_projection is not None:
            self._git_panel_widget.render_push_result(
                self._push_result_projection,
                operation_id=operation_id,
            )

    def _start_push_observer(
        self,
        operation: RetainedPushOperation,
        key: _PushBindingKey,
    ) -> None:
        """Attach one process-lifetime observer without transferring ownership."""
        self._push_operation_id += 1
        operation_id = self._push_operation_id
        self._push_operation = operation
        self._push_operation_key = key
        self._push_operation_admitted = True
        self._push_key = key
        self._push_result = None
        self._push_result_projection = None
        self._push_view_phase = self._push_view_for_operation(operation)
        if operation.kind == "local_proof":
            self._push_authorization_projection = None
            self._push_review_handle = None
            self._push_review_projection = None
        elif operation.kind == "preflight":
            self._push_authorization_projection = None
            self._push_review_handle = None
            self._push_review_projection = None
        elif operation.kind == "push":
            self._push_review_handle = None
        self._push_phase = (
            "pushing"
            if operation.kind == "push" and operation.child_started
            else "checking"
        )
        self._render_session_git_label()
        task = asyncio.create_task(
            self._observe_push_operation(operation, key, operation_id)
        )
        self._push_observer_task = task
        self._push_settlement_tasks.add(task)
        task.add_done_callback(self._push_settlement_tasks.discard)
        self._render_current_push_view()

    async def _observe_push_operation(
        self,
        operation: RetainedPushOperation,
        key: _PushBindingKey,
        operation_id: int,
    ) -> None:
        """Cache exact push settlement even while its panel is hidden."""
        try:
            if operation.kind == "push" and not operation.settled:
                child_started = await operation.wait_child_started()
                if (
                    child_started
                    and not operation.settled
                    and self._push_operation_is_current(
                        operation,
                        key,
                        operation_id,
                    )
                ):
                    self._push_phase = "pushing"
                    self._push_view_phase = "pushing"
                    self._render_session_git_label()
                    self._render_current_push_view()
            result = await operation.wait()
        except asyncio.CancelledError:
            task = asyncio.current_task()
            if task is not None and task.cancelling():
                raise  # TASK-38700: this observer was cancelled (loop teardown).
            # A cancelled settlement is an observation failure like any other.
            self._publish_push_observer_failure(operation, key, operation_id)
            return
        except Exception:
            self._publish_push_observer_failure(operation, key, operation_id)
            return
        if not self._push_operation_is_current(operation, key, operation_id):
            return
        self._push_result = result
        self._push_phase = self._settled_push_phase(result)
        snapshot = self._session_owner.snapshot(key.binding)
        self._push_availability = snapshot.push_candidate
        self._sync_push_availability_projection()
        self._render_session_git_label()
        self._publish_push_settlement(
            operation,
            key,
            operation_id,
            result,
            snapshot,
        )

    def _publish_push_observer_failure(
        self,
        operation: RetainedPushOperation,
        key: _PushBindingKey,
        operation_id: int,
    ) -> None:
        """Replace progress with sanitized copy for one exact observer fault."""
        if not self._push_operation_is_current(operation, key, operation_id):
            return
        pre_network = operation.kind in {"local_proof", "preflight"}
        self._push_phase = "needs_attention"
        self._set_push_attention(
            PushPanelResultProjection(
                title=(
                    "Push check needs attention"
                    if pre_network
                    else "Push outcome needs attention"
                ),
                message=(
                    "Chatbook could not complete the exact push check. "
                    "Review the candidate again."
                    if pre_network
                    else "Chatbook could not observe the exact operation "
                    "result. Inspect the configured destination externally "
                    "before taking further action."
                ),
                action=("review_again" if pre_network else "back_to_session"),
            )
        )
        self._render_session_git_label()

    def _publish_push_settlement(
        self,
        operation: RetainedPushOperation,
        key: _PushBindingKey,
        operation_id: int,
        result: (
            PushDestinationPolicyResult
            | PushPreflightResult
            | PushExecutionResult
            | PushRecoveryProjection
        ),
        snapshot: FileNotesSessionSnapshot,
    ) -> None:
        """Project one already-typed settlement through the existing observer."""
        if not self._push_operation_is_current(operation, key, operation_id):
            return
        if isinstance(result, PushDestinationPolicyResult):
            if snapshot.push_candidate != operation.candidate:
                self._set_push_result_projection(self._expired_push_review_projection())
                return
            if result.state == "ready" and result.authorization is not None:
                self._push_authorization_projection = result.authorization
                self._push_view_phase = "checking_candidate"
                self._render_current_push_view()
                self._open_push_authorization(operation, key, operation_id)
                return
            self._set_push_result_projection(
                PushPanelResultProjection(
                    title="Blocked",
                    message=result.message,
                    action="review_again",
                )
            )
            return
        if isinstance(result, PushPreflightResult):
            repository = snapshot.trusted_repository
            if (
                result.state == "review"
                and result.handle is not None
                and result.review is not None
                and result.review.candidate == operation.candidate.candidate
                and snapshot.push_candidate == operation.candidate
                and self._repository_identity_is_complete(repository)
            ):
                assert repository is not None
                try:
                    projection = PushPanelReviewProjection(
                        review=result.review,
                        availability=operation.candidate,
                        repository=repository,
                    )
                except ValueError:
                    projection = None
                if projection is not None:
                    self._push_review_handle = result.handle
                    self._push_review_projection = projection
                    self._push_view_phase = "review"
                    self._render_current_push_view()
                    return
            if result.state == "cancelled":
                self._return_push_to_list()
                return
            if (
                snapshot.push_candidate != operation.candidate
                and result.outcome is None
            ):
                self._set_push_result_projection(self._expired_push_review_projection())
                return
            if result.outcome is not None:
                self._set_push_result_projection(
                    self._push_outcome_result_projection(
                        result.outcome.title,
                        result.outcome.message,
                        result.outcome.state,
                        snapshot,
                    )
                )
                return
            self._set_push_result_projection(
                PushPanelResultProjection(
                    title="Blocked",
                    message=(
                        "The configured destination could not be proved ready "
                        "for this reviewed commit."
                    ),
                    action="review_again",
                )
            )
            return
        if isinstance(result, PushExecutionResult):
            if result.state == "cancelled":
                self._return_push_to_list()
                return
            if result.outcome is None:
                self._set_push_result_projection(
                    PushPanelResultProjection(
                        title="Blocked",
                        message=(
                            "The reviewed push was blocked before Chatbook "
                            "could prove a remote update."
                        ),
                        action="review_again",
                    )
                )
                return
            self._set_push_result_projection(
                self._push_outcome_result_projection(
                    result.outcome.title,
                    result.outcome.message,
                    result.outcome.state,
                    snapshot,
                )
            )
            return
        action_enabled = snapshot.push_recovery_available and result.can_check_again
        self._set_push_result_projection(
            PushPanelResultProjection(
                title=result.title,
                message=result.message,
                action=(
                    "back_to_session"
                    if result.state == "succeeded"
                    else "check_remote_again"
                ),
                action_enabled=(
                    True if result.state == "succeeded" else action_enabled
                ),
                disabled_reason=(
                    None
                    if result.state == "succeeded" or action_enabled
                    else self._push_recovery_not_ready_copy()
                ),
            )
        )

    def _push_outcome_result_projection(
        self,
        title: str,
        message: str,
        state: str,
        snapshot: FileNotesSessionSnapshot,
    ) -> PushPanelResultProjection:
        if state in {"already_published", "succeeded"}:
            return PushPanelResultProjection(
                title=title,
                message=message,
                action="back_to_session",
            )
        if state == "failed_no_update_observed":
            return PushPanelResultProjection(
                title=title,
                message=message,
                action="review_again",
            )
        recovery = snapshot.push_recovery
        available = (
            snapshot.push_recovery_available
            and recovery is not None
            and recovery.can_check_again
        )
        return PushPanelResultProjection(
            title=title,
            message=message,
            action="check_remote_again",
            action_enabled=available,
            disabled_reason=(
                None if available else self._push_recovery_not_ready_copy()
            ),
        )

    def _refresh_push_recovery_readiness(
        self,
        snapshot: FileNotesSessionSnapshot,
    ) -> bool:
        """Reproject only a changed query-readiness bit on owner refresh."""
        projection = self._push_result_projection
        recovery = snapshot.push_recovery
        if projection is None or projection.action != "check_remote_again":
            return False
        available = (
            snapshot.push_recovery_available
            and recovery is not None
            and recovery.can_check_again
        )
        updated = replace(
            projection,
            action_enabled=available,
            disabled_reason=(
                None if available else self._push_recovery_not_ready_copy()
            ),
        )
        if updated == projection:
            return False
        self._set_push_result_projection(updated)
        return True

    @staticmethod
    def _push_recovery_not_ready_copy() -> str:
        return (
            "Owned push descendants are still settling; checking becomes "
            "available after every owned process ends."
        )

    @staticmethod
    def _expired_push_review_projection() -> PushPanelResultProjection:
        return PushPanelResultProjection(
            title="Push review expired",
            message=(
                "The reviewed push candidate changed or expired. Return to "
                "the current Session Git list and review it again."
            ),
            action="back_to_session",
        )

    def _set_push_result_projection(
        self,
        projection: PushPanelResultProjection,
    ) -> None:
        self._push_review_handle = None
        self._push_result_projection = projection
        self._push_view_phase = "result"
        self._render_current_push_view()

    def _set_push_attention(self, projection: PushPanelResultProjection) -> None:
        """Show attention the owner has no record of (TASK-38700)."""
        self._push_attention_projection = projection
        self._set_push_result_projection(projection)

    def _push_attention_shown(self) -> bool:
        """Whether the panel still shows that attention, so rehydrate keeps it."""
        return (
            self._push_view_phase == "result"
            and self._push_attention_projection is not None
            and self._push_result_projection is self._push_attention_projection
        )

    def _publish_push_review_admission_failure(self) -> None:
        """Replace a silent local-review start failure with safe copy."""
        if self._push_view_phase == "list":
            self._push_operation_id += 1
            self._push_operation = None
            self._push_operation_key = None
            self._push_operation_admitted = False
            self._push_observer_task = None
            self._push_result = None
        self._push_phase = "needs_attention"
        self._set_push_attention(
            PushPanelResultProjection(
                title="Push review unavailable",
                message=(
                    "Chatbook could not start the exact push review. "
                    "Return to the session and try again later."
                ),
                action="back_to_session",
            )
        )
        self._render_session_git_label()

    def _publish_push_recovery_admission_failure(self) -> None:
        """Replace a refused query-only recovery with safe terminal copy."""
        self._push_authorization_projection = None
        self._push_phase = "needs_attention"
        self._set_push_result_projection(
            PushPanelResultProjection(
                title="Remote check unavailable",
                message=(
                    "Chatbook could not start another exact check of the "
                    "configured destination. Inspect it externally before "
                    "taking further action."
                ),
                action="back_to_session",
            )
        )
        self._render_session_git_label()

    def _return_push_to_list(self) -> None:
        self._push_view_phase = "list"
        self._push_authorization_projection = None
        self._push_authorization_dialog_operation_id = None
        self._push_review_handle = None
        self._push_review_projection = None
        self._push_result_projection = None
        if self._git_panel_widget.is_attached:
            self._git_panel_widget.return_to_push_list()

    def _current_push_result_context(
        self,
        operation_id: int,
        action: PushResultAction,
    ) -> tuple[_SessionGitService, RetainedPushOperation, _PushBindingKey] | None:
        """Resolve one exact, enabled result intent to retained authority."""
        operation = self._push_operation
        key = self._push_operation_key
        projection = self._push_result_projection
        service = self._session_git_service()
        if (
            operation is None
            or key is None
            or projection is None
            or service is None
            or self._push_view_phase != "result"
            or operation_id != self._push_operation_id
            or projection.action != action
            or not projection.action_enabled
            or not self._push_operation_is_current(
                operation,
                key,
                operation_id,
            )
        ):
            return None
        return service, operation, key

    def _retained_push_after_start(
        self,
        service: _SessionGitService,
        key: _PushBindingKey,
        expected_kind: Literal[
            "local_proof",
            "preflight",
            "push",
            "recovery",
        ],
    ) -> RetainedPushOperation:
        """Resolve exact service identity after a start method returns."""
        operation = service.retained_push_operation(key.binding)
        if (
            operation is None
            or operation.kind != expected_kind
            or self._push_key_for_operation(operation) != key
        ):
            raise RuntimeError(
                f"retained {expected_kind} push operation is unavailable"
            )
        return operation

    def _adopt_push_operation(
        self,
        operation: RetainedPushOperation,
        key: _PushBindingKey,
    ) -> None:
        """Attach the sole workspace observer to service-owned identity."""
        self._push_latest_service_operation_id = max(
            self._push_latest_service_operation_id,
            operation.operation_id,
        )
        self._start_push_observer(operation, key)

    def _open_push_authorization(
        self,
        operation: RetainedPushOperation,
        key: _PushBindingKey,
        operation_id: int,
        *,
        recovery: bool = False,
    ) -> None:
        projection = self._push_authorization_projection
        if (
            projection is None
            or self._push_authorization_dialog_operation_id == operation_id
            or not self._push_operation_is_current(operation, key, operation_id)
            or not self._active
            or not self.is_mounted
            or self._navigator_mode != "git"
        ):
            return
        self._push_authorization_dialog_operation_id = operation_id
        self.app.push_screen(
            PushDestinationAuthorizationDialog(
                operation.candidate.candidate,
                projection,
            ),
            callback=partial(
                (
                    self._push_recovery_authorization_resolved
                    if recovery
                    else self._push_authorization_resolved
                ),
                operation,
                key,
                operation_id,
            ),
        )

    def _push_authorization_resolved(
        self,
        operation: RetainedPushOperation,
        key: _PushBindingKey,
        operation_id: int,
        authorized: bool | None,
    ) -> None:
        self._push_authorization_dialog_operation_id = None
        if not self._push_operation_is_current(operation, key, operation_id):
            return
        service = self._session_git_service()
        if service is None:
            return
        if authorized is not True:
            if service.cancel_push(key.binding, operation):
                self._return_push_to_list()
            return
        try:
            service.authorize_and_check_push(key.binding, operation)
            next_operation = self._retained_push_after_start(
                service,
                key,
                "preflight",
            )
        except (GitMutationAdmissionError, RuntimeError):
            self._set_push_result_projection(
                PushPanelResultProjection(
                    title="Blocked",
                    message=(
                        "The configured destination could not be checked. "
                        "Review the exact candidate again."
                    ),
                    action="review_again",
                )
            )
            return
        self._adopt_push_operation(next_operation, key)

    def _push_recovery_authorization_resolved(
        self,
        operation: RetainedPushOperation,
        key: _PushBindingKey,
        operation_id: int,
        authorized: bool | None,
    ) -> None:
        """Authorize and query only the exact retained uncertain endpoint."""
        self._push_authorization_dialog_operation_id = None
        if authorized is not True or not self._push_operation_is_current(
            operation,
            key,
            operation_id,
        ):
            return
        service = self._session_git_service()
        if service is None:
            self._publish_push_recovery_admission_failure()
            return
        try:
            accepted = service.authorize_push_recovery(
                key.binding,
                operation,
            )
        except (GitMutationAdmissionError, RuntimeError):
            self._publish_push_recovery_admission_failure()
            return
        if not accepted:
            self._publish_push_recovery_admission_failure()
            return
        self._start_push_recovery_query(
            service,
            operation,
            key,
            operation_id,
        )

    def _start_push_recovery_query(
        self,
        service: _SessionGitService,
        operation: RetainedPushOperation,
        key: _PushBindingKey,
        operation_id: int,
    ) -> None:
        """Start one query-only cycle and adopt only service-retained identity."""
        try:
            service.check_push_again(key.binding, operation)
            next_operation = self._retained_push_after_start(
                service,
                key,
                "recovery",
            )
        except GitMutationAdmissionError as error:
            if error.reason == "authorization_required":
                snapshot = self._session_owner.snapshot(key.binding)
                recovery = snapshot.push_recovery
                if (
                    recovery is not None
                    and snapshot.push_recovery_candidate == operation.candidate
                ):
                    self._push_authorization_projection = PushAuthorizationProjection(
                        recovery.destination
                    )
                    self._open_push_authorization(
                        operation,
                        key,
                        operation_id,
                        recovery=True,
                    )
                    return
                self._publish_push_recovery_admission_failure()
                return
            if error.reason == "recovery_not_ready":
                projection = self._push_result_projection
                if projection is not None:
                    self._set_push_result_projection(
                        replace(
                            projection,
                            action_enabled=False,
                            disabled_reason=(self._push_recovery_not_ready_copy()),
                        )
                    )
                return
            self._publish_push_recovery_admission_failure()
            return
        except RuntimeError:
            self._publish_push_recovery_admission_failure()
            return
        self._push_authorization_projection = None
        self._adopt_push_operation(next_operation, key)

    def _rehydrate_push_state(
        self,
        service: _SessionGitService | None,
        binding: SessionBinding,
        snapshot: FileNotesSessionSnapshot,
    ) -> bool:
        """Reattach to exact retained push state without starting Git work."""
        if (
            binding != self._session_binding
            or binding != self._session_owner.current_binding()
        ):
            self._clear_push_presentation()
            return False
        availability = snapshot.push_candidate
        self._push_availability = availability
        self._sync_push_availability_projection()
        candidate_key = self._push_key_for_availability(binding, availability)
        if service is not self._push_service_identity:
            self._push_operation_id += 1
            self._push_service_identity = service
            self._push_latest_service_operation_id = 0
            self._push_operation = None
            self._push_operation_key = None
            self._push_operation_admitted = False
            self._push_observer_task = None
            self._push_result = None
            self._return_push_to_list()
        retained_push = (
            None
            if service is None
            else getattr(service, "retained_push_operation", None)
        )
        operation = None if retained_push is None else retained_push(binding)
        if operation is None:
            if self._push_operation is not None:
                self._push_operation_id += 1
                self._push_operation = None
                self._push_operation_key = None
                self._push_operation_admitted = False
                self._push_observer_task = None
                self._push_result = None
                self._return_push_to_list()
            self._push_key = candidate_key
            self._push_phase = (
                "needs_attention"
                if snapshot.push_recovery is not None or self._push_attention_shown()
                else "idle"
            )
            self._render_session_git_label()
            return availability is not None or snapshot.push_recovery is not None
        operation_key = self._push_key_for_operation(operation)
        current_operation = self._push_operation
        if (
            current_operation is not None
            and self._push_operation_admitted
            and (
                (
                    candidate_key is not None
                    and candidate_key != self._push_operation_key
                )
                or (
                    candidate_key is None
                    and current_operation.kind not in {"push", "recovery"}
                )
            )
        ):
            self._push_operation_id += 1
            self._push_operation_admitted = False
            self._push_result = None
            self._push_phase = (
                "needs_attention" if snapshot.push_recovery is not None else "idle"
            )
            self._push_key = candidate_key
            self._return_push_to_list()
        if operation is self._push_operation:
            if not self._push_operation_admitted:
                self._push_key = candidate_key
                self._push_phase = (
                    "needs_attention" if snapshot.push_recovery is not None else "idle"
                )
                self._return_push_to_list()
                self._render_session_git_label()
                return availability is not None or snapshot.push_recovery is not None
            if (
                self._push_operation_admitted
                and self._push_operation_key == operation_key
                and self._push_result is None
                and not operation.settled
                and not self._push_attention_shown()
            ):
                observer = self._push_observer_task
                if observer is None or observer.done():
                    # TASK-38700 review: after Back from a failed observer,
                    # nothing would ever show this operation's settlement.
                    self._start_push_observer(operation, operation_key)
                else:
                    self._push_key = operation_key
                    self._push_phase = (
                        "pushing"
                        if operation.kind == "push" and operation.child_started
                        else "checking"
                    )
                    self._push_view_phase = self._push_view_for_operation(operation)
            refreshed = self._refresh_push_recovery_readiness(snapshot)
            if (
                not refreshed
                and self._git_panel_widget.push_phase != self._push_view_phase
            ):
                self._render_current_push_view()
            if (
                self._push_authorization_projection is not None
                and self._push_view_phase == "checking_candidate"
                and self._push_operation_key is not None
            ):
                self._open_push_authorization(
                    operation,
                    self._push_operation_key,
                    self._push_operation_id,
                )
            self._render_session_git_label()
            return True
        if operation.operation_id <= self._push_latest_service_operation_id:
            if not self._push_operation_admitted:
                self._push_key = candidate_key
                self._push_phase = (
                    "needs_attention" if snapshot.push_recovery is not None else "idle"
                )
                self._return_push_to_list()
            self._render_session_git_label()
            return True
        self._push_latest_service_operation_id = operation.operation_id
        exact_live_candidate = (
            operation.binding == binding
            and operation.kind != "recovery"
            and operation_key == candidate_key
        )
        exact_recovery = (
            operation.binding == binding
            and operation.kind == "recovery"
            and snapshot.push_recovery is not None
            and operation_key
            == self._push_key_for_availability(
                binding,
                snapshot.push_recovery_candidate,
            )
        )
        if exact_live_candidate or exact_recovery:
            self._start_push_observer(operation, operation_key)
        else:
            self._push_operation_id += 1
            self._push_operation = operation
            self._push_operation_key = operation_key
            self._push_operation_admitted = False
            self._push_observer_task = None
            self._push_key = candidate_key
            self._push_result = None
            self._return_push_to_list()
            self._push_phase = (
                "needs_attention" if snapshot.push_recovery is not None else "idle"
            )
        self._render_session_git_label()
        return True

    def _restore_dismissed_push_result(
        self,
        binding: SessionBinding,
        snapshot: FileNotesSessionSnapshot,
    ) -> bool:
        """Restore exact cached result presentation without starting work."""
        operation = self._push_operation
        operation_key = self._push_operation_key
        cached_result = self._push_result
        if (
            operation is None
            or operation_key is None
            or not operation.settled
            or self._push_result_projection is not None
            or self._push_view_phase != "list"
            or snapshot.push_recovery is None
            or self._push_key_for_availability(
                binding,
                snapshot.push_recovery_candidate,
            )
            != operation_key
            or not self._push_operation_is_current(
                operation,
                operation_key,
                self._push_operation_id,
            )
        ):
            return False
        exact_result = (
            operation.kind == "push"
            and isinstance(cached_result, PushExecutionResult)
            and cached_result.state == "uncertain"
        ) or (
            operation.kind == "recovery"
            and isinstance(cached_result, PushRecoveryProjection)
            and cached_result == snapshot.push_recovery
        )
        if not exact_result:
            return False
        self._publish_push_settlement(
            operation,
            operation_key,
            self._push_operation_id,
            cached_result,
            snapshot,
        )
        return self._push_view_phase == "result"

    def _git_binding_is_current(self, binding: SessionBinding) -> bool:
        return (
            self._active
            and self._navigator_mode == "git"
            and self._git_binding_matches_session(binding)
        )

    def _git_binding_matches_session(self, binding: SessionBinding) -> bool:
        """Return whether a result still belongs to this retained root."""
        return (
            binding == self._session_binding
            and binding == self._session_owner.current_binding()
        )

    @staticmethod
    def _repository_identity_is_complete(
        repository: RepositoryIdentity | None,
    ) -> bool:
        """Return whether a repository identity is complete enough to key UI."""
        return (
            repository is not None
            and bool(repository.worktree_root)
            and bool(repository.git_dir)
            and bool(repository.git_common_dir)
            and repository.worktree_identity is not None
            and repository.git_dir_identity is not None
            and repository.git_common_dir_identity is not None
        )

    def _commit_key_for_status(
        self,
        binding: SessionBinding,
        status: SessionGitStatus,
    ) -> _CommitBindingKey | None:
        """Return an exact key only for current, complete ready authority."""
        repository = status.repository
        if (
            status.state != "ready"
            or status.binding_generation != binding.generation
            or not self._repository_identity_is_complete(repository)
        ):
            return None
        snapshot = self._session_owner.snapshot(binding)
        if snapshot.trusted_repository != repository or snapshot.git_status != status:
            return None
        assert repository is not None
        return _CommitBindingKey(binding, repository)

    def _sync_commit_availability(
        self,
        binding: SessionBinding,
        status: SessionGitStatus,
    ) -> None:
        """Render exact owned-staging availability without replacing a draft."""
        key = self._commit_key_for_status(binding, status)
        if key is None:
            self._commit_availability = None
            self._git_panel_widget.clear_commit_availability()
            return
        draft = self._commit_draft
        if draft is not None and draft.key != key:
            self._invalidate_commit_binding(
                "Repository changed; the previous commit draft was cleared."
            )
            draft = None
        if draft is None:
            draft = _CommitDraftState(key)
        head = status.head
        branch = (
            head.branch
            if head is not None and head.kind == "attached" and head.branch
            else "detached or unavailable HEAD"
        )
        projection = CommitDraftProjection(
            binding_key=key,
            branch=branch,
            staged_note_count=sum(row.unstage_eligible for row in status.rows),
            subject=draft.subject,
            body=draft.body,
        )
        self._commit_availability = projection
        self._git_panel_widget.render_commit_availability(projection)

    def _invalidate_commit_binding(self, detail: str) -> None:
        """Clear every draft projection that cannot cross repository binding."""
        self._commit_operation_id += 1
        self._commit_availability = None
        self._commit_draft = None
        self._commit_view_phase = "list"
        self._commit_operation = None
        self._commit_review_handle = None
        self._commit_review_projection = None
        self._commit_result_projection = None
        self._release_commit_editor_lease()
        if self._active and self.is_mounted:
            self._git_panel_widget.invalidate_commit_binding()
            self._set_action_status(detail)

    def _clear_commit_draft_after_success(self) -> None:
        """Clear only message/workflow state after a proven commit success."""
        self._commit_draft = None
        self._commit_view_phase = "list"
        self._commit_review_handle = None
        self._commit_review_projection = None
        self._commit_result_projection = None
        binding = self._session_binding
        snapshot = None if binding is None else self._session_owner.snapshot(binding)
        if binding is not None and snapshot is not None:
            self._rehydrate_push_state(
                self._session_git_service(),
                binding,
                snapshot,
            )
        if not self._active or not self.is_mounted:
            self._commit_availability = None
            return
        self._git_panel_widget.invalidate_commit_binding()
        if binding is None:
            self._commit_availability = None
            return
        assert snapshot is not None
        status = snapshot.git_status
        if status is None:
            self._commit_availability = None
            return
        self._git_panel_widget.render_status(status)
        self._sync_commit_availability(binding, status)

    def _capture_git_action_key(
        self,
        binding: SessionBinding,
    ) -> _GitLastAction | None:
        """Capture exact owner authority immediately around action admission."""
        if binding != self._session_owner.current_binding():
            return None
        snapshot = self._session_owner.snapshot(binding)
        repository = snapshot.trusted_repository
        if not self._repository_identity_is_complete(repository):
            return None
        assert repository is not None
        return _GitLastAction(
            binding=snapshot.binding,
            repository=repository,
            changes=snapshot.changes,
            text="",
        )

    def _git_action_key_is_current(self, action: _GitLastAction) -> bool:
        """Compare one captured key with a fresh immutable owner snapshot."""
        if action.binding != self._session_owner.current_binding():
            return False
        snapshot = self._session_owner.snapshot(action.binding)
        return (
            snapshot.binding == action.binding
            and snapshot.trusted_repository == action.repository
            and snapshot.changes == action.changes
            and self._repository_identity_is_complete(snapshot.trusted_repository)
        )

    def _clear_git_last_action(self) -> None:
        """Discard obsolete action text in both workspace and mounted panel."""
        self._git_last_action = None
        if self._active and self.is_mounted:
            self._git_panel_widget.clear_last_action()
            self._render_status_channels()

    def _sync_git_last_action(self) -> bool:
        """Validate and project the retained action against fresh owner state."""
        action = self._git_last_action
        if action is not None and not self._git_action_key_is_current(action):
            action = None
            self._git_last_action = None
        if self._active and self.is_mounted:
            if action is None:
                self._git_panel_widget.clear_last_action()
            else:
                self._git_panel_widget.set_last_action(
                    action.text,
                    complete=action.complete,
                )
            self._render_status_channels()
        return action is not None

    def _git_can_retain_rows(self, binding: SessionBinding) -> bool:
        """Prove prior rows belong to the same complete trusted authority."""
        if binding != self._session_owner.current_binding():
            return False
        snapshot = self._session_owner.snapshot(binding)
        repository = snapshot.trusted_repository
        status = snapshot.git_status
        return (
            self._repository_identity_is_complete(repository)
            and status is not None
            and status.binding_generation == binding.generation
            and status.repository == repository
        )

    def _ensure_git_status_waiter(
        self,
        task: asyncio.Task[SessionGitStatus],
        binding: SessionBinding,
        *,
        replace: bool = False,
    ) -> None:
        """Attach presentation to one service-owned task without restarting it."""
        if (
            not self._active
            or not self.is_mounted
            or (
                not replace
                and self._git_status_worker is not None
                and not self._git_status_worker.is_finished
            )
        ):
            return
        self._git_status_worker = self.run_worker(
            self._render_git_status(task, binding),
            name="file-notes-git-status",
            group="file-notes-git-status",
            exclusive=True,
        )

    def _rehydrate_commit_presentation(
        self,
        service: _SessionGitService,
        binding: SessionBinding,
    ) -> bool:
        """Reattach UI observers without restarting process-owned commit work."""
        draft = self._commit_draft
        if draft is None or draft.key.binding != binding:
            return False
        key = draft.key
        if not self._commit_key_is_current(key):
            if self._session_owner.snapshot(binding).trusted_repository is None:
                return False
            self._invalidate_commit_binding(
                "Repository changed; the previous commit draft was cleared."
            )
            return False
        if (
            self._commit_view_phase == "review"
            and self._commit_review_handle is not None
            and self._commit_review_projection is not None
        ):
            self._git_panel_widget.render_commit_review(self._commit_review_projection)
            # TASK-34000.30 (N-36, ruling R4): the re-render resets the staged
            # diff to "Loading…"; load it again for this review.
            self._start_commit_review_diff(binding, self._commit_review_projection)
            return True
        if (
            self._commit_view_phase == "result"
            and self._commit_result_projection is not None
        ):
            self._git_panel_widget.render_commit_result(self._commit_result_projection)
            return True
        if self._commit_view_phase == "form":
            projection = self._current_commit_draft_projection()
            if projection is not None:
                self._git_panel_widget.render_commit_form(projection)
                return True
        if self._commit_view_phase == "list":
            return False

        operation = service.retained_commit_operation(binding)
        if operation is None:
            return False
        if self._commit_operation is not operation:
            operation_id = self._begin_commit_operation(
                operation,
                "checking" if operation.kind != "commit" else "confirming",
            )
        else:
            operation_id = self._commit_operation_id
        if operation.kind == "review":
            self._commit_view_phase = "checking"
            self._git_panel_widget.render_commit_checking()
            self._git_commit_worker = self.run_worker(
                self._observe_commit_review(operation, key, operation_id),
                name="file-notes-git-commit-review",
                group="file-notes-git-commit",
                exclusive=True,
            )
            return True
        if operation.kind == "commit":
            if operation.child_started and not operation.settled:
                review = self._commit_review_projection
                count = 0 if review is None else review.review.included_note_count
                self._commit_view_phase = "executing"
                self._git_panel_widget.render_commit_executing(
                    CommitExecutionProjection(count)
                )
            else:
                self._commit_view_phase = "confirming"
                self._git_panel_widget.render_commit_confirming()
            self._git_commit_child_worker = self.run_worker(
                self._observe_commit_child_start(operation, key, operation_id),
                name="file-notes-git-commit-child",
                group="file-notes-git-commit-child",
                exclusive=True,
            )
            self._git_commit_worker = self.run_worker(
                self._observe_commit_outcome(operation, key, operation_id),
                name="file-notes-git-commit-outcome",
                group="file-notes-git-commit",
                exclusive=True,
            )
            return True
        self._commit_view_phase = "executing"
        self._git_panel_widget.render_commit_recovery_checking()
        self._git_commit_worker = self.run_worker(
            self._observe_commit_outcome(operation, key, operation_id),
            name="file-notes-git-commit-recovery",
            group="file-notes-git-commit",
            exclusive=True,
        )
        return True

    def _rehydrate_git_presentation(
        self,
        *,
        restore_dismissed_push_result: bool = False,
    ) -> bool:
        """Render retained owner/task state without starting hidden Git work."""
        if not self._active or not self.is_mounted:
            return False
        binding = self._session_binding
        if binding is None or not self._git_binding_matches_session(binding):
            self._clear_git_last_action()
            self._clear_push_presentation()
            return False
        snapshot = self._session_owner.snapshot(binding)
        service = self._session_git_service()
        push_retained = self._rehydrate_push_state(service, binding, snapshot)
        if self._navigator_mode != "git":
            return push_retained
        if restore_dismissed_push_result:
            self._restore_dismissed_push_result(binding, snapshot)
        if self._push_view_phase != "list":
            self._render_current_push_view()
            return True
        self._sync_git_last_action()
        if service is not None and self._rehydrate_commit_presentation(
            service, binding
        ):
            return True
        if self._session_owner.mutation_active(binding):
            if snapshot.git_status is not None:
                self._git_panel_widget.render_status(
                    snapshot.git_status,
                    retain_rows=self._git_can_retain_rows(binding),
                )
            self._git_panel_widget.set_mutating(
                True,
                "Git mutation in progress…",
            )
            self._git_refresh_after_mutation = True
            return True
        retained_task = None if service is None else service.retained_status(binding)
        if retained_task is not None:
            self._git_status_task = retained_task
            self._git_status_task_binding = binding
        task = self._git_status_task
        if (
            task is not None
            and self._git_status_task_binding == binding
            and not task.done()
        ):
            repository = snapshot.trusted_repository
            if repository is not None:
                self._git_panel_widget.render_checking(
                    repository.worktree_root,
                    retain_rows=self._git_can_retain_rows(binding),
                )
            self._ensure_git_status_waiter(task, binding)
            return True
        if snapshot.git_status is not None:
            self._git_panel_widget.render_status(
                snapshot.git_status,
                retain_rows=self._git_can_retain_rows(binding),
            )
            self._sync_commit_availability(binding, snapshot.git_status)
            self._sync_git_last_action()
            return True
        if (
            task is not None
            and self._git_status_task_binding == binding
            and task.done()
        ):
            self._ensure_git_status_waiter(task, binding)
            return True
        return False

    @staticmethod
    def _git_discovery_failure_detail(discovery: DiscoveryResult) -> str:
        """Project one discovery failure to reason plus feasible recovery."""
        if discovery.state == "not_repository":
            return (
                "This notes folder is not in a Git worktree. Notes remain fully usable."
            )

        defaults = {
            "unavailable": "Git is unavailable",
            "unsupported": "Git repository compatibility is unsupported",
            "unsafe_root": "Selected File Notes root is unsafe",
        }
        recoveries = {
            "unavailable": (
                "Install or restore Git, then open Review session changes again."
            ),
            "unsupported": (
                "Resolve Git compatibility outside Chatbook, then open Review "
                "session changes again."
            ),
            "unsafe_root": (
                "Select or fix a safe notes root, then open Review session "
                "changes again."
            ),
        }
        reason = (
            discovery.message
            or defaults.get(
                discovery.state,
                "Git repository discovery is unavailable",
            )
        ).strip()
        if reason and reason[-1] not in ".!?":
            reason += "."
        recovery = recoveries.get(
            discovery.state,
            "Open Review session changes again.",
        )
        return f"{reason} {recovery}"

    async def _open_session_git(self, *, force_prompt: bool = False) -> None:
        binding = self._session_binding
        service = self._session_git_service()
        if binding is None or service is None:
            self._clear_git_last_action()
            self._git_panel_widget.render_unavailable(
                "Git is unavailable for the selected File Notes root. "
                "Restore Git, then open Review session changes again."
            )
            return
        discovery = await service.discover(binding)
        if not self._git_binding_is_current(binding):
            return
        repository = discovery.repository
        if discovery.state != "ready" or repository is None:
            self._clear_git_last_action()
            snapshot = self._session_owner.snapshot(binding)
            if discovery.state == "unavailable":
                service.cancel_commit(binding)
            self._session_owner.clear_trust_if_matches(
                binding,
                snapshot.trusted_repository,
            )
            if discovery.state == "unavailable":
                self._commit_operation_id += 1
                self._commit_availability = None
                self._commit_view_phase = "list"
                self._commit_operation = None
                self._commit_review_handle = None
                self._commit_review_projection = None
                self._commit_result_projection = None
                self._release_commit_editor_lease()
                self._git_panel_widget.invalidate_commit_binding()
            else:
                self._invalidate_commit_binding(
                    "Repository check failed; the commit draft was cleared."
                )
            self._git_panel_widget.render_unavailable(
                self._git_discovery_failure_detail(discovery)
            )
            if discovery.state == "unavailable":
                self._set_action_status(
                    "Git discovery is temporarily unavailable; "
                    "the commit draft was preserved."
                )
            return
        snapshot = self._session_owner.snapshot(binding)
        needs_trust = force_prompt or snapshot.trusted_repository != repository
        if needs_trust:
            self._clear_git_last_action()
            self._git_panel_widget.render_untrusted(repository.worktree_root)
            accepted = await self.app.push_screen_wait(
                SessionGitTrustDialog(repository.worktree_root)
            )
            if not accepted or not self._git_binding_is_current(binding):
                return
            if not await service.revalidate_repository(binding, repository):
                if self._git_binding_is_current(binding):
                    self._clear_git_last_action()
                    self._git_panel_widget.render_untrusted(repository.worktree_root)
                    self._git_panel_widget.set_current_status(
                        "Status: TRUST REQUIRED — Repository identity changed; "
                        "retry Trust and check status.",
                        complete=True,
                    )
                return
            if not self._session_owner.publish_trust(binding, repository):
                self._clear_git_last_action()
                return
            snapshot = self._session_owner.snapshot(binding)
        if self._git_refresh_after_mutation and not self._session_owner.mutation_active(
            binding
        ):
            self._git_refresh_after_mutation = False
            self._start_git_refresh()
            self.call_after_refresh(self._focus_session_git_panel)
            return
        if self._rehydrate_git_presentation(
            restore_dismissed_push_result=True,
        ):
            self.call_after_refresh(self._focus_session_git_panel)
            return
        self._start_git_refresh()

    def _start_git_refresh(self) -> None:
        """Synchronously admit visible status and delegate retained awaiting."""
        if self._navigator_mode != "git":
            return
        binding = self._session_binding
        service = self._session_git_service()
        if binding is None or service is None:
            self._clear_git_last_action()
            self._git_panel_widget.render_unavailable(
                "Git status is unavailable. Restore Git, then open Review "
                "session changes again."
            )
            return
        if self._session_owner.mutation_active(binding):
            self._git_refresh_after_mutation = True
            self._git_panel_widget.mark_stale(
                "Git mutation in progress; refresh will follow.",
                retain_rows=self._git_can_retain_rows(binding),
            )
            return
        snapshot = self._session_owner.snapshot(binding)
        repository = snapshot.trusted_repository
        if repository is None:
            self._clear_git_last_action()
            self._git_panel_widget.render_unavailable(
                "Repository trust is unavailable. Return to the navigator, "
                "open Review session changes again, and trust the repository."
            )
            return
        self._git_panel_widget.render_checking(
            repository.worktree_root,
            retain_rows=self._git_can_retain_rows(binding),
        )
        try:
            task = service.start_status(binding, snapshot.changes)
        except GitStatusAdmissionError as error:
            if error.reason == "mutation_active":
                self._git_refresh_after_mutation = True
            self._git_panel_widget.mark_stale(
                f"{error}. Retry Refresh.",
                retain_rows=self._git_can_retain_rows(binding),
            )
            if error.reason != "mutation_active":
                self._git_status_failure = "Git status failed"
                self._render_status_channels()
            return
        self._git_status_failure = ""
        self._git_status_task = task
        self._git_status_task_binding = binding
        self._render_status_channels()
        self._ensure_git_status_waiter(task, binding, replace=True)

    async def _render_git_status(
        self,
        task: asyncio.Task[SessionGitStatus],
        binding: SessionBinding,
    ) -> None:
        try:
            status = await asyncio.shield(task)
        except asyncio.CancelledError:
            raise
        except Exception as error:
            if self._git_binding_is_current(binding):
                self._git_status_failure = "Git status failed"
                self._sync_git_last_action()
                self._git_panel_widget.mark_stale(
                    f"Git status failed: {error}. Retry Refresh.",
                    retain_rows=self._git_can_retain_rows(binding),
                    error=True,
                )
                if self._git_status_task is task:
                    self._git_status_task = None
                    self._git_status_task_binding = None
                self._render_status_channels()
            return
        self._sync_git_last_action()
        if not self._git_binding_is_current(binding):
            return
        snapshot = self._session_owner.snapshot(binding)
        if self._git_status_task is task:
            self._git_status_task = None
            self._git_status_task_binding = None
        self._git_status_failure = ""
        self._render_status_channels()
        if snapshot.trusted_repository is None:
            self._clear_git_last_action()
            self._git_panel_widget.render_unavailable(
                "Repository trust changed while checking status. Return to "
                "the navigator, open Review session changes again, and trust "
                "the current repository."
            )
            return
        if status == snapshot.git_status:
            self._git_panel_widget.render_status(
                status,
                retain_rows=self._git_can_retain_rows(binding),
            )
            self._sync_commit_availability(binding, status)
            self._sync_git_last_action()
            return
        if snapshot.git_status is not None:
            self._git_panel_widget.render_status(
                snapshot.git_status,
                retain_rows=self._git_can_retain_rows(binding),
            )
            self._sync_commit_availability(binding, snapshot.git_status)
            self._sync_git_last_action()
            return
        if (
            snapshot.trusted_repository is not None
            and not self._rehydrate_git_presentation()
        ):
            self._start_git_refresh()

    def _set_save_state(self, state: SaveState, detail: str = "") -> None:
        changed = state != self._save_state
        entering_failure = state in {"conflict", "error"} and state != self._save_state
        if state != self._save_state:
            self._navigator_chosen = False
        self._save_state = state
        self._save_detail = detail
        if changed and self.is_attached:
            self.post_message(FileNotesSaveStateChanged(state))
        if state != "conflict":
            self._conflict_resolution_active = False
        if state == "saved" and self._root_action_reason == ROOT_CHANGE_DRAFT_COPY:
            self._root_action_reason = ""
            self._update_root_surface()
        if self._active and self.is_mounted:
            status = self.query_one("#file-notes-save-status", Static)
            status.set_class(state == "conflict", "-conflict")
            status.set_class(state == "error", "-error")
            self._render_status_channels()
            self._update_controls()
            if entering_failure:
                self._bring_work_forward()

    def _set_action_status(self, text: str) -> None:
        self._action_detail = text
        if self._active and self.is_mounted:
            self.query_one("#file-notes-action-status", Static).update(text)
            self._render_status_channels()

    def _acquire_editor_read_only(
        self,
        binding: SessionBinding,
    ) -> _EditorReadOnlyLease | None:
        """Acquire one exact token without owning other read-only state."""
        editor = self._editor_widget
        if (
            binding != self._session_binding
            or binding != self._session_owner.current_binding()
        ):
            return None
        token = object()
        lease = _EditorReadOnlyLease(
            token,
            editor,
            binding,
            self._release_editor_read_only,
        )
        self._editor_read_only_leases[token] = lease
        self._sync_editor_read_only()
        return lease

    def _release_editor_read_only(
        self,
        lease: _EditorReadOnlyLease,
    ) -> None:
        """Remove only a still-registered exact lease."""
        if self._editor_read_only_leases.get(lease.token) is not lease:
            return
        self._editor_read_only_leases.pop(lease.token, None)
        self._sync_editor_read_only()

    def _sync_editor_read_only(self) -> None:
        """Combine document, transition, and tokenized read-only reasons."""
        editor = self._editor_widget
        binding = self._session_binding
        leased = any(
            not lease._released and lease.editor is editor and lease.binding == binding
            for lease in self._editor_read_only_leases.values()
        )
        editor.read_only = (
            self._root_transitioning
            or self._path_transitioning
            or self._opened is None
            or not self._opened.editable
            or self.reload_confirmation_active
            or leased
        )

    async def _settle_commit_editor(
        self,
        lease: _EditorReadOnlyLease,
    ) -> bool:
        """Settle autosave while the exact editor is already read-only."""
        try:
            flushed = await self.flush_pending_work()
        except BaseException:
            if self._commit_editor_lease is lease:
                self._commit_editor_lease = None
            lease.release()
            raise
        unresolved = self._save_state in {
            "dirty",
            "saving",
            "conflict",
            "error",
        }
        if (
            flushed
            and not unresolved
            and lease.binding == self._session_binding
            and lease.editor is self._editor_widget
        ):
            return True
        state = self._save_state
        lease.release()
        if state == "conflict":
            detail = "Save conflict must be resolved before reviewing the commit."
        elif state == "error":
            detail = "Fix the save error before reviewing the commit."
        else:
            detail = "Save the note before reviewing the commit."
        self._set_action_status(detail)
        return False

    def _release_commit_editor_lease(self) -> None:
        """Release the guarded-flow reason without changing other reasons."""
        lease = self._commit_editor_lease
        self._commit_editor_lease = None
        if lease is not None:
            lease.release()

    def _commit_key_is_current(self, key: _CommitBindingKey) -> bool:
        """Validate the exact root and repository without requiring status."""
        if (
            key.binding != self._session_binding
            or key.binding != self._session_owner.current_binding()
        ):
            return False
        return (
            self._session_owner.snapshot(key.binding).trusted_repository
            == key.repository
        )

    def _active_commit_key(self) -> _CommitBindingKey | None:
        draft = self._commit_draft
        if draft is None or not self._commit_key_is_current(draft.key):
            return None
        return draft.key

    def _current_commit_draft_projection(
        self,
        *,
        form_error: str | None = None,
        subject_error: str | None = None,
        body_error: str | None = None,
    ) -> CommitDraftProjection | None:
        """Project the retained draft with optional bounded recovery copy."""
        draft = self._commit_draft
        availability = self._commit_availability
        if (
            draft is None
            or availability is None
            or availability.binding_key != draft.key
            or not self._commit_key_is_current(draft.key)
        ):
            return None
        return replace(
            availability,
            subject=draft.subject,
            body=draft.body,
            form_error=form_error,
            subject_error=subject_error,
            body_error=body_error,
        )

    def _begin_commit_operation(
        self,
        operation: RetainedCommitOperation,
        phase: Literal["checking", "confirming"],
    ) -> int:
        """Install one service observation and return its monotonic UI ID."""
        self._commit_operation_id += 1
        self._commit_operation = operation
        self._commit_view_phase = phase
        return self._commit_operation_id

    def _commit_operation_is_current(
        self,
        operation: RetainedCommitOperation,
        key: _CommitBindingKey,
        operation_id: int,
    ) -> bool:
        """Reject stale renderers while leaving service settlement untouched."""
        return (
            self._commit_operation is operation
            and self._commit_operation_id == operation_id
            and operation.binding == key.binding
            and self._commit_key_is_current(key)
        )

    def _attach_commit_lease_settlement(
        self,
        operation: RetainedCommitOperation,
        key: _CommitBindingKey,
        lease: _EditorReadOnlyLease,
        *,
        hold_ready_review: bool,
    ) -> None:
        """Retain lease finalization outside disposable Textual workers."""

        async def finalize() -> None:
            try:
                result = await operation.wait()
            except BaseException:
                result = None
            if (
                hold_ready_review
                and isinstance(result, CommitReviewResult)
                and result.state == "ready"
                and self._commit_operation is operation
                and self._commit_key_is_current(key)
            ):
                return
            if self._commit_editor_lease is lease:
                self._commit_editor_lease = None
            lease.release()

        task = asyncio.create_task(finalize())
        self._commit_settlement_tasks.add(task)
        task.add_done_callback(self._commit_settlement_tasks.discard)

    def _update_controls(self) -> None:
        if not self._active or not self.is_mounted:
            return
        self._update_static_content(
            self.query_one("#file-notes-path-label", Static),
            self._path_field_label_copy(),
        )
        transitioning = self._root_transitioning or self._path_transitioning
        binding = self._session_binding
        mutation_active = binding is not None and self._session_owner.mutation_active(
            binding
        )
        focused = self.app.focused
        if (
            (transitioning or mutation_active)
            and isinstance(focused, Button)
            and focused.id
            in {
                "file-notes-new",
                "file-notes-move",
                "file-notes-delete",
                "file-notes-restore",
                "file-notes-export-deleted",
                "file-notes-compare",
                "file-notes-resolve-conflict",
                "file-notes-resolution-keep",
                "file-notes-resolution-save-new",
                "file-notes-resolution-discard",
                "file-notes-protect",
                "file-notes-history",
                "file-notes-reload",
                "file-notes-save-copy",
                "file-notes-recovery-save-copy",
                "file-notes-recovery-reload",
                "file-notes-recovery-retry",
                "file-notes-refresh",
                "file-notes-maintenance-toggle",
            }
        ):
            self._editor_action_focus_target = focused.id
        structurally_available = not transitioning and not mutation_active
        has_service = (
            self._service is not None and self._initialized and structurally_available
        )
        has_document = self._opened is not None and not transitioning
        has_deleted = bool(self._selected_deleted_path) and not transitioning
        self.query_one("#file-notes-new", Button).disabled = not has_service
        for selector in ("move", "delete", "reload"):
            self.query_one(f"#file-notes-{selector}", Button).disabled = not (
                has_document and structurally_available
            )
        self.query_one("#file-notes-protect", Button).disabled = not (
            has_document and structurally_available
        )
        self.query_one("#file-notes-history", Button).disabled = not (
            has_document
            and structurally_available
            and self._opened is not None
            and self._opened.protected
        )
        self.query_one("#file-notes-compare", Button).disabled = not (
            has_document and structurally_available and self._save_state == "conflict"
        )
        self.query_one("#file-notes-resolve-conflict", Button).disabled = not (
            has_document and structurally_available and self._save_state == "conflict"
        )
        for selector in (
            "resolution-keep",
            "resolution-save-new",
            "resolution-discard",
        ):
            self.query_one(f"#file-notes-{selector}", Button).disabled = not (
                structurally_available
                and self._save_state == "conflict"
                and self._conflict_resolution_active
            )
        copy_button = self.query_one("#file-notes-save-copy", Button)
        exact_export = self._opened is not None and self._opened.is_excerpt
        copy_label = "Export exact copy" if exact_export else "Save copy"
        disabled_prefix = f"{LIBRARY_DISABLED_ACTION_MARKER} "
        if str(copy_button.label).removeprefix(disabled_prefix) != copy_label:
            copy_button.label = copy_label
            copy_button.refresh(layout=True)
            if copy_button.parent is not None:
                copy_button.parent.refresh(layout=True)
        copy_button.disabled = (
            not has_document
            or not structurally_available
            or (
                not exact_export
                and self._save_state not in {"dirty", "conflict", "error"}
            )
        )
        copy_disabled_reason = None
        if not has_document:
            copy_disabled_reason = "Open a file before saving a copy."
        elif not structurally_available:
            copy_disabled_reason = (
                "Wait for the current file or Git operation to finish."
            )
        elif not exact_export and self._save_state not in {
            "dirty",
            "conflict",
            "error",
        }:
            copy_disabled_reason = (
                "Save Copy becomes available when the draft differs from disk."
            )
        copy_button.tooltip = copy_disabled_reason
        recovery_copy = self.query_one("#file-notes-recovery-save-copy", Button)
        recovery_copy.label = copy_label
        recovery_copy.disabled = copy_button.disabled
        recovery_copy.tooltip = copy_disabled_reason
        self.query_one("#file-notes-restore", Button).disabled = (
            not has_service or not has_deleted or not structurally_available
        )
        self.query_one("#file-notes-export-deleted", Button).disabled = (
            not has_service
            or not structurally_available
            or not self._restore_refusal_path
        )
        self.query_one("#file-notes-refresh", Button).disabled = (
            self._service is None or not structurally_available
        )
        self.query_one("#file-notes-maintenance-toggle", Button).disabled = (
            self._service is None or not structurally_available
        )
        protect = self.query_one("#file-notes-protect", Button)
        protect_label = (
            "Unprotect"
            if self._opened is not None and self._opened.protected
            else "Protect"
        )
        if str(protect.label) != protect_label:
            protect.label = protect_label
            protect.refresh(layout=True)
            if protect.parent is not None:
                protect.parent.refresh(layout=True)
        reload_button = self.query_one("#file-notes-reload", Button)
        recovery_reload = self.query_one("#file-notes-recovery-reload", Button)
        reload_label = (
            "Reload from disk"
            if self._save_state == "conflict"
            else (
                "Discard draft and reload" if self._save_state == "error" else "Reload"
            )
        )
        if str(reload_button.label) != reload_label:
            reload_button.label = reload_label
            reload_button.refresh(layout=True)
            if reload_button.parent is not None:
                reload_button.parent.refresh(layout=True)
        recovery_reload.label = reload_label
        recovery_reload.disabled = reload_button.disabled
        self.query_one("#file-notes-recovery-retry", Button).disabled = (
            reload_button.disabled
        )
        self._sync_editor_action_visibility()
        self.query_one(
            "#file-notes-reload-cancel", Button
        ).disabled = not self.reload_confirmation_active
        self.query_one("#file-notes-reload-confirm", Button).disabled = (
            not self.reload_confirmation_active or not structurally_available
        )
        busy_reason = ""
        if transitioning:
            busy_reason = (
                "File operation in progress; editor actions are temporarily "
                "unavailable. Wait for it to finish."
            )
        elif mutation_active:
            busy_reason = (
                "Git operation in progress; editor actions are temporarily "
                "unavailable. Wait for it to finish."
            )
        self.query_one("#file-notes-action-status", Static).update(
            busy_reason or self._action_detail
        )
        self._sync_editor_action_disabled_presentation()
        self._schedule_editor_action_layout()
        self.query_one("#file-notes-search", Input).disabled = transitioning
        self.query_one("#file-notes-path", Input).disabled = (
            transitioning or mutation_active
        )
        self._sync_path_task_surface()
        self.query_one("#file-notes-tree", Tree).disabled = (
            transitioning or mutation_active
        )
        self.query_one("#file-notes-search-results", Tree).disabled = (
            transitioning or mutation_active
        )
        self._sync_editor_read_only()
        self._sync_editor_visibility()
        self._git_panel_widget.set_mutating(mutation_active)

    def _sync_editor_visibility(self) -> None:
        """Show the editable body only when there is a file to edit.

        task-32621 AC#1 (A cap 29): with nothing selected the right pane drew
        a full, apparently editable box beside the words "No file selected".
        Typing into it went nowhere, on the one surface whose promise is that
        it edits the real file. Hidden rather than unmounted: every caller
        queries ``#file-notes-editor`` unconditionally, and the editor is a
        retained widget this workspace constructs once.
        """
        editor = self._editor_widget
        visible = self._opened is not None
        if editor.display == visible:
            return
        if not visible and editor.has_focus:
            # A hidden widget keeps focus in Textual, which strands the
            # keyboard on a box that is not on screen.
            self.screen.set_focus(None)
        editor.display = visible

    def _sync_editor_action_disabled_presentation(self) -> None:
        """Keep every disabled editor action readable and visibly inert."""
        prefix = f"{LIBRARY_DISABLED_ACTION_MARKER} "
        buttons = (
            self.query_one("#file-notes-new", Button),
            *self.query(".file-notes-toolbar Button"),
        )
        for button in buttons:
            label = str(button.label)
            base_label = label.removeprefix(prefix)
            rendered_label = library_disabled_action_label(
                base_label,
                button.disabled,
            )
            if label != rendered_label:
                button.label = rendered_label

    def _sync_editor_action_visibility(self) -> None:
        """Disclose only editor actions relevant to the retained state."""
        confirming_reload = self.reload_confirmation_active
        resolving_conflict = (
            self._conflict_resolution_active
            and self._save_state == "conflict"
            and self._opened is not None
        )
        critical_reload = self._save_state in {"conflict", "error"}
        self.set_class(resolving_conflict, "-resolving-conflict")
        has_service = self._service is not None
        has_document = self._opened is not None
        has_deleted = has_service and bool(self._selected_deleted_path)
        visibility = {
            "file-notes-new": has_service and not resolving_conflict,
            "file-notes-move": has_document,
            "file-notes-delete": has_document and not resolving_conflict,
            "file-notes-restore": has_deleted,
            "file-notes-export-deleted": (
                has_deleted and bool(self._restore_refusal_path)
            ),
            "file-notes-compare": (has_document and self._save_state == "conflict"),
            "file-notes-resolve-conflict": (
                has_document
                and self._save_state == "conflict"
                and not resolving_conflict
            ),
            "file-notes-protect": has_document,
            "file-notes-history": (
                has_document
                and self._opened is not None
                and self._opened.protected
            ),
            "file-notes-reload": has_document,
            "file-notes-save-copy": (
                has_document
                and (
                    (self._opened is not None and self._opened.is_excerpt)
                    or self._save_state in {"dirty", "conflict", "error"}
                )
            ),
            "file-notes-refresh": has_service,
            "file-notes-recovery-retry": has_document and self._save_state == "error",
            "file-notes-recovery-reload": (
                has_document and self._save_state in {"conflict", "error"}
            ),
            "file-notes-recovery-save-copy": (
                has_document
                and (
                    (self._opened is not None and self._opened.is_excerpt)
                    or self._save_state in {"conflict", "error"}
                )
            ),
        }
        maintenance_ids = {
            "file-notes-protect",
            "file-notes-history",
            "file-notes-reload",
            "file-notes-refresh",
        }
        maintenance_available = any(
            visibility[action_id] for action_id in maintenance_ids
        )
        visibility["file-notes-maintenance-toggle"] = (
            maintenance_available and not resolving_conflict
        )
        file_actions = self.query_one("#file-notes-file-actions")
        reload_button = self.query_one("#file-notes-reload", Button)
        reload_target = self.query_one(
            (
                "#file-notes-save-copy"
                if critical_reload
                else "#file-notes-maintenance-toggle"
            ),
            Button,
        )
        action_children = tuple(file_actions.children)
        reload_index = action_children.index(reload_button)
        target_index = action_children.index(reload_target)
        if critical_reload:
            if reload_index != target_index - 1:
                file_actions.move_child(reload_button, before=reload_target)
        elif reload_index != target_index + 1:
            file_actions.move_child(reload_button, after=reload_target)
        focused = self.app.focused
        for action_id, displayed in visibility.items():
            if action_id in maintenance_ids:
                displayed = displayed and (
                    self._maintenance_expanded
                    or (action_id == "file-notes-reload" and critical_reload)
                )
            if confirming_reload:
                displayed = action_id == "file-notes-recovery-save-copy" and displayed
            button = self.query_one(f"#{action_id}", Button)
            if button is focused and not displayed:
                self._editor_action_focus_target = action_id
            button.display = displayed
        self.query_one("#file-notes-delete-spacer", Static).display = visibility[
            "file-notes-delete"
        ] and not self.has_class("-stack-editor-actions")

        maintenance_toggle = self.query_one("#file-notes-maintenance-toggle", Button)
        maintenance_toggle.label = (
            "Hide file actions" if self._maintenance_expanded else "More file actions"
        )
        maintenance = self.query_one("#file-notes-maintenance-actions")
        maintenance.display = (
            maintenance_available
            and self._maintenance_expanded
            and not resolving_conflict
            and not confirming_reload
        )
        resolution_copy = self.query_one(
            "#file-notes-resolution-copy",
            Static,
        )
        resolution_actions = self.query_one("#file-notes-resolution-actions")
        show_resolution = resolving_conflict and not confirming_reload
        resolution_copy.display = show_resolution
        resolution_actions.display = show_resolution
        for button in resolution_actions.query(Button):
            button.display = show_resolution
        confirmation_copy = self.query_one(
            "#file-notes-reload-confirm-copy",
            Static,
        )
        confirmation_actions = self.query_one("#file-notes-reload-confirm-actions")
        confirmation_copy.display = confirming_reload
        confirmation_actions.display = confirming_reload
        for button in confirmation_actions.query(Button):
            button.display = confirming_reload
            button.disabled = not confirming_reload

        for toolbar in self.query(".file-notes-toolbar"):
            toolbar.set_class(
                not any(button.display for button in toolbar.query(Button)),
                "-empty-actions",
            )

        if self._editor_action_focus_target is not None:
            for selector in dict.fromkeys(
                (
                    f"#{self._editor_action_focus_target}",
                    "#file-notes-restore",
                    "#file-notes-new",
                    "#file-notes-resolve-conflict",
                    "#file-notes-compare",
                    "#file-notes-maintenance-toggle",
                    "#file-notes-refresh",
                )
            ):
                candidate = self.query_one(selector, Button)
                if candidate.display and not candidate.disabled:
                    focused = self.app.focused
                    if (
                        focused is None
                        or focused.id == self._editor_action_focus_target
                    ):
                        candidate.focus()
                    self._editor_action_focus_target = None
                    break

    @contextmanager
    def _hold_path_transition(
        self,
    ) -> Iterator[tuple[FileNotesService, int] | None]:
        service = self._service
        binding = self._session_binding
        if (
            not self._active
            or self._root_transitioning
            or self._path_transitioning
            or service is None
            or binding is None
        ):
            yield None
            return
        lease = self._session_owner.try_acquire_transition(binding, "path")
        if lease is None:
            if self._session_owner.mutation_active(binding):
                self._set_action_status(_SESSION_GIT_MUTATION_BUSY)
            yield None
            return
        self._path_transitioning = True
        self._update_root_surface()
        self._update_controls()
        try:
            yield service, self._root_generation
        finally:
            self._path_transitioning = False
            lease.release()
            self._update_root_surface()
            self._update_controls()

    def _path_result_is_stale(
        self,
        service: FileNotesService,
        generation: int,
    ) -> bool:
        return (
            not self._active
            or not self.is_mounted
            or not self.query("#file-notes-root-status")
            or not self.query("#file-notes-editor")
            or generation != self._root_generation
            or service is not self._service
        )

    def _scan_for_root(
        self,
        service: FileNotesService,
        cancel_event: Event | None,
        generation: int,
    ) -> ScanResult:
        """Scan a candidate root on a worker thread, cancellably and bounded.

        Two halves of the same task-32121 wedge. The scan itself is now
        cancellable, so an abandoned one lets go of ``_service_lock``
        instead of holding it to the end of a home directory. And the wait
        for that lock is bounded, so a scan stuck inside a single
        uninterruptible syscall (a dead network mount) makes the NEXT
        change report a timeout instead of queueing behind it silently.

        That bound is the CALLER's deadline, not a second one down here
        (review round 2): abandoning an attempt sets its cancel flag, and
        ``Keep waiting`` extends the deadline that decides when to abandon.
        A worker-side timeout of its own ended the change a moment after
        the user asked for more time. A caller that passes no flag has
        nobody to abandon it, so it keeps a bound of its own.

        Args:
            service: Service bound to the candidate root.
            cancel_event: This attempt's own cancel flag, or None when the
                caller cannot abandon the scan.
            generation: The ``_root_generation`` this attempt owns, so its
                progress reports stop at the attempt that started them.

        Returns:
            The candidate root's scan result.

        Raises:
            ScanCancelled: If this attempt was abandoned, waiting for the
                lock or mid-scan.
            _ServiceLockBusy: If an earlier operation still holds the lock
                after ``ROOT_CHANGE_TIMEOUT_SECONDS``, for a caller that
                cannot abandon this attempt.
        """
        should_cancel = None if cancel_event is None else cancel_event.is_set
        deadline = monotonic() + ROOT_CHANGE_TIMEOUT_SECONDS
        while not self._service_lock.acquire(timeout=SERVICE_LOCK_POLL_SECONDS):
            if should_cancel is not None:
                if should_cancel():
                    raise ScanCancelled()
            elif monotonic() >= deadline:
                raise _ServiceLockBusy()
        try:
            return service.scan(
                should_cancel=should_cancel,
                on_progress=partial(
                    self._record_root_scan_progress, generation=generation
                ),
            )
        finally:
            self._service_lock.release()

    def _record_root_scan_progress(self, entries: int, *, generation: int) -> None:
        """Publish the running entry count from the scan thread.

        A plain attribute store, deliberately: the busy row reads it on its
        own repaint tick, so no cross-thread call is needed and a stale
        read is at worst one tick behind. It is not a cross-attempt store,
        though (PR #2549 review, finding 2): an abandoned scan's thread can
        still be inside its file loop when the next change resets the
        counter, and its next report would otherwise land on the new
        attempt's row.

        Args:
            entries: Entries this scan has seen so far.
            generation: The ``_root_generation`` the reporting scan was
                started for. A report from any older attempt is dropped.
        """
        if generation != self._root_generation:
            return
        self._root_scan_entries = entries

    def _report_root_change_reason(self, reason: str) -> None:
        """Keep one folder-change outcome visible until the next attempt.

        task-32121: the timeout reason used to be written only into the
        action-status line at the bottom of the editor pane, while the root
        row -- the line the user is actually watching -- silently reverted
        to the previously linked folder. The reason now owns the row until
        another folder change starts.
        """
        self._root_action_reason = reason
        self._set_action_status(reason)
        self._update_root_surface()

    async def set_root(
        self,
        path: str | Path,
        *,
        persist: bool = True,
        cancel_event: Event | None = None,
    ) -> bool:
        """Adopt one canonical root after the common draft leave guard.

        Args:
            path: Folder to link. Canonicalized here; a value that cannot
                be canonicalized ends the attempt.
            persist: Whether to write the adopted root to the config.
            cancel_event: The caller's flag for THIS attempt, set to
                abandon its scan (the deadline, Cancel, Escape and the back
                cue all go through it). Cancellation belongs to the caller:
                pass None and the scan runs to completion, bounded only by
                its own wait for the service lock.

        Returns:
            True when the folder was adopted. False covers every other
            outcome -- a refused leave guard, a busy session, a superseded
            attempt, an abandoned or timed-out scan -- and the previously
            linked folder is still in place. The reason a user needs is
            reported on the folder row, not returned here.
        """
        if not self._active or self._path_transitioning or self._shutdown:
            return False
        if not await self.flush_pending_work():
            if self._save_state in {"conflict", "error"}:
                self._report_root_change_reason(ROOT_CHANGE_DRAFT_COPY)
            return False
        if not self._active or self._path_transitioning or self._shutdown:
            return False
        expected_binding = (
            self._session_binding
            if self._session_binding is not None
            else self._initial_session_binding
        )
        root_lease = (
            None
            if expected_binding is None
            else self._session_owner.try_acquire_transition(
                expected_binding,
                "root",
            )
        )
        if expected_binding is not None and root_lease is None:
            if self._session_owner.mutation_active(expected_binding):
                self._set_action_status(
                    "Git operation in progress; root change is busy."
                )
            return False
        self._root_generation += 1
        generation = self._root_generation
        self._root_transitioning = True
        # task-32121: the previous attempt's outcome stops being reported
        # the moment a new one starts.
        self._root_scan_entries = 0
        self._root_action_reason = ""
        self._update_root_surface()
        self._update_controls()
        try:
            canonical = await asyncio.to_thread(self._canonical_root, path)
            if canonical is None:
                return False
            if self._replica_seed is _UNSET and self._replica is None:
                _, replica, _, warning = await asyncio.to_thread(
                    self._build_runtime,
                    generation,
                    expected_binding,
                    bind_session=False,
                )
                if not self._active or generation != self._root_generation:
                    return False
                self._replica = replica
                self._runtime_warning = warning
            service = await asyncio.to_thread(
                FileNotesService,
                canonical,
                self._replica,
                operation_lock=self._service_lock,
            )
            if not self._active or generation != self._root_generation:
                return False
            try:
                result = await asyncio.to_thread(
                    self._scan_for_root,
                    service,
                    cancel_event,
                    generation,
                )
            except ScanCancelled:
                # Abandonment bumps the generation, so a still-current
                # generation here means nobody has reported this yet.
                if generation == self._root_generation:
                    self._report_root_change_reason(ROOT_CHANGE_CANCELLED_COPY)
                return False
            except _ServiceLockBusy:
                if generation == self._root_generation:
                    self._report_root_change_reason(ROOT_CHANGE_TIMEOUT_COPY)
                return False
            # task-34382 (ADR-351): retention runs after the scan adopts the
            # candidate and BEFORE Recently-deleted is read, so the listing
            # never names entries the policy just expired. Failure warns; it
            # never blocks the root change.
            retention_warning = await self._enforce_retention(service, generation)
            if not self._active or generation != self._root_generation:
                return False
            if retention_warning:
                merged = "; ".join(
                    warning
                    for warning in (result.replica_warning, retention_warning)
                    if warning
                )
                result = replace(result, replica_warning=merged or None)
            deleted = await self._load_deleted_paths(
                replica=self._replica,
                service=service,
            )
            if not self._active or generation != self._root_generation:
                return False
            if not await self._commit_root_candidate(
                canonical,
                service,
                result,
                deleted,
                generation,
                expected_binding,
                persist=persist,
            ):
                return False
            return True
        finally:
            if root_lease is not None:
                root_lease.release()
            if generation == self._root_generation:
                self._root_transitioning = False
                self._update_root_surface()
                self._update_controls()

    async def open_path(self, relative_path: str) -> bool:
        """Flush the old draft, then open a disk file into the same editor."""
        service = self._service
        generation = self._root_generation
        if (
            not self._active
            or self._root_transitioning
            or self._path_transitioning
            or self._shutdown
            or service is None
        ):
            return False
        if self._opened is not None and not await self.flush_pending_work():
            # The refusal's reason (a failed save, a conflict) is in the work
            # pane; show it rather than ignore the open (TASK-38757 review).
            self._bring_work_forward()
            return False
        if (
            not self._active
            or self._root_transitioning
            or self._path_transitioning
            or generation != self._root_generation
            or service is not self._service
        ):
            return False
        with self._hold_path_transition() as transition:
            if transition is None:
                self._bring_work_forward()
                return False
            try:
                opened = await asyncio.to_thread(
                    service.open_file,
                    relative_path,
                )
            except Exception as error:
                self._set_action_status(f"Open failed: {error}")
                self._bring_work_forward()
                return False
            if (
                not self._active
                or generation != self._root_generation
                or service is not self._service
            ):
                return False
            self._apply_opened_document(opened, announce_editable=True)
            return True

    def _apply_opened_document(
        self,
        opened: OpenedFileNote,
        *,
        announce_editable: bool = False,
    ) -> None:
        if not self._active:
            return
        self._dismiss_reload_confirmation(focus_opener=False)
        self._opened = opened
        self._current_path = opened.relative_path
        self._selected_deleted_path = ""
        self._session_key = uuid4().hex
        self._set_delete_confirmation()
        editor = self.query_one("#file-notes-editor", TextArea)
        with editor.prevent(TextArea.Changed):
            editor.load_text(opened.body)
        self._sync_editor_read_only()
        self._sync_large_file_preview()
        self.query_one("#file-notes-path", Input).value = opened.relative_path
        self._fit_path_surfaces()
        if opened.editable:
            self._set_save_state("saved")
        else:
            self._set_save_state(
                "saved",
                f"read only: {opened.read_only_reason or 'unsupported content'}",
            )
        self._set_action_status(opened.replica_warning or "")
        if self._root_action_reason:
            # Review round 1: the folder-change reason owned the row until
            # the next folder change, so one timeout hid the linked folder
            # for the rest of the session. Opening a file ends it too.
            self._root_action_reason = ""
            self._update_root_surface()
        if self._narrow:
            self._set_narrow_view("editor")
        self._update_controls()
        self._sync_work_mode()
        if announce_editable and opened.editable:
            self.post_message(
                FileNotesEditableOpened(opened.relative_path).set_sender(self)
            )

    def _clear_open_document(
        self,
        *,
        keep_restore_path: bool = False,
        announce_identity_cleared: bool = True,
    ) -> None:
        had_identity = self._opened is not None
        self._dismiss_reload_confirmation(focus_opener=False)
        self._opened = None
        self._current_path = ""
        self._session_key = ""
        self._delete_confirmation_path = ""
        if not keep_restore_path:
            self._selected_deleted_path = ""
        self._close_path_task(restore_focus=False)
        if not self._active or not self.is_mounted:
            self._save_state = "idle"
            self._save_detail = ""
            return
        editor = self.query_one("#file-notes-editor", TextArea)
        with editor.prevent(TextArea.Changed):
            editor.load_text("")
        self._sync_editor_read_only()
        self._sync_large_file_preview()
        if not keep_restore_path:
            self.query_one("#file-notes-path", Input).value = ""
            self._fit_path_surfaces()
        self._set_delete_confirmation()
        self._set_save_state("idle")
        self._update_controls()
        if had_identity and announce_identity_cleared:
            self.post_message(FileNotesIdentityCleared().set_sender(self))

    def select_deleted(self, relative_path: str) -> bool:
        """Select one persistent tombstone for the Restore action."""
        if not self._active or relative_path not in self._deleted_paths:
            return False
        self._work_mode = "edit"
        self._sync_work_mode()
        self._selected_deleted_path = relative_path
        # task-34383: the export fallback belongs to the tombstone whose
        # restore was refused; a different selection retires it.
        if self._restore_refusal_path and self._restore_refusal_path != relative_path:
            self._restore_refusal_path = ""
        self._clear_open_document(keep_restore_path=True)
        self.query_one("#file-notes-path", Input).value = relative_path
        self._fit_path_surfaces()
        self._set_action_status("Ready to restore.")
        if self._narrow:
            self._set_narrow_view("editor")
        self._update_controls()
        return True

    async def refresh_files(self) -> bool:
        """Run one reconciliation off the UI loop and update retained widgets."""
        service = self._service
        generation = self._root_generation
        if service is None or self._path_transitioning:
            return False
        async with self._refresh_lock:
            if (
                not self._active
                or not self.is_mounted
                or not self.children
                or self._path_transitioning
                or generation != self._root_generation
                or service is not self._service
            ):
                return False
            try:
                result = await asyncio.to_thread(service.reconcile)
                # task-11: the tombstone list cannot move while the vault
                # signature is unchanged (only a full reconcile or a user
                # restore/delete changes it, and both refresh it
                # themselves), so the quiet tick reuses the retained
                # tuple instead of re-reading the replica.
                deleted = (
                    self._deleted_paths
                    if result.vault_unchanged
                    else await self._load_deleted_paths(
                        replica=self._replica,
                        service=service,
                    )
                )
            except Exception as error:
                self._refresh_failure = str(error)
                self._set_action_status(f"Refresh failed: {error}")
                # A failed reconcile never earns backoff: stay active so
                # the first healthy pass is picked up immediately.
                self._record_poll_activity(vault_unchanged=False)
                return False
            if self._path_result_is_stale(service, generation) or (
                not self.children or self._path_transitioning
            ):
                return False
            self._record_poll_activity(vault_unchanged=result.vault_unchanged)
            if not self._apply_reconcile(result, deleted):
                return False
            await self._handle_open_external_change(result)
        return True

    async def _handle_open_external_change(
        self,
        result: ReconcileResult,
        *,
        resuming: bool = False,
    ) -> None:
        opened = self._opened
        if opened is None:
            return
        path = opened.relative_path
        if path in result.deleted:
            self._set_save_state("conflict", "file deleted on disk")
            return
        changed = path in result.modified
        if resuming and not changed:
            entry = self._entries.get(path)
            changed = entry is not None and entry.content_hash != opened.content_hash
        if not changed:
            return
        state = self._save_state
        if state in {"conflict", "error"} or (
            state in {"dirty", "saving"} and not resuming
        ):
            self._set_save_state("conflict", "file changed on disk")
            return
        service = self._service
        generation = self._root_generation
        assert service is not None
        try:
            reloaded = await asyncio.to_thread(service.open_file, path)
        except Exception as error:
            self._set_save_state("error", f"reload failed: {error}")
            return
        if self._path_result_is_stale(service, generation):
            return
        if self._opened is not opened:
            return
        if self._save_state != state:
            if self._save_state in {"dirty", "saving", "conflict", "error"}:
                self._set_save_state("conflict", "file changed on disk")
            return
        if resuming and state in {"dirty", "saving"}:
            editor = self.query_one("#file-notes-editor", TextArea)
            if reloaded.body != editor.text:
                self._set_save_state("conflict", "file changed on disk")
                return
            self._opened = reloaded
            self._set_save_state("saved")
            self._set_action_status(reloaded.replica_warning or "")
            return
        self._apply_opened_document(reloaded)

    def _set_poll_interval(self, seconds: float) -> None:
        """Re-arm the poll timer only when the cadence changes (task-11).

        Stopping and recreating is safe even from inside a tick callback:
        Textual delivers the cancellation to the timer task after the
        callback returns. Re-arming on every call would reset the phase, so
        unchanged cadences are a no-op. Before mount (``_poll_timer`` is
        None) only the interval value moves; ``on_mount`` arms the timer
        with whatever the value is then.
        """
        if self._poll_timer is not None and seconds == self._poll_interval:
            return
        self._poll_interval = seconds
        if self._poll_timer is not None:
            self._poll_timer.stop()
            self._poll_timer = self.set_interval(seconds, self._start_poll)

    def _record_poll_activity(self, *, vault_unchanged: bool) -> None:
        """Advance the poll backoff from one reconcile outcome (task-11).

        A vault whose discovery signature moved keeps the active cadence;
        four consecutive quiet ticks decay the timer to the backoff
        ceiling. Errors and offline results arrive as ``vault_unchanged``
        False, so a struggling root never backs off.
        """
        if not vault_unchanged:
            if self._poll_quiet_ticks:
                self._poll_quiet_ticks = 0
                self._set_poll_interval(self._poll_base_interval)
            return
        self._poll_quiet_ticks += 1
        if self._poll_quiet_ticks == _POLL_BACKOFF_AFTER_TICKS:
            self._set_poll_interval(self._poll_backoff_interval)

    def _start_poll(self) -> None:
        # TASK-22219: skip the filesystem walk while this widget's screen is
        # not the top of the stack (covered by a modal/pushed screen, or the
        # Library screen is otherwise inactive). The timer itself keeps
        # ticking -- a no-op fire every interval costs nothing, and it IS the
        # resume path: the first tick after the screen is active again runs
        # the catch-up reconcile, so no pause/resume bookkeeping can rot.
        # Same gate as UI/Navigation/main_navigation.py's overflow tick;
        # Textual 8.2.8 `Screen.is_active` is `app.screen is self`.
        if (
            not self._active
            or not self.is_attached
            or not self.screen.is_active
            or self._root_transitioning
            or self._path_transitioning
            or self._service is None
            or (self._poll_worker is not None and not self._poll_worker.is_finished)
        ):
            return
        self._poll_worker = self.run_worker(
            self.refresh_files(),
            name="file-notes-poll",
            group="file-notes-poll",
            exclusive=True,
        )

    def _arm_autosave(self) -> None:
        if self._autosave_timer is not None:
            self._autosave_timer.stop()
        self._autosave_timer = self.set_timer(
            self._autosave_delay,
            self._start_autosave,
        )

    def _start_autosave(self) -> None:
        self._autosave_timer = None
        if not self._active or self._save_state != "dirty":
            return
        task = self._save_task
        if task is None or task.done():
            task = self._begin_save_task()
        self._attach_save_observer(task)

    def _begin_save_task(self) -> asyncio.Task[bool]:
        """Start one process-owned save that survives Textual node removal."""
        task = asyncio.create_task(
            self._save_draft(),
            name="file-notes-autosave-task",
        )
        self._save_task = task
        task.add_done_callback(self._save_task_finished)
        return task

    def _attach_save_observer(self, task: asyncio.Task[bool]) -> None:
        """Attach one mount-owned Worker observer without owning the save task."""
        if not self._active or not self.is_attached or task.done():
            return
        if self._save_worker is not None and not self._save_worker.is_finished:
            return
        self._save_worker = self.run_worker(
            self._observe_save_task(task),
            name="file-notes-autosave",
            group="file-notes-save",
            exclusive=False,
        )

    @staticmethod
    async def _observe_save_task(task: asyncio.Task[bool]) -> bool:
        """Observe a retained save without letting Worker cancellation own it."""
        return await asyncio.shield(task)

    def _save_task_finished(self, task: asyncio.Task[bool]) -> None:
        """Consume one save result and schedule a newer retained draft once."""
        if self._save_task is task:
            self._save_task = None
        try:
            saved = task.result()
        except asyncio.CancelledError:
            if self._save_state == "saving":
                self._set_save_state("dirty", "save interrupted")
        except Exception as error:
            self._set_save_state("error", str(error))
        else:
            if not saved and self._save_state == "saving":
                self._set_save_state("dirty", "save authority changed")
        if (
            self._active
            and self.is_attached
            and not self._shutdown
            and self._save_state == "dirty"
            and self._autosave_timer is None
        ):
            self._arm_autosave()

    async def _save_draft(self) -> bool:
        async with self._save_lock:
            opened = self._opened
            service = self._service
            generation = self._root_generation
            binding = self._session_binding
            session_key = self._session_key
            if opened is None or service is None:
                return True
            if self._save_state in {"conflict", "error"}:
                return False
            editor = self.query_one("#file-notes-editor", TextArea)
            body = editor.text
            self._set_save_state("saving")
            try:
                result = await asyncio.to_thread(
                    service.save_file,
                    opened,
                    body,
                    session_key=session_key,
                )
            except Exception as error:
                self._set_save_state("error", str(error))
                return False
            if (
                service is not self._service
                or generation != self._root_generation
                or binding != self._session_binding
                or session_key != self._session_key
                or opened is not self._opened
            ):
                return False
            if result.status == "ok" and result.content_hash is not None:
                self._opened = replace(
                    opened,
                    body=body,
                    content_hash=result.content_hash,
                )
                if editor.text == body:
                    self._set_save_state("saved")
                else:
                    self._set_save_state("dirty")
                    if self._active and self.is_attached:
                        self._arm_autosave()
                self._set_action_status(result.replica_warning or "")
                self._refresh_session_changes()
                return True
            if result.status in {"conflict", "missing"}:
                self._set_save_state("conflict", result.message or result.status)
            else:
                self._set_save_state("error", result.message or result.status)
            self._set_action_status(result.replica_warning or "")
            return False

    def _mutation_blocks_flush(self, binding: SessionBinding | None) -> bool:
        """Explain an exact-binding mutation refusal without changing admission."""
        if binding is None or not self._session_owner.mutation_active(binding):
            return False
        self._set_action_status(_SESSION_GIT_MUTATION_BUSY)
        return True

    async def flush_pending_work(self) -> bool:
        """Flush a pending autosave; unresolved draft states veto leaving."""
        binding = self._session_binding
        if self._root_transitioning or self._path_transitioning:
            return False
        if self._mutation_blocks_flush(binding):
            return False
        if not self._active:
            return self.leave_allowed
        if self._autosave_timer is not None:
            self._autosave_timer.stop()
            self._autosave_timer = None
        task = self._save_task
        if task is not None and not task.done():
            try:
                await asyncio.shield(task)
            except Exception:
                pass
        if self._save_state in {"conflict", "error"}:
            return False
        if self._save_state == "dirty":
            task = self._begin_save_task()
            self._attach_save_observer(task)
            try:
                await asyncio.shield(task)
            except Exception:
                pass
        binding = self._session_binding
        if self._mutation_blocks_flush(binding):
            return False
        return self.leave_allowed

    def report_key_save(self, before: SaveState, ok: bool) -> None:
        """Say what a Ctrl+S flush did, on this pane's own action line.

        TASK-34000.40 (N-33), ADR-299 rules (b)/(c): the key flushes the
        pending autosave now (``flush_pending_work``); this names the
        outcome where the pane already reports actions, and moves no focus.
        A refusal ``flush_pending_work`` already explained (a Git mutation
        holding the folder) keeps that explanation; a folder or path change
        under way says so (review M-4: it used to refuse in silence).

        Args:
            before: ``save_state`` when the key was pressed.
            ok: ``flush_pending_work``'s result.
        """
        state = self._save_state
        if state == "conflict":
            self._set_action_status(FILE_NOTES_KEY_SAVE_CONFLICT_COPY)
        elif state == "error":
            self._set_action_status(FILE_NOTES_KEY_SAVE_ERROR_COPY)
        elif not ok and (self._root_transitioning or self._path_transitioning):
            self._set_action_status(FILE_NOTES_KEY_SAVE_TRANSITION_COPY)
        elif ok and state not in {"dirty", "saving"}:
            self._set_action_status(
                "Saved."
                if before in {"dirty", "saving"}
                else LIBRARY_EDITOR_SAVE_NO_CHANGES
            )

    async def _rescan_after_action(self) -> bool:
        service = self._service
        generation = self._root_generation
        if not self._active or service is None:
            return False
        result = await asyncio.to_thread(service.scan)
        deleted = await self._load_deleted_paths(
            replica=self._replica,
            service=service,
        )
        if self._path_result_is_stale(service, generation):
            return False
        return self._apply_scan(result, deleted)

    def _operation_error(self, action: str, result: OperationResult) -> None:
        detail = (
            "destination already exists"
            if result.status == "exists"
            else result.message or result.status
        )
        self._set_action_status(f"{action} failed: {detail}")
        if self._opened is not None and result.status in {"conflict", "missing"}:
            self._set_save_state("conflict", detail)
        elif self._save_state in {"dirty", "saving"}:
            self._set_save_state("error", detail)

    def _validated_path_input(self, action: str) -> str | None:
        raw_path = self.query_one("#file-notes-path", Input).value
        relative_path = raw_path.strip()
        valid_text = validate_text_input(
            raw_path,
            max_length=4096,
            allow_html=True,
        )
        if not relative_path or not valid_text:
            self._set_action_status(f"{action} failed: unsupported path text.")
            return None
        return relative_path

    async def _complete_path_action(
        self,
        action: str,
        relative_path: str,
        operation: Callable[..., OperationResult],
        *args: object,
    ) -> bool:
        with self._hold_path_transition() as transition:
            if transition is None:
                return False
            service, generation = transition
            result = await asyncio.to_thread(operation, *args)
            if self._path_result_is_stale(service, generation):
                return False
            if not result.succeeded:
                self._operation_error(action, result)
                return False
            if not await self._rescan_after_action():
                return False
            try:
                opened = await asyncio.to_thread(service.open_file, relative_path)
            except Exception as error:
                self._set_action_status(f"Open failed: {error}")
                return False
            if self._path_result_is_stale(service, generation):
                return False
            self._apply_opened_document(opened, announce_editable=True)
            return True

    @on(TextArea.Changed, "#file-notes-editor")
    def _editor_changed(self, event: TextArea.Changed) -> None:
        event.stop()
        if (
            self._root_transitioning
            or self._path_transitioning
            or self._opened is None
            or not self._opened.editable
            or self._save_state == "conflict"
        ):
            return
        self._set_delete_confirmation()
        self._set_save_state("dirty")
        self._arm_autosave()

    def _stop_search_debounce_timer(self) -> None:
        if self._search_debounce_timer is not None:
            self._search_debounce_timer.stop()
            self._search_debounce_timer = None

    def _navigator_surface_refs(self) -> Any:
        """Cached refs to the five navigator surfaces (TASK-34938).

        Display toggles keep the widgets attached, so the refs stay valid;
        if a rebuild ever detaches them, the staleness check re-queries.
        Five attribute reads replace five query_one DOM walks per call.
        """

        class _Refs:
            __slots__ = ("search_row", "tree", "results", "entry", "panel")

        refs = self._navigator_refs
        if refs is not None and all(
            getattr(refs, name).is_attached for name in _Refs.__slots__
        ):
            return refs
        refs = _Refs()
        refs.search_row = self.query_one("#file-notes-search-row")
        refs.tree = self.query_one("#file-notes-tree", Tree)
        refs.results = self.query_one("#file-notes-search-results", Tree)
        refs.entry = self.query_one("#file-notes-session-changes", Button)
        refs.panel = self.query_one(
            "#file-notes-git-panel",
            LibraryFileNotesGitPanel,
        )
        self._navigator_refs = refs
        return refs

    @on(Input.Changed, "#file-notes-search")
    def _search_changed(self, event: Input.Changed) -> None:
        event.stop()
        query = event.value.strip()
        self._search_query = event.value
        results = self._navigator_surface_refs().results
        if not query:
            # Clearing the box restores the files navigator immediately.
            self._stop_search_debounce_timer()
            self._search_generation += 1
            if self._navigator_mode == "git":
                self._navigator_mode_before_git = "files"
            else:
                self._navigator_mode = "files"
            self._sync_navigator_mode()
            self._search_paths = ()
            results.reset(Text("Search results"))
            return
        # TASK-34938: repo-standard debounce -- the mode flip, worker
        # spawn, and query all run once typing pauses.
        self._stop_search_debounce_timer()
        self._search_debounce_timer = self.set_timer(
            FILE_NOTES_SEARCH_DEBOUNCE_SECONDS,
            partial(self._begin_search, query),
        )

    @on(Input.Submitted, "#file-notes-search")
    def _search_submitted(self, event: Input.Submitted) -> None:
        event.stop()
        query = event.value.strip()
        if query:
            self._stop_search_debounce_timer()
            self._begin_search(query)

    def _begin_search(self, query: str) -> None:
        self._search_debounce_timer = None
        if self._navigator_mode == "git":
            self._navigator_mode_before_git = "search"
        else:
            self._navigator_mode = "search"
        self._sync_navigator_mode()
        self._start_search(query)

    def _start_search(self, query: str) -> None:
        self._search_generation += 1
        generation = self._search_generation
        self.run_worker(
            self._run_search(query, generation),
            name="file-notes-search",
            group="file-notes-search",
            exclusive=True,
        )

    async def _run_search(self, query: str, generation: int) -> None:
        if self._replica is not None and self._service is not None:
            try:
                paths = await self._read_replica(
                    self._replica.search, self._service.root_key, query
                )
            except Exception:
                paths = []
            paths = paths or []
        else:
            # TASK-34938: match against the pre-folded path list -- no
            # per-keystroke casefold over every entry.
            folded = query.casefold()
            paths = [
                path
                for path, folded_path in zip(self._entries, self._entries_folded)
                if folded in folded_path
            ]
        if generation != self._search_generation or not self._active:
            return
        self._rebuild_search_results(tuple(paths))

    @property
    def editor_focused(self) -> bool:
        """Whether the file editor holds focus (the footer's Ctrl+End gate)."""
        return self._editor_widget.has_focus

    @property
    def editor_returns_to_tree(self) -> bool:
        """Whether Escape in the editor steps back to the files tree (task-32552)."""
        return (
            self.editor_focused
            and self._path_task == "none"
            and not self.reload_confirmation_active
            and self._visible_files_tree() is not None
        )

    def _visible_files_tree(self) -> Tree[object] | None:
        """Return the mounted, displayed files or search-results tree, if any."""
        for tree in (self._tree_widget, self._search_results_widget):
            if tree.is_mounted and tree.display and tree.region.width > 0:
                return tree
        return None

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        """Gate Escape to the focused editor so it falls through elsewhere.

        Args:
            action: The action name Textual is about to run.
            parameters: The action's arguments (unused here).

        Returns:
            ``False`` to let the key reach the screen's own Escape binding,
            otherwise ``True``.
        """
        if action == "focus_tree":
            return self.editor_returns_to_tree
        return True

    def action_focus_tree(self) -> None:
        """Escape from the editor: return to the files tree, keep the mode."""
        tree = self._visible_files_tree()
        if tree is not None:
            tree.focus()

    @on(Tree.NodeExpanded, "#file-notes-tree")
    def _tree_node_expanded(self, event: Tree.NodeExpanded[object]) -> None:
        """Materialize one folder level only when the user expands it."""
        self._populate_folder_node(event.node)

    @on(Tree.NodeSelected)
    async def _tree_node_selected(self, event: Tree.NodeSelected[object]) -> None:
        data = event.node.data
        if isinstance(data, _TreePageData):
            event.stop()
            parent = event.node.parent
            if parent is None:
                return
            last_node = self._append_tree_page(
                parent,
                data,
                page_node=event.node,
            )
            if event.node.parent is None and last_node is not None:
                tree = self.query_one(
                    (
                        "#file-notes-search-results"
                        if data.source == "search"
                        else "#file-notes-tree"
                    ),
                    Tree,
                )
                tree.move_cursor(last_node)
            return
        if not isinstance(data, tuple) or len(data) != 2:
            return
        kind, relative_path = data
        if kind == "file":
            event.stop()
            await self.open_path(relative_path)
        elif kind == "deleted":
            event.stop()
            if self._opened is not None and not await self.flush_pending_work():
                return
            self.select_deleted(relative_path)

    @on(Button.Pressed, "#file-notes-recovery-review")
    def _request_pairing_review(self, event: Button.Pressed) -> None:
        event.stop()
        if self._pairing_review_task is not None or self._path_transitioning:
            return
        self.run_worker(self._review_pairing(), group="file-notes-pairing-review")

    async def _review_pairing(self) -> None:
        from sqlite3 import Error as SQLiteError

        from .notes_recovery_dialog import NotesRecoveryDialog

        service = self._service
        generation = self._root_generation
        binding = self._session_binding
        self._pairing_review_generation += 1
        review_generation = self._pairing_review_generation
        if service is None or binding is None:
            self._set_action_status("Choose a local folder before reviewing pairing.")
            return

        def current() -> bool:
            return (
                not self._path_result_is_stale(service, generation)
                and self._session_binding == binding
                and self._pairing_review_generation == review_generation
            )

        async def call(method, *args):
            if not current():
                raise ValueError("File Notes selection changed")
            transition = self._hold_path_transition()
            if transition.__enter__() is None:
                transition.__exit__(None, None, None)
                raise ValueError("File Notes folder is busy")

            async def native():
                try:
                    return await asyncio.to_thread(method, *args)
                finally:
                    transition.__exit__(None, None, None)

            task = asyncio.create_task(native())
            self._pairing_review_task = task

            def retired(done):
                if not done.cancelled():
                    done.exception()
                self._pairing_review_task = None

            task.add_done_callback(retired)
            return await asyncio.shield(task)

        try:
            # Approval does not trigger the periodic replica reconciliation.
            if self._poll_timer is not None:
                self._poll_timer.pause()
            review = await call(service.preview_recovery)
            if current():
                async def approve(expected):
                    return await call(service.approve_recovery, expected)
                # TASK-32800.5: wait for the dialog, not just its mount.
                # `push_screen` returns once the screen is mounted, so this
                # coroutine fell straight out of the `try` while the review was
                # still open -- and with the only `resume()` in the file living
                # in the manual Refresh handler, the folder poll stayed paused
                # for the rest of the mount.
                await self.app.push_screen_wait(NotesRecoveryDialog(
                    review, current=current, approve=approve
                ))
        except (OSError, ValueError, RuntimeError, SQLiteError) as error:
            if current():
                self._set_action_status(f"Pairing review unavailable: {error}")
        finally:
            # The pause is scoped to the review, error path included.
            if self._poll_timer is not None:
                self._poll_timer.resume()

    @on(Button.Pressed, "#file-notes-choose-root")
    @on(Button.Pressed, "#file-notes-empty-choose")
    async def _choose_root(self, event: Button.Pressed) -> None:
        event.stop()
        await self._open_root_picker()

    async def _open_root_picker(self) -> None:
        """Open the folder picker on the current root, else the last
        browsed directory, else home."""
        location = (
            self._root
            if self._root is not None and self._root_offline is False
            else self._file_notes_browse_location()
        )
        await self.app.push_screen(
            SelectDirectory(
                location,
                title="Choose File Notes Folder",
                notes_context=picker_recent_context("file_notes"),
            ),
            callback=self._root_selected,
        )

    def _file_notes_browse_location(self) -> Path:
        """Return where Folder files should open with no root set (task-32174 AC#3).

        Keyed independently (``file_notes.browse``) from Import once and
        "Keep a folder synced" -- each picker context remembers its own
        last-used directory. The stored value is persisted user state, so it
        is validated in ``library_browse_location`` before it is used.
        """
        # task-32251 AC#5: nothing remembered yet falls through to the
        # folder `[notes] sync_directory` already names, then home.
        return browse_start_directory(
            get_cli_setting("file_notes", "browse", None)
        )

    @on(Button.Pressed, "#file-notes-use-sync-folder")
    @on(Button.Pressed, "#file-notes-empty-use-sync-folder")
    def _use_configured_sync_folder(self, event: Button.Pressed) -> None:
        """Link the folder ``[notes] sync_directory`` already names."""
        event.stop()
        folder = self._configured_sync_folder()
        if folder is not None:
            self._root_selected(folder)

    @on(Button.Pressed, "#file-notes-root-keep-waiting")
    def _keep_waiting_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        self.extend_root_change_deadline()

    def extend_root_change_deadline(self) -> bool:
        """Grant one in-flight folder change a second deadline.

        Returns:
            True when this call granted the extension; False when there is
            no wait to extend or its one extension is already spent.
        """
        if self._structural_wait is None or self._root_change_extension_used:
            return False
        self._root_change_extension_used = True
        self._root_change_extension = ROOT_CHANGE_TIMEOUT_SECONDS
        self._update_root_surface()
        return True

    @on(Button.Pressed, "#file-notes-root-choose-another")
    async def _choose_another_pressed(self, event: Button.Pressed) -> None:
        """Abandon the slow change and go straight back to the picker."""
        event.stop()
        self.cancel_structural_wait()
        await self._open_root_picker()

    @on(Button.Pressed, "#file-notes-root-details")
    def _show_root_details(self, event: Button.Pressed) -> None:
        """Open the exact root state without depending on pointer hover."""
        event.stop()
        self.app.push_screen(FileNotesRootDetailsDialog(self._root_status_detail))

    def _root_selected(self, path: Path | None) -> None:
        if path is None or not self._active:
            return
        self._persist_file_notes_browse_location(path)
        self.run_worker(
            self._change_root_with_deadline(path),
            name="file-notes-root-change",
            group="file-notes-root-change",
            exclusive=True,
        )

    def _persist_file_notes_browse_location(self, path: Path) -> None:
        """Off the event loop: remember the picked Folder files directory."""
        generation = claim_browse_directory("file_notes", "browse")
        self.run_worker(
            lambda: remember_browse_directory(
                "file_notes",
                "browse",
                path,
                generation,
                recent_context=picker_recent_context("file_notes"),
            ),
            thread=True,
        )

    async def _change_root_with_deadline(self, path: Path) -> None:
        """Run one folder change under a deadline the user can cut short.

        task-32055: ``set_root`` itself is unbounded -- it scans a folder
        that may live on an unreachable network volume -- and while it ran,
        every leave guard that consults ``_root_transitioning`` refused,
        which is how a folder change swallowed Escape, the back cue and the
        palette. The wait now owns a cancellable task, publishes an honest
        status line, and always leaves the previously linked folder in
        place when it does not complete.
        """
        previous_root = self._root
        cancel_event = Event()
        change = asyncio.ensure_future(
            self.set_root(path, cancel_event=cancel_event)
        )
        self._root_change_extension = None
        self._root_change_extension_used = False
        wait = self._begin_structural_wait("Changing folder", change, cancel_event)
        try:
            # task-32121: ``asyncio.wait`` rather than ``wait_for`` so the
            # deadline can be extended once by Keep waiting without the
            # first expiry killing the task.
            budget = ROOT_CHANGE_TIMEOUT_SECONDS
            while True:
                done, _pending = await asyncio.wait({change}, timeout=budget)
                if done:
                    await change
                    break
                extension = self._root_change_extension
                if extension is not None:
                    self._root_change_extension = None
                    budget = extension
                    self._update_root_surface()
                    continue
                # ``set_root``'s own ``finally`` only clears the transition
                # once the cancelled coroutine unwinds -- release the canvas
                # now, on the same seam an explicit Cancel uses.
                self._abandon_root_change_task(change, cancel_event)
                self._abandon_root_change(
                    wait,
                    ROOT_CHANGE_TIMEOUT_COPY
                    if self._root == previous_root
                    else ROOT_CHANGE_LANDED_COPY,
                )
                break
        except asyncio.CancelledError:
            # ``asyncio.wait`` leaves the change running when THIS coroutine
            # is cancelled (a superseding folder pick, a screen teardown);
            # abandoning it here is what stops its scan thread.
            if not change.done():
                self._abandon_root_change_task(change, cancel_event)
            if not wait.cancelled:
                raise
            # The cancel receipt was written the moment Cancel was pressed;
            # the commit may have crossed it since (see
            # ROOT_CHANGE_LANDED_COPY). Both branches settle only once the
            # task is done, so ``self._root`` is now final either way.
            if self._root != previous_root:
                # Through the reason channel, not just the action status:
                # the cancel receipt already owns the folder row, and
                # leaving it there tells the user the previous folder was
                # kept while the new one is linked (review round 2).
                self._report_root_change_reason(ROOT_CHANGE_LANDED_COPY)
        finally:
            self._end_structural_wait(wait)

    def _begin_structural_wait(
        self,
        label: str,
        task: asyncio.Task[Any],
        cancel_event: Event | None = None,
    ) -> StructuralWait:
        """Publish one cancellable wait and arm its patience repaint."""
        wait = StructuralWait(
            label=label,
            started_at=monotonic(),
            cancel=partial(self._abandon_root_change_task, task, cancel_event),
            owner=WAIT_OWNER_FILE_NOTES,
        )
        self._structural_wait = wait
        self._structural_wait_task = task
        if self._structural_wait_timer is not None:
            self._structural_wait_timer.stop()
        # task-32121: repeating, not one-shot -- the running entry count
        # the busy row reports has to keep moving while a big folder is
        # still being walked.
        self._structural_wait_timer = (
            self.set_interval(
                STRUCTURAL_WAIT_PATIENCE_SECONDS,
                self._update_root_surface,
            )
            if self._active and self.is_mounted
            else None
        )
        self._update_root_surface()
        return wait

    def _end_structural_wait(self, wait: StructuralWait | None = None) -> None:
        """Clear the wait (and its timer) once its operation has settled."""
        if wait is not None and self._structural_wait is not wait:
            return
        self._structural_wait = None
        self._structural_wait_task = None
        if self._structural_wait_timer is not None:
            self._structural_wait_timer.stop()
            self._structural_wait_timer = None
        self._update_root_surface()
        self._update_controls()

    def _abandon_root_change_task(
        self,
        task: asyncio.Task[Any],
        cancel_event: Event | None = None,
    ) -> None:
        """Cancel the wait's task and release the canvas in the same beat.

        The transition flags are cleared HERE rather than in ``set_root``'s
        own ``finally``: that only runs once the cancelled coroutine
        unwinds, and every leave guard consulted in the meantime would
        still refuse -- which is the swallowed-Escape bug. Bumping the
        generation makes the abandoned run's late results stale, so it can
        never commit the folder it was still scanning.

        Invariant (task-32180): **every** way a folder change ends early
        arrives here, and nothing else releases the previous scan's hold on
        ``_service_lock``. Three call sites reach it: the deadline and the
        ``CancelledError`` branch of ``_change_root_with_deadline``, and
        the ``StructuralWait.cancel`` partial that Cancel, Escape, the back
        cue, the navigation flush and ``Choose another`` all go through. A
        re-entrant folder change arrives by the second of those: the worker
        is ``exclusive=True`` in the ``file-notes-root-change`` group, so
        picking a second folder cancels the first worker.

        What it is NOT: synchronous. Textual's exclusive-worker cancel
        delivers ``CancelledError`` on a later loop turn, so the new
        attempt's ``set_root`` can reach ``_scan_for_root`` while the
        abandoned scan still holds the lock. That overlap is covered, not
        avoided: ``_scan_for_root`` polls the lock and gives up only on
        THIS attempt's cancel flag, so the new attempt simply waits out
        the microseconds the old one needs to notice its flag. Do not
        write an assertion here claiming the previous attempt is already
        finished -- it usually is not.
        """
        task.cancel()
        # task-32121: the asyncio cancel never reached the scan THREAD,
        # which kept ``_service_lock`` and wedged every later folder change
        # for the rest of the session. This is the flag it watches -- THIS
        # attempt's, passed in with its task: a superseding pick starts its
        # own attempt before this one unwinds, so reading current widget
        # state here cancelled the wrong scan (review round 1).
        if cancel_event is not None:
            cancel_event.set()
        self._root_generation += 1
        self._root_transitioning = False

    def _abandon_root_change(
        self,
        wait: StructuralWait,
        reason: str,
        *,
        leaving: bool = False,
    ) -> None:
        """Report why a folder change ended and keep the current folder.

        Args:
            wait: The wait being abandoned.
            reason: What to tell the user.
            leaving: Whether the user is leaving this surface. task-32102:
                the reason line owns the root row, which is exactly the
                canvas being torn down on the way out -- nobody ever read
                it. A toast is app-wide, so it follows the user to wherever
                they land instead.
        """
        self._end_structural_wait(wait)
        if leaving:
            self.app.notify(reason)
            return
        self._report_root_change_reason(reason)

    def cancel_structural_wait(self, *, leaving: bool = False) -> bool:
        """Abandon the in-flight structural wait, keeping the current folder.

        The single seam for every exit: the Cancel button, Escape, the back
        cue and the app's navigation flush all reach it, so a structural
        wait can gate the WRITE (a second folder change) without ever
        gating the way out.

        Args:
            leaving: Whether this exit also leaves the surface, in which
                case the outcome is announced rather than written to the
                row the user is walking away from (task-32102).

        Returns:
            True when a wait was actually abandoned.
        """
        wait = self._structural_wait
        if wait is None or not wait.request_cancel():
            return False
        self._abandon_root_change(wait, ROOT_CHANGE_CANCELLED_COPY, leaving=leaving)
        return True

    @on(Button.Pressed, "#library-structural-wait-cancel")
    def _structural_wait_cancel_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        self.cancel_structural_wait()

    @on(Button.Pressed, "#file-notes-back")
    def _back_to_navigator(self, event: Button.Pressed) -> None:
        event.stop()
        self._navigator_chosen = True
        # TASK-38982: Back hides itself in the navigator view, and the Files
        # pane is still closed (disabled) until the layout reopens it. Park
        # focus on the Files grip first, so it is never None; the files take
        # it once their pane shows.
        shell = self._reader_shell
        if shell is not None:
            self.screen.set_focus(shell.items_grip, scroll_visible=False)
        self._set_narrow_view("navigator")
        results = self._search_results_widget
        self._focus_once_shown(results if results.display else self._tree_widget)

    @on(Button.Pressed, "#file-notes-session-changes")
    def _session_git_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        entry_owned_focus = event.button.has_focus
        if self._navigator_mode != "git":
            self._navigator_mode_before_git = (
                "search" if self._navigator_mode == "search" else "files"
            )
        self._navigator_mode = "git"
        self._sync_navigator_mode()
        if entry_owned_focus:
            self.screen.set_focus(
                self.query_one("#file-notes-git-back", Button),
                scroll_visible=False,
            )
        self.call_after_refresh(self._focus_session_git_panel)
        self.run_worker(
            self._open_session_git(),
            name="file-notes-git-open",
            group="file-notes-git-open",
            exclusive=True,
        )

    def _focus_session_git_panel(self, retries_remaining: int = 8) -> None:
        """Move focus off the hidden entry into the visible Git surface."""
        if (
            not self._active
            or not self.is_mounted
            or self._navigator_mode != "git"
            or self._git_panel_widget.commit_phase != "list"
        ):
            return
        entry = self.query_one("#file-notes-session-changes", Button)
        back = self.query_one("#file-notes-git-back", Button)
        rows = self.query_one("#file-notes-git-rows", ListView)
        focused = self.app.focused
        if not (
            focused is entry
            or focused is back
            or focused is rows
            or (focused is not None and rows in focused.ancestors)
        ):
            return
        if self._git_panel_widget.rows:
            if rows.display:
                self.screen.set_focus(rows, scroll_visible=False)
            elif retries_remaining:
                self.call_after_refresh(
                    self._focus_session_git_panel,
                    retries_remaining - 1,
                )
            else:
                self.screen.set_focus(back, scroll_visible=False)
            return
        self.screen.set_focus(back, scroll_visible=False)

    @on(LibraryFileNotesGitPanel.BackRequested)
    def _session_git_back(
        self,
        event: LibraryFileNotesGitPanel.BackRequested,
    ) -> None:
        event.stop()
        self._navigator_mode = self._navigator_mode_before_git
        self._sync_navigator_mode()
        self.call_after_refresh(
            self.query_one("#file-notes-session-changes", Button).focus
        )

    @on(LibraryFileNotesGitPanel.RefreshRequested)
    def _session_git_refresh(
        self,
        event: LibraryFileNotesGitPanel.RefreshRequested,
    ) -> None:
        event.stop()
        self._start_git_refresh()

    @on(LibraryFileNotesGitPanel.TrustRequested)
    def _session_git_trust(
        self,
        event: LibraryFileNotesGitPanel.TrustRequested,
    ) -> None:
        event.stop()
        self.run_worker(
            self._open_session_git(force_prompt=True),
            name="file-notes-git-trust",
            group="file-notes-git-open",
            exclusive=True,
        )

    @on(LibraryFileNotesGitPanel.ReviewPushRequested)
    def _session_git_review_push(
        self,
        event: LibraryFileNotesGitPanel.ReviewPushRequested,
    ) -> None:
        """Start local proof and adopt only the service-retained operation."""
        event.stop()
        binding = self._session_binding
        availability = self._push_availability
        service = self._session_git_service()
        key = (
            None
            if binding is None or availability is None
            else self._push_key_for_availability(binding, availability)
        )
        if (
            binding is None
            or availability is None
            or event.availability != availability
            or service is None
            or key is None
            or key != self._push_key
        ):
            return
        try:
            service.start_push_review(binding)
            operation = self._retained_push_after_start(
                service,
                key,
                "local_proof",
            )
        except (GitMutationAdmissionError, RuntimeError):
            self._publish_push_review_admission_failure()
            return
        self._adopt_push_operation(operation, key)

    @on(LibraryFileNotesGitPanel.PushOperationRequested)
    def _session_git_push_operation(
        self,
        event: LibraryFileNotesGitPanel.PushOperationRequested,
    ) -> None:
        """Dispatch one typed action for an exact push operation ID."""
        event.stop()
        handler = {
            "endpoint_details": self._session_git_push_endpoint_details,
            "back_from_review": self._session_git_back_from_push_review,
            "push_reviewed_commit": self._session_git_push_reviewed_commit,
            "cancel_check": self._session_git_cancel_push_check,
            "back_to_files": self._session_git_back_to_files_push_continues,
            "back_to_session": self._session_git_back_to_push_session,
            "review_again": self._session_git_review_push_again,
            "check_remote_again": self._session_git_check_remote_again,
        }[event.action]
        handler(event.operation_id)

    def _session_git_push_endpoint_details(self, operation_id: int) -> None:
        """Open exact review details only for the current operation ID."""
        projection = self._push_review_projection
        if (
            projection is None
            or self._push_view_phase != "review"
            or operation_id != self._push_operation_id
        ):
            return
        self.app.push_screen(
            PushEndpointDetailsDialog(
                projection.review.destination,
                restore_focus=False,
            ),
            callback=partial(
                self._restore_push_review_details_focus,
                operation_id,
            ),
        )

    def _restore_push_review_details_focus(
        self,
        operation_id: int,
        _result: None,
    ) -> None:
        self._git_panel_widget.restore_push_focus(
            "review",
            operation_id,
            "#file-notes-git-push-review-details",
        )

    def _session_git_back_from_push_review(self, operation_id: int) -> None:
        """Discard only the exact ready review selected by the user."""
        operation = self._push_operation
        key = self._push_operation_key
        service = self._session_git_service()
        if (
            operation is None
            or key is None
            or service is None
            or self._push_view_phase != "review"
            or operation_id != self._push_operation_id
            or not self._push_operation_is_current(
                operation,
                key,
                operation_id,
            )
            or not service.cancel_push(key.binding, operation)
        ):
            return
        self._push_operation_id += 1
        self._push_operation = None
        self._push_operation_key = None
        self._push_operation_admitted = False
        self._push_observer_task = None
        self._push_key = self._push_key_for_availability(
            key.binding,
            self._push_availability,
        )
        self._return_push_to_list()

    def _session_git_push_reviewed_commit(self, operation_id: int) -> None:
        """Consume one workspace-held review and adopt the retained push."""
        operation = self._push_operation
        key = self._push_operation_key
        handle = self._push_review_handle
        service = self._session_git_service()
        if (
            operation is None
            or key is None
            or handle is None
            or service is None
            or self._push_view_phase != "review"
            or operation_id != self._push_operation_id
            or not self._push_operation_is_current(
                operation,
                key,
                operation_id,
            )
        ):
            return
        try:
            service.start_push(key.binding, handle)
            next_operation = self._retained_push_after_start(
                service,
                key,
                "push",
            )
        except (GitMutationAdmissionError, RuntimeError):
            self._set_push_result_projection(
                PushPanelResultProjection(
                    title="Blocked",
                    message=(
                        "The reviewed push could not start. Review the exact "
                        "candidate again."
                    ),
                    action="review_again",
                )
            )
            return
        self._push_review_handle = None
        self._adopt_push_operation(next_operation, key)

    def _session_git_cancel_push_check(self, operation_id: int) -> None:
        """Request cancellation only before the exact push child starts."""
        operation = self._push_operation
        key = self._push_operation_key
        service = self._session_git_service()
        if (
            operation is None
            or key is None
            or service is None
            or self._push_view_phase not in {"checking_candidate", "checking_remote"}
            or operation_id != self._push_operation_id
            or not self._push_operation_is_current(
                operation,
                key,
                operation_id,
            )
        ):
            return
        accepted = service.cancel_push(key.binding, operation)
        if accepted:
            self._push_operation_id += 1
            self._push_operation_admitted = False
            self._push_result = None
            self._push_phase = "idle"
            self._return_push_to_list()
            self._render_session_git_label()
        elif not accepted and operation.child_started:
            self._push_phase = "pushing"
            self._push_view_phase = "pushing"
            self._render_session_git_label()
            self._render_current_push_view()

    def _session_git_back_to_files_push_continues(
        self,
        operation_id: int,
    ) -> None:
        """Hide an admitted push while retaining the one existing observer."""
        operation = self._push_operation
        key = self._push_operation_key
        if (
            operation is None
            or key is None
            or self._push_view_phase not in {"checking_uncertain", "pushing"}
            or operation_id != self._push_operation_id
            or (
                operation.kind != "recovery"
                and (operation.kind != "push" or not operation.child_started)
            )
            or not self._push_operation_is_current(
                operation,
                key,
                operation_id,
            )
        ):
            return
        self._navigator_mode = self._navigator_mode_before_git
        self._sync_navigator_mode()
        self.call_after_refresh(
            self.query_one("#file-notes-session-changes", Button).focus
        )

    def _session_git_back_to_push_session(self, operation_id: int) -> None:
        """Leave one proven result without disturbing retained service state."""
        if (
            self._push_view_phase == "result"
            and operation_id == self._push_operation_id
            and self._push_result_projection is not None
        ):
            self._return_push_to_list()

    def _session_git_review_push_again(self, operation_id: int) -> None:
        """Begin fresh local proof after one definite failed attempt."""
        context = self._current_push_result_context(
            operation_id,
            "review_again",
        )
        availability = self._push_availability
        if context is None or availability is None:
            return
        service, _operation, key = context
        if self._push_key_for_availability(key.binding, availability) != key:
            return
        try:
            service.start_push_review(key.binding)
            next_operation = self._retained_push_after_start(
                service,
                key,
                "local_proof",
            )
        except (GitMutationAdmissionError, RuntimeError):
            self._publish_push_review_admission_failure()
            return
        self._adopt_push_operation(next_operation, key)

    def _session_git_check_remote_again(self, operation_id: int) -> None:
        """Query only the retained uncertain destination; never push again."""
        context = self._current_push_result_context(
            operation_id,
            "check_remote_again",
        )
        if context is None:
            return
        service, operation, key = context
        self._start_push_recovery_query(
            service,
            operation,
            key,
            operation_id,
        )

    @on(LibraryFileNotesGitPanel.CommitStagedRequested)
    def _session_git_commit_staged(
        self,
        event: LibraryFileNotesGitPanel.CommitStagedRequested,
    ) -> None:
        """Adopt only the exact current availability projection as a draft."""
        event.stop()
        projection = self._commit_availability
        if (
            projection is None
            or event.binding_key != projection.binding_key
            or not isinstance(event.binding_key, _CommitBindingKey)
            or event.binding_key.binding != self._session_binding
        ):
            self._git_panel_widget.invalidate_commit_binding()
            self._set_action_status(
                "Commit availability changed; Refresh and try again."
            )
            return
        draft = self._commit_draft
        if draft is None or draft.key != event.binding_key:
            self._commit_draft = _CommitDraftState(
                event.binding_key,
                projection.subject,
                projection.body,
            )
        self._commit_view_phase = "form"

    @on(LibraryFileNotesGitPanel.CommitDraftChanged)
    def _session_git_commit_draft_changed(
        self,
        event: LibraryFileNotesGitPanel.CommitDraftChanged,
    ) -> None:
        """Retain literal message edits only for their exact active key."""
        event.stop()
        draft = self._commit_draft
        if (
            draft is None
            or event.binding_key != draft.key
            or draft.key.binding != self._session_binding
        ):
            return
        self._commit_draft = replace(
            draft,
            subject=event.subject,
            body=event.body,
        )
        projection = self._commit_availability
        if projection is not None and projection.binding_key == draft.key:
            self._commit_availability = replace(
                projection,
                subject=event.subject,
                body=event.body,
            )

    @on(LibraryFileNotesGitPanel.ReviewCommitRequested)
    async def _session_git_review_commit(
        self,
        event: LibraryFileNotesGitPanel.ReviewCommitRequested,
    ) -> None:
        """Settle the editor, then start one retained service review."""
        event.stop()
        draft = self._commit_draft
        service = self._session_git_service()
        if (
            draft is None
            or service is None
            or event.binding_key != draft.key
            or event.subject != draft.subject
            or event.body != draft.body
            or not self._commit_key_is_current(draft.key)
        ):
            self._git_panel_widget.return_to_commit_list()
            self._set_action_status(
                "Commit draft changed before review; reopen it and try again."
            )
            return
        self._release_commit_editor_lease()
        lease = self._acquire_editor_read_only(draft.key.binding)
        if lease is None:
            self._git_panel_widget.return_to_commit_list()
            self._set_action_status(
                "Commit binding changed before review; Refresh and try again."
            )
            return
        self._commit_editor_lease = lease
        if not await self._settle_commit_editor(lease):
            if self._commit_editor_lease is lease:
                self._commit_editor_lease = None
            projection = self._current_commit_draft_projection(
                form_error=self._action_detail,
            )
            if projection is not None:
                self._commit_view_phase = "form"
                self._git_panel_widget.render_commit_form(projection)
            return
        if not self._commit_key_is_current(draft.key):
            self._release_commit_editor_lease()
            self._invalidate_commit_binding(
                "Repository changed while saving; the commit draft was cleared."
            )
            return
        try:
            service.start_commit_review(
                draft.key.binding,
                draft.subject,
                draft.body,
            )
            operation = service.retained_commit_operation(draft.key.binding)
            if operation is None or operation.kind != "review":
                raise RuntimeError("retained commit review is unavailable")
        except (GitMutationAdmissionError, RuntimeError) as error:
            self._release_commit_editor_lease()
            projection = self._current_commit_draft_projection(
                form_error=str(error),
            )
            if projection is not None:
                self._commit_view_phase = "form"
                self._git_panel_widget.render_commit_form(projection)
            self._set_action_status(f"Commit review blocked: {error}")
            return
        operation_id = self._begin_commit_operation(operation, "checking")
        self._commit_review_handle = None
        self._commit_review_projection = None
        self._commit_result_projection = None
        self._attach_commit_lease_settlement(
            operation,
            draft.key,
            lease,
            hold_ready_review=True,
        )
        self._set_action_status("Checking commit…")
        self._git_commit_worker = self.run_worker(
            self._observe_commit_review(
                operation,
                draft.key,
                operation_id,
            ),
            name="file-notes-git-commit-review",
            group="file-notes-git-commit",
            exclusive=True,
        )

    async def _observe_commit_review(
        self,
        operation: RetainedCommitOperation,
        key: _CommitBindingKey,
        operation_id: int,
    ) -> None:
        """Render one retained review settlement only while it is current."""
        try:
            result = await operation.wait()
        except asyncio.CancelledError:
            raise
        except Exception as error:
            if self._commit_operation_is_current(operation, key, operation_id):
                self._release_commit_editor_lease()
                self._commit_view_phase = "form"
                projection = self._current_commit_draft_projection(
                    form_error=f"Commit review failed: {error}",
                )
                if projection is not None:
                    self._git_panel_widget.render_commit_form(projection)
            return
        if not isinstance(
            result, CommitReviewResult
        ) or not self._commit_operation_is_current(
            operation,
            key,
            operation_id,
        ):
            return
        if (
            result.state == "ready"
            and result.handle is not None
            and result.projection is not None
        ):
            projection = self._build_commit_review_projection(
                key,
                result.projection,
            )
            if projection is None:
                service = self._session_git_service()
                if service is not None:
                    service.cancel_commit(key.binding)
                self._release_commit_editor_lease()
                self._commit_view_phase = "form"
                draft_projection = self._current_commit_draft_projection(
                    form_error=("Session notes changed; Refresh and review again."),
                )
                if draft_projection is not None:
                    self._git_panel_widget.render_commit_form(draft_projection)
                return
            self._commit_review_handle = result.handle
            self._commit_review_projection = projection
            self._commit_view_phase = "review"
            self._git_panel_widget.render_commit_review(projection)
            self._start_commit_review_diff(key.binding, projection)
            self._set_action_status("Commit review ready.")
            return
        self._commit_review_handle = None
        self._commit_review_projection = None
        if result.state == "cancelled":
            self._commit_view_phase = "list"
            self._git_panel_widget.return_to_commit_list(
                restore_entry_focus=True,
            )
            self._set_action_status("Commit review cancelled.")
            return
        self._commit_view_phase = "form"
        detail = result.message or "Commit review was blocked."
        projection = self._current_commit_draft_projection(
            form_error=detail,
        )
        if projection is not None:
            self._git_panel_widget.render_commit_form(projection)
        self._set_action_status(detail)

    def _build_commit_review_projection(
        self,
        key: _CommitBindingKey,
        review,
    ) -> CommitPanelReviewProjection | None:
        """Render the service's immutable, Git-proven included-note facts."""
        if not self._commit_key_is_current(key):
            return None
        try:
            return CommitPanelReviewProjection(
                review,
                key.repository,
                tuple(
                    CommitReviewNoteProjection(note) for note in review.included_notes
                ),
            )
        except ValueError:
            return None

    @on(LibraryFileNotesGitPanel.EditCommitMessageRequested)
    def _session_git_edit_commit_message(
        self,
        event: LibraryFileNotesGitPanel.EditCommitMessageRequested,
    ) -> None:
        """Consume any ready review and restore editor writability."""
        event.stop()
        key = self._active_commit_key()
        service = self._session_git_service()
        if key is not None and service is not None:
            service.cancel_commit(key.binding)
        self._commit_review_handle = None
        self._commit_review_projection = None
        self._commit_result_projection = None
        self._commit_view_phase = "form"
        self._release_commit_editor_lease()

    @on(LibraryFileNotesGitPanel.ConfirmCommitRequested)
    def _session_git_confirm_commit(
        self,
        event: LibraryFileNotesGitPanel.ConfirmCommitRequested,
    ) -> None:
        """Start exact revalidation and observe the child-start boundary."""
        event.stop()
        key = self._active_commit_key()
        draft = self._commit_draft
        handle = self._commit_review_handle
        review = self._commit_review_projection
        lease = self._commit_editor_lease
        service = self._session_git_service()
        if (
            key is None
            or draft is None
            or handle is None
            or review is None
            or lease is None
            or service is None
        ):
            self._release_commit_editor_lease()
            self._commit_view_phase = "form"
            projection = self._current_commit_draft_projection(
                form_error="Commit review expired; review again.",
            )
            if projection is not None:
                self._git_panel_widget.render_commit_form(projection)
            return
        try:
            service.start_commit(
                key.binding,
                handle,
                subject=draft.subject,
                body=draft.body,
            )
            operation = service.retained_commit_operation(key.binding)
            if operation is None or operation.kind != "commit":
                raise RuntimeError("retained commit operation is unavailable")
        except (GitMutationAdmissionError, RuntimeError) as error:
            self._release_commit_editor_lease()
            self._commit_review_handle = None
            self._commit_review_projection = None
            self._commit_view_phase = "form"
            projection = self._current_commit_draft_projection(
                form_error=str(error),
            )
            if projection is not None:
                self._git_panel_widget.render_commit_form(projection)
            return
        self._commit_review_handle = None
        operation_id = self._begin_commit_operation(operation, "confirming")
        self._attach_commit_lease_settlement(
            operation,
            key,
            lease,
            hold_ready_review=False,
        )
        self._set_action_status("Checking commit before branch update…")
        self._git_commit_child_worker = self.run_worker(
            self._observe_commit_child_start(operation, key, operation_id),
            name="file-notes-git-commit-child",
            group="file-notes-git-commit-child",
            exclusive=True,
        )
        self._git_commit_worker = self.run_worker(
            self._observe_commit_outcome(operation, key, operation_id),
            name="file-notes-git-commit-outcome",
            group="file-notes-git-commit",
            exclusive=True,
        )

    async def _observe_commit_child_start(
        self,
        operation: RetainedCommitOperation,
        key: _CommitBindingKey,
        operation_id: int,
    ) -> None:
        """Render execution only after the exact service-owned transition."""
        try:
            child_started = await operation.wait_child_started()
        except asyncio.CancelledError:
            raise
        if (
            not child_started
            or operation.settled
            or not self._commit_operation_is_current(
                operation,
                key,
                operation_id,
            )
        ):
            return
        review = self._commit_review_projection
        count = 0 if review is None else review.review.included_note_count
        self._commit_view_phase = "executing"
        self._git_panel_widget.render_commit_executing(CommitExecutionProjection(count))
        self._set_action_status(f"Committing {session_note_count(count)}…")

    async def _observe_commit_outcome(
        self,
        operation: RetainedCommitOperation,
        key: _CommitBindingKey,
        operation_id: int,
    ) -> None:
        """Render one typed terminal/recoverable outcome with stale guards."""
        try:
            result = await operation.wait()
        except asyncio.CancelledError:
            raise
        except Exception:
            if self._commit_operation_is_current(operation, key, operation_id):
                self._commit_operation_id += 1
                self._commit_operation = None
                self._commit_review_handle = None
                self._commit_review_projection = None
                self._commit_result_projection = None
                self._release_commit_editor_lease()
                self._commit_view_phase = "form"
                detail = (
                    "Commit result could not be observed. "
                    "Inspect Git before trying again."
                )
                projection = self._current_commit_draft_projection(
                    form_error=detail,
                )
                if projection is not None:
                    self._git_panel_widget.render_commit_form(projection)
                self._set_action_status(detail)
            return
        if not isinstance(
            result, CommitOutcome
        ) or not self._commit_operation_is_current(
            operation,
            key,
            operation_id,
        ):
            return
        self._commit_review_handle = None
        if result.state == "cancelled":
            self._commit_review_projection = None
            self._commit_result_projection = None
            self._commit_view_phase = "list"
            self._git_panel_widget.return_to_commit_list(
                restore_entry_focus=True,
            )
            self._set_action_status("Commit cancelled before branch update.")
            return
        if result.state == "blocked":
            self._commit_review_projection = None
            self._commit_result_projection = None
            self._commit_view_phase = "form"
            projection = self._current_commit_draft_projection(
                form_error=result.message,
            )
            if projection is not None:
                self._git_panel_widget.render_commit_form(projection)
            self._set_action_status(result.message)
            return
        if result.state == "succeeded":
            self._clear_commit_draft_after_success()
            snapshot = self._session_owner.snapshot(key.binding)
            if snapshot.trusted_repository == key.repository:
                self._git_last_action = _GitLastAction(
                    binding=key.binding,
                    repository=key.repository,
                    changes=snapshot.changes,
                    text=(
                        "Committed "
                        f"{session_note_count(result.committed_note_count)}; "
                        "unrelated changes untouched."
                    ),
                )
                self._sync_git_last_action()
            self._git_panel_widget.return_to_commit_list()
            self._set_action_status(result.message)
            return
        recovery = None
        if result.state == "uncertain":
            recovery = self._session_owner.snapshot(key.binding).commit_recovery
            if recovery is None:
                recovery = CommitRecoveryProjection(result.message, False)
        projection = CommitResultProjection(result, recovery)
        self._commit_result_projection = projection
        self._commit_view_phase = "result"
        self._git_panel_widget.render_commit_result(projection)
        self._set_action_status(result.message)

    @on(LibraryFileNotesGitPanel.CancelCommitRequested)
    def _session_git_cancel_draft(
        self,
        event: LibraryFileNotesGitPanel.CancelCommitRequested,
    ) -> None:
        """Cancel only service-owned pre-child work and preserve the draft."""
        event.stop()
        phase = event.from_phase
        if phase == "form":
            self._commit_view_phase = "list"
            return
        key = self._active_commit_key()
        service = self._session_git_service()
        if phase in {"checking", "review", "confirming"}:
            operation = self._commit_operation
            accepted = (
                key is not None
                and service is not None
                and service.cancel_commit(key.binding)
            )
            if accepted:
                if operation is not None and not operation.settled:
                    self._set_action_status(
                        "Cancelling after Git finishes its current check…"
                    )
                    return
                self._commit_operation_id += 1
                self._commit_operation = None
                self._commit_review_handle = None
                self._commit_review_projection = None
                self._commit_result_projection = None
                self._release_commit_editor_lease()
                self._commit_view_phase = "list"
                if phase == "confirming":
                    self._git_panel_widget.return_to_commit_list(
                        restore_entry_focus=True,
                    )
                self._set_action_status(
                    "Commit cancelled before branch update."
                    if phase == "confirming"
                    else "Commit review cancelled."
                )
                return
            if (
                phase == "confirming"
                and operation is not None
                and operation.child_started
            ):
                review = self._commit_review_projection
                count = 0 if review is None else review.review.included_note_count
                self._commit_view_phase = "executing"
                self._git_panel_widget.render_commit_executing(
                    CommitExecutionProjection(count)
                )
            return
        if phase == "result":
            self._commit_view_phase = "list"

    @on(LibraryFileNotesGitPanel.CheckCommitAgainRequested)
    async def _session_git_check_commit_again(
        self,
        event: LibraryFileNotesGitPanel.CheckCommitAgainRequested,
    ) -> None:
        """Inspect one retained uncertain attempt without starting a commit."""
        event.stop()
        key = self._active_commit_key()
        service = self._session_git_service()
        current_result = self._commit_result_projection
        if (
            key is None
            or service is None
            or current_result is None
            or current_result.outcome.state != "uncertain"
            or current_result.recovery is None
        ):
            return
        self._release_commit_editor_lease()
        lease = self._acquire_editor_read_only(key.binding)
        if lease is None:
            return
        self._commit_editor_lease = lease
        if not await self._settle_commit_editor(lease):
            if self._commit_editor_lease is lease:
                self._commit_editor_lease = None
            self._git_panel_widget.render_commit_result(current_result)
            return
        try:
            service.check_commit_again(key.binding)
            operation = service.retained_commit_operation(key.binding)
            if operation is None or operation.kind != "recovery":
                raise RuntimeError("retained commit recovery is unavailable")
        except (GitMutationAdmissionError, RuntimeError) as error:
            self._release_commit_editor_lease()
            recovery = CommitRecoveryProjection(str(error), False)
            projection = CommitResultProjection(
                current_result.outcome,
                recovery,
            )
            self._commit_result_projection = projection
            self._git_panel_widget.render_commit_result(projection)
            return
        operation_id = self._begin_commit_operation(operation, "checking")
        self._commit_view_phase = "executing"
        self._attach_commit_lease_settlement(
            operation,
            key,
            lease,
            hold_ready_review=False,
        )
        self._git_panel_widget.render_commit_recovery_checking()
        self._set_action_status("Checking the retained commit attempt…")
        self._git_commit_worker = self.run_worker(
            self._observe_commit_outcome(operation, key, operation_id),
            name="file-notes-git-commit-recovery",
            group="file-notes-git-commit",
            exclusive=True,
        )

    @on(LibraryFileNotesGitPanel.StageRequested)
    async def _session_git_stage(
        self,
        event: LibraryFileNotesGitPanel.StageRequested,
    ) -> None:
        event.stop()
        await self._start_git_action("stage", event.group_ids, bulk=event.bulk)

    @on(LibraryFileNotesGitPanel.UnstageRequested)
    async def _session_git_unstage(
        self,
        event: LibraryFileNotesGitPanel.UnstageRequested,
    ) -> None:
        event.stop()
        await self._start_git_action("unstage", event.group_ids, bulk=event.bulk)

    @on(LibraryFileNotesGitPanel.DiffRequested)
    def _session_git_view_diff(
        self,
        event: LibraryFileNotesGitPanel.DiffRequested,
    ) -> None:
        """Load the selected row's read-only diff (TASK-34000.30 N-36).

        One exclusive worker: another View diff supersedes it, and Textual
        cancels it when the workspace unmounts. Git and the escaping run off
        the event loop in the service; the worker only awaits them.
        """
        event.stop()
        binding = self._session_binding
        service = self._session_git_service()
        if (
            binding is None
            or service is None
            or self._navigator_mode != "git"
            # Review M6: a press queued behind an admitted Stage/Unstage (two
            # presses in one frame) would read the index mid-update.
            or self._session_owner.mutation_active(binding)
        ):
            return
        # Review M1: say so at once, beside the button; the label is the
        # row's display copy (controls already visible escapes) on a
        # markup-free line.
        self._git_panel_widget.set_action_status(f"Loading diff for {event.label}…")
        self.run_worker(
            self._show_session_git_diff(
                service,
                binding,
                event,
                self._git_index_serial,
            ),
            name="file-notes-git-diff",
            group="file-notes-git-diff",
            exclusive=True,
        )

    async def _read_session_git_diffs(
        self,
        service: _SessionGitService,
        binding: SessionBinding,
        group_ids: tuple[int, ...],
        sides: tuple[bool, ...],
        failure: str,
    ) -> tuple[SessionGitDiff, ...]:
        """Read each side; a refused or failed read becomes ``failure`` copy.

        Shielded as Stage is: a superseded view drops the result, and the
        service's bounded Git child finishes and is reaped as usual instead
        of being orphaned mid-read.
        """
        from tldw_chatbook.Notes.file_notes_git_diff import SessionGitDiff

        diffs = []
        for staged in sides:
            try:
                diffs.append(
                    await asyncio.shield(
                        service.start_diff(binding, group_ids, staged=staged)
                    )
                )
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001 - admission refusal; the view says so
                diffs.append(SessionGitDiff(staged, "unavailable", message=failure))
        return tuple(diffs)

    async def _show_session_git_diff(
        self,
        service: _SessionGitService,
        binding: SessionBinding,
        request: LibraryFileNotesGitPanel.DiffRequested,
        index_serial: int,
    ) -> None:
        """Open the read diff, or drop it; either way the "Loading" line goes.

        A superseded worker is cancelled inside the read and restores
        nothing: the newer press owns the line now.
        """
        from tldw_chatbook.Widgets.Library.library_file_notes_git_diff_dialog import (
            SessionGitDiffDialog,
        )

        group_id = request.group_id
        diffs = await self._read_session_git_diffs(
            service,
            binding,
            (group_id,),
            request.sides,
            "Git is busy or unavailable. Close, Refresh, then View diff again.",
        )
        if not self._session_git_diff_still_wanted(binding, group_id):
            self._sync_git_last_action()
            return
        current_state = next(
            (row.state for row in self._git_panel_widget.rows if row.group_id == group_id),
            None,
        )
        # Review M2: the row's sides changed, or a Stage/Unstage could have
        # changed the index under a status not yet re-read: never paint it.
        if current_state != request.state or index_serial != self._git_index_serial:
            self._git_panel_widget.set_action_status(
                "Diff changed — press View diff again."
            )
            return
        self._sync_git_last_action()
        self.app.push_screen(SessionGitDiffDialog(request.label, diffs))

    def _session_git_diff_still_wanted(
        self,
        binding: SessionBinding,
        group_id: int,
    ) -> bool:
        """Open a row's diff only where the user still is: same row, same list."""
        panel = self._git_panel_widget
        return (
            self._active
            and self.is_mounted
            and self.screen is self.app.screen
            and binding == self._session_binding
            and self._navigator_mode == "git"
            and panel.commit_phase == "list"
            and panel.push_phase == "list"
            and panel.selected_group_id == group_id
            and all(
                node.display
                for node in panel.ancestors_with_self
                if isinstance(node, Widget)
            )
        )

    def _start_commit_review_diff(
        self,
        binding: SessionBinding,
        projection: CommitPanelReviewProjection,
    ) -> None:
        """Load the staged diff of exactly the reviewed notes (N-36)."""
        service = self._session_git_service()
        group_ids = tuple(note.group_id for note in projection.included_notes)
        if service is None or not group_ids or not self.is_mounted:
            # Review M3: never leave "Loading the staged diff…" behind. (An
            # unmounted panel ignores this; its remount loads again.)
            self._git_panel_widget.render_commit_review_diff(_REVIEW_DIFF_UNAVAILABLE)
            return
        self.run_worker(
            self._load_commit_review_diff(service, binding, group_ids, projection),
            name="file-notes-git-review-diff",
            group="file-notes-git-review-diff",
            exclusive=True,
        )

    async def _load_commit_review_diff(
        self,
        service: _SessionGitService,
        binding: SessionBinding,
        group_ids: tuple[int, ...],
        projection: CommitPanelReviewProjection,
    ) -> None:
        from tldw_chatbook.Widgets.Library.library_file_notes_git_diff_dialog import (
            session_git_diff_text,
        )

        diffs = await self._read_session_git_diffs(
            service,
            binding,
            group_ids,
            (True,),
            _REVIEW_DIFF_UNAVAILABLE,
        )
        if (
            self.is_mounted
            and self._commit_view_phase == "review"
            and self._commit_review_projection is projection
        ):
            self._git_panel_widget.render_commit_review_diff(
                session_git_diff_text(diffs)
            )

    async def _start_git_action(
        self,
        action: Literal["stage", "unstage"],
        group_ids: tuple[int, ...],
        *,
        bulk: bool,
    ) -> None:
        """Flush as required, then synchronously admit one retained action."""
        binding = self._session_binding
        service = self._session_git_service()
        if binding is None or service is None or self._navigator_mode != "git":
            return
        summary_context = self._git_action_summary_context(
            action,
            group_ids,
            bulk=bulk,
        )
        pending_save = (
            self._save_state in {"dirty", "saving"}
            or self._autosave_timer is not None
            or (self._save_task is not None and not self._save_task.done())
            or (self._save_worker is not None and not self._save_worker.is_finished)
        )
        if (action == "stage" or pending_save) and not await self.flush_pending_work():
            gerund = "staging" if action == "stage" else "unstaging"
            if self._save_state == "conflict":
                detail = (
                    f"Save conflict must be resolved before {gerund}. "
                    "Return to the editor."
                )
            elif self._save_state == "error":
                detail = f"Fix the save error before {gerund}. Return to the editor."
            else:
                detail = f"Save the note before {gerund}. Return to the editor."
            self._git_panel_widget.set_current_status(
                f"Status: CURRENT · BLOCKED — {detail}",
                complete=True,
            )
            return
        if (
            not self._git_binding_is_current(binding)
            or self._root_transitioning
            or self._path_transitioning
            or self._save_state in {"dirty", "saving", "conflict", "error"}
        ):
            self._git_panel_widget.set_current_status(
                "Status: CURRENT · BLOCKED — File Notes changed before "
                f"{action.title()}. Return to the editor, finish the save or "
                "transition, then Refresh.",
                complete=True,
            )
            return
        action_key = self._capture_git_action_key(binding)
        if action_key is None:
            self._git_panel_widget.set_current_status(
                "Status: STALE · BLOCKED — Repository or session authority "
                "changed before the action. Return to the navigator, open "
                "Review session changes again, then Refresh.",
                complete=True,
            )
            return
        try:
            task = (
                service.start_stage(binding, group_ids)
                if action == "stage"
                else service.start_unstage(binding, group_ids)
            )
        except GitMutationAdmissionError as error:
            self._git_panel_widget.set_current_status(
                f"Status: CURRENT · BLOCKED — {action.title()} could not "
                f"start: {error}. Finish the active File Notes action, then "
                "Refresh.",
                complete=True,
            )
            return
        self._git_index_serial += 1
        action_key_after_admission = self._capture_git_action_key(binding)
        if action_key_after_admission != action_key:
            action_key = None
        self._git_status_failure = ""
        self._git_action_running = "Staging…" if action == "stage" else "Unstaging…"
        self._clear_git_last_action()
        self._git_status_task = None
        self._git_status_task_binding = None
        self._git_panel_widget.set_mutating(
            True,
            f"{action.title()} in progress…",
        )
        self._update_root_surface()
        self._update_controls()
        self._git_action_worker = self.run_worker(
            self._render_git_action(
                task,
                binding,
                summary_context,
                action_key,
            ),
            name=f"file-notes-git-{action}",
            group="file-notes-git-action",
            exclusive=True,
        )

    async def _render_git_action(
        self,
        task: asyncio.Task[GitActionResult],
        binding: SessionBinding,
        summary_context: _GitActionSummaryContext,
        action_key: _GitLastAction | None,
    ) -> None:
        result: GitActionResult | None = None
        try:
            result = await asyncio.shield(task)
        except asyncio.CancelledError:
            raise
        except Exception as error:
            detail = (
                f"Git action failed: {error}. Inspect the repository "
                "index outside Chatbook, then Refresh."
            )
            if action_key is not None and self._git_action_key_is_current(action_key):
                self._git_last_action = replace(
                    action_key,
                    text=f"Last action: FAILED — {detail}",
                    complete=True,
                )
                if self._git_binding_is_current(binding):
                    self._sync_git_last_action()
            if self._git_binding_is_current(binding):
                self._git_panel_widget.mark_stale(
                    detail,
                    retain_rows=self._git_can_retain_rows(binding),
                    error=True,
                )
        else:
            if action_key is not None:
                summary = self._git_action_summary(
                    result,
                    summary_context,
                    action_key,
                )
                if summary is not None and self._git_action_key_is_current(action_key):
                    self._git_last_action = replace(
                        action_key,
                        text=(
                            f"Last action: {self._git_action_label(result)} — {summary}"
                        ),
                        complete=result.state != "success",
                    )
                    if self._git_binding_is_current(binding):
                        self._sync_git_last_action()
        finally:
            self._git_action_running = ""
            if self._active and self.is_mounted:
                self._render_status_channels()
            binding_changed = (
                binding != self._session_binding
                or binding != self._session_owner.current_binding()
            )
            if not binding_changed:
                if self._session_owner.mutation_active(binding):
                    self._git_refresh_after_mutation = True
                else:
                    self._update_root_surface()
                    self._update_controls()
                    if self._navigator_mode == "git" and self._active:
                        self._git_refresh_after_mutation = False
                        self._start_git_refresh()
                    else:
                        self._git_refresh_after_mutation = True
                        if self._active and self.is_mounted:
                            self._git_panel_widget.mark_stale(
                                "Git action finished while Review session changes "
                                "was hidden. Open it again to Refresh.",
                                retain_rows=self._git_can_retain_rows(binding),
                            )

    def _git_action_summary_context(
        self,
        action: Literal["stage", "unstage"],
        group_ids: tuple[int, ...],
        *,
        bulk: bool,
    ) -> _GitActionSummaryContext:
        """Classify excluded displayed rows without re-deciding eligibility."""
        if not bulk:
            return _GitActionSummaryContext()
        requested = frozenset(group_ids)
        excluded: tuple[SessionGitRow, ...] = tuple(
            row for row in self._git_panel_widget.rows if row.group_id not in requested
        )
        clean = sum(row.state == "clean" for row in excluded)
        if action == "stage":
            already_staged = sum(row.state == "owned" for row in excluded)
            return _GitActionSummaryContext(
                bulk=True,
                already_staged=already_staged,
                clean=clean,
                blocked=len(excluded) - clean - already_staged,
            )
        skipped = sum(row.state == "unstaged" for row in excluded)
        return _GitActionSummaryContext(
            bulk=True,
            skipped=skipped,
            clean=clean,
            blocked=len(excluded) - clean - skipped,
        )

    def _git_action_summary(
        self,
        result: GitActionResult,
        context: _GitActionSummaryContext,
        action_key: _GitLastAction,
    ) -> str | None:
        """Render one current checked result without overstating its proof."""
        if not self._git_action_key_is_current(action_key):
            return None
        affected_group_ids = (
            result.staged_group_ids
            if result.action == "stage"
            else result.unstaged_group_ids
        )
        affected = len(tuple(dict.fromkeys(affected_group_ids)))
        counts: list[str] = []
        if context.bulk and result.action == "stage" and context.already_staged:
            counts.append(f"already staged {context.already_staged}")
        if context.bulk and result.action == "unstage" and context.skipped:
            counts.append(f"skipped {context.skipped}")
        clean = len(result.clean_group_ids) + context.clean
        blocked = len(result.blocked_group_ids) + context.blocked
        if clean:
            counts.append(f"clean {clean}")
        if blocked:
            counts.append(f"blocked {blocked}")
        counts_text = f"Counts: {'; '.join(counts)}." if counts else ""

        message = (result.message or "").strip()
        if message and message[-1] not in ".!?":
            message += "."

        if result.state == "success" and affected:
            note = session_note_count(affected)
            if result.action == "stage":
                core = (
                    f"{note} staged; Chatbook targeted only "
                    "eligible session paths."
                )
            else:
                entry = "entry" if affected == 1 else "entries"
                core = (
                    f"{note} unstaged; Chatbook restored only its "
                    f"owned session {entry}."
                )
            return " ".join(part for part in (core, message, counts_text) if part)

        if result.state == "success":
            past = "staged" if result.action == "stage" else "unstaged"
            return " ".join(
                part
                for part in (
                    f"No session notes {past}.",
                    message,
                    counts_text,
                    "Review current eligibility, then Refresh.",
                )
                if part
            )

        if result.state == "blocked" and not affected and clean and not blocked:
            return " ".join(
                part
                for part in (
                    message,
                    counts_text,
                    "No eligible note changes remain; Refresh status.",
                )
                if part
            )

        fallback = {
            "blocked": f"{result.action.title()} was blocked.",
            "stale": f"{result.action.title()} status became stale.",
            "error": f"{result.action.title()} failed.",
            "uncertain": f"{result.action.title()} outcome is uncertain.",
        }[result.state]
        recovery = {
            "blocked": (
                "Resolve the reported Git state outside Chatbook, then Refresh."
            ),
            "stale": ("Review the changed repository or session state, then Refresh."),
            "error": "Fix the reported Git error outside Chatbook, then Refresh.",
            "uncertain": (
                "Inspect the repository index outside Chatbook, then Refresh."
            ),
        }[result.state]
        return " ".join(
            part for part in (message or fallback, counts_text, recovery) if part
        )

    @staticmethod
    def _git_action_label(result: GitActionResult) -> str:
        """Return the semantic token for one checked action result."""
        affected = (
            result.staged_group_ids
            if result.action == "stage"
            else result.unstaged_group_ids
        )
        if result.state == "success" and affected:
            return "STAGED" if result.action == "stage" else "UNSTAGED"
        if result.state == "success":
            return "NO CHANGE"
        return {
            "blocked": "BLOCKED",
            "stale": "STALE",
            "error": "FAILED",
            "uncertain": "UNCERTAIN",
        }[result.state]

    @on(Button.Pressed, "#file-notes-new")
    async def _new_file(self, event: Button.Pressed) -> None:
        event.stop()
        await self._open_path_task("new", opener_id=event.button.id or "file-notes-new")

    async def _execute_new_file(self) -> bool:
        """Execute New through the incumbent validator and file service."""
        service = self._service
        if service is None:
            return False
        destination = self._validated_path_input("Create")
        if destination is None:
            return False
        return await self._complete_path_action(
            "Create",
            destination,
            service.create_file,
            destination,
        )

    @on(Button.Pressed, "#file-notes-move")
    async def _move_file(self, event: Button.Pressed) -> None:
        event.stop()
        await self._open_path_task(
            "move", opener_id=event.button.id or "file-notes-move"
        )

    async def _execute_move_file(self) -> bool:
        """Execute Move through the incumbent validator and file service."""
        opened = self._opened
        if opened is None:
            return False
        service = self._service
        if service is None:
            return False
        destination = self._validated_path_input("Move")
        if destination is None:
            return False
        return await self._complete_path_action(
            "Move",
            destination,
            service.move_file,
            opened.relative_path,
            destination,
        )

    @on(Button.Pressed, "#file-notes-path-submit")
    async def _submit_named_path_task(self, event: Button.Pressed) -> None:
        event.stop()
        await self._submit_path_task()

    @on(Button.Pressed, "#file-notes-path-cancel")
    def _cancel_named_path_task(self, event: Button.Pressed) -> None:
        event.stop()
        self._close_path_task(restore_focus=True, cancelled=True)

    @on(Button.Pressed, "#file-notes-edit")
    def _show_edit_mode(self, event: Button.Pressed) -> None:
        event.stop()
        self._work_mode = "edit"
        self._sync_work_mode()
        self.call_after_refresh(self._editor_widget.focus)

    @on(Button.Pressed, "#file-notes-navigator-manage")
    def _show_manage_from_navigator(self, event: Button.Pressed) -> None:
        """Open Manage from a navigator that hides the work pane (TASK-38982)."""
        # Hand focus on before this button hides with the navigator view.
        self.screen.set_focus(self.query_one("#file-notes-manage", Button))
        self._show_manage_mode(event)

    @on(Button.Pressed, "#file-notes-manage")
    def _show_manage_mode(self, event: Button.Pressed) -> None:
        event.stop()
        self._work_mode = "manage"
        self._sync_work_mode()
        if self._narrow:
            self._set_narrow_view("editor")

    @on(Button.Pressed, "#file-notes-maintenance-toggle")
    def _toggle_maintenance_actions(self) -> None:
        """Reveal or hide secondary file operations without moving focus."""
        self._maintenance_expanded = not self._maintenance_expanded
        toggle = self.query_one("#file-notes-maintenance-toggle", Button)
        self._sync_editor_action_visibility()
        self._schedule_editor_action_layout()
        self.call_after_refresh(toggle.focus)

    def _set_conflict_resolution(
        self,
        active: bool,
        *,
        focus_opener: bool = False,
    ) -> None:
        """Project the bounded conflict choices without resolving any side."""
        self._conflict_resolution_active = bool(
            active and self._opened is not None and self._save_state == "conflict"
        )
        self._update_controls()
        if not self._active or not self.is_mounted:
            return
        if self._conflict_resolution_active:
            keep = self.query_one("#file-notes-resolution-keep", Button)
            keep.focus()
            self.call_after_refresh(keep.focus)
        elif focus_opener:
            opener = self.query_one("#file-notes-resolve-conflict", Button)
            if opener.display and not opener.disabled:
                self.screen.set_focus(opener)
                self.call_after_refresh(partial(self.screen.set_focus, opener))

    @on(Button.Pressed, "#file-notes-resolve-conflict")
    def _open_conflict_resolution(self, event: Button.Pressed) -> None:
        """Disclose the safe conflict choices and focus their safe default."""
        event.stop()
        self._set_conflict_resolution(True)

    @on(Button.Pressed, "#file-notes-resolution-keep")
    def _keep_editing_conflict(self, event: Button.Pressed) -> None:
        """Close the choices while preserving every conflict side unchanged."""
        event.stop()
        self._set_conflict_resolution(False, focus_opener=True)

    @on(Button.Pressed, "#file-notes-delete")
    async def _delete_file(self, event: Button.Pressed) -> None:
        event.stop()
        opened = self._opened
        if self._service is None or opened is None:
            return
        if self._delete_confirmation_path != opened.relative_path:
            self._set_delete_confirmation(opened.relative_path)
            self._set_action_status("Activate Delete again to confirm.")
            return
        if not await self.flush_pending_work():
            return
        opened = self._opened
        if opened is None:
            return
        with self._hold_path_transition() as transition:
            if transition is None:
                return
            service, generation = transition
            result = await asyncio.to_thread(
                service.delete_file,
                opened.relative_path,
                expected_hash=opened.content_hash,
            )
            if (
                self._path_result_is_stale(service, generation)
                or self._opened is not opened
            ):
                return
            if not result.succeeded:
                self._operation_error("Delete", result)
                return
            deleted_path = opened.relative_path
            self._selected_deleted_path = deleted_path
            # A fresh tombstone is restorable; no refusal is pending for it.
            self._restore_refusal_path = ""
            self._work_mode = "edit"
            self._set_delete_confirmation("")
            self._sync_work_mode()
            self._clear_open_document(keep_restore_path=True)
            self.query_one("#file-notes-path", Input).value = deleted_path
            self._fit_path_surfaces()
            if not await self._rescan_after_action():
                return
            self._set_action_status("Deleted. Restore remains available.")
            self._update_controls()

    @on(Button.Pressed, "#file-notes-restore")
    async def _restore_file(self, event: Button.Pressed) -> None:
        """Restore tombstoned bytes, naming each refusal (task-34383)."""
        event.stop()
        service = self._service
        if service is None:
            return
        relative_path = self._selected_deleted_path
        if not relative_path:
            relative_path = self._validated_path_input("Restore")
            if relative_path is None:
                return
        with self._hold_path_transition() as transition:
            if transition is None:
                return
            service, generation = transition
            result = await asyncio.to_thread(service.restore_file, relative_path)
            if self._path_result_is_stale(service, generation):
                return
            if not result.succeeded:
                if result.status in {"exists", "missing"}:
                    # task-34383: both no-replace refusals name their reason
                    # and offer the exact-export fallback for these bytes.
                    self._restore_refusal_path = relative_path
                    reason = result.message or result.status
                    self._set_action_status(
                        f"Restore refused: {reason}. Export deleted copy can "
                        "write the exact bytes to a new path instead."
                    )
                    self._update_controls()
                    return
                self._operation_error("Restore", result)
                return
            self._restore_refusal_path = ""
            if not await self._rescan_after_action():
                return
            try:
                opened = await asyncio.to_thread(service.open_file, relative_path)
            except Exception as error:
                self._set_action_status(f"Open failed: {error}")
                return
            if self._path_result_is_stale(service, generation):
                return
            self._apply_opened_document(opened, announce_editable=True)
            self._update_controls()

    @on(Button.Pressed, "#file-notes-export-deleted")
    async def _export_deleted_copy(self, event: Button.Pressed) -> None:
        """Exact-export refused-restore bytes to a new absent path."""
        event.stop()
        service = self._service
        deleted_path = self._restore_refusal_path
        if service is None or not deleted_path:
            return
        destination = self._validated_path_input("Export deleted copy")
        if destination is None:
            return
        with self._hold_path_transition() as transition:
            if transition is None:
                return
            service, generation = transition
            result = await asyncio.to_thread(
                service.export_revision_file,
                deleted_path,
                destination,
                kind="delete",
                session_key=None,
            )
            if self._path_result_is_stale(service, generation):
                return
            if not result.succeeded:
                self._action_refusal("Export deleted copy", result)
                return
            self._restore_refusal_path = ""
            if not await self._rescan_after_action():
                return
            receipt = f"Exported the deleted bytes exactly to {destination}."
            if result.replica_warning:
                receipt = f"{receipt} {result.replica_warning}"
            self._set_action_status(receipt)
            self._update_controls()

    def _action_refusal(self, action: str, result: OperationResult) -> None:
        """Report a non-editor action refusal without touching save state.

        Recovery actions (history, deleted-copy export) never touch the open
        document, so a refusal is an action-line fact -- never an editor
        conflict the way ``_operation_error`` paints disk-changing failures.
        """
        self._set_action_status(
            f"{action} failed: {result.message or result.status}"
        )

    @on(Button.Pressed, "#file-notes-protect")
    async def _toggle_protect(self, event: Button.Pressed) -> None:
        event.stop()
        opened = self._opened
        service = self._service
        generation = self._root_generation
        if service is None or opened is None:
            return
        target = not opened.protected
        operation = service.protect_path if target else service.unprotect_path
        result = await asyncio.to_thread(operation, opened.relative_path)
        if self._path_result_is_stale(service, generation):
            return
        current = self._opened
        if current is None or current.relative_path != opened.relative_path:
            return
        if not result.succeeded:
            self._operation_error("Protect" if target else "Unprotect", result)
            return
        self._opened = replace(current, protected=target)
        self._set_action_status("Protected." if target else "Unprotected.")
        self._update_controls()

    @on(Button.Pressed, "#file-notes-history")
    async def _show_history(self, event: Button.Pressed) -> None:
        """Open the bounded revision-history dialog for a protected file."""
        event.stop()
        opened = self._opened
        service = self._service
        generation = self._root_generation
        if service is None or opened is None or not opened.protected:
            return
        history = await asyncio.to_thread(
            service.list_revision_history,
            opened.relative_path,
        )
        # PR #3016 review finding 13: the dialog belongs to the exact file
        # and root whose listing it awaited -- not whatever is open now.
        if (
            self._path_result_is_stale(service, generation)
            or self._opened is not opened
        ):
            return
        if not history.entries:
            detail = history.replica_warning or "no revisions are stored yet"
            self._set_action_status(
                f"History unavailable for {opened.relative_path}: {detail}."
            )
            return
        self.app.push_screen(
            FileNotesHistoryDialog(
                opened.relative_path,
                history.entries,
                self._history_destination_suggestion(opened.relative_path),
                service,
                generation,
            ),
            self._history_action_requested,
        )

    @staticmethod
    def _history_destination_suggestion(relative_path: str) -> str:
        """Return one absent-path suggestion derived from the note's name."""
        path = PurePosixPath(relative_path)
        return str(path.with_name(f"{path.stem}-recovered{path.suffix}"))

    def _history_action_requested(
        self,
        request: _HistoryActionRequest | None,
    ) -> None:
        """Receive the History dialog's chosen action after it dismisses."""
        if request is None or not self._active or self._shutdown:
            return
        self.run_worker(
            self._execute_history_action(request),
            name="file-notes-history-action",
            group="file-notes-history-action",
            exclusive=True,
        )

    async def _execute_history_action(
        self,
        request: _HistoryActionRequest,
    ) -> None:
        """Run one History dialog action under the workspace's file guards."""
        if (
            self._service is not request.service
            or self._root_generation != request.root_generation
        ):
            # PR #3016 review finding 13: the root that supplied the listed
            # revision is gone; acting now would target another root's
            # same-named revision.
            self._set_action_status(
                "History action stopped: the File Notes root changed. "
                "Reopen History for the current root."
            )
            return
        with self._hold_path_transition() as transition:
            if transition is None:
                return
            service, generation = transition
            if request.action == "verify":
                result = await asyncio.to_thread(
                    service.verify_revision,
                    request.relative_path,
                    kind=request.kind,
                    session_key=request.session_key,
                    revision_id=request.revision_id,
                )
                if self._path_result_is_stale(service, generation):
                    return
                if result.succeeded:
                    self._set_action_status(
                        "Revision verified: stored bytes match the recorded hash."
                    )
                else:
                    self._action_refusal("History verify", result)
                return
            operation = (
                service.export_revision_file
                if request.action == "export"
                else service.restore_revision
            )
            result = await asyncio.to_thread(
                operation,
                request.relative_path,
                request.destination_path,
                kind=request.kind,
                session_key=request.session_key,
                revision_id=request.revision_id,
            )
            if self._path_result_is_stale(service, generation):
                return
            action = (
                "History export" if request.action == "export" else "History restore"
            )
            if not result.succeeded:
                self._action_refusal(action, result)
                return
            if not await self._rescan_after_action():
                return
            receipt = (
                f"{action} succeeded: {request.destination_path} now holds the "
                "exact revision bytes."
            )
            if result.replica_warning:
                receipt = f"{receipt} {result.replica_warning}"
            self._set_action_status(receipt)
            self._update_controls()

    @on(Button.Pressed, "#file-notes-reload")
    async def _reload_file(self, event: Button.Pressed) -> None:
        event.stop()
        opened = self._opened
        service = self._service
        if service is None or opened is None:
            return
        if self._save_state in {"conflict", "error"}:
            binding = self._session_binding
            session_key = self._session_key
            state = self._save_state
            if (
                binding is None
                or binding != self._session_owner.current_binding()
                or state not in {"conflict", "error"}
            ):
                self._set_action_status(
                    "Reload stopped: the active File Notes root changed. "
                    "Draft preserved; review the current file before trying again."
                )
                return
            confirmation: _ReloadConfirmation | None = None
            with self._hold_path_transition() as transition:
                if transition is None:
                    return
                service, generation = transition
                try:
                    disk_snapshot = await asyncio.to_thread(
                        service.open_file,
                        opened.relative_path,
                    )
                except FileNotFoundError:
                    self._set_action_status(
                        f"Reload stopped: {opened.relative_path} is no longer "
                        "available on disk. Draft preserved; restore the file or "
                        "save the draft as a copy."
                    )
                    return
                except (OSError, ValueError) as error:
                    self._set_action_status(
                        f"Reload stopped: {opened.relative_path} could not be read "
                        f"from disk ({error}). Draft preserved; check the folder "
                        "and try again."
                    )
                    return
                confirmation = _ReloadConfirmation(
                    service=service,
                    binding=binding,
                    root_generation=generation,
                    session_key=session_key,
                    opened=opened,
                    save_state=state,
                    disk_content_hash=disk_snapshot.content_hash,
                    opener_id=event.button.id or "file-notes-reload",
                )
                if not self._reload_confirmation_is_current(confirmation):
                    self._set_action_status(
                        "Reload stopped: the active root, file, or editing session "
                        "changed. Draft preserved; review the current file before "
                        "trying again."
                    )
                    return
            self._set_reload_confirmation(confirmation)
            return
        if self._save_state == "dirty" and not await self.flush_pending_work():
            return
        opened = self._opened
        if opened is None:
            return
        with self._hold_path_transition() as transition:
            if transition is None:
                return
            service, generation = transition
            try:
                reloaded = await asyncio.to_thread(
                    service.open_file,
                    opened.relative_path,
                )
            except Exception as error:
                self._set_save_state("error", f"reload failed: {error}")
                return
            if (
                self._path_result_is_stale(service, generation)
                or self._opened is not opened
            ):
                return
            self._apply_opened_document(reloaded)

    def _conflict_compare_request_is_current(
        self,
        request: _ConflictCompareRequest,
    ) -> bool:
        """Validate the exact editor identity before publishing comparison."""
        if (
            not self._active
            or not self.is_mounted
            or self._service is not request.service
            or self._root_generation != request.root_generation
            or self._session_binding != request.binding
            or self._session_owner.current_binding() != request.binding
            or self._opened is not request.opened
            or self._current_path != request.opened.relative_path
            or self._session_key != request.session_key
            or self._save_state != "conflict"
        ):
            return False
        return self.query_one("#file-notes-editor", TextArea).text == request.draft

    @staticmethod
    def _build_conflict_comparison(
        opened: OpenedFileNote,
        draft: str,
        disk: OpenedFileNote | None,
        disk_error: str = "",
    ) -> ConflictComparison:
        """Build the immutable comparison away from the UI loop.

        Args:
            opened: Exact editor baseline retained by the current session.
            draft: Exact current editor body.
            disk: Latest readable disk snapshot, when present.
            disk_error: Bounded read failure detail when disk is unreadable.

        Returns:
            A bounded display payload for the comparison modal.
        """
        disk_side = (
            ConflictSide.from_text("Disk", disk.body)
            if disk is not None
            else (
                ConflictSide.unreadable(disk_error)
                if disk_error
                else ConflictSide.absent()
            )
        )
        return build_conflict_comparison(
            ConflictSide.from_text("Base", opened.body),
            ConflictSide.from_text("Draft", draft),
            disk_side,
        )

    @on(Button.Pressed, "#file-notes-compare")
    async def _compare_conflict(self, event: Button.Pressed) -> None:
        """Capture and show Base, Draft, and latest Disk without resolving."""
        event.stop()
        opened = self._opened
        service = self._service
        binding = self._session_binding
        if (
            opened is None
            or service is None
            or binding is None
            or self._save_state != "conflict"
        ):
            return
        request = _ConflictCompareRequest(
            service=service,
            binding=binding,
            root_generation=self._root_generation,
            session_key=self._session_key,
            opened=opened,
            draft=self.query_one("#file-notes-editor", TextArea).text,
        )
        disk: OpenedFileNote | None = None
        disk_error = ""
        try:
            disk = await asyncio.to_thread(
                service.open_file,
                opened.relative_path,
            )
        except FileNotFoundError:
            pass
        except (OSError, ValueError) as error:
            disk_error = str(error)
        if not self._conflict_compare_request_is_current(request):
            self._set_action_status(
                "Compare stopped: the active root, file, draft, or editing "
                "session changed. Draft preserved; open Compare again."
            )
            return
        comparison = await asyncio.to_thread(
            self._build_conflict_comparison,
            opened,
            request.draft,
            disk,
            disk_error,
        )
        if not self._conflict_compare_request_is_current(request):
            self._set_action_status(
                "Compare stopped: the active root, file, draft, or editing "
                "session changed. Draft preserved; open Compare again."
            )
            return
        await self.app.push_screen(
            FileNotesConflictCompareDialog(
                opened.relative_path,
                comparison,
            )
        )

    @on(Button.Pressed, "#file-notes-reload-cancel")
    def _cancel_reload(self, event: Button.Pressed) -> None:
        """Preserve the draft and return focus to the destructive opener."""
        event.stop()
        self.cancel_reload_confirmation()

    @on(Button.Pressed, "#file-notes-resolution-discard")
    async def _discard_conflict_draft(self, event: Button.Pressed) -> None:
        """Route the destructive choice through the existing confirmation."""
        await self._reload_file(event)

    @on(Button.Pressed, "#file-notes-reload-confirm")
    async def _confirm_reload(self, event: Button.Pressed) -> None:
        """Revalidate every identity before intentionally loading disk bytes."""
        event.stop()
        confirmation = self._reload_confirmation
        if confirmation is None:
            return
        if not self._reload_confirmation_is_current(confirmation):
            self._dismiss_reload_confirmation(focus_opener=True)
            self._set_action_status(
                "Reload stopped: the active root, file, or editing session changed. "
                "Draft preserved; review the current file before trying again."
            )
            return
        with self._hold_path_transition() as transition:
            if transition is None:
                self._set_action_status(
                    "Reload is temporarily unavailable. Draft preserved; cancel or "
                    "try again after the active file operation finishes."
                )
                return
            service, generation = transition
            if (
                service is not confirmation.service
                or generation != confirmation.root_generation
            ):
                self._dismiss_reload_confirmation(focus_opener=True)
                self._set_action_status(
                    "Reload stopped: the active File Notes root changed. Draft "
                    "preserved; review the current file before trying again."
                )
                return
            try:
                reloaded = await asyncio.to_thread(
                    service.open_file,
                    confirmation.opened.relative_path,
                )
            except FileNotFoundError:
                if self._reload_confirmation is confirmation:
                    self._dismiss_reload_confirmation(focus_opener=True)
                    self._set_action_status(
                        f"Reload stopped: {confirmation.opened.relative_path} is no "
                        "longer available on disk. Draft preserved; restore the file "
                        "or save the draft as a copy."
                    )
                return
            except (OSError, ValueError) as error:
                if self._reload_confirmation is confirmation:
                    self._dismiss_reload_confirmation(focus_opener=True)
                    self._set_action_status(
                        f"Reload stopped: {confirmation.opened.relative_path} could "
                        f"not be read from disk ({error}). Draft preserved; check "
                        "the folder and try again."
                    )
                return
            if self._reload_confirmation is not confirmation:
                return
            if self._path_result_is_stale(
                service, generation
            ) or not self._reload_confirmation_is_current(confirmation):
                self._dismiss_reload_confirmation(focus_opener=True)
                self._set_action_status(
                    "Reload stopped: the active root, file, or editing session "
                    "changed. Draft preserved; review the current file before "
                    "trying again."
                )
                return
            if reloaded.content_hash != confirmation.disk_content_hash:
                self._dismiss_reload_confirmation(focus_opener=True)
                self._set_action_status(
                    f"Reload stopped: {confirmation.opened.relative_path} changed "
                    "again on disk. Draft preserved; activate Discard draft and "
                    "reload again to review the latest disk version."
                )
                return
            self._dismiss_reload_confirmation(focus_opener=False)
            self._apply_opened_document(reloaded)

    async def _save_editor_copy(self, action: str) -> bool:
        """Run the shared exact, validated, no-clobber editor-copy path."""
        opened = self._opened
        service = self._service
        if service is None or opened is None:
            return False
        destination = self._validated_path_input(action)
        if destination is None:
            return False
        if opened.is_excerpt:
            await self._complete_path_action(
                action,
                destination,
                service.export_exact_file,
                opened,
                destination,
            )
        else:
            body = self.query_one("#file-notes-editor", TextArea).text
            await self._complete_path_action(
                action,
                destination,
                service.save_copy,
                opened,
                body,
                destination,
            )
        return (
            self._opened is not None
            and self._current_path == destination
            and self._save_state == "saved"
        )

    @on(Button.Pressed, "#file-notes-save-copy")
    async def _save_copy(self, event: Button.Pressed) -> None:
        event.stop()
        await self._open_path_task(
            "save_copy", opener_id=event.button.id or "file-notes-save-copy"
        )

    @on(Button.Pressed, "#file-notes-recovery-save-copy")
    async def _save_recovery_copy(self, event: Button.Pressed) -> None:
        event.stop()
        await self._open_path_task(
            "save_copy",
            opener_id=event.button.id or "file-notes-recovery-save-copy",
        )

    @on(Button.Pressed, "#file-notes-recovery-reload")
    async def _reload_from_recovery(self, event: Button.Pressed) -> None:
        await self._reload_file(event)

    @on(Button.Pressed, "#file-notes-recovery-retry")
    def _retry_failed_save(self, event: Button.Pressed) -> None:
        """Re-run a failed save from the unchanged editor text (TASK-38983)."""
        event.stop()
        if self._save_state != "error" or self._opened is None:
            return
        # The button hides as the state leaves "error"; move focus first
        # (synchronously, so the hide's focus fallback sees it).
        self.screen.set_focus(self._editor_widget)
        self._set_save_state("dirty")
        self._start_autosave()

    @on(Button.Pressed, "#file-notes-resolution-save-new")
    async def _save_conflict_draft_as_new_note(
        self,
        event: Button.Pressed,
    ) -> None:
        """Open recovery Save Copy through the same named no-clobber path."""
        event.stop()
        await self._open_path_task(
            "save_copy",
            opener_id=event.button.id or "file-notes-resolution-save-new",
        )

    @on(Button.Pressed, "#file-notes-refresh")
    async def _refresh_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        await self.refresh_files()
        if self._poll_timer is not None:
            self._poll_timer.resume()
