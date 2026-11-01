"""Application-owned, cutover-gated runtime for lasting Database Notes sync."""

from __future__ import annotations

import asyncio
import hashlib
import sqlite3
import time
import weakref
from collections import Counter, OrderedDict
from collections.abc import Awaitable, Callable, Iterable, Mapping
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Protocol, cast
from uuid import uuid4

from loguru import logger

from tldw_chatbook.Backup_Recovery.runtime_producer_lifetime import (
    ProducerLifetime,
    producer_call,
)

from tldw_chatbook.Notes.note_import_discovery import (
    ImportSelectionError,
    discover_import_sources,
)
from tldw_chatbook.Notes.note_import_plan_models import ImportBounds, ImportSource
from tldw_chatbook.Notes.notes_device_state_store import (
    NotesDeviceStateStore,
    NotesSyncBindingRecord,
    NotesSyncOperationRecord,
    NotesSyncResolutionHistoryRecord,
    NotesSyncRootRecord,
    NotesSyncStoreSetting,
)
from tldw_chatbook.Notes.notes_scope_service import NotesScopeService, ScopeType
from tldw_chatbook.Notes.notes_sync_conflicts import (
    ConflictApplyResult,
    ConflictComparison,
    ConflictHistoryRow,
    ConflictReceipt,
    ConflictSelection,
    NotesSyncConflictChoice,
    build_conflict_comparison,
    conflict_copies_folder_id,
    conflict_copy_note_id,
    conflict_resolution_operation_id,
    conflict_root_folder_id,
    eligible_conflict_reason,
)
from tldw_chatbook.Notes.notes_sync_authority import (
    NotesScopeSyncAuthority,
    NotesSyncAuthorityError,
    NotesSyncNoteSnapshot,
)
from tldw_chatbook.Notes.notes_sync_coordinator import (
    NotesSyncRootCoordinator,
    RootAdmissionState,
)
from tldw_chatbook.Notes.notes_sync_models import (
    NOTES_SYNC_MANUAL_APPLY_ACTION_KINDS,
    NotesSyncAction,
    NotesSyncActionKind,
    NotesSyncBindingState,
    NotesSyncDirection,
    NotesSyncOperationState,
    NotesSyncRootState,
    normalize_notes_sync_relative_path,
    validate_notes_sync_opaque_id,
)
from tldw_chatbook.Notes.notes_sync_executor import (
    CONFLICT_RECOVERY_RETENTION_NS,
    MAX_SYNC_KEYWORD_LENGTH,
    MAX_SYNC_TITLE_LENGTH,
    NOTES_SYNC_SETTLEABLE_ATTENTION_KINDS,
    NotesSyncDirectionOverride,
    NotesSyncExecutionRequest,
    NotesSyncExecutionResult,
    NotesSyncExecutor,
    NotesSyncKeepBothAuthority,
    NotesSyncUndoProjection,
    run_worker_coroutine,
)
from tldw_chatbook.Notes.notes_sync_filesystem import (
    NotesSyncFileSnapshot,
    FILE_GATE_REASON_CODES,
    NotesSyncFilesystemError,
    PosixNotesSyncFilesystem,
    proven_profile,
    represented_digest,
)
from tldw_chatbook.Notes.notes_sync_legacy import (
    persist_legacy_notes_sync_migration,
    plan_legacy_notes_sync_migration,
    snapshot_legacy_notes_sync,
)
from tldw_chatbook.Notes.notes_sync_reconciler import (
    BindingObservation,
    ReconciliationAttention,
    ReconciliationAttentionKind,
    ReconciliationInput,
    ReconciliationItemSkip,
    ReconciliationPlan,
    _observation_token,
    assert_review_current,
    plan_reconciliation,
)
from tldw_chatbook.Notes.notes_sync_watcher import PollingNotesSyncWatcher

if TYPE_CHECKING:  # ADR-097: annotation-only, never on the boot path.
    from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
    from tldw_chatbook.Notes.note_import_planner import PriorImportObservation


CUTOVER_MARKER = "notes-sync-cutover-v1"
_AUTOMATIC_ACTIONS = NOTES_SYNC_MANUAL_APPLY_ACTION_KINDS
_EXECUTABLE_ACTIONS = NOTES_SYNC_MANUAL_APPLY_ACTION_KINDS
_SYNC_FILE_EXTENSIONS = frozenset({".md", ".markdown", ".txt"})
_DISCOVERY_FILE_GATES = {
    "max_file_bytes_exceeded": "max_file_bytes_exceeded",
    "nested_symlink": "link_or_reparse",
    "nested_not_regular": "non_regular",
}


def _display_path_suffix(display_path: str) -> str:
    """Return the ``Path``-style final suffix without building a ``Path``.

    Matches ``Path(display_path).suffix`` for POSIX display paths: the final
    component's last dot segment, unless the name is hidden (``.md``), ends
    in a dot, or carries no dot.
    """
    name = display_path.rstrip("/").rsplit("/", 1)[-1]
    dot = name.rfind(".")
    if 0 < dot < len(name) - 1:
        return name[dot:]
    return ""
_OBSERVATION_BUNDLE_LIMIT = 8
_DISPLAY_LABEL_MAX_CHARS = 160
_DESTINATION_LABEL_MAX_CHARS = 1024
_DURABLE_BLOCKED_STATUS = MappingProxyType(
    {
        "activation_recovery_required": ("needs_attention", "review_settings"),
        "failed": ("failed", "review_changes"),
        "needs_attention": ("needs_attention", "review_changes"),
        "partial": ("partial", "review_changes"),
        "unsupported": ("unsupported", "review_settings"),
    }
)

#: Refusals of a released pass that are not failures (TASK-32633 fix round 3):
#: the producer fence closed by maintenance, or root admission closed by a
#: Pause or an un-admitted cutover, between the release and the pass. The hold
#: is put back; everything else is a failed pass.
_RELEASED_PASS_REFUSALS = frozenset(
    {
        "runtime_producer_paused",
        "root_admission_closed",
        "notes_sync_cutover_not_admitted",
    }
)

#: TASK-34000.51: how many times one locked automatic pass re-plans after an
#: ``update_file`` was fenced only because its note moved on (the entry is
#: settled at the baseline its authorities prove, nothing is written from the
#: stale source, and the fresh plan writes the newer note). Past this the pass
#: returns with the root UNBLOCKED and its dirty mark set, so the hint loop or
#: the next hint carries the rest: a user who types faster than the folder
#: writes is never held, and no single pass holds the root's lock for longer
#: than this many writes.
_SOURCE_MOVED_REPLANS = 2

#: TASK-34000.2: root statuses under which a folder is NOT syncing until the
#: user acts -- an open entry, a conflict or deletion to review, a failed or
#: partial pass. The tree, the Notes list and the editor say "Needs
#: attention" for these, and that outranks any healthy wording.
NOTES_SYNC_ATTENTION_STATUSES = frozenset({"failed", "needs_attention", "partial"})

_RUNTIME_STATUSES = frozenset(
    {
        "active",
        "awaiting_cutover",
        "changes_available",
        "failed",
        "needs_attention",
        "not_configured",
        "offline",
        "partial",
        "passive",
        "paused",
        "starting",
        "stopped",
        "stopping",
        "unsupported",
        "up_to_date",
    }
)
_NEXT_ACTIONS = frozenset(
    {
        "apply_reviewed",
        "finish_upgrade",
        "none",
        "open_active_process",
        "reconnect_folder",
        "close_other_process_and_restart",
        "resolve_cleanup",
        "resume_sync",
        "review_changes",
        "review_settings",
        "review_migration",
        "sync_now",
        "wait",
    }
)


def _validate_projection(status: str, next_action: str) -> None:
    if status not in _RUNTIME_STATUSES:
        raise ValueError("unknown runtime status")
    if next_action not in _NEXT_ACTIONS:
        raise ValueError("unknown runtime next action")


def _log_bounded_failure(stage: str, error: BaseException) -> None:
    """Record one path-free diagnostic for a failure this module swallows.

    Only a literal stage name and the exception's CLASS name are written. This
    package deliberately keeps note titles, sync-root paths and driver message
    text out of the log, and `str(exc)` on an `OSError`/`sqlite3.Error` carries
    a filesystem path routinely -- so the class name is the widest bounded fact
    available. Without it a start failure reaches the user as the single word
    "failed" with nothing recorded anywhere, which is zero bits of support.

    Both values are interpolated INTO the message: loguru keyword arguments
    that do not appear as `{placeholders}` land in `record["extra"]`, and this
    app's sink forwards `record["message"]` to stdlib logging, so an extras-only
    field is discarded before it reaches any handler.

    Args:
        stage: Literal call-site name, e.g. `"store initialization"`.
        error: The swallowed exception; only its type name is used.
    """
    logger.warning(
        "notes sync: {stage} failed ({error})",
        stage=stage,
        error=type(error).__name__,
    )


def identity_digest_index(
    discovered: Mapping[str, NotesSyncFileSnapshot],
) -> dict[str, list[NotesSyncFileSnapshot]]:
    """Group discovered files by their stable identity digest.

    The rename fallback in :meth:`_ProductionRuntimeAdapter.observe_root`
    used to re-hash every discovered file once per path-missed binding --
    O(missed bindings x files) SHA-256 computations per pass, on the event
    loop. The index is built once per pass instead: each file's digest is
    computed exactly once. A digest mapping to two or more files (e.g.
    hardlinks) keeps every entry, so the caller can refuse ambiguous
    identities exactly as the previous linear scan did.

    Args:
        discovered: Discovered file snapshots keyed by relative path.

    Returns:
        A mapping of each ``stable_identity_digest`` value to every
        discovered snapshot carrying it, in discovery order.
    """
    index: dict[str, list[NotesSyncFileSnapshot]] = {}
    for item in discovered.values():
        index.setdefault(
            NotesSyncExecutor.stable_identity_digest(item), []
        ).append(item)
    return index


class NotesSyncRootRefused(RuntimeError):
    """A named lasting-root refusal that carries its own machine-readable cause.

    TASK-32243: the refusal a Check reaches (``root_lease_unavailable``,
    ``root_discovery_incomplete``) says only which gate closed. ``reason_code``
    names *why* -- the coordinator's admission reason, or the dominant per-file
    refusal -- so the UI can answer with a next action instead of "try again".
    Both fields are bounded machine codes: no path, note or user content.
    """

    def __init__(
        self, code: str, *, reason_code: str | None = None, detail: str = ""
    ) -> None:
        self.reason_code = reason_code or code
        self.detail = detail
        super().__init__(code)


#: TASK-32451: the row titles for a root whose folder name cannot be shown.
#: Each names what is actually the case for that root (fix round 1: a root
#: WITH a folder id is never "setting up").
MIGRATED_ROOT_DISPLAY_NAME = "Migrated notes — review to finish setup"
SETTING_UP_ROOT_DISPLAY_NAME = "Sync folder (setting up)"
MISSING_ROOT_DISPLAY_NAME = "Sync folder (missing from Notes)"
UNREADABLE_ROOT_DISPLAY_NAME = "Sync folder (name unavailable)"
_ROOT_LABEL_MAX_CHARS = 160


def _is_bounded_root_label(label: str) -> bool:
    """The bounds ``NotesSyncRootSetup`` enforces on a typed display name."""

    return (
        bool(label.strip())
        and len(label) <= _ROOT_LABEL_MAX_CHARS
        and "\n" not in label
        and "/" not in label
        and "\\" not in label
    )


def _bounded_root_label(name: object) -> str:
    """Shape a folder name into a row title, or ``""`` when nothing is left.

    A folder name is already a validated path segment (no ``/`` or ``\\``),
    but it may be longer than a typed label or carry a newline from an
    older row; the projection truncates and flattens rather than refusing
    to publish a status over a name.
    """

    if type(name) is not str:
        return ""
    label = " ".join(name.replace("/", " ").replace("\\", " ").split())
    return label[:_ROOT_LABEL_MAX_CHARS].rstrip()


def _fallback_root_display_name(
    root: NotesSyncRootRecord, *, read_failed: bool
) -> str:
    """The honest title for a root with no folder name to show.

    No folder id: a migrated legacy candidate has no user-typed name until
    it is activated (activation names its folder), so the row says what it
    is and what finishes it; any other folder-less root is mid-setup. A
    folder id without a name is never "setting up": the folder row is gone
    from Notes (or its name is blank) -- ``MISSING_ROOT_DISPLAY_NAME`` -- or
    the read itself failed (``read_failed``; also an adapter with no name
    route) -- ``UNREADABLE_ROOT_DISPLAY_NAME``.
    """

    if root.logical_folder_id is None:
        if (
            root.state is NotesSyncRootState.PAUSED
            and root.last_status_code == "migration_review_required"
        ):
            return MIGRATED_ROOT_DISPLAY_NAME
        return SETTING_UP_ROOT_DISPLAY_NAME
    if read_failed:
        return UNREADABLE_ROOT_DISPLAY_NAME
    return MISSING_ROOT_DISPLAY_NAME


@dataclass(frozen=True, slots=True)
class NotesSyncRootRuntimeSnapshot:
    """Path-free status projection for one lasting-sync root.

    ``published_at`` is the wall clock (``time.time()``) at which the runtime
    published this status -- TASK-32633 (N-03): the healthy row says when it
    was last confirmed instead of an unqualified "Up to date", and that time
    has to come from the publication, never from the paint. ``None`` only for
    a snapshot built by hand.

    ``watching`` (TASK-34000.50) is whether a watcher is running for this
    root's lease RIGHT NOW: read live by :meth:`NotesSyncRuntimeOwner.snapshot`
    and stamped onto every listener notification, never frozen into the
    stored publication (startup publishes each root's ``up_to_date`` before
    it starts the watcher, and a backup fence stops the watcher without
    publishing anything). A healthy status with ``watching`` False is a row
    nothing is carrying changes for; the projection says so.

    ``display_name`` (TASK-32451) is the root's managed folder's name -- the
    label the user typed at setup, the same one the Notes tree shows -- or
    one of the owner's honest fallbacks for a root that has no folder yet.
    A bounded non-path label, never a path: ``""`` only for a snapshot
    built by hand.
    """

    root_id: str
    status: str
    next_action: str
    action_id: str | None = None
    published_at: float | None = None
    watching: bool = True
    display_name: str = ""

    def __post_init__(self) -> None:
        validate_notes_sync_opaque_id(self.root_id, field_name="root_id")
        _validate_projection(self.status, self.next_action)
        if self.action_id is not None:
            validate_notes_sync_opaque_id(self.action_id, field_name="action_id")
        if self.published_at is not None and type(self.published_at) is not float:
            raise TypeError("published_at must be a float or None")
        if type(self.watching) is not bool:
            raise TypeError("watching must be a bool")
        if type(self.display_name) is not str:
            raise TypeError("display_name must be a str")
        if self.display_name and not _is_bounded_root_label(self.display_name):
            raise ValueError("display_name must be a bounded non-path label")


@dataclass(frozen=True, slots=True)
class NotesSyncRuntimeSnapshot:
    """Path-free application runtime projection."""

    status: str
    next_action: str
    roots: tuple[NotesSyncRootRuntimeSnapshot, ...] = ()
    import_review_required: bool = False

    def __post_init__(self) -> None:
        _validate_projection(self.status, self.next_action)
        if type(self.import_review_required) is not bool:
            raise TypeError("import_review_required must be a bool")
        if type(self.roots) is not tuple or any(
            type(root) is not NotesSyncRootRuntimeSnapshot for root in self.roots
        ):
            raise TypeError("roots must be runtime root snapshots")


@dataclass(frozen=True, slots=True)
class NotesSyncControlResult:
    """Bounded outcome for a root lifecycle control."""

    accepted: bool
    status: str
    next_action: str
    applied_count: int = 0

    def __post_init__(self) -> None:
        if type(self.accepted) is not bool:
            raise TypeError("accepted must be a boolean")
        _validate_projection(self.status, self.next_action)
        if type(self.applied_count) is not int or not 0 <= self.applied_count <= 1_000:
            raise ValueError("applied_count must be a bounded non-negative integer")


@dataclass(frozen=True, slots=True, repr=False)
class RuntimeConflictReceipt:
    """Fresh, bounded display projection for one active receipt."""

    operation_id: str
    item_label: str
    choice: NotesSyncConflictChoice
    state: str
    undo_available: bool
    undo_reason: str | None = None

    def __post_init__(self) -> None:
        ConflictReceipt(
            self.operation_id,
            self.choice,
            self.state,
            self.undo_available,
            self.undo_reason,
        )
        _validate_item_label(self.item_label)

    def __repr__(self) -> str:
        return "RuntimeConflictReceipt(<private>)"


@dataclass(frozen=True, slots=True, repr=False)
class RuntimeConflictLabel:
    """Bounded identity label for one currently eligible conflict."""

    binding_id: str
    note_title: str
    relative_path: str

    def __post_init__(self) -> None:
        validate_notes_sync_opaque_id(self.binding_id, field_name="binding_id")
        if (
            type(self.note_title) is not str
            or not self.note_title
            or len(self.note_title) > _DISPLAY_LABEL_MAX_CHARS
            or "\n" in self.note_title
            or "\r" in self.note_title
        ):
            raise ValueError("note_title must be bounded single-line text")
        object.__setattr__(
            self,
            "relative_path",
            normalize_notes_sync_relative_path(self.relative_path),
        )

    def __repr__(self) -> str:
        return "RuntimeConflictLabel(<private>)"


@dataclass(frozen=True, slots=True, repr=False)
class RuntimeBindingLabel:
    """Bounded identity label for one reviewed binding: its path and folder.

    task-32535: the review used to render one generic line per planned
    effect ("Create a Library note") because a plan carries only opaque ids.
    This is the path-bearing seam the review rows are named from.
    """

    binding_id: str
    relative_path: str
    note_title: str
    destination_folder: str

    def __post_init__(self) -> None:
        validate_notes_sync_opaque_id(self.binding_id, field_name="binding_id")
        for name, limit in (
            ("note_title", _DISPLAY_LABEL_MAX_CHARS),
            ("destination_folder", _DESTINATION_LABEL_MAX_CHARS),
        ):
            value = getattr(self, name)
            if (
                type(value) is not str
                or not value
                or len(value) > limit
                or "\n" in value
                or "\r" in value
            ):
                raise ValueError(f"{name} must be bounded single-line text")
        object.__setattr__(
            self,
            "relative_path",
            normalize_notes_sync_relative_path(self.relative_path),
        )

    def __repr__(self) -> str:
        return "RuntimeBindingLabel(<private>)"


def _destination_folder(root_name: str) -> str:
    """Return the Library folder this file's note will actually land in.

    task-32535: the root folder, whatever the file's own folder chain says.
    A synced note is placed directly in the root folder -- keeping the vault's
    structure is refused by the folder layer (`sync_managed_folder`), see the
    task's AC#4 -- and a review row that promised "PowerVault / Archive" while
    the note arrived in "PowerVault" would be exactly the kind of row this
    task exists to stop. The file's own folder is already on the row, in its
    path.
    """

    return root_name


_FRONTMATTER_BOUNDS = ImportBounds(
    max_files=1,
    max_file_bytes=1,
    max_total_bytes=1,
    max_depth=1,
)
"""Import once's own keyword cap for the frontmatter lift (task-32535).

``max_keywords_per_note`` is left at its default because that IS Import once's
cap -- the Library screen constructs `ImportBounds` without overriding it
(`library_screen.py:3720`), so a file with 150 tags must behave the same on
both paths. (It briefly read `MAX_IMPORT_KEYWORDS_PER_NOTE`, ten times the
default, while claiming parity.) Only that field is read here; the walk limits
belong to the discovery pass and are set to their minimum so they cannot be
mistaken for one.
"""


def _lifted_note_metadata(
    file: object | None,
    relative_path: str,
    *,
    obsidian: bool,
) -> tuple[str, tuple[str, ...]]:
    """Return the title and keywords a discovered file becomes.

    task-32535: the same lift Import once performs -- `title:` (or the file
    name) and `tags:`/`aliases:`. The frontmatter block itself stays in the
    note body: lasting sync is bidirectional and UPDATE_FILE writes the body
    back, so stripping it would delete the user's Obsidian properties on the
    next Chatbook edit (controller ruling, wave 4; Folder files keeps the
    block the same way, task-32264).
    """

    stem = Path(relative_path).stem
    text = getattr(file, "text", None)
    if not obsidian or type(text) is not str:
        return stem, ()
    from tldw_chatbook.Notes.note_import_parsers import (
        _frontmatter_keywords,
        _frontmatter_title,
        split_frontmatter,
    )

    metadata, _body = split_frontmatter(text)
    # Import once bounds a keyword at 512; an execution request refuses one
    # over MAX_SYNC_KEYWORD_LENGTH, and the request is built inside a loop over
    # every safe action -- so one 300-character `aliases:` entry used to abort
    # the whole root's activation rather than cost its own note a keyword. The
    # rule: a keyword the executor cannot carry is dropped, never truncated,
    # because half an alternate name is a name nothing has (task-32535).
    #
    # The title is the same defect with the opposite remedy: it is the note's
    # ONLY name, so an over-long `title:` is cut to MAX_SYNC_TITLE_LENGTH
    # rather than dropped -- the first 4096 characters still identify the
    # note, while dropping it would silently rename the note to its file stem.
    # Both bounds are read from the executor so the two cannot drift.
    return (
        (_frontmatter_title(metadata) or stem)[:MAX_SYNC_TITLE_LENGTH],
        tuple(
            keyword
            for keyword in _frontmatter_keywords(metadata, _FRONTMATTER_BOUNDS)
            if len(keyword) <= MAX_SYNC_KEYWORD_LENGTH
        ),
    )


def _bounded_label(value: str) -> str:
    return (" ".join(value.split()) or "Untitled")[:_DISPLAY_LABEL_MAX_CHARS]


@dataclass(frozen=True, slots=True, repr=False)
class RuntimeReceiptLabel:
    """Path and title for one binding a completed write refers to.

    task-32534 AC#3. Deliberately NOT :class:`RuntimeBindingLabel`, which is
    task-32535's review-row type: that one carries the Library folder the
    reviewed note will land in, and a receipt has no review to read it from.
    Inventing a folder to satisfy that field would put a guess on the row.
    """

    binding_id: str
    relative_path: str
    note_title: str

    def __repr__(self) -> str:
        return "RuntimeReceiptLabel(<private>)"


@dataclass(frozen=True, slots=True, repr=False)
class RuntimeWriteReceipt:
    """One completed lasting-sync write, labelled for Manage sync folders.

    task-32534 AC#3. ``completed_at`` is epoch nanoseconds; the path and
    title are display labels, kept out of ``repr`` like every other label.
    """

    operation_id: str
    kind: str
    completed_at: int
    relative_path: str
    note_title: str

    def __repr__(self) -> str:
        return "RuntimeWriteReceipt(<private>)"


@dataclass(frozen=True, slots=True, repr=False)
class RuntimeConflictHistoryRow:
    """Fresh, bounded display projection for one durable history row."""

    operation_id: str
    item_label: str
    choice: NotesSyncConflictChoice
    state: str
    completed_at: str | None
    updated_at: str
    undo_available: bool
    undo_reason: str | None = None

    def __post_init__(self) -> None:
        ConflictHistoryRow(
            self.operation_id,
            self.choice,
            self.state,
            self.completed_at,
            self.updated_at,
            self.undo_available,
            self.undo_reason,
        )
        _validate_item_label(self.item_label)

    def __repr__(self) -> str:
        return "RuntimeConflictHistoryRow(<private>)"


def _validate_item_label(value: str) -> None:
    if (
        type(value) is not str
        or not value
        or len(value) > _DISPLAY_LABEL_MAX_CHARS
        or "\n" in value
        or "\r" in value
    ):
        raise ValueError("item_label must be bounded single-line text")


def _ignore_operation_stage(_state: NotesSyncOperationState) -> None:
    return None


@dataclass(frozen=True, slots=True, repr=False)
class NotesSyncRootSetup:
    """Private local-root configuration used only for review and activation."""

    display_name: str
    canonical_path: str
    note_scope_id: str
    direction: NotesSyncDirection
    obsidian_mode: bool = True
    """Whether the vault's own folders and empty files are skipped (task-32535)."""

    def __post_init__(self) -> None:
        if type(self.obsidian_mode) is not bool:
            raise TypeError("obsidian_mode must be a boolean")
        if (
            type(self.display_name) is not str
            or not self.display_name.strip()
            or len(self.display_name) > 160
            or "\n" in self.display_name
            or "/" in self.display_name
            or "\\" in self.display_name
        ):
            raise ValueError("display_name must be a bounded non-path label")
        path = Path(self.canonical_path)
        if (
            type(self.canonical_path) is not str
            or not self.canonical_path
            or len(self.canonical_path) > 4096
            or "\x00" in self.canonical_path
            or not path.is_absolute()
        ):
            raise ValueError("canonical_path must be a bounded absolute path")
        validate_notes_sync_opaque_id(self.note_scope_id, field_name="note_scope_id")
        if type(self.direction) is not NotesSyncDirection:
            raise TypeError("direction must be a NotesSyncDirection")

    def __repr__(self) -> str:
        return "NotesSyncRootSetup(<private>)"


@dataclass(frozen=True, slots=True, repr=False)
class _SetupReview:
    setup: NotesSyncRootSetup
    plan: ReconciliationPlan

    def __repr__(self) -> str:
        return "_SetupReview(<private>)"


@dataclass(frozen=True, slots=True, repr=False)
class _FreshAuthority:
    observations: ReconciliationInput
    plan: ReconciliationPlan
    requests: Mapping[str, object]

    def __repr__(self) -> str:
        return "_FreshAuthority(<private>)"


@dataclass(frozen=True, slots=True, repr=False)
class _ExecuteOutcome:
    """What one locked execution of a plan's actions left (TASK-34000.51).

    ``results`` are the executor's results in action order, as before.
    ``replan`` is set when an automatic ``update_file`` was fenced only
    because its note moved on and the entry was settled (or needed no
    settle): the plan is stale, nothing was published, the root is not
    blocked, and the caller re-plans inside the same lock. A ``replan``
    outcome returns BEFORE the plan's remaining actions run (the other
    bindings' writes, in a multi-binding plan); the re-plan re-selects them,
    and at the bound they wait for the scheduled hint like the moved note.
    """

    results: tuple[object, ...]
    replan: bool = False

    def __repr__(self) -> str:
        return "_ExecuteOutcome(<private>)"


class _RuntimeAdapter(Protocol):
    async def observe_root(self, root: NotesSyncRootRecord) -> ReconciliationInput: ...

    def remember_obsidian_mode(self, root_id: str, enabled: bool) -> None: ...

    async def build_execution_request(
        self,
        root: NotesSyncRootRecord,
        observations: ReconciliationInput,
        plan: ReconciliationPlan,
        action: NotesSyncAction,
    ) -> object: ...

    async def build_conflict_execution_request(
        self,
        root: NotesSyncRootRecord,
        observations: ReconciliationInput,
        plan: ReconciliationPlan,
        selection: ConflictSelection,
    ) -> object: ...

    def executor_for(
        self,
        root: NotesSyncRootRecord,
        *,
        after_stage: Callable[[NotesSyncOperationState], None],
    ) -> object: ...

    async def create_root_folder(self, display_name: str) -> tuple[str, object]: ...

    async def rollback_root_folder(self, receipt: object) -> None: ...

    async def root_display_name(self, root: NotesSyncRootRecord) -> str: ...

    async def build_conflict_comparison(
        self,
        root: NotesSyncRootRecord,
        plan: ReconciliationPlan,
        binding_id: str,
    ) -> ConflictComparison: ...

    async def build_conflict_labels(
        self,
        root: NotesSyncRootRecord,
        plan: ReconciliationPlan,
        binding_ids: tuple[str, ...],
    ) -> tuple[RuntimeConflictLabel, ...]: ...

    async def build_binding_labels(
        self,
        root: NotesSyncRootRecord,
        plan: ReconciliationPlan,
        binding_ids: tuple[str, ...],
        *,
        root_name: str | None = None,
    ) -> tuple[RuntimeBindingLabel, ...]: ...

    async def build_receipt_labels(
        self,
        root: NotesSyncRootRecord,
        binding_ids: tuple[str, ...],
        *,
        offload: Callable[..., Awaitable[Iterable[NotesSyncBindingRecord]]],
    ) -> tuple[RuntimeReceiptLabel, ...]: ...


@dataclass(frozen=True, slots=True, repr=False)
class _ObservedBinding:
    record: NotesSyncBindingRecord
    note: NotesSyncNoteSnapshot | None
    file: NotesSyncFileSnapshot | None


# TASK-23027: total content bytes one root's observation-reuse cache may
# retain. Items past the budget are simply not cached (they are re-read next
# pass), so the bound never affects correctness.
_OBSERVATION_REUSE_BUDGET_BYTES = 32 * 1024 * 1024


@dataclass(frozen=True, slots=True, repr=False)
class _ObservationReuse:
    """One root's previously observed snapshots, revalidated per pass.

    TASK-23027: ``observe_root`` used to re-read every file and re-select
    every note on every pass -- 350-370 ms, 1,000 SELECTs and 1,017 file opens
    at N=1000 with nothing changed, at boot among other times. Each entry here
    is reused only after a per-item freshness check against authoritative
    state read fresh THIS pass:

    - a file snapshot is reused only when the current discovery stat (device,
      inode, size, mtime_ns, ctime_ns) equals the stat captured at the moment
      the cached bytes were read (``reviewed_state``) -- the same metadata the
      shipped watcher signature already trusts to declare a root unchanged;
    - a note snapshot is reused only when one bulk ``observe_versions`` read
      confirms the exact version the snapshot carries (every notes write path
      bumps ``version`` under optimistic locking, and deletion is a version
      bump too).

    Bindings and root state are NOT cached: ``list_bindings`` runs fresh every
    pass, so binding transitions need no signature coverage at all.
    """

    files: Mapping[str, NotesSyncFileSnapshot]
    notes: Mapping[str, NotesSyncNoteSnapshot]

    def __repr__(self) -> str:
        return "_ObservationReuse(<private>)"


def _file_snapshot_current(snapshot: NotesSyncFileSnapshot, identity: object) -> bool:
    """Whether ``snapshot``'s open-time stat equals the current discovery stat."""

    if type(snapshot) is not NotesSyncFileSnapshot:
        return False
    state = snapshot.reviewed_state
    return (
        state.identity.device == identity.device
        and state.identity.inode == identity.inode
        and state.size == identity.size
        and state.mtime_ns == identity.modified_ns
        and state.ctime_ns == identity.changed_ns
    )


class _ProductionRuntimeAdapter:
    """Small concrete bridge over the completed TASK-19005/19007 boundaries."""

    def __init__(
        self,
        store: NotesDeviceStateStore,
        notes_scope_service: NotesScopeService,
        *,
        local_user_id: str,
        recovery_capacity_bytes: int,
        prior_imports: Callable[
            [tuple[ImportSource, ...]], Mapping[str, PriorImportObservation]
        ]
        | None = None,
    ) -> None:
        self._store = store
        self._service = notes_scope_service
        self._user_id = local_user_id
        self._capacity = recovery_capacity_bytes
        # task-32605: reads Import once's own receipt ledger, which lives in
        # this very database file. None disables the recognition entirely,
        # which is what a harness without a ledger gets.
        self._prior_imports = prior_imports
        self._filesystems: dict[str, PosixNotesSyncFilesystem] = {}
        self._bundles: dict[str, Mapping[str, _ObservedBinding]] = {}
        self._root_signatures: dict[str, tuple[object, ...]] = {}
        self._observation_reuse: dict[str, _ObservationReuse] = {}
        self._obsidian_modes: dict[str, bool] = {}
        self._obsidian_active: dict[str, bool] = {}
        file_limit = min(recovery_capacity_bytes, 10 * 1024 * 1024)
        self._discovery_bounds = ImportBounds(
            max_files=1_000,
            max_file_bytes=file_limit,
            max_total_bytes=min(
                max(file_limit, recovery_capacity_bytes), 512 * 1024 * 1024
            ),
            max_depth=32,
            max_entries=10_000,
        )

    async def create_root_folder(self, display_name: str) -> tuple[str, object]:
        folder = await self._service.create_note_folder(
            scope=ScopeType.LOCAL_NOTE,
            name=display_name,
            parent_id=None,
            user_id=self._user_id,
        )
        return folder.folder_id, (folder.folder_id, folder.version)

    async def rollback_root_folder(self, receipt: object) -> None:
        if (
            type(receipt) is not tuple
            or len(receipt) != 2
            or type(receipt[0]) is not str
            or type(receipt[1]) is not int
        ):
            raise TypeError("folder rollback receipt is invalid")
        await self._service.delete_note_folder(
            scope=ScopeType.LOCAL_NOTE,
            folder_id=receipt[0],
            expected_version=receipt[1],
            user_id=self._user_id,
        )

    async def root_display_name(self, root: NotesSyncRootRecord) -> str:
        """The root's managed folder's name, or ``""`` when it has none.

        TASK-32451: the name the user typed at setup IS the folder's name
        (:meth:`create_root_folder`), so the folder is the one authority for
        it. A soft-deleted folder still answers (``include_deleted=True``):
        the user still recognises the name, and the row's status line is
        what says something is wrong. Only the name leaves this method,
        never the folder's path.
        """

        if root.logical_folder_id is None:
            return ""
        folder = await self._service.get_note_folder_by_id_for_sync(
            scope=ScopeType.LOCAL_NOTE,
            folder_id=root.logical_folder_id,
            include_deleted=True,
            user_id=self._user_id,
        )
        return _bounded_root_label(getattr(folder, "name", None))

    def _notes(self, root: NotesSyncRootRecord) -> NotesScopeSyncAuthority:
        return NotesScopeSyncAuthority(
            self._service,
            scope=ScopeType.LOCAL_NOTE,
            user_id=self._user_id,
            note_scope_id=root.note_scope_id,
        )

    def _identity_claimed(self, device: int, inode: int) -> bool:
        """Whether an active binding records this file identity (TASK-34789).

        The filesystem adapter asks before it adopts a new file's inode
        number, so that a file sync writes avoids a number an active binding
        still records. ext4 reuses the number a replaced file gave back at
        once, that file's binding keeps recording it until its own commit,
        and a second binding committed on it ends ``executor_failed`` on the
        store's unique identity index. That takes two folders allocating from
        the same group: reproduced on ext4 in CI by a test that forces the
        order, and under a model of the numbering; not observed in the app.

        Advisory. That index stays the authority, so when the store cannot
        answer, the write goes ahead exactly as it did before this check
        existed and the binding commit decides. What else gets through: a
        file sync did not create (an editor's rename, a file copied in), more
        claimed numbers in a row than the adapter holds at once, and the
        number of a binding migrated from the legacy engine and not committed
        since, whose record uses another formula. Runs on the worker thread
        the executor gave the filesystem call, on that thread's own
        connection.
        """

        try:
            return self._store.active_identity_claimed(
                NotesSyncExecutor.identity_digest(device, inode)
            )
        except Exception as error:  # noqa: BLE001 - advisory read, see above
            _log_bounded_failure("identity claim read", error)
            return False

    def _filesystem(self, root: NotesSyncRootRecord) -> PosixNotesSyncFilesystem:
        filesystem = self._filesystems.get(root.root_id)
        if filesystem is None:
            filesystem = PosixNotesSyncFilesystem(
                root.canonical_path, identity_claimed=self._identity_claimed
            )
            filesystem.__enter__()
            self._filesystems[root.root_id] = filesystem
        return filesystem

    def obsidian_mode(self, root_id: str) -> bool:
        """Return whether this root's last observation ran the Obsidian pass.

        Resolved once per observation from the vault marker the discovery walk
        already reports, so the planner, the frontmatter lift and the review
        labels all read the same answer (task-32535).
        """

        return self._obsidian_active.get(root_id, False)

    def remember_obsidian_mode(self, root_id: str, enabled: bool) -> None:
        """Record the setup review's answer to the Obsidian toggle.

        ponytail: in memory only. The device store's settings table CHECK-
        constrains ``setting_key`` to two literal keys, so persisting a
        per-root flag there means a schema version and a table rebuild. A
        vault therefore runs the pass again after a restart even if the user
        declined it at setup -- and the pass only ever leaves NEVER-BOUND
        files alone, so nothing already synced changes. Persist it with the
        next device-schema version if anyone reports the re-default.
        """

        self._obsidian_modes[root_id] = enabled

    async def _prior_import_paths(
        self,
        notes: NotesScopeSyncAuthority,
        sources: Mapping[str, ImportSource],
    ) -> frozenset[str]:
        """Return never-bound paths whose Import once note is still present.

        task-32605: Import once and lasting sync mint different note
        identities for the same file, so a vault imported once and then kept
        synced planned a fresh create for every file -- 108 notes for a
        54-note vault. The join is the importer's own receipt ledger, which
        lives in this database file and is keyed on the same source locators
        this pass already discovered.

        A note the user has since deleted is absent from ``observe_versions``
        and so is NOT reported: sync creates it again, which is right.

        Args:
            notes: Authority for the root's note scope.
            sources: Never-bound relative paths mapped to their sources.

        Returns:
            The subset of ``sources`` whose imported note still exists.
        """

        if not sources or self._prior_imports is None:
            return frozenset()
        lookup = self._prior_imports
        try:
            observations = await asyncio.to_thread(lookup, tuple(sources.values()))
        except Exception:  # noqa: BLE001
            # The ledger is an optimisation, never an authority: a missing,
            # older or unreadable one only means nothing is recognised, and a
            # trace here would be the first diagnostic in this module.
            return frozenset()
        if not observations:
            return frozenset()
        imported: list[tuple[str, str]] = []
        for relative_path, source in sources.items():
            observation = observations.get(source.display_path)
            if observation is not None:
                imported.append((observation.note_id, relative_path))
        if not imported:
            return frozenset()

        def observe_live() -> Mapping[str, int]:
            return run_worker_coroutine(
                notes.observe_versions(tuple(note_id for note_id, _ in imported))
            )

        try:
            versions = await asyncio.to_thread(observe_live)
        except Exception:  # noqa: BLE001 - an unreadable note is not a match
            return frozenset()
        return frozenset(
            relative_path for note_id, relative_path in imported if note_id in versions
        )

    async def observe_root(self, root: NotesSyncRootRecord) -> ReconciliationInput:
        notes = self._notes(root)
        filesystem = self._filesystem(root)
        observed: list[BindingObservation] = []
        bundle: dict[str, _ObservedBinding] = {}
        discovery = await asyncio.to_thread(
            discover_import_sources,
            (Path(root.canonical_path),),
            self._discovery_bounds,
            skip_oversized_files=True,
        )
        unlisted = sum(
            f.reason_code not in _DISCOVERY_FILE_GATES for f in discovery.failures
        )
        if unlisted:
            raise NotesSyncRootRefused(
                "root_discovery_incomplete",
                detail=f"{unlisted} paths could not be listed",
            )
        # task-32535: the walk already reports the vault marker, so the pass
        # costs no extra filesystem read -- and a folder that stops being a
        # vault stops being treated as one.
        self._obsidian_active[root.root_id] = discovery.vault_detected and (
            self._obsidian_modes.get(root.root_id, True)
        )
        # TASK-23027: reuse is validated per item against state read fresh
        # this pass; see _ObservationReuse. A miss (edit, add, rename, touch,
        # or a cold cache) takes exactly the pre-existing read path.
        reuse = self._observation_reuse.get(root.root_id)
        discovered: dict[str, NotesSyncFileSnapshot] = {}
        # task-32605: the importer's own source locators, kept so a file it
        # already imported can be recognised without re-deriving its
        # display-path convention here.
        discovered_sources: dict[str, ImportSource] = {}
        reused_files = 0
        # TASK-32244 counted per-file refusals across the whole walk and
        # refused the root with the dominant one. TASK-34000.16: a per-file
        # gate is now that file's own skip row, recorded by path so the review
        # can name it; the root is refused only for a failure of the root.
        refused: dict[str, str] = {}
        # Fix round 1 (I-1/I-3): a refused file's identity, from the walk's
        # own stat, so a bound binding whose file was RENAMED onto a refused
        # path is recognised as that file (a skip), never as a deleted one.
        refused_identities: dict[str, str] = {}
        for failure in discovery.failures:
            relative_path = failure.source_path.relative_to(
                root.canonical_path
            ).as_posix()
            refused[relative_path] = _DISCOVERY_FILE_GATES[failure.reason_code]
            if failure.identity is not None:
                refused_identities[
                    NotesSyncExecutor.identity_digest(
                        failure.identity.device, failure.identity.inode
                    )
                ] = relative_path
        # Fix round 2 (R2-2): the refused files that are a BOUND binding's own
        # file (by path, or by identity after a rename). Only these hold a
        # migration's activation; the rest are plain per-file rows.
        refused_bound: set[str] = set()
        syncable_files = len(refused)
        for candidate in discovery.candidates:
            relative_path = candidate.source.source_path.relative_to(
                Path(root.canonical_path)
            ).as_posix()
            if _display_path_suffix(relative_path).casefold() not in _SYNC_FILE_EXTENSIONS:
                continue
            syncable_files += 1
            discovered_sources[relative_path] = candidate.source
            cached_file = reuse.files.get(relative_path) if reuse else None
            if cached_file is not None and _file_snapshot_current(
                cached_file, candidate.identity
            ):
                discovered[relative_path] = cached_file
                # A cache hit removes this loop's only await; yield
                # periodically so a fully warm pass cannot turn the whole
                # walk into one contiguous event-loop stall.
                reused_files += 1
                if reused_files % 64 == 0:
                    await asyncio.sleep(0)
                continue
            try:
                discovered[relative_path] = await asyncio.to_thread(
                    filesystem.observe, relative_path
                )
            except NotesSyncFilesystemError as error:
                if error.reason_code == "missing_target":
                    continue
                if error.reason_code in FILE_GATE_REASON_CODES:
                    # TASK-34000.16: one file's refusal is that file's row,
                    # not the folder's. Recorded by path so the review can
                    # name it; counted (never pathed) in the log below.
                    refused[relative_path] = error.reason_code
                    refused_identities[
                        NotesSyncExecutor.identity_digest(
                            candidate.identity.device, candidate.identity.inode
                        )
                    ] = relative_path
                    continue
                raise NotesSyncRootRefused(
                    "root_discovery_incomplete", reason_code=error.reason_code
                )
        if refused:
            # TASK-32243: reason codes and counts only -- never a path (nor
            # the root's own id, which the diagnostic inventory reads as a
            # path-shaped expression; the Check's refusal log at the UI layer
            # already names the root).
            logger.warning(
                "notes sync skipped {} of {} files in a root: {}",
                len(refused),
                syncable_files,
                dict(Counter(refused.values())),
            )

        # TASK-21532: this read-all stays. It looks like the projection shape
        # below it -- one field, `binding.state` -- but the same tuple is the
        # input to every loop that follows, and between them they consume all
        # thirteen hydrated columns: `binding_id` and `note_id` (the note
        # observation pass), `normalized_relative_path`,
        # `stable_identity_digest`, `content_digest`, `note_scope_id`,
        # `note_version`, `serialization` and `state` (each
        # `BindingObservation`). A narrow projection here would have to be
        # followed by the full read anyway.
        bindings = await asyncio.to_thread(self._store.list_bindings, root.root_id)
        if any(
            binding.state
            not in {NotesSyncBindingState.ACTIVE, NotesSyncBindingState.CANDIDATE}
            for binding in bindings
        ):
            raise RuntimeError("binding_review_required")

        def observe_notes() -> dict[str, NotesSyncNoteSnapshot | None]:
            async def observe_all() -> dict[str, NotesSyncNoteSnapshot | None]:
                observed_notes: dict[str, NotesSyncNoteSnapshot | None] = {}
                pending = list(bindings)
                # TASK-23027: one bulk version read decides which cached note
                # snapshots are still exact; only changed, deleted, missing,
                # or never-cached notes pay the per-note observe. A failed
                # bulk read propagates like any other observation failure.
                if reuse is not None and reuse.notes and pending:
                    current_versions = await notes.observe_versions(
                        tuple(binding.note_id for binding in pending)
                    )
                    still_pending: list[NotesSyncBindingRecord] = []
                    for binding in pending:
                        cached_note = reuse.notes.get(binding.note_id)
                        if (
                            cached_note is not None
                            and current_versions.get(binding.note_id)
                            == cached_note.version
                        ):
                            observed_notes[binding.binding_id] = cached_note
                        else:
                            still_pending.append(binding)
                    pending = still_pending
                for binding in pending:
                    try:
                        observed_notes[binding.binding_id] = await notes.observe(
                            binding.note_id
                        )
                    except NotesSyncAuthorityError as error:
                        if error.reason_code != "note_missing":
                            raise
                        observed_notes[binding.binding_id] = None
                return observed_notes

            return run_worker_coroutine(observe_all())

        note_observations = await asyncio.to_thread(observe_notes)
        claimed_paths: set[str] = set()
        # The rename fallback below used to re-hash every discovered file
        # once per path miss -- O(missed bindings x files) SHA-256 per pass,
        # on the event loop. Each file's identity is now hashed exactly once
        # per pass: the index is built on the first miss, and the memo here
        # serves every later read (matched-file identities further down and
        # the unbound candidates after this loop).
        identity_index: dict[str, list[NotesSyncFileSnapshot]] | None = None
        identity_by_relative_path: dict[str, str] = {}

        def identity_digest_of(file: NotesSyncFileSnapshot) -> str:
            digest = identity_by_relative_path.get(file.observation.relative_path)
            if digest is None:
                digest = NotesSyncExecutor.stable_identity_digest(file)
                identity_by_relative_path[file.observation.relative_path] = digest
            return digest

        for binding in bindings:
            note = note_observations[binding.binding_id]
            file = discovered.get(binding.normalized_relative_path)
            identity_resolved = False
            if file is None:
                if identity_index is None:
                    identity_index = identity_digest_index(discovered)
                    for digest, items in identity_index.items():
                        for item in items:
                            identity_by_relative_path[
                                item.observation.relative_path
                            ] = digest
                matches = identity_index.get(binding.stable_identity_digest, ())
                # Only a UNIQUE identity resolves: zero matches, or two or
                # more files sharing one digest (e.g. hardlinks), refused
                # exactly as the linear scan's len(identity_matches) == 1
                # guard did.
                identity_resolved = len(matches) == 1
                file = matches[0] if identity_resolved else None
                refused_file_path = (
                    binding.normalized_relative_path
                    if binding.normalized_relative_path in refused
                    else refused_identities.get(binding.stable_identity_digest)
                )
                if refused and refused_file_path is None and file is None:
                    # A directory replaced by a link/pipe cannot establish
                    # that any of the bound files beneath it were deleted.
                    for parent in Path(binding.normalized_relative_path).parents:
                        if parent.as_posix() in refused:
                            refused_file_path = parent.as_posix()
                            break
                if file is None and refused_file_path is not None:
                    refused_bound.add(refused_file_path)
                    # TASK-34000.16: the bound file EXISTS -- at its own path
                    # or renamed onto a refused one -- but could not be read
                    # as sync text. Its binding is left alone this pass (the
                    # refused file is already a named skip row), so a Check
                    # can never read it as a deleted file. Fix round 1 (I-1):
                    # the identity lookup above runs FIRST, so a binding whose
                    # path was taken by a new bad file is still observed at
                    # the path its inode moved to -- a move, not a fresh
                    # candidate beside a hidden claim on the same inode.
                    continue
            if file is not None:
                claimed_paths.add(file.observation.relative_path)
            file_digest = file.observation.content_digest if file else None
            # TASK-34000.2: one baseline digest serves both sides, so the note
            # is also measured the way the file would carry it -- a note typed
            # past its last newline is not a change the file has to catch up
            # with. Either form matching the baseline means "unchanged" (older
            # and migrated baselines kept the raw form).
            note_digest = note.content_digest if note else None
            if note and note_digest != binding.content_digest:
                represented = represented_digest(note.content, binding.serialization)
                if represented == binding.content_digest:
                    note_digest = represented
            if file is None:
                file_identity = None
            elif identity_resolved:
                # The fallback matched on this exact digest; reuse it rather
                # than hashing the matched file a second time.
                file_identity = binding.stable_identity_digest
            else:
                file_identity = identity_digest_of(file)
            observed.append(
                BindingObservation(
                    binding_id=binding.binding_id,
                    baseline_file_digest=binding.content_digest,
                    baseline_note_digest=binding.content_digest,
                    baseline_identity_digest=binding.stable_identity_digest,
                    baseline_relative_path=binding.normalized_relative_path,
                    file_digest=file_digest,
                    note_digest=note_digest,
                    file_identity_digest=file_identity,
                    relative_path=(
                        file.observation.relative_path
                        if file
                        else binding.normalized_relative_path
                    ),
                    note_scope_id=binding.note_scope_id,
                    note_id=binding.note_id,
                    note_version=note.version if note else binding.note_version,
                    bound=(
                        binding.state is NotesSyncBindingState.ACTIVE
                        or (
                            binding.state is NotesSyncBindingState.CANDIDATE
                            and root.state is NotesSyncRootState.PAUSED
                            and root.last_status_code == "migration_review_required"
                        )
                    ),
                    baseline_serialization=binding.serialization,
                    # TASK-34000.48: a file whose text has no line ending
                    # proves nothing about its newline and keeps the
                    # binding's; the planner must not raise a representation
                    # refresh over a one-line note in a CRLF file.
                    serialization=(
                        proven_profile(
                            file.observation.serialization,
                            file.text,
                            binding.serialization,
                        )
                        if file
                        else None
                    ),
                )
            )
            bundle[binding.binding_id] = _ObservedBinding(binding, note, file)

        prior_import_paths = await self._prior_import_paths(
            notes,
            {
                relative_path: source
                for relative_path, source in discovered_sources.items()
                if relative_path in discovered and relative_path not in claimed_paths
            },
        )
        for relative_path, file in discovered.items():
            if relative_path in claimed_paths:
                continue
            binding_id = hashlib.sha256(
                f"binding\0{root.root_id}\0{relative_path}".encode("utf-8")
            ).hexdigest()
            note_id = hashlib.sha256(
                f"note\0{root.root_id}\0{relative_path}".encode("utf-8")
            ).hexdigest()
            identity_digest = identity_digest_of(file)
            # A discovered file has no recorded convention yet: its own
            # observation is the record (TASK-34000.48).
            candidate_profile = proven_profile(
                file.observation.serialization, file.text, None
            )
            candidate = NotesSyncBindingRecord(
                binding_id=binding_id,
                root_id=root.root_id,
                note_scope_id=root.note_scope_id,
                note_id=note_id,
                normalized_relative_path=relative_path,
                stable_identity_digest=identity_digest,
                state=NotesSyncBindingState.CANDIDATE,
                serialization=candidate_profile,
                content_digest=file.observation.content_digest,
                note_version=0,
            )
            observed.append(
                BindingObservation(
                    binding_id=binding_id,
                    baseline_file_digest=file.observation.content_digest,
                    baseline_note_digest=file.observation.content_digest,
                    baseline_identity_digest=identity_digest,
                    baseline_relative_path=relative_path,
                    file_digest=file.observation.content_digest,
                    note_digest=None,
                    file_identity_digest=identity_digest,
                    relative_path=relative_path,
                    note_scope_id=root.note_scope_id,
                    note_id=note_id,
                    note_version=0,
                    bound=False,
                    baseline_serialization=candidate_profile,
                    serialization=candidate_profile,
                    file_blank=not file.text.strip(),
                    prior_import_note=relative_path in prior_import_paths,
                )
            )
            bundle[binding_id] = _ObservedBinding(candidate, None, file)
        request = ReconciliationInput(
            root_id=root.root_id,
            direction=root.direction,
            bindings=tuple(observed),
            observation_generation=max(
                (item.note_version for item in observed), default=0
            ),
            expected_generation=max(
                (item.note_version for item in observed), default=0
            ),
            obsidian_mode=self.obsidian_mode(root.root_id),
            refused_files=tuple(
                ReconciliationItemSkip(path, code, bound=path in refused_bound)
                for path, code in sorted(refused.items())
            ),
        )
        # The full plan used to be classified here per pass only to read
        # `observation_token`; the token is derived from the request alone
        # (that is exactly what plan_reconciliation stores on the plan), so
        # hash the request and leave the one real planning call to the pass
        # that consumes it.
        token = _observation_token(request)
        # task-32534 AC#4: SEED the watcher's change baseline, never advance
        # it. This pass used to overwrite it, so a manual Check right after a
        # disk edit consumed the change -- `changed_root_ids` then saw no
        # delta, the automatic pass that applies edits never ran, and the
        # note stayed stale behind a "✓ Up to date" row.
        self._root_signatures.setdefault(
            root.root_id, self._discovery_signature(discovery)
        )
        # TASK-23027: rebuild the reuse cache from this pass's observations,
        # only on success -- a failed pass leaves the previous entries, which
        # stay safe because every entry is revalidated before reuse. The
        # rebuild is pure work over already-frozen locals, so it runs
        # off-loop rather than widening this method's loop-side tail.

        def build_reuse() -> _ObservationReuse:
            reuse_budget = _OBSERVATION_REUSE_BUDGET_BYTES
            reusable_files: dict[str, NotesSyncFileSnapshot] = {}
            for relative_path, file in discovered.items():
                if type(file) is not NotesSyncFileSnapshot:
                    continue
                cost = len(file.raw_bytes) + len(file.text)
                if cost > reuse_budget:
                    continue
                reuse_budget -= cost
                reusable_files[relative_path] = file
            reusable_notes: dict[str, NotesSyncNoteSnapshot] = {}
            for binding in bindings:
                note = note_observations[binding.binding_id]
                if note is None:
                    continue
                cost = len(note.content) + len(note.title)
                if cost > reuse_budget:
                    continue
                reuse_budget -= cost
                reusable_notes[note.note_id] = note
            return _ObservationReuse(
                files=MappingProxyType(reusable_files),
                notes=MappingProxyType(reusable_notes),
            )

        self._observation_reuse[root.root_id] = await asyncio.to_thread(build_reuse)
        # Register LAST, after the final await: an owner only exists once this
        # returns, because every `release_observation` call site guards its
        # `finally` on a value computed from the return. Registering before the
        # `to_thread` above left a cancelled pass's token in `_bundles` with no
        # owner and no expiry -- eight of those and the capacity raise below
        # fires for every root, for the rest of the process.
        if len(self._bundles) >= _OBSERVATION_BUNDLE_LIMIT:
            raise RuntimeError("observation_capacity_exceeded")
        self._bundles[token] = MappingProxyType(bundle)
        return request

    @staticmethod
    def _discovery_signature(discovery: object) -> tuple[object, ...]:
        """Hash the syncable discovery entries into one change token.

        Change detection only compares this value against the previous pass,
        so one digest of the filtered (path, identity) entries replaces the
        per-candidate tuple building -- and the suffix filter compares raw
        path strings instead of constructing a ``Path`` per candidate.
        """
        fingerprint = hashlib.sha256()
        for candidate in discovery.candidates:
            display_path = candidate.source.display_path
            if (
                _display_path_suffix(display_path).casefold()
                not in _SYNC_FILE_EXTENSIONS
            ):
                continue
            identity = candidate.identity
            fingerprint.update(
                (
                    f"{display_path}\0{identity.device}\0{identity.inode}"
                    f"\0{identity.size}\0{identity.modified_ns}"
                    f"\0{identity.changed_ns}\0"
                ).encode("utf-8", "surrogatepass")
            )
        for failure in discovery.failures:
            fingerprint.update(
                f"{failure.display_path}\0{failure.reason_code}\0".encode(
                    "utf-8", "surrogatepass"
                )
            )
        return (fingerprint.hexdigest(),)

    def changed_root_ids(self, roots: Mapping[str, str]) -> tuple[str, ...]:
        """Return only roots whose bounded metadata inventory changed."""

        changed: list[str] = []
        for root_id, path in roots.items():
            try:
                discovery = discover_import_sources(
                    (Path(path),), self._discovery_bounds, skip_oversized_files=True
                )
                signature: tuple[object, ...] = self._discovery_signature(discovery)
            except (ImportSelectionError, OSError):
                signature = ("unavailable",)
            previous = self._root_signatures.get(root_id)
            self._root_signatures[root_id] = signature
            if previous is not None and previous != signature:
                changed.append(root_id)
        return tuple(changed)

    async def build_execution_request(
        self,
        root: NotesSyncRootRecord,
        observations: ReconciliationInput,
        plan: ReconciliationPlan,
        action: NotesSyncAction,
    ) -> NotesSyncExecutionRequest:
        if action.binding_id is None or root.logical_folder_id is None:
            raise RuntimeError("execution_binding_required")
        binding = self._bundles.get(plan.observation_token, {}).get(action.binding_id)
        if binding is None:
            raise RuntimeError("private_execution_authority_missing")
        operation_id = hashlib.sha256(
            f"operation\0{action.action_id}".encode("ascii")
        ).hexdigest()
        note = binding.note
        file = binding.file
        # task-32535: only a create needs a title and keywords lifted off the
        # file; an existing note already carries both.
        desired_title, desired_keywords = (
            (note.title, ())
            if note is not None
            else _lifted_note_metadata(
                file,
                binding.record.normalized_relative_path,
                obsidian=self.obsidian_mode(root.root_id),
            )
        )
        return NotesSyncExecutionRequest(
            operation_id=operation_id,
            root_id=root.root_id,
            logical_folder_id=root.logical_folder_id,
            direction=root.direction,
            binding_id=binding.record.binding_id,
            observation_token=plan.observation_token,
            action_kind=action.kind,
            note=note,
            file=file,
            desired_title=desired_title,
            desired_keywords=desired_keywords,
            recovery_id=f"recovery-{operation_id}",
            recovery_expires_at=time.time_ns() + 86_400_000_000_000,
            candidate_note_scope_id=(
                binding.record.note_scope_id
                if action.kind is NotesSyncActionKind.CREATE_NOTE
                else None
            ),
            candidate_note_id=(
                binding.record.note_id
                if action.kind is NotesSyncActionKind.CREATE_NOTE
                else None
            ),
            candidate_relative_path=(
                binding.record.normalized_relative_path
                if action.kind is NotesSyncActionKind.CREATE_FILE
                else None
            ),
            candidate_serialization=(
                binding.record.serialization
                if action.kind is NotesSyncActionKind.CREATE_FILE
                else None
            ),
        )

    async def build_conflict_execution_request(
        self,
        root: NotesSyncRootRecord,
        observations: ReconciliationInput,
        plan: ReconciliationPlan,
        selection: ConflictSelection,
    ) -> NotesSyncExecutionRequest:
        """Build one occurrence-only reviewed conflict request."""

        action_kind = {
            NotesSyncConflictChoice.KEEP_FILE: NotesSyncActionKind.UPDATE_NOTE,
            NotesSyncConflictChoice.KEEP_NOTE: NotesSyncActionKind.UPDATE_FILE,
            NotesSyncConflictChoice.KEEP_BOTH: NotesSyncActionKind.UPDATE_NOTE,
        }.get(selection.choice)
        if action_kind is None:
            raise ValueError("conflict_choice_not_executable")
        operation_id = conflict_resolution_operation_id(
            root.root_id,
            selection.binding_id,
            plan.observation_token,
            selection.choice,
        )
        action = NotesSyncAction(
            action_id=operation_id,
            kind=action_kind,
            binding_id=selection.binding_id,
            reason_code="reviewed_conflict_resolution",
        )
        request = await self.build_execution_request(root, observations, plan, action)
        keep_both: NotesSyncKeepBothAuthority | None = None
        if selection.choice is NotesSyncConflictChoice.KEEP_BOTH:
            binding = self._bundles.get(plan.observation_token, {}).get(
                selection.binding_id
            )
            if binding is None or binding.note is None:
                raise RuntimeError("private_conflict_authority_missing")
            if root.logical_folder_id is None:
                raise RuntimeError("folder_owner_missing")
            logical_folder = await self._service.get_note_folder_by_id_for_sync(
                scope=ScopeType.LOCAL_NOTE,
                folder_id=root.logical_folder_id,
                include_deleted=True,
                user_id=self._user_id,
            )
            if logical_folder is None or logical_folder.deleted:
                raise RuntimeError("folder_owner_missing")
            keep_both = NotesSyncKeepBothAuthority(
                parent_folder_id=conflict_copies_folder_id(root.note_scope_id),
                parent_folder_name="Conflict copies",
                root_folder_id=conflict_root_folder_id(
                    root.note_scope_id, root.root_id
                ),
                root_folder_name=logical_folder.name,
                copy_note_id=conflict_copy_note_id(
                    root.root_id,
                    selection.binding_id,
                    plan.observation_token,
                ),
                copy_title=binding.note.title,
            )
        override_needed = (
            action_kind is NotesSyncActionKind.UPDATE_NOTE
            and root.direction is NotesSyncDirection.NOTES_TO_FOLDER
        ) or (
            action_kind is NotesSyncActionKind.UPDATE_FILE
            and root.direction is NotesSyncDirection.FOLDER_TO_NOTES
        )
        return replace(
            request,
            operation_id=operation_id,
            recovery_id=f"recovery-{operation_id}",
            recovery_expires_at=time.time_ns() + CONFLICT_RECOVERY_RETENTION_NS,
            journal_kind=f"resolve_{selection.choice.value}",
            keep_both=keep_both,
            direction_override=(
                NotesSyncDirectionOverride(
                    review_id=operation_id,
                    action_kind=action_kind,
                    observation_token=plan.observation_token,
                )
                if override_needed
                else None
            ),
        )

    def release_observation(self, observation_token: str) -> None:
        self._bundles.pop(observation_token, None)

    async def build_conflict_comparison(
        self,
        root: NotesSyncRootRecord,
        plan: ReconciliationPlan,
        binding_id: str,
    ) -> ConflictComparison:
        """Project one live private binding into a bounded comparison."""

        binding = self._bundles.get(plan.observation_token, {}).get(binding_id)
        if binding is None or binding.note is None or binding.file is None:
            raise RuntimeError("private_comparison_authority_missing")
        if binding.record.root_id != root.root_id:
            raise RuntimeError("comparison_root_mismatch")
        return build_conflict_comparison(
            binding_id=binding_id,
            title=binding.note.title,
            relative_path=binding.file.observation.relative_path,
            note_text=binding.note.content,
            file_text=binding.file.text,
            note_version=binding.note.version,
            note_updated_at=binding.note.updated_at,
            file_modified_ns=binding.file.reviewed_state.mtime_ns,
        )

    async def build_conflict_labels(
        self,
        root: NotesSyncRootRecord,
        plan: ReconciliationPlan,
        binding_ids: tuple[str, ...],
    ) -> tuple[RuntimeConflictLabel, ...]:
        """Project titles and root-relative paths without diffing content."""

        bundle = self._bundles.get(plan.observation_token, {})
        labels: list[RuntimeConflictLabel] = []
        for binding_id in binding_ids:
            binding = bundle.get(binding_id)
            if (
                binding is None
                or binding.note is None
                or binding.file is None
                or binding.record.root_id != root.root_id
            ):
                raise RuntimeError("private_label_authority_missing")
            labels.append(
                RuntimeConflictLabel(
                    binding_id,
                    " ".join(binding.note.title.split())[:_DISPLAY_LABEL_MAX_CHARS],
                    binding.file.observation.relative_path,
                )
            )
        return tuple(labels)

    async def build_binding_labels(
        self,
        root: NotesSyncRootRecord,
        plan: ReconciliationPlan,
        binding_ids: tuple[str, ...],
        *,
        root_name: str | None = None,
    ) -> tuple[RuntimeBindingLabel, ...]:
        """Name reviewed bindings by path, resulting title and Library folder.

        A setup review passes the display name (its root folder does not
        exist yet); an active root's name is read from its logical folder.
        """

        bundle = self._bundles.get(plan.observation_token, {})
        if root_name is None:
            if root.logical_folder_id is None:
                raise RuntimeError("folder_owner_missing")
            folder = await self._service.get_note_folder_by_id_for_sync(
                scope=ScopeType.LOCAL_NOTE,
                folder_id=root.logical_folder_id,
                include_deleted=True,
                user_id=self._user_id,
            )
            if folder is None or folder.deleted:
                raise RuntimeError("folder_owner_missing")
            root_name = folder.name
        labels: list[RuntimeBindingLabel] = []
        for binding_id in binding_ids:
            binding = bundle.get(binding_id)
            if binding is None or binding.record.root_id != root.root_id:
                raise RuntimeError("private_label_authority_missing")
            relative_path = (
                binding.file.observation.relative_path
                if binding.file is not None
                else binding.record.normalized_relative_path
            )
            title = (
                binding.note.title
                if binding.note is not None
                else _lifted_note_metadata(
                    binding.file,
                    relative_path,
                    obsidian=self.obsidian_mode(root.root_id),
                )[0]
            )
            labels.append(
                RuntimeBindingLabel(
                    binding_id,
                    relative_path,
                    _bounded_label(title),
                    _destination_folder(root_name),
                )
            )
        return tuple(labels)

    async def build_receipt_labels(
        self,
        root: NotesSyncRootRecord,
        binding_ids: tuple[str, ...],
        *,
        offload: Callable[..., Awaitable[Iterable[NotesSyncBindingRecord]]],
    ) -> tuple[RuntimeReceiptLabel, ...]:
        """Label bindings for completed writes, from the store and the notes.

        task-32534 AC#3. A receipt names a write that already happened, so
        there is no plan, no observation bundle and no reviewed root to read
        -- which is exactly what :meth:`build_binding_labels` needs. This
        reads the binding rows instead, and tolerates a note that has since
        been deleted rather than refusing the whole root's receipts.
        """

        bindings = {
            binding.binding_id: binding
            for binding in await offload(self._store.list_bindings, root.root_id)
        }
        notes = self._notes(root)
        labels: list[RuntimeReceiptLabel] = []
        for binding_id in binding_ids:
            binding = bindings.get(binding_id)
            if binding is None:
                raise RuntimeError("private_label_authority_missing")
            try:
                note = await notes.observe(binding.note_id)
                title = _bounded_label(note.title)
            except NotesSyncAuthorityError as error:
                if error.reason_code != "note_missing":
                    raise
                title = "(note removed)"
            labels.append(
                RuntimeReceiptLabel(
                    binding_id,
                    binding.normalized_relative_path,
                    title,
                )
            )
        return tuple(labels)

    def executor_for(
        self,
        root: NotesSyncRootRecord,
        *,
        after_stage: Callable[[NotesSyncOperationState], None],
    ) -> NotesSyncExecutor:
        return NotesSyncExecutor(
            self._store,
            self._notes(root),
            self._filesystem(root),
            recovery_capacity_bytes=self._capacity,
            after_stage=after_stage,
        )

    def close(self) -> None:
        for filesystem in self._filesystems.values():
            filesystem.__exit__(None, None, None)
        self._filesystems.clear()
        self._observation_reuse.clear()


class NotesSyncRuntimeOwner:
    """Own root leases, reviewed reconciliation, watcher hints, and shutdown."""

    def __init__(
        self,
        *,
        store: NotesDeviceStateStore,
        migrate_legacy: Callable[[], object],
        coordinator: object | Callable[[], object],
        adapter: _RuntimeAdapter,
        watcher_factory: Callable[[Callable[[str], object]], object],
        file_notes_binding: Callable[[], object | None] = lambda: None,
        cutover_admitted: bool,
        profile_process_is_sole: bool,
        start_evidence: Callable[[], bool] | None = None,
        review_imported_notes: Callable[[], bool] | None = None,
    ) -> None:
        if type(cutover_admitted) is not bool:
            raise TypeError("cutover_admitted must be a private boolean.")
        if type(profile_process_is_sole) is not bool:
            raise TypeError("profile_process_is_sole must be a private boolean.")
        if not callable(migrate_legacy) or not callable(watcher_factory):
            raise TypeError("runtime factories must be callable.")
        if start_evidence is not None and not callable(start_evidence):
            raise TypeError("start_evidence must be callable when provided.")
        if review_imported_notes is not None and not callable(review_imported_notes):
            raise TypeError("review_imported_notes must be callable when provided.")
        self._review_imported_notes = review_imported_notes
        self._import_review_required = False
        self._producer_lifetime = ProducerLifetime()
        self._maintenance_closed = False
        self._maintenance_pending = set()
        self._maintenance_quiesce_task = None
        self._maintenance_admission_was_open = False
        self._store = store
        self._migrate_legacy = migrate_legacy
        self._coordinator_source = coordinator
        self._adapter = adapter
        self._watcher_factory = watcher_factory
        self._file_notes_binding = file_notes_binding
        self._cutover_admitted = cutover_admitted
        self._profile_process_is_sole = profile_process_is_sole
        self._start_evidence = start_evidence
        self._start_deferred = False
        self._coordinator: object | None = None
        self._watcher: object | None = None
        self._watcher_task: asyncio.Task[None] | None = None
        self._start_task: asyncio.Task[None] | None = None
        self._shutdown_task: asyncio.Task[None] | None = None
        self._hint_tasks: dict[str, asyncio.Task[None]] = {}
        self._dirty_hints: set[str] = set()
        self._active_tasks: dict[str, set[asyncio.Task[object]]] = {}
        self._leases: dict[str, object] = {}
        self._admissions: dict[str, object] = {}
        self._admission_reasons: dict[str, str] = {}
        self._blocked_roots: set[str] = set()
        self._durably_blocked_roots: set[str] = set()
        self._closed_roots: set[str] = set()
        self._reviews: dict[str, ReconciliationPlan] = {}
        self._setup_reviews: dict[str, _SetupReview] = {}
        self._root_status: dict[str, NotesSyncRootRuntimeSnapshot] = {}
        #: TASK-34000.2 fix round 1: callables told of every root status
        #: publication (``_publish``), so a surface can follow a hold the
        #: watcher produced without the user acting first.
        self._status_listeners: list[
            Callable[[NotesSyncRootRuntimeSnapshot], None]
        ] = []
        self._root_paths: dict[str, str] = {}
        #: TASK-32451: root id -> the row title ``_publish`` stamps. Filled
        #: from each root's managed folder at startup, from the typed name
        #: at setup review and activation; released with the setup
        #: authority. Never a path.
        self._root_names: dict[str, str] = {}
        self._mutation_locks: weakref.WeakValueDictionary[str, asyncio.Lock] = (
            weakref.WeakValueDictionary()
        )
        self._active_receipts: dict[
            str,
            OrderedDict[
                str,
                tuple[str, NotesSyncConflictChoice],
            ],
        ] = {}
        self._status = "starting"
        self._next_action = "wait"
        self._admission_open = False
        self._closing = False

    def _maintenance_close_admission(self):
        """Fence new root commands and hints without stopping accepted commands."""
        self._maintenance_closed = True
        self._producer_lifetime.close()

    async def _maintenance_offload(self, callback, *args, **kwargs):
        """Keep a cancelled waiter's native worker visible to maintenance."""
        task = asyncio.create_task(asyncio.to_thread(callback, *args, **kwargs))
        self._maintenance_pending.add(task)

        def finished(completed):
            self._maintenance_pending.discard(completed)
            if not completed.cancelled():
                completed.exception()

        task.add_done_callback(finished)
        return await asyncio.shield(task)

    async def _maintenance_quiesce(self):
        """Stop only the replaceable watcher and release the settled store cache."""
        self._maintenance_admission_was_open |= self._admission_open
        self._admission_open = False
        if self._watcher is not None:
            await self._watcher.stop()
        if self._watcher_task is not None:
            await asyncio.gather(self._watcher_task, return_exceptions=True)
        close_store = getattr(self._store, "close", None)
        if callable(close_store):
            from tldw_chatbook.Backup_Recovery.participants import (
                close_settled_core_cache,
            )

            return await self._maintenance_offload(
                close_settled_core_cache, self._store
            )
        return True

    async def _maintenance_drain(self, deadline):
        """Wait for admitted commands and native workers, preserving root leases."""
        if not await self._producer_lifetime.drain(deadline):
            return False
        while (
            self._hint_tasks
            or self._maintenance_pending
            or (self._start_task is not None and not self._start_task.done())
        ):
            if time.monotonic() >= deadline:
                return False
            await asyncio.sleep(min(0.01, max(0, deadline - time.monotonic())))
        if self._maintenance_quiesce_task is None or (
            self._maintenance_quiesce_task.done()
            and not self._maintenance_quiesce_task.result()
        ):
            self._maintenance_quiesce_task = asyncio.create_task(
                self._maintenance_quiesce()
            )
        try:
            return await asyncio.wait_for(
                asyncio.shield(self._maintenance_quiesce_task),
                max(0, deadline - time.monotonic()),
            )
        except TimeoutError:
            return False

    def _maintenance_resume(self):
        """Restore the same root admission and recreate its watcher after capture."""
        if self._maintenance_pending or (
            self._maintenance_quiesce_task is not None
            and not self._maintenance_quiesce_task.done()
        ):
            raise RuntimeError("runtime_work_not_settled")
        if self._maintenance_quiesce_task is not None:
            self._maintenance_quiesce_task.result()
            self._maintenance_quiesce_task = None
            if not self._closing:
                self._admission_open = self._maintenance_admission_was_open
            self._maintenance_admission_was_open = False
        self._producer_lifetime.resume()
        self._maintenance_closed = False
        if not self._closing:
            self._start_watcher()

    def _mutation_lock(self, root_id: str) -> asyncio.Lock:
        """Return the one live in-process mutation lock for a root."""

        lock = self._mutation_locks.get(root_id)
        if lock is None:
            lock = asyncio.Lock()
            self._mutation_locks[root_id] = lock
        return lock

    def snapshot(self) -> NotesSyncRuntimeSnapshot:
        """Return the current path-free UI projection.

        Each root carries ``watching`` read at THIS moment (TASK-34000.50):
        the stored publication never says whether a watcher runs, because
        the answer changes without a publication -- startup publishes every
        root before it starts the watcher, and a maintenance fence stops the
        watcher without publishing. Computed here, a row can never wear a
        healthy label over a root nothing is polling.
        """

        return NotesSyncRuntimeSnapshot(
            self._status,
            self._next_action,
            tuple(
                self._with_watching(self._root_status[key])
                for key in sorted(self._root_status)
            ),
            self._import_review_required,
        )

    def _with_watching(
        self, entry: NotesSyncRootRuntimeSnapshot
    ) -> NotesSyncRootRuntimeSnapshot:
        """Stamp the live "is this root being watched" fact onto a publication.

        True only when a watcher task is running AND the root holds a lease
        AND it is not blocked -- exactly the set the watcher polls
        (:meth:`_watchable_root_ids`). ``dataclasses.replace``, not the
        constructor: ``_publish`` stays the only construction site
        (``Tests/Architecture/test_notes_sync_snapshot_construction.py``).
        """

        watching = (
            self._watcher_running()
            and entry.root_id in self._leases
            and entry.root_id not in self._blocked_roots
        )
        if entry.watching is watching:
            return entry
        return replace(entry, watching=watching)

    def _remember_conflict_receipt(
        self,
        root_id: str,
        binding_id: str,
        operation_id: str,
        choice: NotesSyncConflictChoice,
    ) -> None:
        """Retain one current-runtime receipt, superseding the same item."""

        validate_notes_sync_opaque_id(root_id, field_name="root_id")
        validate_notes_sync_opaque_id(binding_id, field_name="binding_id")
        validate_notes_sync_opaque_id(operation_id, field_name="operation_id")
        if (
            type(choice) is not NotesSyncConflictChoice
            or choice is NotesSyncConflictChoice.SKIP
        ):
            raise TypeError("choice must be a mutating NotesSyncConflictChoice")
        receipts = self._active_receipts.setdefault(root_id, OrderedDict())
        for prior_id, (prior_binding, _prior_choice) in tuple(receipts.items()):
            if prior_binding == binding_id and prior_id != operation_id:
                receipts.pop(prior_id)
        receipts[operation_id] = (binding_id, choice)
        receipts.move_to_end(operation_id)
        while len(receipts) > 100:
            receipts.popitem(last=False)

    @producer_call
    async def active_conflict_receipts(
        self, root_id: str
    ) -> tuple[RuntimeConflictReceipt, ...]:
        """Return fresh bounded receipts retained by this process."""

        validate_notes_sync_opaque_id(root_id, field_name="root_id")
        retained = tuple(self._active_receipts.get(root_id, OrderedDict()).items())
        if not retained:
            return ()
        try:
            root = await self._maintenance_offload(self._store.get_root, root_id)
            executor = cast(
                NotesSyncExecutor,
                self._adapter.executor_for(root, after_stage=_ignore_operation_stage),
            )
        except Exception:
            executor = None
        projected: list[RuntimeConflictReceipt] = []
        for operation_id, retained_value in retained:
            projection = await self._inspect_resolution_undo(
                executor, root_id, operation_id
            )
            current = self._active_receipts.get(root_id)
            if current is None or current.get(operation_id) != retained_value:
                continue
            if projection.state == "undone" or projection.undo_reason == "Undone":
                current.pop(operation_id, None)
                continue
            _binding_id, choice = retained_value
            projected.append(
                RuntimeConflictReceipt(
                    operation_id=operation_id,
                    item_label=self._resolution_item_label(operation_id, projection),
                    choice=choice,
                    state=projection.state,
                    undo_available=projection.undo_available,
                    undo_reason=projection.undo_reason,
                )
            )
        return tuple(projected)

    def dismiss_conflict_receipt(self, root_id: str, operation_id: str) -> None:
        """Dismiss one process-local receipt without changing durable history."""

        validate_notes_sync_opaque_id(root_id, field_name="root_id")
        validate_notes_sync_opaque_id(operation_id, field_name="operation_id")
        receipts = self._active_receipts.get(root_id)
        if receipts is not None:
            receipts.pop(operation_id, None)

    @producer_call
    async def undo_resolution(
        self,
        root_id: str,
        source_operation_id: str,
    ) -> NotesSyncExecutionResult:
        """Run one durable linked Undo under the root mutation authority."""

        validate_notes_sync_opaque_id(root_id, field_name="root_id")
        validate_notes_sync_opaque_id(
            source_operation_id, field_name="source_operation_id"
        )
        task = self._admit_task(root_id)
        try:
            async with self._mutation_lock(root_id):
                root = await self._maintenance_offload(self._store.get_root, root_id)
                if root.root_id != root_id:
                    raise RuntimeError("root_authority_mismatch")
                if root.state is not NotesSyncRootState.ACTIVE:
                    raise RuntimeError("sync_root_not_active")
                self._require_authority(root_id, "write")

                def require_write(_state: object) -> None:
                    self._require_authority(root_id, "write")

                executor = cast(
                    NotesSyncExecutor,
                    self._adapter.executor_for(
                        root,
                        after_stage=require_write,
                    ),
                )
                result = await executor.undo_resolution(root_id, source_operation_id)
                self._require_authority(root_id, "write")
                if type(result) is not NotesSyncExecutionResult:
                    raise RuntimeError("invalid_execution_result")
                if result.state is NotesSyncOperationState.COMPLETED:
                    self.dismiss_conflict_receipt(root_id, source_operation_id)
                    fresh = await self._fresh_authority(root)
                    self._reviews[root_id] = fresh.plan
                    await self._publish_post_apply_status(root_id, fresh.plan)
                return result
        finally:
            self._finish_task(root_id, task)

    @producer_call
    async def resolution_history(
        self,
        root_id: str,
        *,
        limit: int = 100,
        offset: int = 0,
        now: int | None = None,
    ) -> tuple[RuntimeConflictHistoryRow, ...]:
        """Return one durable page decorated from fresh private authority."""

        current_time = time.time_ns() if now is None else now
        records = await self._maintenance_offload(
            self._store.list_resolution_history,
            root_id,
            limit=limit,
            offset=offset,
            now=current_time,
        )
        choices = {
            "resolve_keep_file": NotesSyncConflictChoice.KEEP_FILE,
            "resolve_keep_note": NotesSyncConflictChoice.KEEP_NOTE,
            "resolve_keep_both": NotesSyncConflictChoice.KEEP_BOTH,
        }
        try:
            root = await self._maintenance_offload(self._store.get_root, root_id)
            executor = cast(
                NotesSyncExecutor,
                self._adapter.executor_for(root, after_stage=_ignore_operation_stage),
            )
        except Exception:
            executor = None
        projected: list[RuntimeConflictHistoryRow] = []
        for record in records:
            fallback = self._history_fallback_projection(record, current_time)
            projection = await self._inspect_resolution_undo(
                executor,
                root_id,
                record.operation_id,
                now=current_time,
                fallback=fallback,
            )
            projected.append(
                RuntimeConflictHistoryRow(
                    operation_id=record.operation_id,
                    item_label=self._resolution_item_label(
                        record.operation_id, projection
                    ),
                    choice=choices[record.kind],
                    state=projection.state,
                    completed_at=(
                        self._history_timestamp(record.completed_at)
                        if record.completed_at is not None
                        else None
                    ),
                    updated_at=self._history_timestamp(record.updated_at),
                    undo_available=projection.undo_available,
                    undo_reason=projection.undo_reason,
                )
            )
        return tuple(projected)

    async def _inspect_resolution_undo(
        self,
        executor: NotesSyncExecutor | None,
        root_id: str,
        operation_id: str,
        *,
        now: int | None = None,
        fallback: NotesSyncUndoProjection | None = None,
    ) -> NotesSyncUndoProjection:
        if executor is not None:
            try:
                projection = await executor.inspect_resolution_undo(
                    root_id, operation_id, now=now
                )
                if isinstance(projection, NotesSyncUndoProjection):
                    return projection
                return NotesSyncUndoProjection(
                    projection.undo_available,
                    projection.undo_reason,
                    projection.state,
                    projection.note_title,
                    projection.relative_path,
                )
            except Exception as error:
                _log_bounded_failure("undo projection", error)
        return fallback or NotesSyncUndoProjection(
            False,
            "Unavailable",
            "unavailable",
            None,
            None,
        )

    @staticmethod
    def _history_fallback_projection(
        record: NotesSyncResolutionHistoryRecord, current_time: int
    ) -> NotesSyncUndoProjection:
        if record.undone:
            return NotesSyncUndoProjection(False, "Undone", "undone", None, None)
        if record.undo_state is not None:
            return NotesSyncUndoProjection(
                False,
                (
                    "Changed since resolution"
                    if record.undo_reason_code == "changed_since_resolution"
                    else "Unavailable"
                ),
                record.undo_state.value,
                None,
                None,
            )
        if (
            record.recovery_expires_at is None
            or record.recovery_expires_at <= current_time
        ):
            return NotesSyncUndoProjection(
                False, "Undo expired", record.state.value, None, None
            )
        return NotesSyncUndoProjection(
            False,
            "Unavailable",
            record.state.value,
            None,
            None,
        )

    @staticmethod
    def _resolution_item_label(
        operation_id: str, projection: NotesSyncUndoProjection
    ) -> str:
        title = (
            " ".join(projection.note_title.split())
            if type(projection.note_title) is str
            else ""
        )
        try:
            relative_path = (
                normalize_notes_sync_relative_path(projection.relative_path)
                if projection.relative_path is not None
                else ""
            )
        except (TypeError, ValueError):
            relative_path = ""
        label = " — ".join(value for value in (title, relative_path) if value)
        return label[:_DISPLAY_LABEL_MAX_CHARS] or operation_id[:8]

    @staticmethod
    def _history_timestamp(value: int) -> str:
        return datetime.fromtimestamp(value / 1_000_000_000, UTC).isoformat()

    @producer_call
    async def start(self, *, force: bool = False) -> None:
        """Initialize once and remain inert unless both cutover gates match.

        TASK-21112: when a ``start_evidence`` probe was supplied and reports
        no configured lasting sync, the start defers inert (status
        ``not_configured``) without opening — or creating — the state
        database. ``force=True`` re-arms exactly one full start after such a
        deferral; it is how first-time setup brings the machinery up at
        runtime. A completed non-deferred start is never re-run.
        """

        while True:
            if self._start_task is None:
                self._start_task = asyncio.create_task(
                    self._start_once(force=force), name="notes_sync_runtime_start"
                )
            task = self._start_task
            await asyncio.shield(task)
            if not force or self._closing:
                return
            if self._start_deferred:
                # Deferred boot start: re-arm one full start.
                if self._start_task is task:
                    self._start_task = None
                continue
            if self._start_task is not task:
                # A concurrent forced caller re-armed; await its start too.
                continue
            return

    async def _start_once(self, *, force: bool = False) -> None:
        self._start_deferred = False
        if not force and self._start_evidence is not None:
            try:
                configured = bool(await self._maintenance_offload(self._start_evidence))
            except Exception:
                # Fail open: a broken probe must never silently disable a
                # configured user's sync. Starting is the safe direction.
                configured = True
            if not configured:
                self._start_deferred = True
                self._status = "not_configured"
                self._next_action = "none"
                return
        try:
            await self._maintenance_offload(self._store.initialize)
            marker = await self._maintenance_offload(
                self._store.get_setting, "cutover_marker"
            )
        except Exception as error:
            _log_bounded_failure("store initialization", error)
            self._status = "failed"
            self._next_action = "review_settings"
            return
        if self._closing:
            return
        if marker is not None and marker.value != CUTOVER_MARKER:
            self._status = "awaiting_cutover"
            self._next_action = "finish_upgrade"
            return
        existing_marker = marker is not None
        if marker is None:
            try:
                await self._maintenance_offload(self._migrate_legacy)
                if not self._cutover_admitted:
                    self._status = "awaiting_cutover"
                    self._next_action = "finish_upgrade"
                    return
                marker = NotesSyncStoreSetting("cutover_marker", CUTOVER_MARKER)
                await self._maintenance_offload(
                    self._store.set_setting,
                    marker,
                )
            except Exception as error:
                _log_bounded_failure("legacy migration", error)
                self._status = "failed"
                self._next_action = "review_settings"
                return
        if not self._cutover_admitted or marker is None:
            self._status = "awaiting_cutover"
            self._next_action = "finish_upgrade"
            return
        if not self._profile_process_is_sole:
            self._status = "awaiting_cutover"
            self._next_action = "close_other_process_and_restart"
            return

        if self._closing:
            return
        if existing_marker and self._review_imported_notes is not None:
            try:
                warning = await self._maintenance_offload(self._review_imported_notes)
                if type(warning) is not bool:
                    raise TypeError("import review must return a boolean")
                self._import_review_required = warning
            except Exception as error:  # noqa: BLE001 - refusal must preserve existing sync roots
                _log_bounded_failure("import candidate review", error)
                self._import_review_required = True
            if self._closing:
                return

        try:
            self._coordinator = (
                self._coordinator_source()
                if callable(self._coordinator_source)
                else self._coordinator_source
            )
            roots = await self._load_roots()
            self._root_paths = {
                root_id: root.canonical_path for root_id, root in roots.items()
            }
            await self._load_root_names(roots)
            incomplete_operations = await self._maintenance_offload(
                self._store.list_incomplete_operations
            )
        except Exception as error:
            _log_bounded_failure("root load", error)
            self._status = "failed"
            self._next_action = "review_settings"
            return
        try:
            incomplete_root_ids = {
                operation.root_id for operation in incomplete_operations
            }
            for root in roots.values():
                blocked = _DURABLE_BLOCKED_STATUS.get(root.last_status_code or "")
                if root.state is not NotesSyncRootState.ACTIVE or blocked is None:
                    continue
                self._durably_blocked_roots.add(root.root_id)
                if root.root_id in incomplete_root_ids:
                    continue
                self._blocked_roots.add(root.root_id)
                await self._publish(root.root_id, *blocked)
            await self._resume_incomplete(roots, incomplete_operations)
        except Exception as error:
            _log_bounded_failure("incomplete-operation resume", error)
            self._status = "failed"
            self._next_action = "review_settings"
            return
        for root in roots.values():
            if self._closing:
                break
            if root.state is NotesSyncRootState.PAUSED:
                durable = _DURABLE_BLOCKED_STATUS.get(root.last_status_code or "")
                if durable is not None:
                    self._blocked_roots.add(root.root_id)
                    self._durably_blocked_roots.add(root.root_id)
                    await self._publish(root.root_id, *durable, persist=False)
                elif root.last_status_code == "migration_review_required":
                    await self._publish(
                        root.root_id,
                        "needs_attention",
                        "review_migration",
                        persist=False,
                    )
                else:
                    await self._publish(root.root_id, "paused", "resume_sync")
                continue
            if root.state is not NotesSyncRootState.ACTIVE:
                continue
            if root.root_id in self._blocked_roots:
                continue
            if not await self._ensure_lease(root):
                continue
            try:
                await self._reconcile(root, automatic=True)
            except Exception:
                self._blocked_roots.add(root.root_id)
                await self._publish(root.root_id, "failed", "review_changes")

        self._status = "active"
        self._next_action = "sync_now"
        self._admission_open = True
        if self._closing:
            self._admission_open = False
            return
        self._start_watcher()
        # Final review 1 (Important 1): a root whose startup pass hit the
        # ``_SOURCE_MOVED_REPLANS`` bound set its dirty mark and handed the
        # rest to :meth:`schedule_hint`, which refused it -- admission was
        # closed and the runtime still ``starting`` -- and every save's own
        # ``note_changed`` was refused the same way, so nothing carried the
        # newest text until the user's next save. Re-schedule every root
        # still marked, now that admission is open and the watcher runs. The
        # method's own gates skip a root that is blocked, paused or unleased;
        # its mark stays for whichever pass next runs for it.
        for root_id in tuple(self._dirty_hints):
            self.schedule_hint(root_id)

    def _watch_lease(self, root_id: str, *, persisted: bool) -> None:
        """Start the watcher for a lease taken after start (TASK-34000.50).

        Startup starts the watcher once, after its loop (admission is still
        closed while it runs, so this is a no-op there). A lease acquired
        LATER -- Review on a folder held at startup, Recovery, the released
        pass, Resume, a migration activation -- used to leave the root leased
        and healthy with nothing polling it, because only Check changes
        called :meth:`_start_watcher`. Enforced here, at the one place leases
        are made, the invariant is "a persisted root leased under open
        admission has a running watcher", whoever took the lease.

        Only a NEW lease starts one. A root already leased is either watched
        (startup starts the watcher for every lease it took) or the runtime
        is ``failed`` because its watcher died -- and a dead watcher is
        restarted only by a Check changes whose check succeeds
        (:meth:`request_sync_now`, which also resets the runtime status;
        pinned by ``test_failed_sync_now_check_does_not_restart_the_watcher``),
        so this also declines unless the runtime is ``active``: under
        ``failed`` no hint is admitted anyway (:meth:`schedule_hint`) and the
        rows already read "⚠ Sync stopped · Next: Check changes".

        Not for a provisional lease (``persisted`` False: a setup review's
        folder, which the store has never seen and a hint could only fail
        on -- activation starts the watcher itself once the root exists), and
        never for a root Pause is closing: its late lease is about to be
        released, and :meth:`_resume_root` re-leases it when it comes back.
        :meth:`_start_watcher` keeps its own guards (closing, maintenance
        fence, admission, idempotent while a watcher task runs).
        """

        if (
            not persisted
            or self._status != "active"
            or root_id in self._closed_roots
        ):
            return
        self._start_watcher()

    def _start_watcher(self) -> None:
        if (
            self._closing
            or self._maintenance_closed
            or not self._admission_open
            or not self._leases
        ):
            return
        if self._watcher_task is not None and not self._watcher_task.done():
            return
        self._watcher = self._watcher_factory(self.schedule_hint)
        self._watcher_task = asyncio.create_task(
            self._watcher.run(), name="notes_sync_watcher"
        )
        self._watcher_task.add_done_callback(self._watcher_finished)
        # TASK-34000.50: the rows read ``watching`` live, but they are redrawn
        # on publications. A watcher starting is not one (a fence lifting,
        # the startup loop's roots), so re-announce every root's last
        # publication: a row that read "⚠ Sync stopped" while nothing ran is
        # re-projected without a user action. Listeners publish only on a
        # change, so this never loops.
        for root_id in sorted(self._root_status):
            self._notify_status_listeners(self._root_status[root_id])

    def _watcher_finished(self, task: asyncio.Task[None]) -> None:
        if task.cancelled():
            return
        task.exception()
        if task is not self._watcher_task:
            # TASK-34000.50 fix round 1 (review Minor 1): this callback is
            # queued with ``call_soon`` when the task ends and can run AFTER
            # ``_start_watcher`` replaced the task (a lease landing from a
            # worker thread sits ahead of it in the ready queue). A stale
            # callback marked the runtime failed with a live watcher: every
            # row read "Sync stopped" and every hint was refused until Check
            # changes. Only the CURRENT watcher's end is a runtime failure.
            return
        if self._admission_open:
            self._status = "failed"
            self._next_action = "sync_now"

    async def _load_root_names(self, roots: Mapping[str, NotesSyncRootRecord]) -> None:
        """Name every loaded root before anything is published for it.

        TASK-32451. The adapter reads the name from the root's managed
        folder; a fake without ``root_display_name`` (two test adapters),
        a root without a folder, or a read that fails all land on the
        honest fallback for what the root IS. A name failure is logged by
        class only and never fails the runtime -- the rows keep their
        status; only the title is a fallback.
        """

        resolve = getattr(self._adapter, "root_display_name", None)
        for root_id, root in roots.items():
            name = ""
            read_failed = not callable(resolve)
            if callable(resolve):
                try:
                    name = _bounded_root_label(await resolve(root))
                except Exception as error:
                    _log_bounded_failure("root name", error)
                    read_failed = True
            self._root_names[root_id] = name or _fallback_root_display_name(
                root, read_failed=read_failed
            )

    async def _load_roots(self) -> dict[str, NotesSyncRootRecord]:
        summaries = await self._maintenance_offload(self._store.list_root_summaries)
        roots: dict[str, NotesSyncRootRecord] = {}
        for summary in summaries:
            if summary.state is NotesSyncRootState.DISCONNECTED:
                continue
            roots[summary.root_id] = await self._maintenance_offload(
                self._store.get_root, summary.root_id
            )
        return roots

    async def _ensure_lease(
        self, root: NotesSyncRootRecord, *, persist: bool = True
    ) -> bool:
        """Admit one root, recording the refusal reason when it is refused.

        ``persist`` is False for a root the store has never seen (a setup
        review, or the activation of one): publishing a status for it would
        raise ``NotesDeviceStateError`` from the store and destroy the named
        refusal this returns (TASK-32243).
        """

        existing = self._leases.get(root.root_id)
        if existing is not None and getattr(existing, "authoritative", False):
            self._admission_reasons.pop(root.root_id, None)
            return True
        assert self._coordinator is not None
        admission = await self._maintenance_offload(
            self._coordinator.try_acquire,
            root.canonical_path,
            lasting_roots=tuple(
                path
                for root_id, path in self._root_paths.items()
                if root_id != root.root_id
            ),
            file_notes_binding=self._file_notes_binding(),
        )
        if admission.state is RootAdmissionState.OWNER:
            self._leases[root.root_id] = admission.require_authority("plan")
            self._admissions[root.root_id] = admission
            self._admission_reasons.pop(root.root_id, None)
            if root.root_id not in self._durably_blocked_roots:
                self._blocked_roots.discard(root.root_id)
            self._watch_lease(root.root_id, persisted=persist)
            return True
        status, action = {
            RootAdmissionState.PASSIVE: ("passive", "open_active_process"),
            RootAdmissionState.OFFLINE: ("offline", "reconnect_folder"),
            RootAdmissionState.REJECTED: ("unsupported", "review_settings"),
        }[admission.state]
        if admission.reason_code:
            self._admission_reasons[root.root_id] = admission.reason_code
        await self._publish(root.root_id, status, action, persist=persist)
        return False

    def _refuse_lease(self, root_id: str) -> NotesSyncRootRefused:
        """Name the refusal the last :meth:`_ensure_lease` recorded."""

        return NotesSyncRootRefused(
            "root_lease_unavailable",
            reason_code=self._admission_reasons.pop(root_id, None),
        )

    def _release_observation(
        self,
        observations: ReconciliationInput | None,
        observation_token: str | None,
    ) -> None:
        """Retire this pass's bundle even if off-loop token or planning failed."""
        release = getattr(self._adapter, "release_observation", None)
        if observations is not None and callable(release):
            # A cancelled to_thread call may finish without delivering its
            # token. Cleanup cannot await again: derive just this bundle's
            # token synchronously on that exceptional path.
            release(
                observation_token
                if observation_token is not None
                else _observation_token(observations)
            )

    async def _fresh_authority(self, root: NotesSyncRootRecord) -> _FreshAuthority:
        self._require_authority(root.root_id, "plan")
        observations = await self._adapter.observe_root(root)
        plan: ReconciliationPlan | None = None
        try:
            # B11: planning is pure CPU over the whole binding set -- keep it
            # off the event loop like every other stage of the pass.
            plan = await asyncio.to_thread(plan_reconciliation, observations)
            self._require_authority(root.root_id, "plan")
            if observations.root_id != root.root_id:
                raise RuntimeError("root_observation_mismatch")
            if observations.direction is not root.direction:
                raise RuntimeError("root_direction_changed")
            requests: dict[str, object] = {}
            if not plan.attention and not plan.skips and not plan.deletion_groups:
                for action in plan.safe_actions:
                    if action.kind in _EXECUTABLE_ACTIONS:
                        self._require_authority(root.root_id, "write")
                        requests[
                            action.action_id
                        ] = await self._adapter.build_execution_request(
                            root, observations, plan, action
                        )
                        self._require_authority(root.root_id, "write")
            return _FreshAuthority(observations, plan, MappingProxyType(requests))
        finally:
            self._release_observation(
                observations, plan.observation_token if plan is not None else None
            )

    async def _reconcile(
        self,
        root: NotesSyncRootRecord,
        *,
        automatic: bool,
    ) -> ReconciliationPlan:
        if automatic:
            lock = self._mutation_lock(root.root_id)
            async with lock:
                return await self._reconcile_locked(root, automatic=True)
        return await self._reconcile_locked(root, automatic=False)

    async def _reconcile_locked(
        self,
        root: NotesSyncRootRecord,
        *,
        automatic: bool,
    ) -> ReconciliationPlan:
        lease = self._leases.get(root.root_id)
        if lease is None or not getattr(lease, "authoritative", False):
            raise RuntimeError("root_lease_required")
        # TASK-34000.51: an automatic pass whose ``update_file`` was fenced
        # only because the note moved on re-plans here, inside the same lock,
        # at most ``_SOURCE_MOVED_REPLANS`` times. Every re-plan is the
        # ordinary automatic pass with its ordinary gates (direction,
        # attention, ``_blocked_plan_status``), so a change that meanwhile
        # became two-sided is a conflict review on the very next plan.
        replans = 0
        while True:
            authority = await self._fresh_authority(root)
            plan = authority.plan
            self._reviews[root.root_id] = plan
            blocked = self._blocked_plan_status(plan)
            if blocked is not None:
                self._blocked_roots.add(root.root_id)
                await self._publish(root.root_id, *blocked)
                return plan
            selected = tuple(
                action
                for action in plan.safe_actions
                if action.kind
                in (_AUTOMATIC_ACTIONS if automatic else _EXECUTABLE_ACTIONS)
            )
            if automatic and any(
                getattr(authority.requests[action.action_id], "direction_override", None)
                is not None
                for action in selected
            ):
                self._blocked_roots.add(root.root_id)
                await self._publish(root.root_id, "needs_attention", "review_changes")
                return plan
            if automatic and selected:
                outcome = await self._execute_locked(
                    root, authority, selected, settle_source_moved=True
                )
                if not outcome.replan or self._closing:
                    return plan
                if replans < _SOURCE_MOVED_REPLANS:
                    replans += 1
                    continue
                # The bound: the note is still moving. Leave the root
                # unblocked with its dirty mark set -- ``_run_hint``'s loop
                # re-plans for it, and a caller that does not loop (Recovery's
                # settled pass, the released pass) hands it to a hint. The
                # last settle proved what is on disk; the newer note is a
                # change a check carries, which is what the row says.
                self._dirty_hints.add(root.root_id)
                await self._publish(root.root_id, "changes_available", "sync_now")
                self.schedule_hint(root.root_id)
                return plan
            if selected:
                await self._publish(root.root_id, "changes_available", "review_changes")
            else:
                await self._publish(root.root_id, "up_to_date", "sync_now")
            return plan

    @staticmethod
    def _blocked_plan_status(
        plan: ReconciliationPlan,
    ) -> tuple[str, str] | None:
        if plan.attention or plan.deletion_groups or plan.managed_placement_effects:
            return "needs_attention", "review_changes"
        if plan.skips:
            reason = plan.skips[0].reason_code
            if reason == "root_offline":
                return "offline", "reconnect_folder"
            return "unsupported", "review_settings"
        return None

    async def _publish_post_apply_status(
        self,
        root_id: str,
        plan: ReconciliationPlan,
    ) -> bool:
        """Publish one freshly observed post-mutation plan classification."""

        blocked = self._blocked_plan_status(plan)
        if blocked is not None:
            self._blocked_roots.add(root_id)
            await self._publish(root_id, *blocked)
            return True
        self._blocked_roots.discard(root_id)
        if any(action.kind in _EXECUTABLE_ACTIONS for action in plan.safe_actions):
            await self._publish(root_id, "changes_available", "review_changes")
        else:
            await self._publish(root_id, "up_to_date", "sync_now")
        return False

    async def _review_candidate(self, root: NotesSyncRootRecord) -> ReconciliationPlan:
        """Build a complete mutation-free plan for a pending or migrated root."""

        if root.note_scope_id != ScopeType.LOCAL_NOTE.value:
            await self._publish(root.root_id, "unsupported", "review_settings")
            raise RuntimeError("noncanonical_note_scope")
        self._require_authority(root.root_id, "plan")
        observations = await self._adapter.observe_root(root)
        plan: ReconciliationPlan | None = None
        try:
            # B11: keep the pass's single planning call off the event loop.
            plan = await asyncio.to_thread(plan_reconciliation, observations)
            self._require_authority(root.root_id, "plan")
            if observations.root_id != root.root_id:
                raise RuntimeError("root_observation_mismatch")
            if observations.direction is not root.direction:
                raise RuntimeError("root_direction_changed")
            return plan
        finally:
            self._release_observation(
                observations, plan.observation_token if plan is not None else None
            )

    @producer_call
    async def review_setup(self, setup: NotesSyncRootSetup) -> ReconciliationPlan:
        """Review a new local root without persisting root or note/file changes."""

        if type(setup) is not NotesSyncRootSetup:
            raise TypeError("setup must be a NotesSyncRootSetup")
        if setup.note_scope_id != ScopeType.LOCAL_NOTE.value:
            raise ValueError("setup note scope must be local_note")
        # TASK-21112: setting up the first root is explicit feature use, so a
        # boot-deferred (unconfigured) runtime is brought up here on demand.
        # For an already-started runtime this awaits the memoized start task
        # and has no side effects.
        await self.start(force=True)
        self._require_cutover("setup-review")
        matching_root_id = next(
            (
                root_id
                for root_id, review in self._setup_reviews.items()
                if review.setup == setup
            ),
            None,
        )
        for root_id in tuple(self._setup_reviews):
            if root_id != matching_root_id:
                await self.abandon_setup(root_id)
        root_id = matching_root_id or str(uuid4())
        task = self._register_task(root_id)
        try:
            root = NotesSyncRootRecord(
                root_id=root_id,
                note_scope_id=setup.note_scope_id,
                logical_folder_id=None,
                canonical_path=setup.canonical_path,
                direction=setup.direction,
                state=NotesSyncRootState.PENDING,
            )
            self._root_paths[root_id] = setup.canonical_path
            # TASK-32451: a status published during this review (a refused
            # lease, attention) is titled with the name the user just typed.
            self._root_names[root_id] = _bounded_root_label(setup.display_name)
            # task-32535: the pass runs during this review, so the flag has
            # to be known before the folder is observed.
            self._adapter.remember_obsidian_mode(root_id, setup.obsidian_mode)
            # TASK-32243: one release for every failure. The lease refusal used
            # to skip this, leaking `_root_paths` and rejecting the same folder
            # as `lasting_root_overlap` for the rest of the session.
            try:
                if matching_root_id is None and not await self._ensure_lease(
                    root, persist=False
                ):
                    raise self._refuse_lease(root_id)
                plan = await self._review_candidate(root)
            except BaseException:
                # BaseException, not Exception: a cancelled Check used to skip
                # this and leak both `_root_paths` and the coordinator lease,
                # so the lock file stayed held and the folder was refused
                # `passive_process` for the rest of the session. The release
                # awaits safely here -- cancellation is delivered once, at the
                # await it interrupted, not again inside the handler.
                await self._release_setup_authority(root_id)
                raise
            self._setup_reviews[root_id] = _SetupReview(setup, plan)
            return plan
        finally:
            self._finish_task(root_id, task)

    @producer_call
    async def abandon_setup(self, root_id: str) -> None:
        """Release one unpersisted setup review and its provisional lease."""

        validate_notes_sync_opaque_id(root_id, field_name="root_id")
        if root_id not in self._setup_reviews:
            return
        await self._release_setup_authority(root_id)

    async def _release_setup_authority(self, root_id: str) -> None:
        """Forget every provisional setup owner, even before a review exists."""

        lease = self._leases.get(root_id)
        if lease is not None and self._coordinator is not None:
            await self._maintenance_offload(
                self._coordinator.close_admission, lease, lambda: None
            )
        self._leases.pop(root_id, None)
        self._admissions.pop(root_id, None)
        self._admission_reasons.pop(root_id, None)
        self._setup_reviews.pop(root_id, None)
        self._root_paths.pop(root_id, None)
        self._root_names.pop(root_id, None)
        self._root_status.pop(root_id, None)

    async def _retire_failed_setup(self, root_id: str) -> None:
        """Retire a persisted setup after proving no folder authority remains."""

        await self._maintenance_offload(
            self._store.transition_root,
            root_id,
            NotesSyncRootState.DISCONNECTED,
        )
        await self._release_setup_authority(root_id)
        self._blocked_roots.discard(root_id)
        self._durably_blocked_roots.discard(root_id)

    @producer_call
    async def check_root(self, root_id: str) -> ReconciliationPlan:
        """Perform one fresh, mutation-free complete reconciliation."""

        task = self._admit_task(root_id)
        try:
            root = await self._maintenance_offload(self._store.get_root, root_id)
            migration_candidate = (
                root.state is NotesSyncRootState.PAUSED
                and root.last_status_code == "migration_review_required"
            )
            if root.state is not NotesSyncRootState.ACTIVE and not migration_candidate:
                await self._publish(root_id, "paused", "resume_sync")
                raise RuntimeError("sync_root_not_active")
            if not await self._ensure_lease(root):
                raise self._refuse_lease(root_id)
            incomplete = await self._maintenance_offload(
                self._store.list_incomplete_operations
            )
            root_operations = tuple(
                operation for operation in incomplete if operation.root_id == root_id
            )
            if root_operations:
                operation = next(
                    (
                        item
                        for item in root_operations
                        if item.state is NotesSyncOperationState.NEEDS_ATTENTION
                    ),
                    root_operations[0],
                )
                await self._classify_incomplete_block(
                    root, operation, block_pending=True
                )
                raise RuntimeError("sync_recovery_unresolved")
            self._blocked_roots.discard(root_id)
            self._durably_blocked_roots.discard(root_id)
            try:
                plan = await (
                    self._review_candidate(root)
                    if migration_candidate
                    else self._reconcile(root, automatic=False)
                )
                if migration_candidate:
                    self._reviews[root_id] = plan
                    await self._publish(
                        root_id,
                        "changes_available",
                        "apply_reviewed",
                        persist=False,
                    )
                return plan
            except Exception:
                self._blocked_roots.add(root_id)
                self._durably_blocked_roots.add(root_id)
                await self._publish(root_id, "failed", "review_changes")
                raise
        finally:
            self._finish_task(root_id, task)

    @producer_call
    async def request_sync_now(self, root_id: str) -> ReconciliationPlan:
        """Alias for a fresh mutation-free manual review check."""

        plan = await self.check_root(root_id)
        if root_id not in self._blocked_roots:
            if self._status == "failed":
                self._status = "active"
                self._next_action = "sync_now"
            self._start_watcher()
        return plan

    @producer_call
    async def conflict_labels(
        self,
        root_id: str,
        observation_token: str,
    ) -> tuple[RuntimeConflictLabel, ...]:
        """Return exact bounded labels under current reviewed authority."""

        validate_notes_sync_opaque_id(root_id, field_name="root_id")
        task = self._admit_task(root_id)
        observed_token: str | None = None
        observations: ReconciliationInput | None = None
        try:
            setup_review = self._setup_reviews.get(root_id)
            reviewed = (
                setup_review.plan
                if setup_review is not None
                else self._reviews.get(root_id)
            )
            if reviewed is None or reviewed.observation_token != observation_token:
                raise ValueError("stale_review")
            if setup_review is not None:
                setup = setup_review.setup
                root = NotesSyncRootRecord(
                    root_id=root_id,
                    note_scope_id=setup.note_scope_id,
                    logical_folder_id=None,
                    canonical_path=setup.canonical_path,
                    direction=setup.direction,
                    state=NotesSyncRootState.PENDING,
                )
            else:
                root = await self._maintenance_offload(self._store.get_root, root_id)
                if root.state is not NotesSyncRootState.ACTIVE:
                    raise RuntimeError("sync_root_not_active")
            if root.root_id != root_id:
                raise RuntimeError("root_authority_mismatch")
            self._require_authority(root_id, "plan")
            observations = await self._adapter.observe_root(root)
            # B11: derive the release token from the observations themselves
            # (a plan that lies about its own token must still release the
            # bundle its observations registered) and keep both the hashing
            # and the pass's planning off the event loop.
            observed_token = await asyncio.to_thread(_observation_token, observations)
            plan = await asyncio.to_thread(plan_reconciliation, observations)
            self._require_authority(root_id, "plan")
            if observations.root_id != root_id or plan.root_id != root_id:
                raise RuntimeError("root_observation_mismatch")
            if observations.direction is not root.direction:
                raise RuntimeError("root_direction_changed")
            if plan.observation_token != observation_token or plan != reviewed:
                raise ValueError("stale_review")
            eligible = self._eligible_conflicts(plan)
            binding_ids = tuple(sorted(eligible))
            labels = await self._adapter.build_conflict_labels(root, plan, binding_ids)
            if (
                type(labels) is not tuple
                or any(type(label) is not RuntimeConflictLabel for label in labels)
                or tuple(label.binding_id for label in labels) != binding_ids
            ):
                raise RuntimeError("invalid_conflict_label_projection")
            return labels
        finally:
            self._release_observation(observations, observed_token)
            self._finish_task(root_id, task)

    @producer_call
    async def binding_labels(
        self,
        root_id: str,
        binding_ids: tuple[str, ...],
    ) -> tuple[RuntimeBindingLabel, ...]:
        """Name reviewed bindings by path and folder under current review authority.

        Like :meth:`conflict_labels`, the folder is re-observed and the plan
        must still equal the reviewed one -- a label for a file that changed
        since the check is refused as ``stale_review``, never guessed.
        """

        validate_notes_sync_opaque_id(root_id, field_name="root_id")
        if type(binding_ids) is not tuple:
            raise TypeError("binding_ids must be a tuple")
        for binding_id in binding_ids:
            validate_notes_sync_opaque_id(binding_id, field_name="binding_id")
        task = self._admit_task(root_id)
        observed_token: str | None = None
        observations: ReconciliationInput | None = None
        try:
            setup_review = self._setup_reviews.get(root_id)
            reviewed = (
                setup_review.plan
                if setup_review is not None
                else self._reviews.get(root_id)
            )
            if reviewed is None:
                raise ValueError("stale_review")
            root_name: str | None = None
            if setup_review is not None:
                setup = setup_review.setup
                root = NotesSyncRootRecord(
                    root_id=root_id,
                    note_scope_id=setup.note_scope_id,
                    logical_folder_id=None,
                    canonical_path=setup.canonical_path,
                    direction=setup.direction,
                    state=NotesSyncRootState.PENDING,
                )
                root_name = setup.display_name
            else:
                root = await self._maintenance_offload(self._store.get_root, root_id)
                if root.state is not NotesSyncRootState.ACTIVE and not (
                    root.state is NotesSyncRootState.PAUSED
                    and root.last_status_code == "migration_review_required"
                ):
                    raise RuntimeError("sync_root_not_active")
            if root.root_id != root_id:
                raise RuntimeError("root_authority_mismatch")
            self._require_authority(root_id, "plan")
            observations = await self._adapter.observe_root(root)
            # B11: derive the release token from the observations themselves
            # (a plan that lies about its own token must still release the
            # bundle its observations registered) and keep both the hashing
            # and the pass's planning off the event loop.
            observed_token = await asyncio.to_thread(_observation_token, observations)
            plan = await asyncio.to_thread(plan_reconciliation, observations)
            self._require_authority(root_id, "plan")
            if observations.root_id != root_id or plan.root_id != root_id:
                raise RuntimeError("root_observation_mismatch")
            if observations.direction is not root.direction:
                raise RuntimeError("root_direction_changed")
            if plan != reviewed:
                raise ValueError("stale_review")
            labels = await self._adapter.build_binding_labels(
                root, plan, binding_ids, root_name=root_name
            )
            if (
                type(labels) is not tuple
                or any(type(label) is not RuntimeBindingLabel for label in labels)
                or tuple(label.binding_id for label in labels) != binding_ids
            ):
                raise RuntimeError("invalid_binding_label_projection")
            return labels
        finally:
            self._release_observation(observations, observed_token)
            self._finish_task(root_id, task)

    async def _read_receipt_labels(
        self, root_id: str, binding_ids: tuple[str, ...]
    ) -> tuple[RuntimeReceiptLabel, ...]:
        """Project labels within the public receipt request's admitted lifetime."""

        root = await self._maintenance_offload(self._store.get_root, root_id)
        if root.root_id != root_id:
            raise RuntimeError("root_authority_mismatch")
        return await self._adapter.build_receipt_labels(
            root, binding_ids, offload=self._maintenance_offload
        )

    @producer_call
    async def write_receipts(
        self, root_id: str, *, limit: int = 20
    ) -> tuple[RuntimeWriteReceipt, ...]:
        """Return one root's newest completed writes, labelled (task-32534 AC#3)."""

        validate_notes_sync_opaque_id(root_id, field_name="root_id")
        if type(limit) is not int or not 1 <= limit <= 100:
            raise ValueError("limit must be between 1 and 100")
        # Paused roots retain their history; global maintenance still fences
        # this whole read, including an empty completed-operation history.
        self._require_cutover(root_id)
        task = self._register_task(root_id)
        try:
            completed = await self._maintenance_offload(
                self._store.list_completed_operations, root_id, limit=limit
            )
            binding_ids = tuple(
                dict.fromkeys(
                    operation.binding_id
                    for operation in completed
                    if operation.binding_id is not None
                )
            )
            labels = {
                label.binding_id: label
                for label in (
                    await self._read_receipt_labels(root_id, binding_ids)
                    if binding_ids
                    else ()
                )
            }
            return tuple(
                RuntimeWriteReceipt(
                    operation.operation_id,
                    operation.kind,
                    operation.completed_at,
                    labels[operation.binding_id].relative_path,
                    labels[operation.binding_id].note_title,
                )
                for operation in completed
                if operation.binding_id in labels
            )
        finally:
            self._finish_task(root_id, task)

    @producer_call
    async def compare_conflict(
        self,
        root_id: str,
        observation_token: str,
        binding_id: str,
    ) -> ConflictComparison:
        """Return one bounded comparison under exact fresh planning authority."""

        task = self._admit_task(root_id)
        plan: ReconciliationPlan | None = None
        observed_token: str | None = None
        observations: ReconciliationInput | None = None
        try:
            reviewed = self._reviews.get(root_id)
            if reviewed is None or reviewed.observation_token != observation_token:
                raise ValueError("stale_review")
            root = await self._maintenance_offload(self._store.get_root, root_id)
            if root.root_id != root_id:
                raise RuntimeError("root_authority_mismatch")
            if root.state is not NotesSyncRootState.ACTIVE:
                raise RuntimeError("sync_root_not_active")
            self._require_authority(root_id, "plan")
            observations = await self._adapter.observe_root(root)
            # B11: derive the release token from the observations themselves
            # (a plan that lies about its own token must still release the
            # bundle its observations registered) and keep both the hashing
            # and the pass's planning off the event loop.
            observed_token = await asyncio.to_thread(_observation_token, observations)
            plan = await asyncio.to_thread(plan_reconciliation, observations)
            self._require_authority(root_id, "plan")
            if observations.root_id != root_id or plan.root_id != root_id:
                raise RuntimeError("root_observation_mismatch")
            if observations.direction is not root.direction:
                raise RuntimeError("root_direction_changed")
            if plan.observation_token != observation_token:
                raise ValueError("stale_review")
            if plan != reviewed:
                raise ValueError("stale_review")
            managed = {effect.binding_id for effect in plan.managed_placement_effects}
            matches = tuple(
                attention
                for attention in plan.attention
                if attention.kind is ReconciliationAttentionKind.CONFLICT
                and attention.binding_id == binding_id
                and eligible_conflict_reason(
                    attention.reason_code,
                    managed=binding_id in managed,
                )
            )
            if len(matches) != 1:
                raise ValueError("comparison_binding_mismatch")
            return await self._adapter.build_conflict_comparison(
                root,
                plan,
                binding_id,
            )
        finally:
            self._release_observation(observations, observed_token)
            self._finish_task(root_id, task)

    @producer_call
    async def apply_reviewed(
        self,
        root_id: str,
        observation_token: str,
        safe_action_ids: tuple[str, ...],
        selections: tuple[ConflictSelection, ...] = (),
    ) -> ConflictApplyResult:
        """Apply safe work plus an exact reviewed conflict subset."""

        task = self._admit_task(root_id)
        try:
            reviewed = self._reviews.get(root_id)
            if reviewed is None or reviewed.observation_token != observation_token:
                raise ValueError("stale_review")
            if type(safe_action_ids) is not tuple or any(
                type(action_id) is not str for action_id in safe_action_ids
            ):
                raise TypeError("safe_action_ids must be a tuple of strings")
            if len(set(safe_action_ids)) != len(safe_action_ids):
                raise ValueError("reviewed_action_selection_duplicate")
            if type(selections) is not tuple or any(
                type(selection) is not ConflictSelection for selection in selections
            ):
                raise TypeError("selections must be a tuple of ConflictSelection")
            selection_ids = tuple(selection.binding_id for selection in selections)
            if len(set(selection_ids)) != len(selection_ids):
                raise ValueError("conflict_selection_duplicate")
            lock = self._mutation_lock(root_id)
            async with lock:
                root = await self._maintenance_offload(self._store.get_root, root_id)
                if root.root_id != root_id:
                    raise RuntimeError("root_authority_mismatch")
                if root.state is not NotesSyncRootState.ACTIVE:
                    await self._publish(root_id, "paused", "resume_sync")
                    raise RuntimeError("sync_root_not_active")
                if (
                    root.last_status_code
                    in {
                        "activation_recovery_required",
                        "migration_review_required",
                    }
                    or root_id in self._setup_reviews
                ):
                    raise ValueError("review_not_executable")
                self._require_authority(root_id, "plan")
                observations = await self._adapter.observe_root(root)
                # B11: release token straight from the observations (never
                # from a plan that could lie about it), planning off-loop.
                observed_token: str | None = None
                plan: ReconciliationPlan | None = None
                try:
                    observed_token = await asyncio.to_thread(
                        _observation_token, observations
                    )
                    plan = await asyncio.to_thread(
                        plan_reconciliation, observations
                    )
                    self._require_authority(root_id, "plan")
                    if observations.root_id != root_id or plan.root_id != root_id:
                        raise RuntimeError("root_observation_mismatch")
                    if observations.direction is not root.direction:
                        raise RuntimeError("root_direction_changed")
                    if plan.observation_token != observation_token:
                        raise ValueError("stale_review")
                    assert_review_current(reviewed, observations)
                    if plan != reviewed:
                        raise ValueError("stale_review")
                    eligible = self._eligible_conflicts(plan)
                    if self._reviewed_plan_has_non_content_blocker(plan):
                        self._blocked_roots.add(root_id)
                        await self._publish(
                            root_id, "needs_attention", "review_changes"
                        )
                        raise ValueError("review_not_executable")
                    if any(binding_id not in eligible for binding_id in selection_ids):
                        raise ValueError("conflict_selection_mismatch")
                    selected_safe_ids = set(safe_action_ids)
                    selected_safe_actions = tuple(
                        action
                        for action in plan.safe_actions
                        if action.action_id in selected_safe_ids
                    )
                    if len(selected_safe_actions) != len(selected_safe_ids) or any(
                        action.kind not in _EXECUTABLE_ACTIONS
                        and action.kind is not NotesSyncActionKind.NO_CHANGE
                        for action in selected_safe_actions
                    ):
                        raise ValueError("reviewed_action_mismatch")
                    safe_actions = tuple(
                        action
                        for action in selected_safe_actions
                        if action.kind in _EXECUTABLE_ACTIONS
                    )
                    requests: dict[str, object] = {}
                    for action in safe_actions:
                        self._require_authority(root_id, "write")
                        requests[
                            action.action_id
                        ] = await self._adapter.build_execution_request(
                            root, observations, plan, action
                        )
                    conflict_actions: list[NotesSyncAction] = []
                    mutating = sorted(
                        (
                            selection
                            for selection in selections
                            if selection.choice is not NotesSyncConflictChoice.SKIP
                        ),
                        key=lambda selection: selection.binding_id,
                    )
                    for selection in mutating:
                        self._require_authority(root_id, "write")
                        request = await self._adapter.build_conflict_execution_request(
                            root, observations, plan, selection
                        )
                        action = NotesSyncAction(
                            action_id=getattr(request, "operation_id"),
                            kind=getattr(request, "action_kind"),
                            binding_id=selection.binding_id,
                            reason_code=eligible[selection.binding_id].reason_code,
                        )
                        requests[action.action_id] = request
                        conflict_actions.append(action)
                    authority = _FreshAuthority(
                        observations,
                        plan,
                        MappingProxyType(requests),
                    )
                finally:
                    self._release_observation(observations, observed_token)

                actions = (*safe_actions, *conflict_actions)
                # A reviewed apply never settles a fence on its own (no
                # ``settle_source_moved``): its partial result is reported
                # to the user as before.
                raw_results = (
                    (
                        await self._execute_locked(
                            root,
                            authority,
                            actions,
                            publish_terminal=False,
                        )
                    ).results
                    if actions
                    else ()
                )
                if any(
                    type(result) is not NotesSyncExecutionResult
                    for result in raw_results
                ):
                    raise RuntimeError("invalid_execution_result")
                results = cast(tuple[NotesSyncExecutionResult, ...], tuple(raw_results))
                completed = tuple(
                    result.state is NotesSyncOperationState.COMPLETED
                    for result in results
                )
                safe_result_count = min(len(results), len(safe_actions))
                safe_completed = sum(completed[:safe_result_count])
                conflict_completed = sum(completed[len(safe_actions) :])
                for selection, result in zip(
                    mutating,
                    results[len(safe_actions) :],
                    strict=False,
                ):
                    if result.state is NotesSyncOperationState.COMPLETED:
                        self._remember_conflict_receipt(
                            root_id,
                            selection.binding_id,
                            result.operation_id,
                            selection.choice,
                        )
                all_completed = len(results) == len(actions) and all(completed)
                needs_recovery = any(result.recovery_required for result in results)
                partial = not all_completed and (
                    any(completed) or len(results) < len(actions)
                )
                fresh_plan: ReconciliationPlan | None = None
                unresolved = len(eligible) - conflict_completed
                attention_remains = unresolved > 0 or not all_completed
                if all_completed:
                    fresh = await self._fresh_authority(root)
                    fresh_plan = fresh.plan
                    self._reviews[root_id] = fresh_plan
                    unresolved = len(self._eligible_conflicts(fresh_plan))
                    attention_remains = await self._publish_post_apply_status(
                        root_id, fresh_plan
                    )
                return ConflictApplyResult(
                    results=results,
                    safe_completed=safe_completed,
                    conflicts_resolved=conflict_completed,
                    unresolved_conflicts=unresolved,
                    attention_remains=attention_remains,
                    partial=partial,
                    needs_recovery=needs_recovery,
                    fresh_plan=fresh_plan,
                )
        finally:
            self._finish_task(root_id, task)

    @staticmethod
    def _eligible_conflicts(
        plan: ReconciliationPlan,
    ) -> dict[str, ReconciliationAttention]:
        managed = {effect.binding_id for effect in plan.managed_placement_effects}
        return {
            attention.binding_id: attention
            for attention in plan.attention
            if attention.kind is ReconciliationAttentionKind.CONFLICT
            and attention.binding_id is not None
            and eligible_conflict_reason(
                attention.reason_code,
                managed=attention.binding_id in managed,
            )
        }

    @classmethod
    def _reviewed_plan_has_non_content_blocker(
        cls,
        plan: ReconciliationPlan,
    ) -> bool:
        eligible = cls._eligible_conflicts(plan)
        return bool(
            plan.deletion_groups
            or plan.managed_placement_effects
            or plan.skips
            or any(attention.binding_id not in eligible for attention in plan.attention)
        )

    async def _execute(
        self,
        root: NotesSyncRootRecord,
        authority: _FreshAuthority,
        actions: tuple[NotesSyncAction, ...],
    ) -> tuple[object, ...]:
        lock = self._mutation_lock(root.root_id)
        async with lock:
            outcome = await self._execute_locked(root, authority, actions)
        return outcome.results

    async def _execute_locked(
        self,
        root: NotesSyncRootRecord,
        authority: _FreshAuthority,
        actions: tuple[NotesSyncAction, ...],
        *,
        publish_terminal: bool = True,
        settle_source_moved: bool = False,
    ) -> _ExecuteOutcome:
        self._require_authority(root.root_id, "write")
        executor = self._adapter.executor_for(
            root,
            after_stage=lambda _state: self._require_authority(root.root_id, "write"),
        )
        self._require_authority(root.root_id, "write")
        results: list[object] = []
        for index, action in enumerate(actions):
            if self._closing:
                return _ExecuteOutcome(tuple(results))
            self._require_authority(root.root_id, "write")
            request = authority.requests.get(action.action_id)
            if request is None:
                raise RuntimeError("private_execution_authority_missing")
            try:
                result = await executor.execute(request)
            except Exception:
                self._blocked_roots.add(root.root_id)
                await self._publish(root.root_id, "failed", "review_changes")
                raise
            self._require_authority(root.root_id, "write")
            results.append(result)
            state = getattr(result, "state", None)
            if state is NotesSyncOperationState.NEEDS_ATTENTION:
                recoverable = getattr(result, "recovery_required", False) and (
                    getattr(getattr(request, "action_kind", None), "value", None)
                    in NOTES_SYNC_SETTLEABLE_ATTENTION_KINDS
                )
                if (
                    settle_source_moved
                    and getattr(result, "reason_code", None) == "source_moved_on"
                    and (recoverable or not getattr(result, "recovery_required", False))
                    and await self._settle_source_moved(root.root_id, executor, result)
                ):
                    # TASK-34000.51: fenced only because the note moved on.
                    # The entry is closed at the baseline its authorities
                    # prove (or there was none to close); the plan is stale,
                    # so the caller re-plans. No hold, nothing published.
                    return _ExecuteOutcome(tuple(results), replan=True)
                self._blocked_roots.add(root.root_id)
                await self._publish(
                    root.root_id,
                    "needs_attention",
                    # TASK-34000.2: see ``_classify_incomplete_block``.
                    "resolve_cleanup" if recoverable else "review_changes",
                    action_id=(
                        getattr(result, "operation_id", None)
                        if getattr(result, "recovery_required", False)
                        else None
                    ),
                )
                return _ExecuteOutcome(tuple(results))
            if state is not NotesSyncOperationState.COMPLETED:
                self._blocked_roots.add(root.root_id)
                next_action = (
                    "resolve_cleanup"
                    if getattr(result, "reason_code", None)
                    == "replacement_cleanup_pending"
                    else "review_changes"
                )
                await self._publish(
                    root.root_id,
                    "partial",
                    next_action,
                    action_id=(
                        getattr(result, "operation_id", None)
                        if next_action == "resolve_cleanup"
                        else None
                    ),
                )
                return _ExecuteOutcome(tuple(results))
            if self._closing:
                if index == len(actions) - 1:
                    await self._publish(root.root_id, "up_to_date", "sync_now")
                else:
                    await self._publish(root.root_id, "partial", "review_changes")
                return _ExecuteOutcome(tuple(results))
        if publish_terminal:
            await self._publish(root.root_id, "up_to_date", "sync_now")
        return _ExecuteOutcome(tuple(results))

    async def _settle_source_moved(
        self, root_id: str, executor: object, result: object
    ) -> bool:
        """Close an entry fenced only because its note moved on (TASK-34000.51).

        Runs under the root's mutation lock, like Recovery's settle in
        :meth:`resolve_cleanup`, and awaits nothing but the executor. The
        settle is ``NotesSyncExecutor.settle_attention``, unchanged: it
        mutates neither side and commits only a baseline proven against the
        journal digest and the bytes on disk (the post-write baseline when
        the write is exactly on disk, otherwise the reviewed one). A fence
        raised BEFORE admission has no journal row and nothing to settle.

        Returns:
            Whether the caller may re-plan. False when the settle is refused
            (``recovery_authority_changed``, ``operation_needs_attention``,
            ``stale_observation``, an unreadable file or note): the entry
            then takes today's Recovery hold, with its reason persisted.
        """

        if not getattr(result, "recovery_required", False):
            return True
        settle = getattr(executor, "settle_attention", None)
        operation_id = getattr(result, "operation_id", None)
        if not callable(settle) or type(operation_id) is not str:
            return False
        self._require_authority(root_id, "write")
        try:
            settled = await settle(operation_id)
        except Exception as error:  # noqa: BLE001 - a refused settle is a hold, not a crash
            _log_bounded_failure("source-moved settle", error)
            return False
        self._require_authority(root_id, "write")
        return getattr(settled, "state", None) is NotesSyncOperationState.COMPLETED

    async def _settle_source_moved_at_startup(
        self,
        root: NotesSyncRootRecord,
        operation: NotesSyncOperationRecord,
    ) -> bool:
        """Settle a ``source_moved_on`` entry persisted across a restart.

        TASK-34000.51, restart in the middle: the runtime's own settle was
        refused or the app went down between the fence and the settle. The
        entry is settled here, under the root lock the caller holds, before
        it would be classified as a Recovery hold; on success the root is
        left unblocked so the startup loop leases and reconciles it, and
        that pass writes the newer note. Anything else is classified as
        today.
        """

        if (
            operation.state is not NotesSyncOperationState.NEEDS_ATTENTION
            or operation.reason_code != "source_moved_on"
            or operation.kind not in NOTES_SYNC_SETTLEABLE_ATTENTION_KINDS
        ):
            return False
        try:
            self._require_authority(root.root_id, "write")
            executor = self._adapter.executor_for(
                root,
                after_stage=lambda _state, root_id=root.root_id: (
                    self._require_authority(root_id, "write")
                ),
            )
            settle = getattr(executor, "settle_attention", None)
            if not callable(settle):
                return False
            settled = await settle(operation.operation_id)
            self._require_authority(root.root_id, "write")
        except Exception as error:  # noqa: BLE001 - classified as a hold below
            _log_bounded_failure("startup source-moved settle", error)
            return False
        return getattr(settled, "state", None) is NotesSyncOperationState.COMPLETED

    async def _classify_incomplete_block(
        self,
        root: NotesSyncRootRecord,
        operation: NotesSyncOperationRecord,
        *,
        block_pending: bool = False,
    ) -> bool:
        durable = _DURABLE_BLOCKED_STATUS.get(root.last_status_code or "")
        if operation.state is NotesSyncOperationState.NEEDS_ATTENTION:
            if operation.kind == "undo_resolution" and not block_pending:
                return False
            # TASK-34000.2: an automatic update in attention is one Recovery
            # settles, so the row's next action is that control -- not
            # "Review", whose check refuses the very same open entry.
            status, action = (
                "needs_attention",
                (
                    "resolve_cleanup"
                    if operation.reason_code == "replacement_cleanup_pending"
                    or operation.kind in NOTES_SYNC_SETTLEABLE_ATTENTION_KINDS
                    else "review_changes"
                ),
            )
        elif durable is not None:
            status, action = durable
            self._durably_blocked_roots.add(root.root_id)
        elif block_pending:
            status, action = "partial", "review_changes"
        else:
            return False
        self._blocked_roots.add(root.root_id)
        await self._publish(
            root.root_id,
            status,
            action,
            action_id=operation.operation_id,
        )
        return True

    async def _resume_incomplete(
        self,
        roots: Mapping[str, NotesSyncRootRecord],
        operations: tuple[NotesSyncOperationRecord, ...],
    ) -> None:
        recovery_blocked: set[str] = set()
        for operation in operations:
            if self._closing:
                break
            root = roots.get(operation.root_id)
            if (
                root is None
                or root.state is not NotesSyncRootState.ACTIVE
                or root.root_id in recovery_blocked
            ):
                continue
            if not await self._ensure_lease(root):
                continue
            lock = self._mutation_lock(root.root_id)
            async with lock:
                try:
                    current_root = await self._maintenance_offload(
                        self._store.get_root,
                        operation.root_id,
                    )
                except Exception:
                    recovery_blocked.add(operation.root_id)
                    continue
                if (
                    current_root.root_id != operation.root_id
                    or current_root.state is not NotesSyncRootState.ACTIVE
                ):
                    recovery_blocked.add(operation.root_id)
                    continue
                if await self._settle_source_moved_at_startup(current_root, operation):
                    # Settled: the startup loop reconciles it. Fix round 1
                    # (review Minor 3): the persisted ``needs_attention`` put
                    # the root among the durable blocks above; the entry it
                    # stood for is closed, so both marks go, as on
                    # ``_release_planner_hold``'s healed path -- otherwise
                    # ``_ensure_lease`` would refuse to lift a later
                    # transient block until a Check or Review cleared it.
                    self._blocked_roots.discard(current_root.root_id)
                    self._durably_blocked_roots.discard(current_root.root_id)
                    continue
                if await self._classify_incomplete_block(current_root, operation):
                    recovery_blocked.add(current_root.root_id)
                    continue
                try:
                    self._require_authority(current_root.root_id, "write")
                    executor = self._adapter.executor_for(
                        current_root,
                        after_stage=lambda _state, root_id=current_root.root_id: (
                            self._require_authority(root_id, "write")
                        ),
                    )
                    request = await executor.reconstruct_request(operation.operation_id)
                    self._require_authority(current_root.root_id, "write")
                    result = await executor.resume(request)
                    self._require_authority(current_root.root_id, "write")
                except Exception:
                    self._blocked_roots.add(current_root.root_id)
                    await self._publish(
                        current_root.root_id,
                        (
                            "needs_attention"
                            if operation.kind == "undo_resolution"
                            else "failed"
                        ),
                        "review_changes",
                        action_id=operation.operation_id,
                    )
                    recovery_blocked.add(current_root.root_id)
                    continue
                if result.state is NotesSyncOperationState.COMPLETED:
                    await self._publish(current_root.root_id, "up_to_date", "sync_now")
                elif result.state is NotesSyncOperationState.NEEDS_ATTENTION:
                    self._blocked_roots.add(current_root.root_id)
                    await self._publish(
                        current_root.root_id,
                        "needs_attention",
                        "review_changes",
                        action_id=operation.operation_id,
                    )
                    recovery_blocked.add(current_root.root_id)
                else:
                    self._blocked_roots.add(current_root.root_id)
                    next_action = (
                        "resolve_cleanup"
                        if getattr(result, "reason_code", None)
                        == "replacement_cleanup_pending"
                        else "review_changes"
                    )
                    await self._publish(
                        current_root.root_id,
                        "partial",
                        next_action,
                        action_id=operation.operation_id,
                    )
                    recovery_blocked.add(current_root.root_id)

    def schedule_hint(self, root_id: str) -> object | None:
        """Coalesce one watcher hint without granting it mutation authority."""

        validate_notes_sync_opaque_id(root_id, field_name="root_id")
        if (
            self._maintenance_closed
            or not self._admission_open
            or self._status != "active"
            or self._watcher_task is None
            or self._watcher_task.done()
            or root_id in self._blocked_roots
            or root_id not in self._leases
        ):
            return None
        existing = self._hint_tasks.get(root_id)
        if existing is not None and not existing.done():
            self._dirty_hints.add(root_id)
            return existing
        task = asyncio.create_task(self._run_hint(root_id), name="notes_sync_hint")
        self._hint_tasks[root_id] = task
        return task

    async def note_changed(self, note_id: str) -> tuple[str, ...]:
        """Hint every admitted root that binds this note (task-32604).

        The note side had no change producer at all: ``changed_root_ids``
        signs filesystem metadata only, so the polling watcher was the sole
        source of hints and a note edited in Chatbook left its root looking
        unchanged -- the planner's pending ``update_file`` was never run and
        the file kept its old bytes until something touched the disk. This
        is the note-side producer for the SAME mechanism the watcher drives
        (:meth:`schedule_hint`), so both sides converge on one automatic
        pass with one set of gates.

        TASK-32633 (N-03): a root held by the planner's own classification --
        "needs attention" from an automatic pass, no Recovery entry behind
        it -- is re-planned by a change to one of its bound notes instead of
        refusing the hint. The case that needed it: deleting a synced note
        is a deletion review (the file is never removed on its own), and the
        Undo of that delete is the review's resolution; with the hint refused
        the row kept "Needs attention" over a folder with nothing to review.
        Same gates and same pass as :meth:`_run_settled_pass`. A hold that
        Recovery owns (an incomplete operation) or that a failed pass left is
        never released here. Fix round 1: a root held since STARTUP -- its
        persisted ``needs_attention`` re-published as a durable hold, never
        leased -- is the same planner hold one session later (Recently
        deleted ▸ Restore is used in a later session), so it is released too:
        the root is leased, the settled pass runs directly, and the watcher
        is started. Fix round 2: the same pass runs whenever NO hint can be
        scheduled for the released root -- unleased, or leased with no
        watcher running (a lease taken under the maintenance fence, or
        before TASK-34000.50 any Review or Check changes on the held row,
        which leased it without starting one) -- and it runs as an admitted
        background task,
        like a scheduled hint, so a save or restore returns promptly while
        ``settle()`` and the post-save bounded wait still join it. A root
        paused in this session (``_closed_roots``) is refused; a root paused
        in an earlier session is skipped because its bindings are no longer
        active, not by this gate.

        Args:
            note_id: The note a caller just persisted, deleted or restored.

        Returns:
            tuple[str, ...]: The root ids that were hinted, for callers that
            report or test the signal.

        Raises:
            ValueError: If ``note_id`` is not a bounded opaque identifier.
        """

        validate_notes_sync_opaque_id(note_id, field_name="note_id")
        if (
            self._maintenance_closed
            or not self._admission_open
            or self._status != "active"
        ):
            return ()
        hinted: list[str] = []
        for root_id in sorted(self._root_paths):
            if root_id in self._closed_roots:
                continue
            # Final review M7: a maintenance-visible offload, not a bare
            # ``asyncio.to_thread``. Shutdown and a backup's drain wait for
            # it, so the store is never closed under this read.
            bound = await self._maintenance_offload(
                self._store.active_binding_note_ids, root_id
            )
            # Re-checked after the await: once shutdown or maintenance has
            # closed admission, reading the next root would re-open the store
            # after it was closed, and nothing could be hinted anyway.
            if (
                self._maintenance_closed
                or not self._admission_open
                or self._status != "active"
            ):
                break
            if root_id in self._closed_roots or note_id not in bound:
                continue
            running = self._hint_tasks.get(root_id)
            if running is not None and not running.done():
                # Fix round 3 (review 3, Minor 3): a pass is already running for
                # this root -- a released pass with no watcher yet, say -- so
                # ``schedule_hint`` would refuse. The change still has to be
                # carried: mark the root dirty and the pass re-runs for it.
                self._dirty_hints.add(root_id)
                hinted.append(root_id)
                continue
            if root_id in self._blocked_roots:
                if not await self._release_planner_hold(root_id):
                    continue
                if root_id not in self._leases or not self._watcher_running():
                    if self._schedule_released_pass(root_id) is None:
                        # Refused at the fence (review 3, Minor 1): the hold
                        # stands, so a later signal can still heal the root.
                        self._blocked_roots.add(root_id)
                    else:
                        hinted.append(root_id)
                    continue
            if self.schedule_hint(root_id) is not None:
                hinted.append(root_id)
        return tuple(hinted)

    def _watcher_running(self) -> bool:
        return self._watcher_task is not None and not self._watcher_task.done()

    def _is_planner_hold(self, root_id: str) -> bool:
        """Whether the root's current status is the planner's own hold.

        ``needs_attention / review_changes`` with no ``action_id``: what an
        automatic pass publishes for a plan with attention, and what startup
        re-publishes for a persisted ``needs_attention``. Not
        ``review_settings`` (``activation_recovery_required``), not a
        Recovery entry (``action_id``), and never a paused root.
        """

        current = self._root_status.get(root_id)
        return (
            current is not None
            and root_id not in self._closed_roots
            and current.status == "needs_attention"
            and current.next_action == "review_changes"
            and current.action_id is None
        )

    async def _release_planner_hold(self, root_id: str) -> bool:
        """Release a hold that only the planner's last classification owns.

        Returns:
            Whether the root may take an automatic pass again. False for a
            hold with a Recovery entry behind it (``action_id`` set, or an
            incomplete operation on the root), a paused root, or any status
            other than ``needs_attention / review_changes``.
        """

        if not self._is_planner_hold(root_id):
            return False
        incomplete = await self._maintenance_offload(
            self._store.list_incomplete_operations
        )
        if any(operation.root_id == root_id for operation in incomplete):
            return False
        # Fix round 1 (review Minor 1): re-read after the await -- a Pause
        # that landed meanwhile closed the root and must keep its block.
        if not self._is_planner_hold(root_id):
            return False
        self._blocked_roots.discard(root_id)
        self._durably_blocked_roots.discard(root_id)
        return True

    def _schedule_released_pass(self, root_id: str) -> object | None:
        """Admit the released root's pass as a background task, like a hint.

        Registered in ``_hint_tasks`` so ``settle()`` (and the editor's
        post-save bounded wait through it) joins it, maintenance drains it,
        and a hint arriving meanwhile is coalesced the way
        :meth:`schedule_hint` coalesces one.
        """

        if self._maintenance_closed or not self._admission_open:
            return None
        existing = self._hint_tasks.get(root_id)
        if existing is not None and not existing.done():
            self._dirty_hints.add(root_id)
            return existing
        task = asyncio.create_task(
            self._run_released_pass(root_id), name="notes_sync_released_pass"
        )
        self._hint_tasks[root_id] = task
        return task

    async def _run_released_pass(self, root_id: str) -> bool:
        """Lease a released root if needed, re-plan it, and start the watcher.

        Startup publishes a persisted hold without leasing the root, so no
        hint can reach it (before TASK-34000.50 a Review or Check changes on
        that row leased it without starting the watcher, which left it just
        as unreachable; a lease now starts the watcher, and this pass remains
        the path for a root that is still unleased, or leased while the
        watcher could not start). Once
        :meth:`_release_planner_hold` has cleared the hold, the root takes
        exactly the pass Recovery's settle takes (:meth:`_run_settled_pass`,
        which does not depend on the watcher) and the watcher is started for
        the lease it now holds. Runs inside the producer fence: maintenance
        that closed admission meanwhile refuses it and the hold is put back.

        Returns:
            Whether a pass ran. A lease refusal has already published its own
            status (offline, passive, unsupported) and runs nothing.
        """

        ran = False
        try:
            try:
                with self._producer_lifetime.operation():
                    task = self._admit_task(root_id)
                    try:
                        root = await self._maintenance_offload(
                            self._store.get_root, root_id
                        )
                        if root.state is not NotesSyncRootState.ACTIVE:
                            return False
                        if not await self._ensure_lease(root):
                            return False
                        await self._run_settled_pass(root_id)
                        self._start_watcher()
                        ran = True
                        return True
                    finally:
                        self._finish_task(root_id, task)
            except RuntimeError as error:
                self._blocked_roots.add(root_id)
                if str(error) in _RELEASED_PASS_REFUSALS:
                    # Admission closed (a Pause, or maintenance) between the
                    # release and the pass: the hold stands until a pass can run.
                    return False
                # Review 3 Minor 2/6: anything else is a failed pass -- held,
                # published, logged. There is no ``root_lease_required``
                # branch here, unlike ``_run_hint``: only the plan and execute
                # steps raise it, and ``_run_settled_pass`` handles it there
                # (publishing "offline") before it could reach this handler.
                _log_bounded_failure("released pass", error)
                await self._publish(root_id, "failed", "review_changes")
                return False
            except Exception as error:  # noqa: BLE001 - a pass never leaks a task exception
                self._blocked_roots.add(root_id)
                _log_bounded_failure("released pass", error)
                await self._publish(root_id, "failed", "review_changes")
                return False
        finally:
            # Review 3 Important 1: read the flag BEFORE discarding it -- a
            # hint coalesced onto this pass (two folders, watcher running) or
            # marked by ``note_changed`` (one folder) is a change the pass
            # observed too early to carry; it runs again for it.
            rerun = ran and root_id in self._dirty_hints
            self._dirty_hints.discard(root_id)
            current = asyncio.current_task()
            if self._hint_tasks.get(root_id) is current:
                self._hint_tasks.pop(root_id, None)
            # Final review M1: not on a root a Pause closed meanwhile. This
            # pass un-blocked the root as it leased and re-planned, so
            # ``schedule_hint`` alone would admit a second pass on the root
            # being paused; Resume re-plans it, dirty mark or not.
            if rerun and root_id not in self._closed_roots:
                self.schedule_hint(root_id)

    @producer_call
    async def note_file_location(self, note_id: str) -> str:
        """Return the file this note is kept in step with, or ``""``.

        task-32640: the note editor says which of the three worlds the open
        note lives in, and a synced note's line names its file. The answer
        is read live, per ask -- the binding from the store and the root's
        path from ``_root_paths``, which ``_start_once`` fills from the same
        records the watcher leases. Nothing is cached for the editor, so a
        note that is bound, retargeted or disconnected while it is open
        cannot leave a stale sentence on screen.

        Every LOADED root is considered, not only the watchable ones: a
        paused or blocked root still holds the file the note lives in, and
        the editor's question is where the note is, not whether anything is
        watching it. Whether it is being watched is the root row's job.

        Args:
            note_id: The open note.

        Returns:
            The absolute path of the bound file, or ``""`` when no active
            binding claims this note (the database-only world).

        Raises:
            ValueError: If ``note_id`` is not a bounded opaque identifier.
        """

        validate_notes_sync_opaque_id(note_id, field_name="note_id")
        if self._closing:
            return ""
        binding = await self._maintenance_offload(
            self._store.active_binding_path_for_note, note_id
        )
        if binding is None:
            return ""
        root_id, relative_path = binding
        root_path = self._root_paths.get(root_id)
        return "" if not root_path else str(Path(root_path) / relative_path)

    async def note_sync_bound(self, note_id: str) -> bool:
        """Whether a sync folder still holds this note (TASK-34000.29 8b).

        Delete forever asks this at confirm time and refuses a bound note.
        Read live from the store, NOT through :meth:`note_file_location`:
        that answers "" for a root whose path startup has not loaded yet,
        and "" must never read as "safe to purge". Every binding state but
        ``disconnected`` counts (``note_has_live_binding``).

        Args:
            note_id: The note about to be purged.

        Returns:
            ``True`` when a live binding names the note.

        Raises:
            ValueError: If ``note_id`` is not a bounded opaque identifier.
            RuntimeError: While the runtime is closing -- it cannot say, so
                the caller refuses rather than guesses.
        """

        validate_notes_sync_opaque_id(note_id, field_name="note_id")
        if self._closing:
            raise RuntimeError("Lasting sync is closing and cannot be asked.")
        return bool(
            await self._maintenance_offload(self._store.note_has_live_binding, note_id)
        )

    async def notes_with_kept_files(self, note_ids: Iterable[str]) -> set[str]:
        """Which notes a disconnected sync folder still has a file for (m-9).

        TASK-34000.29 (review R0, m-9): Delete forever leaves that file on
        disk, and the Trash's confirm says so for these notes. Read once per
        Trash page (``notes_with_disconnected_binding``).

        Args:
            note_ids: Note ids from one Trash page.

        Returns:
            The ids whose file a disconnected folder keeps.

        Raises:
            RuntimeError: While the runtime is closing.
        """

        if self._closing:
            raise RuntimeError("Lasting sync is closing and cannot be asked.")
        return set(
            await self._maintenance_offload(
                self._store.notes_with_disconnected_binding, tuple(note_ids)
            )
        )

    @producer_call
    async def attention_folder_ids(self) -> frozenset[str]:
        """Return the Notes folders whose sync root is held for attention.

        TASK-34000.2: a root fenced on an open entry (or a conflict, or a
        failed pass) stops syncing BOTH ways, yet the tree kept painting its
        folder "⇄ Sync managed" and the list "Ready". The answer is read live
        from the statuses this runtime publishes -- the same ones Manage sync
        folders shows -- so the three surfaces cannot disagree with it.

        Returns:
            The logical folder ids of every root whose current status is one
            of ``NOTES_SYNC_ATTENTION_STATUSES``.
        """

        held = tuple(
            root_id
            for root_id, current in self._root_status.items()
            if current.status in NOTES_SYNC_ATTENTION_STATUSES
        )
        return await self._folder_ids_of(held)

    @producer_call
    async def unwatched_folder_ids(self) -> frozenset[str]:
        """Return the Notes folders whose root is healthy but nothing watches.

        TASK-34000.50 fix round 1 (review Minor 2, AC#2): the Manage sync
        folders row reads "⚠ Sync stopped" for an ``up_to_date`` root whose
        lease has no running watcher (:meth:`snapshot`); the tree row kept
        "⇄ Sync managed". Same read-time fact, per folder, so the two cannot
        disagree. A ``starting`` runtime reports nothing -- startup publishes
        every root before it starts the watcher, and a just-reconciled folder
        has not stopped, it has not finished (the Manage row reads "Starting"
        for the same reason).

        Returns:
            The logical folder ids of every ``up_to_date`` root whose live
            ``watching`` fact is False.
        """

        if self._status == "starting":
            return frozenset()
        unwatched = tuple(
            root_id
            for root_id, current in self._root_status.items()
            if current.status == "up_to_date"
            and not self._with_watching(current).watching
        )
        return await self._folder_ids_of(unwatched)

    async def _folder_ids_of(self, root_ids: tuple[str, ...]) -> frozenset[str]:
        """The logical folder ids of ``root_ids``, read off the store."""

        if self._closing or not root_ids:
            return frozenset()

        def read() -> frozenset[str]:
            folders: set[str] = set()
            for root_id in root_ids:
                try:
                    folder_id = self._store.get_root(root_id).logical_folder_id
                except Exception:  # noqa: BLE001 - a vanished root holds nothing
                    continue
                if folder_id:
                    folders.add(folder_id)
            return frozenset(folders)

        return await self._maintenance_offload(read)

    @producer_call
    async def note_sync_needs_attention(self, note_id: str) -> bool:
        """Whether the root keeping this note in a file is held for attention.

        TASK-34000.2: the editor of a note in a wedged folder said "Saved"
        and "In a synced folder" while nothing reached the file. Read live,
        per ask, like :meth:`note_file_location`.

        Args:
            note_id: The open note.

        Returns:
            ``True`` only when an active binding claims the note and its root's
            current status is one of ``NOTES_SYNC_ATTENTION_STATUSES``.

        Raises:
            ValueError: If ``note_id`` is not a bounded opaque identifier.
        """

        validate_notes_sync_opaque_id(note_id, field_name="note_id")
        if self._closing:
            return False
        binding = await self._maintenance_offload(
            self._store.active_binding_path_for_note, note_id
        )
        if binding is None:
            return False
        current = self._root_status.get(binding[0])
        return current is not None and current.status in NOTES_SYNC_ATTENTION_STATUSES

    def folder_is_sync_root(self, folder: str | Path) -> bool:
        """Is this folder already covered by a lasting-sync root (task-32641)?

        Import once asks before the review, so the duplicate-vault case
        (task-32605, task-32637) is named where the user can still choose
        differently. True for the root itself and for anything inside it --
        importing a sub-folder of a synced vault duplicates it just as
        thoroughly as importing the vault.

        Args:
            folder: The candidate folder.

        Returns:
            True when a loaded root is this folder or an ancestor of it.
        """
        try:
            candidate = Path(folder).resolve()
        except (OSError, RuntimeError, ValueError):
            return False
        for root_path in self._root_paths.values():
            try:
                if candidate.is_relative_to(Path(root_path).resolve()):
                    return True
            except (OSError, RuntimeError, ValueError):
                continue
        return False

    def _watchable_root_ids(self) -> tuple[str, ...]:
        return tuple(
            sorted(
                root_id
                for root_id in self._leases
                if root_id not in self._blocked_roots
            )
        )

    def _changed_root_ids(self) -> tuple[str, ...]:
        if self._maintenance_closed:
            return ()
        source = getattr(self._adapter, "changed_root_ids", None)
        if not callable(source):
            return ()
        watchable = set(self._watchable_root_ids())
        return source(
            {
                root_id: path
                for root_id, path in self._root_paths.items()
                if root_id in watchable
            }
        )

    async def _run_hint(self, root_id: str) -> None:
        try:
            while self._admission_open and root_id not in self._blocked_roots:
                self._dirty_hints.discard(root_id)
                root = await self._maintenance_offload(self._store.get_root, root_id)
                if root.state is not NotesSyncRootState.ACTIVE:
                    break
                await self._reconcile(root, automatic=True)
                if self._maintenance_closed or root_id not in self._dirty_hints:
                    break
        except RuntimeError as error:
            self._blocked_roots.add(root_id)
            if str(error) == "root_lease_required":
                await self._publish(root_id, "offline", "reconnect_folder")
            else:
                await self._publish(root_id, "failed", "review_changes")
        except Exception:
            self._blocked_roots.add(root_id)
            await self._publish(root_id, "failed", "review_changes")
        finally:
            self._dirty_hints.discard(root_id)
            current = asyncio.current_task()
            if self._hint_tasks.get(root_id) is current:
                self._hint_tasks.pop(root_id, None)

    async def settle(self) -> None:
        """Join all currently admitted hint work.

        TASK-32633 fix round 3: a pass that re-runs for a change it observed
        too early (``_run_released_pass`` scheduling a hint on exit) is
        admitted while the first join is in flight, so the join repeats until
        no admitted work is left. Hints come from changes, so this ends.
        """

        while True:
            tasks = tuple(
                task
                for task in tuple(self._hint_tasks.values())
                + tuple(
                    task for values in self._active_tasks.values() for task in values
                )
                if not task.done()
            )
            if not tasks:
                return
            await asyncio.gather(*tasks, return_exceptions=True)

    @producer_call
    async def pause_root(self, root_id: str) -> NotesSyncControlResult:
        self._require_cutover(root_id)
        task = self._register_task(root_id)
        try:
            self._closed_roots.add(root_id)
            self._blocked_roots.add(root_id)
            await self._settle_root(root_id)
            await self._maintenance_offload(
                self._store.transition_root, root_id, NotesSyncRootState.PAUSED
            )
            lease = self._leases.pop(root_id, None)
            self._admissions.pop(root_id, None)
            if lease is not None and self._coordinator is not None:
                await self._maintenance_offload(
                    self._coordinator.close_admission, lease, lambda: None
                )
            await self._publish(root_id, "paused", "resume_sync")
            return NotesSyncControlResult(True, "paused", "resume_sync")
        finally:
            self._finish_task(root_id, task)

    @producer_call
    async def resolve_cleanup(self, root_id: str, operation_id: str) -> object:
        """Resolve one root's open recovery (the Recovery action) under root authority.

        A pending private filesystem cleanup is resolved first, as before.
        TASK-34000.2: an automatic update still fenced at attention is then
        SETTLED -- closed at the baseline its authorities prove, mutating
        neither side (``NotesSyncExecutor.settle_attention``) -- and the root
        takes one automatic pass, so a one-sided remainder syncs and a change
        on both sides surfaces as an ordinary conflict review. Before this,
        Recovery on such an entry raised ``recovery_authority_changed`` and
        the row read "Recovery failed — RuntimeError" next to a Check that
        refused the same entry: a loop with no way out.

        Args:
            root_id: The sync folder.
            operation_id: The open entry the root row names.

        Returns:
            The executor's last result for the entry.
        """

        task = self._admit_task(root_id)
        try:
            root = await self._maintenance_offload(self._store.get_root, root_id)
            operation = await self._maintenance_offload(
                self._store.get_operation, operation_id
            )
            if operation.root_id != root_id:
                raise ValueError("operation_root_mismatch")
            if root.state is not NotesSyncRootState.ACTIVE:
                raise RuntimeError("sync_root_not_active")
            if not await self._ensure_lease(root):
                raise self._refuse_lease(root_id)
            self._require_authority(root_id, "write")
            executor = self._adapter.executor_for(
                root,
                after_stage=lambda _state: self._require_authority(root_id, "write"),
            )
            pending = getattr(executor, "cleanup_pending", None)
            settle = getattr(executor, "settle_attention", None)
            result: object = None
            if not callable(pending) or await self._maintenance_offload(
                pending, operation_id
            ):
                result = await executor.resolve_filesystem_cleanup(operation_id)
                self._require_authority(root_id, "write")
            settled = (
                callable(settle)
                and callable(pending)
                and getattr(result, "state", None)
                is not NotesSyncOperationState.COMPLETED
                and operation.kind in NOTES_SYNC_SETTLEABLE_ATTENTION_KINDS
                and not await self._maintenance_offload(pending, operation_id)
            )
            if settled:
                async with self._mutation_lock(root_id):
                    self._require_authority(root_id, "write")
                    result = await settle(operation_id)
                    self._require_authority(root_id, "write")
            if getattr(result, "state", None) is NotesSyncOperationState.COMPLETED:
                # TASK-32633 fix round 1 (review Minor 4): the healthy label
                # is dated, so it is a claim of a check -- a completed cleanup
                # re-plans the root instead of stamping "up to date" unchecked.
                await self._run_settled_pass(root_id)
            else:
                # Fix round 1 (review Minor #2): name the same control
                # ``_classify_incomplete_block`` names for this entry -- a
                # cleanup still pending, or a settleable update, is Recovery's.
                reason = getattr(result, "reason_code", None) or operation.reason_code
                self._blocked_roots.add(root_id)
                await self._publish(
                    root_id,
                    "needs_attention",
                    (
                        "resolve_cleanup"
                        if reason == "replacement_cleanup_pending"
                        or operation.kind in NOTES_SYNC_SETTLEABLE_ATTENTION_KINDS
                        else "review_changes"
                    ),
                    action_id=operation_id,
                )
            return result
        finally:
            self._finish_task(root_id, task)

    async def _run_settled_pass(self, root_id: str) -> bool:
        """Re-plan a root whose open entry Recovery just settled (TASK-34000.2).

        The same automatic pass a hint runs, with the same gates and the same
        publication: the settled baseline is what the planner measures from,
        so a note edit typed after the wedge is written now, and two-sided
        drift becomes a conflict row instead of a silent overwrite.

        Returns:
            Whether the pass left the root in a healthy status (fix round 1:
            the Recovery line reads the published status, so it never says
            "checked again" over a row that says failed or needs attention).
        """

        self._blocked_roots.discard(root_id)
        self._durably_blocked_roots.discard(root_id)
        try:
            root = await self._maintenance_offload(self._store.get_root, root_id)
            await self._reconcile(root, automatic=True)
        except RuntimeError as error:
            self._blocked_roots.add(root_id)
            if str(error) == "root_lease_required":
                await self._publish(root_id, "offline", "reconnect_folder")
            else:
                await self._publish(root_id, "failed", "review_changes")
        except Exception:
            self._blocked_roots.add(root_id)
            await self._publish(root_id, "failed", "review_changes")
        current = self._root_status.get(root_id)
        return (
            current is not None and current.status not in NOTES_SYNC_ATTENTION_STATUSES
        )

    @producer_call
    async def resume_root(self, root_id: str) -> NotesSyncControlResult:
        self._require_cutover(root_id)
        task = self._register_task(root_id)
        try:
            return await self._resume_root(root_id)
        finally:
            self._finish_task(root_id, task)

    async def _resume_root(self, root_id: str) -> NotesSyncControlResult:
        root = await self._maintenance_offload(self._store.get_root, root_id)
        if root.state is not NotesSyncRootState.PAUSED:
            return NotesSyncControlResult(False, "needs_attention", "review_settings")
        self._closed_roots.discard(root_id)
        if not await self._ensure_lease(root):
            current = self._root_status.get(
                root_id, ("passive", "open_active_process", None)
            )
            return NotesSyncControlResult(False, current[0], current[1])
        # task-32519: re-activate BEFORE reviewing. pause_root's store
        # transition cascades every binding to 'paused', and observe_root
        # refuses any binding that is not active/candidate with
        # binding_review_required -- so a review taken while the root is
        # still paused could never succeed, and every Resume landed in
        # "failed" with the root left paused. The ACTIVE transition is the
        # store's own inverse cascade (paused bindings -> active); the root
        # then takes exactly the mutation-free manual check an active
        # root's Check changes takes, so clean, safe-change, attention and
        # failed outcomes all read the way they do for any other active root.
        active = await self._maintenance_offload(
            self._store.transition_root, root_id, NotesSyncRootState.ACTIVE
        )
        self._blocked_roots.discard(root_id)
        self._durably_blocked_roots.discard(root_id)
        try:
            await self._reconcile(active, automatic=False)
        except Exception:
            self._blocked_roots.add(root_id)
            await self._publish(root_id, "failed", "review_changes")
            return NotesSyncControlResult(False, "failed", "review_changes")
        current = self._root_status[root_id]
        self._start_watcher()
        return NotesSyncControlResult(True, current.status, current.next_action)

    @producer_call
    async def activate_root(
        self, root_id: str, authorization: object
    ) -> NotesSyncControlResult:
        task = self._admit_task(root_id)
        try:
            return await self._activate_root(root_id, authorization)
        finally:
            self._finish_task(root_id, task)

    async def _activate_root(
        self, root_id: str, authorization: object
    ) -> NotesSyncControlResult:
        self._require_cutover(root_id)
        token = (
            authorization
            if type(authorization) is str
            else getattr(authorization, "observation_token", None)
        )
        if type(token) is not str:
            raise ValueError("current_review_required")
        setup_review = self._setup_reviews.get(root_id)
        if setup_review is not None:
            setup = setup_review.setup
            reviewed = setup_review.plan
            root = NotesSyncRootRecord(
                root_id=root_id,
                note_scope_id=setup.note_scope_id,
                logical_folder_id=None,
                canonical_path=setup.canonical_path,
                direction=setup.direction,
                state=NotesSyncRootState.PENDING,
            )
        else:
            setup = None
            reviewed = self._reviews.get(root_id)
            root = await self._maintenance_offload(self._store.get_root, root_id)
            if not (
                root.state is NotesSyncRootState.PAUSED
                and root.last_status_code == "migration_review_required"
            ):
                raise ValueError("activation_review_required")
        if reviewed is None or reviewed.observation_token != token:
            raise ValueError("stale_review")
        if not await self._ensure_lease(root, persist=setup_review is None):
            return NotesSyncControlResult(False, "passive", "open_active_process")
        fresh = await self._review_candidate(root)
        if fresh != reviewed:
            raise ValueError("stale_review")
        if self._blocked_plan_status(fresh) is not None:
            return NotesSyncControlResult(False, "needs_attention", "review_changes")
        if setup is None and any(
            skip.bound and skip.reason_code in FILE_GATE_REASON_CODES
            for skip in fresh.item_skips
        ):
            # TASK-34000.16 fix round 1 (I-2): a migrated candidate whose file
            # the walk could not read has no action, so the candidate-coverage
            # check below would refuse the activation AFTER the folder was
            # created and recovery recorded. Refuse here, before any mutation;
            # the root stays where it is, and the review names the file.
            # Fix round 2 (R2-2): only a CANDIDATE's own file (``bound``)
            # holds it -- an unrelated refused file is a plain skip row.
            return NotesSyncControlResult(False, "paused", "review_migration")
        display_name = (
            setup.display_name
            if setup is not None
            else f"Migrated notes {hashlib.sha256(root_id.encode()).hexdigest()[:8]}"
        )
        persisted = setup is None
        attached = root.logical_folder_id is not None
        folder_receipt: object | None = None
        logical_folder_id: str | None = root.logical_folder_id
        try:
            if setup is not None:
                root = await self._maintenance_offload(self._store.create_root, root)
                persisted = True
            logical_folder_id, folder_receipt = await self._adapter.create_root_folder(
                display_name
            )
            validate_notes_sync_opaque_id(
                logical_folder_id, field_name="logical_folder_id"
            )
            await self._maintenance_offload(
                self._store.assign_root_folder, root_id, logical_folder_id
            )
            attached = True
            # TASK-32451: the folder now exists under this name; every
            # status published from here on is titled with it (a migrated
            # candidate's fallback title ends here too).
            self._root_names[root_id] = _bounded_root_label(display_name)
            planned_root = replace(root, logical_folder_id=logical_folder_id)
            authority = await self._fresh_authority(planned_root)
            if authority.plan != reviewed:
                raise ValueError("stale_review")
            selected = tuple(
                action
                for action in authority.plan.safe_actions
                if action.kind in _EXECUTABLE_ACTIONS
            )
            if setup is not None:
                active_root = await self._maintenance_offload(
                    self._store.transition_root,
                    root_id,
                    NotesSyncRootState.ACTIVE,
                )
            else:
                # TASK-21532: the narrow projection, not a read-all. This is
                # the third full binding hydration of one activation (both
                # `_review_candidate` and `_fresh_authority` already made one
                # each, and those genuinely consume every column) and the
                # only one that keeps a single field per record.
                candidate_ids = await self._maintenance_offload(
                    self._store.candidate_binding_ids, root_id
                )
                reviewed_binding_ids = {
                    action.binding_id
                    for action in authority.plan.safe_actions
                    if action.binding_id is not None
                }
                if not set(candidate_ids) <= reviewed_binding_ids:
                    raise ValueError("stale_review")
                active_root = await self._maintenance_offload(
                    self._store.activate_migration_candidate,
                    root_id,
                    logical_folder_id,
                    candidate_ids,
                )
            persisted = True
        except Exception as error:
            if (
                setup is not None
                and persisted
                and folder_receipt is None
                and not attached
            ):
                await self._retire_failed_setup(root_id)
                return NotesSyncControlResult(False, "failed", "review_settings")
            if folder_receipt is not None and not attached:
                try:
                    await self._adapter.rollback_root_folder(folder_receipt)
                except Exception:
                    if persisted and logical_folder_id is not None:
                        await self._maintenance_offload(
                            self._store.record_root_activation_recovery,
                            root_id,
                            logical_folder_id,
                        )
                    await self._publish(
                        root_id,
                        "needs_attention",
                        "review_settings",
                        persist=False,
                    )
                    return NotesSyncControlResult(
                        False, "needs_attention", "review_settings"
                    )
                if setup is not None and persisted:
                    await self._retire_failed_setup(root_id)
                    return NotesSyncControlResult(False, "failed", "review_settings")
            if attached and persisted and logical_folder_id is not None:
                await self._maintenance_offload(
                    self._store.record_root_activation_recovery,
                    root_id,
                    logical_folder_id,
                )
                self._setup_reviews.pop(root_id, None)
                self._reviews.pop(root_id, None)
                self._blocked_roots.add(root_id)
                self._durably_blocked_roots.add(root_id)
                await self._publish(
                    root_id,
                    "needs_attention",
                    "review_settings",
                    persist=False,
                )
                return NotesSyncControlResult(
                    False, "needs_attention", "review_settings"
                )
            if isinstance(error, ValueError):
                raise
            if persisted:
                await self._publish(root_id, "failed", "review_changes")
                return NotesSyncControlResult(False, "failed", "review_changes")
            raise RuntimeError("root_activation_persistence_failed") from None
        self._setup_reviews.pop(root_id, None)
        self._reviews.pop(root_id, None)
        if selected:
            try:
                results = await self._execute(active_root, authority, selected)
            except Exception:
                return NotesSyncControlResult(False, "failed", "review_changes")
            applied_count = sum(
                getattr(result, "state", None) is NotesSyncOperationState.COMPLETED
                for result in results
            )
            if len(results) != len(selected):
                await self._publish(root_id, "partial", "review_changes")
                return NotesSyncControlResult(
                    False, "partial", "review_changes", applied_count
                )
            if any(
                getattr(result, "state", None) is not NotesSyncOperationState.COMPLETED
                for result in results
            ):
                current = self._root_status.get(
                    root_id, ("needs_attention", "review_changes", None)
                )
                return NotesSyncControlResult(
                    False, current[0], current[1], applied_count
                )
        else:
            applied_count = 0
            await self._publish(root_id, "up_to_date", "sync_now")
        self._start_watcher()
        return NotesSyncControlResult(True, "up_to_date", "sync_now", applied_count)

    @producer_call
    async def retarget_root(
        self, root_id: str, *_args: object
    ) -> NotesSyncControlResult:
        return await self._blocked_control(root_id)

    @producer_call
    async def disconnect_root(
        self, root_id: str, *_args: object
    ) -> NotesSyncControlResult:
        return await self._blocked_control(root_id)

    async def _blocked_control(self, root_id: str) -> NotesSyncControlResult:
        self._require_cutover(root_id)
        await self._publish(root_id, "needs_attention", "review_settings")
        return NotesSyncControlResult(False, "needs_attention", "review_settings")

    def _require_cutover(self, root_id: str) -> None:
        validate_notes_sync_opaque_id(root_id, field_name="root_id")
        if not self._admission_open:
            raise RuntimeError("notes_sync_cutover_not_admitted")

    def _require_authority(self, root_id: str, operation: str) -> object:
        admission = self._admissions.get(root_id)
        if admission is None:
            raise RuntimeError("root_lease_required")
        try:
            return admission.require_authority(operation)
        except Exception:
            raise RuntimeError("root_lease_required") from None

    def _admit_task(self, root_id: str) -> asyncio.Task[object]:
        self._require_cutover(root_id)
        if root_id in self._closed_roots:
            raise RuntimeError("root_admission_closed")
        return self._register_task(root_id)

    def _register_task(self, root_id: str) -> asyncio.Task[object]:
        """Make this coroutine's store work visible to settle()/shutdown.

        task-21101 review round: pause_root, resume_root, and review_setup
        touch the held-connection store but were invisible to settle(), so
        _shutdown_once could close the store while their pool thread held a
        checked-out connection. Unlike _admit_task, registration does not
        gate on _closed_roots -- resume_root must run on a closed root, and
        pause_root closes its own root as it starts.
        """

        task = asyncio.current_task()
        if task is None:
            raise RuntimeError("runtime_task_required")
        self._active_tasks.setdefault(root_id, set()).add(task)
        return task

    def _finish_task(self, root_id: str, task: asyncio.Task[object]) -> None:
        tasks = self._active_tasks.get(root_id)
        if tasks is None:
            return
        tasks.discard(task)
        if not tasks:
            self._active_tasks.pop(root_id, None)

    async def _settle_root(self, root_id: str) -> None:
        current = asyncio.current_task()
        tasks = tuple(
            task
            for task in (
                *self._active_tasks.get(root_id, ()),
                self._hint_tasks.get(root_id),
            )
            if task is not None and task is not current
        )
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    async def _publish(
        self,
        root_id: str,
        status: str,
        next_action: str,
        *,
        action_id: str | None = None,
        persist: bool = True,
    ) -> None:
        if persist:
            await self._maintenance_offload(
                self._store.update_root_status, root_id, status
            )
        snapshot = NotesSyncRootRuntimeSnapshot(
            root_id,
            status,
            next_action,
            action_id,
            published_at=time.time(),
            display_name=self._root_names.get(root_id, ""),
        )
        self._root_status[root_id] = snapshot
        self._notify_status_listeners(snapshot)

    def add_status_listener(
        self, listener: Callable[[NotesSyncRootRuntimeSnapshot], None]
    ) -> None:
        """Tell ``listener`` about every root status publication (TASK-34000.2).

        Idempotent per listener object. The listener runs on whatever thread
        ``_publish`` runs on, right after ``_root_status`` is written; it must
        marshal to its own thread itself. An exception it raises is logged
        as metadata and never reaches the publishing pass.

        Args:
            listener: Called with the published ``NotesSyncRootRuntimeSnapshot``.

        Raises:
            TypeError: If ``listener`` is not callable.
        """

        if not callable(listener):
            raise TypeError("listener must be callable.")
        if listener not in self._status_listeners:
            self._status_listeners.append(listener)

    def remove_status_listener(
        self, listener: Callable[[NotesSyncRootRuntimeSnapshot], None]
    ) -> None:
        """Stop telling ``listener``; unknown listeners are ignored."""

        try:
            self._status_listeners.remove(listener)
        except ValueError:
            pass

    def _notify_status_listeners(self, snapshot: NotesSyncRootRuntimeSnapshot) -> None:
        # TASK-34000.50: a notification carries the live ``watching`` fact at
        # the moment it is sent, like ``snapshot()`` does; the stored
        # publication keeps the field's default.
        snapshot = self._with_watching(snapshot)
        for listener in tuple(self._status_listeners):
            try:
                listener(snapshot)
            except Exception as error:  # noqa: BLE001 - a listener never breaks a pass
                logger.debug(
                    "notes_sync_status_listener_failed",
                    error_type=type(error).__name__,
                )

    async def shutdown(self) -> None:
        """Close admission, stop hints, settle work, then release leases once."""

        self._closing = True
        self._admission_open = False
        if self._shutdown_task is None:
            self._shutdown_task = asyncio.create_task(
                self._shutdown_once(), name="notes_sync_runtime_shutdown"
            )
        shutdown_task = self._shutdown_task
        cancellation: asyncio.CancelledError | None = None
        while True:
            try:
                await asyncio.shield(shutdown_task)
            except asyncio.CancelledError as error:
                if shutdown_task.done():
                    await shutdown_task
                cancellation = cancellation or error
                continue
            break
        if self._status == "failed" and self._shutdown_task is shutdown_task:
            self._shutdown_task = None
        if cancellation is not None:
            raise cancellation

    async def _shutdown_once(self) -> None:
        self._admission_open = False
        self._status = "stopping"
        self._next_action = "wait"
        if self._watcher is not None:
            await self._watcher.stop()
        if self._watcher_task is not None:
            await asyncio.gather(self._watcher_task, return_exceptions=True)
        if (
            self._start_task is not None
            and self._start_task is not asyncio.current_task()
        ):
            await asyncio.gather(self._start_task, return_exceptions=True)
        await self.settle()
        # Cancelling an awaiting command does not end its shielded native read.
        # Retire those workers before closing adapter resources or store caches.
        while self._maintenance_pending:
            await asyncio.gather(
                *tuple(self._maintenance_pending), return_exceptions=True
            )
        close_adapter = getattr(self._adapter, "close", None)
        if callable(close_adapter):
            try:
                close_adapter()
            except Exception:
                pass
        close_failed = False
        if self._coordinator is not None:
            for root_id, lease in tuple(self._leases.items()):
                try:
                    await self._maintenance_offload(
                        self._coordinator.close_admission, lease, lambda: None
                    )
                except Exception:
                    close_failed = True
                    continue
                self._leases.pop(root_id, None)
                self._admissions.pop(root_id, None)
        # Release the store's held per-thread connections (task-21101); the
        # store transparently re-opens if a later start() needs it again.
        # getattr-guarded like close_adapter above: tests supply fake stores.
        close_store = getattr(self._store, "close", None)
        if callable(close_store):
            try:
                await self._maintenance_offload(close_store)
            except Exception:
                pass
        if close_failed:
            self._status = "failed"
            self._next_action = "review_settings"
            return
        self._status = "stopped"
        self._next_action = "none"


def _receipt_ledger_reader(
    ledger_path: Path,
) -> Callable[[tuple[ImportSource, ...]], Mapping[str, "PriorImportObservation"]]:
    """Read Import once's receipt ledger, importing it only on first use.

    ADR-097: this module is resident at ``_ui_ready``, so a module-level
    import of ``note_import_receipts`` would drag it -- and the execution
    models it pulls in -- onto the boot path for a read that only ever
    happens during a sync pass.

    Args:
        ledger_path: Database file holding Import once's receipts.

    Returns:
        A callable mapping discovered sources to their prior-import
        observations.
    """

    def _read(
        sources: tuple[ImportSource, ...],
    ) -> Mapping[str, "PriorImportObservation"]:
        from tldw_chatbook.Notes.note_import_receipts import (
            NoteImportReceiptRepository,
        )

        return NoteImportReceiptRepository(ledger_path).prior_imported_notes_read_only(
            sources
        )

    return _read


def build_notes_sync_runtime_owner(
    *,
    notes_scope_service: object,
    cutover_admitted: bool,
    profile_process_is_sole: bool,
    database_path: Path | str,
    migrate_legacy: Callable[[], object] | None = None,
    adapter: _RuntimeAdapter | None = None,
    coordinator: object | Callable[[], object] | None = None,
    watcher_factory: Callable[[Callable[[str], object]], object] | None = None,
    file_notes_binding: Callable[[], object | None] | None = None,
    local_user_id: str | None = None,
    recovery_capacity_bytes: int | None = None,
    start_evidence: Callable[[], bool] | None = None,
    review_imported_notes: Callable[[], bool] | None = None,
    watcher_interval_seconds: float | None = None,
    watcher_max_interval_seconds: float | None = None,
) -> NotesSyncRuntimeOwner:
    """Build the application-owned lasting-sync runtime.

    ``start_evidence`` (TASK-21112) gates the boot-time start: when it
    reports False, :meth:`NotesSyncRuntimeOwner.start` defers inert without
    creating the state database; first-time setup forces the start later.
    ``watcher_interval_seconds`` / ``watcher_max_interval_seconds`` shape the
    default polling watcher's idle backoff; ``None`` keeps its defaults.
    """

    if notes_scope_service is None:
        raise ValueError("notes_scope_service is required.")
    if migrate_legacy is None:
        raise ValueError("the idempotent migrate_legacy callable is required.")
    path = Path(database_path)
    store = NotesDeviceStateStore(path)
    if adapter is None:
        if not isinstance(notes_scope_service, NotesScopeService):
            raise TypeError("notes_scope_service must be a NotesScopeService.")
        if type(local_user_id) is not str or not local_user_id:
            raise ValueError("local_user_id is required for lasting sync.")
        if type(recovery_capacity_bytes) is not int or recovery_capacity_bytes <= 0:
            raise ValueError("recovery_capacity_bytes must be positive.")
        adapter = _ProductionRuntimeAdapter(
            store,
            notes_scope_service,
            local_user_id=local_user_id,
            recovery_capacity_bytes=recovery_capacity_bytes,
            # task-32605: Import once's receipt ledger is in this same file.
            prior_imports=_receipt_ledger_reader(path),
        )
    selected_coordinator = coordinator or (
        lambda: NotesSyncRootCoordinator(path.parent / "notes_sync_locks")
    )
    owner_holder: dict[str, NotesSyncRuntimeOwner] = {}
    watcher_intervals: dict[str, float] = {}
    if watcher_interval_seconds is not None:
        watcher_intervals["interval_seconds"] = float(watcher_interval_seconds)
    if watcher_max_interval_seconds is not None:
        watcher_intervals["max_interval_seconds"] = float(watcher_max_interval_seconds)
    selected_watcher_factory = watcher_factory or (
        lambda schedule: PollingNotesSyncWatcher(
            lambda: owner_holder["owner"]._changed_root_ids(),
            schedule,
            **watcher_intervals,
        )
    )
    owner = NotesSyncRuntimeOwner(
        store=store,
        migrate_legacy=migrate_legacy,
        coordinator=selected_coordinator,
        adapter=adapter,
        watcher_factory=selected_watcher_factory,
        file_notes_binding=file_notes_binding or (lambda: None),
        cutover_admitted=cutover_admitted,
        profile_process_is_sole=profile_process_is_sole,
        start_evidence=start_evidence,
        review_imported_notes=review_imported_notes,
    )
    owner_holder["owner"] = owner
    return owner


def build_notes_sync_legacy_migrator(
    *,
    database_path: Path | str,
    legacy_connection: Callable[[], sqlite3.Connection],
    settings: Mapping[str, object],
    note_scope_id: str,
    file_notes_binding: Callable[[], object | None],
    private_paths: Iterable[Path | str],
) -> Callable[[], object]:
    """Compose TASK-19008's exact idempotent migration for app startup."""

    store = NotesDeviceStateStore(database_path)
    selected_private_paths = tuple(private_paths)

    def migrate() -> object:
        binding = file_notes_binding()
        root_key = getattr(binding, "root_key", None)
        file_notes_roots = (root_key,) if isinstance(root_key, str) else ()
        snapshot = snapshot_legacy_notes_sync(
            legacy_connection(),
            settings,
            note_scope_id=note_scope_id,
            file_notes_roots=file_notes_roots,
            private_paths=selected_private_paths,
        )
        plan = plan_legacy_notes_sync_migration(snapshot)
        return persist_legacy_notes_sync_migration(store, plan)

    return migrate


def build_notes_sync_import_reviewer(
    *,
    database_path: Path | str,
    core: CharactersRAGDB,
    note_scope_id: str,
    file_notes_binding: Callable[[], object | None],
    private_paths: Iterable[Path | str],
) -> Callable[[], bool]:
    """Build receipt-backed candidate review without opening either store.

    Args:
        database_path: Existing selected device-private Notes store.
        core: Actual selected application Core owner.
        note_scope_id: Canonical local Notes scope.
        file_notes_binding: Current native FileNotes binding accessor.
        private_paths: Application paths excluded by native root admission.

    Returns:
        A callback reporting whether any link needs folder-setup review.
    """
    store = NotesDeviceStateStore(database_path)
    selected_private_paths = tuple(private_paths)

    def review() -> bool:
        from tldw_chatbook.Chat.console_trace_read_budget import _TraceReadBudget

        from .notes_sync_legacy import (
            _core_import_read,
            _persist_imported_notes,
            _plan_imported_notes,
        )

        budget = _TraceReadBudget()
        try:
            # The private owner's first connection performs schema writes. Establish
            # actual work with constant-row reads, then prime it outside Core's TX.
            with _core_import_read(core) as connection:
                budget.container(2)
                linked = connection.execute(
                    "SELECT 1 FROM notes WHERE deleted=0 AND (is_externally_synced=1 OR file_path_on_disk IS NOT NULL OR relative_file_path_on_disk IS NOT NULL OR sync_root_folder IS NOT NULL) LIMIT 1"
                ).fetchone()
                receipt = (
                    connection.execute(
                        "SELECT 1 FROM mobile_consolidation_batches WHERE substr(batch_key,1,4)='chat' LIMIT 1"
                    ).fetchone()
                    if linked is not None
                    else None
                )
            if receipt is None:
                return False
            current = getattr(core._local, "conn", None)
            if current is not None and current.in_transaction:
                raise ValueError("canonical_snapshot_still_borrowed")
            store.initialize()
            binding = file_notes_binding()
            root_key = getattr(binding, "root_key", None)
            budget.container(1)
            file_roots = (root_key,) if isinstance(root_key, str) else ()
            with _core_import_read(core) as connection:
                plan, warning = _plan_imported_notes(
                    connection,
                    store,
                    budget,
                    note_scope_id=note_scope_id,
                    file_notes_roots=file_roots,
                    private_paths=selected_private_paths,
                )
            current = getattr(core._local, "conn", None)
            if plan is not None and current is not None and current.in_transaction:
                raise ValueError("canonical_snapshot_still_borrowed")
            if plan is not None:
                _persist_imported_notes(
                    store,
                    plan,
                    budget,
                    note_scope_id=note_scope_id,
                    file_notes_roots=file_roots,
                    private_paths=selected_private_paths,
                )
            return warning
        finally:
            store.close()

    return review


__all__ = [
    "CUTOVER_MARKER",
    "NOTES_SYNC_ATTENTION_STATUSES",
    "NotesSyncControlResult",
    "NotesSyncRootRuntimeSnapshot",
    "NotesSyncRootSetup",
    "RuntimeBindingLabel",
    "RuntimeConflictHistoryRow",
    "RuntimeConflictLabel",
    "RuntimeConflictReceipt",
    "RuntimeWriteReceipt",
    "NotesSyncRuntimeOwner",
    "NotesSyncRuntimeSnapshot",
    "build_notes_sync_legacy_migrator",
    "build_notes_sync_import_reviewer",
    "build_notes_sync_runtime_owner",
]
