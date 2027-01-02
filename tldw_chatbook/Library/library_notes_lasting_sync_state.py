"""Immutable, privacy-bounded presentation state for lasting Notes sync."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta, tzinfo
from enum import StrEnum
from math import ceil
from typing import TYPE_CHECKING, Literal
from unicodedata import normalize

from loguru import logger

from tldw_chatbook.Library.library_shell_state import back_cue_label
from tldw_chatbook.Notes.notes_sync_conflicts import (
    ConflictComparison,
    ConflictHistoryRow,
    ConflictReceipt,
    ConflictSelection,
    NotesSyncConflictChoice,
    eligible_conflict_reason,
)
from tldw_chatbook.Notes.note_import_discovery import _MESSAGES as _DISCOVERY_MESSAGES
from tldw_chatbook.Notes.notes_sync_models import (
    NOTES_SYNC_MANUAL_APPLY_ACTION_KINDS,
    NotesSyncActionKind,
    normalize_notes_sync_relative_path,
    validate_notes_sync_digest,
    validate_notes_sync_opaque_id,
    validate_notes_sync_reason_code,
)
from tldw_chatbook.Notes.notes_sync_reconciler import (
    ManagedPlacementEffectKind,
    ReconciliationAttentionKind,
    ReconciliationItemSkip,
    ReconciliationPlan,
    ReconciliationSkipKind,
)
from tldw_chatbook.Utils.Utils import elide_path_middle

if TYPE_CHECKING:
    from tldw_chatbook.Notes.notes_sync_runtime import (
        RuntimeBindingLabel,
        RuntimeWriteReceipt,
    )

def _row_effect(message: str) -> str:
    """Return one Import once reason as a review row's effect.

    A row is `path · effect · where`, so it takes the reason's first sentence
    and leaves the advice that follows it ("Restore these notes in Obsidian
    to import them.") to Import once's roomier receipt.
    """

    return message.split(". ")[0].rstrip(".")


def visible_sync_path(skip: ReconciliationItemSkip) -> str:
    """Return a skipped entry's path, safe to put on a review row.

    A name sync cannot use is kept as it is on disk, where a carriage return or a
    zero-width joiner would break the row or stay unseen. Each character that
    makes the name unusable is shown as its code point: ``Icon<U+000D>``.

    Args:
        skip: One entry the plan leaves alone.

    Returns:
        The path as printable text that a review row accepts.
    """

    if skip.reason_code != "nested_unsafe_name":
        return skip.relative_path

    def shown(name: str, top: bool) -> str:
        first = len(name) - len(name.lstrip())
        last = len(name.rstrip())
        text = "".join(
            character
            if first <= index < last
            and character.isprintable()
            # "A:B.md" at the top of the folder reads as a Windows drive.
            and not (top and index == 1 and character == ":")
            # Notes also reads a full-width slash as a slash.
            and not {"/", "\\"} & set(normalize("NFKC", character))
            else f"<U+{ord(character):04X}>"
            for index, character in enumerate(name)
        )
        # The row takes 255 characters per name; the end is what tells files apart.
        if len(text) <= 255:
            return text
        mark = text.find("<U+")
        head = text[:120]
        if 110 < mark < len(text) - 120:  # the cut must not hide what is wrong
            head = f"{text[:50]}…{text[mark : mark + 60]}"
        return f"{head}…{text[-120:]}"

    names = skip.relative_path.split("/")
    path = "/".join(shown(name, not depth) for depth, name in enumerate(names))
    # And the row takes 4096 characters in all; again the end is kept, from a
    # whole name on: a cut inside "a.." would leave a "..", which it refuses.
    if len(path) <= 4096:
        return path
    return "…" + path[path.index("/", len(path) - 4095) :]


#: task-32535: DERIVED from Import once's own copy, not re-typed beside it —
#: the guide now promises both paths skip the same files for the same reasons,
#: so the two surfaces must not be able to drift.
#: TASK-34000.16: a file the walk could not read as sync text is a row that
#: names the file, says what is wrong in plain words and what to do. Keyed
#: by the filesystem's own gate codes (``FILE_GATE_REASON_CODES``); the
#: equality test in ``Tests/Library/test_library_notes_lasting_sync_state.py``
#: fails if either side grows alone.
_FILE_GATE_SKIP_EFFECTS: dict[str, str] = {
    "unsupported_encoding": (
        "Not UTF-8 text — convert it to UTF-8 or move it out of the folder"
    ),
    "mixed_newlines": "Mixed line endings — save it with one style",
    "unsupported_newline": (
        "Older Mac line endings — save it with Unix or Windows line endings"
    ),
    "unsupported_metadata": "Not writable by you — make it writable",
    "max_file_bytes_exceeded": "Larger than 10 MB — move it out of the folder",
    "non_regular": "Not an ordinary file — move it out of the folder",
    "multiple_links": "More than one name on disk — leave a single copy",
    "link_or_reparse": "A link, not a file — move it out of the folder",
    "target_changed_during_read": "Changed while it was being read — Check again",
    "operation_failed": (
        "Couldn't be read — check that you can open it, then Check again"
    ),
    "nested_unsafe_name": (
        "Its name has a character sync can't use, or a space at the start or end "
        "— rename it if it should sync"
    ),
}
_ITEM_SKIP_EFFECTS = (
    {
        reason: _row_effect(message)
        for reason, message in _DISCOVERY_MESSAGES.items()
        if reason.startswith("obsidian_")
    }
    | {
        # task-32605: Import once has no counterpart sentence for this -- it is
        # the one skip that exists because the OTHER path already ran.
        "already_imported": "Already imported by Import once — left as it is",
    }
    | _FILE_GATE_SKIP_EFFECTS
)
_DESTINATION_MAX_CHARS = 1024

LastingSyncReviewSource = Literal["setup", "root", "migration"]
LastingSyncPhase = Literal[
    "choose",
    "configure",
    "checking",
    "review",
    "activating",
    "receipt",
    "history",
    "roots",
]

_DIRECTIONS = frozenset({"bidirectional", "folder_to_notes", "notes_to_folder"})
_DESTINATIONS = frozenset({"local", "server"})
_PHASES = frozenset(
    {
        "choose",
        "configure",
        "checking",
        "review",
        "activating",
        "receipt",
        "history",
        "roots",
    }
)
_ROOT_STATUSES = frozenset(
    {
        "active",
        "awaiting_cutover",
        "up_to_date",
        "changes_available",
        "paused",
        "offline",
        "passive",
        "needs_attention",
        "partial",
        "failed",
        "unsupported",
        "starting",
        "stopped",
        "stopping",
    }
)
_ROOT_NEXT_ACTIONS = frozenset(
    {
        "sync_now",
        "review_changes",
        "resume_sync",
        "reconnect_folder",
        "open_active_process",
        "review_settings",
        "review_migration",
        "resolve_cleanup",
        "wait",
        "none",
        "apply_reviewed",
        "finish_upgrade",
        "close_other_process_and_restart",
    }
)
LASTING_SYNC_HISTORY_PAGE_SIZE = 100
_SQLITE_INTEGER_MAX = 2**63 - 1


class LastingSyncApplyBlocker(StrEnum):
    """Typed reason the reviewed subset cannot be applied."""

    NONE = "none"
    NOTHING_SELECTED = "nothing_selected"
    STALE_REVIEW = "stale_review"
    ACTIVATION_REVIEW = "activation_review"
    DELETION_REVIEW = "deletion_review"
    MANAGED_PLACEMENT = "managed_placement"
    ROOT_OR_CAPABILITY = "root_or_capability"
    UNSUPPORTED_ATTENTION = "unsupported_attention"


_CHOICE_LABELS = {
    NotesSyncConflictChoice.KEEP_FILE: "Keep file",
    NotesSyncConflictChoice.KEEP_NOTE: "Keep note",
    NotesSyncConflictChoice.KEEP_BOTH: "Keep both",
    NotesSyncConflictChoice.SKIP: "Skip for now",
}


@dataclass(frozen=True, slots=True, repr=False)
class LastingSyncSetup:
    """Fields shown on the explicit root-detail surface only."""

    display_name: str = ""
    folder: str = ""
    destination: str = "local"
    note_scope_id: str = "local_note"
    direction: str = "bidirectional"
    server_available: bool = False
    server_disabled_reason: str = (
        # task-32623: a hyphen here was the one exception to the em dash
        # this screen otherwise uses throughout, including its own
        # `_disabled_action_label` grammar in library_note_import_canvas.py.
        "Unavailable — server sync-folder capability not installed"
    )
    validation_message: str = "Choose a display name, folder, and local destination."
    can_check: bool = False
    obsidian_vault: bool = False
    """Whether the chosen folder carries Obsidian's own ``.obsidian/`` marker."""
    obsidian_mode: bool = True
    """Whether a detected vault's folders and empty files are skipped.

    task-32535: default-on, as Import once offers it. It only means anything
    for a detected vault -- a plain folder is never treated as one.
    """

    def __post_init__(self) -> None:
        if self.destination not in _DESTINATIONS:
            raise ValueError("unknown destination")
        if self.direction not in _DIRECTIONS:
            raise ValueError("unknown direction")
        if any(
            type(value) is not str or len(value) > 4096 or "\n" in value
            for value in (
                self.display_name,
                self.folder,
                self.note_scope_id,
                self.server_disabled_reason,
                self.validation_message,
            )
        ):
            raise ValueError("setup text must be bounded single-line text")
        if any(
            type(value) is not bool
            for value in (
                self.server_available,
                self.can_check,
                self.obsidian_vault,
                self.obsidian_mode,
            )
        ):
            raise TypeError("setup flags must be booleans")

    def __repr__(self) -> str:
        return "LastingSyncSetup(<private root detail>)"


@dataclass(frozen=True, slots=True, repr=False)
class LastingSyncReviewRow:
    """One bounded reviewed effect row: what file, what happens, where.

    task-32535: ``relative_path`` and ``destination`` name the file and the
    Library folder it lands in (Import once's row grammar); ``reason`` is the
    machine reason code behind a skipped row. Absolute paths never appear.
    """

    item_id: str
    category: str
    effect: str
    choices: tuple[str, ...] = ()
    action_id: str | None = None
    conflict_eligible: bool = False
    selected_choice: NotesSyncConflictChoice | None = None
    selected_label: str = ""
    conflict_title: str = ""
    conflict_relative_path: str = ""
    relative_path: str = ""
    destination: str = ""
    reason: str = ""

    def __post_init__(self) -> None:
        if (
            type(self.conflict_title) is not str
            or type(self.conflict_relative_path) is not str
        ):
            raise TypeError("conflict labels must be strings")
        if any(
            type(value) is not str
            for value in (self.relative_path, self.destination, self.reason)
        ):
            raise TypeError("row labels must be strings")
        if self.relative_path:
            object.__setattr__(
                self,
                "relative_path",
                normalize_notes_sync_relative_path(self.relative_path),
            )
        if len(self.destination) > _DESTINATION_MAX_CHARS or "\n" in self.destination:
            raise ValueError("destination must be bounded single-line text")
        validate_notes_sync_reason_code(self.reason or None)
        if type(self.choices) is not tuple:
            raise TypeError("choices must be a tuple")
        validate_notes_sync_opaque_id(self.item_id, field_name="item_id")
        if self.action_id is not None:
            validate_notes_sync_opaque_id(self.action_id, field_name="action_id")
        if type(self.conflict_eligible) is not bool:
            raise TypeError("conflict_eligible must be a boolean")
        if (
            self.selected_choice is not None
            and type(self.selected_choice) is not NotesSyncConflictChoice
        ):
            raise TypeError("selected_choice must be a NotesSyncConflictChoice")
        if self.selected_choice is not None and not self.conflict_eligible:
            raise ValueError("only eligible conflicts may be selected")
        if any(
            type(value) is not str or not value or len(value) > 160 or "\n" in value
            for value in self.choices
        ):
            raise ValueError("choices must be bounded display labels")
        if any(
            type(value) is not str or not value or len(value) > 240 or "\n" in value
            for value in (self.category, self.effect)
        ):
            raise ValueError("review labels must be bounded single-line text")
        expected_label = (
            f"Selected: {_CHOICE_LABELS[self.selected_choice]}"
            if self.selected_choice is not None
            else ""
        )
        if self.selected_label != expected_label:
            raise ValueError("selected_label must match selected_choice")
        if self.conflict_title:
            if (
                not self.conflict_eligible
                or len(self.conflict_title) > 160
                or "\n" in self.conflict_title
                or "\r" in self.conflict_title
            ):
                raise ValueError("conflict_title must be a bounded conflict label")
        if self.conflict_relative_path:
            if not self.conflict_eligible:
                raise ValueError("only eligible conflicts may carry relative_path")
            object.__setattr__(
                self,
                "conflict_relative_path",
                normalize_notes_sync_relative_path(self.conflict_relative_path),
            )
        if bool(self.conflict_title) != bool(self.conflict_relative_path):
            raise ValueError(
                "conflict title and relative_path must be projected together"
            )

    def __repr__(self) -> str:
        """Keep private note labels out of logs and diagnostic projections."""

        return "LastingSyncReviewRow(<private>)"


def review_group_key(row: LastingSyncReviewRow) -> tuple[str, str]:
    """Return the heading one review row belongs under.

    task-32535: every skipped row shares one "Skipped" heading whatever its
    reason, and every other row groups by its effect. Defined here, beside the
    row, because the canvas groups by it and the review counts by it -- two
    copies of this rule is how a heading starts disagreeing with its group.
    """

    return (row.category, "" if row.category == "skipped" else row.effect)


@dataclass(frozen=True, slots=True, repr=False)
class LastingSyncReview:
    """One paged mutation-free reconciliation projection."""

    root_id: str = ""
    observation_token: str = ""
    safe_count: int = 0
    unchanged_count: int = 0
    attention_count: int = 0
    skip_count: int = 0
    managed_count: int = 0
    rows: tuple[LastingSyncReviewRow, ...] = ()
    group_totals: tuple[tuple[str, str, int], ...] = ()
    """(category, effect, total) over EVERY page of this review (task-32535).

    `rows` is one page, so a heading counted from it claims a page's count as
    the group's size -- the task-32250 defect, in the review this task exists
    to make truthful.
    """
    page: int = 1
    page_count: int = 1
    stale: bool = False
    next_action: str = "Check changes"
    activation: bool = False
    can_apply: bool = False
    apply_blocker: LastingSyncApplyBlocker = LastingSyncApplyBlocker.NOTHING_SELECTED
    source: LastingSyncReviewSource | None = None
    activation_blockers: tuple[str, ...] = ()
    """TASK-34000.16 fix round 1 (I-2): one line per migrated candidate whose
    OWN file the walk could not read (``<file> · <what is wrong — what to
    do>``; the skip's ``bound`` marker, fix round 2). A migration cannot
    activate while one exists -- the runtime would refuse it after creating
    the folder -- so Activate is held and the status line names them. Always
    empty for a setup review, and for a refused file no candidate is tied to.
    The lines carry the user's file name RAW: a Rich-markup surface (a
    tooltip) must ``escape_markup`` them; the ``markup=False`` status line
    takes them as they are."""
    activated: bool = False
    """TASK-34000.30 (N-35, AC#6): this review's root was activated from it.
    ``source`` stays "setup" (abandon and recheck read it), so this is what
    lets the receipt reach the now-active root's Resolution history."""

    @property
    def history_reachable(self) -> bool:
        """Whether Resolution history can be opened for this review's root."""

        return self.source in {"root", "migration"} or self.activated

    @property
    def can_activate(self) -> bool:
        """Whether Activate reviewed root may be offered for this review."""

        return (
            self.activation
            and self.attention_count == 0
            and not self.activation_blockers
        )

    def __post_init__(self) -> None:
        if type(self.root_id) is not str or type(self.observation_token) is not str:
            raise TypeError("review identifiers must be strings")
        if type(self.activation_blockers) is not tuple or any(
            type(item) is not str or not item for item in self.activation_blockers
        ):
            raise TypeError("activation_blockers must be a tuple of non-empty strings")
        if self.root_id:
            validate_notes_sync_opaque_id(self.root_id, field_name="root_id")
        if self.observation_token:
            validate_notes_sync_digest(
                self.observation_token, field_name="observation_token"
            )
        if any(
            type(value) is not int or value < 0
            for value in (
                self.safe_count,
                self.unchanged_count,
                self.attention_count,
                self.skip_count,
                self.managed_count,
            )
        ):
            raise ValueError("review counts must be non-negative exact integers")
        if type(self.rows) is not tuple or any(
            type(row) is not LastingSyncReviewRow for row in self.rows
        ):
            raise TypeError("rows must be a tuple of review rows")
        if len(self.rows) > 100:
            raise ValueError("review rows must be bounded to one page")
        if type(self.group_totals) is not tuple or any(
            type(entry) is not tuple
            or len(entry) != 3
            or type(entry[0]) is not str
            or type(entry[1]) is not str
            or type(entry[2]) is not int
            or entry[2] < 1
            for entry in self.group_totals
        ):
            raise TypeError("group_totals must be (category, effect, count) triples")
        if (
            type(self.stale) is not bool
            or type(self.activation) is not bool
            or type(self.activated) is not bool
        ):
            raise TypeError("review flags must be booleans")
        if type(self.can_apply) is not bool:
            raise TypeError("can_apply must be a boolean")
        if self.source is not None and type(self.source) is not str:
            raise TypeError("review source must be an exact string or None")
        if self.source not in {None, "setup", "root", "migration"}:
            raise ValueError("review source must be setup, root, migration, or None")
        if type(self.apply_blocker) is not LastingSyncApplyBlocker:
            raise TypeError("apply_blocker must be a LastingSyncApplyBlocker")
        if self.can_apply != (self.apply_blocker is LastingSyncApplyBlocker.NONE):
            raise ValueError("can_apply must match apply_blocker")
        if (
            type(self.page) is not int
            or type(self.page_count) is not int
            or self.page < 1
            or self.page_count < 1
            or self.page > self.page_count
        ):
            raise ValueError("review page must be within page_count")
        if (
            type(self.next_action) is not str
            or not self.next_action
            or len(self.next_action) > 120
            or "\n" in self.next_action
        ):
            raise ValueError("next_action must be a bounded display label")

    def __repr__(self) -> str:
        return (
            "LastingSyncReview("
            f"safe={self.safe_count}, attention={self.attention_count}, "
            f"skipped={self.skip_count}, managed={self.managed_count}, "
            f"page={self.page}/{self.page_count}, stale={self.stale})"
        )


#: The longest label an item row holds. A display projection shortens longer
#: text to this (TASK-34000.30 fix round 1: a synced path may be 4096 long).
ITEM_LABEL_MAX_CHARS = 160


def _validate_item_label(value: str) -> None:
    if (
        type(value) is not str
        or not value
        or len(value) > ITEM_LABEL_MAX_CHARS
        or "\n" in value
        or "\r" in value
    ):
        raise ValueError("item_label must be bounded single-line text")


@dataclass(frozen=True, slots=True, repr=False)
class LastingSyncReceiptRow:
    """One fresh bounded at-action receipt."""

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
        return "LastingSyncReceiptRow(<private>)"


@dataclass(frozen=True, slots=True, repr=False)
class LastingSyncHistoryRow:
    """One fresh bounded durable resolution-history row."""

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
        return "LastingSyncHistoryRow(<private>)"


@dataclass(frozen=True, slots=True, repr=False)
class LastingSyncHistory:
    """One bounded newest-first durable history page."""

    root_id: str = ""
    rows: tuple[LastingSyncHistoryRow, ...] = ()
    page: int = 1
    has_next: bool = False
    unavailable: bool = False

    def __post_init__(self) -> None:
        if type(self.root_id) is not str:
            raise TypeError("history root_id must be a string")
        if self.root_id:
            validate_notes_sync_opaque_id(self.root_id, field_name="root_id")
        if type(self.rows) is not tuple or any(
            type(row) is not LastingSyncHistoryRow for row in self.rows
        ):
            raise TypeError("history rows must be a tuple of history rows")
        if len(self.rows) > 100:
            raise ValueError("history rows must be bounded to one page")
        validate_lasting_sync_history_page(self.page)
        if type(self.has_next) is not bool or type(self.unavailable) is not bool:
            raise TypeError("history flags must be booleans")

    def __repr__(self) -> str:
        return (
            "LastingSyncHistory("
            f"rows={len(self.rows)}, page={self.page}, "
            f"has_next={self.has_next}, unavailable={self.unavailable})"
        )


def validate_lasting_sync_history_page(page: int) -> int:
    """Return a SQLite-safe page offset for one bounded history projection.

    Args:
        page: One-based history page number.

    Returns:
        The zero-based SQLite row offset for ``page``.

    Raises:
        ValueError: If ``page`` is not a positive integer or its offset would
            exceed SQLite's integer range.
    """

    if type(page) is not int or page < 1:
        raise ValueError("history page must be a positive integer")
    largest_page = (_SQLITE_INTEGER_MAX // LASTING_SYNC_HISTORY_PAGE_SIZE) + 1
    if page > largest_page:
        raise ValueError("history page offset exceeds SQLite's integer range")
    return (page - 1) * LASTING_SYNC_HISTORY_PAGE_SIZE


@dataclass(frozen=True, slots=True)
class LastingSyncRootRow:
    """Path-free root list row; paths belong only in a selected detail form."""

    root_id: str
    display_name: str
    status: str
    next_action: str
    status_label: str
    next_action_label: str
    action_id: str | None = None
    #: task-32534 AC#1: "" or "Check failed — <reason>" -- the last refused
    #: action on this root, rendered beside the status so a failure is never
    #: shown next to a stale "✓ Up to date".
    failure: str = ""
    #: The action that failure points at, or "". It rides ALONGSIDE
    #: ``next_action`` rather than replacing it, and ``status`` stays the
    #: runtime's own: fix round 1 -- an earlier version rewrote ``status`` to
    #: "needs_attention", which destroyed the canvas's ``check_blocked`` and
    #: Pause suppression for an offline or passive root, re-enabling a control
    #: the canvas deliberately blocks. Only the LABELS are overlaid.
    failed_action: str = ""

    def __post_init__(self) -> None:
        validate_notes_sync_opaque_id(self.root_id, field_name="root_id")
        if self.action_id is not None:
            validate_notes_sync_opaque_id(self.action_id, field_name="action_id")
        if self.status not in _ROOT_STATUSES:
            raise ValueError("unknown root status")
        if self.next_action not in _ROOT_NEXT_ACTIONS:
            raise ValueError("unknown root next action")
        if (
            not self.display_name.strip()
            or len(self.display_name) > 160
            or "/" in self.display_name
            or "\\" in self.display_name
        ):
            raise ValueError("display_name must be a bounded non-path label")
        if any(
            type(value) is not str or not value or len(value) > 160 or "\n" in value
            for value in (self.status_label, self.next_action_label)
        ):
            raise ValueError("root labels must be bounded single-line text")
        if type(self.failure) is not str or len(self.failure) > 160 or "\n" in self.failure:
            raise ValueError("failure must be bounded single-line text")
        if self.failed_action and self.failed_action not in _ROOT_NEXT_ACTIONS:
            raise ValueError("unknown root failed action")


@dataclass(frozen=True, slots=True, repr=False)
class LastingSyncWriteReceipt:
    """One completed lasting-sync write for the Receipts section (task-32534 AC#3)."""

    when: str
    effect: str
    relative_path: str
    note_title: str

    def __post_init__(self) -> None:
        for value in (self.when, self.effect, self.relative_path, self.note_title):
            _validate_item_label(value)

    def __repr__(self) -> str:
        return "LastingSyncWriteReceipt(<private>)"


#: task-32534 AC#3: what one completed journal row did, in the user's terms.
#: The journal names a direction ("update_file" = Notes -> disk); the row
#: has to say which side ended up carrying the text.
_RECEIPT_EFFECTS = {
    "create_file": "Created file from note",
    "update_file": "Wrote note to file",
    "move_file": "Moved file",
    "create_note": "Created note from file",
    "update_note": "Updated note from file",
    "resolve_keep_file": "Updated note from file",
    "resolve_keep_note": "Wrote note to file",
    "resolve_keep_both": "Updated note from file",
}


def project_write_receipt(receipt: RuntimeWriteReceipt) -> LastingSyncWriteReceipt:
    """One runtime write as a Receipts row, its labels shortened to fit.

    TASK-34000.30 fix round 1 (Critical 1): a synced file's relative path may
    run to 4096 characters, a row label to ``ITEM_LABEL_MAX_CHARS``. The path
    keeps its start and its file name around a middle ellipsis; the title
    (already bounded by the runtime) keeps its start.
    """

    title = receipt.note_title
    if len(title) > ITEM_LABEL_MAX_CHARS:
        title = f"{title[: ITEM_LABEL_MAX_CHARS - 1]}…"
    return LastingSyncWriteReceipt(
        datetime.fromtimestamp(receipt.completed_at / 1e9).strftime("%Y-%m-%d %H:%M"),
        _RECEIPT_EFFECTS.get(receipt.kind, "Synced"),
        elide_path_middle(receipt.relative_path, ITEM_LABEL_MAX_CHARS),
        title,
    )


#: TASK-34000.40 fix round 1 (review R0 I-1, M-1): the back control's words
#: when it returns to Manage sync folders. The Notes controller stamps it; the
#: canvas reads it to drop the receipt's second door to the same place.
LASTING_SYNC_BACK_TO_ROOTS_LABEL = back_cue_label("Sync folders")


@dataclass(frozen=True, slots=True)
class LibraryNotesLastingSyncSnapshot:
    """Complete immutable input for the two lasting-sync canvases."""

    phase: LastingSyncPhase
    lasting_available: bool
    setup: LastingSyncSetup
    review: LastingSyncReview
    roots: tuple[LastingSyncRootRow, ...]
    status_line: str
    receipt_line: str = ""
    comparison: ConflictComparison | None = None
    receipts: tuple[LastingSyncReceiptRow, ...] = ()
    receipts_unavailable: bool = False
    history: LastingSyncHistory = LastingSyncHistory()
    root_page: int = 1
    root_page_count: int = 1
    conflict_focus_binding_id: str | None = None
    write_receipts: tuple[LastingSyncWriteReceipt, ...] = ()
    back_label: str = back_cue_label("Notes")
    """TASK-34000.40 N-34: what the add-from-files canvas's back control says.
    It names where the control returns to -- "‹ Sync folders" for a review
    opened from Manage sync folders, else "‹ Notes". Fixed copy, set by the
    Notes controller from the route it entered by."""
    write_receipts_unreadable: int = 0
    """TASK-34000.30 (N-19): how many sync folders' write history could not be
    read at the last Receipts refresh. Receipts says so and offers Retry, and
    its "No writes yet" copy is shown only when this is zero."""
    write_receipts_read: bool = False
    """TASK-34000.30 (N-19): whether Receipts has been read at least once.
    Until then the section says it is reading -- "No writes yet" claims a
    read that has not happened (the list composes before its first read)."""
    import_review_required: bool = False

    def __post_init__(self) -> None:
        if type(self.import_review_required) is not bool:
            raise TypeError("import_review_required must be a boolean")
        if self.phase not in _PHASES:
            raise ValueError("unknown lasting-sync phase")
        if (
            type(self.back_label) is not str
            or not self.back_label
            or len(self.back_label) > 40
            or "\n" in self.back_label
        ):
            raise ValueError("back_label must be a short single-line label")
        if type(self.write_receipts) is not tuple or any(
            type(receipt) is not LastingSyncWriteReceipt
            for receipt in self.write_receipts
        ):
            raise TypeError("write_receipts must be a tuple of write receipts")
        if len(self.write_receipts) > 20:
            raise ValueError("write_receipts must be bounded to one page")
        if (
            type(self.write_receipts_unreadable) is not int
            or self.write_receipts_unreadable < 0
        ):
            raise ValueError("write_receipts_unreadable must be a non-negative integer")
        if type(self.write_receipts_read) is not bool:
            raise TypeError("write_receipts_read must be a boolean")
        if type(self.lasting_available) is not bool:
            raise TypeError("lasting_available must be a boolean")
        if (
            type(self.setup) is not LastingSyncSetup
            or type(self.review) is not LastingSyncReview
        ):
            raise TypeError("setup and review must be typed projections")
        if type(self.roots) is not tuple or any(
            type(root) is not LastingSyncRootRow for root in self.roots
        ):
            raise TypeError("roots must be a tuple of root rows")
        if (
            self.comparison is not None
            and type(self.comparison) is not ConflictComparison
        ):
            raise TypeError("comparison must be a ConflictComparison or None")
        if type(self.receipts) is not tuple or any(
            type(receipt) is not LastingSyncReceiptRow for receipt in self.receipts
        ):
            raise TypeError("receipts must be a tuple of receipt rows")
        if len(self.receipts) > 100:
            raise ValueError("receipts must be bounded to one page")
        if type(self.receipts_unavailable) is not bool:
            raise TypeError("receipts_unavailable must be a boolean")
        if type(self.history) is not LastingSyncHistory:
            raise TypeError("history must be a LastingSyncHistory")
        if self.conflict_focus_binding_id is not None:
            validate_notes_sync_opaque_id(
                self.conflict_focus_binding_id,
                field_name="conflict_focus_binding_id",
            )
        if len(self.roots) > 20:
            raise ValueError("roots must be bounded to one page")
        if (
            type(self.root_page) is not int
            or type(self.root_page_count) is not int
            or self.root_page < 1
            or self.root_page_count < 1
            or self.root_page > self.root_page_count
        ):
            raise ValueError("root page must be within root_page_count")
        if any(
            type(value) is not str or len(value) > 512 or "\n" in value
            for value in (self.status_line, self.receipt_line)
        ):
            raise ValueError("snapshot status text must be bounded single-line text")


def initial_lasting_sync_snapshot(
    *, lasting_available: bool = False
) -> LibraryNotesLastingSyncSnapshot:
    """Return the inert chooser snapshot used before atomic cutover."""

    if type(lasting_available) is not bool:
        raise TypeError("lasting_available must be a boolean")
    return LibraryNotesLastingSyncSnapshot(
        phase="choose",
        lasting_available=lasting_available,
        setup=LastingSyncSetup(),
        review=LastingSyncReview(),
        roots=(),
        # task-32612 AC#1: this line and the pane's own "Add files to Library
        # notes." heading were two thirds of a three-sentence stack that asked
        # the same question three times. The heading asks; this says where the
        # chooser stands.
        status_line="Nothing chosen yet.",
    )


def set_setup_value(
    snapshot: LibraryNotesLastingSyncSnapshot,
    field: str,
    value: str,
) -> LibraryNotesLastingSyncSnapshot:
    """Set one known setup value and recompute mutation-free validation."""

    if field not in {
        "display_name",
        "folder",
        "destination",
        "note_scope_id",
        "direction",
        "obsidian_vault",
        "obsidian_mode",
    }:
        raise ValueError("unknown setup field")
    if type(value) is not str:
        raise TypeError("setup values must be strings")
    if field == "destination" and value not in _DESTINATIONS:
        raise ValueError("unknown destination")
    if field == "direction" and value not in _DIRECTIONS:
        raise ValueError("unknown direction")
    if field.startswith("obsidian_"):
        if value not in {"on", "off"}:
            raise ValueError("obsidian flags are 'on' or 'off'")
        setting: str | bool = value == "on"
    else:
        setting = value

    setup = replace(snapshot.setup, **{field: setting})  # type: ignore[arg-type]
    missing: list[str] = []
    if not setup.display_name.strip():
        missing.append("display name")
    if not setup.folder.strip():
        missing.append("folder")
    if not setup.note_scope_id.strip():
        missing.append("local Notes destination")
    if setup.destination == "server":
        message = "Choose a local Notes destination; server folder sync is unavailable."
        can_check = False
    elif missing:
        message = f"Choose {', '.join(missing)}."
        can_check = False
    elif not snapshot.lasting_available:
        message = "Keeping a folder synced isn't ready on this profile yet."
        can_check = False
    else:
        message = ""
        can_check = True
    return replace(
        snapshot,
        setup=replace(setup, validation_message=message, can_check=can_check),
    )


def build_reconciliation_review(
    plan: ReconciliationPlan,
    *,
    page: int = 1,
    selections: tuple[ConflictSelection, ...] = (),
    stale: bool = False,
    activation: bool = False,
    labels: Mapping[str, RuntimeBindingLabel] | None = None,
    source: LastingSyncReviewSource | None = None,
) -> LastingSyncReview:
    """Translate a public reconciliation plan into bounded rows.

    Args:
        labels: Binding labels keyed by binding id (``NotesSyncRuntime
            .binding_labels``). A labelled row names its file and destination
            folder; an unlabelled one degrades to the effect alone.
        source: Which check produced the plan. A ``"migration"`` activation
            review is held while a candidate's file is a per-file skip
            (``activation_blockers``); nothing else reads it here.
    """

    if type(plan) is not ReconciliationPlan:
        raise TypeError("plan must be a ReconciliationPlan")
    labels = {} if labels is None else dict(labels)

    def named(binding_id: str | None) -> dict[str, str]:
        label = labels.get(binding_id) if binding_id is not None else None
        if label is None:
            return {}
        return {
            "relative_path": label.relative_path,
            "destination": label.destination_folder,
        }
    if type(selections) is not tuple or any(
        type(selection) is not ConflictSelection for selection in selections
    ):
        raise TypeError("selections must be a tuple of ConflictSelection")
    selected_by_id = {
        selection.binding_id: selection.choice for selection in selections
    }
    if len(selected_by_id) != len(selections):
        raise ValueError("conflict selections must not contain duplicates")
    rows: list[LastingSyncReviewRow] = []
    action_effects = {
        NotesSyncActionKind.CREATE_NOTE: "Create a Library note",
        NotesSyncActionKind.UPDATE_NOTE: "Update a Library note",
        NotesSyncActionKind.CREATE_FILE: "Create a folder file",
        NotesSyncActionKind.UPDATE_FILE: "Update a folder file",
        NotesSyncActionKind.MOVE_FILE: "Move a folder file",
        NotesSyncActionKind.NO_CHANGE: "No change",
    }
    managed_binding_ids = frozenset(
        effect.binding_id for effect in plan.managed_placement_effects
    )
    # WF7-02: Attention / conflict rows sort FIRST so unresolved conflicts
    # appear immediately above the fold on 80x24 viewports and on page 1.
    for attention in plan.attention:
        conflict_eligible = False
        if attention.kind is ReconciliationAttentionKind.CONFLICT:
            effect = "Both file and note changed"
            choices: tuple[str, ...] = ("Keep file", "Keep note", "Keep both")
            if attention.binding_id is not None and eligible_conflict_reason(
                attention.reason_code,
                managed=attention.binding_id in managed_binding_ids,
            ):
                conflict_eligible = True
                effect = (
                    "Both file and note changed"
                    if attention.reason_code == "both_sides_changed"
                    else "This change is outside the root direction"
                )
                choices = (*choices, "Skip for now")
        elif attention.kind is ReconciliationAttentionKind.DELETION_REVIEW:
            effect = "One side was deleted"
            choices = (
                "Restore missing side",
                "Delete/archive counterpart",
                "Disconnect item",
            )
        else:
            effect = "Sync is paused for review"
            choices = ("Review settings", "Disconnect item")
        rows.append(
            LastingSyncReviewRow(
                item_id=attention.binding_id or attention.reason_code,
                category="attention",
                effect=effect,
                choices=choices,
                conflict_eligible=conflict_eligible,
                selected_choice=(
                    selected_by_id.get(attention.binding_id)
                    if conflict_eligible
                    else None
                ),
                selected_label=(
                    f"Selected: {_CHOICE_LABELS[selected_by_id[attention.binding_id]]}"
                    if conflict_eligible and attention.binding_id in selected_by_id
                    else ""
                ),
                **named(attention.binding_id),
            )
        )
    for group in plan.deletion_groups:
        rows.append(
            LastingSyncReviewRow(
                item_id=f"{len(group.items)}-deletions",
                category="attention",
                effect=f"Review {len(group.items)} deletions as a bounded group",
                choices=(
                    "Restore missing sides",
                    "Delete/archive counterparts",
                    "Disconnect items",
                ),
            )
        )
    mutating_safe_actions = tuple(
        action
        for action in plan.safe_actions
        if action.kind is not NotesSyncActionKind.NO_CHANGE
    )
    unchanged_actions = tuple(
        action
        for action in plan.safe_actions
        if action.kind is NotesSyncActionKind.NO_CHANGE
    )
    for action in mutating_safe_actions:
        rows.append(
            LastingSyncReviewRow(
                item_id=action.binding_id or action.action_id,
                category="safe",
                effect=action_effects.get(action.kind, "Review this change"),
                action_id=action.action_id,
                **named(action.binding_id),
            )
        )
    skip_effects = {
        ReconciliationSkipKind.OFFLINE: "Folder is offline; reconnect it",
        ReconciliationSkipKind.UNSAFE_ROOT: "Unsafe folder was skipped",
        ReconciliationSkipKind.CAPABILITY: "Required capability is unavailable",
    }
    for skip in plan.skips:
        rows.append(
            LastingSyncReviewRow(
                item_id=skip.reason_code,
                category="skipped",
                effect=skip_effects[skip.kind],
            )
        )
    for index, item_skip in enumerate(plan.item_skips):
        effect = _ITEM_SKIP_EFFECTS.get(item_skip.reason_code, "Skipped")
        if item_skip.reason_code == "empty_file":
            from tldw_chatbook.Notes.note_import_parsers import _MESSAGES

            effect = _row_effect(_MESSAGES["empty_source"])
        rows.append(
            LastingSyncReviewRow(
                item_id=f"item-skip-{index}",
                category="skipped",
                effect=effect,
                relative_path=visible_sync_path(item_skip),
                reason=item_skip.reason_code,
            )
        )
    for effect in plan.managed_placement_effects:
        label = (
            "Preview explicit filesystem move"
            if effect.kind is ManagedPlacementEffectKind.FILE_MOVE
            else "Refresh file representation"
        )
        rows.append(
            LastingSyncReviewRow(
                item_id=effect.binding_id,
                category="managed placement",
                effect=label,
                choices=("Apply once", "Leave unchanged"),
                **named(effect.binding_id),
            )
        )
    for action in unchanged_actions:
        rows.append(
            LastingSyncReviewRow(
                item_id=action.binding_id or action.action_id,
                category="safe",
                effect=action_effects[NotesSyncActionKind.NO_CHANGE],
                action_id=action.action_id,
                **named(action.binding_id),
            )
        )

    group_totals = Counter(review_group_key(row) for row in rows)
    page_size = plan.page_size
    page_count = max(1, ceil(len(rows) / page_size))
    bounded_page = min(max(1, page), page_count)
    start = (bounded_page - 1) * page_size
    eligible_ids = {row.item_id for row in rows if row.conflict_eligible}
    if any(binding_id not in eligible_ids for binding_id in selected_by_id):
        raise ValueError("selection is not an eligible conflict")
    blocker = _apply_blocker(
        plan,
        selections=selections,
        stale=stale,
        activation=activation,
    )
    return LastingSyncReview(
        root_id=plan.root_id,
        observation_token=plan.observation_token,
        safe_count=len(mutating_safe_actions),
        unchanged_count=len(unchanged_actions),
        attention_count=len(plan.attention)
        + sum(len(group.items) for group in plan.deletion_groups),
        skip_count=len(plan.skips) + len(plan.item_skips),
        managed_count=len(plan.managed_placement_effects),
        rows=tuple(rows[start : start + page_size]),
        group_totals=tuple(
            (category, effect, total)
            for (category, effect), total in group_totals.items()
        ),
        page=bounded_page,
        page_count=page_count,
        stale=stale,
        next_action=(
            "Resolve attention"
            if plan.attention or plan.deletion_groups
            else "Apply reviewed"
        ),
        activation=activation,
        can_apply=blocker is LastingSyncApplyBlocker.NONE,
        apply_blocker=blocker,
        source=source,
        activation_blockers=(
            tuple(
                f"{visible_sync_path(skip)} · {_FILE_GATE_SKIP_EFFECTS[skip.reason_code]}"
                for skip in plan.item_skips
                # Fix round 2 (R2-2): only a migrated note's OWN file holds
                # Activate; an unrelated refused file is a plain skip row.
                if skip.bound and skip.reason_code in _FILE_GATE_SKIP_EFFECTS
            )
            if activation and source == "migration"
            else ()
        ),
    )


_MIGRATION_BLOCKED_LINE_NAMES = 3


def migration_activation_blocked_line(blockers: tuple[str, ...]) -> str:
    """The migration review's status line while Activate is held (I-2).

    Names up to three files with what to do about each, or as many as fit in the
    512 characters of a status line; the rest are counted.
    """

    count = len(blockers)
    line = (
        f"Activate is unavailable while {count} "
        f"{'item' if count == 1 else 'items'} there can't sync — fix or remove "
        f"{'it' if count == 1 else 'them'}, then Check again"
    )
    for shown in range(min(count, _MIGRATION_BLOCKED_LINE_NAMES), 0, -1):
        tail = f" and {count - shown} more" if count > shown else ""
        named = f"{line}: {', '.join(blockers[:shown])}{tail}."
        if len(named) <= 512:
            return named
    return f"{line}."


def _apply_blocker(
    plan: ReconciliationPlan,
    *,
    selections: tuple[ConflictSelection, ...],
    stale: bool,
    activation: bool,
) -> LastingSyncApplyBlocker:
    if stale:
        return LastingSyncApplyBlocker.STALE_REVIEW
    if activation:
        return LastingSyncApplyBlocker.ACTIVATION_REVIEW
    if plan.deletion_groups or any(
        attention.kind is ReconciliationAttentionKind.DELETION_REVIEW
        for attention in plan.attention
    ):
        return LastingSyncApplyBlocker.DELETION_REVIEW
    if plan.managed_placement_effects:
        return LastingSyncApplyBlocker.MANAGED_PLACEMENT
    if plan.skips:
        return LastingSyncApplyBlocker.ROOT_OR_CAPABILITY
    if any(
        attention.kind is not ReconciliationAttentionKind.CONFLICT
        or attention.binding_id is None
        or not eligible_conflict_reason(attention.reason_code, managed=False)
        for attention in plan.attention
    ):
        return LastingSyncApplyBlocker.UNSUPPORTED_ATTENTION
    if not any(
        action.kind in NOTES_SYNC_MANUAL_APPLY_ACTION_KINDS
        for action in plan.safe_actions
    ) and not any(
        selection.choice is not NotesSyncConflictChoice.SKIP for selection in selections
    ):
        return LastingSyncApplyBlocker.NOTHING_SELECTED
    return LastingSyncApplyBlocker.NONE


# TASK-32243: a refused Check used to render one fixed string for every cause,
# with nothing logged anywhere. Each bounded reason the runtime and coordinator
# can name gets its own sentence and its own next action here; anything else
# keeps the generic line but still leaves a typed warning behind.
_CHECK_REFUSAL_COPY: dict[str, str] = {
    "private_path_overlap": (
        "That folder is inside Chatbook's own data directory. "
        "Pick a folder outside it, then Check again."
    ),
    "private_path_check_failed": (
        "Chatbook could not confirm that folder sits outside its own data. "
        "Pick a folder in your home directory, then Check again."
    ),
    "file_notes_overlap": (
        "That folder is already in use by Folder files. "
        "Pick a different folder, then Check again."
    ),
    "lasting_root_overlap": (
        "That folder is already connected. Manage it under Sync folders "
        "instead of adding it again."
    ),
    "passive_process": (
        "Another Chatbook window is using that folder. "
        "Close it, then Check again."
    ),
    "lock_unavailable": (
        "Chatbook could not claim that folder. "
        "Restart Chatbook, then Check again."
    ),
    "root_lease_unavailable": (
        "That folder could not be claimed for sync. "
        "Close any other Chatbook window using it, then Check again."
    ),
    "unsupported_metadata": (
        "Some files there use a permission model this sync can't track. "
        "Make every file in the folder writable, then Check again."
    ),
    # The bare gate name, which is what a *listing* failure reports. Every
    # per-file refusal replaces it with the dominant gate below.
    "root_discovery_incomplete": (
        "Some files in that folder couldn't be read. "
        "Check that you can open everything in it, then Check again."
    ),
    "mixed_newlines": (
        "Some files there use a mix of line endings. "
        "Save them with one style, then Check again."
    ),
    "unsupported_newline": (
        "Some files there use older Mac line endings. "
        "Save them with Unix or Windows line endings, then Check again."
    ),
    "unsupported_encoding": (
        "Some files there are not UTF-8 text. "
        "Convert or move them out of the folder, then Check again."
    ),
    "max_file_bytes_exceeded": (
        "Some files there are larger than 10 MB. "
        "Move them out of the folder, then Check again."
    ),
    "non_regular": (
        "Some entries there aren't ordinary files. "
        "Move them out of the folder, then Check again."
    ),
    "multiple_links": (
        "Some files there have more than one name on disk. "
        "Leave a single copy in the folder, then Check again."
    ),
    "link_or_reparse": (
        "Some entries there are links rather than files. "
        "Move them out of the folder, then Check again."
    ),
    "target_changed_during_read": (
        "Something changed those files while they were being read. "
        "Check again once the folder is settled."
    ),
    "notes_sync_cutover_not_admitted": (
        "Sync isn't available while another Chatbook instance owns this "
        "profile. Close the other instance, then Check again."
    ),
    "root_offline": (
        "That folder isn't available right now. Reconnect it, then Check again."
    ),
    "root_unavailable": (
        "That folder can't be read right now. Check that it still exists and "
        "that you can open it, then Check again."
    ),
    "root_not_directory": "That path isn't a folder. Pick a folder, then Check again.",
    "root_link_or_reparse": (
        "That path is a link. Pick the folder it points at, then Check again."
    ),
    "writable_filesystem_unsupported": (
        "Chatbook can't write safely on that filesystem. "
        "Pick a folder on a local disk, then Check again."
    ),
    "sync_root_not_active": (
        "That folder is paused. Resume it, then Check again."
    ),
    # task-32534: the refusals a Manage-sync-folders action can reach.
    "sync_recovery_unresolved": (
        "A recovery is still open for that folder. Resolve it, then Check again."
    ),
    # Only pause_root closes a root's admission (notes_sync_runtime
    # `_closed_roots`), and only resume reopens it -- so this is the code a
    # Check on a paused root actually raises. Before the wave-4 live walk it
    # fell through to "Check failed — RuntimeError", which named the category
    # but sent the reader to Check changes instead of Resume.
    "root_admission_closed": (
        "That folder is paused. Resume it, then Check again."
    ),
    "stale_review": "Something changed during the check. Check again.",
    "root_observation_mismatch": (
        "The folder changed while it was being checked. Check again."
    ),
    # TASK-34000.2: what Recovery on an open sync entry can refuse with.
    # Before these the row fell back to the exception class ("Recovery failed
    # — RuntimeError") and sent the reader to Check changes, whose check
    # refuses the very same open entry: a loop with no way out.
    "postcondition_failed": (
        "A sync write could not be confirmed on disk. Use Recovery to look again."
    ),
    "stale_observation": (
        "The note or its file changed while sync was working. Use Recovery again."
    ),
    # TASK-34000.51: normally settled by the runtime itself with no click;
    # surfaces only when that settle was refused and the entry stayed open.
    "source_moved_on": (
        "The note changed while it was being written. Use Recovery to settle it."
    ),
    "operation_needs_attention": (
        "A leftover temporary file still needs cleaning up. Use Recovery again."
    ),
    "binding_authority_changed": (
        "This note's sync record changed during recovery. Check again."
    ),
    # Fix round 1 (review Important #1): the code the finding's own Recovery
    # raised, and the other refusals a sync-folder action can surface.
    "recovery_authority_changed": (
        "This entry can't be settled as it is. Check changes, then use Recovery again."
    ),
    "operation_already_completed": (
        "This entry was already completed. Check changes to refresh the folder."
    ),
    "operation_root_mismatch": (
        "This entry belongs to another folder. Check changes to refresh the list."
    ),
    "file_observation_failed": (
        "The file could not be read while sync was working. Use Recovery again."
    ),
    "root_lease_required": (
        "This folder isn't held by this window right now. Reconnect it, then check again."
    ),
    "root_authority_mismatch": (
        "The folder changed while this action was running. Check again."
    ),
    "root_direction_changed": (
        "The folder's sync direction changed meanwhile. Check again."
    ),
    "invalid_execution_result": (
        "Sync returned an unusable result for this action. Check again."
    ),
    "changed_since_resolution": (
        "The note or file changed after this resolution. Check changes to review it."
    ),
    "undo_expired": (
        "This resolution can no longer be undone. Check changes to review the folder."
    ),
    "stale_operation_token": "This action refers to an older check. Check again.",
    # TASK-66197: what the folder walk itself refuses a folder for. It raises before
    # any per-file row exists, so without these the line read "a reason Chatbook
    # doesn't recognize". ``{limit}`` becomes the number the walk stopped at.
    "max_files_exceeded": (
        "That folder holds too many files{limit}. Every file counts, not only "
        "notes. Move out what needs no sync, or pick a smaller folder, then "
        "Check again."
    ),
    "max_entries_exceeded": (
        "That folder holds too many files and subfolders{limit}. Move out what "
        "needs no sync, or pick a smaller folder, then Check again."
    ),
    "max_total_bytes_exceeded": (
        "The files in that folder are too large in total{limit}. Every file "
        "counts, not only notes. Move out what needs no sync, or pick a smaller "
        "folder, then Check again."
    ),
    "max_depth_exceeded": (
        "That folder has too many levels of subfolders{limit}. "
        "Move the deepest ones up, then Check again."
    ),
    "ambiguous_folder_path": (
        "Two subfolders there have names that Notes reads as the same, such as "
        '"Ideas" and "ideas". Rename the newer one, then Check again.'
    ),
    "unsafe_display_path": (
        "That folder's name has a character sync can't use, or a space at the "
        "start or end. Rename the folder, then Check again."
    ),
    "invalid_selection": (
        "Chatbook can't use that folder's path. "
        "Pick another folder, then Check again."
    ),
    "selected_symlink": (
        "That path is a link or goes through one. "
        "Pick the folder at its real place, then Check again."
    ),
    "secure_discovery_unavailable": (
        "This system lacks a protection that Chatbook needs to read folders, so "
        "no folder can be synced here. Use Chatbook on another system for it."
    ),
}

#: task-32534 AC#1: reason code -> (row phrase, the root row's next action).
#: The phrase follows "Check failed — " on the row; the next action is one of
#: ``_ROOT_NEXT_ACTIONS`` so the canvas offers the matching control.
_CHECK_FAILURE_ROW: dict[str, tuple[str, str]] = {
    "sync_recovery_unresolved": ("recovery still open", "resolve_cleanup"),
    "sync_root_not_active": ("folder is paused", "resume_sync"),
    "root_admission_closed": ("folder is paused", "resume_sync"),
    "root_lease_unavailable": ("folder isn't available", "reconnect_folder"),
    "root_offline": ("folder isn't available", "reconnect_folder"),
    "root_unavailable": ("folder can't be read", "reconnect_folder"),
    "stale_review": ("something changed during the check", "sync_now"),
    "root_observation_mismatch": ("folder changed during the check", "sync_now"),
    "notes_sync_cutover_not_admitted": (
        "another Chatbook owns this profile",
        "close_other_process_and_restart",
    ),
    # TASK-34000.2: Recovery refusals that Recovery itself can move forward.
    "postcondition_failed": ("a sync write wasn't confirmed", "resolve_cleanup"),
    "stale_observation": ("the note or file changed meanwhile", "resolve_cleanup"),
    # TASK-34000.51: the rare case a runtime settle was refused.
    "source_moved_on": (
        "the note changed while it was being written",
        "resolve_cleanup",
    ),
    "operation_needs_attention": (
        "a temporary file still needs cleanup",
        "resolve_cleanup",
    ),
    "binding_authority_changed": ("the sync record changed", "sync_now"),
    # Fix round 1 (review Important #1).
    "recovery_authority_changed": ("entry can't be settled as it is", "sync_now"),
    "operation_already_completed": ("entry was already completed", "sync_now"),
    "operation_root_mismatch": ("entry belongs to another folder", "sync_now"),
    "file_observation_failed": ("the file couldn't be read", "resolve_cleanup"),
    "root_lease_required": ("folder isn't held by this window", "reconnect_folder"),
    "root_authority_mismatch": ("the folder changed meanwhile", "sync_now"),
    "root_direction_changed": ("the sync direction changed", "sync_now"),
    "invalid_execution_result": ("sync returned an unusable result", "sync_now"),
    "changed_since_resolution": ("the note or file changed since", "sync_now"),
    "undo_expired": ("undo is no longer available", "sync_now"),
    "stale_operation_token": ("refers to an older check", "sync_now"),
    # TASK-34000.16 AC#4: every code with refusal copy has a row phrase, so a
    # root row can never fall back to an exception class name. The per-file
    # codes are kept as a belt -- the runtime now records them as skips.
    "private_path_overlap": ("folder is inside Chatbook's own data", "review_settings"),
    "private_path_check_failed": (
        "folder's location couldn't be confirmed",
        "review_settings",
    ),
    "file_notes_overlap": ("folder is used by Folder files", "review_settings"),
    "lasting_root_overlap": ("folder is already connected", "none"),
    "passive_process": ("another Chatbook window has this folder", "open_active_process"),
    "lock_unavailable": ("folder couldn't be claimed", "close_other_process_and_restart"),
    "root_not_directory": ("folder isn't a folder", "reconnect_folder"),
    "root_link_or_reparse": ("folder is a link, not a folder", "reconnect_folder"),
    "writable_filesystem_unsupported": ("folder's disk can't be written", "reconnect_folder"),
    "root_discovery_incomplete": ("some files there couldn't be listed", "sync_now"),
    "unsupported_metadata": ("some files there aren't writable", "sync_now"),
    "unsupported_encoding": ("some files there aren't UTF-8 text", "sync_now"),
    "mixed_newlines": ("some files there mix line endings", "sync_now"),
    "unsupported_newline": ("some files there use old Mac line endings", "sync_now"),
    "max_file_bytes_exceeded": ("some files there are larger than 10 MB", "sync_now"),
    "non_regular": ("some entries there aren't ordinary files", "sync_now"),
    "multiple_links": ("some files there have more than one name on disk", "sync_now"),
    "link_or_reparse": ("some entries there are links, not files", "sync_now"),
    "target_changed_during_read": ("a file changed during the check", "sync_now"),
    # TASK-66197: the walk's own refusals. This folder synced before, so the limits
    # name the files added last: moving a synced note's file out would hold the
    # folder for a deletion review instead.
    "max_files_exceeded": (
        "too many files of any kind there{limit}; move out the ones added last",
        "sync_now",
    ),
    "max_entries_exceeded": (
        "too many files and subfolders there{limit}; move out the ones added last",
        "sync_now",
    ),
    "max_total_bytes_exceeded": (
        "files there are too large in total{limit}; move out the ones added last",
        "sync_now",
    ),
    "max_depth_exceeded": (
        "too many levels of subfolders there{limit}; move the deepest ones up",
        "sync_now",
    ),
    "ambiguous_folder_path": (
        "two subfolders there have the same name for Notes; rename the newer one",
        "sync_now",
    ),
    "unsafe_display_path": ("folder's name can't be used for sync", "sync_now"),
    "invalid_selection": ("folder's path can't be used", "sync_now"),
    "selected_symlink": ("folder's path goes through a link", "sync_now"),
    "secure_discovery_unavailable": (
        "this system can't read folders safely enough for sync",
        "sync_now",
    ),
}

#: TASK-66197: walk codes that say what a code above already says. On the row they
#: lead to Check changes, which is what brings the folder back once it is fixed.
for _walk_code, _known_code in {
    "selection_missing": "root_unavailable",
    "selection_unreadable": "root_unavailable",
    "selection_not_regular": "root_not_directory",
    "selection_changed": "root_observation_mismatch",
    "nested_unavailable": "root_discovery_incomplete",
}.items():
    _CHECK_REFUSAL_COPY[_walk_code] = _CHECK_REFUSAL_COPY[_known_code]
    _CHECK_FAILURE_ROW[_walk_code] = (_CHECK_FAILURE_ROW[_known_code][0], "sync_now")


def _with_limit(text: str, reason: str, limit: object) -> str:
    """Put the number a limit refusal hit into its copy, or leave it out.

    The number travels with the refusal (``ImportSelectionError.limit``) and is
    not written into the copy: the total size follows the user's own
    ``[notes] recovery_capacity_bytes``.
    """

    note = ""
    if type(limit) is int:
        from tldw_chatbook.Utils.Utils import format_size_bytes

        number = (
            format_size_bytes(limit).replace(".0 ", " ")
            if reason == "max_total_bytes_exceeded"
            else f"{limit:,}"
        )
        note = f" (limit: {number})"
    return text.replace("{limit}", note)


def parse_sync_timestamp(value: str | None) -> datetime | None:
    """Parse a stored ISO-8601 sync time (TASK-34000.30 N-35).

    Naive text is UTC (how the stores write it); ``Z`` is accepted; anything
    unparseable is ``None`` so a caller says "unknown" instead of painting it.

    Args:
        value: The stored text, or ``None``.

    Returns:
        A timezone-aware moment, or ``None`` when there is nothing to read.
    """

    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=UTC)


def local_minute_label(moment: datetime, *, tz: tzinfo | None = None) -> str:
    """Return ``moment`` as local "YYYY-MM-DD HH:MM", the Receipts form.

    Never raises: a moment the zone cannot hold (year 1 west of UTC, year
    9999 east of it -- text a store accepts, since it only has to parse)
    reads as its own date (Task 5 review Minor 1). The date is written with
    ``isoformat`` so a year below 1000 keeps four digits on every platform.

    Args:
        moment: A timezone-aware moment.
        tz: The zone to show it in; ``None`` is the user's local zone.

    Returns:
        The minute label, or the date alone when the zone cannot hold it.
    """

    try:
        local = moment.astimezone(tz)
    except (OverflowError, ValueError, OSError):
        return moment.date().isoformat()
    return f"{local.date().isoformat()} {local:%H:%M}"


def comparison_time_lines(
    comparison: ConflictComparison, *, tz: tzinfo | None = None
) -> tuple[str, str]:
    """Return the note's and the file's time phrases, the newer one marked.

    TASK-34000.30 (N-35, AC#4): both sides in one local minute form,
    compared at microsecond precision (``ns // 1000``, never floats), so a
    side two seconds newer is still named newer though both read the same
    minute. A tie says so; an unknown side marks nothing.

    Args:
        comparison: The bounded Note-to-File comparison.
        tz: The zone to show both in; ``None`` is the user's local zone.

    Returns:
        ``(note phrase, file phrase)``, e.g. ``("updated 2026-10-03 09:31",
        "modified 2026-10-03 09:31 (newer)")``.
    """

    note_time = parse_sync_timestamp(comparison.note_updated_at)
    file_time: datetime | None = None
    if comparison.file_modified_ns > 0:
        try:
            file_time = datetime(1970, 1, 1, tzinfo=UTC) + timedelta(
                microseconds=comparison.file_modified_ns // 1000
            )
        except OverflowError:
            # Past year 9999 (btrfs and tmpfs can store it; ``datetime``
            # cannot): unknown, never a raise in compose (review Minor 1).
            file_time = None
    note_line = (
        f"updated {local_minute_label(note_time, tz=tz)}"
        if note_time is not None
        else "update time unknown"
    )
    file_line = (
        f"modified {local_minute_label(file_time, tz=tz)}"
        if file_time is not None
        else "modification time unknown"
    )
    if note_time is not None and file_time is not None:
        if note_time > file_time:
            note_line += " (newer)"
        elif file_time > note_time:
            file_line += " (newer)"
        else:
            note_line += " (same time)"
            file_line += " (same time)"
    return note_line, file_line


def _refusal_reason(error: BaseException) -> str:
    """Return the bounded reason code this failure names, or an empty string.

    Only codes this module already knows are ever returned, so nothing an
    exception message happens to carry -- a path, a note title -- can reach a
    status line or a log record through here.
    """

    code = getattr(error, "reason_code", None)
    if type(code) is str and code in _CHECK_REFUSAL_COPY:
        return code
    text = str(error)
    return text if text in _CHECK_REFUSAL_COPY else ""


def _log_check_refusal(error: BaseException, root_id: str) -> str:
    """Record one refusal as metadata only and return its bounded reason code.

    The one log site for every refused lasting-sync action (task-32243 for
    the Checks, task-32534 for Manage sync folders): exception type and
    reason code, never the message -- a path or note title can ride there.
    """

    reason = _refusal_reason(error)
    logger.warning(
        "notes sync check refused; reason={} error_type={} root_id={}",
        reason or "unclassified",
        type(error).__name__,
        root_id or "pending-setup",
    )
    return reason


def check_failure_line(
    error: BaseException,
    *,
    root_id: str = "",
    unknown: str = "",
    verb: str = "Check",
) -> str:
    """Name one refused Check for the user and for the log.

    An empty ``root_id`` means the setup path, where no root exists yet; that
    also picks the fallback line, since the two paths send the reader to
    different places when the cause cannot be named. An unrecognised cause
    reads as a plain sentence naming the control that retries, or as the
    caller's own ``unknown``; its exception class goes to the log only
    (TASK-34000.30 N-35).
    """

    reason = _log_check_refusal(error, root_id)
    if reason:
        text = _CHECK_REFUSAL_COPY[reason]
        if root_id and "{limit}" in text:
            # TASK-66197: a connected folder can't be swapped for a smaller one,
            # and moving a synced file out would hold it: the row's advice.
            text = f"{verb} failed — {_CHECK_FAILURE_ROW[reason][0]}, then Check again."
        return _with_limit(text, reason, getattr(error, "limit", None))
    if unknown:
        return unknown
    if root_id:
        # TASK-34000.30 (N-35, AC#5): was the exception's class name
        # (task-32545). The class stays in the log line above; the user gets
        # a sentence and the control that retries (the stale review's
        # "Check again").
        return (
            f"{verb} failed for a reason Chatbook doesn't recognize. "
            "Press Check again to retry."
        )
    return (
        f"{verb} failed for a reason Chatbook doesn't recognize. "
        "Review the folder and settings, then press Check changes."
    )


def check_failure_row(
    error: BaseException, *, root_id: str, verb: str = "Check"
) -> tuple[str, str]:
    """Return ``(failure text, next action)`` for a root row after a refusal.

    task-32534 AC#1/#2: the row reads "<verb> failed — <reason phrase>"; the
    next action is one of the root row's known actions so the canvas offers
    the matching control. An unknown cause reads plainly ("the cause wasn't
    recognized") with **Check changes** as its control; the exception class
    is logged, never shown (TASK-34000.30 N-35). Logs the refusal as metadata
    only, like :func:`check_failure_line`.
    """

    reason = _log_check_refusal(error, root_id)
    # TASK-34000.30 (N-35, AC#5): no class name on the row; the class is in
    # the log, and "Check changes" (``sync_now``) is the row's own control.
    phrase, next_action = _CHECK_FAILURE_ROW.get(
        reason, ("the cause wasn't recognized", "sync_now")
    )
    phrase = _with_limit(phrase, reason, getattr(error, "limit", None))
    return f"{verb} failed — {phrase}", next_action


def stopped_sync_row(reason_code: str, limit: int | None) -> tuple[str, str]:
    """Return ``(failure text, next action)`` for a folder the running sync stopped.

    TASK-66197: a pass nobody pressed for used to leave a bare "Failed" on the row.
    The runtime publishes the refusal's code with that status, and this names it
    with :func:`check_failure_row`'s own phrases. Logs nothing: rows are
    projected again and again, and the runtime logged the pass once.

    Args:
        reason_code: The root snapshot's ``reason_code``, ``""`` for none.
        limit: Its ``reason_limit``.

    Returns:
        The row's failure text and next action, or two empty strings without a
        reason -- the row then shows the published status alone. A code without
        copy is one of ``filesystem.observe``'s own, which only ever arrives
        inside ``root_discovery_incomplete``, so it reads as that.
    """

    if not reason_code:
        return "", ""
    phrase, next_action = _CHECK_FAILURE_ROW.get(
        reason_code, _CHECK_FAILURE_ROW["root_discovery_incomplete"]
    )
    return f"Sync stopped — {_with_limit(phrase, reason_code, limit)}", next_action


#: TASK-34000.2 fix round 1: root statuses under which Recovery's pass did
#: not leave the folder healthy (the row says so; the line must agree).
_UNHEALTHY_ROOT_STATUSES = frozenset({"failed", "needs_attention", "partial", "offline"})
RECOVERY_FINISHED_HEALTHY = "Recovery finished; the folder was checked again."
RECOVERY_FINISHED_UNHEALTHY = (
    "Recovery finished, but the check found a problem — see the row."
)


def recovery_finished_line(runtime: object, root_id: str) -> str:
    """Return Manage sync folders' status line after a Recovery that ran.

    TASK-34000.2 fix round 1 (review Minor #1): Recovery settles the open entry
    and re-checks the folder, and that check can itself end in a failed or
    held status. The line reads the status the runtime published for this
    root instead of asserting "checked again" over a row that says otherwise.
    A runtime that cannot say (no snapshot, no such root) keeps the plain line.

    Args:
        runtime: The sync runtime owner (or a test double) with ``snapshot()``.
        root_id: The folder Recovery ran on.

    Returns:
        One of the two ``RECOVERY_FINISHED_*`` sentences.
    """

    snapshot = getattr(runtime, "snapshot", None)
    if not callable(snapshot):
        return RECOVERY_FINISHED_HEALTHY
    try:
        roots = getattr(snapshot(), "roots", ())
    except Exception:  # noqa: BLE001 - a status line, never the action
        return RECOVERY_FINISHED_HEALTHY
    for root in roots:
        if getattr(root, "root_id", None) == root_id:
            if getattr(root, "status", "") in _UNHEALTHY_ROOT_STATUSES:
                return RECOVERY_FINISHED_UNHEALTHY
            return RECOVERY_FINISHED_HEALTHY
    return RECOVERY_FINISHED_HEALTHY


#: Manage sync folders: one root row's status, in the user's terms. Moved
#: here from ``library_notes_sync_controller.py`` (TASK-32633 slice) with the
#: rest of this screen's presentation copy.
ROOT_STATUS_LABELS = {
    "up_to_date": "✓ Up to date",
    "changes_available": "◌ Changes available",
    "paused": "Ⅱ Paused",
    "offline": "⚠ Offline",
    "passive": "Ⅱ Open in another process",
    "needs_attention": "⚠ Needs attention",
    #: task-32604 fix round 2: not a runtime status -- the label a root wears
    #: when the runtime stopped watching. "✓ Up to date" is the last thing
    #: PUBLISHED, not the truth, once nothing is carrying changes either way.
    "not_watching": "⚠ Sync stopped",
    "partial": "⚠ Partial",
    "failed": "✕ Failed",
    "unsupported": "✕ Blocked",
    "starting": "◌ Starting",
}


def root_status_label(
    status: str, published_at: float | None, *, now: datetime | None = None
) -> str:
    """The status label for one root row, dated when it claims to be healthy.

    TASK-32633 slice (review finding N-03): until every note-write path tells
    lasting sync about its write, a live root's "✓ Up to date" can be stale.
    The healthy label therefore says when the runtime last confirmed it --
    "✓ Up to date as of HH:MM", the local wall clock of the publication that
    carried the status (``NotesSyncRootRuntimeSnapshot.published_at``); a
    confirmation from another day carries its date too ("as of 2026-10-03
    08:25"), so yesterday's minute never reads as today's. The paint never
    invents a time: a snapshot without one keeps the bare label (every
    production publication carries one -- pinned by
    ``Tests/Architecture/test_notes_sync_snapshot_construction.py``).

    Args:
        status: The runtime status code.
        published_at: Epoch seconds of the publication, or ``None``.
        now: The current moment, for tests; defaults to the wall clock.

    Returns:
        The label, in the codebase's local-time spelling (tz-aware, then
        localised, like ``note_file_written_label``).
    """

    label = ROOT_STATUS_LABELS.get(status, status.replace("_", " ").title())
    if status != "up_to_date" or published_at is None:
        return label
    confirmed = datetime.fromtimestamp(published_at, tz=UTC).astimezone()
    today = (datetime.now(tz=UTC) if now is None else now).astimezone().date()
    stamp = confirmed.strftime("%H:%M" if confirmed.date() == today else "%Y-%m-%d %H:%M")
    return f"{label} as of {stamp}"


__all__ = [
    "ROOT_STATUS_LABELS",
    "root_status_label",
    "RECOVERY_FINISHED_HEALTHY",
    "RECOVERY_FINISHED_UNHEALTHY",
    "recovery_finished_line",
    "ITEM_LABEL_MAX_CHARS",
    "LASTING_SYNC_HISTORY_PAGE_SIZE",
    "LastingSyncApplyBlocker",
    "LastingSyncHistory",
    "LastingSyncHistoryRow",
    "LastingSyncReceiptRow",
    "LastingSyncReview",
    "LastingSyncReviewRow",
    "LastingSyncRootRow",
    "LastingSyncSetup",
    "LastingSyncWriteReceipt",
    "LibraryNotesLastingSyncSnapshot",
    "build_reconciliation_review",
    "check_failure_line",
    "check_failure_row",
    "comparison_time_lines",
    "initial_lasting_sync_snapshot",
    "local_minute_label",
    "parse_sync_timestamp",
    "project_write_receipt",
    "set_setup_value",
    "stopped_sync_row",
    "validate_lasting_sync_history_page",
]
