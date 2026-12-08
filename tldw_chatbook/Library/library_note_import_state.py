"""Pure, redacted presentation state for the reviewed Notes import workflow."""

from __future__ import annotations

from collections import Counter
from itertools import groupby
from dataclasses import dataclass, field, replace
from enum import Enum
from pathlib import Path
import re

from tldw_chatbook.Notes.note_import_execution_models import (
    ApprovedNoteImportPlan,
    ImportExecutionProgress,
    ImportExecutionReceipt,
    ImportSessionState,
)
from tldw_chatbook.Notes.note_folder_models import (
    FolderValidationError,
    normalize_folder_name,
)
from tldw_chatbook.Notes.note_import_plan_models import (
    ImportAction,
    ImportMatchKind,
    ImportPreviewItem,
    NON_IMPORTABLE_CLASSIFICATIONS,
    NoteImportPlan,
    REVIEW_CLASSIFICATION_ORDER,
    RootCollisionChoice,
    RootCollisionState,
    embedded_file_plan_count,
    item_embedded_file_count,
    planned_plan_change_count,
    resolved_wikilink_count,
)
from tldw_chatbook.Notes.note_import_planner import apply_item_override


MAX_IMPORT_REVIEW_PAGE_SIZE = 25
"""Rendered rows one review page may hold.

task-32250: this used to count sources, so a page cut wherever the 25th
source fell -- through the middle of a group, and through the middle of a run
of interchangeable rows, which then appeared twice with two different counts.
A page is filled by what it RENDERS instead, and a collapsed run renders as
one row, so the whole of a 45-note Archive folder costs a page one line.
"""

MAX_IMPORT_REVIEW_PAGE_ITEMS = 200
"""Hard ceiling on the sources one page may mount, whatever they render as."""

UNIFORM_RUN_MIN = 8
"""Interchangeable rows that collapse to one summary row with a disclosure.

Shared with the canvas on purpose: the pager budgets by rendered rows, so a
different threshold there would mis-count every page.
"""

MAX_RECEIPT_SKIPPED_ROWS = 50
"""Rows the receipt lists by name before it falls back to the count alone."""


class NoteImportPhase(str, Enum):
    """Visible phases of one import-once session."""

    SELECT = "select"
    DESTINATION = "destination"
    CHECKING = "checking"
    REVIEW = "review"
    IMPORTING = "importing"
    INTERRUPTED = "interrupted"
    RECEIPT = "receipt"


@dataclass(frozen=True, slots=True)
class _ReviewPageLayout:
    plan: NoteImportPlan
    page_size: int
    pages: tuple[tuple[ImportPreviewItem, ...], ...]
    total_items: int
    group_totals: tuple[tuple[str, int], ...]
    run_totals: tuple[tuple[tuple[str, ...], int], ...]


@dataclass(frozen=True, slots=True)
class NoteImportPage:
    """One bounded window over an immutable review plan."""

    items: tuple[ImportPreviewItem, ...] = field(default=(), repr=False)
    page_number: int = 1
    page_size: int = MAX_IMPORT_REVIEW_PAGE_SIZE
    total_items: int = 0
    page_count: int = 1
    has_previous: bool = False
    has_next: bool = False
    run_totals: tuple[tuple[tuple[str, ...], int], ...] = ()
    """How many sources each interchangeable run holds across the whole review.

    A run larger than the mount ceiling is the one case a page break can fall
    inside one (`MAX_IMPORT_REVIEW_PAGE_ITEMS`), and its summary row then read
    "200 files" on one page and "50 files" on the next -- the same shape
    task-32250 was filed about. The canvas says which number it means by
    carrying both.
    """
    group_totals: tuple[tuple[str, int], ...] = ()
    """How many rows each classification has across the whole review.

    task-32250: a page heading read "New (23)" while the group actually held
    58, and the next page's heading read "New (22)" -- the same words for a
    different number, with the real total nowhere on screen. The heading says
    which of the two it means by carrying both.
    """

    _layout: _ReviewPageLayout | None = field(default=None, repr=False, compare=False)


@dataclass(frozen=True, slots=True)
class NoteImportWorkflowDiagnostic:
    """Count-only diagnostic projection safe for ordinary logs."""

    phase: NoteImportPhase
    selected_count: int
    review_item_count: int
    revision: int
    cancel_requested: bool


@dataclass(frozen=True, slots=True)
class NoteImportWorkflowSnapshot:
    """Immutable workflow authority; private material is hidden from repr."""

    phase: NoteImportPhase = NoteImportPhase.SELECT
    selected_paths: tuple[Path, ...] = field(default=(), repr=False)
    selection_is_folder: bool = False
    destination_segments: tuple[str, ...] = field(default=(), repr=False)
    destination_input: str = field(default="", repr=False)
    destination_error: str = ""
    plan: NoteImportPlan | None = field(default=None, repr=False)
    review_effects: tuple["NoteImportReviewEffect", ...] = field(default=(), repr=False)
    page: NoteImportPage = field(default_factory=NoteImportPage)
    approved_plan: ApprovedNoteImportPlan | None = field(default=None, repr=False)
    progress: ImportExecutionProgress | None = None
    receipt: ImportExecutionReceipt | None = field(default=None, repr=False)
    latest_receipt: ImportExecutionReceipt | None = field(default=None, repr=False)
    # The reviewed plan is discarded when a new selection starts, so the rows
    # behind ``latest_receipt``'s skipped count are captured at settle time.
    latest_skipped_items: tuple[tuple[str, str], ...] = field(default=(), repr=False)
    # Same reason for the links the batch resolved (task-32178): the count is
    # a fact about the approved plan, which the next selection replaces.
    latest_resolved_links: int = 0
    # task-32618: same reason again -- how many embeds the batch left as
    # literal text is a fact about the approved plan, and the receipt has to
    # repeat it for a user who skipped the review.
    latest_dead_embeds: int = 0
    # task-32258: the receipt's own total counts planned changes (one per
    # note a source creates), while the review counted sources. Keeping the
    # source count is what lets the receipt reconcile the two out loud.
    latest_source_count: int = 0
    count_only_receipt: bool = False
    latest_count_only_receipt: bool = False
    cancel_requested: bool = False
    decision_item_ids: frozenset[str] = frozenset()
    collision_rename_input: str = field(default="", repr=False)
    collision_rename_error: str = ""
    obsidian_mode: bool = True
    vault_detected: bool = False
    revision: int = 0

    @property
    def selected_count(self) -> int:
        return len(self.selected_paths)

    @property
    def requires_destination(self) -> bool:
        return bool(self.selected_paths) and not self.selection_is_folder

    @property
    def can_add_file(self) -> bool:
        return not self.selection_is_folder and self.phase in {
            NoteImportPhase.SELECT,
            NoteImportPhase.DESTINATION,
        }

    @property
    def can_check(self) -> bool:
        return (
            bool(self.selected_paths)
            and (self.selection_is_folder or bool(self.destination_segments))
            and not self.destination_error
            and self.phase in {NoteImportPhase.SELECT, NoteImportPhase.DESTINATION}
        )

    @property
    def approval_blocker(self) -> str:
        if self.phase is not NoteImportPhase.REVIEW or self.plan is None:
            return "Check the selection before importing."
        if any(
            item.replace_content
            or (
                item.selected_action is ImportAction.UPDATE_EXISTING
                and (not item.add_membership or not item.memberships)
            )
            for item in self.plan.items
        ):
            return "Updates can only add folder placement."
        collision = self.plan.root_collision
        if collision is not None and collision.collides and collision.choice is None:
            return "Choose how to handle the folder name collision."
        if not self.plan.items:
            return "No importable items were found."
        return ""

    @property
    def can_approve(self) -> bool:
        return not self.approval_blocker

    @property
    def can_cancel(self) -> bool:
        return (
            self.phase in {NoteImportPhase.CHECKING, NoteImportPhase.IMPORTING}
            and not self.cancel_requested
        )

    @property
    def is_partial(self) -> bool:
        return bool(self.receipt and self.receipt.completed < self.receipt.total)

    @property
    def can_retry(self) -> bool:
        if self.approved_plan is None or self.approved_plan.plan is not self.plan:
            return False
        if self.phase is NoteImportPhase.INTERRUPTED:
            return True
        return bool(
            self.phase is NoteImportPhase.RECEIPT
            and self.receipt is not None
            and self.receipt.approval_id == self.approved_plan.approval_id
            and (
                self.receipt.retryable > 0
                or self.receipt.completed < self.receipt.total
            )
        )

    @property
    def can_revisit_receipt(self) -> bool:
        return bool(
            self.latest_receipt is not None
            and (
                self.phase is NoteImportPhase.RECEIPT
                or (self.phase is NoteImportPhase.SELECT and not self.selected_paths)
            )
        )

    @property
    def receipt_reveal_note_id(self) -> str:
        """Private destination for an ordinary completed creation receipt."""
        receipt = self.receipt
        if (
            self.phase is NoteImportPhase.RECEIPT
            and not self.count_only_receipt
            and receipt is not None
            and receipt.state is ImportSessionState.COMPLETED
            and receipt.imported
        ):
            return receipt.first_note_id
        return ""

    def to_diagnostic(self) -> NoteImportWorkflowDiagnostic:
        return NoteImportWorkflowDiagnostic(
            phase=self.phase,
            selected_count=self.selected_count,
            review_item_count=len(self.plan.items) if self.plan is not None else 0,
            revision=self.revision,
            cancel_requested=self.cancel_requested,
        )


@dataclass(frozen=True, slots=True)
class LibraryNoteImportItemSnapshot:
    """Path-safe render projection for one review item."""

    item_id: str
    name: str = field(repr=False)
    classification: str
    action: str
    reason: str = ""
    can_update: bool = False
    uncertain: bool = False
    confirmed: bool = False
    target_label: str = field(default="", repr=False)
    effect_summary: str = field(default="", repr=False)
    membership_summary: str = field(default="", repr=False)


@dataclass(frozen=True, slots=True)
class NoteImportReviewEffect:
    """Private target context for one immutable review item."""

    item_id: str
    target_title: str = field(default="", repr=False)
    target_version: int | None = None


@dataclass(frozen=True, slots=True)
class LibraryNoteImportSnapshot:
    """Complete immutable input for the render-only import canvas."""

    phase: str
    selected_names: tuple[str, ...] = field(repr=False)
    selection_kind: str
    destination: str = field(repr=False)
    status_line: str
    preview_items: tuple[LibraryNoteImportItemSnapshot, ...]
    page: int
    page_count: int
    can_check: bool
    check_disabled_reason: str
    can_import: bool
    import_disabled_reason: str
    destination_error: str = ""
    group_totals: tuple[tuple[str, int], ...] = ()
    run_totals: tuple[tuple[tuple[str, ...], int], ...] = ()
    collision_kind: str = ""
    collision_name: str = field(default="", repr=False)
    collision_choice: str = ""
    collision_reason: str = ""
    collision_rename_input: str = field(default="", repr=False)
    collision_rename_error: str = ""
    collision_rename_available: bool = False
    progress_completed: int = 0
    progress_total: int = 0
    progress_detail: str = ""
    receipt_line: str = ""
    receipt_detail: str = ""
    retryable_failures: int = 0
    retry_available: bool = False
    retry_label: str = ""
    can_cancel: bool = False
    obsidian_available: bool = False
    obsidian_mode: bool = True
    obsidian_reason: str = ""
    #: task-32641: what the selected FOLDER was recognised as, stated on the
    #: confirmation line before the review. "" for anything that is not a
    #: vault -- there is no empty "0 detected" row.
    vault_recognition: str = ""
    skipped_count: int = 0
    skipped_items: tuple[tuple[str, str], ...] = field(default=(), repr=False)
    resolved_links: int = 0
    notes_created: int = 0
    existing_notes_filed: int = 0
    reveals_created_note: bool = False
    reopen_label: str = ""
    inspecting_receipt: bool = False
    command_revision: int = 0


def _review_order(plan: NoteImportPlan | None) -> tuple[ImportPreviewItem, ...]:
    """Return the plan's rows in the order the review groups them.

    Paging slices this, not the plan's own path order, so every group's rows
    are contiguous: a page then shows whole groups plus at most one group's
    boundary, instead of three groups' worth of unrelated slices (task-32250).
    """
    if plan is None:
        return ()
    position = {
        classification: index
        for index, classification in enumerate(REVIEW_CLASSIFICATION_ORDER)
    }
    return tuple(
        sorted(plan.items, key=lambda item: position.get(item.classification, 99))
    )


def review_run_key(item: ImportPreviewItem) -> tuple[str, ...]:
    """Return what makes two review rows interchangeable at a glance.

    The canvas collapses a run of these into one summary row, and the pager
    budgets by rendered rows, so both have to agree on where a run starts and
    ends -- hence one definition (task-32250).
    """
    folder, _, _ = item.source.display_path.rpartition("/")
    non_importable = item.classification in NON_IMPORTABLE_CLASSIFICATIONS
    return (
        folder,
        item.classification.value,
        item.selected_action.value,
        item.reason if non_importable else "",
        _membership_summary(item),
    )


def _paginate(
    ordered: tuple[ImportPreviewItem, ...], rows_per_page: int
) -> tuple[tuple[ImportPreviewItem, ...], ...]:
    """Fill pages by rendered rows, never cutting through a run."""
    pages: list[tuple[ImportPreviewItem, ...]] = []
    current: list[ImportPreviewItem] = []
    rendered = 0
    for _, grouped in groupby(ordered, key=review_run_key):
        run = tuple(grouped)
        for start in range(0, len(run), MAX_IMPORT_REVIEW_PAGE_ITEMS):
            chunk = run[start : start + MAX_IMPORT_REVIEW_PAGE_ITEMS]
            cost = 1 if len(chunk) >= UNIFORM_RUN_MIN else len(chunk)
            overflows = rendered + cost > rows_per_page or (
                len(current) + len(chunk) > MAX_IMPORT_REVIEW_PAGE_ITEMS
            )
            if current and overflows:
                pages.append(tuple(current))
                current = []
                rendered = 0
            current.extend(chunk)
            rendered += cost
    if current:
        pages.append(tuple(current))
    return tuple(pages) or ((),)


def _page(
    plan: NoteImportPlan | None,
    page_number: int,
    page_size: int,
    *,
    previous: NoteImportPage | None = None,
) -> NoteImportPage:
    size = min(max(int(page_size), 1), MAX_IMPORT_REVIEW_PAGE_SIZE)
    if plan is None:
        return NoteImportPage(page_size=size)
    layout = previous._layout if previous is not None else None
    if layout is None or layout.plan is not plan or layout.page_size != size:
        ordered = _review_order(plan)
        totals = Counter(item.classification.value for item in ordered)
        run_sizes: Counter[tuple[str, ...]] = Counter()
        for key, grouped in groupby(ordered, key=review_run_key):
            run_sizes[key] += sum(1 for _ in grouped)
        layout = _ReviewPageLayout(
            plan=plan,
            page_size=size,
            pages=_paginate(ordered, size),
            total_items=len(ordered),
            group_totals=tuple(
                (classification.value, totals[classification.value])
                for classification in REVIEW_CLASSIFICATION_ORDER
                if totals[classification.value]
            ),
            run_totals=tuple(run_sizes.items()),
        )
    page_count = len(layout.pages)
    number = min(max(int(page_number), 1), page_count)
    return NoteImportPage(
        items=layout.pages[number - 1],
        page_number=number,
        page_size=size,
        total_items=layout.total_items,
        page_count=page_count,
        has_previous=number > 1,
        has_next=number < page_count,
        group_totals=layout.group_totals,
        run_totals=layout.run_totals,
        _layout=layout,
    )


def initial_note_import_snapshot(
    *,
    page_size: int = MAX_IMPORT_REVIEW_PAGE_SIZE,
    latest_receipt: ImportExecutionReceipt | None = None,
) -> NoteImportWorkflowSnapshot:
    """Return a fresh selection state while optionally retaining one receipt."""

    return NoteImportWorkflowSnapshot(
        page=_page(None, 1, page_size),
        latest_receipt=latest_receipt,
    )


def add_selected_file(
    state: NoteImportWorkflowSnapshot, path: Path
) -> NoteImportWorkflowSnapshot:
    if state.selection_is_folder:
        raise ValueError("Cannot add a file after selecting a folder.")
    if not isinstance(path, Path):
        raise TypeError("path must be a Path.")
    paths = (
        state.selected_paths
        if path in state.selected_paths
        else state.selected_paths + (path,)
    )
    return replace(
        state,
        phase=NoteImportPhase.DESTINATION,
        selected_paths=paths,
        plan=None,
        page=_page(None, 1, state.page.page_size),
        approved_plan=None,
        progress=None,
        receipt=None,
        cancel_requested=False,
        decision_item_ids=frozenset(),
        revision=state.revision + (paths != state.selected_paths),
    )


def select_folder(
    state: NoteImportWorkflowSnapshot, path: Path
) -> NoteImportWorkflowSnapshot:
    if state.selected_paths:
        raise ValueError("A folder must be selected without files.")
    if not isinstance(path, Path):
        raise TypeError("path must be a Path.")
    return replace(
        state,
        phase=NoteImportPhase.SELECT,
        selected_paths=(path,),
        selection_is_folder=True,
        destination_segments=(),
        destination_input="",
        destination_error="",
        revision=state.revision + 1,
    )


def clear_selection(
    state: NoteImportWorkflowSnapshot,
) -> NoteImportWorkflowSnapshot:
    """Drop the current source selection and return to an empty SELECT phase.

    Args:
        state: The workflow state whose selection should be discarded.

    Returns:
        A fresh selection state that retains this session's latest receipt.
    """

    return replace(
        initial_note_import_snapshot(
            page_size=state.page.page_size,
            latest_receipt=state.latest_receipt,
        ),
        latest_skipped_items=state.latest_skipped_items,
        latest_resolved_links=state.latest_resolved_links,
        latest_dead_embeds=state.latest_dead_embeds,
        latest_source_count=state.latest_source_count,
        latest_count_only_receipt=state.latest_count_only_receipt,
        revision=state.revision + 1,
    )


def set_destination_segments(
    state: NoteImportWorkflowSnapshot, segments: tuple[str, ...]
) -> NoteImportWorkflowSnapshot:
    copied = tuple(segments)
    for segment in copied:
        if (
            not isinstance(segment, str)
            or not segment.strip()
            or segment != segment.strip()
            or segment in {".", ".."}
            or "/" in segment
            or "\\" in segment
            or "\x00" in segment
        ):
            raise ValueError("destination contains an invalid folder segment.")
    changed = copied != state.destination_segments
    return replace(
        state,
        phase=NoteImportPhase.DESTINATION,
        destination_segments=copied,
        destination_input="/".join(copied),
        destination_error="",
        plan=None if changed else state.plan,
        page=_page(None, 1, state.page.page_size) if changed else state.page,
        approved_plan=None if changed else state.approved_plan,
        revision=state.revision + changed,
    )


def _folder_name_error(value: str) -> str:
    if not value:
        return "Enter a Notes destination."
    if value != value.strip():
        return "Remove leading or trailing spaces from each folder name."
    if len(value) > 255:
        return "Use folder names with 255 characters or fewer."
    try:
        normalized = normalize_folder_name(value)
    except FolderValidationError:
        return "Enter a valid folder name without path separators."
    if normalized.display != value:
        return "Use each folder name exactly as it will appear in Notes."
    return ""


def parse_note_import_destination(
    value: str,
    *,
    max_segments: int | None = None,
) -> tuple[tuple[str, ...], str]:
    """Return safe destination segments and one inline correction message."""
    if not isinstance(value, str):
        raise TypeError("destination must be text.")
    if max_segments is not None and (type(max_segments) is not int or max_segments < 1):
        raise ValueError("max_segments must be a positive integer.")
    if not value:
        return (), "Enter a Notes destination."
    parts = tuple(re.split(r"[/\\]", value))
    if any(not part for part in parts):
        return (), "Remove the empty folder between separators."
    if max_segments is not None and len(parts) > max_segments:
        return (), f"Use a destination with {max_segments} folder levels or fewer."
    for part in parts:
        error = _folder_name_error(part)
        if error:
            return (), error
    return parts, ""


def set_destination_input(
    state: NoteImportWorkflowSnapshot,
    value: str,
    *,
    max_segments: int | None = None,
) -> NoteImportWorkflowSnapshot:
    """Retain exact typed destination text with parsed, mutation-free authority."""
    segments, error = parse_note_import_destination(
        value,
        max_segments=max_segments,
    )
    changed = (
        value != state.destination_input
        or segments != state.destination_segments
        or error != state.destination_error
    )
    return replace(
        state,
        phase=NoteImportPhase.DESTINATION,
        destination_input=value,
        destination_error=error,
        destination_segments=segments,
        plan=None if changed else state.plan,
        review_effects=() if changed else state.review_effects,
        page=_page(None, 1, state.page.page_size) if changed else state.page,
        approved_plan=None if changed else state.approved_plan,
        revision=state.revision + changed,
    )


def begin_checking(state: NoteImportWorkflowSnapshot) -> NoteImportWorkflowSnapshot:
    if (
        not state.can_check
        and state.phase is not NoteImportPhase.REVIEW
        and state.plan is None
    ):
        raise ValueError("The import selection is not ready to check.")
    return replace(
        state,
        phase=NoteImportPhase.CHECKING,
        plan=None,
        review_effects=(),
        page=_page(None, 1, state.page.page_size),
        approved_plan=None,
        progress=None,
        receipt=None,
        cancel_requested=False,
        decision_item_ids=frozenset(),
        collision_rename_input="",
        collision_rename_error="",
        revision=state.revision + 1,
    )


def show_review(
    state: NoteImportWorkflowSnapshot,
    plan: NoteImportPlan,
    *,
    review_effects: tuple[NoteImportReviewEffect, ...] = (),
    page_number: int = 1,
) -> NoteImportWorkflowSnapshot:
    if state.phase is not NoteImportPhase.CHECKING:
        raise ValueError("Review may only follow checking.")
    if type(plan) is not NoteImportPlan:
        raise TypeError("plan must be a NoteImportPlan.")
    collision = plan.root_collision
    renamed_root = bool(
        collision is not None
        and collision.choice is RootCollisionChoice.RENAMED_ROOT
        and collision.resolved_label
    )
    return replace(
        state,
        phase=NoteImportPhase.REVIEW,
        plan=plan,
        review_effects=tuple(review_effects),
        page=_page(plan, page_number, state.page.page_size),
        approved_plan=None,
        cancel_requested=False,
        decision_item_ids=frozenset(),
        # An unresolved collision leaves this empty on purpose (task-32262):
        # pre-filling the name that already collides arms "Use another name"
        # against a value that cannot resolve anything.
        collision_rename_input=collision.resolved_label if renamed_root else "",
        # task-32262: the rename field opened already painted red against a
        # name the user had not touched. A validation error belongs to typed
        # input; `set_collision_rename` raises it the moment there is any.
        collision_rename_error="",
        revision=state.revision + 1,
    )


def set_review_page(
    state: NoteImportWorkflowSnapshot, page_number: int
) -> NoteImportWorkflowSnapshot:
    if state.plan is None:
        raise ValueError("A review plan is required.")
    return replace(
        state,
        page=_page(state.plan, page_number, state.page.page_size, previous=state.page),
    )


def set_root_collision_resolution(
    state: NoteImportWorkflowSnapshot,
    choice: RootCollisionChoice,
    *,
    resolved_label: str | None = None,
) -> NoteImportWorkflowSnapshot:
    if state.plan is None or state.plan.root_collision is None:
        raise ValueError("A root collision is required.")
    collision = state.plan.root_collision
    updated_collision = RootCollisionState(
        proposed_label=collision.proposed_label,
        collides=collision.collides,
        choice=choice,
        resolved_label=resolved_label,
    )
    plan = replace(state.plan, root_collision=updated_collision)
    return replace(
        state,
        plan=plan,
        page=_page(plan, state.page.page_number, state.page.page_size),
        approved_plan=None,
        revision=state.revision + 1,
    )


def set_collision_rename(
    state: NoteImportWorkflowSnapshot,
    value: str,
    *,
    error: str,
) -> NoteImportWorkflowSnapshot:
    """Retain an exact rename proposal and clear stale rename approval."""
    if state.plan is None or state.plan.root_collision is None:
        raise ValueError("A root collision is required.")
    collision = state.plan.root_collision
    plan = state.plan
    if (
        collision.choice is RootCollisionChoice.RENAMED_ROOT
        and value != collision.resolved_label
    ):
        plan = replace(
            plan,
            root_collision=RootCollisionState(
                proposed_label=collision.proposed_label,
                collides=collision.collides,
            ),
        )
    changed = (
        value != state.collision_rename_input
        or error != state.collision_rename_error
        or plan is not state.plan
    )
    return replace(
        state,
        plan=plan,
        page=_page(
            plan, state.page.page_number, state.page.page_size, previous=state.page
        ),
        approved_plan=None if changed else state.approved_plan,
        collision_rename_input=value,
        collision_rename_error=error,
        revision=state.revision + changed,
    )


def set_item_decision(
    state: NoteImportWorkflowSnapshot,
    item_id: str,
    *,
    action: ImportAction,
    replace_content: bool,
    add_membership: bool,
) -> NoteImportWorkflowSnapshot:
    if state.plan is None:
        raise ValueError("A review plan is required.")
    item = next(
        (candidate for candidate in state.plan.items if candidate.item_id == item_id),
        None,
    )
    if (
        action is ImportAction.UPDATE_EXISTING
        and item is not None
        and item.match is not None
        and item.match.kind is ImportMatchKind.UNCERTAIN
    ):
        raise ValueError("The uncertain match must be confirmed before updating.")
    plan = apply_item_override(
        state.plan,
        item_id,
        action,
        replace_content=replace_content,
        add_membership=add_membership,
    )
    return replace(
        state,
        plan=plan,
        page=_page(plan, state.page.page_number, state.page.page_size),
        approved_plan=None,
        decision_item_ids=state.decision_item_ids | {item_id},
        revision=state.revision + 1,
    )


def set_approved_plan(
    state: NoteImportWorkflowSnapshot, approved: ApprovedNoteImportPlan
) -> NoteImportWorkflowSnapshot:
    if state.plan is None or approved.plan is not state.plan:
        raise ValueError("Approval must bind the exact current plan.")
    if not state.can_approve:
        raise ValueError(state.approval_blocker)
    return replace(state, approved_plan=approved)


def begin_importing(state: NoteImportWorkflowSnapshot) -> NoteImportWorkflowSnapshot:
    if (
        state.plan is None
        or state.approved_plan is None
        or state.approved_plan.plan is not state.plan
    ):
        raise ValueError("An exact approved plan is required before importing.")
    progress = ImportExecutionProgress(
        state=ImportSessionState.PENDING,
        # task-32258: this used to seed the bar with the review's SOURCE
        # count, so the first real progress message moved the denominator
        # under the reader. The ledger counts planned changes; so does this.
        total=planned_plan_change_count(state.plan),
        completed=0,
        imported=0,
        updated=0,
        skipped=0,
        failed=0,
        retryable=0,
    )
    return replace(
        state,
        phase=NoteImportPhase.IMPORTING,
        progress=progress,
        cancel_requested=False,
        revision=state.revision + 1,
    )


def apply_import_progress(
    state: NoteImportWorkflowSnapshot, progress: ImportExecutionProgress
) -> NoteImportWorkflowSnapshot:
    if state.phase is not NoteImportPhase.IMPORTING:
        raise ValueError("Progress requires an active import.")
    previous = state.progress
    if previous is not None:
        admitting_first_progress = (
            previous.state is ImportSessionState.PENDING
            and previous.completed == 0
            and progress.state is not ImportSessionState.PENDING
        )
        if progress.total != previous.total and not admitting_first_progress:
            raise ValueError("Progress total cannot change.")
        counters = (
            "completed",
            "imported",
            "updated",
            "skipped",
            "failed",
            "retryable",
        )
        if any(getattr(progress, name) < getattr(previous, name) for name in counters):
            raise ValueError("Import progress cannot regress.")
    return replace(state, progress=progress)


def request_import_cancellation(
    state: NoteImportWorkflowSnapshot,
) -> NoteImportWorkflowSnapshot:
    if state.phase not in {NoteImportPhase.CHECKING, NoteImportPhase.IMPORTING}:
        raise ValueError("Cancellation requires active checking or importing.")
    if state.cancel_requested:
        return state
    return replace(state, cancel_requested=True)


def settle_import(
    state: NoteImportWorkflowSnapshot,
    receipt: ImportExecutionReceipt,
    *,
    recovered: bool = False,
) -> NoteImportWorkflowSnapshot:
    if state.phase is not NoteImportPhase.IMPORTING or state.approved_plan is None:
        raise ValueError("An active approved import is required.")
    if receipt.approval_id != state.approved_plan.approval_id:
        raise ValueError("Receipt approval does not match the active import.")
    if receipt.state in {ImportSessionState.PENDING, ImportSessionState.RUNNING}:
        raise ValueError("Only a terminal receipt can settle an import.")
    count_only = recovered or state.count_only_receipt
    complete = receipt.state is ImportSessionState.COMPLETED and not count_only
    return replace(
        state,
        phase=NoteImportPhase.RECEIPT,
        progress=None,
        receipt=receipt,
        latest_receipt=receipt,
        latest_skipped_items=()
        if count_only
        else _skipped_items(state, min(receipt.skipped, MAX_RECEIPT_SKIPPED_ROWS)),
        latest_resolved_links=resolved_wikilink_count(state.approved_plan.plan)
        if complete
        else 0,
        latest_dead_embeds=embedded_file_plan_count(state.approved_plan.plan)
        if complete
        else 0,
        latest_source_count=len(state.approved_plan.plan.items),
        count_only_receipt=count_only,
        latest_count_only_receipt=count_only,
        cancel_requested=False,
        revision=state.revision + 1,
    )


def interrupt_import(
    state: NoteImportWorkflowSnapshot, receipt: ImportExecutionReceipt | None
) -> NoteImportWorkflowSnapshot:
    """Retain the exact approval without granting a fresh review or retry."""
    approved = state.approved_plan
    if (
        state.phase is not NoteImportPhase.IMPORTING
        or approved is None
        or approved.plan is not state.plan
    ):
        raise ValueError("An active approved import is required.")
    if receipt is not None and (
        receipt.approval_id != approved.approval_id
        or receipt.state not in {ImportSessionState.PENDING, ImportSessionState.RUNNING}
    ):
        raise ValueError("Recovery requires an exact nonterminal receipt.")
    return replace(
        state,
        phase=NoteImportPhase.INTERRUPTED,
        progress=None,
        receipt=receipt,
        cancel_requested=False,
        count_only_receipt=True,
        revision=state.revision + 1,
    )


def begin_retry(state: NoteImportWorkflowSnapshot) -> NoteImportWorkflowSnapshot:
    if not state.can_retry or state.approved_plan is None or state.plan is None:
        raise ValueError("The receipt has no retryable failures.")
    progress = ImportExecutionProgress(
        state=ImportSessionState.PENDING,
        total=state.receipt.total
        if state.receipt is not None
        else planned_plan_change_count(state.plan),
        completed=0,
        imported=0,
        updated=0,
        skipped=0,
        failed=0,
        retryable=0,
    )
    return replace(
        state,
        phase=NoteImportPhase.IMPORTING,
        progress=progress,
        cancel_requested=False,
        revision=state.revision + 1,
    )


def revisit_latest_receipt(
    state: NoteImportWorkflowSnapshot,
) -> NoteImportWorkflowSnapshot:
    if not state.can_revisit_receipt:
        raise ValueError("There is no receipt to revisit.")
    return replace(
        state,
        phase=NoteImportPhase.RECEIPT,
        receipt=state.latest_receipt,
        progress=None,
        cancel_requested=False,
        count_only_receipt=state.latest_count_only_receipt,
        revision=state.revision + 1,
    )


def project_library_note_import_snapshot(
    state: NoteImportWorkflowSnapshot,
) -> LibraryNoteImportSnapshot:
    """Project private workflow authority into bounded, path-safe UI copy."""

    if state.phase is NoteImportPhase.INTERRUPTED or (
        state.count_only_receipt and state.phase is NoteImportPhase.RECEIPT
    ):
        receipt = state.receipt
        status = _receipt_status(receipt)
        retry = _retry_label(state)
        if state.phase is NoteImportPhase.INTERRUPTED:
            status = (
                "⚠ Import status could not be verified."
                if receipt is None
                else "⚠ Import interrupted."
            )
        return LibraryNoteImportSnapshot(
            phase=state.phase.value,
            status_line=status,
            selected_names=(),
            selection_kind="",
            destination="",
            preview_items=(),
            page=1,
            page_count=1,
            can_check=False,
            check_disabled_reason="",
            can_import=False,
            import_disabled_reason="",
            receipt_line=_format_counts(_change_counts(receipt))
            if receipt is not None
            else "",
            receipt_detail=_receipt_detail(
                receipt,
                state.latest_source_count
                if state.phase is NoteImportPhase.RECEIPT
                else 0,
            ),
            retry_available=state.can_retry,
            retry_label=retry,
            notes_created=receipt.imported
            if receipt and state.phase is NoteImportPhase.RECEIPT
            else 0,
            existing_notes_filed=receipt.updated
            if receipt and state.phase is NoteImportPhase.RECEIPT
            else 0,
        )

    review = state.phase is NoteImportPhase.REVIEW
    shows_source = review or state.phase in {
        NoteImportPhase.SELECT,
        NoteImportPhase.DESTINATION,
    }
    effects = (
        {effect.item_id: effect for effect in state.review_effects} if review else {}
    )
    items = tuple(
        LibraryNoteImportItemSnapshot(
            item_id=item.item_id,
            name=item.source.display_path,
            classification=item.classification.value,
            action=item.selected_action.value,
            reason=item.reason,
            can_update=ImportAction.UPDATE_EXISTING in item.allowed_actions
            and bool(item.memberships)
            and item.match is not None
            and item.match.kind
            in {ImportMatchKind.EXACT, ImportMatchKind.USER_CONFIRMED},
            uncertain=bool(
                item.match is not None and item.match.kind is ImportMatchKind.UNCERTAIN
            ),
            confirmed=bool(
                item.match is not None
                and item.match.kind is ImportMatchKind.USER_CONFIRMED
            ),
            target_label=_target_label(effects.get(item.item_id)),
            effect_summary=_effect_summary(item),
            membership_summary=_membership_summary(item),
        )
        for item in (state.page.items if review else ())
    )
    collision = state.plan.root_collision if review and state.plan is not None else None
    progress = state.progress
    receipt = state.receipt
    if state.phase is NoteImportPhase.CHECKING:
        status = f"◌ Checking {state.selected_count} selected source{'s' if state.selected_count != 1 else ''}…"
    elif state.phase is NoteImportPhase.REVIEW:
        # task-32258: "66 items" above a progress bar reading "67 of 67" and
        # a receipt reading "59 + 8" gave one import three bare numbers. Each
        # surface now names its own unit; these are the sources being reviewed.
        status = f"Review {state.page.total_items} source{'s' if state.page.total_items != 1 else ''} before import."
    elif state.phase is NoteImportPhase.IMPORTING:
        status = (
            "Stopping after the current item…"
            if state.cancel_requested
            else "Importing notes…"
        )
    elif state.phase is NoteImportPhase.RECEIPT:
        status = _receipt_status(receipt)
    elif state.selected_count:
        # task-32554 AC#2: this used to restate the selection -- "1 folder
        # selected." directly above the pane's own "1 folder selected:
        # /Users/…/vault", the same fact twice with the useful half only in
        # the second. The status line says what to do next instead; the
        # summary below it owns the selection.
        status = (
            "Choose a Notes destination, then check the selection."
            if state.requires_destination and not state.destination_segments
            else "Check the selection to see what will be imported."
        )
    else:
        status = "Choose one or more files, or one folder."
    selection_kind = (
        "folder"
        if state.selection_is_folder
        else ("files" if state.selected_paths else "")
    )
    return LibraryNoteImportSnapshot(
        phase=state.phase.value,
        # A folder pick keeps its full absolute path (task-32122 Step 3):
        # "1 folder selected: notes-review" hid which of two same-named
        # folders was actually chosen. File picks stay basenames -- the
        # files list already shows several side by side, where full paths
        # would overflow every reasonable pane width.
        selected_names=tuple(
            str(path) if state.selection_is_folder else path.name
            for path in (state.selected_paths if shows_source else ())
        ),
        selection_kind=selection_kind if shows_source else "",
        destination=state.destination_input if shows_source else "",
        destination_error=state.destination_error if shows_source else "",
        status_line=status,
        preview_items=items,
        page=state.page.page_number,
        page_count=state.page.page_count,
        group_totals=state.page.group_totals,
        run_totals=state.page.run_totals,
        can_check=state.can_check,
        check_disabled_reason=(
            "Choose a source first."
            if not state.selected_paths
            else state.destination_error
            if state.destination_error
            else "Choose a Notes destination."
            if state.requires_destination and not state.destination_segments
            else ""
        ),
        can_import=state.can_approve,
        import_disabled_reason=state.approval_blocker,
        collision_kind="root" if collision and collision.collides else "",
        collision_name=(collision.resolved_label or collision.proposed_label)
        if collision
        else "",
        collision_choice=collision.choice.value
        if collision and collision.choice
        else "",
        collision_reason=_collision_reason(collision),
        collision_rename_input=state.collision_rename_input,
        collision_rename_error=state.collision_rename_error,
        collision_rename_available=bool(
            state.collision_rename_input and not state.collision_rename_error
        ),
        progress_completed=progress.completed if progress else 0,
        progress_total=progress.total if progress else 0,
        progress_detail=_format_counts(_change_counts(progress)) if progress else "",
        # task-32258: the receipt used to state one outcome three times --
        # "Import completed." in the header, a counted line, then the same
        # counts again in other words. The outcome is stated once, here; the
        # quiet line below it reconciles the two denominators instead.
        receipt_line=_receipt_outcome(
            receipt, state.latest_resolved_links, state.latest_dead_embeds
        ),
        receipt_detail=_receipt_detail(receipt, state.latest_source_count),
        skipped_count=receipt.skipped if receipt else 0,
        skipped_items=state.latest_skipped_items if receipt else (),
        resolved_links=state.latest_resolved_links if receipt else 0,
        notes_created=receipt.imported if receipt else 0,
        existing_notes_filed=receipt.updated if receipt else 0,
        reveals_created_note=bool(state.receipt_reveal_note_id),
        retryable_failures=receipt.retryable if receipt else 0,
        retry_available=state.can_retry,
        obsidian_available=state.vault_detected,
        obsidian_mode=state.obsidian_mode,
        obsidian_reason=_obsidian_reason(state),
        retry_label=_retry_label(state),
        can_cancel=state.can_cancel,
    )


def _retry_label(state: NoteImportWorkflowSnapshot) -> str:
    if not state.can_retry:
        return ""
    receipt = state.receipt
    if state.phase is NoteImportPhase.INTERRUPTED:
        if receipt is None:
            return "Retry recovery"
        if receipt.completed == receipt.total and not receipt.retryable:
            return "Finish recovery"
        return "Retry unfinished items"
    if receipt is not None and receipt.completed < receipt.total:
        return "Retry unfinished items"
    if receipt is not None and receipt.retryable:
        noun = "failure" if receipt.retryable == 1 else "failures"
        return f"Retry {receipt.retryable} {noun}"
    return "Retry unfinished items"


def _collision_reason(collision: RootCollisionState | None) -> str:
    """Say what the chosen (or unchosen) collision resolution will do."""
    if collision is None or not collision.collides:
        return ""
    if collision.choice is None:
        return "Choose how to handle the existing folder."
    if collision.choice is RootCollisionChoice.USE_EXISTING:
        return "These notes will go into the folder that already exists."
    label = collision.resolved_label or collision.proposed_label
    return (
        f"A folder with this name already exists. These notes will go into "
        f"{label} instead — choose another option to change that."
    )


def _target_label(effect: NoteImportReviewEffect | None) -> str:
    if effect is None or not effect.target_title:
        return ""
    title = (
        effect.target_title
        if len(effect.target_title) <= 120
        else f"{effect.target_title[:119]}…"
    )
    version = (
        f" (version {effect.target_version})"
        if effect.target_version is not None
        else ""
    )
    return f"Existing note: {title}{version}."


def _membership_summary(item: ImportPreviewItem) -> str:
    if item.selected_action is not ImportAction.UPDATE_EXISTING:
        if item.selected_action is ImportAction.SKIP:
            return "Folder placement: no change."
        verb = "Create in"
    elif not item.add_membership:
        return "Folder placement: unchanged."
    else:
        verb = "Folder placement: add"
    paths = tuple(
        dict.fromkeys(" / ".join(entry.folder_segments) for entry in item.memberships)
    )
    shown = "; ".join(paths[:3])
    if len(paths) > 3:
        shown = f"{shown}; and {len(paths) - 3} more"
    return f"{verb} {shown}."


def _effect_summary(item: ImportPreviewItem) -> str:
    """One clause saying what this source does to note content.

    task-32554 AC#1: every clause used to open "Content: ". The row already
    reads ``<path> · <this> · <folder placement>``, so the column's subject
    is the one thing it never needed to name -- 9 columns spent on every
    row of a 65-row review, on the rows whose tail was being clipped.
    """
    if item.selected_action is ImportAction.SKIP:
        return "No change."
    if item.selected_action is ImportAction.CREATE_NEW:
        count = len(item.payloads)
        titles = ", ".join(
            _bounded_title(payload.title) for payload in item.payloads[:2]
        )
        if count > 2:
            titles = f"{titles}, and {count - 2} more"
        keywords = tuple(
            dict.fromkeys(
                keyword for payload in item.payloads for keyword in payload.keywords
            )
        )
        links = sum(len(payload.wikilinks) for payload in item.payloads)
        parts = [f"Create {count} new {'note' if count == 1 else 'notes'}: {titles}"]
        if keywords:
            shown = ", ".join(keywords[:4])
            if len(keywords) > 4:
                shown = f"{shown}, and {len(keywords) - 4} more"
            parts.append(f"keywords {shown}")
        if links:
            parts.append(f"{links} link{'' if links == 1 else 's'}")
        # task-32262: `mood: ok` used to vanish with no row and no receipt
        # line. Name the properties that do not survive the import.
        dropped = tuple(
            dict.fromkeys(
                key
                for payload in item.payloads
                for key in payload.unimported_frontmatter_keys
            )
        )
        if dropped:
            shown = ", ".join(dropped[:4])
            if len(dropped) > 4:
                shown = f"{shown}, and {len(dropped) - 4} more"
            parts.append(f"not imported: {shown}")
        embeds = _embed_clause(item)
        if embeds:
            parts.append(embeds)
        return f"{' · '.join(parts)}."
    return "Keep existing content."


def _embed_clause(item: ImportPreviewItem) -> str:
    """Say what an Obsidian embed becomes once this source is imported.

    task-32618 (B caps 23/27): the review already classifies the embedded PNG
    as "Unsupported · Image — not a note", but never told the reader that the
    NOTES embedding it keep the raw ``![[…]]`` on screen afterwards. It names
    what the reader will see, not the classification -- the review's own
    ``![[image]]`` row is the internal fact; "shows as ![[…]] text" is the
    outcome.

    Args:
        item: One reviewed preview item.

    Returns:
        The clause, or ``""`` when this item writes no embeds.
    """
    count = item_embedded_file_count(item)
    if not count:
        return ""
    noun = "embed" if count == 1 else "embeds"
    return (
        f"{count} {noun} shows as ![[…]] text, not the file"
        if count == 1
        else (f"{count} {noun} show as ![[…]] text, not the files")
    )


def vault_recognition_line(
    *,
    notes: int,
    skipped_folders: tuple[str, ...],
    already_imported: int,
    already_synced: bool,
) -> str:
    """Say a folder was recognised as a vault, before the review (task-32641).

    The detection already existed -- it just arrived inside the review,
    where changing your mind costs a scan. This is the same fact on the
    confirmation line, where the folder can still be swapped.

    The counts are of what the scan actually found. What is skipped is
    stated as the RULE the import follows, not as a tally: the vault-owned
    folders are named when they exist, and empty files are always skipped,
    which is true of every import whether or not this folder has one.

    Args:
        notes: Files the scan would read as notes.
        skipped_folders: Vault-owned folders found at the root, already
            spelled as the user sees them (``.obsidian/``).
        already_imported: How many of those files a completed Import once
            has already brought in.
        already_synced: Whether a lasting-sync root already covers this
            folder -- the duplicate-vault case (task-32605, task-32637),
            named where the user can still choose differently.

    Returns:
        One bounded line, or ``""`` when there is nothing to recognise.
    """
    if notes < 0:
        raise ValueError("notes must be non-negative.")
    parts = [f"Obsidian vault · {notes} note{'' if notes == 1 else 's'} to read"]
    # "empty files" is the last item of the same list, not a trailing clause:
    # "skips .obsidian/ and empty files" rather than "skips .obsidian/, and
    # empty files".
    skipped = (*skipped_folders, "empty files")
    listed = (
        skipped[0]
        if len(skipped) == 1
        else f"{', '.join(skipped[:-1])} and {skipped[-1]}"
    )
    parts.append(f"skips {listed}")
    if already_imported:
        parts.append(f"{already_imported} already imported")
    if already_synced:
        parts.append("this folder is already kept in sync")
    return " · ".join(parts)


def _obsidian_reason(state: NoteImportWorkflowSnapshot) -> str:
    """Say what reading this selection as an Obsidian vault does, either way."""
    if not state.vault_detected:
        return ""
    if state.obsidian_mode:
        return (
            "Obsidian vault: skips .obsidian, .trash and Templates, takes titles "
            "and tags from frontmatter, and links [[notes]] imported together."
        )
    # TASK-34000.31 fix rounds 1-2 + final review I-2/M-4: with the toggle off
    # a block is read and removed only when every property is one Chatbook
    # reads, or the block is Chatbook's own export (it carries note_id, or id
    # + created_at + updated_at); anything else -- a daily note's date: beside
    # tags: included -- stays whole.
    return (
        "Obsidian vault off: imports every folder, keeps frontmatter in the note "
        "body unless every property is one Chatbook reads (title, tags, keywords, "
        "aliases) or the block is one Chatbook exported (date, id, …), and "
        "leaves [[links]] as text."
    )


def _bounded_title(title: str) -> str:
    """Keep one resulting note title readable in a compact review row."""
    return title if len(title) <= 80 else f"{title[:79]}…"


def _receipt_status(receipt: ImportExecutionReceipt | None) -> str:
    if receipt is None:
        return "Import status unavailable."
    if receipt.state is ImportSessionState.COMPLETED:
        return "Import completed."
    if receipt.state is ImportSessionState.CANCELLED:
        return "Import cancelled after the current item."
    if receipt.state is ImportSessionState.NEEDS_ATTENTION:
        return "Import needs attention."
    return "Import status unavailable."


def _skipped_items(
    state: NoteImportWorkflowSnapshot,
    limit: int,
) -> tuple[tuple[str, str], ...]:
    """Name the reviewed sources this import left alone, with their reason.

    The executor works the plan in order, so the first ``limit`` skips are the
    ones a partial run actually reached. ``limit`` is the receipt's own skipped
    count (bounded), which keeps the rendered rows and the disclosure heading
    from disagreeing on a cancelled import.

    Args:
        state: A settling workflow state whose reviewed plan is still present.
        limit: How many skipped rows the receipt can honestly account for.

    Returns:
        ``(display path, reason)`` for each skip, in plan order.
    """

    if state.plan is None or limit <= 0:
        return ()
    return tuple(
        (
            item.source.display_path,
            # Only a skip the user chose is theirs: an unchanged repeat and
            # every non-importable source already default to SKIP, and their
            # own reason says why (review of task-32130).
            item.reason
            if item.default_action is ImportAction.SKIP
            else "Skipped by you.",
        )
        for item in state.plan.items
        if item.selected_action is ImportAction.SKIP
    )[:limit]


def _change_counts(
    counts: ImportExecutionProgress | ImportExecutionReceipt,
) -> tuple[tuple[int, str, str, str], ...]:
    return (
        (counts.imported, "note", "notes", "created"),
        (counts.updated, "existing note", "existing notes", "filed"),
        (counts.skipped, "file", "files", "skipped"),
        (counts.failed, "file", "files", "failed"),
    )


def _format_counts(counts: tuple[tuple[int, str, str, str], ...]) -> str:
    return " · ".join(
        f"{count} {singular if count == 1 else plural} {verb}"
        for count, singular, plural, verb in counts
        if count
    )


def _receipt_outcome(
    receipt: ImportExecutionReceipt | None,
    resolved_links: int = 0,
    dead_embeds: int = 0,
) -> str:
    """State what this import did, once, in counted plain words.

    Args:
        receipt: The settled receipt, or None before one exists.
        resolved_links: Obsidian links that found a note in the same batch.
        dead_embeds: ``![[…]]`` embeds the imported notes will show as text.

    Returns:
        One sentence naming every non-zero outcome and its unit.
    """
    if receipt is None:
        return ""
    # task-32130: "All planned items settled." named no outcome at all.
    # Each row carries its own plural, because task-32622 AC#2 needed a
    # clause ("links to imported notes") that no "+s" rule produces: "54
    # links resolved" said nothing about WHAT resolved, and the review's own
    # visible link rows were nowhere near 54, so the number read as either a
    # different thing or the same thing twice (B cap 25, A cap 22).
    counts = (
        *_change_counts(receipt),
        # task-32178/task-32622: Obsidian links that found a note in the same
        # batch, now named as what they are -- they are counted per link
        # occurrence, across every note the batch creates.
        (
            resolved_links,
            "link to an imported note",
            "links to imported notes",
            "rewritten",
        ),
        # task-32618: the review says the image is not imported; without this
        # the receipt never says the notes that embed it keep the raw
        # ![[…]] syntax on screen.
        (dead_embeds, "embedded file", "embedded files", "left as text"),
    )
    return _format_counts(counts) or "Nothing changed"


def _receipt_detail(
    receipt: ImportExecutionReceipt | None,
    reviewed_sources: int = 0,
) -> str:
    """Reconcile the receipt's denominator with the one the review showed.

    Args:
        receipt: The settled receipt, or None before one exists.
        reviewed_sources: How many sources the approved review listed.

    Returns:
        The caveat for an unfinished run, followed by the two denominators
        stated together so they cannot read as a contradiction (task-32258).
    """
    if receipt is None:
        return ""
    if receipt.state in {ImportSessionState.PENDING, ImportSessionState.RUNNING}:
        unit = "planned change" if receipt.total == 1 else "planned changes"
        return f"{receipt.completed} of {receipt.total} {unit} accounted for."
    caveat = (
        "Cancelled. Finished items were not rolled back."
        if receipt.state is ImportSessionState.CANCELLED
        else "Some items failed. Completed changes were kept."
        if receipt.state is ImportSessionState.NEEDS_ATTENTION
        else ""
    )
    if not reviewed_sources:
        return caveat
    changes = (
        f"{receipt.total} planned change"
        f"{'' if receipt.total == 1 else 's'} from {reviewed_sources} reviewed "
        f"source{'' if reviewed_sources == 1 else 's'}."
    )
    return f"{caveat} {changes}".strip()
