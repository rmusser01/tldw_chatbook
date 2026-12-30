"""Focused controller for inert lasting Notes sync presentation flows."""

from __future__ import annotations

import contextlib
from collections.abc import Awaitable, Callable
from dataclasses import replace
from datetime import datetime
from typing import TYPE_CHECKING, Never, Protocol

from loguru import logger

from tldw_chatbook.Notes.note_import_discovery import folder_is_obsidian_vault

from tldw_chatbook.Library.library_notes_lasting_sync_state import (
    ITEM_LABEL_MAX_CHARS,
    LASTING_SYNC_HISTORY_PAGE_SIZE,
    LastingSyncApplyBlocker,
    LastingSyncHistory,
    LastingSyncHistoryRow,
    LastingSyncReview,
    LastingSyncReviewSource,
    LastingSyncReceiptRow,
    LastingSyncRootRow,
    LastingSyncWriteReceipt,
    LibraryNotesLastingSyncSnapshot,
    build_reconciliation_review,
    check_failure_line,
    migration_activation_blocked_line,
    ROOT_STATUS_LABELS,  # noqa: F401 -- live root-projection owner dependency
    root_status_label,  # noqa: F401 -- live root-projection owner dependency
    check_failure_row,
    recovery_finished_line,
    initial_lasting_sync_snapshot,
    set_setup_value,
    stopped_sync_row,  # noqa: F401 -- live root-projection owner dependency
    validate_lasting_sync_history_page,
)
from tldw_chatbook.Notes.notes_sync_conflicts import (
    ConflictApplyResult,
    ConflictComparison,
    ConflictSelection,
    NotesSyncConflictChoice,
    eligible_conflict_reason,
)
from tldw_chatbook.Notes.notes_sync_reconciler import (
    ReconciliationAttentionKind,
    ReconciliationPlan,
)
from tldw_chatbook.Notes.notes_sync_models import (
    NOTES_SYNC_MANUAL_APPLY_ACTION_KINDS,
    NotesSyncActionKind,
    NotesSyncControlResult,
    NotesSyncDirection,
    NotesSyncOperationState,
    NotesSyncRootRuntimeSnapshot,
    NotesSyncRuntimeSnapshot,
)
from tldw_chatbook.Utils.Utils import elide_path_middle

if TYPE_CHECKING:
    from tldw_chatbook.Notes.notes_sync_executor import NotesSyncExecutionResult
    from tldw_chatbook.Notes.notes_sync_runtime import (
        NotesSyncRootSetup,
        RuntimeBindingLabel,
        RuntimeConflictHistoryRow,
        RuntimeConflictLabel,
        RuntimeConflictReceipt,
        RuntimeWriteReceipt,
    )


def _carries_obsidian_marker(folder: str) -> bool:
    """Return whether the chosen folder is an Obsidian vault (task-32535).

    The body moved to ``Notes.note_import_discovery.folder_is_obsidian_vault``
    (task-32643 AC#4) so the folder PICKER can mark a vault in its listing
    with the same predicate rather than a second copy of it. This name stays
    as this module's local spelling of the question.
    """

    return folder_is_obsidian_vault(folder)


class LastingSyncRuntimePort(Protocol):
    """Only the public runtime operations the Library UI is allowed to call.

    The UI plan's initial list omitted the TASK-19009 public manual-check alias
    and operation-specific cleanup method; both are included here so the root
    canvas uses the existing runtime instead of inventing parallel seams.
    """

    def snapshot(self) -> NotesSyncRuntimeSnapshot: ...

    async def check_root(self, root_id: str) -> ReconciliationPlan: ...

    async def review_setup(self, setup: NotesSyncRootSetup) -> ReconciliationPlan: ...

    async def abandon_setup(self, root_id: str) -> None: ...

    async def request_sync_now(self, root_id: str) -> ReconciliationPlan: ...

    async def apply_reviewed(
        self,
        root_id: str,
        observation_token: str,
        action_ids: tuple[str, ...],
        selections: tuple[ConflictSelection, ...] = (),
    ) -> ConflictApplyResult: ...

    async def compare_conflict(
        self, root_id: str, observation_token: str, binding_id: str
    ) -> ConflictComparison: ...

    async def conflict_labels(
        self, root_id: str, observation_token: str
    ) -> tuple[RuntimeConflictLabel, ...]: ...

    async def binding_labels(
        self, root_id: str, binding_ids: tuple[str, ...]
    ) -> tuple[RuntimeBindingLabel, ...]: ...

    async def active_conflict_receipts(
        self, root_id: str
    ) -> tuple[RuntimeConflictReceipt, ...]: ...

    def dismiss_conflict_receipt(self, root_id: str, operation_id: str) -> None: ...

    async def undo_resolution(
        self, root_id: str, operation_id: str
    ) -> NotesSyncExecutionResult: ...

    async def resolution_history(
        self,
        root_id: str,
        *,
        limit: int = 100,
        offset: int = 0,
        now: int | None = None,
    ) -> tuple[RuntimeConflictHistoryRow, ...]: ...

    async def activate_root(
        self, root_id: str, authorization: object
    ) -> NotesSyncControlResult: ...

    async def pause_root(self, root_id: str) -> NotesSyncControlResult: ...

    async def resume_root(self, root_id: str) -> NotesSyncControlResult: ...

    async def retarget_root(
        self, root_id: str, target: str
    ) -> NotesSyncControlResult: ...

    async def disconnect_root(
        self, root_id: str, keep: bool
    ) -> NotesSyncControlResult: ...

    async def resolve_cleanup(self, root_id: str, operation_id: str) -> object: ...

    async def write_receipts(
        self, root_id: str, *, limit: int = 20
    ) -> tuple[RuntimeWriteReceipt, ...]: ...


class _ImportOncePort(Protocol):
    def begin_selection(self) -> None: ...


class InertLastingSyncRuntime:
    """Honest structural adapter when the app-owned runtime is unavailable.

    TASK-21249: the default snapshot keeps reporting the cutover-shaped
    ``("awaiting_cutover", "finish_upgrade")`` pair for harness doubles and
    pre-cutover builds. When the app's lazy runtime property FAILED to
    build, construct with ``status="failed", next_action="review_settings"``
    instead -- a construction failure must be distinguishable from
    "feature not available yet", both in the UI (the ``failed`` status
    branch already exists) and in support logs (the wiring mixin logs the
    build exception at ERROR before handing this adapter over).
    """

    def __init__(
        self,
        *,
        status: str = "awaiting_cutover",
        next_action: str = "finish_upgrade",
    ) -> None:
        self._status = status
        self._next_action = next_action

    def snapshot(self) -> NotesSyncRuntimeSnapshot:
        return NotesSyncRuntimeSnapshot(self._status, self._next_action)

    async def _blocked(self) -> Never:
        raise RuntimeError("notes_sync_cutover_not_admitted")

    async def check_root(self, root_id: str) -> ReconciliationPlan:
        return await self._blocked()

    async def review_setup(self, setup: NotesSyncRootSetup) -> ReconciliationPlan:
        return await self._blocked()

    async def abandon_setup(self, root_id: str) -> None:
        await self._blocked()

    async def request_sync_now(self, root_id: str) -> ReconciliationPlan:
        return await self._blocked()

    async def apply_reviewed(
        self,
        root_id: str,
        observation_token: str,
        action_ids: tuple[str, ...],
        selections: tuple[ConflictSelection, ...] = (),
    ) -> ConflictApplyResult:
        return await self._blocked()

    async def compare_conflict(
        self, root_id: str, observation_token: str, binding_id: str
    ) -> ConflictComparison:
        return await self._blocked()

    async def conflict_labels(
        self, root_id: str, observation_token: str
    ) -> tuple[RuntimeConflictLabel, ...]:
        return await self._blocked()

    async def active_conflict_receipts(
        self, root_id: str
    ) -> tuple[RuntimeConflictReceipt, ...]:
        return await self._blocked()

    def dismiss_conflict_receipt(self, root_id: str, operation_id: str) -> None:
        raise RuntimeError("notes_sync_cutover_not_admitted")

    async def undo_resolution(
        self, root_id: str, operation_id: str
    ) -> NotesSyncExecutionResult:
        return await self._blocked()

    async def resolution_history(
        self,
        root_id: str,
        *,
        limit: int = 100,
        offset: int = 0,
        now: int | None = None,
    ) -> tuple[RuntimeConflictHistoryRow, ...]:
        return await self._blocked()

    async def activate_root(
        self, root_id: str, authorization: object
    ) -> NotesSyncControlResult:
        return await self._blocked()

    async def pause_root(self, root_id: str) -> NotesSyncControlResult:
        return await self._blocked()

    async def resume_root(self, root_id: str) -> NotesSyncControlResult:
        return await self._blocked()

    async def retarget_root(self, root_id: str, target: str) -> NotesSyncControlResult:
        return await self._blocked()

    async def disconnect_root(self, root_id: str, keep: bool) -> NotesSyncControlResult:
        return await self._blocked()

    async def resolve_cleanup(self, root_id: str, operation_id: str) -> object:
        return await self._blocked()

    async def write_receipts(
        self, root_id: str, *, limit: int = 20
    ) -> tuple[RuntimeWriteReceipt, ...]:
        return ()


_ACTION_LABELS = {
    "sync_now": "Check changes",
    "review_changes": "Review changes",
    "resume_sync": "Resume",
    "reconnect_folder": "Reconnect folder",
    "open_active_process": "Open active process",
    "review_settings": "Review settings",
    "review_migration": "Review migration",
    "resolve_cleanup": "Resolve recovery",
    "wait": "Wait",
    "none": "No action",
    "apply_reviewed": "Apply reviewed",
    "finish_upgrade": "Finish upgrade",
    "close_other_process_and_restart": "Close other process and restart",
}
#: task-32534 AC#3: what one completed journal row did, in the user's terms.
#: The journal names a direction ("update_file" = Notes -> disk); the row
#: has to say which side ended up carrying the text.
_RECEIPT_EFFECTS = {
    "create_file": "Created file from note",
    "update_file": "Wrote note to file",
    "move_file": "Moved file",
    "create_note": "Created note from file",
    "update_note": "Updated note from file",
}
_ROOT_PAGE_SIZE = 20
#: The phases of a running step: the page names it and offers nothing else.
_BUSY_PHASES = frozenset({"checking", "activating"})
_WORKING_LINE = "Working on the folder…"
# TASK-21112: "not_configured" is the boot-deferred runtime — nothing is set
# up yet, but first-time setup must be offered (review_setup live-starts the
# machinery on demand), so it counts as available alongside "active".
_SETUP_READY_STATUSES = frozenset({"active", "not_configured"})
_LIFECYCLE_EPOCH_MAX = 2**63 - 1
#: TASK-34000.40 N-34: staged choices are kept for at most this many folder
#: observations (least recently staged dropped first) -- memory hygiene only;
#: a review only ever shows the choices of its own observation token.
_KEPT_SELECTION_OBSERVATIONS = 3
#: ``LibraryNotesLastingSyncSnapshot`` refuses a longer status line.
_STATUS_LINE_MAX = 512
_CHOICES_BY_LABEL = {
    "Keep file": NotesSyncConflictChoice.KEEP_FILE,
    "Keep note": NotesSyncConflictChoice.KEEP_NOTE,
    "Keep both": NotesSyncConflictChoice.KEEP_BOTH,
    "Skip for now": NotesSyncConflictChoice.SKIP,
}


def _project_write_receipt(receipt: RuntimeWriteReceipt) -> LastingSyncWriteReceipt:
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


class LibraryNotesSyncController:
    """Own chooser/review tasks while storage and Textual remain late-bound."""

    def __init__(
        self,
        *,
        runtime: LastingSyncRuntimePort,
        import_controller: _ImportOncePort,
        publish_snapshot: Callable[[LibraryNotesLastingSyncSnapshot], None]
        | None = None,
        refresh_notes: Callable[[], object] | None = None,
    ) -> None:
        self._runtime = runtime
        self._import_controller = import_controller
        self._publish_snapshot = publish_snapshot
        # task-32518: the one seam that tells the Notes list to refetch after
        # this controller wrote notes or their managed folder -- the same
        # callback shape as the import controller's refresh_after_settlement,
        # and the screen wires both to the same refresh.
        self._refresh_notes = refresh_notes
        self._review_plan: ReconciliationPlan | None = None
        self._review_labels: dict[str, RuntimeConflictLabel] = {}
        self._review_binding_labels: dict[str, RuntimeBindingLabel] = {}
        self._selections: dict[tuple[str, str], NotesSyncConflictChoice] = {}
        #: TASK-34000.40 N-34: observation token -> the root it was staged
        #: on, least recently staged first. Staged choices outlive leaving the
        #: review; this is what lets one root's apply or control forget only
        #: its own, and bounds what is kept (_KEPT_SELECTION_OBSERVATIONS).
        self._selection_roots: dict[str, str] = {}
        self._apply_in_flight: set[tuple[str, str]] = set()
        self._activate_in_flight: set[tuple[str, str]] = set()
        self._comparison_generation = 0
        self._expanded_binding_id: str | None = None
        self._projection_root_id: str | None = None
        self._receipt_generation = 0
        #: TASK-34000.30 fix round 1 (Minor 2): the open path's Receipts read
        #: and a background re-read can overlap; only the newest one publishes.
        self._write_receipts_generation = 0
        self._history_generation = 0
        self._history_request_page = 1
        self._history_origin: tuple[str, str, str] | None = None
        self._lifecycle_epoch = 0
        self._state = initial_lasting_sync_snapshot(
            lasting_available=runtime.snapshot().status in _SETUP_READY_STATUSES
        )
        self._all_roots: tuple[LastingSyncRootRow, ...] = ()
        # task-32534 AC#1: root_id -> (failure phrase, next action) for the
        # last refused action on that root. The runtime's own projection only
        # knows what the last successful pass saw, so without this a refusal
        # left "✓ Up to date" standing beside the failure.
        self._root_failures: dict[str, tuple[str, str]] = {}
        self.refresh_roots()

    def _notes_changed(self) -> None:
        """Ask the Notes list to refetch after a write reached the database."""

        if self._refresh_notes is not None:
            self._refresh_notes()

    def _current_selections(self) -> tuple[ConflictSelection, ...]:
        plan = self._review_plan
        if plan is None:
            return ()
        return self._selections_for_plan(plan)

    def _selections_for_plan(
        self, plan: ReconciliationPlan
    ) -> tuple[ConflictSelection, ...]:
        return tuple(
            ConflictSelection(binding_id, choice)
            for (token, binding_id), choice in sorted(self._selections.items())
            if token == plan.observation_token
        )

    def _drop_selection_observations(self, tokens: set[str]) -> None:
        for token in tokens:
            self._selection_roots.pop(token, None)
        for key in [key for key in self._selections if key[0] in tokens]:
            del self._selections[key]

    def _forget_root_selections(self, root_id: str) -> None:
        """Drop one root's staged choices: its intent was consumed or voided.

        TASK-34000.40 N-34 (ruling T10-b): an apply, a stale review and a
        root control (pause, resume, retarget, disconnect, recover, activate,
        undo) end what was staged on that root, and only that root. Leaving
        the review does not: the observation token keeps a staged choice to
        the folder state it was made against, and the token's payload names
        the root (``notes_sync_reconciler._observation_token``).
        """
        self._drop_selection_observations(
            {token for token, owner in self._selection_roots.items() if owner == root_id}
        )

    def _staged_choice_line(self) -> str:
        """The status line for the current review's staged choices, or ""."""
        count = len(self._current_selections())
        if count == 0:
            return ""
        if count == 1:
            return "Choice staged. No changes yet."
        return f"{count} choices staged. No changes yet."

    def _review_status_line(self, fallback: str) -> str:
        """The review's status line: why Activate is held, then what is staged.

        TASK-34000.40 fix round 1 (review R0 M-3): the one derivation for a
        check, a staged choice and a refused Activate, so the hold reason is
        never hidden behind the staged line. ``fallback`` is the writer's own
        line when neither applies.
        """
        review = self._state.review
        hold = (
            migration_activation_blocked_line(review.activation_blockers)
            if review.source == "migration" and review.activation_blockers
            else ""
        )
        staged = self._staged_choice_line()
        if hold and staged:
            joined = f"{hold} {staged}"
            # The snapshot bounds its status line; the hold reason wins.
            return joined if len(joined) <= _STATUS_LINE_MAX else hold
        return hold or staged or fallback

    def _project_review(
        self,
        *,
        page: int | None = None,
        stale: bool | None = None,
        activation: bool | None = None,
    ) -> None:
        plan = self._review_plan
        if plan is None:
            return
        current = self._state.review
        self._state = replace(
            self._state,
            review=self._review_projection(
                plan,
                page=current.page if page is None else page,
                stale=current.stale if stale is None else stale,
                activation=current.activation if activation is None else activation,
                source=current.source,
                activated=current.activated,
            ),
        )

    def _review_projection(
        self,
        plan: ReconciliationPlan,
        *,
        page: int = 1,
        stale: bool = False,
        activation: bool = False,
        source: LastingSyncReviewSource | None = None,
        labels: dict[str, RuntimeConflictLabel] | None = None,
        selections: tuple[ConflictSelection, ...] | None = None,
        binding_labels: dict[str, RuntimeBindingLabel] | None = None,
        activated: bool = False,
    ) -> LastingSyncReview:
        projected_labels = self._review_labels if labels is None else labels
        review = build_reconciliation_review(
            plan,
            page=page,
            selections=(
                self._selections_for_plan(plan) if selections is None else selections
            ),
            stale=stale,
            activation=activation,
            labels=(
                self._review_binding_labels
                if binding_labels is None
                else binding_labels
            ),
            source=source,
        )
        return replace(
            review,
            source=source,
            # TASK-34000.30 (N-35, Task 5 review Minor 2): a re-projection
            # keeps an activated review's history reachable.
            activated=activated,
            rows=tuple(
                replace(
                    row,
                    conflict_title=projected_labels[row.item_id].note_title,
                    conflict_relative_path=projected_labels[row.item_id].relative_path,
                )
                if row.conflict_eligible and row.item_id in projected_labels
                else row
                for row in review.rows
            ),
        )

    async def _load_review_facts(
        self, plan: ReconciliationPlan
    ) -> tuple[dict[str, RuntimeConflictLabel], dict[str, RuntimeBindingLabel]]:
        """Return (conflict labels, binding labels) for one reviewed plan.

        task-32535: every row with a binding is named by path and destination,
        not only eligible conflicts. Both projections are fetched under the
        runtime's review authority, so a label for a changed file is refused
        as stale rather than rendered wrong -- but a name is decoration, so a
        refused or unavailable binding-label projection leaves the rows
        unnamed instead of discarding a review the user can still act on.
        """

        conflict_labels = await self._load_conflict_labels(plan)
        try:
            binding_labels = await self._load_binding_labels(plan)
        except Exception as error:
            # Keeping the review usable is right; losing the reason is not.
            # Unnamed rows ARE the defect task-32535 removed, so a recurrence
            # has to be findable. Metadata only: no message, no path.
            logger.debug(
                "lasting sync binding labels unavailable error_type={}",
                type(error).__name__,
            )
            binding_labels = {}
        return conflict_labels, binding_labels

    async def _load_binding_labels(
        self, plan: ReconciliationPlan
    ) -> dict[str, RuntimeBindingLabel]:
        # ponytail: this costs a SECOND full folder walk per projection --
        # `binding_labels` re-observes the root to prove the plan still holds,
        # as `conflict_labels` does, on top of the check's own walk. Acceptable
        # while a root is a local folder the discovery pass caches; if a wide
        # root makes the check feel slow, hand the labels out of the check's
        # own observation instead of re-taking one.
        binding_ids = tuple(
            sorted(
                {
                    item.binding_id
                    for item in (
                        *plan.safe_actions,
                        *plan.attention,
                        *plan.managed_placement_effects,
                    )
                    if item.binding_id is not None
                }
            )
        )
        if not binding_ids:
            return {}
        labels = await self._runtime.binding_labels(plan.root_id, binding_ids)
        from tldw_chatbook.Notes.notes_sync_runtime import RuntimeBindingLabel

        if type(labels) is not tuple or any(
            type(label) is not RuntimeBindingLabel for label in labels
        ):
            raise RuntimeError("invalid binding label projection")
        projected = {label.binding_id: label for label in labels}
        if len(projected) != len(labels) or set(projected) != set(binding_ids):
            raise RuntimeError("incomplete binding label projection")
        return projected

    async def _load_conflict_labels(
        self, plan: ReconciliationPlan
    ) -> dict[str, RuntimeConflictLabel]:
        managed = {effect.binding_id for effect in plan.managed_placement_effects}
        eligible = {
            attention.binding_id
            for attention in plan.attention
            if attention.kind is ReconciliationAttentionKind.CONFLICT
            and attention.binding_id is not None
            and eligible_conflict_reason(
                attention.reason_code,
                managed=attention.binding_id in managed,
            )
        }
        if not eligible:
            return {}
        labels = await self._runtime.conflict_labels(
            plan.root_id, plan.observation_token
        )
        from tldw_chatbook.Notes.notes_sync_runtime import RuntimeConflictLabel

        if type(labels) is not tuple or any(
            type(label) is not RuntimeConflictLabel for label in labels
        ):
            raise RuntimeError("invalid conflict label projection")
        projected = {label.binding_id: label for label in labels}
        if len(projected) != len(labels) or set(projected) != eligible:
            raise RuntimeError("incomplete conflict label projection")
        return projected

    async def _install_review(
        self,
        plan: ReconciliationPlan,
        *,
        expected_root_id: str | None,
        epoch: int,
        source: LastingSyncReviewSource,
        activation: bool = False,
        reset_ephemeral: bool = False,
    ) -> bool | None:
        try:
            if expected_root_id is not None and plan.root_id != expected_root_id:
                raise RuntimeError("review root changed")
            labels, binding_labels = await self._load_review_facts(plan)
        except Exception:
            if not self._lifecycle_is_current(expected_root_id, epoch):
                return None
            if reset_ephemeral:
                # An apply's fresh review: what it applied was consumed.
                self._forget_root_selections(plan.root_id)
                self._clear_comparison()
            self._review_labels.clear()
            self._review_binding_labels.clear()
            self._state = replace(
                self._state,
                review=build_reconciliation_review(
                    plan, stale=True, activation=activation
                ),
                conflict_focus_binding_id=None,
            )
            self._state = replace(
                self._state, review=replace(self._state.review, source=source)
            )
            self._review_plan = None
            return False
        if not self._lifecycle_is_current(expected_root_id, epoch):
            return None
        if expected_root_id is None:
            self._projection_root_id = plan.root_id
        if reset_ephemeral:
            self._forget_root_selections(plan.root_id)
            self._clear_comparison()
        selections = self._selections_for_plan(plan)
        self._review_labels = labels
        self._review_binding_labels = binding_labels
        self._review_plan = plan
        self._state = replace(
            self._state,
            review=self._review_projection(
                plan,
                activation=activation,
                source=source,
                labels=labels,
                selections=selections,
                binding_labels=binding_labels,
            ),
            conflict_focus_binding_id=None,
        )
        return True

    @staticmethod
    def _first_conflict_focus(plan: ReconciliationPlan) -> tuple[str, int] | None:
        """Return the first eligible conflict and the page containing it."""

        managed = {effect.binding_id for effect in plan.managed_placement_effects}
        for index, attention in enumerate(plan.attention):
            binding_id = attention.binding_id
            if (
                attention.kind is ReconciliationAttentionKind.CONFLICT
                and binding_id is not None
                and eligible_conflict_reason(
                    attention.reason_code,
                    managed=binding_id in managed,
                )
            ):
                return binding_id, index // plan.page_size + 1
        return None

    def _clear_comparison(self) -> None:
        self._comparison_generation += 1
        self._expanded_binding_id = None
        if self._state.comparison is not None:
            self._state = replace(self._state, comparison=None)

    def _clear_ephemeral_review(self) -> None:
        # TASK-34000.40 N-34: staged choices are not ephemeral to a review's
        # projection -- opening another root keeps them, and that root's own
        # observation token never matches them.
        self._clear_comparison()
        self._project_review()

    def _invalidate_review_authority(self) -> None:
        # TASK-34000.40 N-34 (AC#6): every leave and re-entry ends here
        # (abandon_setup, return_to_roots, Add from files, a re-check, a
        # remount), and it used to empty ``_selections`` -- re-entering an
        # unchanged folder read "No choice selected.". The choices stay; the
        # token filter in ``_selections_for_plan`` shows them only to a
        # review of the same observation. Nothing is applied without Apply.
        self._review_labels.clear()
        self._review_binding_labels.clear()
        self._clear_comparison()
        if self._review_plan is not None:
            self._project_review(stale=True)
        self._state = replace(
            self._state,
            review=replace(
                self._state.review,
                stale=True,
                next_action="Check again",
                can_apply=False,
                apply_blocker=LastingSyncApplyBlocker.STALE_REVIEW,
            ),
            conflict_focus_binding_id=None,
        )
        self._review_plan = None

    def invalidate_for_remount(self) -> None:
        """Release review-only state when the presenting canvas is replaced."""

        self._advance_lifecycle()
        self._projection_root_id = None
        self._invalidate_review_authority()
        self._invalidate_receipt_history()

    def _advance_lifecycle(self) -> int:
        if self._lifecycle_epoch >= _LIFECYCLE_EPOCH_MAX:
            raise RuntimeError("controller lifecycle epoch exhausted")
        self._history_origin = None
        self._lifecycle_epoch += 1
        return self._lifecycle_epoch

    def _lifecycle_is_current(self, root_id: str | None, epoch: int) -> bool:
        return epoch == self._lifecycle_epoch and root_id == self._projection_root_id

    def _invalidate_receipt_history(self) -> None:
        self._receipt_generation += 1
        self._history_generation += 1
        self._history_request_page = 1
        self._state = replace(
            self._state,
            receipts=(),
            receipts_unavailable=False,
            history=LastingSyncHistory(),
        )

    def _switch_projection_root(self, root_id: str) -> None:
        if root_id == self._projection_root_id:
            return
        self._projection_root_id = root_id
        self._advance_lifecycle()
        self._clear_ephemeral_review()
        self._invalidate_receipt_history()

    def _begin_check_lifecycle(self, root_id: str) -> int:
        if root_id != self._projection_root_id:
            self._switch_projection_root(root_id)
        else:
            self._advance_lifecycle()
        self._invalidate_review_authority()
        return self._lifecycle_epoch

    def _begin_unbound_lifecycle(self) -> int:
        self._advance_lifecycle()
        self._projection_root_id = None
        self._invalidate_review_authority()
        self._invalidate_receipt_history()
        return self._lifecycle_epoch

    def _begin_bound_control_lifecycle(
        self, root_id: str, *, forget_choices: bool = True
    ) -> int:
        if root_id != self._projection_root_id:
            self._switch_projection_root(root_id)
        else:
            self._advance_lifecycle()
            self._invalidate_receipt_history()
        # A root control changes that root: what was staged on it is void.
        # The inert ``stage_root_action`` changes nothing and keeps them
        # (fix round 1, review R0 M-2).
        if forget_choices:
            self._forget_root_selections(root_id)
        self._invalidate_review_authority()
        return self._lifecycle_epoch

    def _begin_bound_mutation_lifecycle(self, root_id: str) -> int:
        if root_id != self._projection_root_id:
            self._switch_projection_root(root_id)
        else:
            self._advance_lifecycle()
        self._forget_root_selections(root_id)
        self._invalidate_review_authority()
        return self._lifecycle_epoch

    def _start_receipt_request(self, root_id: str) -> int:
        self._switch_projection_root(root_id)
        self._receipt_generation += 1
        return self._receipt_generation

    def _receipt_is_current(self, root_id: str, generation: int) -> bool:
        return (
            root_id == self._projection_root_id
            and generation == self._receipt_generation
        )

    def _start_history_request(self, root_id: str, page: int) -> int:
        self._switch_projection_root(root_id)
        self._history_generation += 1
        self._history_request_page = page
        return self._history_generation

    def _history_is_current(self, root_id: str, page: int, generation: int) -> bool:
        return (
            root_id == self._projection_root_id
            and page == self._history_request_page
            and generation == self._history_generation
        )

    def _unavailable_copy(self) -> str:
        runtime = self._runtime.snapshot()
        if runtime.status == "starting":
            return "Preparing folder sync…"
        if runtime.next_action == "close_other_process_and_restart":
            return (
                "Close the other Chatbook process and restart before activating "
                "folder sync"
            )
        if runtime.status == "failed":
            return "Lasting folder sync could not start. Review settings and restart."
        return "Keeping a folder synced isn't ready on this profile yet."

    @property
    def snapshot(self) -> LibraryNotesLastingSyncSnapshot:
        return self._state

    def attach_prepared_runtime(self, runtime: LastingSyncRuntimePort) -> None:
        """Bind the app-owned runtime after initial preparation on a worker."""
        self._runtime = runtime
        self.refresh_roots()

    def _publish(self) -> None:
        if callable(self._publish_snapshot):
            self._publish_snapshot(self._state)

    def refresh_roots(self, *, publish: bool = True) -> None:
        """Refresh path-free root rows from the public runtime projection."""

        runtime = self._runtime.snapshot()
        available = runtime.status in _SETUP_READY_STATUSES
        # task-32604 fix round 2 (re-review, promoted Minor 8): when the
        # runtime itself is not active nothing is watching ANY of its roots,
        # so an editor save lands in Notes only and no hint carries it to
        # disk (``note_changed`` returns () at notes_sync_runtime.py:3024,
        # and ``_watcher_finished`` sets status "failed" at :1925-1931).
        # Per-root statuses are the last ones PUBLISHED, so a root that was
        # clean when watching stopped goes on rendering "✓ Up to date" over a
        # file that is now stale -- this P0's own lie, one level up. The fact
        # is already in the snapshot this method reads; read it.
        #
        # Fix round 3 (re-review 2): pass the STATUS, not a boolean. A
        # startup publishes each root's ``up_to_date`` inside ``_start_once``'s
        # loop and only sets the runtime to "active" after it
        # (notes_sync_runtime.py:1984 vs :1989), so a boolean made a
        # just-reconciled root read "⚠ Sync stopped" mid-startup. A wrong
        # ALARMING label is the same defect as a wrong reassuring one.
        self._all_roots = tuple(
            self._project_root(root, runtime_status=runtime.status)
            for root in runtime.roots
        )
        page_count = max(
            1, (len(self._all_roots) + _ROOT_PAGE_SIZE - 1) // _ROOT_PAGE_SIZE
        )
        page = min(self._state.root_page, page_count)
        start = (page - 1) * _ROOT_PAGE_SIZE
        self._state = replace(
            self._state,
            lasting_available=available,
            import_review_required=runtime.import_review_required,
            roots=self._all_roots[start : start + _ROOT_PAGE_SIZE],
            root_page=page,
            root_page_count=page_count,
        )
        if publish:
            self._publish()

    def _project_root(
        self,
        root: NotesSyncRootRuntimeSnapshot,
        *,
        runtime_status: str = "active",
    ) -> LastingSyncRootRow:
        """Project one runtime root, with its last refusal laid over the top."""
        from . import library_notes_sync_attention

        return library_notes_sync_attention._project_root(
            self,
            root,
            runtime_status=runtime_status,
        )

    def _record_root_failure(
        self,
        root_id: str,
        error: BaseException,
        *,
        verb: str,
        recheck_label: str = "Check changes",
    ) -> str:
        """Name one refused root action on its row, and return the status line.

        task-32534 AC#1/#2: the four bare ``except Exception`` branches on
        this controller used to set a generic line, leave the row at its last
        projection and log nothing. ``check_failure_row`` is the one site
        that logs the refusal (metadata only) and names it.

        ``recheck_label`` names the re-check control on the screen the line
        renders on (TASK-34000.30 N-35, AC#5): the row's own **Check changes**
        on the roots list, the stale review's **Check again** after Apply.
        """

        failure, next_action = check_failure_row(error, root_id=root_id, verb=verb)
        self._root_failures[root_id] = (failure, next_action)
        self.refresh_roots(publish=False)
        label = (
            recheck_label
            if next_action == "sync_now"
            else _ACTION_LABELS.get(next_action, recheck_label)
        )
        return f"{failure}. Next: {label}."

    def _clear_root_failure(self, root_id: str) -> bool:
        """Drop a root's refusal overlay once an action on it succeeds."""

        if self._root_failures.pop(root_id, None) is None:
            return False
        self.refresh_roots(publish=False)
        return True

    def _settled(self, root_id: str, epoch: int) -> bool:
        """An action on a root ran: drop its last refusal, page or no page.

        TASK-34000.72: the reader may have left while it ran. The row would
        keep saying "Check failed" over a folder that is fine.

        Returns:
            Whether the page the action was started from is still current.
        """

        cleared = self._clear_root_failure(root_id)
        current = self._lifecycle_is_current(root_id, epoch)
        if cleared and not current:
            self._publish()
        return current

    def _say(self, status_line: str) -> None:
        """Publish what the page is doing; it stays live meanwhile."""

        self._state = replace(self._state, status_line=status_line)
        self._publish()

    def _restate_root(self, root_id: str) -> None:
        """Replace a cleared refusal's status line with the row's own truth.

        Fix round 1: pause/resume set no line of their own, so a Resume that
        cleared "Check failed — folder is paused. Next: Resume." left that
        sentence standing beside a row reading "✓ Up to date" -- the AC#1
        contradiction, inverted. No new copy: the line restates the row.
        """

        # Fix round 2 (re-review): ``_state.roots`` is ONE PAGE, so a root on
        # any other page missed here and this returned silently -- leaving
        # whatever line was showing, which for the new sync_now else-branch
        # is a permanent "Checking changes…". Both callers are fixed by
        # reading ``_all_roots``; pause/resume (task-32534) had the same miss.
        row = next((r for r in self._all_roots if r.root_id == root_id), None)
        if row is None:
            return
        self._state = replace(
            self._state,
            status_line=f"{row.status_label} · Next: {row.next_action_label}.",
        )

    async def refresh_receipts(self) -> None:
        """Project the newest completed writes across every sync folder.

        task-32534 AC#3: lasting sync writes to disk and into notes on its
        own schedule; before this the only trace was the file itself.
        TASK-34000.30 (N-19): every root, not the visible page, and a root
        whose history cannot be read is counted -- never shown as "no
        writes" (``write_receipts_unreadable``).
        """

        self._write_receipts_generation += 1
        generation = self._write_receipts_generation
        collected: list[tuple[int, LastingSyncWriteReceipt]] = []
        unreadable = 0
        for row in self._all_roots:
            try:
                receipts = await self._runtime.write_receipts(row.root_id)
                # Fix round 1 (Critical 1): projecting is part of reading. A
                # receipt that cannot be shown used to raise past this guard,
                # leaving the list on "Reading sync history…" (or exiting the
                # app from a worker); now its folder counts as unreadable.
                projected = [
                    (receipt.completed_at, _project_write_receipt(receipt))
                    for receipt in receipts
                ]
            except Exception as error:  # noqa: BLE001 - bounded, metadata only
                # Fix round 1: one root that cannot answer used to abort the
                # loop and blank every other root's receipts.
                unreadable += 1
                logger.warning(
                    "notes sync receipts unavailable for one root; error_type={}",
                    type(error).__name__,
                )
                continue
            collected.extend(projected)
        if generation != self._write_receipts_generation:
            # A newer read started while this one ran; its answer is the one
            # to show (fix round 1, Minor 2).
            return
        collected.sort(key=lambda entry: entry[0], reverse=True)
        self._state = replace(
            self._state,
            write_receipts=tuple(receipt for _, receipt in collected[:20]),
            write_receipts_unreadable=unreadable,
            write_receipts_read=True,
        )
        self._publish()

    def set_root_page(self, page: int) -> None:
        """Show one bounded path-free page of roots."""

        if type(page) is not int:
            raise TypeError("page must be an integer")
        bounded = min(max(1, page), self._state.root_page_count)
        start = (bounded - 1) * _ROOT_PAGE_SIZE
        self._state = replace(
            self._state,
            # TASK-34000.72: turning the page does not end a running step.
            phase=self._state.phase if self._state.phase in _BUSY_PHASES else "roots",
            roots=self._all_roots[start : start + _ROOT_PAGE_SIZE],
            root_page=bounded,
        )
        self._publish()

    def return_to_roots(self) -> None:
        """Leave a persisted-root review and restore the bounded root list.

        TASK-34000.30 fix round 1 (Minor 3): every arrival at the list reads
        Receipts again (both callers start that read), so until it answers
        nothing from the last read says "No writes yet" or "Couldn't read";
        the rows that were read stay.

        TASK-34000.72: a running check or activation stays the page's step.
        Dropping it here let the next ‹ Notes release a folder being activated.
        """

        if self._state.phase in _BUSY_PHASES:
            return
        self._begin_unbound_lifecycle()
        self.refresh_roots(publish=False)
        self._state = replace(
            self._state,
            phase="roots",
            status_line="Sync folders refreshed.",
            write_receipts_read=False,
            write_receipts_unreadable=0,
        )
        self._publish()

    def begin_add_from_files(self) -> bool:
        """Start Add from files on the chooser; keep a step that is still running.

        TASK-34000.17 (review finding N-17): the phase was ``choose`` exactly
        once, at construction. Nothing returned to it -- ``abandon_setup``
        releases the provisional root and ``return_to_roots`` lands on the
        root list -- so after an activation, a check that found nothing, a
        failed Recovery or a configure form left with ‹ Notes, the next Add
        from files reopened on that leftover page for the rest of the session.
        This is the one entry that means "start Add from files".

        Returns:
            True when the chooser was installed and published. False while a
            check or activation is running (AC#2): that step is kept and its
            own progress is what the canvas paints; nothing is published.
        """

        if self._state.phase in _BUSY_PHASES:
            return False
        # The same epoch advance ``abandon_setup`` and ``return_to_roots``
        # make, so a late result from the abandoned walk cannot land on the
        # fresh chooser. It also drops the Receipts rows and the Resolution
        # history page (``_invalidate_receipt_history``), as every other exit
        # does -- both are re-read when Manage sync folders opens.
        self._begin_unbound_lifecycle()
        self._review_plan = None
        # The chooser snapshot, keeping the durable things Manage sync folders
        # shows: the root rows, their paging and the write receipts. The
        # snapshot's own validation rules out a typo'd phase. Availability is
        # re-read from the runtime, as ``choose_relationship`` and
        # ``refresh_roots`` read it, so a runtime that became ready since the
        # last chooser is offered rather than remembered as inert.
        self._state = replace(
            initial_lasting_sync_snapshot(
                lasting_available=(
                    self._runtime.snapshot().status in _SETUP_READY_STATUSES
                )
            ),
            roots=self._state.roots,
            root_page=self._state.root_page,
            root_page_count=self._state.root_page_count,
            write_receipts=self._state.write_receipts,
            write_receipts_unreadable=self._state.write_receipts_unreadable,
            write_receipts_read=self._state.write_receipts_read,
        )
        self._publish()
        return True

    def choose_relationship(self, relationship: str) -> str:
        """Choose one-time import or the gated lasting setup before any picker."""

        if relationship == "import_once":
            self._import_controller.begin_selection()
            return "import"
        if relationship != "keep_synced":
            raise ValueError("unknown relationship")
        available = self._runtime.snapshot().status in _SETUP_READY_STATUSES
        if available != self._state.lasting_available:
            self._state = replace(self._state, lasting_available=available)
        if not self._state.lasting_available:
            self._state = replace(
                self._state,
                status_line=self._unavailable_copy(),
            )
            self._publish()
            return "choose"
        self._begin_unbound_lifecycle()
        self._state = replace(
            self._state,
            phase="configure",
            status_line="Configure a local lasting sync folder.",
        )
        self._publish()
        return "configure"

    def set_setup(self, field: str, value: str) -> None:
        self._state = set_setup_value(self._state, field, value)
        if field == "folder":
            # task-32535: the toggle is only offered for a real vault, so
            # detection re-runs on every folder change -- the user may pick a
            # vault, change their mind, and pick a plain folder.
            self._state = set_setup_value(
                self._state,
                "obsidian_vault",
                "on" if _carries_obsidian_marker(self._state.setup.folder) else "off",
            )
        self._publish()

    async def check_root(self, root_id: str) -> None:
        await self._check_root(root_id, source="root", activation=False)

    @staticmethod
    def _failed_persisted_review(
        root_id: str,
        *,
        source: LastingSyncReviewSource,
        activation: bool,
        epoch: int,
    ) -> LastingSyncReview:
        """Return unique, inert provenance for retrying one failed check."""

        return LastingSyncReview(
            root_id=root_id,
            observation_token=f"{epoch:064x}",
            stale=True,
            next_action="Check again",
            activation=activation,
            apply_blocker=LastingSyncApplyBlocker.STALE_REVIEW,
            source=source,
        )

    async def _check_root(
        self,
        root_id: str,
        *,
        source: LastingSyncReviewSource,
        activation: bool,
    ) -> None:
        epoch = self._begin_check_lifecycle(root_id)
        self._state = replace(
            self._state, phase="checking", status_line="Checking changes…"
        )
        self._publish()
        try:
            plan = await self._runtime.check_root(root_id)
        except Exception as error:
            if not self._lifecycle_is_current(root_id, epoch):
                return
            self._state = replace(
                self._state,
                phase="review",
                review=self._failed_persisted_review(
                    root_id,
                    source=source,
                    activation=activation,
                    epoch=epoch,
                ),
                status_line=check_failure_line(error, root_id=root_id),
            )
            self._publish()
            return
        if not self._lifecycle_is_current(root_id, epoch):
            return
        if type(plan) is not ReconciliationPlan or plan.root_id != root_id:
            self._state = replace(
                self._state,
                phase="review",
                review=self._failed_persisted_review(
                    root_id,
                    source=source,
                    activation=activation,
                    epoch=epoch,
                ),
                status_line="Check returned an invalid review. Check again.",
            )
            self._publish()
            return
        installed = await self._install_review(
            plan,
            expected_root_id=root_id,
            epoch=epoch,
            source=source,
            activation=activation,
        )
        if installed is None:
            return
        self._state = replace(
            self._state,
            phase="review",
            # TASK-34000.16 fix round 1 (I-2): a migrated candidate the walk
            # could not read holds Activate, and the line says which and why;
            # TASK-34000.40: kept choices are named after it.
            status_line=(
                self._review_status_line(
                    "Review migration before activating this folder."
                    if source == "migration"
                    else "Review the mutation-free check before applying changes."
                )
                if installed
                else "Conflict details are unavailable. Check again before applying."
            ),
        )
        self._publish()

    async def check_setup(self) -> None:
        """Run the same mutation-free check and label it as activation review."""
        setup = self._state.setup
        direction = NotesSyncDirection(setup.direction)
        epoch = self._begin_unbound_lifecycle()
        self._state = replace(
            self._state, phase="checking", status_line="Checking folder…"
        )
        self._publish()
        try:
            from tldw_chatbook.Notes.notes_sync_runtime import NotesSyncRootSetup

            plan = await self._runtime.review_setup(
                NotesSyncRootSetup(
                    display_name=setup.display_name,
                    canonical_path=setup.folder,
                    note_scope_id=setup.note_scope_id,
                    direction=direction,
                    obsidian_mode=setup.obsidian_vault and setup.obsidian_mode,
                )
            )
        except Exception as error:
            if not self._lifecycle_is_current(None, epoch):
                return
            self._state = replace(
                self._state,
                phase="configure",
                status_line=check_failure_line(error),
            )
            self._publish()
            return
        if not self._lifecycle_is_current(None, epoch):
            await self._release_unseen_setup(plan)
            return
        if type(plan) is not ReconciliationPlan:
            self._state = replace(
                self._state,
                phase="configure",
                status_line="Check returned an invalid review. Review setup and try again.",
            )
            self._publish()
            return
        installed = await self._install_review(
            plan,
            expected_root_id=None,
            epoch=epoch,
            source="setup",
            activation=True,
        )
        if installed is None:
            await self._release_unseen_setup(plan)
            return
        self._state = replace(
            self._state,
            phase="review",
            status_line=(
                self._review_status_line(
                    "Review setup effects before activating this sync folder."
                )
                if installed
                else "Conflict details are unavailable. Check the folder again."
            ),
        )
        self._publish()

    async def _release_unseen_setup(self, plan: object) -> None:
        """Let go of a setup review whose reader left while it was checked.

        TASK-34000.72: no page holds it, so no exit would release its folder.
        """

        if type(plan) is ReconciliationPlan:
            with contextlib.suppress(Exception):
                await self._runtime.abandon_setup(plan.root_id)

    async def check_migration(self, root_id: str) -> None:
        """Build a current activation review for one paused migrated root."""

        await self._check_root(root_id, source="migration", activation=True)

    async def recheck_review(
        self,
        root_id: str,
        observation_token: str,
        source: LastingSyncReviewSource,
    ) -> bool:
        """Recheck only the exact stale review that rendered the request."""

        review = self._state.review
        if (
            self._state.phase != "review"
            or not review.stale
            or review.root_id != root_id
            or review.observation_token != observation_token
            or review.source is None
            or review.source != source
            or root_id != self._projection_root_id
        ):
            return False
        if source == "setup":
            await self.check_setup()
        elif source == "migration":
            await self.check_migration(root_id)
        else:
            await self.check_root(root_id)
        return True

    async def abandon_setup(self) -> None:
        """Release an unpersisted setup review when the user leaves it."""

        root_id = self._state.review.root_id
        activation = self._state.review.activation
        provisional = self._state.review.source == "setup"
        self._begin_unbound_lifecycle()
        self._review_plan = None
        if provisional and activation and root_id:
            try:
                await self._runtime.abandon_setup(root_id)
            except Exception:
                pass

    def set_review_page(self, page: int) -> None:
        """Page the controller-private reviewed plan without copying its IDs."""

        if self._review_plan is None:
            raise RuntimeError("a current review is required")
        self._clear_comparison()
        self._project_review(page=page)
        if self._state.review.stale:
            self._state = replace(
                self._state,
                review=replace(self._state.review, next_action="Check again"),
            )
        self._state = replace(self._state, phase="review")
        self._publish()

    def page_review(
        self,
        root_id: str,
        observation_token: str,
        from_page: int,
        page: int,
    ) -> bool:
        """Page only the exact review provenance that rendered the request."""

        review = self._state.review
        if (
            self._state.phase != "review"
            or self._review_plan is None
            or root_id != self._projection_root_id
            or review.root_id != root_id
            or review.observation_token != observation_token
            or review.page != from_page
            or page not in {from_page - 1, from_page + 1}
            or page < 1
            or page > review.page_count
        ):
            return False
        self.set_review_page(page)
        return True

    def _show_failed_apply(
        self, root_id: str, epoch: int, error: Exception
    ) -> None:
        """Void the review an Apply failed on, and name why on line and row."""

        if not self._lifecycle_is_current(root_id, epoch):
            return
        # Apply ran and its outcome is unknown: Check again starts over.
        self._forget_root_selections(root_id)
        self._clear_comparison()
        self._project_review(stale=True)
        # TASK-34000.30 (N-35, AC#5): the stale review's control is Check
        # again; Check changes lives on the roots list and setup form.
        status_line = self._record_root_failure(
            root_id, error, verb="Apply", recheck_label="Check again"
        )
        self._state = replace(
            self._state,
            phase="review",
            review=replace(self._state.review, next_action="Check again"),
            status_line=status_line,
        )
        self._publish()

    async def apply_reviewed(self, root_id: str, observation_token: str) -> None:
        provenance = (root_id, observation_token)
        if provenance in self._apply_in_flight:
            self._state = replace(
                self._state,
                status_line="Apply is already running for this review.",
            )
            self._publish()
            return
        self._apply_in_flight.add(provenance)
        try:
            await self._apply_reviewed_claimed(root_id, observation_token)
        finally:
            self._apply_in_flight.discard(provenance)

    async def _apply_reviewed_claimed(
        self, root_id: str, observation_token: str
    ) -> None:
        review = self._state.review
        plan = self._review_plan
        epoch = self._lifecycle_epoch
        if (
            self._state.phase != "review"
            or plan is None
            or not root_id
            or not observation_token
            or review.root_id != root_id
            or review.observation_token != observation_token
            or review.source is None
            or root_id != self._projection_root_id
            or plan.root_id != root_id
            or plan.observation_token != observation_token
        ):
            self._state = replace(
                self._state,
                status_line="The review is invalid. Check again before applying.",
            )
            self._publish()
            return
        if not review.can_apply:
            self._state = replace(
                self._state,
                status_line="The current review cannot be applied. Check its blockers.",
            )
            self._publish()
            return
        action_ids = tuple(
            action.action_id
            for action in plan.safe_actions
            if action.kind in NOTES_SYNC_MANUAL_APPLY_ACTION_KINDS
            or action.kind is NotesSyncActionKind.NO_CHANGE
        )
        selections = self._current_selections()
        self._say("Applying the reviewed changes…")
        try:
            result = await self._runtime.apply_reviewed(
                root_id,
                observation_token,
                action_ids,
                selections,
            )
        except ValueError as error:
            if str(error) != "stale_review":
                if getattr(error, "reason_code", ""):
                    # TASK-66197: the folder walk's refusal is a ``ValueError`` too.
                    self._show_failed_apply(root_id, epoch, error)
                    return
                if not self._lifecycle_is_current(root_id, epoch):
                    return
                self._say("Apply returned an invalid review. Check again.")
                return
            if not self._lifecycle_is_current(root_id, epoch):
                return
            # The folder moved on since the review: its choices are void.
            self._forget_root_selections(root_id)
            self._clear_comparison()
            self._project_review(stale=True)
            self._state = replace(
                self._state,
                phase="review",
                review=replace(self._state.review, next_action="Check again"),
                status_line="The review is stale. Check again before applying.",
            )
            self._publish()
            return
        except Exception as error:
            self._show_failed_apply(root_id, epoch, error)
            return
        if type(result) is not ConflictApplyResult:
            if not self._lifecycle_is_current(root_id, epoch):
                return
            self._say("Apply returned an invalid result. Check again.")
            return
        # task-32518: the write is durable by now, so the Notes list refreshes
        # before any lifecycle return -- Back during the apply would otherwise
        # skip it and re-create the stale list.
        if result.safe_completed + result.conflicts_resolved > 0:
            self._notes_changed()
        # Fix round 1: an apply that ran supersedes the last refusal too.
        if not self._settled(root_id, epoch):
            return
        receipt_generation = self._start_receipt_request(root_id)
        receipts_unavailable = False
        try:
            receipts = await self._read_receipts(root_id)
        except Exception:
            receipts = self._state.receipts
            receipts_unavailable = True
        if not self._lifecycle_is_current(root_id, epoch):
            return
        if not self._receipt_is_current(root_id, receipt_generation):
            receipts = self._state.receipts
            receipts_unavailable = self._state.receipts_unavailable
        applied = result.safe_completed + result.conflicts_resolved
        receipt_suffix = " · receipts unavailable" if receipts_unavailable else ""
        if result.partial or result.needs_recovery or result.fresh_plan is None:
            self._forget_root_selections(root_id)
            self._clear_comparison()
            self.refresh_roots(publish=False)
            self._state = replace(
                self._state,
                phase="roots",
                receipts=receipts,
                receipts_unavailable=receipts_unavailable,
                status_line=(
                    f"{applied} applied · recovery needs attention{receipt_suffix}."
                ),
                receipt_line="",
            )
            self._publish()
            return

        installed = await self._install_review(
            result.fresh_plan,
            expected_root_id=root_id,
            epoch=epoch,
            source=review.source,
            reset_ephemeral=True,
        )
        if installed is None:
            return
        if not installed:
            self._state = replace(
                self._state,
                phase="review",
                receipts=receipts,
                receipts_unavailable=receipts_unavailable,
                status_line="Applied changes, but fresh conflict details are unavailable. Check again.",
                receipt_line="",
            )
            self._publish()
            return
        self._state = replace(
            self._state,
            receipts=receipts,
            receipts_unavailable=receipts_unavailable,
        )
        if result.attention_remains:
            count = result.unresolved_conflicts
            noun = "conflict remains" if count == 1 else "conflicts remain"
            focus_request = (
                self._first_conflict_focus(result.fresh_plan)
                if applied > 0 and count > 0
                else None
            )
            if focus_request is not None:
                self._project_review(page=focus_request[1])
            self._state = replace(
                self._state,
                phase="review",
                status_line=f"{applied} applied · {count} {noun}{receipt_suffix}.",
                receipt_line="",
                conflict_focus_binding_id=(
                    focus_request[0] if focus_request is not None else None
                ),
            )
        else:
            self._state = replace(
                self._state,
                phase="receipt",
                status_line=(
                    f"{applied} applied · no conflicts remain{receipt_suffix}."
                ),
                receipt_line=f"{applied} applied · listed under Receipts",
            )
        self.refresh_roots()

    async def sync_now(self, root_id: str) -> None:
        """Run the runtime's existing mutation-free manual reconciliation."""

        epoch = self._begin_check_lifecycle(root_id)
        self._state = replace(
            self._state, phase="checking", status_line="Checking changes…"
        )
        self._publish()
        try:
            plan = await self._runtime.request_sync_now(root_id)
        except Exception as error:
            if not self._lifecycle_is_current(root_id, epoch):
                return
            status_line = self._record_root_failure(root_id, error, verb="Check")
            self._state = replace(
                self._state, phase="roots", status_line=status_line
            )
            self._publish()
            return
        if not self._settled(root_id, epoch):
            return
        if type(plan) is not ReconciliationPlan or plan.root_id != root_id:
            self._state = replace(
                self._state,
                phase="roots",
                status_line="Manual check returned an invalid review. Check again.",
            )
            self._publish()
            return
        installed = await self._install_review(
            plan, expected_root_id=root_id, epoch=epoch, source="root"
        )
        if installed is None:
            return
        # task-32604: the runtime republished this root's status while the
        # check ran (``changes_available``/``review_changes`` once the plan
        # holds actions). Re-project it here or the row keeps whatever it
        # said BEFORE the check -- "✓ Up to date" over a pending
        # ``update_file``, with no Review offered, because the roots canvas
        # gates Review on ``next_action == "review_changes"``. The runtime
        # stays the single publisher of row state; this only re-reads it.
        self.refresh_roots(publish=False)
        # Fix round 1 (review Minor 3): ``_state.roots`` is ONE PAGE, so a root
        # on any other page missed here and fell back to "review_changes" --
        # navigating into a review and printing "0 changes to review".
        # ``_all_roots`` is every root and ``refresh_roots`` just rebuilt it.
        row = next((r for r in self._all_roots if r.root_id == root_id), None)
        next_action = row.next_action if row is not None else "review_changes"
        if not installed:
            # Fix round 1 (review Minor 4): an un-labelled review is not one
            # the new handler should land anyone on -- it cannot be applied
            # and its own line says to check again. Stay on the roots list,
            # as this branch did before the review gained a door.
            self._state = replace(
                self._state,
                phase="roots",
                status_line="Conflict details are unavailable. Check again.",
            )
        elif next_action == "review_changes":
            # Fix round 1 (review Minor 5): count every group the runtime
            # treats as reviewable. ``_blocked_plan_status`` publishes
            # review_changes for deletion groups or managed placements alone,
            # so counting only apply-kind actions printed "0 changes to
            # review." beside "⚠ Needs attention".
            pending = (
                len(
                    [
                        action
                        for action in plan.safe_actions
                        if action.kind in NOTES_SYNC_MANUAL_APPLY_ACTION_KINDS
                    ]
                )
                + len(plan.attention)
                + len(plan.deletion_groups)
                + len(plan.managed_placement_effects)
            )
            noun = "change" if pending == 1 else "changes"
            self._state = replace(
                self._state,
                phase="review",
                status_line=self._review_status_line(
                    f"Manual check finished. {pending} {noun} to review."
                ),
            )
        elif next_action == "sync_now":
            self._state = replace(
                self._state, phase="roots", status_line="Nothing to review."
            )
        else:
            # Offline, unsupported, paused: the row already names the state
            # and the action, and there is no review behind either.
            self._state = replace(self._state, phase="roots")
            self._restate_root(root_id)
        self._publish()

    async def resolve_cleanup(self, root_id: str, operation_id: str) -> None:
        """Forward one operation-specific recovery already exposed by the runtime."""

        epoch = self._begin_bound_control_lifecycle(root_id)
        self._say(_WORKING_LINE)
        try:
            await self._runtime.resolve_cleanup(root_id, operation_id)
        except Exception as error:
            if not self._lifecycle_is_current(root_id, epoch):
                return
            status_line = self._record_root_failure(root_id, error, verb="Recovery")
            self._state = replace(
                self._state, phase="roots", status_line=status_line
            )
            self._publish()
            return
        if not self._settled(root_id, epoch):
            return
        # TASK-34000.2: Recovery settles the entry and re-checks the folder; the
        # line reads the status that check published, never a healthy outcome it
        # cannot vouch for.
        self._state = replace(
            self._state,
            phase="roots",
            status_line=recovery_finished_line(self._runtime, root_id),
        )
        self.refresh_roots()

    def stage_attention_choice(
        self,
        root_id: str,
        observation_token: str,
        item_id: str,
        choice: str,
    ) -> None:
        """Stage one eligible conflict choice without calling the runtime."""

        review = self._state.review
        plan = self._review_plan
        row = next(
            (
                row
                for row in self._state.review.rows
                if row.item_id == item_id
                and row.conflict_eligible
                and choice in row.choices
            ),
            None,
        )
        typed_choice = _CHOICES_BY_LABEL.get(choice)
        if (
            self._state.phase != "review"
            or review.stale
            or plan is None
            or review.root_id != root_id
            or review.observation_token != observation_token
            or review.root_id != self._projection_root_id
            or plan.root_id != review.root_id
            or plan.observation_token != review.observation_token
            or row is None
            or typed_choice is None
        ):
            self._state = replace(
                self._state,
                status_line="Choice unavailable. Check the current review again.",
            )
            self._publish()
            return
        token = review.observation_token
        self._selections[(token, item_id)] = typed_choice
        # Most recently staged last; past the bound, the oldest observation's
        # choices go (never this review's own).
        self._selection_roots.pop(token, None)
        self._selection_roots[token] = review.root_id
        if len(self._selection_roots) > _KEPT_SELECTION_OBSERVATIONS:
            self._drop_selection_observations(
                set(list(self._selection_roots)[:-_KEPT_SELECTION_OBSERVATIONS])
            )
        self._project_review()
        self._state = replace(
            self._state,
            status_line=self._review_status_line(""),
        )
        self._publish()

    async def show_conflict_comparison(
        self,
        root_id: str,
        observation_token: str,
        binding_id: str,
    ) -> None:
        """Load one bounded comparison and publish only for current provenance."""

        review = self._state.review
        plan = self._review_plan
        if (
            self._state.phase != "review"
            or review.stale
            or plan is None
            or review.root_id != root_id
            or review.observation_token != observation_token
            or review.root_id != self._projection_root_id
            or plan.root_id != review.root_id
            or plan.observation_token != review.observation_token
            or not any(
                row.item_id == binding_id and row.conflict_eligible
                for row in review.rows
            )
        ):
            self._state = replace(
                self._state,
                status_line="Comparison unavailable. Check the current review again.",
            )
            self._publish()
            return
        self._clear_comparison()
        self._expanded_binding_id = binding_id
        generation = self._comparison_generation
        epoch = self._lifecycle_epoch
        token = observation_token
        try:
            comparison = await self._runtime.compare_conflict(
                root_id,
                token,
                binding_id,
            )
        except ValueError as error:
            if not self._comparison_is_current(
                epoch, generation, root_id, token, binding_id
            ):
                return
            if str(error) != "stale_review":
                self._clear_comparison()
                self._state = replace(
                    self._state,
                    status_line="Comparison unavailable. Check again, then try once more.",
                )
                self._publish()
                return
            self._forget_root_selections(root_id)
            self._clear_comparison()
            self._project_review(stale=True)
            self._state = replace(
                self._state,
                phase="review",
                review=replace(self._state.review, next_action="Check again"),
                status_line="The review is stale. Check again before applying.",
            )
            self._publish()
            return
        except Exception:
            if not self._comparison_is_current(
                epoch, generation, root_id, token, binding_id
            ):
                return
            self._clear_comparison()
            self._state = replace(
                self._state,
                status_line="Comparison unavailable. Check again, then try once more.",
            )
            self._publish()
            return
        if not self._comparison_is_current(
            epoch, generation, root_id, token, binding_id
        ):
            return
        if (
            type(comparison) is not ConflictComparison
            or comparison.binding_id != binding_id
        ):
            self._clear_comparison()
            self._state = replace(
                self._state,
                status_line="Comparison unavailable. Check again, then try once more.",
            )
            self._publish()
            return
        self._state = replace(self._state, comparison=comparison)
        self._publish()

    def _comparison_is_current(
        self,
        epoch: int,
        generation: int,
        root_id: str,
        token: str,
        binding_id: str,
    ) -> bool:
        return (
            epoch == self._lifecycle_epoch
            and root_id == self._projection_root_id
            and generation == self._comparison_generation
            and self._expanded_binding_id == binding_id
            and self._state.phase == "review"
            and self._state.review.root_id == root_id
            and self._state.review.observation_token == token
        )

    def return_to_conflict_choices(
        self,
        root_id: str,
        observation_token: str,
        binding_id: str,
    ) -> None:
        """Collapse the retained comparison without changing staged choices."""

        review = self._state.review
        comparison = self._state.comparison
        if (
            self._state.phase != "review"
            or review.root_id != root_id
            or review.observation_token != observation_token
            or root_id != self._projection_root_id
            or comparison is None
            or comparison.binding_id != binding_id
        ):
            self._state = replace(
                self._state,
                status_line="Comparison return unavailable for this review.",
            )
            self._publish()
            return
        self._clear_comparison()
        self._publish()

    async def _read_receipts(self, root_id: str) -> tuple[LastingSyncReceiptRow, ...]:
        rows = await self._runtime.active_conflict_receipts(root_id)
        from tldw_chatbook.Notes.notes_sync_runtime import RuntimeConflictReceipt

        if type(rows) is not tuple or any(
            type(row) is not RuntimeConflictReceipt for row in rows
        ):
            raise RuntimeError("invalid conflict receipt projection")
        return tuple(
            LastingSyncReceiptRow(
                row.operation_id,
                row.item_label,
                row.choice,
                row.state,
                row.undo_available,
                row.undo_reason,
            )
            for row in rows
        )

    def _remove_local_receipt(
        self, operation_id: str
    ) -> tuple[LastingSyncReceiptRow, ...]:
        return tuple(
            row for row in self._state.receipts if row.operation_id != operation_id
        )

    def _disable_local_history_action(
        self,
        operation_id: str,
        *,
        undone: bool,
        history: LastingSyncHistory | None = None,
    ) -> LastingSyncHistory:
        history = self._state.history if history is None else history
        rows = tuple(
            replace(
                row,
                state="undone" if undone else row.state,
                undo_available=False,
                undo_reason="Undone" if undone else "Unavailable",
            )
            if row.operation_id == operation_id
            else row
            for row in history.rows
        )
        return replace(history, rows=rows)

    async def refresh_conflict_receipts(self, root_id: str) -> None:
        """Refresh current-runtime receipts from fresh bounded projections."""

        generation = self._start_receipt_request(root_id)
        epoch = self._lifecycle_epoch
        try:
            receipts = await self._read_receipts(root_id)
        except Exception:
            if not self._lifecycle_is_current(
                root_id, epoch
            ) or not self._receipt_is_current(root_id, generation):
                return
            self._state = replace(
                self._state,
                receipts_unavailable=True,
                status_line="Resolution receipts are unavailable. Review history instead.",
            )
            self._publish()
            return
        if not self._lifecycle_is_current(
            root_id, epoch
        ) or not self._receipt_is_current(root_id, generation):
            return
        self._state = replace(
            self._state, receipts=receipts, receipts_unavailable=False
        )
        self._publish()

    def _has_review_provenance(self, root_id: str, observation_token: str) -> bool:
        review = self._state.review
        return (
            root_id == self._projection_root_id
            and review.root_id == root_id
            and review.observation_token == observation_token
            and bool(root_id)
            and bool(observation_token)
        )

    async def dismiss_conflict_receipt(
        self, root_id: str, observation_token: str, operation_id: str
    ) -> None:
        """Dismiss one process-local receipt and refresh its bounded projection."""

        if (
            self._state.phase not in {"review", "receipt"}
            or not self._has_review_provenance(root_id, observation_token)
            or operation_id not in {row.operation_id for row in self._state.receipts}
        ):
            return
        epoch = self._lifecycle_epoch
        try:
            self._runtime.dismiss_conflict_receipt(root_id, operation_id)
        except Exception:
            if not self._lifecycle_is_current(root_id, epoch):
                return
            self._state = replace(
                self._state,
                status_line="Receipt dismissal is unavailable. Try again.",
            )
            self._publish()
            return
        if not self._lifecycle_is_current(root_id, epoch):
            return
        local_receipts = self._remove_local_receipt(operation_id)
        generation = self._start_receipt_request(root_id)
        unavailable = False
        try:
            receipts = await self._read_receipts(root_id)
        except Exception:
            receipts = local_receipts
            unavailable = True
        if not self._lifecycle_is_current(root_id, epoch):
            return
        if not self._receipt_is_current(root_id, generation):
            receipts = tuple(
                row for row in self._state.receipts if row.operation_id != operation_id
            )
            unavailable = self._state.receipts_unavailable
        self._state = replace(
            self._state,
            receipts=receipts,
            receipts_unavailable=unavailable,
            status_line=(
                "Receipt dismissed."
                if not unavailable
                else "Receipt dismissed; fresh receipts are unavailable."
            ),
        )
        self._publish()

    async def undo_conflict_resolution(
        self,
        root_id: str,
        observation_token: str,
        operation_id: str,
        *,
        history_page: int | None = None,
    ) -> None:
        """Run one durable linked Undo and refresh the remaining receipts."""

        if not self._has_review_provenance(root_id, observation_token):
            return
        if history_page is None:
            if self._state.phase not in {"review", "receipt"} or operation_id not in {
                row.operation_id for row in self._state.receipts if row.undo_available
            }:
                return
        elif (
            self._state.phase != "history"
            or self._state.history.root_id != root_id
            or self._state.history.page != history_page
            or operation_id
            not in {
                row.operation_id
                for row in self._state.history.rows
                if row.undo_available
            }
        ):
            return
        history_origin = self._history_origin if history_page is not None else None
        epoch = self._begin_bound_mutation_lifecycle(root_id)
        if history_origin is not None:
            self._history_origin = history_origin
        history_generation = (
            self._start_history_request(root_id, history_page)
            if history_page is not None
            else None
        )
        self._say(_WORKING_LINE)
        try:
            result = await self._runtime.undo_resolution(root_id, operation_id)
            from tldw_chatbook.Notes.notes_sync_executor import NotesSyncExecutionResult

            if type(result) is not NotesSyncExecutionResult:
                raise RuntimeError("invalid Undo result")
        except Exception:
            if not self._lifecycle_is_current(root_id, epoch):
                return
            self._state = replace(
                self._state,
                status_line="Undo needs attention. Review Resolution history.",
            )
            self._publish()
            return
        if not self._lifecycle_is_current(root_id, epoch):
            return
        if (
            result.state is not NotesSyncOperationState.COMPLETED
            or result.recovery_required
        ):
            self.refresh_roots(publish=False)
            self._state = replace(
                self._state,
                phase="roots",
                status_line="Undo recovery needs attention. Review Resolution history.",
            )
            self._publish()
            return
        self._notes_changed()
        local_receipts = self._remove_local_receipt(operation_id)
        generation = self._start_receipt_request(root_id)
        unavailable = False
        try:
            receipts = await self._read_receipts(root_id)
        except Exception:
            receipts = local_receipts
            unavailable = True
        if not self._lifecycle_is_current(root_id, epoch):
            return
        if not self._receipt_is_current(root_id, generation):
            receipts = tuple(
                row for row in self._state.receipts if row.operation_id != operation_id
            )
            unavailable = self._state.receipts_unavailable
        captured_history_current = history_page is not None and (
            history_generation is not None
            and self._history_is_current(root_id, history_page, history_generation)
        )
        history: LastingSyncHistory | None = None
        history_failed = False
        if captured_history_current and history_page is not None:
            try:
                history = await self._read_history(root_id, history_page)
            except Exception:
                history_failed = True
        if not self._lifecycle_is_current(root_id, epoch):
            return
        if not self._receipt_is_current(root_id, generation):
            receipts = tuple(
                row for row in self._state.receipts if row.operation_id != operation_id
            )
            unavailable = self._state.receipts_unavailable
        captured_history_current = history_page is not None and (
            history_generation is not None
            and self._history_is_current(root_id, history_page, history_generation)
        )
        status = self._state.status_line
        if captured_history_current and history_failed:
            status = "Undo finished, but its fresh projection is unavailable."
        elif (
            history_page is None
            or captured_history_current
            or status == _WORKING_LINE
        ):
            status = "Undo finished. Check changes before applying again."
        if unavailable:
            status = "Undo finished; fresh receipts are unavailable."
        self.refresh_roots(publish=False)
        self._state = replace(
            self._state,
            receipts=receipts,
            receipts_unavailable=unavailable,
            history=(
                self._disable_local_history_action(
                    operation_id, undone=True, history=history
                )
                if captured_history_current and history is not None
                else self._disable_local_history_action(operation_id, undone=True)
            ),
            status_line=status,
        )
        self._publish()

    async def _read_history(self, root_id: str, page: int) -> LastingSyncHistory:
        offset = validate_lasting_sync_history_page(page)
        rows = await self._runtime.resolution_history(
            root_id,
            limit=LASTING_SYNC_HISTORY_PAGE_SIZE,
            offset=offset,
        )
        from tldw_chatbook.Notes.notes_sync_runtime import RuntimeConflictHistoryRow

        if type(rows) is not tuple or any(
            type(row) is not RuntimeConflictHistoryRow for row in rows
        ):
            raise RuntimeError("invalid resolution history projection")
        try:
            sentinel_offset = validate_lasting_sync_history_page(page + 1)
        except ValueError:
            sentinel: tuple[RuntimeConflictHistoryRow, ...] = ()
        else:
            sentinel = await self._runtime.resolution_history(
                root_id,
                limit=1,
                offset=sentinel_offset,
            )
        if type(sentinel) is not tuple or any(
            type(row) is not RuntimeConflictHistoryRow for row in sentinel
        ):
            raise RuntimeError("invalid resolution history sentinel")
        projected = tuple(
            LastingSyncHistoryRow(
                row.operation_id,
                row.item_label,
                row.choice,
                row.state,
                row.completed_at,
                row.updated_at,
                row.undo_available,
                row.undo_reason,
            )
            for row in rows
        )
        return LastingSyncHistory(
            root_id,
            projected,
            page,
            bool(sentinel),
        )

    async def show_resolution_history(self, root_id: str, *, page: int = 1) -> None:
        """Load one fresh bounded durable resolution-history page."""

        validate_lasting_sync_history_page(page)
        review = self._state.review
        if (
            self._state.phase in {"review", "receipt"}
            and review.root_id == root_id
            and review.observation_token
        ):
            self._history_origin = (
                self._state.phase,
                root_id,
                review.observation_token,
            )
        generation = self._start_history_request(root_id, page)
        epoch = self._lifecycle_epoch
        self._clear_comparison()
        try:
            history = await self._read_history(root_id, page)
            status = "Resolution history loaded."
        except Exception:
            if not self._lifecycle_is_current(
                root_id, epoch
            ) or not self._history_is_current(root_id, page, generation):
                return
            history = LastingSyncHistory(root_id, (), page, False, True)
            status = "Resolution history is unavailable. Try again."
        if not self._lifecycle_is_current(
            root_id, epoch
        ) or not self._history_is_current(root_id, page, generation):
            return
        self._state = replace(
            self._state,
            phase="history",
            history=history,
            status_line=status,
        )
        self._publish()

    async def open_resolution_history(
        self, root_id: str, observation_token: str
    ) -> bool:
        """Open history only from the exact rendered review or receipt."""

        if self._state.phase not in {
            "review",
            "receipt",
        } or not self._has_review_provenance(root_id, observation_token):
            return False
        await self.show_resolution_history(root_id)
        return True

    async def page_resolution_history(
        self,
        root_id: str,
        observation_token: str,
        from_page: int,
        page: int,
    ) -> bool:
        """Page history only from its exact rendered root, token, and page."""

        history = self._state.history
        if (
            self._state.phase != "history"
            or not self._has_review_provenance(root_id, observation_token)
            or history.root_id != root_id
            or history.page != from_page
            or page not in {from_page - 1, from_page + 1}
        ):
            return False
        await self.show_resolution_history(root_id, page=page)
        return True

    def return_from_resolution_history(
        self, root_id: str, observation_token: str, from_page: int
    ) -> bool:
        """Restore only the exact rendered history and its recorded origin."""

        origin = self._history_origin
        history = self._state.history
        if (
            self._state.phase != "history"
            or origin is None
            or not self._has_review_provenance(root_id, observation_token)
            or history.root_id != root_id
            or history.page != from_page
        ):
            return False
        phase, root_id, observation_token = origin
        review = self._state.review
        if (
            phase not in {"review", "receipt"}
            or self._state.history.root_id != root_id
            or self._projection_root_id != root_id
            or review.root_id != root_id
            or review.observation_token != observation_token
        ):
            self._history_origin = None
            return False
        self._state = replace(
            self._state, phase="receipt" if phase == "receipt" else "review"
        )
        self._publish()
        return True

    def stage_root_action(self, root_id: str, action: str) -> None:
        """Keep controls without a completed runtime seam explicit and inert."""

        known = {root.root_id for root in self._all_roots}
        if root_id not in known or action not in {
            "review",
            "recover",
            "retarget",
            "disconnect",
        }:
            raise ValueError("unknown root action")
        self._begin_bound_control_lifecycle(root_id, forget_choices=False)
        self._state = replace(
            self._state,
            phase="roots",
            status_line=(
                f"{action.title()} is unavailable in this release; "
                "no files or notes changed."
            ),
        )
        self._publish()

    async def activate_root(self, root_id: str, observation_token: str) -> bool:
        provenance = (root_id, observation_token)
        if provenance in self._activate_in_flight:
            self._state = replace(
                self._state,
                status_line="Activation is already running for this review.",
            )
            self._publish()
            return False
        review = self._state.review
        plan = self._review_plan
        if (
            self._state.phase != "review"
            or not self._state.lasting_available
            or plan is None
            or review.root_id != root_id
            or review.observation_token != observation_token
            or not review.activation
            or root_id != self._projection_root_id
            or plan.root_id != root_id
            or plan.observation_token != observation_token
        ):
            self._state = replace(
                self._state,
                status_line="Activation unavailable. Check the current migration review again.",
            )
            self._publish()
            return False
        if review.activation_blockers:
            # TASK-34000.16 fix round 1 (I-2): the runtime refuses this too,
            # before any mutation; the controller never even asks.
            self._state = replace(
                self._state,
                status_line=self._review_status_line(""),
            )
            self._publish()
            return False
        self._activate_in_flight.add(provenance)
        try:
            epoch = self._begin_bound_control_lifecycle(root_id)
            self._state = replace(
                self._state,
                phase="activating",
                status_line="Activating the reviewed sync folder…",
            )
            self._publish()
            try:
                result = await self._runtime.activate_root(root_id, observation_token)
            except Exception as error:
                if not self._lifecycle_is_current(root_id, epoch):
                    return False
                line = "Activation failed. Review settings, then check again."
                named = check_failure_line(
                    error,
                    root_id=root_id if review.source == "migration" else "",
                    unknown=line,
                    verb="Activation",
                )
                self._state = replace(
                    self._state,
                    phase="review",
                    # A bare code such as "stale_review" has copy for a Check only.
                    status_line=named if getattr(error, "reason_code", "") else line,
                )
                self._publish()
                return False
            # task-32518: same as apply -- the activation wrote the notes and
            # their folder; refresh before the lifecycle check can return.
            if type(result) is NotesSyncControlResult and result.accepted:
                self._notes_changed()
            if not self._lifecycle_is_current(root_id, epoch):
                return type(result) is NotesSyncControlResult and result.accepted
            if type(result) is not NotesSyncControlResult:
                self._state = replace(
                    self._state,
                    phase="review",
                    status_line="Activation returned an invalid result. Check again.",
                )
                self._publish()
                return False
            accepted = result.accepted
            applied_count = result.applied_count
            recovery = not accepted and result.status in {
                "failed",
                "partial",
                "needs_attention",
            }
            self._state = replace(
                self._state,
                phase="receipt" if accepted else "roots" if recovery else "review",
                status_line=(
                    "Sync folder activated."
                    if accepted
                    else "Activation needs attention. Open sync folder recovery."
                    if recovery
                    else "Activation needs attention. Review settings, then check again."
                ),
                receipt_line=(
                    f"{applied_count} applied · listed under Receipts"
                    if accepted
                    else ""
                ),
                # TASK-34000.30 (N-35, AC#6): the activated root's history is
                # reachable from its receipt; ``source`` stays as reviewed.
                review=(
                    replace(self._state.review, activated=True)
                    if accepted
                    else self._state.review
                ),
            )
            self.refresh_roots()
            return accepted
        finally:
            self._activate_in_flight.discard(provenance)

    async def pause_root(self, root_id: str) -> None:
        epoch = self._begin_bound_control_lifecycle(root_id)
        await self._run_root_control(
            self._runtime.pause_root(root_id), root_id=root_id, epoch=epoch
        )

    async def resume_root(self, root_id: str) -> None:
        epoch = self._begin_bound_control_lifecycle(root_id)
        await self._run_root_control(
            self._runtime.resume_root(root_id), root_id=root_id, epoch=epoch
        )

    async def retarget_root(self, root_id: str, target: str) -> None:
        epoch = self._begin_bound_control_lifecycle(root_id)
        if not await self._run_root_control(
            self._runtime.retarget_root(root_id, target),
            root_id=root_id,
            epoch=epoch,
            refresh=False,
        ):
            if not self._lifecycle_is_current(root_id, epoch):
                return
            self._state = replace(
                self._state,
                status_line=(
                    "Retarget needs review and never infers deletions from the new folder."
                ),
            )
            self._publish()
            return
        self._state = replace(
            self._state,
            status_line="Retarget review never infers deletions from the new folder.",
        )
        self.refresh_roots()

    async def disconnect_root(
        self, root_id: str, *, keep_folder_organization: bool
    ) -> None:
        epoch = self._begin_bound_control_lifecycle(root_id)
        if not await self._run_root_control(
            self._runtime.disconnect_root(root_id, keep_folder_organization),
            root_id=root_id,
            epoch=epoch,
            refresh=False,
        ):
            if not self._lifecycle_is_current(root_id, epoch):
                return
            self._state = replace(
                self._state,
                status_line=(
                    "Disconnect needs review; it never deletes files or notes. "
                    "Only this root's managed organization changes."
                ),
            )
            self._publish()
            return
        self._state = replace(
            self._state,
            status_line=(
                "Disconnect requested; it never deletes files or notes. "
                "Only this root's managed organization changes."
            ),
        )
        self.refresh_roots()

    async def _run_root_control(
        self,
        operation: Awaitable[NotesSyncControlResult],
        *,
        root_id: str,
        epoch: int,
        refresh: bool = True,
    ) -> bool:
        """Settle one control without exposing private exception text."""

        self._say(_WORKING_LINE)
        try:
            result = await operation
        except Exception as error:
            if not self._lifecycle_is_current(root_id, epoch):
                return False
            status_line = self._record_root_failure(root_id, error, verb="Action")
            self._state = replace(
                self._state, phase="roots", status_line=status_line
            )
            self._publish()
            return False
        # task-32534 AC#1: the control ran, so the runtime has re-published
        # this root and the last refusal is history -- keeping the overlay
        # left "Next: Resume" on the row beside a status line naming a
        # different action (the live walk's Resume-after-a-failed-Check).
        if not self._settled(root_id, epoch):
            return False
        if type(result) is not NotesSyncControlResult:
            self._state = replace(
                self._state,
                phase="roots",
                status_line="Control returned an invalid result. Check changes again.",
            )
            self._publish()
            return False
        if result.accepted is False:
            self._state = replace(
                self._state,
                phase="roots",
                status_line="Action needs attention. Review settings, then Check changes.",
            )
            self.refresh_roots()
            return False
        self.refresh_roots(publish=False)
        self._restate_root(root_id)
        if refresh:
            self._publish()
        return True


__all__ = [
    "InertLastingSyncRuntime",
    "LastingSyncRuntimePort",
    "LibraryNotesSyncController",
]
