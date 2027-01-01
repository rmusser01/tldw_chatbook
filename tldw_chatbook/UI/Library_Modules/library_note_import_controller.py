"""Focused coordinator for the reviewed one-time Database Notes import."""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import Callable, Coroutine
from dataclasses import replace
from pathlib import Path
from typing import Any

from loguru import logger

from tldw_chatbook.Backup_Recovery.participants import run_finite_local_worker
from tldw_chatbook.Library.library_note_import_state import (
    NoteImportPhase,
    NoteImportReviewEffect,
    NoteImportWorkflowSnapshot,
    add_selected_file,
    apply_import_progress,
    begin_checking,
    begin_importing,
    begin_retry,
    clear_selection,
    initial_note_import_snapshot,
    interrupt_import,
    project_library_note_import_snapshot,
    request_import_cancellation,
    revisit_latest_receipt,
    select_folder,
    set_approved_plan,
    set_collision_rename,
    set_destination_input,
    set_review_page,
    settle_import,
    show_review,
    vault_recognition_line,
)
from tldw_chatbook.Notes.note_import_discovery import folder_is_obsidian_vault
from tldw_chatbook.Notes.note_import_execution_models import (
    ApprovedNoteImportPlan,
    ImportSessionState,
)
from tldw_chatbook.Notes.note_import_executor import LocalNoteImportTarget
from tldw_chatbook.Notes.note_folder_models import (
    FolderValidationError,
    normalize_folder_name,
)
from tldw_chatbook.Notes.note_import_plan_models import (
    ImportAction,
    ImportBounds,
    ImportClassification,
    NoteImportPlan,
    RootCollisionChoice,
    RootCollisionState,
    planned_plan_change_count,
)
from tldw_chatbook.Notes.note_import_planner import reopen_root_collision
from tldw_chatbook.Notes.note_import_receipts import VerifiedImportReceipt
from .library_note_import_recovery import (
    ImportAttempt,
    ImportBinding,
    ImportBindingChanged,
    execute_attempt,
    inspect_attempt,
    join_owned,
    validate_binding,
)

#: task-32641: the vault-owned folders a reader sees named on the
#: recognition line, keyed by the skip reason ``note_import_discovery``
#: already records for them. It is a SECOND hand-maintained map -- the
#: labels keep Obsidian's own casing where the match keys are casefolded,
#: so they cannot simply be derived -- and
#: ``test_every_vault_skipped_folder_has_a_label`` is what stops a fourth
#: entry in ``OBSIDIAN_SKIPPED_ROOT_FOLDERS`` going unnamed here (review
#: round 1: this comment used to claim that coupling without having it).
_VAULT_SKIPPED_FOLDER_LABELS = {
    "obsidian_config": ".obsidian/",
    "obsidian_trash": ".trash/",
    "obsidian_template": "Templates/",
}


class LibraryNoteImportController:
    """Own one import workflow while keeping Textual and storage late-bound."""

    def __init__(
        self,
        *,
        bounds: ImportBounds,
        database: Callable[[], Any],
        folder_repository: Callable[[], Any],
        receipt_repository: Callable[[], Any],
        discover_import_sources: Callable[..., Any],
        parse_import_sources: Callable[..., Any],
        classify_import_batch: Callable[..., Any],
        analyze_root_collision: Callable[..., Any],
        resolve_root_collision: Callable[..., Any],
        confirm_uncertain_match: Callable[..., Any],
        apply_item_override: Callable[..., Any],
        approve_note_import_plan: Callable[..., Any],
        executor_factory: Callable[[Any, Any, Any], Any],
        publish_snapshot: Callable[[Any], None] | None = None,
        refresh_after_settlement: Callable[[], Any] | None = None,
        review_note_reader: Callable[[str], Any] | None = None,
    ) -> None:
        """Bind the narrow planning/execution seams used by this workflow."""
        if not isinstance(bounds, ImportBounds):
            raise TypeError("bounds must be ImportBounds.")
        dependencies = (
            folder_repository,
            database,
            receipt_repository,
            discover_import_sources,
            parse_import_sources,
            classify_import_batch,
            analyze_root_collision,
            resolve_root_collision,
            confirm_uncertain_match,
            apply_item_override,
            approve_note_import_plan,
            executor_factory,
        )
        if not all(callable(dependency) for dependency in dependencies):
            raise TypeError("Import controller dependencies must be callable.")

        self._bounds = bounds
        self._database = database
        self._folder_repository = folder_repository
        self._receipt_repository = receipt_repository
        self._discover = discover_import_sources
        self._parse = parse_import_sources
        self._classify = classify_import_batch
        self._analyze_collision = analyze_root_collision
        self._resolve_collision = resolve_root_collision
        self._confirm_match = confirm_uncertain_match
        self._apply_override = apply_item_override
        self._approve = approve_note_import_plan
        self._executor_factory = executor_factory
        self._publish_snapshot = publish_snapshot
        self._refresh_after_settlement = refresh_after_settlement
        self._view = object()
        self._refresh_owed = False
        self._closed = False
        self._drain: asyncio.Task[None] | None = None
        self._reads: set[asyncio.Task[Any]] = set()
        self._binding: ImportBinding | None = None
        self._attempt: ImportAttempt | None = None
        self._execution: asyncio.Task[None] | None = None
        self._needs_review = False
        self._approval_review: NoteImportWorkflowSnapshot | None = None
        self._review_note_reader = review_note_reader

        self._state = initial_note_import_snapshot()
        #: task-32641: what the SELECTED FOLDER was recognised as, stated
        #: before the review. Presentation only, like ``_error_message``
        #: beside it -- it never enters the authority-bearing snapshot.
        self._vault_recognition = ""
        self._before_check: NoteImportWorkflowSnapshot | None = None
        self._check_task: asyncio.Task[Any] | None = None
        self._existing_top_level_names: tuple[str, ...] = ()
        self._held_collision: RootCollisionState | None = None
        self._error_message = ""

    @property
    def snapshot(self) -> NoteImportWorkflowSnapshot:
        """Return the current frozen authority-bearing workflow snapshot."""
        return self._state

    @property
    def presentation_snapshot(self) -> Any:
        """Return the frozen redacted canvas projection."""
        projected = project_library_note_import_snapshot(self._state)
        visible_selection = self._state.phase in {
            NoteImportPhase.SELECT,
            NoteImportPhase.DESTINATION,
        }
        return replace(
            projected,
            vault_recognition=self._vault_recognition if visible_selection else "",
            status_line=self._error_message or projected.status_line,
            reopen_label=self.reopen_label,
            command_revision=self._state.revision,
            inspecting_receipt=bool(
                self._attempt is not None
                and self._attempt.inspect_only
                and self._state.phase is NoteImportPhase.IMPORTING
            ),
        )

    def publish(self) -> None:
        """Publish the current redacted projection to the screen owner."""
        if self._publish_snapshot is not None and not self._closed:
            try:
                self._publish_snapshot(self.presentation_snapshot)
            except Exception:  # The observer cannot change a durable outcome.
                logger.debug("note_import_view_update_failed")

    @property
    def reopen_label(self) -> str:
        if self._state.phase is NoteImportPhase.IMPORTING:
            return "View import"
        if self._state.phase is NoteImportPhase.INTERRUPTED:
            return "Recover import"
        if self._needs_review and self._state.phase is NoteImportPhase.REVIEW:
            return "Review import"
        return ""

    @property
    def selection_locked(self) -> bool:
        return self._closed or self._state.phase in {
            NoteImportPhase.IMPORTING,
            NoteImportPhase.INTERRUPTED,
        }

    def attach_view(self, publish, refresh) -> object | None:
        """Attach the current Library visit, unless import admission closed."""
        if self._closed:
            # Textual can deliver Mount after the app-owned drain has closed.
            return None
        self._view = object()
        self._publish_snapshot = publish
        self._refresh_after_settlement = refresh
        self.publish()
        return self._view

    def is_current_view(self, token: object) -> bool:
        return self._view is token and not self._closed

    def detach_view(self, token: object) -> None:
        """Retire only this visit; approved work continues independently."""
        if self._view is token:
            self._view = object()
            self._publish_snapshot = self._refresh_after_settlement = None
            self.cancel_check()

    def _require_no_unresolved_import(self) -> None:
        if self.selection_locked:
            raise ValueError(
                "Resolve the current import before changing the selection."
            )

    def _forget_approval(self) -> None:
        self._attempt = None
        self._binding = None
        self._approval_review = None
        self._needs_review = False

    def _start_read(self, function, *args) -> asyncio.Task[Any]:
        task = asyncio.create_task(
            asyncio.to_thread(run_finite_local_worker, function, *args)
        )
        self._reads.add(task)
        task.add_done_callback(self._read_finished)
        return task

    def _read_finished(self, task: asyncio.Task[Any]) -> None:
        self._reads.discard(task)
        if not task.cancelled():
            task.exception()  # A cancelled view waiter cannot own this failure.

    def begin_selection(self) -> None:
        """Start a new selection while retaining the latest session receipt."""
        self.clear_selection()

    def accept_selected_path(
        self,
        path: Path,
        *,
        is_folder: bool | None = None,
        replace: bool = False,
    ) -> None:
        """Admit one picker result as a file or the exclusive folder source.

        Args:
            path: The path the picker returned.
            is_folder: Whether ``path`` is a folder. ``None`` asks the
                filesystem, which is what a real picker result needs.
            replace: Drop the previous selection first, and only once a path
                has actually arrived -- cancelling the picker leaves the
                selection the user already had (task-32134).

        Raises:
            TypeError: If ``path`` is not a :class:`~pathlib.Path` or
                ``is_folder`` is not a boolean.
            ValueError: If the selection rules reject the path, such as adding
                a file to an exclusive folder import.
        """
        self._require_no_unresolved_import()
        if not isinstance(path, Path):
            raise TypeError("path must be a Path.")
        folder = path.is_dir() if is_folder is None else is_folder
        if type(folder) is not bool:
            raise TypeError("is_folder must be a boolean when provided.")
        if replace:
            self._state = clear_selection(self._state)
            self._existing_top_level_names = ()
            self._held_collision = None
        self._forget_approval()
        # task-32641 AC#3: the recognition belongs to the selection that was
        # scanned. A new pick has not been scanned yet, and last pick's
        # sentence over this pick's folder is worse than no sentence.
        self._vault_recognition = ""
        self._state = (
            select_folder(self._state, path)
            if folder
            else add_selected_file(self._state, path)
        )
        self._error_message = ""
        self.publish()

    async def recognise_selected_folder(self, *, already_synced: bool) -> None:
        """Say a vault was recognised, before the review (task-32641).

        Runs the SAME bounded discovery the review's check runs -- one
        scanner, one vault predicate (``folder_is_obsidian_vault``), one
        skip map -- so the counts on the confirmation line and the groups in
        the review can never be two opinions. The scan is read-only and
        happens on a thread; a folder that is not a vault costs one
        ``is_dir`` and produces no line at all (AC#3).

        Args:
            already_synced: Whether a lasting-sync root already covers this
                folder. Asked by the caller, which can see both the import
                and the sync sides; the AC's other half (already imported)
                is read here, from Import once's own receipt ledger.
        """
        if self._closed or self._state.phase not in {
            NoteImportPhase.SELECT,
            NoteImportPhase.DESTINATION,
        }:
            return
        state = self._state
        view = self._view
        if not state.selection_is_folder or not state.selected_paths:
            return
        folder = state.selected_paths[0]
        revision = state.revision
        try:
            line = await asyncio.shield(
                self._start_read(self._recognise_folder, folder, already_synced)
            )
        except Exception:  # noqa: BLE001 - one advisory line, never the flow
            # Metadata only: the thing that failed here is a path.
            logger.debug("note_import_vault_recognition_failed")
            return
        # The user may have changed or cleared the selection while the scan
        # ran; a sentence about the folder they left is worse than none.
        if (
            not self.is_current_view(view)
            or self._state.revision != revision
            or self._state.phase is not state.phase
        ):
            return
        self._vault_recognition = line
        self.publish()

    def _recognise_folder(self, folder: Path, already_synced: bool) -> str:
        """Scan one folder and build its recognition line, or ``""``."""
        if not folder_is_obsidian_vault(folder):
            return ""
        discovery = self._discover((folder,), self._bounds, obsidian_mode=True)
        if not discovery.vault_detected:
            # The marker is at the root and the scanner disagreed -- say
            # nothing rather than claim a vault the import will not read as
            # one. (Both answers come from the same module; this is the
            # guard for them ever drifting apart.)
            return ""
        skipped = tuple(
            label
            for reason, label in _VAULT_SKIPPED_FOLDER_LABELS.items()
            if any(skip.reason_code == reason for skip in discovery.skips)
        )
        sources = tuple(candidate.source for candidate in discovery.candidates)
        already_imported = 0
        try:
            already_imported = len(
                self._receipt_repository().prior_imported_notes_read_only(sources)
            )
        except Exception:  # noqa: BLE001 - the ledger is advisory here
            logger.debug("note_import_prior_observation_read_failed")
        return vault_recognition_line(
            notes=len(sources),
            skipped_folders=skipped,
            already_imported=already_imported,
            already_synced=already_synced,
        )

    def clear_selection(self) -> None:
        """Drop the current selection without leaving the import workflow."""
        self._require_no_unresolved_import()
        self.cancel_check()
        self._forget_approval()
        self._state = clear_selection(self._state)
        self._existing_top_level_names = ()
        self._held_collision = None
        self._error_message = ""
        self._vault_recognition = ""
        self.publish()

    def set_group_action(self, classification: str, action: str) -> None:
        """Apply one action to every rendered review item of one class.

        Only the items on the page whose group header was pressed change, so
        the header's count is exactly what the bulk action settles.

        Args:
            classification: The :class:`ImportClassification` value naming the
                group whose header was pressed.
            action: The :class:`ImportAction` value to apply to that group.

        Raises:
            ValueError: If either value is not a member of its enum, or the
                workflow is not in review. Both reach the user as one failure
                notice rather than a silent no-op.
        """
        plan = self._require_review_plan()
        # Validate at the boundary: an unknown classification used to compare
        # unequal to every group and change nothing at all.
        group = ImportClassification(classification)
        selected = ImportAction(action)
        if selected not in {ImportAction.CREATE_NEW, ImportAction.SKIP}:
            raise ValueError("Group actions can only create or skip notes.")
        for rendered in self._state.page.items:
            if (
                rendered.classification is not group
                or rendered.selected_action is selected
                or selected not in rendered.allowed_actions
            ):
                continue
            plan = self._apply_override(
                plan,
                rendered.item_id,
                selected,
                replace_content=False,
                add_membership=selected is ImportAction.CREATE_NEW,
            )
        self._replace_review_plan(plan)

    def set_destination(self, value: str) -> None:
        """Retain exact destination input and its mutation-free validation."""
        self._require_no_unresolved_import()
        self._state = set_destination_input(
            self._state,
            value,
            max_segments=self._bounds.max_depth + 1,
        )
        self._error_message = ""
        self.publish()

    def check(self, *, obsidian_mode: bool | None = None) -> Coroutine[Any, Any, None]:
        """Leave the review at once, so that no Import pressed next can run it.

        Args:
            obsidian_mode: Whether to read the selection as an Obsidian vault,
                None to keep the setting. A check that does not complete puts
                back the old review with the setting it was read with.

        Returns:
            The rest of the check, to be awaited.
        """
        self._require_no_unresolved_import()
        self.cancel_check()
        before = self._state
        checking = begin_checking(before)
        if obsidian_mode is not None:
            checking = replace(checking, obsidian_mode=obsidian_mode)
        self._error_message = ""
        self._before_check, self._check_task = before, None  # an older one is done
        self._state = checking
        self.publish()
        return self._finish_check(self._view, checking)

    async def _finish_check(
        self, view: object, checking: NoteImportWorkflowSnapshot
    ) -> None:
        """Build a read-only review in the exact approved planner sequence."""

        def current() -> bool:
            return self.is_current_view(view) and self._state is checking

        if not current():
            return
        waiter = asyncio.current_task()
        self._check_task = waiter
        try:
            plan, names, effects, vault_detected, binding = await asyncio.shield(
                self._start_read(self._plan_selection, checking)
            )
        except asyncio.CancelledError:
            if current():
                self.cancel_check()
            raise
        except Exception:
            if not current():
                return
            self._error_message = (
                "Could not check these sources. Review the selection and try again."
            )
            self.cancel_check()
            raise
        finally:
            if self._check_task is waiter:
                self._check_task = None
                self._before_check = None
        if not current():
            return
        self._forget_approval()
        self._binding = binding
        self._existing_top_level_names = names
        self._held_collision = plan.root_collision
        self._state = show_review(self._state, plan, review_effects=effects)
        self._state = replace(self._state, vault_detected=vault_detected)
        self.publish()

    def _plan_selection(
        self, selected: NoteImportWorkflowSnapshot
    ) -> tuple[
        Any, tuple[str, ...], tuple[NoteImportReviewEffect, ...], bool, ImportBinding
    ]:
        binding = ImportBinding(
            self._database(), self._folder_repository(), self._receipt_repository()
        )
        discovery = self._discover(
            selected.selected_paths,
            self._bounds,
            obsidian_mode=selected.obsidian_mode,
        )
        destination = (
            selected.destination_segments if selected.requires_destination else None
        )
        batch = self._parse(
            discovery,
            self._bounds,
            destination_folder_segments=destination,
            obsidian_mode=selected.obsidian_mode,
        )
        preliminary = self._classify(batch, self._bounds)
        observations = binding.receipts.prior_observations_for_plan_read_only(
            preliminary
        )
        plan = self._classify(
            batch,
            self._bounds,
            prior_observations=observations,
        )
        names = self._top_level_folder_names(binding.folders)
        plan = self._analyze_collision(plan, names)
        plan = self._default_collision_resolution(plan, names)
        return (
            plan,
            names,
            self._build_review_effects(plan, binding),
            discovery.vault_detected,
            binding,
        )

    def _default_collision_resolution(self, plan: Any, names: tuple[str, ...]) -> Any:
        """Pre-select the non-destructive collision default (task-32262).

        The review used to open with no radio chosen and the rename field
        already painted red against a name the user had not touched. A unique
        sibling touches nothing that exists, so it is the honest default; the
        other two choices stay one press away.
        """
        collision = plan.root_collision
        if collision is None or not collision.collides or collision.choice is not None:
            return plan
        try:
            return self._resolve_collision(
                plan,
                RootCollisionChoice.UNIQUE_SIBLING,
                existing_top_level_names=names,
            )
        except (TypeError, ValueError):
            # No default is better than a wrong one: the review still opens
            # with the choice unresolved and approval still blocked on it.
            return plan

    def _build_review_effects(
        self, plan: NoteImportPlan, binding: ImportBinding
    ) -> tuple[NoteImportReviewEffect, ...]:
        matched = tuple(item for item in plan.items if item.match is not None)
        if not matched:
            return ()
        reader = self._review_note_reader
        if reader is None:
            reader = LocalNoteImportTarget(
                db=binding.database,
                folder_repository=binding.folders,
            ).read_note_metadata

        effects: list[NoteImportReviewEffect] = []
        for item in matched:
            note = reader(item.match.note_id)
            if note is None:
                continue
            effects.append(
                NoteImportReviewEffect(
                    item_id=item.item_id,
                    target_title=note.title,
                    target_version=note.version,
                )
            )
        return tuple(effects)

    def _top_level_folder_names(self, repository) -> tuple[str, ...]:
        names: list[str] = []
        offset = 0
        while True:
            page = repository.list_children(parent_id=None, limit=500, offset=offset)
            names.extend(folder.name for folder in page.folders)
            next_offset = page.next_folder_offset
            if next_offset is None:
                return tuple(names)
            offset = next_offset

    def set_collision_name(self, name: str) -> None:
        """Retain and validate an exact proposed collision rename."""
        self._require_review_plan()
        if not isinstance(name, str):
            raise TypeError("name must be text.")
        error = self._collision_rename_error(name)
        previous = self._state.plan
        state = set_collision_rename(self._state, name, error=error)
        if state.plan is not previous and previous is not None:
            # The invalidated rename also rewrote memberships, including
            # skipped rows. Restore the original root before the next choice.
            self._replace_review_plan(reopen_root_collision(previous), state=state)
            return
        self._state = state
        self.publish()

    def _collision_rename_error(self, name: str) -> str:
        if not name or not name.strip():
            return "Enter a different folder name."
        if name != name.strip():
            return "Remove leading or trailing spaces from the folder name."
        if len(name) > 255:
            return "Use a folder name with 255 characters or fewer."
        try:
            normalized = normalize_folder_name(name)
        except FolderValidationError:
            return "Enter one valid folder name without path separators."
        existing = {
            normalize_folder_name(value).key for value in self._existing_top_level_names
        }
        if normalized.key in existing:
            return "That folder name already exists. Enter a different name."
        return ""

    def set_collision_choice(self, choice: str) -> None:
        """Apply one explicit folder-root collision resolution."""
        plan = self._require_review_plan()
        collision_choice = RootCollisionChoice(choice)
        renamed = (
            self._state.collision_rename_input
            if collision_choice is RootCollisionChoice.RENAMED_ROOT
            else None
        )
        if collision_choice is RootCollisionChoice.RENAMED_ROOT and (
            not renamed or self._state.collision_rename_error
        ):
            raise ValueError("Enter a valid different folder name before renaming.")
        collision = plan.root_collision
        if collision is not None and collision.choice is not None:
            if collision.choice is collision_choice and (
                collision_choice is not RootCollisionChoice.RENAMED_ROOT
                or collision.resolved_label == renamed
            ):
                return
            plan = reopen_root_collision(plan)
        updated = self._resolve_collision(
            plan,
            collision_choice,
            existing_top_level_names=self._existing_top_level_names,
            renamed_root=renamed,
        )
        self._replace_review_plan(updated)

    def confirm_uncertain(self, item_id: str) -> None:
        """Confirm one uncertain match through the injected planner transform."""
        self._replace_review_plan(
            self._confirm_match(self._require_review_plan(), item_id)
        )

    def set_item_action(self, item_id: str, action: str) -> None:
        """Apply one reviewed action; updating can only add folder placement."""
        plan = self._require_review_plan()
        item = next((entry for entry in plan.items if entry.item_id == item_id), None)
        if item is None:
            raise ValueError("The review item is unavailable.")
        selected = ImportAction(action)
        if selected is ImportAction.UPDATE_EXISTING and not item.memberships:
            raise ValueError("Update existing requires a reviewed folder placement.")
        updated = self._apply_override(
            plan,
            item_id,
            selected,
            replace_content=False,
            add_membership=selected is not ImportAction.SKIP,
        )
        self._replace_review_plan(updated)

    def _require_review_plan(self) -> NoteImportPlan:
        if (
            self._closed
            or self._state.phase is not NoteImportPhase.REVIEW
            or self._state.plan is None
        ):
            raise ValueError("Import review is not active.")
        return self._state.plan

    def _replace_review_plan(
        self, plan: NoteImportPlan, *, state: NoteImportWorkflowSnapshot | None = None
    ) -> None:
        state = self._state if state is None else state
        rename_input = state.collision_rename_input
        rename_error = state.collision_rename_error
        if (
            plan.root_collision is None
            and state.selection_is_folder
            and plan.proposed_folder_paths
        ):
            held = self._held_collision
            if held is not None and all(
                path[0] == (held.resolved_label or held.proposed_label)
                for path in plan.proposed_folder_paths
            ):
                plan = replace(plan, root_collision=held)
            else:
                names = self._existing_top_level_names
                plan = self._default_collision_resolution(
                    self._analyze_collision(plan, names), names
                )
        collision = plan.root_collision
        if collision is not None:
            self._held_collision = collision
        if collision is not None and collision.choice in {
            RootCollisionChoice.USE_EXISTING,
            RootCollisionChoice.UNIQUE_SIBLING,
        }:
            rename_input = ""
            rename_error = ""
        self._state = show_review(
            begin_checking(state),
            plan,
            review_effects=state.review_effects,
            page_number=state.page.page_number,
        )
        self._state = replace(
            self._state,
            collision_rename_input=rename_input,
            collision_rename_error=rename_error,
        )
        self.publish()

    def set_page(self, page_number: int) -> None:
        """Move the bounded review page."""
        self._require_review_plan()
        self._state = set_review_page(self._state, page_number)
        self.publish()

    def admit_execution(
        self, *, retry: bool, expected_revision: int | None = None
    ) -> asyncio.Future[None] | None:
        """Admit one owned attempt and return a cancellable waiter for it."""
        if (
            self._closed
            or (
                expected_revision is not None
                and self._state.revision != expected_revision
            )
            or (self._execution is not None and not self._execution.done())
        ):
            return None
        previous = self._attempt
        binding = self._binding
        if binding is None:
            return None
        inspect_only = False
        if retry:
            if not self._state.can_retry:
                return None
            approved = self._state.approved_plan
            self._validate_approval(approved, self._require_execution_plan())
            inspect_only = (
                (
                    self._state.phase is NoteImportPhase.INTERRUPTED
                    and self._state.receipt is None
                )
                or previous is None
                or previous.session_id is None
            )
            self._state = begin_retry(self._state)
        else:
            if (
                self._state.phase is not NoteImportPhase.REVIEW
                or self._state.plan is None
            ):
                return None
            plan = self._state.plan
            self._require_folder_only_plan(plan)
            approved = self._approve(plan)
            self._validate_approval(approved, self._require_review_plan())
            self._approval_review = self._state
            self._state = begin_importing(set_approved_plan(self._state, approved))
        attempt = ImportAttempt(
            approved,
            binding,
            retry,
            inspect_only,
            previous.session_id if retry and previous is not None else None,
            seen_durable=bool(retry and previous is not None and previous.seen_durable),
        )
        self._attempt = attempt
        self._needs_review = False
        self._error_message = "Checking the import receipt…" if inspect_only else ""
        self._execution = asyncio.create_task(self._execute_admitted(attempt))
        self.publish()
        return asyncio.shield(self._execution)

    def _require_execution_plan(self) -> NoteImportPlan:
        if self._state.plan is None:
            raise ValueError("Import approval no longer has a reviewed plan.")
        return self._state.plan

    @staticmethod
    def _require_folder_only_plan(plan: NoteImportPlan) -> None:
        if type(plan) is not NoteImportPlan or any(
            item.replace_content
            or (
                item.selected_action is ImportAction.UPDATE_EXISTING
                and (not item.add_membership or not item.memberships)
            )
            for item in plan.items
        ):
            raise ValueError(
                "Import approval only permits creation and folder placement."
            )

    @classmethod
    def _validate_approval(cls, approved: Any, plan: NoteImportPlan) -> None:
        if type(approved) is not ApprovedNoteImportPlan or approved.plan is not plan:
            raise ValueError("Import approval does not match this review.")
        cls._require_folder_only_plan(approved.plan)

    async def approve_and_execute(self) -> None:
        """Admit and execute the exact current review once."""
        execution = self.admit_execution(retry=False)
        if execution is not None:
            await execution

    async def _execute_admitted(self, attempt: ImportAttempt) -> None:
        loop = asyncio.get_running_loop()

        def progress_callback(progress: Any) -> None:
            loop.call_soon_threadsafe(self._apply_progress, attempt, progress)

        if attempt.inspect_only:
            await self._recover_attempt(attempt)
            return
        try:
            receipt = await asyncio.to_thread(
                run_finite_local_worker,
                execute_attempt,
                attempt,
                self._executor_factory,
                self._validate_binding,
                progress_callback,
            )
            attempt.accepting_progress = False
            if receipt.total != planned_plan_change_count(attempt.approved.plan):
                raise ValueError(
                    "The receipt count does not match the import approval."
                )
            self._state = settle_import(self._state, receipt)
        except ImportBindingChanged:
            attempt.accepting_progress = False
            self._state = interrupt_import(self._state, None)
        except Exception:
            attempt.accepting_progress = False
            if not attempt.invoked and not attempt.retry and not attempt.seen_durable:
                self._restore_review()
            else:
                await self._recover_attempt(attempt)
            return
        self.publish()
        if attempt.invoked:
            self._refresh_owed = True
            await self.refresh_view()

    def _validate_binding(self, binding: ImportBinding) -> None:
        validate_binding(
            binding, self._database, self._folder_repository, self._receipt_repository
        )

    async def _recover_attempt(self, attempt: ImportAttempt) -> None:
        verified = False
        attempt.accepting_progress = False
        try:
            result = await asyncio.to_thread(
                run_finite_local_worker,
                inspect_attempt,
                attempt,
                self._validate_binding,
            )
            if result is None:
                if not attempt.seen_durable and (
                    not attempt.retry or attempt.inspect_only
                ):
                    self._restore_review()
                    return
                raise ValueError("The admitted import receipt is missing.")
            if (
                type(result) is not VerifiedImportReceipt
                or result.receipt.approval_id != attempt.approved.approval_id
                or result.receipt.total
                != planned_plan_change_count(attempt.approved.plan)
            ):
                raise ValueError("Unexpected import recovery observation.")
            attempt.record_admission(result.session_id)
            receipt = result.receipt
            if receipt.state in {
                ImportSessionState.PENDING,
                ImportSessionState.RUNNING,
            }:
                self._state = interrupt_import(self._state, receipt)
            else:
                self._state = settle_import(self._state, receipt, recovered=True)
            verified = True
        except Exception:
            self._state = interrupt_import(self._state, None)
        self._error_message = ""
        self.publish()
        if attempt.invoked or (attempt.inspect_only and verified):
            self._refresh_owed = True
            await self.refresh_view()

    def _restore_review(self) -> None:
        before = self._approval_review
        if before is None:
            self._state = interrupt_import(self._state, None)
        else:
            self._state = replace(before, revision=self._state.revision + 1)
            self._attempt = None
            self._needs_review = True
            self._error_message = "Import did not start. Review the plan and try again."
        self.publish()

    def _apply_progress(self, attempt: ImportAttempt, progress: Any) -> None:
        if (
            self._state.phase is not NoteImportPhase.IMPORTING
            or attempt is not self._attempt
            or not attempt.accepting_progress
            or self._state.approved_plan is not attempt.approved
        ):
            return
        try:
            if progress.total != planned_plan_change_count(attempt.approved.plan):
                return
            self._state = apply_import_progress(self._state, progress)
        except (TypeError, ValueError):
            return
        if progress.state is not ImportSessionState.PENDING:
            attempt.seen_durable = True
        self.publish()

    def cancel_check(self) -> None:
        """Retire a check waiter without cancelling its native read."""
        if self._state.phase is not NoteImportPhase.CHECKING:
            return
        task, before = self._check_task, self._before_check
        self._check_task = self._before_check = None
        if before is not None:
            self._state = replace(before, revision=self._state.revision + 1)
            self.publish()
        if task is not None and task is not asyncio.current_task():
            task.cancel()

    def cancel(self) -> None:
        """Request cooperative cancellation of checking or execution."""
        if self._state.phase is NoteImportPhase.CHECKING:
            self.cancel_check()
            return
        if self._state.phase is not NoteImportPhase.IMPORTING or self._attempt is None:
            return
        if self._attempt.inspect_only:
            return
        self._attempt.stop.set()
        self._state = request_import_cancellation(self._state)
        self.publish()

    async def retry_failed(self) -> None:
        """Retry only receipt-authorized work using retained exact authority."""
        execution = self.admit_execution(retry=True)
        if execution is not None:
            await execution

    def revisit_receipt(self) -> None:
        """Reopen the latest durable receipt retained in this app session."""
        self._require_no_unresolved_import()
        self._state = revisit_latest_receipt(self._state)
        self.publish()

    async def refresh_view(self) -> None:
        """Deliver one owed Notes refresh when the attached route can take it."""
        refresh = self._refresh_after_settlement
        if not self._refresh_owed or refresh is None or self._closed:
            return
        self._refresh_owed = False
        try:
            result = refresh()
            if inspect.isawaitable(result):
                result = await result
            if result is False:
                self._refresh_owed = True
        except Exception:
            self._refresh_owed = True
            logger.debug("note_import_view_refresh_failed")

    def mark_notes_refresh_scheduled(self) -> None:
        """A visible Notes route already scheduled its usual list/tree refresh."""
        self._refresh_owed = False

    @property
    def notes_refresh_owed(self) -> bool:
        return self._refresh_owed

    def close_admission(self) -> None:
        """Fence commands and cooperatively stop an owned worker."""
        self._closed = True
        self.cancel_check()
        if self._attempt is not None:
            self._attempt.stop.set()

    async def shutdown(self) -> None:
        """Join accepted effects and finite reads before releasing authority."""
        self.close_admission()
        if self._drain is None:
            self._drain = asyncio.create_task(self._drain_owned())
        await join_owned(self._drain)

    async def _drain_owned(self) -> None:
        try:
            if self._execution is not None:
                await join_owned(self._execution)
            if self._reads:
                await asyncio.gather(*self._reads, return_exceptions=True)
        finally:
            self._execution = None
            self._publish_snapshot = self._refresh_after_settlement = None
            self._forget_approval()
            self._state = initial_note_import_snapshot()
