"""Controller tests against a recording lasting-sync runtime port."""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from inspect import signature
from types import SimpleNamespace

import pytest

from Tests.UI.background_signals import wait_for_signal
from tldw_chatbook.Library.library_notes_lasting_sync_state import (
    root_status_label,
    LastingSyncApplyBlocker,
    LastingSyncHistory,
    LastingSyncWriteReceipt,
)
from tldw_chatbook.Notes.note_import_discovery import ImportSelectionError
from tldw_chatbook.Notes.notes_sync_conflicts import (
    ConflictApplyResult,
    ConflictComparison,
    ConflictSelection,
    NotesSyncConflictChoice,
)
from tldw_chatbook.Notes.notes_sync_executor import NotesSyncExecutionResult
from tldw_chatbook.Notes.notes_sync_models import (
    NotesSyncAction,
    NotesSyncActionKind,
    NotesSyncOperationState,
)
from tldw_chatbook.Notes.notes_sync_reconciler import ReconciliationPlan
from tldw_chatbook.Notes.notes_sync_reconciler import (
    DeletionGroup,
    ReconciliationAttention,
    ReconciliationAttentionKind,
)
from tldw_chatbook.Notes.notes_sync_runtime import (
    NotesSyncControlResult,
    NotesSyncRootRuntimeSnapshot,
    NotesSyncRuntimeOwner,
    NotesSyncRuntimeSnapshot,
    RuntimeConflictHistoryRow,
    RuntimeConflictLabel,
    RuntimeConflictReceipt,
)
from tldw_chatbook.UI.Library_Modules.library_notes_sync_controller import (
    _ROOT_PAGE_SIZE,
    InertLastingSyncRuntime,
    LastingSyncRuntimePort,
    LibraryNotesSyncController,
)

# ``bootstrap_profile``: the controller reads settings through the guarded config
# loader, which refuses the per-test profile when this file runs on its own.
pytestmark = [pytest.mark.asyncio, pytest.mark.bootstrap_profile]
TOKEN = "b" * 64
TOKEN_2 = "c" * 64


async def test_runtime_snapshot_is_the_only_availability_source() -> None:
    assert "lasting_available" not in signature(LibraryNotesSyncController).parameters


async def test_history_reachability_has_no_transient_runtime_probe() -> None:
    assert not hasattr(LastingSyncRuntimePort, "conflict_history_available")
    assert not hasattr(InertLastingSyncRuntime, "conflict_history_available")
    assert not hasattr(NotesSyncRuntimeOwner, "conflict_history_available")


@dataclass
class _ImportController:
    calls: int = 0

    def begin_selection(self) -> None:
        self.calls += 1


class _Runtime:
    def __init__(self) -> None:
        self.calls: list[tuple[object, ...]] = []
        self.stale = False
        self.receipts: tuple[RuntimeConflictReceipt, ...] = ()
        self.history: dict[int, tuple[RuntimeConflictHistoryRow, ...]] = {}
        self.comparison_gate: asyncio.Event | None = None
        self.check_plan: ReconciliationPlan | None = None
        self.apply_result: ConflictApplyResult | None = None
        self.comparison_started = asyncio.Event()
        self.labels: tuple[RuntimeConflictLabel, ...] | None = None

    def snapshot(self) -> NotesSyncRuntimeSnapshot:
        return NotesSyncRuntimeSnapshot(
            "active",
            "sync_now",
            (NotesSyncRootRuntimeSnapshot("root-1", "up_to_date", "sync_now"),),
        )

    async def check_root(self, root_id: str) -> ReconciliationPlan:
        self.calls.append(("check_root", root_id))
        return self.check_plan or ReconciliationPlan(
            root_id=root_id,
            observation_token=TOKEN,
            safe_actions=(
                NotesSyncAction("act-1", NotesSyncActionKind.UPDATE_NOTE, "bind-1"),
            ),
            attention=(),
            skips=(),
            managed_placement_effects=(),
            deletion_groups=(),
        )

    async def abandon_setup(self, root_id: str) -> None:
        self.calls.append(("abandon_setup", root_id))

    async def request_sync_now(self, root_id: str) -> ReconciliationPlan:
        self.calls.append(("request_sync_now", root_id))
        return await self.check_root(root_id)

    async def resolve_cleanup(self, root_id: str, operation_id: str) -> object:
        self.calls.append(("resolve_cleanup", root_id, operation_id))
        return object()

    async def apply_reviewed(
        self,
        root_id: str,
        token: str,
        action_ids: tuple[str, ...],
        selections: tuple[ConflictSelection, ...] = (),
    ) -> ConflictApplyResult:
        self.calls.append(("apply_reviewed", root_id, token, action_ids, selections))
        if self.stale:
            raise ValueError("stale_review")
        if self.apply_result is not None:
            return self.apply_result
        result = NotesSyncExecutionResult(
            "operation-1",
            NotesSyncOperationState.COMPLETED,
            False,
        )
        fresh = ReconciliationPlan(
            root_id=root_id,
            observation_token=TOKEN_2,
            safe_actions=(),
            attention=(),
            skips=(),
            managed_placement_effects=(),
            deletion_groups=(),
        )
        return ConflictApplyResult((result,), 1, 0, 0, False, False, False, fresh)

    async def compare_conflict(
        self, root_id: str, token: str, binding_id: str
    ) -> ConflictComparison:
        self.calls.append(("compare_conflict", root_id, token, binding_id))
        self.comparison_started.set()
        if self.comparison_gate is not None:
            await self.comparison_gate.wait()
        return ConflictComparison(
            binding_id=binding_id,
            note_title="Note",
            relative_path="note.md",
            note_version=1,
            note_updated_at=None,
            file_modified_ns=2,
            note_character_count=4,
            note_line_count=1,
            file_character_count=4,
            file_line_count=1,
            diff="",
            input_elided=False,
            output_elided=False,
        )

    async def conflict_labels(
        self, root_id: str, token: str
    ) -> tuple[RuntimeConflictLabel, ...]:
        self.calls.append(("conflict_labels", root_id, token))
        if self.labels is not None:
            return self.labels
        plans = tuple(
            plan
            for plan in (
                self.check_plan,
                self.apply_result.fresh_plan if self.apply_result is not None else None,
            )
            if plan is not None and plan.observation_token == token
        )
        if not plans:
            return ()
        plan = plans[-1]
        return tuple(
            RuntimeConflictLabel(
                attention.binding_id,
                f"Title {attention.binding_id}",
                f"{attention.binding_id}.md",
            )
            for attention in plan.attention
            if attention.kind is ReconciliationAttentionKind.CONFLICT
            and attention.binding_id is not None
        )

    async def active_conflict_receipts(
        self, root_id: str
    ) -> tuple[RuntimeConflictReceipt, ...]:
        self.calls.append(("active_conflict_receipts", root_id))
        return self.receipts

    def dismiss_conflict_receipt(self, root_id: str, operation_id: str) -> None:
        self.calls.append(("dismiss_conflict_receipt", root_id, operation_id))
        self.receipts = tuple(
            receipt for receipt in self.receipts if receipt.operation_id != operation_id
        )

    async def undo_resolution(
        self, root_id: str, operation_id: str
    ) -> NotesSyncExecutionResult:
        self.calls.append(("undo_resolution", root_id, operation_id))
        self.receipts = tuple(
            receipt for receipt in self.receipts if receipt.operation_id != operation_id
        )
        return NotesSyncExecutionResult(
            "undo-operation-1",
            NotesSyncOperationState.COMPLETED,
            False,
        )

    async def resolution_history(
        self,
        root_id: str,
        *,
        limit: int = 100,
        offset: int = 0,
        now: int | None = None,
    ) -> tuple[RuntimeConflictHistoryRow, ...]:
        self.calls.append(("resolution_history", root_id, limit, offset))
        return self.history.get(offset, ())

    async def activate_root(
        self, root_id: str, authorization: object
    ) -> NotesSyncControlResult:
        self.calls.append(("activate_root", root_id, authorization))
        return NotesSyncControlResult(False, "needs_attention", "review_settings")

    async def pause_root(self, root_id: str) -> NotesSyncControlResult:
        self.calls.append(("pause_root", root_id))
        return NotesSyncControlResult(True, "paused", "resume_sync")

    async def resume_root(self, root_id: str) -> NotesSyncControlResult:
        self.calls.append(("resume_root", root_id))
        return NotesSyncControlResult(False, "needs_attention", "review_settings")

    async def retarget_root(self, root_id: str, target: str) -> NotesSyncControlResult:
        self.calls.append(("retarget_root", root_id, target))
        return NotesSyncControlResult(False, "needs_attention", "review_settings")

    async def disconnect_root(self, root_id: str, keep: bool) -> NotesSyncControlResult:
        self.calls.append(("disconnect_root", root_id, keep))
        return NotesSyncControlResult(False, "needs_attention", "review_settings")


def _conflict_plan(
    *,
    root_id: str = "root-1",
    token: str = TOKEN,
    bindings: tuple[str, ...] = ("bind-1",),
    safe: bool = False,
    page_size: int = 100,
) -> ReconciliationPlan:
    return ReconciliationPlan(
        root_id=root_id,
        observation_token=token,
        safe_actions=(
            (NotesSyncAction("act-1", NotesSyncActionKind.UPDATE_NOTE, "bind-safe"),)
            if safe
            else ()
        ),
        attention=tuple(
            ReconciliationAttention(
                ReconciliationAttentionKind.CONFLICT,
                "both_sides_changed",
                binding_id,
            )
            for binding_id in bindings
        ),
        skips=(),
        managed_placement_effects=(),
        deletion_groups=(),
        page_size=page_size,
    )


async def test_import_once_routes_exactly_once_to_existing_import_controller() -> None:
    runtime = _Runtime()
    importer = _ImportController()
    controller = LibraryNotesSyncController(
        runtime=runtime,
        import_controller=importer,
    )

    assert controller.choose_relationship("import_once") == "import"
    assert importer.calls == 1
    assert runtime.calls == []


async def test_refresh_after_runtime_start_updates_availability_and_candidates() -> (
    None
):
    runtime = _Runtime()
    current = NotesSyncRuntimeSnapshot("starting", "wait")
    runtime.snapshot = lambda: current
    controller = LibraryNotesSyncController(
        runtime=runtime,
        import_controller=_ImportController(),
    )
    assert controller.snapshot.lasting_available is False
    assert controller.snapshot.roots == ()

    current = NotesSyncRuntimeSnapshot(
        "active",
        "sync_now",
        (
            NotesSyncRootRuntimeSnapshot(
                "legacy-root-" + "a" * 40,
                "paused",
                "review_migration",
            ),
        ),
    )
    controller.refresh_roots()

    assert controller.snapshot.lasting_available is True
    assert controller.snapshot.roots[0].next_action == "review_migration"


async def test_check_and_apply_reviewed_use_observation_token_and_selected_actions() -> (
    None
):
    runtime = _Runtime()
    controller = LibraryNotesSyncController(
        runtime=runtime,
        import_controller=_ImportController(),
    )

    await controller.check_root("root-1")
    await controller.apply_reviewed("root-1", TOKEN)

    assert runtime.calls == [
        ("check_root", "root-1"),
        ("apply_reviewed", "root-1", TOKEN, ("act-1",), ()),
        ("active_conflict_receipts", "root-1"),
    ]
    assert controller.snapshot.phase == "receipt"
    assert "1 applied" in controller.snapshot.receipt_line


async def test_conflict_free_check_skips_the_second_authority_scan() -> None:
    runtime = _Runtime()
    controller = LibraryNotesSyncController(
        runtime=runtime,
        import_controller=_ImportController(),
    )

    await controller.check_root("root-1")

    assert [call[0] for call in runtime.calls].count("check_root") == 1
    assert not any(call[0] == "conflict_labels" for call in runtime.calls)


async def test_eligible_conflict_check_loads_labels_exactly_once() -> None:
    runtime = _Runtime()
    runtime.check_plan = _conflict_plan()
    controller = LibraryNotesSyncController(
        runtime=runtime,
        import_controller=_ImportController(),
    )

    await controller.check_root("root-1")

    assert [call[0] for call in runtime.calls].count("check_root") == 1
    assert [call[0] for call in runtime.calls].count("conflict_labels") == 1


async def test_no_change_only_review_cannot_apply_or_create_a_receipt() -> None:
    runtime = _Runtime()
    runtime.check_plan = ReconciliationPlan(
        root_id="root-1",
        observation_token=TOKEN,
        safe_actions=(
            NotesSyncAction("act-noop", NotesSyncActionKind.NO_CHANGE, "bind-1"),
        ),
        attention=(),
        skips=(),
        managed_placement_effects=(),
        deletion_groups=(),
    )
    controller = LibraryNotesSyncController(
        runtime=runtime,
        import_controller=_ImportController(),
    )

    await controller.check_root("root-1")
    await controller.apply_reviewed("root-1", TOKEN)

    assert controller.snapshot.review.can_apply is False
    assert controller.snapshot.phase == "review"
    assert controller.snapshot.receipts == ()
    assert not any(call[0] == "apply_reviewed" for call in runtime.calls)


async def test_move_file_only_review_never_crosses_the_manual_apply_boundary() -> None:
    runtime = _Runtime()
    runtime.check_plan = ReconciliationPlan(
        root_id="root-1",
        observation_token=TOKEN,
        safe_actions=(
            NotesSyncAction("act-move", NotesSyncActionKind.MOVE_FILE, "bind-1"),
        ),
        attention=(),
        skips=(),
        managed_placement_effects=(),
        deletion_groups=(),
    )
    controller = LibraryNotesSyncController(
        runtime=runtime,
        import_controller=_ImportController(),
    )

    await controller.check_root("root-1")
    await controller.apply_reviewed("root-1", TOKEN)

    assert controller.snapshot.review.can_apply is False
    assert controller.snapshot.phase == "review"
    assert controller.snapshot.receipts == ()
    assert "invalid review" not in controller.snapshot.status_line
    assert not any(call[0] == "apply_reviewed" for call in runtime.calls)


async def test_mixed_no_change_and_real_action_counts_only_the_real_action() -> None:
    runtime = _Runtime()
    plan = ReconciliationPlan(
        root_id="root-1",
        observation_token=TOKEN,
        safe_actions=(
            NotesSyncAction("act-noop", NotesSyncActionKind.NO_CHANGE, "bind-1"),
            NotesSyncAction("act-real", NotesSyncActionKind.UPDATE_NOTE, "bind-2"),
            NotesSyncAction("act-move", NotesSyncActionKind.MOVE_FILE, "bind-3"),
        ),
        attention=(),
        skips=(),
        managed_placement_effects=(),
        deletion_groups=(),
    )
    runtime.check_plan = plan
    runtime.apply_result = ConflictApplyResult(
        (
            NotesSyncExecutionResult(
                "operation-1", NotesSyncOperationState.COMPLETED, False
            ),
        ),
        1,
        0,
        0,
        False,
        False,
        False,
        replace(plan, observation_token=TOKEN_2, safe_actions=()),
    )
    controller = LibraryNotesSyncController(
        runtime=runtime,
        import_controller=_ImportController(),
    )

    await controller.check_root("root-1")
    await controller.apply_reviewed("root-1", TOKEN)

    apply = next(call for call in runtime.calls if call[0] == "apply_reviewed")
    assert apply[3] == ("act-noop", "act-real")
    assert controller.snapshot.receipt_line.startswith("1 applied")


async def test_migration_review_is_activation_typed_and_uses_activate_path() -> None:
    runtime = _Runtime()
    runtime.snapshot = lambda: NotesSyncRuntimeSnapshot(
        "active",
        "sync_now",
        (
            NotesSyncRootRuntimeSnapshot(
                "legacy-root-" + "a" * 40,
                "paused",
                "review_migration",
            ),
        ),
    )
    controller = LibraryNotesSyncController(
        runtime=runtime,
        import_controller=_ImportController(),
    )
    root_id = "legacy-root-" + "a" * 40

    await controller.check_migration(root_id)
    await controller.activate_root(root_id, TOKEN)

    assert controller.snapshot.review.activation is True
    assert runtime.calls == [
        ("check_root", root_id),
        ("activate_root", root_id, TOKEN),
    ]


@pytest.mark.parametrize("source", ("root", "migration"))
@pytest.mark.parametrize("outcome", ("exception", "malformed"))
async def test_failed_persisted_check_keeps_exact_retry_provenance(
    source: str, outcome: str
) -> None:
    runtime = _Runtime()
    attempts = 0

    async def check_root(root_id: str) -> ReconciliationPlan:
        nonlocal attempts
        attempts += 1
        runtime.calls.append(("check_root", root_id))
        if attempts == 1:
            if outcome == "exception":
                raise RuntimeError("check failed")
            return object()  # type: ignore[return-value]
        return ReconciliationPlan(
            root_id=root_id,
            observation_token=TOKEN,
            safe_actions=(),
            attention=(),
            skips=(),
            managed_placement_effects=(),
            deletion_groups=(),
        )

    runtime.check_root = check_root
    controller = LibraryNotesSyncController(
        runtime=runtime,
        import_controller=_ImportController(),
    )

    if source == "migration":
        await controller.check_migration("root-1")
    else:
        await controller.check_root("root-1")
    failed = controller.snapshot.review

    assert failed.root_id == "root-1"
    assert len(failed.observation_token) == 64
    assert failed.source == source
    assert failed.activation is (source == "migration")
    assert failed.stale is True

    accepted = await controller.recheck_review(
        failed.root_id, failed.observation_token, failed.source
    )

    assert accepted is True
    assert attempts == 2
    assert controller.snapshot.review.source == source
    assert controller.snapshot.review.activation is (source == "migration")


@pytest.mark.parametrize("source", ("root", "migration"))
async def test_older_failed_check_retry_cannot_retarget_newer_failure(
    source: str,
) -> None:
    runtime = _Runtime()

    async def fail(root_id: str) -> ReconciliationPlan:
        runtime.calls.append(("check_root", root_id))
        raise RuntimeError("check failed")

    runtime.check_root = fail
    controller = LibraryNotesSyncController(
        runtime=runtime,
        import_controller=_ImportController(),
    )
    check = (
        controller.check_migration if source == "migration" else controller.check_root
    )
    await check("root-1")
    old = controller.snapshot.review
    await check("root-1")
    current = controller.snapshot.review
    calls_before = tuple(runtime.calls)

    accepted = await controller.recheck_review(
        old.root_id, old.observation_token, old.source
    )

    assert current.observation_token != old.observation_token
    assert accepted is False
    assert tuple(runtime.calls) == calls_before


async def test_stale_review_returns_to_review_with_check_again_and_does_not_retry() -> (
    None
):
    runtime = _Runtime()
    controller = LibraryNotesSyncController(
        runtime=runtime,
        import_controller=_ImportController(),
    )
    await controller.check_root("root-1")
    runtime.stale = True

    await controller.apply_reviewed("root-1", TOKEN)

    assert controller.snapshot.phase == "review"
    assert controller.snapshot.review.stale is True
    assert controller.snapshot.review.next_action == "Check again"
    assert [call[0] for call in runtime.calls].count("apply_reviewed") == 1


async def test_stale_review_paging_cannot_restore_apply_eligibility() -> None:
    runtime = _Runtime()

    async def paged(root_id: str) -> ReconciliationPlan:
        return ReconciliationPlan(
            root_id=root_id,
            observation_token=TOKEN,
            safe_actions=tuple(
                NotesSyncAction(
                    f"act-{index}", NotesSyncActionKind.UPDATE_NOTE, f"bind-{index}"
                )
                for index in range(3)
            ),
            attention=(),
            skips=(),
            managed_placement_effects=(),
            deletion_groups=(),
            page_size=1,
        )

    runtime.check_root = paged
    controller = LibraryNotesSyncController(
        runtime=runtime,
        import_controller=_ImportController(),
    )
    await controller.check_root("root-1")
    runtime.stale = True
    await controller.apply_reviewed("root-1", TOKEN)

    controller.set_review_page(2)

    assert controller.snapshot.review.page == 2
    assert controller.snapshot.review.stale is True
    assert controller.snapshot.review.next_action == "Check again"


async def test_root_controls_are_explicit_and_disconnect_copy_promises_no_deletion() -> (
    None
):
    runtime = _Runtime()
    controller = LibraryNotesSyncController(
        runtime=runtime,
        import_controller=_ImportController(),
    )

    await controller.pause_root("root-1")
    await controller.retarget_root("root-1", "/tmp/new")
    await controller.disconnect_root("root-1", keep_folder_organization=True)

    assert runtime.calls[-3:] == [
        ("pause_root", "root-1"),
        ("retarget_root", "root-1", "/tmp/new"),
        ("disconnect_root", "root-1", True),
    ]
    assert "never deletes files or notes" in controller.snapshot.status_line


async def test_inert_controller_never_calls_activation() -> None:
    runtime = _Runtime()
    runtime.snapshot = lambda: NotesSyncRuntimeSnapshot(
        "awaiting_cutover", "finish_upgrade"
    )
    controller = LibraryNotesSyncController(
        runtime=runtime,
        import_controller=_ImportController(),
    )

    result = await controller.activate_root("root-1", TOKEN)

    assert result is False
    assert runtime.calls == []
    assert "unavailable" in controller.snapshot.status_line.casefold()


async def test_active_fake_publishes_activating_before_truthful_review_required_result() -> (
    None
):
    runtime = _Runtime()
    phases: list[str] = []
    controller = LibraryNotesSyncController(
        runtime=runtime,
        import_controller=_ImportController(),
        publish_snapshot=lambda snapshot: phases.append(snapshot.phase),
    )
    await controller.check_migration("root-1")
    phases.clear()

    accepted = await controller.activate_root("root-1", TOKEN)

    assert accepted is False
    assert "activating" in phases
    assert controller.snapshot.phase == "roots"
    assert "needs attention" in controller.snapshot.status_line.casefold()


async def test_activation_failure_is_bounded_redacted_and_leaves_activating_phase() -> (
    None
):
    runtime = _Runtime()

    async def fail(_root_id: str, _authorization: object) -> NotesSyncControlResult:
        raise RuntimeError("/Users/private/notes.md secret body")

    runtime.activate_root = fail
    controller = LibraryNotesSyncController(
        runtime=runtime,
        import_controller=_ImportController(),
    )
    await controller.check_migration("root-1")

    accepted = await controller.activate_root("root-1", TOKEN)

    assert accepted is False
    assert controller.snapshot.phase == "review"
    assert "failed" in controller.snapshot.status_line.casefold()
    assert "/Users" not in repr(controller.snapshot)
    assert "secret body" not in repr(controller.snapshot)


@pytest.mark.parametrize(
    ("source", "advice"),
    [("setup", "pick a smaller folder"), ("migration", "move out the ones added last")],
)
async def test_activation_names_the_limit_the_folder_went_over_since_the_check(
    source: str, advice: str
) -> None:
    """TASK-66197: activation walks the folder again and can be refused there."""
    runtime = _Runtime()

    async def fail(_root_id: str, _authorization: object) -> NotesSyncControlResult:
        raise ImportSelectionError("max_files_exceeded", "unused", limit=1_000)

    async def review_setup(_setup: object) -> ReconciliationPlan:
        return await runtime.check_root("root-1")

    runtime.review_setup = review_setup
    runtime.activate_root = fail
    controller = LibraryNotesSyncController(
        runtime=runtime,
        import_controller=_ImportController(),
    )
    if source == "setup":
        controller.set_setup("display_name", "Second")
        controller.set_setup("folder", "/unused")
        await controller.check_setup()
    else:
        await controller.check_migration("root-1")
    review = controller.snapshot.review
    assert review.source == source

    assert (
        await controller.activate_root(review.root_id, review.observation_token)
        is False
    )
    assert controller.snapshot.phase == "review"
    assert "(limit: 1,000)" in controller.snapshot.status_line
    assert advice in controller.snapshot.status_line
    assert "Check failed" not in controller.snapshot.status_line


async def test_activation_of_an_outdated_review_does_not_blame_the_check() -> None:
    """The bare code "stale_review" has copy, but it speaks of a Check."""
    runtime = _Runtime()

    async def fail(_root_id: str, _authorization: object) -> NotesSyncControlResult:
        raise RuntimeError("stale_review")

    runtime.activate_root = fail
    controller = LibraryNotesSyncController(
        runtime=runtime,
        import_controller=_ImportController(),
    )
    await controller.check_migration("root-1")
    await controller.activate_root("root-1", TOKEN)
    assert controller.snapshot.status_line == (
        "Activation failed. Review settings, then check again."
    )


@pytest.mark.parametrize(
    ("status", "next_action", "label", "action_label"),
    (
        ("active", "sync_now", "Active", "Check changes"),
        ("awaiting_cutover", "finish_upgrade", "Awaiting Cutover", "Finish upgrade"),
        ("up_to_date", "sync_now", "Up to date", "Check changes"),
        ("paused", "resume_sync", "Paused", "Resume"),
        ("offline", "reconnect_folder", "Offline", "Reconnect folder"),
        ("passive", "open_active_process", "another process", "Open active process"),
        ("failed", "review_changes", "Failed", "Review changes"),
        ("partial", "review_changes", "Partial", "Review changes"),
        ("stopped", "review_settings", "Stopped", "Review settings"),
        ("stopping", "wait", "Stopping", "Wait"),
    ),
)
async def test_root_status_projection_names_bounded_next_action(
    status: str, next_action: str, label: str, action_label: str
) -> None:
    runtime = _Runtime()
    runtime.snapshot = lambda: NotesSyncRuntimeSnapshot(
        "active",
        "sync_now",
        (NotesSyncRootRuntimeSnapshot("root:opaque.v1", status, next_action),),
    )

    controller = LibraryNotesSyncController(
        runtime=runtime,
        import_controller=_ImportController(),
    )

    root = controller.snapshot.roots[0]
    assert label in root.status_label
    assert root.next_action_label == action_label
    assert "/" not in repr(root)


async def test_healthy_root_status_says_when_it_was_confirmed() -> None:
    """TASK-32633 slice (N-03): no unqualified "✓ Up to date" over a live root.

    Until every note-write path signals lasting sync, the healthy label names
    the local wall-clock minute the runtime last confirmed it, read from the
    publication itself -- the paint never invents a time.
    """

    confirmed_at = time.time()
    runtime = _Runtime()
    runtime.snapshot = lambda: NotesSyncRuntimeSnapshot(
        "active",
        "sync_now",
        (
            NotesSyncRootRuntimeSnapshot(
                "root:opaque.v1", "up_to_date", "sync_now", published_at=confirmed_at
            ),
        ),
    )
    controller = LibraryNotesSyncController(
        runtime=runtime,
        import_controller=_ImportController(),
    )

    root = controller.snapshot.roots[0]
    local_minute = (
        datetime.fromtimestamp(confirmed_at, tz=UTC).astimezone().strftime("%H:%M")
    )
    assert root.status_label == f"✓ Up to date as of {local_minute}"
    # A publication without a time (a hand-built snapshot) still never claims
    # a time it does not have.
    runtime.snapshot = lambda: NotesSyncRuntimeSnapshot(
        "active",
        "sync_now",
        (NotesSyncRootRuntimeSnapshot("root:opaque.v1", "up_to_date", "sync_now"),),
    )
    controller.refresh_roots()
    assert controller.snapshot.roots[0].status_label == "✓ Up to date"
    # The qualifier belongs to the healthy label only.
    runtime.snapshot = lambda: NotesSyncRuntimeSnapshot(
        "active",
        "sync_now",
        (
            NotesSyncRootRuntimeSnapshot(
                "root:opaque.v1",
                "needs_attention",
                "review_changes",
                published_at=confirmed_at,
            ),
        ),
    )
    controller.refresh_roots()
    assert controller.snapshot.roots[0].status_label == "⚠ Needs attention"


async def test_a_healthy_root_without_a_watcher_is_projected_as_sync_stopped() -> None:
    """TASK-34000.50 (AC#2): no healthy label over a root nothing is watching.

    A root healed through Review or Recovery used to be published ``up_to_date``
    while no watcher ran for its lease. The runtime now reports the fact per
    root, read live (``NotesSyncRootRuntimeSnapshot.watching``), and the row
    wears the same "⚠ Sync stopped" the runtime-wide case wears, with Check
    changes -- which starts the watcher -- as the next action. Only the one
    reassuring label is rewritten; ``status`` and ``next_action`` still drive
    which controls the canvas offers.
    """

    confirmed_at = time.time()
    runtime = _Runtime()
    runtime.snapshot = lambda: NotesSyncRuntimeSnapshot(
        "active",
        "sync_now",
        (
            NotesSyncRootRuntimeSnapshot(
                "root:opaque.v1",
                "up_to_date",
                "sync_now",
                published_at=confirmed_at,
                watching=False,
            ),
        ),
    )
    controller = LibraryNotesSyncController(
        runtime=runtime,
        import_controller=_ImportController(),
    )

    row = controller.snapshot.roots[0]
    assert row.status_label == "⚠ Sync stopped"
    assert (row.status, row.next_action) == ("up_to_date", "sync_now")
    assert row.next_action_label == "Check changes"

    # The same publication, watched: the dated healthy label.
    runtime.snapshot = lambda: NotesSyncRuntimeSnapshot(
        "active",
        "sync_now",
        (
            NotesSyncRootRuntimeSnapshot(
                "root:opaque.v1",
                "up_to_date",
                "sync_now",
                published_at=confirmed_at,
                watching=True,
            ),
        ),
    )
    controller.refresh_roots()
    local_minute = (
        datetime.fromtimestamp(confirmed_at, tz=UTC).astimezone().strftime("%H:%M")
    )
    assert controller.snapshot.roots[0].status_label == (
        f"✓ Up to date as of {local_minute}"
    )

    # The fact qualifies the healthy label only: a held root unwatched says
    # what it already said, with its own next action.
    runtime.snapshot = lambda: NotesSyncRuntimeSnapshot(
        "active",
        "sync_now",
        (
            NotesSyncRootRuntimeSnapshot(
                "root:opaque.v1",
                "needs_attention",
                "resolve_cleanup",
                action_id="operation-1",
                published_at=confirmed_at,
                watching=False,
            ),
        ),
    )
    controller.refresh_roots()
    held = controller.snapshot.roots[0]
    assert held.status_label == "⚠ Needs attention"
    assert held.next_action_label == "Resolve recovery"

    # A runtime that is not active still outranks the per-root fact (round 3:
    # a just-reconciled root mid-startup reads "Starting", not "Sync stopped").
    runtime.snapshot = lambda: NotesSyncRuntimeSnapshot(
        "starting",
        "wait",
        (
            NotesSyncRootRuntimeSnapshot(
                "root:opaque.v1",
                "up_to_date",
                "sync_now",
                published_at=confirmed_at,
                watching=False,
            ),
        ),
    )
    controller.refresh_roots()
    assert controller.snapshot.roots[0].status_label == "◌ Starting"


def test_a_healthy_confirmation_from_another_day_carries_its_date() -> None:
    """Review Minor 3: a 26-hour-old "as of 08:25" must not read as today."""

    now = datetime(2026, 10, 4, 10, 30, tzinfo=UTC).astimezone()
    yesterday = now - timedelta(hours=26)
    label = root_status_label("up_to_date", yesterday.timestamp(), now=now)
    assert label == f"✓ Up to date as of {yesterday.strftime('%Y-%m-%d %H:%M')}"
    today = now - timedelta(minutes=3)
    assert root_status_label("up_to_date", today.timestamp(), now=now) == (
        f"✓ Up to date as of {today.strftime('%H:%M')}"
    )


async def test_runtime_failure_is_bounded_redacted_and_leaves_checking_phase() -> None:
    runtime = _Runtime()

    async def fail(_root_id: str):
        raise RuntimeError("/Users/private/notes.md secret body")

    runtime.check_root = fail
    controller = LibraryNotesSyncController(
        runtime=runtime,
        import_controller=_ImportController(),
    )

    await controller.check_root("root-1")

    assert controller.snapshot.phase == "review"
    assert controller.snapshot.review.next_action == "Check again"
    assert controller.snapshot.review.stale is True
    assert (
        controller.snapshot.review.apply_blocker is LastingSyncApplyBlocker.STALE_REVIEW
    )
    assert "failed" in controller.snapshot.status_line.casefold()
    assert "/Users" not in repr(controller.snapshot)
    assert "secret body" not in repr(controller.snapshot)


async def test_control_failure_publishes_explicit_bounded_recovery_action() -> None:
    runtime = _Runtime()

    async def fail(_root_id: str):
        raise RuntimeError("/private/root leaked")

    runtime.pause_root = fail
    controller = LibraryNotesSyncController(
        runtime=runtime,
        import_controller=_ImportController(),
    )

    await controller.pause_root("root-1")

    assert controller.snapshot.phase == "roots"
    # task-32545 AC#3: was "Review root status" -- an instruction to read a
    # row that had not changed. The line now says it plainly and names the
    # next action, and the row carries the same failure (task-32534 AC#1).
    # TASK-34000.30 (N-35, AC#5): no exception class name on either.
    assert controller.snapshot.status_line == (
        "Action failed — the cause wasn't recognized. Next: Check changes."
    )
    assert controller.snapshot.roots[0].failure == (
        "Action failed — the cause wasn't recognized"
    )
    # Fix round 1: the overlay owns the LABEL, never the status -- rewriting
    # `status` re-enabled controls the canvas blocks by status.
    assert controller.snapshot.roots[0].status == "up_to_date"
    assert controller.snapshot.roots[0].status_label == "⚠ Needs attention"
    assert "/private/root" not in controller.snapshot.status_line
    assert "/private/root" not in repr(controller.snapshot)


async def test_root_list_is_bounded_and_pageable_without_paths() -> None:
    runtime = _Runtime()
    runtime.snapshot = lambda: NotesSyncRuntimeSnapshot(
        "active",
        "sync_now",
        tuple(
            NotesSyncRootRuntimeSnapshot(f"root-{index}", "up_to_date", "sync_now")
            for index in range(25)
        ),
    )
    controller = LibraryNotesSyncController(
        runtime=runtime,
        import_controller=_ImportController(),
    )

    assert len(controller.snapshot.roots) == 20
    assert controller.snapshot.root_page_count == 2
    controller.set_root_page(2)
    assert len(controller.snapshot.roots) == 5
    assert controller.snapshot.root_page == 2


async def test_rejected_resume_is_not_reported_as_success() -> None:
    controller = LibraryNotesSyncController(
        runtime=_Runtime(),
        import_controller=_ImportController(),
    )

    await controller.resume_root("root-1")

    assert controller.snapshot.phase == "roots"
    assert "needs attention" in controller.snapshot.status_line.casefold()


async def test_controller_privately_applies_all_safe_actions_across_review_pages() -> (
    None
):
    runtime = _Runtime()

    async def many(root_id: str) -> ReconciliationPlan:
        return ReconciliationPlan(
            root_id=root_id,
            observation_token=TOKEN,
            safe_actions=tuple(
                NotesSyncAction(
                    f"act-{index}", NotesSyncActionKind.UPDATE_NOTE, f"bind-{index}"
                )
                for index in range(101)
            ),
            attention=(),
            skips=(),
            managed_placement_effects=(),
            deletion_groups=(),
            page_size=2,
        )

    runtime.check_root = many
    controller = LibraryNotesSyncController(
        runtime=runtime,
        import_controller=_ImportController(),
    )
    await controller.check_root("root-1")

    await controller.apply_reviewed("root-1", TOKEN)

    apply_call = next(call for call in runtime.calls if call[0] == "apply_reviewed")
    assert len(apply_call[3]) == 101
    assert len(repr(controller.snapshot)) < 1_000


async def test_manual_sync_now_and_operation_recovery_use_existing_runtime_methods() -> (
    None
):
    runtime = _Runtime()
    controller = LibraryNotesSyncController(
        runtime=runtime,
        import_controller=_ImportController(),
    )

    await controller.sync_now("root-1")
    await controller.resolve_cleanup("root-1", "operation-1")

    assert ("request_sync_now", "root-1") in runtime.calls
    assert ("resolve_cleanup", "root-1", "operation-1") in runtime.calls
    assert "Recovery finished" in controller.snapshot.status_line


async def test_not_configured_runtime_offers_lasting_setup() -> None:
    """TASK-21112: a boot-deferred runtime must still offer first-time setup."""

    runtime = _Runtime()
    runtime.snapshot = lambda: NotesSyncRuntimeSnapshot("not_configured", "none")
    controller = LibraryNotesSyncController(
        runtime=runtime,
        import_controller=_ImportController(),
    )

    assert controller.snapshot.lasting_available is True
    assert controller.snapshot.roots == ()
    assert controller.choose_relationship("keep_synced") == "configure"


async def test_not_configured_refresh_keeps_setup_available() -> None:
    runtime = _Runtime()
    current = NotesSyncRuntimeSnapshot("starting", "wait")
    runtime.snapshot = lambda: current
    controller = LibraryNotesSyncController(
        runtime=runtime,
        import_controller=_ImportController(),
    )
    assert controller.snapshot.lasting_available is False

    current = NotesSyncRuntimeSnapshot("not_configured", "none")
    controller.refresh_roots()

    assert controller.snapshot.lasting_available is True


async def test_configured_runtime_still_starting_is_not_offered_as_ready() -> None:
    """TASK-34000.71 AC#5: a profile WITH roots whose start is in flight.

    The lazy no-root fix must not be bought by widening the setup gate:
    "starting" stays outside ``_SETUP_READY_STATUSES``, so a configured
    user's in-flight boot start is reported honestly (not ready, with the
    not-ready copy on press), and the option is offered once it settles.
    """

    from tldw_chatbook.UI.Library_Modules.library_notes_sync_controller import (
        _SETUP_READY_STATUSES,
    )

    assert "starting" not in _SETUP_READY_STATUSES
    runtime = _Runtime()
    root = NotesSyncRootRuntimeSnapshot("root-" + "a" * 40, "up_to_date", "none")
    current = NotesSyncRuntimeSnapshot("starting", "wait", (root,))
    runtime.snapshot = lambda: current
    controller = LibraryNotesSyncController(
        runtime=runtime,
        import_controller=_ImportController(),
    )
    assert controller.snapshot.lasting_available is False
    assert controller.begin_add_from_files() is True
    assert controller.snapshot.lasting_available is False

    assert controller.choose_relationship("keep_synced") == "choose"
    assert controller.snapshot.phase == "choose"
    # The not-ready copy names the in-flight start: `_unavailable_copy` has
    # said "Preparing folder sync…" for a "starting" runtime since #3166
    # (e017592b44), which merged after this test and left it asserting the
    # generic not-ready line.
    assert controller.snapshot.status_line == "Preparing folder sync…"

    # The start settles: the next chooser re-reads it as ready.
    current = NotesSyncRuntimeSnapshot("active", "sync_now", (root,))
    assert controller.begin_add_from_files() is True
    assert controller.snapshot.lasting_available is True
    assert controller.choose_relationship("keep_synced") == "configure"


async def test_failed_runtime_start_shows_the_honest_copy_not_an_inert_option() -> (
    None
):
    """TASK-34000.71 AC#4: a start that FAILS is the TASK-21249 state, named."""

    runtime = _Runtime()
    runtime.snapshot = lambda: NotesSyncRuntimeSnapshot("failed", "review_settings")
    controller = LibraryNotesSyncController(
        runtime=runtime,
        import_controller=_ImportController(),
    )

    assert controller.snapshot.lasting_available is False
    assert controller.choose_relationship("keep_synced") == "choose"
    assert (
        controller.snapshot.status_line
        == "Lasting folder sync could not start. Review settings and restart."
    )


async def test_conflict_selection_stages_without_runtime_and_survives_paging() -> None:
    runtime = _Runtime()
    runtime.check_plan = _conflict_plan(bindings=("bind-1", "bind-2"), page_size=1)
    publications: list[str] = []
    controller = LibraryNotesSyncController(
        runtime=runtime,
        import_controller=_ImportController(),
        publish_snapshot=lambda snapshot: publications.append(snapshot.status_line),
    )
    await controller.check_root("root-1")
    calls_before = tuple(runtime.calls)
    publications.clear()

    controller.stage_attention_choice("root-1", TOKEN, "bind-1", "Keep both")

    assert tuple(runtime.calls) == calls_before
    assert publications == ["Choice staged. No changes yet."]
    assert controller.snapshot.review.rows[0].selected_choice is (
        NotesSyncConflictChoice.KEEP_BOTH
    )
    controller.set_review_page(2)
    assert controller.snapshot.review.rows[0].item_id == "bind-2"
    controller.set_review_page(1)
    assert controller.snapshot.review.rows[0].selected_label == "Selected: Keep both"


async def test_check_projects_exact_collapsed_labels() -> None:
    runtime = _Runtime()
    runtime.check_plan = _conflict_plan()
    runtime.labels = (
        RuntimeConflictLabel("bind-1", "Release note", "notes/release.md"),
    )
    runtime.history[0] = (
        RuntimeConflictHistoryRow(
            "operation-1",
            "Release note · notes/release.md",
            NotesSyncConflictChoice.KEEP_FILE,
            "completed",
            "2026-08-22T12:00:00+00:00",
            "2026-08-22T12:00:00+00:00",
            True,
        ),
    )
    controller = LibraryNotesSyncController(
        runtime=runtime, import_controller=_ImportController()
    )

    await controller.check_root("root-1")

    row = controller.snapshot.review.rows[0]
    assert (row.conflict_title, row.conflict_relative_path) == (
        "Release note",
        "notes/release.md",
    )
    assert ("conflict_labels", "root-1", TOKEN) in runtime.calls


async def test_failed_review_fact_projection_stays_read_only() -> None:
    runtime = _Runtime()
    runtime.check_plan = _conflict_plan()

    async def unavailable(*_args: object, **_kwargs: object):
        raise RuntimeError("unavailable")

    runtime.conflict_labels = unavailable
    controller = LibraryNotesSyncController(
        runtime=runtime, import_controller=_ImportController()
    )

    await controller.check_root("root-1")

    assert controller.snapshot.review.rows[0].conflict_title == ""
    assert not any(call[0] == "compare_conflict" for call in runtime.calls)


@pytest.mark.parametrize(
    "labels",
    (
        (),
        (
            RuntimeConflictLabel("bind-1", "One", "one.md"),
            RuntimeConflictLabel("bind-1", "Duplicate", "duplicate.md"),
        ),
    ),
)
async def test_incomplete_or_duplicate_labels_make_review_non_actionable(
    labels: tuple[RuntimeConflictLabel, ...],
) -> None:
    runtime = _Runtime()
    runtime.check_plan = _conflict_plan()
    runtime.labels = labels
    controller = LibraryNotesSyncController(
        runtime=runtime, import_controller=_ImportController()
    )

    await controller.check_root("root-1")

    assert controller.snapshot.review.stale is True
    assert controller.snapshot.review.can_apply is False
    assert controller.snapshot.review.rows[0].conflict_title == ""
    assert "unavailable" in controller.snapshot.status_line


async def test_selection_is_keyed_by_observation_token_kept_on_back_and_cleared_on_stale() -> (
    None
):
    """Rewritten 2026-10-29 (TASK-34000.40 fix round 1, review R0 M-6; was
    ``test_selection_is_keyed_by_observation_token_and_clears_on_stale_back_root_and_remount``,
    whose "back" arm had nothing staged): a choice is keyed by observation
    token, survives the review's back (``abandon_setup``) for the same token,
    is absent for a new token, and a stale apply forgets it.
    """
    runtime = _Runtime()
    runtime.check_plan = _conflict_plan()
    controller = LibraryNotesSyncController(
        runtime=runtime,
        import_controller=_ImportController(),
    )
    await controller.check_root("root-1")
    controller.stage_attention_choice("root-1", TOKEN, "bind-1", "Keep file")
    assert controller._selections == {  # noqa: SLF001 - token key is the contract
        (TOKEN, "bind-1"): NotesSyncConflictChoice.KEEP_FILE
    }

    # Back: kept for the same token, absent for a new one.
    await controller.abandon_setup()
    await controller.check_root("root-1")
    assert controller.snapshot.review.rows[0].selected_choice is (
        NotesSyncConflictChoice.KEEP_FILE
    )
    runtime.check_plan = _conflict_plan(token=TOKEN_2)
    await controller.check_root("root-1")
    assert controller.snapshot.review.rows[0].selected_choice is None

    # Stale apply: the folder moved on, so the root's choices are forgotten.
    controller.stage_attention_choice("root-1", TOKEN_2, "bind-1", "Keep note")
    runtime.stale = True
    await controller.apply_reviewed("root-1", TOKEN_2)
    assert controller.snapshot.review.stale is True
    assert controller.snapshot.review.rows[0].selected_choice is None
    runtime.stale = False
    runtime.check_plan = _conflict_plan()
    await controller.check_root("root-1")
    assert controller.snapshot.review.rows[0].selected_choice is None
    assert controller._selections == {}  # noqa: SLF001 - forgotten, not hidden

    remounted = LibraryNotesSyncController(
        runtime=runtime,
        import_controller=_ImportController(),
    )
    assert remounted.snapshot.review.rows == ()


async def test_comparison_return_and_page_change_release_only_comparison() -> None:
    runtime = _Runtime()
    runtime.check_plan = _conflict_plan(bindings=("bind-1", "bind-2"), page_size=1)
    controller = LibraryNotesSyncController(
        runtime=runtime,
        import_controller=_ImportController(),
    )
    await controller.check_root("root-1")
    controller.stage_attention_choice("root-1", TOKEN, "bind-1", "Keep file")

    await controller.show_conflict_comparison("root-1", TOKEN, "bind-1")
    assert controller.snapshot.comparison is not None
    controller.return_to_conflict_choices("root-1", TOKEN, "bind-1")
    assert controller.snapshot.comparison is None
    assert controller.snapshot.review.rows[0].selected_choice is (
        NotesSyncConflictChoice.KEEP_FILE
    )

    await controller.show_conflict_comparison("root-1", TOKEN, "bind-1")
    controller.set_review_page(2)
    assert controller.snapshot.comparison is None
    controller.set_review_page(1)
    assert controller.snapshot.review.rows[0].selected_choice is (
        NotesSyncConflictChoice.KEEP_FILE
    )


async def test_delayed_comparison_cannot_publish_after_controller_remount_invalidation() -> (
    None
):
    runtime = _Runtime()
    runtime.check_plan = _conflict_plan()
    first_started = asyncio.Event()
    second_started = asyncio.Event()
    release_first = asyncio.Event()
    release_second = asyncio.Event()
    comparison_calls = 0

    async def delayed(root_id: str, token: str, binding_id: str) -> ConflictComparison:
        nonlocal comparison_calls
        comparison_calls += 1
        call = comparison_calls
        (first_started if call == 1 else second_started).set()
        await (release_first if call == 1 else release_second).wait()
        value = await _Runtime().compare_conflict(root_id, token, binding_id)
        return ConflictComparison(
            binding_id=value.binding_id,
            note_title="Old" if call == 1 else "Fresh",
            relative_path=value.relative_path,
            note_version=value.note_version,
            note_updated_at=value.note_updated_at,
            file_modified_ns=value.file_modified_ns,
            note_character_count=value.note_character_count,
            note_line_count=value.note_line_count,
            file_character_count=value.file_character_count,
            file_line_count=value.file_line_count,
            diff=value.diff,
            input_elided=value.input_elided,
            output_elided=value.output_elided,
        )

    runtime.compare_conflict = delayed
    controller = LibraryNotesSyncController(
        runtime=runtime,
        import_controller=_ImportController(),
    )
    await controller.check_root("root-1")

    pending = asyncio.create_task(
        controller.show_conflict_comparison("root-1", TOKEN, "bind-1")
    )
    await wait_for_signal(first_started, what="first notes comparison start")
    controller.invalidate_for_remount()
    await controller.check_root("root-1")
    current = asyncio.create_task(
        controller.show_conflict_comparison("root-1", TOKEN, "bind-1")
    )
    await wait_for_signal(second_started, what="second notes comparison start")
    release_second.set()
    await current
    assert controller.snapshot.comparison is not None
    assert controller.snapshot.comparison.note_title == "Fresh"
    release_first.set()
    await pending

    assert controller.snapshot.comparison is not None
    assert controller.snapshot.comparison.note_title == "Fresh"


async def test_apply_sends_safe_ids_and_token_typed_conflict_choices() -> None:
    runtime = _Runtime()
    runtime.check_plan = _conflict_plan(safe=True)
    controller = LibraryNotesSyncController(
        runtime=runtime,
        import_controller=_ImportController(),
    )
    await controller.check_root("root-1")
    controller.stage_attention_choice("root-1", TOKEN, "bind-1", "Keep note")

    await controller.apply_reviewed("root-1", TOKEN)

    apply_call = next(call for call in runtime.calls if call[0] == "apply_reviewed")
    assert apply_call == (
        "apply_reviewed",
        "root-1",
        TOKEN,
        ("act-1",),
        (ConflictSelection("bind-1", NotesSyncConflictChoice.KEEP_NOTE),),
    )


async def test_terminal_subset_projects_receipts_fresh_review_and_one_status_update() -> (
    None
):
    runtime = _Runtime()
    runtime.check_plan = _conflict_plan(safe=True)
    result = NotesSyncExecutionResult(
        "operation-1", NotesSyncOperationState.COMPLETED, False
    )
    runtime.apply_result = ConflictApplyResult(
        (result, result),
        1,
        1,
        1,
        True,
        False,
        False,
        _conflict_plan(token=TOKEN_2),
    )
    runtime.receipts = (
        RuntimeConflictReceipt(
            "operation-1",
            "Note · note.md",
            NotesSyncConflictChoice.KEEP_FILE,
            "completed",
            True,
        ),
    )
    statuses: list[str] = []
    controller = LibraryNotesSyncController(
        runtime=runtime,
        import_controller=_ImportController(),
        publish_snapshot=lambda snapshot: statuses.append(snapshot.status_line),
    )
    await controller.check_root("root-1")
    controller.stage_attention_choice("root-1", TOKEN, "bind-1", "Keep file")
    statuses.clear()

    await controller.apply_reviewed("root-1", TOKEN)

    assert controller.snapshot.phase == "review"
    assert controller.snapshot.review.observation_token == TOKEN_2
    assert len(controller.snapshot.receipts) == 1
    assert statuses == [
        "Applying the reviewed changes…",
        "2 applied · 1 conflict remains.",
    ]
    assert controller.snapshot.conflict_focus_binding_id == "bind-1"


async def test_fresh_fact_failure_clears_applied_selection_and_comparison() -> None:
    runtime = _Runtime()
    runtime.check_plan = _conflict_plan()
    result = NotesSyncExecutionResult(
        "operation-1", NotesSyncOperationState.COMPLETED, False
    )
    runtime.apply_result = ConflictApplyResult(
        (result,),
        0,
        1,
        1,
        True,
        False,
        False,
        _conflict_plan(token=TOKEN_2),
    )

    async def labels(root_id: str, token: str) -> tuple[RuntimeConflictLabel, ...]:
        if token == TOKEN_2:
            raise RuntimeError("fresh labels unavailable")
        return (RuntimeConflictLabel("bind-1", "Note", "note.md"),)

    runtime.conflict_labels = labels
    controller = LibraryNotesSyncController(
        runtime=runtime, import_controller=_ImportController()
    )
    await controller.check_root("root-1")
    controller.stage_attention_choice("root-1", TOKEN, "bind-1", "Keep file")
    await controller.show_conflict_comparison("root-1", TOKEN, "bind-1")
    assert controller.snapshot.comparison is not None

    await controller.apply_reviewed("root-1", TOKEN)

    assert controller._selections == {}
    assert controller.snapshot.comparison is None
    assert controller.snapshot.review.stale is True
    assert controller.snapshot.review.can_apply is False


async def test_nonterminal_apply_routes_to_recovery_without_fresh_review() -> None:
    runtime = _Runtime()
    runtime.check_plan = _conflict_plan()
    # Rebuild through the executor's canonical choices rather than duplicating them.
    from tldw_chatbook.Notes.notes_sync_executor import NotesSyncRecoveryChoice

    attention = NotesSyncExecutionResult(
        "operation-1",
        NotesSyncOperationState.NEEDS_ATTENTION,
        True,
        "operation_failed",
        tuple(NotesSyncRecoveryChoice),
    )
    runtime.apply_result = ConflictApplyResult(
        (attention,), 0, 0, 1, True, False, True, None
    )
    controller = LibraryNotesSyncController(
        runtime=runtime,
        import_controller=_ImportController(),
    )
    await controller.check_root("root-1")
    controller.stage_attention_choice("root-1", TOKEN, "bind-1", "Keep file")

    await controller.apply_reviewed("root-1", TOKEN)

    assert controller.snapshot.phase == "roots"
    assert "recovery needs attention" in controller.snapshot.status_line


async def test_receipt_undo_dismiss_and_history_paging_use_fresh_runtime_projections() -> (
    None
):
    runtime = _Runtime()
    receipt = RuntimeConflictReceipt(
        "operation-1",
        "Note · note.md",
        NotesSyncConflictChoice.KEEP_BOTH,
        "completed",
        True,
    )
    runtime.receipts = (receipt,)
    runtime.history[0] = (
        RuntimeConflictHistoryRow(
            "operation-1",
            "Note · note.md",
            NotesSyncConflictChoice.KEEP_BOTH,
            "completed",
            "2026-08-22T12:00:00+00:00",
            "2026-08-22T12:00:00+00:00",
            True,
        ),
    )
    runtime.history[100] = (
        RuntimeConflictHistoryRow(
            "operation-2",
            "Other · other.md",
            NotesSyncConflictChoice.KEEP_NOTE,
            "completed",
            "2026-08-21T12:00:00+00:00",
            "2026-08-21T12:00:00+00:00",
            False,
            "Undo expired",
        ),
    )
    controller = LibraryNotesSyncController(
        runtime=runtime,
        import_controller=_ImportController(),
    )

    await controller.check_root("root-1")
    await controller.refresh_conflict_receipts("root-1")
    assert controller.snapshot.receipts[0].operation_id == "operation-1"
    await controller.dismiss_conflict_receipt("root-1", TOKEN, "operation-1")
    assert controller.snapshot.receipts == ()

    runtime.receipts = (receipt,)
    await controller.refresh_conflict_receipts("root-1")
    await controller.undo_conflict_resolution("root-1", TOKEN, "operation-1")
    assert controller.snapshot.receipts == ()
    assert ("undo_resolution", "root-1", "operation-1") in runtime.calls

    await controller.show_resolution_history("root-1", page=1)
    assert controller.snapshot.phase == "history"
    assert controller.snapshot.history.rows[0].operation_id == "operation-1"
    await controller.show_resolution_history("root-1", page=2)
    assert controller.snapshot.history.page == 2
    assert controller.snapshot.history.rows[0].operation_id == "operation-2"
    assert ("resolution_history", "root-1", 100, 100) in runtime.calls


def _receipt(operation_id: str, label: str) -> RuntimeConflictReceipt:
    return RuntimeConflictReceipt(
        operation_id,
        label,
        NotesSyncConflictChoice.KEEP_FILE,
        "completed",
        True,
    )


def _history_row(
    operation_id: str,
    label: str,
    *,
    state: str = "completed",
    undo_available: bool = True,
    undo_reason: str | None = None,
) -> RuntimeConflictHistoryRow:
    return RuntimeConflictHistoryRow(
        operation_id,
        label,
        NotesSyncConflictChoice.KEEP_FILE,
        state,
        "2026-08-22T12:00:00+00:00",
        "2026-08-22T12:00:00+00:00",
        undo_available,
        undo_reason,
    )


async def test_root_switch_clears_and_fences_delayed_receipt_and_history_results() -> (
    None
):
    runtime = _Runtime()
    runtime.receipts = (_receipt("operation-old", "Old root"),)
    runtime.history[0] = (_history_row("operation-old", "Old root"),)
    controller = LibraryNotesSyncController(
        runtime=runtime,
        import_controller=_ImportController(),
    )
    await controller.refresh_conflict_receipts("root-1")
    await controller.show_resolution_history("root-1")
    assert controller.snapshot.receipts
    assert controller.snapshot.history.rows

    receipt_started = {root: asyncio.Event() for root in ("root-1", "root-2")}
    history_started = {root: asyncio.Event() for root in ("root-1", "root-2")}
    receipt_release = {root: asyncio.Event() for root in ("root-1", "root-2")}
    history_release = {root: asyncio.Event() for root in ("root-1", "root-2")}

    async def delayed_receipts(root_id: str) -> tuple[RuntimeConflictReceipt, ...]:
        receipt_started[root_id].set()
        await receipt_release[root_id].wait()
        return (_receipt(f"operation-{root_id}", root_id),)

    async def delayed_history(
        root_id: str,
        *,
        limit: int = 100,
        offset: int = 0,
        now: int | None = None,
    ) -> tuple[RuntimeConflictHistoryRow, ...]:
        history_started[root_id].set()
        await history_release[root_id].wait()
        return (_history_row(f"operation-{root_id}", root_id),)

    runtime.active_conflict_receipts = delayed_receipts
    runtime.resolution_history = delayed_history
    old_receipts = asyncio.create_task(controller.refresh_conflict_receipts("root-1"))
    old_history = asyncio.create_task(controller.show_resolution_history("root-1"))
    await receipt_started["root-1"].wait()
    await history_started["root-1"].wait()

    runtime.check_plan = _conflict_plan(root_id="root-2")
    await controller.check_root("root-2")
    assert controller.snapshot.receipts == ()
    assert controller.snapshot.history.rows == ()

    new_receipts = asyncio.create_task(controller.refresh_conflict_receipts("root-2"))
    new_history = asyncio.create_task(controller.show_resolution_history("root-2"))
    await receipt_started["root-2"].wait()
    await history_started["root-2"].wait()
    receipt_release["root-2"].set()
    history_release["root-2"].set()
    await asyncio.gather(new_receipts, new_history)

    receipt_release["root-1"].set()
    history_release["root-1"].set()
    await asyncio.gather(old_receipts, old_history)
    assert controller.snapshot.receipts[0].item_label == "root-2"
    assert controller.snapshot.history.root_id == "root-2"
    assert controller.snapshot.history.rows[0].item_label == "root-2"


async def test_remount_and_history_page_generations_reject_out_of_order_results() -> (
    None
):
    runtime = _Runtime()
    controller = LibraryNotesSyncController(
        runtime=runtime,
        import_controller=_ImportController(),
    )
    started = [asyncio.Event() for _ in range(4)]
    release = [asyncio.Event() for _ in range(4)]
    calls = 0

    async def delayed_history(
        root_id: str,
        *,
        limit: int = 100,
        offset: int = 0,
        now: int | None = None,
    ) -> tuple[RuntimeConflictHistoryRow, ...]:
        nonlocal calls
        if limit == 1:
            return ()
        call = calls
        calls += 1
        started[call].set()
        await release[call].wait()
        return (_history_row(f"operation-{call}", f"page-{offset // 100 + 1}"),)

    runtime.resolution_history = delayed_history
    page_one = asyncio.create_task(controller.show_resolution_history("root-1", page=1))
    await started[0].wait()
    page_two = asyncio.create_task(controller.show_resolution_history("root-1", page=2))
    await started[1].wait()
    release[1].set()
    await page_two
    release[0].set()
    await page_one
    assert controller.snapshot.history.page == 2
    assert controller.snapshot.history.rows[0].item_label == "page-2"

    old = asyncio.create_task(controller.show_resolution_history("root-1", page=2))
    await started[2].wait()
    controller.invalidate_for_remount()
    fresh = asyncio.create_task(controller.show_resolution_history("root-1", page=2))
    await started[3].wait()
    release[3].set()
    await fresh
    release[2].set()
    await old
    assert controller.snapshot.history.rows[0].operation_id == "operation-3"


async def test_remount_generation_rejects_stale_same_root_receipt_completion() -> None:
    runtime = _Runtime()
    controller = LibraryNotesSyncController(
        runtime=runtime,
        import_controller=_ImportController(),
    )
    started = [asyncio.Event(), asyncio.Event()]
    release = [asyncio.Event(), asyncio.Event()]
    calls = 0

    async def delayed_receipts(root_id: str) -> tuple[RuntimeConflictReceipt, ...]:
        nonlocal calls
        call = calls
        calls += 1
        started[call].set()
        await release[call].wait()
        return (_receipt(f"operation-{call}", "Old" if call == 0 else "Fresh"),)

    runtime.active_conflict_receipts = delayed_receipts
    old = asyncio.create_task(controller.refresh_conflict_receipts("root-1"))
    await started[0].wait()
    controller.invalidate_for_remount()
    fresh = asyncio.create_task(controller.refresh_conflict_receipts("root-1"))
    await started[1].wait()
    release[1].set()
    await fresh
    release[0].set()
    await old

    assert controller.snapshot.receipts[0].item_label == "Fresh"


async def test_completed_undo_refreshes_open_history_once_and_nonterminal_recovers() -> (
    None
):
    runtime = _Runtime()
    runtime.receipts = (_receipt("operation-1", "Note"),)
    runtime.history[0] = (_history_row("operation-1", "Note"),)
    statuses: list[str] = []
    controller = LibraryNotesSyncController(
        runtime=runtime,
        import_controller=_ImportController(),
        publish_snapshot=lambda snapshot: statuses.append(snapshot.status_line),
    )
    await controller.check_root("root-1")
    await controller.refresh_conflict_receipts("root-1")
    await controller.show_resolution_history("root-1", page=1)

    async def completed_undo(
        root_id: str, operation_id: str
    ) -> NotesSyncExecutionResult:
        runtime.receipts = ()
        runtime.history[0] = (
            _history_row(
                operation_id,
                "Note",
                state="undone",
                undo_available=False,
                undo_reason="Undone",
            ),
        )
        return NotesSyncExecutionResult(
            "undo-operation-1", NotesSyncOperationState.COMPLETED, False
        )

    runtime.undo_resolution = completed_undo
    statuses.clear()
    await controller.undo_conflict_resolution(
        "root-1", TOKEN, "operation-1", history_page=1
    )
    assert statuses == [
        "Working on the folder…",
        "Undo finished. Check changes before applying again.",
    ]
    assert controller.snapshot.phase == "history"
    assert controller.snapshot.history.rows[0].state == "undone"
    assert controller.snapshot.receipts == ()

    runtime.receipts = (_receipt("operation-1", "Note"),)
    runtime.history[0] = (_history_row("operation-1", "Note"),)
    await controller.refresh_conflict_receipts("root-1")
    await controller.show_resolution_history("root-1", page=1)

    from tldw_chatbook.Notes.notes_sync_executor import NotesSyncRecoveryChoice

    async def nonterminal_undo(
        root_id: str, operation_id: str
    ) -> NotesSyncExecutionResult:
        return NotesSyncExecutionResult(
            "undo-operation-2",
            NotesSyncOperationState.NEEDS_ATTENTION,
            True,
            "operation_failed",
            tuple(NotesSyncRecoveryChoice),
        )

    runtime.undo_resolution = nonterminal_undo
    statuses.clear()
    await controller.undo_conflict_resolution(
        "root-1", TOKEN, "operation-1", history_page=1
    )
    assert controller.snapshot.phase == "roots"
    assert "recovery needs attention" in controller.snapshot.status_line.casefold()
    assert "Undo finished" not in controller.snapshot.status_line
    assert statuses == ["Working on the folder…", controller.snapshot.status_line]

    runtime.receipts = (_receipt("operation-1", "Note"),)
    runtime.history[0] = (_history_row("operation-1", "Note"),)
    await controller.check_root("root-1")
    await controller.refresh_conflict_receipts("root-1")
    await controller.show_resolution_history("root-1", page=1)

    async def intermediate_undo(
        root_id: str, operation_id: str
    ) -> NotesSyncExecutionResult:
        return NotesSyncExecutionResult(
            "undo-operation-3", NotesSyncOperationState.VERIFIED, False
        )

    runtime.undo_resolution = intermediate_undo
    statuses.clear()
    await controller.undo_conflict_resolution(
        "root-1", TOKEN, "operation-1", history_page=1
    )
    assert controller.snapshot.phase == "roots"
    assert "recovery needs attention" in controller.snapshot.status_line.casefold()
    assert "Undo finished" not in controller.snapshot.status_line
    assert statuses == ["Working on the folder…", controller.snapshot.status_line]


async def test_delayed_completed_undo_cannot_overwrite_newer_history_page() -> None:
    runtime = _Runtime()
    runtime.receipts = (_receipt("operation-1", "Page one"),)
    runtime.history[0] = (_history_row("operation-1", "Page one"),)
    statuses: list[str] = []
    controller = LibraryNotesSyncController(
        runtime=runtime,
        import_controller=_ImportController(),
        publish_snapshot=lambda snapshot: statuses.append(snapshot.status_line),
    )
    await controller.check_root("root-1")
    await controller.refresh_conflict_receipts("root-1")
    await controller.show_resolution_history("root-1", page=1)
    refresh_started = asyncio.Event()
    release_refresh = asyncio.Event()

    async def completed_undo(
        root_id: str, operation_id: str
    ) -> NotesSyncExecutionResult:
        runtime.receipts = ()
        return NotesSyncExecutionResult(
            "undo-operation-1", NotesSyncOperationState.COMPLETED, False
        )

    async def delayed_history(
        root_id: str,
        *,
        limit: int = 100,
        offset: int = 0,
        now: int | None = None,
    ) -> tuple[RuntimeConflictHistoryRow, ...]:
        if offset == 0:
            refresh_started.set()
            await release_refresh.wait()
            return (_history_row("operation-stale", "Stale page one"),)
        return (_history_row("operation-current", "Page two"),)

    runtime.undo_resolution = completed_undo
    runtime.resolution_history = delayed_history
    pending = asyncio.create_task(
        controller.undo_conflict_resolution(
            "root-1", TOKEN, "operation-1", history_page=1
        )
    )
    await wait_for_signal(refresh_started, what="notes receipt refresh start")
    await controller.show_resolution_history("root-1", page=2)
    assert controller.snapshot.receipts[0].operation_id == "operation-1"
    statuses.clear()
    release_refresh.set()
    await pending

    assert controller.snapshot.history.page == 2
    assert controller.snapshot.history.rows[0].operation_id == "operation-current"
    assert controller.snapshot.receipts == ()
    assert controller.snapshot.status_line == "Resolution history loaded."
    assert statuses == ["Resolution history loaded."]


async def test_history_page_bounds_reject_before_runtime_call() -> None:
    runtime = _Runtime()
    controller = LibraryNotesSyncController(
        runtime=runtime,
        import_controller=_ImportController(),
    )
    largest_page = ((2**63 - 1) // 100) + 1

    for invalid in (True, largest_page + 1, 10**100):
        with pytest.raises(ValueError, match="history page|SQLite"):
            await controller.show_resolution_history("root-1", page=invalid)
    assert not any(call[0] == "resolution_history" for call in runtime.calls)


async def test_out_of_order_root_checks_and_remounted_error_publish_nothing_stale() -> (
    None
):
    runtime = _Runtime()
    started = {root: asyncio.Event() for root in ("root-1", "root-2")}
    release = {root: asyncio.Event() for root in ("root-1", "root-2")}

    async def delayed_check(root_id: str) -> ReconciliationPlan:
        started[root_id].set()
        await release[root_id].wait()
        return _conflict_plan(
            root_id=root_id,
            token=TOKEN if root_id == "root-1" else TOKEN_2,
        )

    runtime.check_root = delayed_check
    published: list[object] = []
    controller = LibraryNotesSyncController(
        runtime=runtime,
        import_controller=_ImportController(),
        publish_snapshot=published.append,
    )
    first = asyncio.create_task(controller.check_root("root-1"))
    await started["root-1"].wait()
    second = asyncio.create_task(controller.check_root("root-2"))
    await started["root-2"].wait()
    release["root-2"].set()
    await second
    count = len(published)
    release["root-1"].set()
    await first
    assert len(published) == count
    assert controller.snapshot.review.root_id == "root-2"
    assert controller.snapshot.review.observation_token == TOKEN_2

    error_started = asyncio.Event()
    release_error = asyncio.Event()

    async def delayed_error(root_id: str) -> ReconciliationPlan:
        error_started.set()
        await release_error.wait()
        raise RuntimeError("old failure")

    runtime.check_root = delayed_error
    pending = asyncio.create_task(controller.check_root("root-2"))
    await wait_for_signal(error_started, what="notes root error check start")
    controller.invalidate_for_remount()
    count = len(published)
    release_error.set()
    await pending
    assert len(published) == count


async def test_superseded_review_labels_cannot_clobber_new_root_projection() -> None:
    runtime = _Runtime()
    facts_started = asyncio.Event()
    release_facts = asyncio.Event()

    async def check(root_id: str) -> ReconciliationPlan:
        return _conflict_plan(
            root_id=root_id,
            token=TOKEN if root_id == "root-1" else TOKEN_2,
        )

    async def labels(root_id: str, token: str) -> tuple[RuntimeConflictLabel, ...]:
        if root_id == "root-1":
            facts_started.set()
            await release_facts.wait()
        return (RuntimeConflictLabel("bind-1", root_id, f"{token}.md"),)

    runtime.check_root = check
    runtime.conflict_labels = labels
    published: list[object] = []
    controller = LibraryNotesSyncController(
        runtime=runtime,
        import_controller=_ImportController(),
        publish_snapshot=published.append,
    )

    old = asyncio.create_task(controller.check_root("root-1"))
    await wait_for_signal(facts_started, what="notes review facts start")
    await controller.check_root("root-2")
    expected = controller.snapshot
    expected_plan = controller._review_plan
    expected_labels = controller._review_labels.copy()
    count = len(published)

    release_facts.set()
    await old

    assert controller.snapshot == expected
    assert controller._review_plan is expected_plan
    assert controller._review_labels == expected_labels
    assert controller._projection_root_id == "root-2"
    assert len(published) == count


async def test_superseded_same_root_review_facts_keep_newer_token() -> None:
    runtime = _Runtime()
    labels_started = asyncio.Event()
    release_labels = asyncio.Event()
    check_count = 0

    async def check(root_id: str) -> ReconciliationPlan:
        nonlocal check_count
        check_count += 1
        return _conflict_plan(token=TOKEN if check_count == 1 else TOKEN_2)

    async def labels(root_id: str, token: str) -> tuple[RuntimeConflictLabel, ...]:
        if token == TOKEN:
            labels_started.set()
            await release_labels.wait()
        return (RuntimeConflictLabel("bind-1", token, "note.md"),)

    runtime.check_root = check
    runtime.conflict_labels = labels
    controller = LibraryNotesSyncController(
        runtime=runtime, import_controller=_ImportController()
    )

    old = asyncio.create_task(controller.check_root("root-1"))
    await wait_for_signal(labels_started, what="notes review labels start")
    await controller.check_root("root-1")
    expected = controller.snapshot
    release_labels.set()
    await old

    assert controller.snapshot == expected
    assert controller.snapshot.review.observation_token == TOKEN_2
    assert controller._review_plan is not None
    assert controller._review_plan.observation_token == TOKEN_2


async def test_remount_fences_delayed_review_facts_without_publication() -> None:
    runtime = _Runtime()
    runtime.check_plan = _conflict_plan()
    labels_started = asyncio.Event()
    release_labels = asyncio.Event()

    async def delayed_labels(
        root_id: str, token: str
    ) -> tuple[RuntimeConflictLabel, ...]:
        labels_started.set()
        await release_labels.wait()
        return (RuntimeConflictLabel("bind-1", "Note", "note.md"),)

    runtime.conflict_labels = delayed_labels
    published: list[object] = []
    controller = LibraryNotesSyncController(
        runtime=runtime,
        import_controller=_ImportController(),
        publish_snapshot=published.append,
    )
    pending = asyncio.create_task(controller.check_root("root-1"))
    await wait_for_signal(labels_started, what="remounted notes review labels start")
    controller.invalidate_for_remount()
    expected = controller.snapshot
    count = len(published)

    release_labels.set()
    await pending

    assert controller.snapshot == expected
    assert controller._projection_root_id is None
    assert controller._review_plan is None
    assert controller._review_labels == {}
    assert len(published) == count


async def test_failed_superseded_review_facts_publish_nothing() -> None:
    runtime = _Runtime()
    labels_started = asyncio.Event()
    release_labels = asyncio.Event()

    async def check(root_id: str) -> ReconciliationPlan:
        return _conflict_plan(
            root_id=root_id,
            token=TOKEN if root_id == "root-1" else TOKEN_2,
        )

    async def labels(root_id: str, token: str) -> tuple[RuntimeConflictLabel, ...]:
        if root_id == "root-1":
            labels_started.set()
            await release_labels.wait()
            raise RuntimeError("old labels unavailable")
        return (RuntimeConflictLabel("bind-1", "Current", "current.md"),)

    runtime.check_root = check
    runtime.conflict_labels = labels
    published: list[object] = []
    controller = LibraryNotesSyncController(
        runtime=runtime,
        import_controller=_ImportController(),
        publish_snapshot=published.append,
    )
    old = asyncio.create_task(controller.check_root("root-1"))
    await wait_for_signal(labels_started, what="failed notes review labels start")
    await controller.check_root("root-2")
    expected = controller.snapshot
    count = len(published)

    release_labels.set()
    await old

    assert controller.snapshot == expected
    assert controller._review_plan is not None
    assert controller._review_plan.root_id == "root-2"
    assert len(published) == count


async def test_same_root_receipt_refresh_does_not_drop_apply_or_undo_result() -> None:
    runtime = _Runtime()
    runtime.check_plan = _conflict_plan()
    controller = LibraryNotesSyncController(
        runtime=runtime,
        import_controller=_ImportController(),
    )
    await controller.check_root("root-1")
    controller.stage_attention_choice("root-1", TOKEN, "bind-1", "Keep file")
    apply_started = asyncio.Event()
    release_apply = asyncio.Event()
    original_apply = runtime.apply_reviewed

    async def delayed_apply(*args, **kwargs) -> ConflictApplyResult:
        apply_started.set()
        await release_apply.wait()
        return await original_apply(*args, **kwargs)

    runtime.apply_reviewed = delayed_apply
    pending_apply = asyncio.create_task(controller.apply_reviewed("root-1", TOKEN))
    await wait_for_signal(apply_started, what="notes sync apply start")
    await controller.refresh_conflict_receipts("root-1")
    release_apply.set()
    await pending_apply
    assert controller.snapshot.phase == "receipt"
    assert "no conflicts remain" in controller.snapshot.status_line

    receipt = _receipt("operation-1", "Note")
    runtime.receipts = (receipt,)
    await controller.refresh_conflict_receipts("root-1")
    undo_started = asyncio.Event()
    release_undo = asyncio.Event()

    async def delayed_undo(root_id: str, operation_id: str) -> NotesSyncExecutionResult:
        undo_started.set()
        await release_undo.wait()
        runtime.receipts = ()
        return NotesSyncExecutionResult(
            "undo-operation-1", NotesSyncOperationState.COMPLETED, False
        )

    runtime.undo_resolution = delayed_undo
    pending_undo = asyncio.create_task(
        controller.undo_conflict_resolution("root-1", TOKEN_2, "operation-1")
    )
    await wait_for_signal(undo_started, what="notes sync undo start")
    await controller.refresh_conflict_receipts("root-1")
    release_undo.set()
    await pending_undo
    assert controller.snapshot.receipts == ()
    assert controller.snapshot.status_line.startswith("Undo finished")


async def test_new_same_root_check_supersedes_older_apply_view() -> None:
    runtime = _Runtime()
    runtime.check_plan = _conflict_plan()
    controller = LibraryNotesSyncController(
        runtime=runtime,
        import_controller=_ImportController(),
    )
    await controller.check_root("root-1")
    controller.stage_attention_choice("root-1", TOKEN, "bind-1", "Keep file")
    started = asyncio.Event()
    release = asyncio.Event()
    original_apply = runtime.apply_reviewed

    async def delayed_apply(*args, **kwargs) -> ConflictApplyResult:
        started.set()
        await release.wait()
        return await original_apply(*args, **kwargs)

    runtime.apply_reviewed = delayed_apply
    pending = asyncio.create_task(controller.apply_reviewed("root-1", TOKEN))
    await wait_for_signal(started, what="older notes apply start")
    runtime.check_plan = _conflict_plan(token=TOKEN_2)
    await controller.check_root("root-1")
    release.set()
    await pending

    assert controller.snapshot.phase == "review"
    assert controller.snapshot.review.observation_token == TOKEN_2


async def test_successful_mutations_use_safe_local_fallback_when_receipts_fail() -> (
    None
):
    runtime = _Runtime()
    runtime.check_plan = _conflict_plan()
    statuses: list[str] = []
    controller = LibraryNotesSyncController(
        runtime=runtime,
        import_controller=_ImportController(),
        publish_snapshot=lambda snapshot: statuses.append(snapshot.status_line),
    )
    await controller.check_root("root-1")
    controller.stage_attention_choice("root-1", TOKEN, "bind-1", "Keep file")

    async def receipt_failure(root_id: str) -> tuple[RuntimeConflictReceipt, ...]:
        raise RuntimeError("projection unavailable")

    runtime.active_conflict_receipts = receipt_failure
    statuses.clear()
    await controller.apply_reviewed("root-1", TOKEN)
    assert controller.snapshot.receipts_unavailable is True
    assert "receipt" in controller.snapshot.status_line.casefold()
    assert statuses == [
        "Applying the reviewed changes…",
        controller.snapshot.status_line,
    ]

    runtime = _Runtime()
    runtime.receipts = (_receipt("operation-1", "Note"),)
    runtime.history[0] = (_history_row("operation-1", "Note"),)
    statuses = []
    controller = LibraryNotesSyncController(
        runtime=runtime,
        import_controller=_ImportController(),
        publish_snapshot=lambda snapshot: statuses.append(snapshot.status_line),
    )
    await controller.check_root("root-1")
    await controller.refresh_conflict_receipts("root-1")
    await controller.show_resolution_history("root-1")
    history_before_dismiss = controller.snapshot.history
    controller.return_from_resolution_history("root-1", TOKEN, 1)
    runtime.active_conflict_receipts = receipt_failure
    statuses.clear()
    await controller.dismiss_conflict_receipt("root-1", TOKEN, "operation-1")
    assert controller.snapshot.receipts == ()
    assert controller.snapshot.receipts_unavailable is True
    assert controller.snapshot.history == history_before_dismiss
    assert controller.snapshot.history.rows[0].undo_available is True
    assert statuses == [controller.snapshot.status_line]

    await controller.show_resolution_history("root-1")
    assert controller.snapshot.history.rows[0].undo_available is True

    runtime.receipts = (_receipt("operation-1", "Note"),)

    async def receipt_success(root_id: str) -> tuple[RuntimeConflictReceipt, ...]:
        return runtime.receipts

    runtime.active_conflict_receipts = receipt_success
    await controller.refresh_conflict_receipts("root-1")
    runtime.active_conflict_receipts = receipt_failure
    statuses.clear()
    await controller.undo_conflict_resolution(
        "root-1", TOKEN, "operation-1", history_page=1
    )
    assert controller.snapshot.receipts == ()
    assert controller.snapshot.receipts_unavailable is True
    assert controller.snapshot.history.rows[0].state == "undone"
    assert controller.snapshot.history.rows[0].undo_available is False
    assert statuses == ["Working on the folder…", controller.snapshot.status_line]


async def test_receipt_switch_keeps_staged_choices_and_fences_comparison() -> None:
    """Opening another root's receipts fences the comparison, not the choice.

    Rewritten 2026-10-29 (TASK-34000.40 N-34, AC#6; was
    ``test_root_activation_clears_choices_and_fences_comparison_on_receipt_switch``):
    a switch of the projected root is navigation, so root-1's staged choice is
    kept -- root-2's own observation token can never match it -- while the
    in-flight comparison is still cleared and can no longer publish.
    """
    runtime = _Runtime()
    runtime.check_plan = _conflict_plan()
    gate = asyncio.Event()
    runtime.comparison_gate = gate
    controller = LibraryNotesSyncController(
        runtime=runtime,
        import_controller=_ImportController(),
    )
    await controller.check_root("root-1")
    controller.stage_attention_choice("root-1", TOKEN, "bind-1", "Keep file")
    pending = asyncio.create_task(
        controller.show_conflict_comparison("root-1", TOKEN, "bind-1")
    )
    await wait_for_signal(
        runtime.comparison_started, what="notes runtime comparison start"
    )

    await controller.refresh_conflict_receipts("root-2")
    assert controller._selections == {  # noqa: SLF001 - lifecycle contract
        (TOKEN, "bind-1"): NotesSyncConflictChoice.KEEP_FILE
    }
    assert controller.snapshot.comparison is None
    controller._expanded_binding_id = "bind-1"  # noqa: SLF001 - isolate root fence
    assert not controller._comparison_is_current(  # noqa: SLF001
        controller._lifecycle_epoch,  # noqa: SLF001
        controller._comparison_generation,  # noqa: SLF001
        "root-1",
        TOKEN,
        "bind-1",
    )
    gate.set()
    await pending
    assert controller.snapshot.comparison is None


async def test_invalid_stage_and_comparison_publish_bounded_status_once() -> None:
    runtime = _Runtime()
    statuses: list[str] = []
    controller = LibraryNotesSyncController(
        runtime=runtime,
        import_controller=_ImportController(),
        publish_snapshot=lambda snapshot: statuses.append(snapshot.status_line),
    )
    statuses.clear()
    controller.stage_attention_choice("root-1", TOKEN, "bind-1", "Keep file")
    assert len(statuses) == 1
    assert (
        "unavailable" in statuses[0].casefold() or "invalid" in statuses[0].casefold()
    )

    runtime.check_plan = _conflict_plan()
    await controller.check_root("root-1")

    async def mismatch(root_id: str, token: str, binding_id: str) -> ConflictComparison:
        raise ValueError("comparison_binding_mismatch")

    runtime.compare_conflict = mismatch
    statuses.clear()
    await controller.show_conflict_comparison("root-1", TOKEN, "bind-1")
    assert len(statuses) == 1
    assert "unavailable" in statuses[0].casefold()


@pytest.mark.parametrize("malformed", [object(), {"binding_id": "bind-1"}])
async def test_malformed_comparison_result_publishes_bounded_status_once(
    malformed: object,
) -> None:
    runtime = _Runtime()
    runtime.check_plan = _conflict_plan()
    statuses: list[str] = []
    controller = LibraryNotesSyncController(
        runtime=runtime,
        import_controller=_ImportController(),
        publish_snapshot=lambda snapshot: statuses.append(snapshot.status_line),
    )
    await controller.check_root("root-1")

    async def malformed_comparison(root_id: str, token: str, binding_id: str) -> object:
        return malformed

    runtime.compare_conflict = malformed_comparison
    statuses.clear()
    await controller.show_conflict_comparison("root-1", TOKEN, "bind-1")

    assert statuses == [controller.snapshot.status_line]
    assert "comparison unavailable" in controller.snapshot.status_line.casefold()
    assert controller.snapshot.comparison is None


async def test_new_check_supersedes_pending_activate_and_control_publication() -> None:
    runtime = _Runtime()
    runtime.check_plan = _conflict_plan()
    controller = LibraryNotesSyncController(
        runtime=runtime,
        import_controller=_ImportController(),
    )
    await controller.check_migration("root-1")
    activate_started = asyncio.Event()
    release_activate = asyncio.Event()

    async def delayed_activate(
        root_id: str, authorization: object
    ) -> NotesSyncControlResult:
        activate_started.set()
        await release_activate.wait()
        return NotesSyncControlResult(True, "up_to_date", "sync_now")

    runtime.activate_root = delayed_activate
    pending_activate = asyncio.create_task(controller.activate_root("root-1", TOKEN))
    await wait_for_signal(activate_started, what="notes activation start")
    runtime.check_plan = _conflict_plan(token=TOKEN_2)
    await controller.check_root("root-1")
    release_activate.set()
    await pending_activate
    assert controller.snapshot.phase == "review"
    assert controller.snapshot.review.observation_token == TOKEN_2

    control_started = asyncio.Event()
    release_control = asyncio.Event()

    async def delayed_pause(root_id: str) -> NotesSyncControlResult:
        control_started.set()
        await release_control.wait()
        return NotesSyncControlResult(True, "paused", "resume_sync")

    runtime.pause_root = delayed_pause
    pending_control = asyncio.create_task(controller.pause_root("root-1"))
    await wait_for_signal(control_started, what="notes control start")
    runtime.check_plan = _conflict_plan(token=TOKEN)
    await controller.check_root("root-1")
    release_control.set()
    await pending_control
    assert controller.snapshot.phase == "review"
    assert controller.snapshot.review.observation_token == TOKEN


@pytest.mark.parametrize("failure", ["exception", "wrong_root", "malformed"])
async def test_failed_recheck_invalidates_prior_review_authority(
    failure: str,
) -> None:
    runtime = _Runtime()
    controller = LibraryNotesSyncController(
        runtime=runtime,
        import_controller=_ImportController(),
    )
    await controller.check_root("root-1")
    assert controller.snapshot.review.can_apply is True

    async def failed_check(root_id: str) -> object:
        if failure == "exception":
            raise RuntimeError("check unavailable")
        if failure == "wrong_root":
            return _conflict_plan(root_id="root-2")
        return {"root_id": root_id, "observation_token": TOKEN_2}

    runtime.check_root = failed_check
    await controller.check_root("root-1")

    assert controller._review_plan is None  # noqa: SLF001 - authority contract
    assert controller.snapshot.review.stale is True
    assert controller.snapshot.review.can_apply is False
    calls_before_apply = tuple(runtime.calls)
    await controller.apply_reviewed("root-1", TOKEN)
    assert tuple(runtime.calls) == calls_before_apply


@pytest.mark.parametrize(
    "operation", ["sync_now", "check_setup", "activate", "control"]
)
async def test_failed_fresh_review_paths_clear_prior_authority(operation: str) -> None:
    runtime = _Runtime()
    controller = LibraryNotesSyncController(
        runtime=runtime,
        import_controller=_ImportController(),
    )
    if operation == "activate":
        await controller.check_migration("root-1")
    else:
        await controller.check_root("root-1")
    assert (
        controller.snapshot.review.activation
        if operation == "activate"
        else controller.snapshot.review.can_apply
    )

    async def fail(*args: object, **kwargs: object) -> object:
        raise RuntimeError("operation unavailable")

    if operation == "sync_now":
        runtime.request_sync_now = fail
        await controller.sync_now("root-1")
    elif operation == "check_setup":
        controller.set_setup("display_name", "Notes")
        controller.set_setup("folder", "/private/root")
        runtime.review_setup = fail
        await controller.check_setup()
    elif operation == "activate":
        runtime.activate_root = fail
        await controller.activate_root("root-1", TOKEN)
    else:
        runtime.pause_root = fail
        await controller.pause_root("root-1")

    assert controller._review_plan is None  # noqa: SLF001 - authority contract
    assert controller.snapshot.review.stale is True
    assert controller.snapshot.review.can_apply is False
    calls_before_apply = tuple(runtime.calls)
    await controller.apply_reviewed("root-1", TOKEN)
    assert tuple(runtime.calls) == calls_before_apply


async def _invoke_root_control(
    controller: LibraryNotesSyncController, operation: str
) -> None:
    if operation == "activate":
        await controller.activate_root("root-1", TOKEN)
    elif operation == "pause":
        await controller.pause_root("root-1")
    elif operation == "resume":
        await controller.resume_root("root-1")
    elif operation == "retarget":
        await controller.retarget_root("root-1", "/private/new-root")
    elif operation == "disconnect":
        await controller.disconnect_root("root-1", keep_folder_organization=True)
    elif operation == "cleanup":
        await controller.resolve_cleanup("root-1", "operation-1")
    else:
        controller.stage_root_action("root-1", "recover")


@pytest.mark.parametrize(
    "operation",
    ["pause", "resume", "retarget", "disconnect", "cleanup", "stage"],
)
@pytest.mark.parametrize("pending_kind", ["apply", "check"])
async def test_same_root_control_supersedes_pending_review_work(
    operation: str, pending_kind: str
) -> None:
    runtime = _Runtime()
    controller = LibraryNotesSyncController(
        runtime=runtime,
        import_controller=_ImportController(),
    )
    await controller.check_root("root-1")
    started = asyncio.Event()
    release = asyncio.Event()

    if pending_kind == "apply":
        original_apply = runtime.apply_reviewed

        async def delayed_apply(*args: object, **kwargs: object) -> ConflictApplyResult:
            started.set()
            await release.wait()
            return await original_apply(*args, **kwargs)

        runtime.apply_reviewed = delayed_apply
        pending = asyncio.create_task(controller.apply_reviewed("root-1", TOKEN))
    else:

        async def delayed_check(root_id: str) -> ReconciliationPlan:
            started.set()
            await release.wait()
            return _conflict_plan(root_id=root_id, token=TOKEN_2)

        runtime.check_root = delayed_check
        pending = asyncio.create_task(controller.check_root("root-1"))

    await wait_for_signal(started, what="pending notes review start")
    await _invoke_root_control(controller, operation)
    control_snapshot = controller.snapshot
    release.set()
    await pending

    assert controller.snapshot == control_snapshot


async def test_unavailable_activation_does_not_supersede_pending_same_root_check() -> (
    None
):
    runtime = _Runtime()
    runtime.snapshot = lambda: NotesSyncRuntimeSnapshot(
        "awaiting_cutover", "finish_upgrade"
    )
    controller = LibraryNotesSyncController(
        runtime=runtime,
        import_controller=_ImportController(),
    )
    await controller.check_root("root-1")
    started = asyncio.Event()
    release = asyncio.Event()

    async def delayed_check(root_id: str) -> ReconciliationPlan:
        started.set()
        await release.wait()
        return _conflict_plan(root_id=root_id, token=TOKEN_2)

    runtime.check_root = delayed_check
    pending = asyncio.create_task(controller.check_root("root-1"))
    await wait_for_signal(started, what="unavailable notes activation start")
    assert await controller.activate_root("root-1", TOKEN) is False
    release.set()
    await pending

    assert controller.snapshot.phase == "review"
    assert controller.snapshot.review.observation_token == TOKEN_2
    assert controller._review_plan is None  # noqa: SLF001 - authority contract


async def test_same_root_controls_publish_only_the_newest_completion() -> None:
    runtime = _Runtime()
    controller = LibraryNotesSyncController(
        runtime=runtime,
        import_controller=_ImportController(),
    )
    await controller.check_root("root-1")
    started = asyncio.Event()
    release = asyncio.Event()

    async def delayed_retarget(root_id: str, target: str) -> NotesSyncControlResult:
        started.set()
        await release.wait()
        return NotesSyncControlResult(True, "up_to_date", "sync_now")

    runtime.retarget_root = delayed_retarget
    pending = asyncio.create_task(
        controller.retarget_root("root-1", "/private/new-root")
    )
    await wait_for_signal(started, what="same-root notes control start")
    await controller.resume_root("root-1")
    newest_snapshot = controller.snapshot
    release.set()
    await pending

    assert controller.snapshot == newest_snapshot


async def test_undo_invalidates_active_review_but_preserves_receipt_history_context() -> (
    None
):
    runtime = _Runtime()
    runtime.receipts = (_receipt("operation-1", "Note"),)
    runtime.history[0] = (_history_row("operation-1", "Note"),)
    runtime.check_plan = _conflict_plan()
    controller = LibraryNotesSyncController(
        runtime=runtime,
        import_controller=_ImportController(),
    )
    await controller.refresh_conflict_receipts("root-1")
    await controller.show_resolution_history("root-1")
    await controller.check_root("root-1")
    controller.stage_attention_choice("root-1", TOKEN, "bind-1", "Keep file")
    await controller.show_conflict_comparison("root-1", TOKEN, "bind-1")

    await controller.undo_conflict_resolution("root-1", TOKEN, "operation-1")

    assert controller._review_plan is None  # noqa: SLF001 - authority contract
    assert controller._selections == {}  # noqa: SLF001 - token authority contract
    assert controller.snapshot.review.stale is True
    assert controller.snapshot.review.can_apply is False
    assert controller.snapshot.comparison is None
    assert controller.snapshot.receipts == ()
    assert controller.snapshot.history.rows[0].state == "undone"
    assert controller.snapshot.history.rows[0].undo_available is False


@pytest.mark.parametrize("pending_kind", ["apply", "check"])
async def test_undo_supersedes_pending_same_root_review_work(
    pending_kind: str,
) -> None:
    runtime = _Runtime()
    runtime.receipts = (_receipt("operation-1", "Note"),)
    controller = LibraryNotesSyncController(
        runtime=runtime,
        import_controller=_ImportController(),
    )
    await controller.refresh_conflict_receipts("root-1")
    await controller.check_root("root-1")
    started = asyncio.Event()
    release = asyncio.Event()

    if pending_kind == "apply":
        original_apply = runtime.apply_reviewed

        async def delayed_apply(*args: object, **kwargs: object) -> ConflictApplyResult:
            started.set()
            await release.wait()
            return await original_apply(*args, **kwargs)

        runtime.apply_reviewed = delayed_apply
        pending = asyncio.create_task(controller.apply_reviewed("root-1", TOKEN))
    else:

        async def delayed_check(root_id: str) -> ReconciliationPlan:
            started.set()
            await release.wait()
            return _conflict_plan(root_id=root_id, token=TOKEN_2)

        runtime.check_root = delayed_check
        pending = asyncio.create_task(controller.check_root("root-1"))

    await wait_for_signal(started, what="pending notes undo start")
    await controller.undo_conflict_resolution("root-1", TOKEN, "operation-1")
    undo_snapshot = controller.snapshot
    release.set()
    await pending

    if pending_kind == "check":
        assert controller.snapshot.phase == "review"
        assert controller.snapshot.review.observation_token == TOKEN_2
        assert not any(call[0] == "undo_resolution" for call in runtime.calls)
    else:
        assert controller.snapshot == undo_snapshot
        assert controller.snapshot.receipts == ()


async def test_review_actions_reject_detached_review_provenance() -> None:
    runtime = _Runtime()
    runtime.check_plan = _conflict_plan()
    controller = LibraryNotesSyncController(
        runtime=runtime,
        import_controller=_ImportController(),
    )
    await controller.check_root("root-1")
    controller.stage_attention_choice("root-1", TOKEN, "bind-1", "Keep file")
    await controller.show_conflict_comparison("root-1", TOKEN, "bind-1")
    comparison = controller.snapshot.comparison
    compare_calls = len(
        [call for call in runtime.calls if call[0] == "compare_conflict"]
    )

    controller.stage_attention_choice("root-1", TOKEN_2, "bind-1", "Keep note")
    await controller.show_conflict_comparison("root-1", TOKEN_2, "bind-1")
    controller.return_to_conflict_choices("root-1", TOKEN_2, "bind-1")
    await controller.apply_reviewed("root-1", TOKEN_2)

    assert controller.snapshot.comparison == comparison
    assert (
        controller._selections[(TOKEN, "bind-1")] is NotesSyncConflictChoice.KEEP_FILE
    )
    assert (TOKEN_2, "bind-1") not in controller._selections
    assert len([call for call in runtime.calls if call[0] == "compare_conflict"]) == (
        compare_calls
    )
    assert not any(call[0] == "apply_reviewed" for call in runtime.calls)


async def test_duplicate_in_flight_apply_provenance_invokes_runtime_once() -> None:
    runtime = _Runtime()
    runtime.check_plan = _conflict_plan()
    controller = LibraryNotesSyncController(
        runtime=runtime,
        import_controller=_ImportController(),
    )
    await controller.check_root("root-1")
    controller.stage_attention_choice("root-1", TOKEN, "bind-1", "Keep file")
    started = asyncio.Event()
    release = asyncio.Event()
    original_apply = runtime.apply_reviewed
    invocations = 0

    async def delayed_apply(*args: object, **kwargs: object) -> ConflictApplyResult:
        nonlocal invocations
        invocations += 1
        started.set()
        await release.wait()
        return await original_apply(*args, **kwargs)

    runtime.apply_reviewed = delayed_apply
    first = asyncio.create_task(controller.apply_reviewed("root-1", TOKEN))
    await wait_for_signal(started, what="duplicate notes apply start")
    second = asyncio.create_task(controller.apply_reviewed("root-1", TOKEN))
    await asyncio.sleep(0)
    assert invocations == 1

    release.set()
    await asyncio.gather(first, second)

    apply_calls = [call for call in runtime.calls if call[0] == "apply_reviewed"]
    assert len(apply_calls) == 1


async def test_duplicate_apply_stays_fenced_until_fresh_projection_finishes() -> None:
    runtime = _Runtime()
    runtime.check_plan = _conflict_plan()
    controller = LibraryNotesSyncController(
        runtime=runtime,
        import_controller=_ImportController(),
    )
    await controller.check_root("root-1")
    controller.stage_attention_choice("root-1", TOKEN, "bind-1", "Keep file")
    receipts_started = asyncio.Event()
    release_receipts = asyncio.Event()
    original_receipts = runtime.active_conflict_receipts

    async def delayed_receipts(root_id: str) -> tuple[RuntimeConflictReceipt, ...]:
        receipts_started.set()
        await release_receipts.wait()
        return await original_receipts(root_id)

    runtime.active_conflict_receipts = delayed_receipts
    first = asyncio.create_task(controller.apply_reviewed("root-1", TOKEN))
    await wait_for_signal(receipts_started, what="fresh notes receipt projection start")
    second = asyncio.create_task(controller.apply_reviewed("root-1", TOKEN))
    await asyncio.sleep(0)

    assert len([call for call in runtime.calls if call[0] == "apply_reviewed"]) == 1

    release_receipts.set()
    await asyncio.gather(first, second)


@pytest.mark.parametrize(
    ("row_count", "has_next"),
    ((99, False), (100, False), (101, True)),
)
async def test_history_has_next_uses_exact_sentinel(
    row_count: int, has_next: bool
) -> None:
    runtime = _Runtime()
    runtime.history[0] = tuple(
        _history_row(f"operation-{index}", f"Note {index}")
        for index in range(min(row_count, 100))
    )
    if row_count > 100:
        runtime.history[100] = (_history_row("operation-100", "Note 100"),)
    controller = LibraryNotesSyncController(
        runtime=runtime,
        import_controller=_ImportController(),
    )

    await controller.show_resolution_history("root-1")

    assert len(controller.snapshot.history.rows) == min(row_count, 100)
    assert controller.snapshot.history.has_next is has_next
    assert ("resolution_history", "root-1", 1, 100) in runtime.calls


async def test_history_sentinel_failure_fails_closed() -> None:
    runtime = _Runtime()
    runtime.history[0] = (_history_row("operation-1", "Note"),)
    original = runtime.resolution_history

    async def failing_sentinel(
        root_id: str,
        *,
        limit: int = 100,
        offset: int = 0,
        now: int | None = None,
    ) -> tuple[RuntimeConflictHistoryRow, ...]:
        if limit == 1 and offset == 100:
            raise OSError("history unavailable")
        return await original(root_id, limit=limit, offset=offset, now=now)

    runtime.resolution_history = failing_sentinel
    controller = LibraryNotesSyncController(
        runtime=runtime,
        import_controller=_ImportController(),
    )

    await controller.show_resolution_history("root-1")

    assert controller.snapshot.history.unavailable is True
    assert controller.snapshot.history.rows == ()
    assert controller.snapshot.history.has_next is False


async def test_transient_history_read_failure_keeps_return_to_review_safe() -> None:
    runtime = _Runtime()
    controller = LibraryNotesSyncController(
        runtime=runtime,
        import_controller=_ImportController(),
    )
    await controller.check_root("root-1")

    async def unavailable(*_args: object, **_kwargs: object):
        raise OSError("history unavailable")

    runtime.resolution_history = unavailable

    assert await controller.open_resolution_history("root-1", TOKEN) is True
    assert controller.snapshot.phase == "history"
    assert controller.snapshot.history.unavailable is True
    assert controller.return_from_resolution_history("root-1", TOKEN, 1) is True
    assert controller.snapshot.phase == "review"


async def test_stale_history_sentinel_cannot_overwrite_newer_page() -> None:
    runtime = _Runtime()
    sentinel_started = asyncio.Event()
    release_sentinel = asyncio.Event()

    async def delayed_sentinel(
        root_id: str,
        *,
        limit: int = 100,
        offset: int = 0,
        now: int | None = None,
    ) -> tuple[RuntimeConflictHistoryRow, ...]:
        if limit == 1 and offset == 100:
            sentinel_started.set()
            await release_sentinel.wait()
            return (_history_row("operation-old-sentinel", "Old sentinel"),)
        if limit == 100 and offset == 0:
            return (_history_row("operation-page-1", "Page one"),)
        if limit == 100 and offset == 100:
            return (_history_row("operation-page-2", "Page two"),)
        return ()

    runtime.resolution_history = delayed_sentinel
    controller = LibraryNotesSyncController(
        runtime=runtime,
        import_controller=_ImportController(),
    )

    old = asyncio.create_task(controller.show_resolution_history("root-1", page=1))
    await wait_for_signal(sentinel_started, what="notes history sentinel start")
    await controller.show_resolution_history("root-1", page=2)
    current = controller.snapshot
    release_sentinel.set()
    await old

    assert controller.snapshot == current
    assert controller.snapshot.history.page == 2
    assert controller.snapshot.history.rows[0].item_label == "Page two"


async def test_activate_rejects_detached_review_provenance() -> None:
    runtime = _Runtime()
    controller = LibraryNotesSyncController(
        runtime=runtime,
        import_controller=_ImportController(),
    )
    await controller.check_migration("root-1")
    runtime.check_plan = _conflict_plan(token=TOKEN_2)
    await controller.check_migration("root-1")
    calls_before = tuple(runtime.calls)

    accepted = await controller.activate_root("root-1", TOKEN)

    assert accepted is False
    assert tuple(runtime.calls) == calls_before


async def test_duplicate_in_flight_activate_invokes_runtime_once() -> None:
    runtime = _Runtime()
    controller = LibraryNotesSyncController(
        runtime=runtime,
        import_controller=_ImportController(),
    )
    await controller.check_migration("root-1")
    started = asyncio.Event()
    release = asyncio.Event()
    invocations = 0

    async def delayed_activate(
        root_id: str, authorization: object
    ) -> NotesSyncControlResult:
        nonlocal invocations
        invocations += 1
        started.set()
        await release.wait()
        return NotesSyncControlResult(True, "up_to_date", "sync_now")

    runtime.activate_root = delayed_activate
    first = asyncio.create_task(controller.activate_root("root-1", TOKEN))
    await wait_for_signal(started, what="duplicate notes activation start")
    await controller.check_migration("root-1")
    second = asyncio.create_task(controller.activate_root("root-1", TOKEN))
    await asyncio.sleep(0)
    assert invocations == 1
    release.set()
    await asyncio.gather(first, second)


@pytest.mark.parametrize("failure", (ValueError("stale_review"), OSError("failed")))
async def test_apply_claim_is_released_on_runtime_error(failure: Exception) -> None:
    runtime = _Runtime()
    controller = LibraryNotesSyncController(
        runtime=runtime,
        import_controller=_ImportController(),
    )
    await controller.check_root("root-1")

    async def fail(*args: object, **kwargs: object) -> ConflictApplyResult:
        raise failure

    successful_apply = runtime.apply_reviewed
    runtime.apply_reviewed = fail
    await controller.apply_reviewed("root-1", TOKEN)

    assert controller._apply_in_flight == set()
    runtime.apply_reviewed = successful_apply
    await controller.check_root("root-1")
    await controller.apply_reviewed("root-1", TOKEN)
    assert controller.snapshot.phase == "receipt"
    token = controller.snapshot.review.observation_token
    await controller.show_resolution_history("root-1")

    controller.return_from_resolution_history("root-1", token, 1)

    assert controller.snapshot.phase == "receipt"


async def test_history_return_restores_review_origin() -> None:
    runtime = _Runtime()
    controller = LibraryNotesSyncController(
        runtime=runtime,
        import_controller=_ImportController(),
    )
    await controller.check_root("root-1")
    await controller.show_resolution_history("root-1")

    controller.return_from_resolution_history("root-1", TOKEN, 1)

    assert controller.snapshot.phase == "review"


async def test_history_return_restores_receipt_origin() -> None:
    runtime = _Runtime()
    controller = LibraryNotesSyncController(
        runtime=runtime,
        import_controller=_ImportController(),
    )
    await controller.check_root("root-1")
    await controller.apply_reviewed("root-1", TOKEN)
    assert controller.snapshot.phase == "receipt"
    token = controller.snapshot.review.observation_token
    await controller.show_resolution_history("root-1")

    controller.return_from_resolution_history("root-1", token, 1)

    assert controller.snapshot.phase == "receipt"


@pytest.mark.parametrize("origin", ("review", "receipt"))
@pytest.mark.parametrize("outcome", ("success", "failure"))
async def test_history_undo_preserves_exact_return_origin(
    origin: str, outcome: str
) -> None:
    runtime = _Runtime()
    runtime.history[0] = (_history_row("operation-1", "Note"),)
    controller = LibraryNotesSyncController(
        runtime=runtime,
        import_controller=_ImportController(),
    )
    await controller.check_root("root-1")
    if origin == "receipt":
        await controller.apply_reviewed("root-1", TOKEN)
    token = controller.snapshot.review.observation_token
    await controller.open_resolution_history("root-1", token)

    if outcome == "failure":

        async def fail_undo(
            root_id: str, operation_id: str
        ) -> NotesSyncExecutionResult:
            runtime.calls.append(("undo_resolution", root_id, operation_id))
            raise RuntimeError("undo failed")

        runtime.undo_resolution = fail_undo

    await controller.undo_conflict_resolution(
        "root-1", token, "operation-1", history_page=1
    )

    assert controller.snapshot.phase == "history"
    accepted = controller.return_from_resolution_history("root-1", token, 1)
    assert accepted is True
    assert controller.snapshot.phase == origin


async def test_detached_history_return_cannot_exit_newer_history() -> None:
    runtime = _Runtime()
    runtime.history[0] = (_history_row("operation-1", "Note"),)
    controller = LibraryNotesSyncController(
        runtime=runtime,
        import_controller=_ImportController(),
    )
    await controller.check_root("root-1")
    await controller.open_resolution_history("root-1", TOKEN)
    controller.return_from_resolution_history("root-1", TOKEN, 1)
    runtime.check_plan = _conflict_plan(token=TOKEN_2)
    await controller.check_root("root-1")
    await controller.open_resolution_history("root-1", TOKEN_2)

    accepted = controller.return_from_resolution_history("root-1", TOKEN, 1)

    assert accepted is False
    assert controller.snapshot.phase == "history"
    assert controller.snapshot.review.observation_token == TOKEN_2


async def test_detached_review_page_cannot_move_newer_review() -> None:
    runtime = _Runtime()
    runtime.check_plan = _conflict_plan(
        token=TOKEN, bindings=("bind-1", "bind-2"), page_size=1
    )
    controller = LibraryNotesSyncController(
        runtime=runtime,
        import_controller=_ImportController(),
    )
    await controller.check_root("root-1")
    runtime.check_plan = _conflict_plan(
        token=TOKEN_2, bindings=("bind-1", "bind-2"), page_size=1
    )
    await controller.check_root("root-1")

    accepted = controller.page_review("root-1", TOKEN, 1, 2)

    assert accepted is False
    assert controller.snapshot.review.observation_token == TOKEN_2
    assert controller.snapshot.review.page == 1


async def test_history_origin_is_revoked_by_new_review_lifecycle() -> None:
    runtime = _Runtime()
    runtime.history[0] = (_history_row("operation-1", "Note"),)
    controller = LibraryNotesSyncController(
        runtime=runtime,
        import_controller=_ImportController(),
    )
    await controller.check_root("root-1")
    await controller.show_resolution_history("root-1")
    await controller.undo_conflict_resolution(
        "root-1", TOKEN, "operation-1", history_page=1
    )
    assert controller._history_origin is not None
    runtime.check_plan = _conflict_plan(token=TOKEN_2)
    await controller.check_root("root-1")

    assert controller._history_origin is None
    controller.return_from_resolution_history("root-1", TOKEN, 1)

    assert controller.snapshot.phase == "review"
    assert controller.snapshot.review.observation_token == TOKEN_2


async def test_detached_check_again_cannot_retarget_a_new_review_source() -> None:
    runtime = _Runtime()
    controller = LibraryNotesSyncController(
        runtime=runtime,
        import_controller=_ImportController(),
    )
    await controller.check_root("root-1")
    runtime.stale = True
    await controller.apply_reviewed("root-1", TOKEN)
    calls_before = tuple(runtime.calls)

    accepted = await controller.recheck_review("root-1", TOKEN, "migration")

    assert accepted is False
    assert tuple(runtime.calls) == calls_before


async def test_migration_review_is_not_abandoned_as_provisional_setup() -> None:
    runtime = _Runtime()
    controller = LibraryNotesSyncController(
        runtime=runtime,
        import_controller=_ImportController(),
    )
    await controller.check_migration("root-1")
    controller.return_to_roots()
    calls_before = tuple(runtime.calls)

    await controller.abandon_setup()

    assert tuple(runtime.calls) == calls_before
    assert controller.snapshot.phase == "roots"


@pytest.mark.parametrize("lifecycle", ("check", "remount"))
async def test_apply_claim_survives_same_token_review_lifecycle(
    lifecycle: str,
) -> None:
    runtime = _Runtime()
    controller = LibraryNotesSyncController(
        runtime=runtime,
        import_controller=_ImportController(),
    )
    await controller.check_root("root-1")
    successful_apply = runtime.apply_reviewed
    started = asyncio.Event()
    release = asyncio.Event()
    invocations = 0

    async def delayed_apply(*args: object, **kwargs: object) -> ConflictApplyResult:
        nonlocal invocations
        invocations += 1
        if invocations == 1:
            started.set()
            await release.wait()
        return await successful_apply(*args, **kwargs)

    runtime.apply_reviewed = delayed_apply
    first = asyncio.create_task(controller.apply_reviewed("root-1", TOKEN))
    await wait_for_signal(started, what="notes apply claim start")
    if lifecycle == "remount":
        controller.invalidate_for_remount()
    await controller.check_root("root-1")
    duplicate = asyncio.create_task(controller.apply_reviewed("root-1", TOKEN))
    await asyncio.sleep(0)
    observed = invocations
    release.set()
    await asyncio.gather(first, duplicate)

    assert observed == 1
    await controller.apply_reviewed("root-1", TOKEN)
    assert invocations == 2


async def test_detached_receipt_actions_cannot_mutate_a_new_review() -> None:
    runtime = _Runtime()
    runtime.receipts = (_receipt("operation-1", "Old root"),)
    controller = LibraryNotesSyncController(
        runtime=runtime,
        import_controller=_ImportController(),
    )
    await controller.check_root("root-1")
    await controller.refresh_conflict_receipts("root-1")
    controller._state = replace(controller.snapshot, phase="receipt")
    runtime.check_plan = _conflict_plan(root_id="root-2", token=TOKEN_2, safe=True)
    await controller.check_root("root-2")
    calls_before = tuple(runtime.calls)

    await controller.undo_conflict_resolution(
        "root-1", TOKEN, "operation-1", history_page=None
    )
    await controller.dismiss_conflict_receipt("root-1", TOKEN, "operation-1")

    assert tuple(runtime.calls) == calls_before


async def test_stale_history_page_provenance_cannot_advance_current_page() -> None:
    runtime = _Runtime()
    runtime.history[0] = (_history_row("operation-1", "Page one"),)
    runtime.history[100] = (_history_row("operation-2", "Page two"),)
    controller = LibraryNotesSyncController(
        runtime=runtime,
        import_controller=_ImportController(),
    )
    await controller.check_root("root-1")
    await controller.open_resolution_history("root-1", TOKEN)
    await controller.page_resolution_history("root-1", TOKEN, 1, 2)
    calls_before = tuple(runtime.calls)

    accepted = await controller.page_resolution_history("root-1", TOKEN, 1, 2)

    assert accepted is False
    assert tuple(runtime.calls) == calls_before
    assert controller.snapshot.history.page == 2


@pytest.mark.parametrize(
    "malformed",
    (
        object(),
        SimpleNamespace(
            accepted="false",
            status="up_to_date",
            next_action="sync_now",
            applied_count=1,
        ),
        SimpleNamespace(
            accepted=1, status="up_to_date", next_action="sync_now", applied_count=1
        ),
    ),
)
async def test_activation_rejects_malformed_control_results(malformed: object) -> None:
    runtime = _Runtime()
    controller = LibraryNotesSyncController(
        runtime=runtime,
        import_controller=_ImportController(),
    )
    await controller.check_migration("root-1")

    async def malformed_activate(*_args: object) -> object:
        return malformed

    runtime.activate_root = malformed_activate
    accepted = await controller.activate_root("root-1", TOKEN)

    assert accepted is False
    assert controller.snapshot.phase == "review"
    assert controller.snapshot.receipt_line == ""
    assert "invalid" in controller.snapshot.status_line.casefold()


@pytest.mark.parametrize(
    ("reason", "expected"),
    [
        ("private_path_overlap", "inside Chatbook's own data directory"),
        ("passive_process", "Another Chatbook window is using that folder"),
        ("lasting_root_overlap", "already connected"),
        ("unsupported_metadata", "permission model this sync can't track"),
        # TASK-32244: every per-file gate arrives as `root_discovery_incomplete`
        # carrying the dominant gate as its reason. Permission advice is right
        # for exactly one of them, so each must reach its own sentence.
        ("root_discovery_incomplete", "couldn't be read"),
        ("mixed_newlines", "mix of line endings"),
        ("unsupported_newline", "older Mac line endings"),
        ("unsupported_encoding", "not UTF-8 text"),
        ("max_file_bytes_exceeded", "larger than 10 MB"),
        ("non_regular", "aren't ordinary files"),
        ("multiple_links", "more than one name on disk"),
        (
            "notes_sync_cutover_not_admitted",
            "another Chatbook instance owns this profile",
        ),
    ],
)
async def test_refused_check_setup_names_its_reason_and_logs_it(
    reason: str, expected: str
) -> None:
    """TASK-32243: each refusal reason gets its own copy and one warning."""

    from loguru import logger

    from tldw_chatbook.Notes.notes_sync_runtime import NotesSyncRootRefused

    runtime = _Runtime()
    controller = LibraryNotesSyncController(
        runtime=runtime,
        import_controller=_ImportController(),
    )

    async def refuse(*args: object, **kwargs: object) -> object:
        raise NotesSyncRootRefused("root_lease_unavailable", reason_code=reason)

    runtime.review_setup = refuse
    controller.set_setup("display_name", "Notes")
    controller.set_setup("folder", "/zqleakcanary/root")
    messages: list[str] = []
    sink_id = logger.add(
        lambda message: messages.append(message.record["message"]), level="WARNING"
    )
    try:
        await controller.check_setup()
    finally:
        logger.remove(sink_id)

    status_line = controller.snapshot.status_line
    assert expected in status_line
    # A known reason never reads as (or alongside) the unrecognised-cause
    # fallback. Was a `!=` against the pre-TASK-34000.30 fallback text, which
    # nothing produces any more (Task 5 review Minor 4).
    assert "doesn't recognize" not in status_line
    assert controller.snapshot.phase == "configure"
    joined = "\n".join(messages)
    assert reason in joined
    assert "/zqleakcanary/root" not in joined


async def test_refused_check_root_names_its_reason_and_logs_it() -> None:
    """TASK-32243: the persisted-root Check refuses with the same grammar."""

    from loguru import logger

    from tldw_chatbook.Notes.notes_sync_runtime import NotesSyncRootRefused

    runtime = _Runtime()
    controller = LibraryNotesSyncController(
        runtime=runtime,
        import_controller=_ImportController(),
    )

    async def refuse(*args: object, **kwargs: object) -> object:
        raise NotesSyncRootRefused(
            "root_lease_unavailable", reason_code="passive_process"
        )

    runtime.check_root = refuse
    messages: list[str] = []
    sink_id = logger.add(
        lambda message: messages.append(message.record["message"]), level="WARNING"
    )
    try:
        await controller.check_root("root-1")
    finally:
        logger.remove(sink_id)

    assert "Another Chatbook window is using that folder" in (
        controller.snapshot.status_line
    )
    assert "passive_process" in "\n".join(messages)


async def test_unclassified_check_failure_keeps_the_generic_line_and_logs_a_type() -> (
    None
):
    """TASK-32243: an unnamed failure still leaves a trace to debug from."""

    from loguru import logger

    runtime = _Runtime()
    controller = LibraryNotesSyncController(
        runtime=runtime,
        import_controller=_ImportController(),
    )

    async def fail(*args: object, **kwargs: object) -> object:
        raise ZeroDivisionError("/zqleakcanary/secret/path")

    runtime.check_root = fail
    messages: list[str] = []
    sink_id = logger.add(
        lambda message: messages.append(message.record["message"]), level="WARNING"
    )
    try:
        await controller.check_root("root-1")
    finally:
        logger.remove(sink_id)

    joined = "\n".join(messages)
    assert "ZeroDivisionError" in joined
    assert "/zqleakcanary/secret/path" not in joined
    assert "Check failed" in controller.snapshot.status_line


async def test_a_failed_manual_check_flips_the_row_and_logs_the_category() -> None:
    """task-32534 AC#1/#2: a failed Check names its cause on the row and in the log."""
    from loguru import logger

    runtime = _Runtime()

    async def fail(_root_id: str):
        raise RuntimeError("sync_recovery_unresolved")

    runtime.request_sync_now = fail
    controller = LibraryNotesSyncController(
        runtime=runtime,
        import_controller=_ImportController(),
    )
    messages: list[str] = []
    sink_id = logger.add(
        lambda message: messages.append(message.record["message"]), level="WARNING"
    )
    try:
        await controller.sync_now("root-1")
    finally:
        logger.remove(sink_id)

    row = controller.snapshot.roots[0]
    assert (row.status_label, row.failure, row.next_action_label) == (
        "⚠ Needs attention",
        "Check failed — recovery still open",
        "Resolve recovery",
    )
    assert row.status == "up_to_date"  # truthful; only the label is overlaid
    assert row.failed_action == "resolve_cleanup"
    assert controller.snapshot.phase == "roots"
    assert controller.snapshot.status_line.startswith("Check failed — ")
    assert "Up to date" not in controller.snapshot.status_line
    assert "Review root status" not in controller.snapshot.status_line
    joined = "\n".join(messages)
    assert "error_type=RuntimeError" in joined
    assert "sync_recovery_unresolved" in joined
    assert "/" not in joined.replace("notes sync", "")

    # The next successful check clears the overlay.
    runtime.request_sync_now = _Runtime.request_sync_now.__get__(runtime)
    await controller.sync_now("root-1")
    assert controller.snapshot.roots[0].failure == ""


async def test_every_note_to_file_write_leaves_a_receipt_row() -> None:
    """task-32534 AC#3: completed writes project as receipt rows under the roots."""
    from tldw_chatbook.Notes.notes_sync_runtime import RuntimeWriteReceipt

    runtime = _Runtime()
    completed_at = 1_757_780_000_000_000_000  # 2025-09-13 local, fixed

    async def write_receipts(root_id: str, *, limit: int = 20):
        assert root_id == "root-1"
        return (
            RuntimeWriteReceipt(
                "operation-1", "update_file", completed_at, "People/Sam.md", "Sam"
            ),
        )

    runtime.write_receipts = write_receipts
    controller = LibraryNotesSyncController(
        runtime=runtime,
        import_controller=_ImportController(),
    )

    await controller.refresh_receipts()

    receipt = controller.snapshot.write_receipts[0]
    assert (receipt.effect, receipt.relative_path, receipt.note_title) == (
        "Wrote note to file",
        "People/Sam.md",
        "Sam",
    )
    from datetime import datetime

    assert receipt.when == datetime.fromtimestamp(completed_at / 1e9).strftime(
        "%Y-%m-%d %H:%M"
    )


async def test_activation_receipt_line_points_at_the_receipts_section() -> None:
    """task-32545 AC#3: the activation receipt is the line the walk actually sees.

    The apply path was fixed first; this is the second site (`activate_root`),
    which is what a first activation renders -- the live walk still read
    "60 applied · durable receipt recorded" there.
    """
    root_id = "legacy-root-" + "a" * 40
    runtime = _Runtime()
    runtime.snapshot = lambda: NotesSyncRuntimeSnapshot(
        "active",
        "sync_now",
        (NotesSyncRootRuntimeSnapshot(root_id, "paused", "review_migration"),),
    )

    async def activate_root(target: str, authorization: object):
        runtime.calls.append(("activate_root", target, authorization))
        return NotesSyncControlResult(True, "up_to_date", "sync_now", 60)

    runtime.activate_root = activate_root
    controller = LibraryNotesSyncController(
        runtime=runtime,
        import_controller=_ImportController(),
    )

    await controller.check_migration(root_id)
    assert await controller.activate_root(root_id, TOKEN) is True

    assert controller.snapshot.receipt_line == "60 applied · listed under Receipts"


async def test_a_check_on_a_paused_root_names_the_pause_and_offers_resume() -> None:
    """task-32534 AC#1: the code a paused root actually raises is classified.

    `pause_root` closes the root's admission, so `_admit_task` refuses the
    next Check with ``root_admission_closed`` -- not ``sync_root_not_active``.
    The live walk read "Check failed — RuntimeError · Next: Check changes",
    which sent the reader back to the control that had just refused.
    """
    runtime = _Runtime()

    async def fail(_root_id: str):
        raise RuntimeError("root_admission_closed")

    runtime.request_sync_now = fail
    controller = LibraryNotesSyncController(
        runtime=runtime,
        import_controller=_ImportController(),
    )

    await controller.sync_now("root-1")

    row = controller.snapshot.roots[0]
    assert (row.status_label, row.failure, row.next_action_label) == (
        "⚠ Needs attention",
        "Check failed — folder is paused",
        "Resume",
    )


def test_every_row_reason_code_has_user_copy() -> None:
    """A row phrase is only reachable when `_refusal_reason` returns its code.

    `_refusal_reason` filters on `_CHECK_REFUSAL_COPY`, so a code present only
    in `_CHECK_FAILURE_ROW` is dead: `root_admission_closed`, `root_offline`
    and `root_unavailable` all fell through to the exception-category
    fallback until the wave-4 live walk hit the first of them.
    """
    from tldw_chatbook.Library import library_notes_lasting_sync_state as state

    assert set(state._CHECK_FAILURE_ROW) <= set(state._CHECK_REFUSAL_COPY)


@pytest.mark.parametrize(
    "route",
    ("sync_now", "resume_root", "resolve_cleanup", "apply_reviewed"),
)
async def test_a_route_that_runs_clears_the_previous_check_failure(route: str) -> None:
    """task-32534 AC#1: the row must not keep naming a superseded next action.

    Fix round 1: only `sync_now` and the control path cleared the overlay, so
    the canonical sequence `_CHECK_FAILURE_ROW` itself prescribes -- Check
    refuses with `sync_recovery_unresolved`, the row says "Next: Resolve
    recovery", the user runs it, it succeeds -- left the superseded action on
    the row beside a status line reporting the recovery was reviewed. Same
    for an apply.
    """
    runtime = _Runtime()

    async def fail(_root_id: str):
        raise RuntimeError("sync_recovery_unresolved")

    working_sync_now = _Runtime.request_sync_now.__get__(runtime)
    runtime.request_sync_now = fail
    controller = LibraryNotesSyncController(
        runtime=runtime,
        import_controller=_ImportController(),
    )

    await controller.sync_now("root-1")
    assert controller.snapshot.roots[0].failure.endswith("recovery still open")
    assert controller.snapshot.roots[0].failed_action == "resolve_cleanup"

    runtime.request_sync_now = working_sync_now
    if route == "sync_now":
        await controller.sync_now("root-1")
    elif route == "resume_root":
        # The default stub refuses; an ACCEPTED resume is the live case --
        # it sets no status line of its own, so the failure's line survived.
        async def resume(_root_id: str):
            return NotesSyncControlResult(True, "up_to_date", "sync_now")

        runtime.resume_root = resume
        await controller.resume_root("root-1")
    elif route == "resolve_cleanup":
        await controller.resolve_cleanup("root-1", "operation-1")
    else:
        await controller.check_root("root-1")
        await controller.apply_reviewed("root-1", TOKEN)

    row = controller.snapshot.roots[0]
    assert (row.failure, row.failed_action) == ("", "")
    # ...and the failure's own status line must not outlive it. Live: Resume
    # cleared the row but left "Check failed — folder is paused. Next: Resume."
    # standing beside "✓ Up to date", which is AC#1's contradiction inverted.
    assert "Check failed" not in controller.snapshot.status_line


async def test_one_unreadable_root_does_not_blank_every_root_s_receipts() -> None:
    """task-32534 AC#3 (fix round 1): the loop used to abort on the first root.

    Reachable with a paused root before the runtime fix, and with any root
    the runtime cannot answer for after it.
    """
    from tldw_chatbook.Notes.notes_sync_runtime import RuntimeWriteReceipt

    runtime = _Runtime()
    runtime.snapshot = lambda: NotesSyncRuntimeSnapshot(
        "active",
        "sync_now",
        (
            NotesSyncRootRuntimeSnapshot("root-1", "paused", "resume_sync"),
            NotesSyncRootRuntimeSnapshot("root-2", "up_to_date", "sync_now"),
        ),
    )

    async def write_receipts(root_id: str, *, limit: int = 20):
        if root_id == "root-1":
            raise RuntimeError("root_admission_closed")
        return (
            RuntimeWriteReceipt(
                "operation-2", "update_file", 1_757_780_000_000_000_000, "b.md", "B"
            ),
        )

    runtime.write_receipts = write_receipts
    controller = LibraryNotesSyncController(
        runtime=runtime,
        import_controller=_ImportController(),
    )

    await controller.refresh_receipts()

    assert [r.relative_path for r in controller.snapshot.write_receipts] == ["b.md"]


# --- task-32604 fix round 1: the three edges of sync_now's new status line ---


def _paged_runtime(target_status: str, target_action: str) -> _Runtime:
    """A runtime whose target root sits on page 2 of the bounded root list."""

    runtime = _Runtime()
    runtime.snapshot = lambda: NotesSyncRuntimeSnapshot(
        "active",
        "sync_now",
        tuple(
            NotesSyncRootRuntimeSnapshot(f"root-{index}", "up_to_date", "sync_now")
            for index in range(_ROOT_PAGE_SIZE)
        )
        + (NotesSyncRootRuntimeSnapshot("root-tail", target_status, target_action),),
    )
    return runtime


async def test_check_reads_its_row_from_every_root_not_just_the_visible_page() -> None:
    """Minor 3: a root on page 2 must not fall back to "review_changes"."""

    runtime = _paged_runtime("up_to_date", "sync_now")
    controller = LibraryNotesSyncController(
        runtime=runtime,
        import_controller=_ImportController(),
    )

    await controller.sync_now("root-tail")

    assert controller.snapshot.status_line == "Nothing to review."
    assert controller.snapshot.phase == "roots"


async def test_an_unlabelled_review_keeps_the_user_on_the_roots_list() -> None:
    """Minor 4: nothing should land on a review that cannot be applied."""

    runtime = _Runtime()

    async def refuse_labels(root_id: str, token: str) -> tuple[RuntimeConflictLabel, ...]:
        raise RuntimeError("labels unavailable")

    runtime.conflict_labels = refuse_labels
    runtime.snapshot = lambda: NotesSyncRuntimeSnapshot(
        "active",
        "sync_now",
        (
            NotesSyncRootRuntimeSnapshot(
                "root-1", "needs_attention", "review_changes"
            ),
        ),
    )
    controller = LibraryNotesSyncController(
        runtime=runtime,
        import_controller=_ImportController(),
    )
    runtime.check_plan = ReconciliationPlan(
        root_id="root-1",
        observation_token=TOKEN,
        safe_actions=(),
        attention=(
            ReconciliationAttention(
                kind=ReconciliationAttentionKind.CONFLICT,
                reason_code="both_sides_changed",
                binding_id="bind-1",
            ),
        ),
        skips=(),
        managed_placement_effects=(),
        deletion_groups=(),
    )

    await controller.sync_now("root-1")

    assert controller.snapshot.status_line == (
        "Conflict details are unavailable. Check again."
    )
    assert controller.snapshot.phase == "roots"


async def test_a_deletion_only_review_is_counted_not_reported_as_zero() -> None:
    """Minor 5: review_changes with no apply-kind action still has a count."""

    runtime = _Runtime()
    runtime.snapshot = lambda: NotesSyncRuntimeSnapshot(
        "active",
        "sync_now",
        (
            NotesSyncRootRuntimeSnapshot(
                "root-1", "needs_attention", "review_changes"
            ),
        ),
    )
    deletion = ReconciliationAttention(
        kind=ReconciliationAttentionKind.DELETION_REVIEW,
        reason_code="file_deleted",
        binding_id="bind-1",
    )
    runtime.check_plan = ReconciliationPlan(
        root_id="root-1",
        observation_token=TOKEN,
        safe_actions=(),
        attention=(),
        skips=(),
        managed_placement_effects=(),
        deletion_groups=(DeletionGroup(items=(deletion,)),),
    )
    controller = LibraryNotesSyncController(
        runtime=runtime,
        import_controller=_ImportController(),
    )

    await controller.sync_now("root-1")

    assert controller.snapshot.status_line == (
        "Manual check finished. 1 change to review."
    )
    assert controller.snapshot.phase == "review"


async def test_restating_a_row_reads_every_root_not_just_the_visible_page() -> None:
    """Round 2 re-review: the one-page lookup survived in ``_restate_root``.

    Its offline/unsupported/paused caller is new in task-32604, so a finished
    check on a root past page 1 left "Checking changes…" standing forever.
    """

    runtime = _paged_runtime("offline", "reconnect_folder")
    controller = LibraryNotesSyncController(
        runtime=runtime,
        import_controller=_ImportController(),
    )

    await controller.sync_now("root-tail")

    assert controller.snapshot.phase == "roots"
    assert controller.snapshot.status_line == (
        "⚠ Offline · Next: Reconnect folder."
    )


async def test_a_root_is_not_up_to_date_when_nothing_is_watching_it() -> None:
    """Round 2 (promoted Minor 8): the P0's lie, one level up.

    A dead watcher leaves ``note_changed`` refusing silently, so an editor
    save never reaches disk -- while the row goes on rendering the last
    status it PUBLISHED. Only the reassuring label is rewritten; ``status``
    and ``next_action`` still drive which controls the canvas offers.
    """

    runtime = _Runtime()
    runtime.snapshot = lambda: NotesSyncRuntimeSnapshot(
        "failed",
        "sync_now",
        (NotesSyncRootRuntimeSnapshot("root-1", "up_to_date", "sync_now"),),
    )
    controller = LibraryNotesSyncController(
        runtime=runtime,
        import_controller=_ImportController(),
    )

    row = controller.snapshot.roots[0]

    assert row.status_label == "⚠ Sync stopped"
    assert row.status_label != "✓ Up to date"
    # The row still offers Check changes -- the way out of exactly this state.
    assert row.status == "up_to_date"
    assert row.next_action == "sync_now"
    assert row.next_action_label == "Check changes"


async def test_a_watching_runtime_still_says_up_to_date() -> None:
    """The negative control for the row above: no blanket relabelling."""

    controller = LibraryNotesSyncController(
        runtime=_Runtime(),
        import_controller=_ImportController(),
    )

    assert controller.snapshot.roots[0].status_label == "✓ Up to date"


@pytest.mark.parametrize(
    ("runtime_status", "expected_label"),
    (
        ("active", "✓ Up to date"),
        # Round 3: `_start_once` publishes each root's up_to_date INSIDE its
        # loop and sets "active" only after it, so a just-reconciled root is
        # seen mid-startup. It has not stopped -- it has not finished.
        ("starting", "◌ Starting"),
        ("failed", "⚠ Sync stopped"),
        ("stopping", "⚠ Sync stopped"),
        ("stopped", "⚠ Sync stopped"),
        ("not_configured", "⚠ Sync stopped"),
    ),
)
async def test_every_runtime_status_labels_a_clean_root_honestly(
    runtime_status: str, expected_label: str
) -> None:
    """Round 3 ruling 1: neither a false "up to date" nor a false alarm."""

    runtime = _Runtime()
    runtime.snapshot = lambda: NotesSyncRuntimeSnapshot(
        runtime_status,
        "sync_now",
        (NotesSyncRootRuntimeSnapshot("root-1", "up_to_date", "sync_now"),),
    )
    controller = LibraryNotesSyncController(
        runtime=runtime,
        import_controller=_ImportController(),
    )

    row = controller.snapshot.roots[0]

    assert row.status_label == expected_label
    # Whatever the label, the controls the canvas offers are unchanged.
    assert (row.status, row.next_action) == ("up_to_date", "sync_now")


async def test_a_migration_review_with_a_refused_candidate_holds_activate_and_names_the_file() -> None:
    """TASK-34000.16 fix round 1, I-2: the controller never asks the runtime to
    activate while a migrated candidate's file is a per-file skip; the status
    line names the file and what to do."""

    from tldw_chatbook.Library.library_notes_lasting_sync_state import (
        migration_activation_blocked_line,
    )
    from tldw_chatbook.Notes.notes_sync_reconciler import ReconciliationItemSkip

    runtime = _Runtime()
    runtime.snapshot = lambda: NotesSyncRuntimeSnapshot(
        "active",
        "sync_now",
        (NotesSyncRootRuntimeSnapshot("root-1", "paused", "review_migration"),),
    )
    runtime.check_plan = ReconciliationPlan(
        root_id="root-1",
        observation_token=TOKEN,
        safe_actions=(
            NotesSyncAction("act-1", NotesSyncActionKind.NO_CHANGE, "bind-1"),
        ),
        attention=(),
        skips=(),
        managed_placement_effects=(),
        deletion_groups=(),
        # Fix round 2 (R2-2): only a CANDIDATE's own file (``bound``) holds
        # Activate; the runtime marks it so.
        item_skips=(ReconciliationItemSkip("b.md", "mixed_newlines", bound=True),),
    )
    controller = LibraryNotesSyncController(
        runtime=runtime,
        import_controller=_ImportController(),
    )

    await controller.check_migration("root-1")
    review = controller.snapshot.review
    expected_line = migration_activation_blocked_line(
        ("b.md · Mixed line endings — save it with one style",)
    )
    assert review.activation is True
    assert review.activation_blockers == (
        "b.md · Mixed line endings — save it with one style",
    )
    assert review.can_activate is False
    assert controller.snapshot.status_line == expected_line

    await controller.activate_root("root-1", TOKEN)

    assert ("activate_root", "root-1", TOKEN) not in runtime.calls
    assert controller.snapshot.phase == "review"
    assert controller.snapshot.status_line == expected_line


@pytest.mark.parametrize(
    "phase", ("configure", "review", "receipt", "history", "roots")
)
async def test_begin_add_from_files_resets_every_settled_phase(
    phase: str,
) -> None:
    """TASK-34000.17: one entry means "start Add from files".

    The phase used to be ``choose`` exactly once, at construction; every
    settled phase a previous walk left behind (the receipt, the configure
    form, ``roots`` after "Nothing to review." or a failed Recovery, the
    history page) was what the next Add from files reopened on. Resetting
    keeps the durable things the roots list shows -- the root rows, their
    paging and the write receipts -- and advances the lifecycle epoch so a
    late result from the abandoned walk cannot land on the fresh chooser.
    The Resolution history page and the Receipts rows are lifecycle-scoped
    (``_invalidate_receipt_history`` drops them on every unbound lifecycle,
    ``abandon_setup`` and ``return_to_roots`` included), so this entry resets
    them like every other exit rather than resurrecting a page the lifecycle
    just invalidated.
    """

    runtime = _Runtime()
    published: list[str] = []
    controller = LibraryNotesSyncController(
        runtime=runtime,
        import_controller=_ImportController(),
        publish_snapshot=lambda snapshot: published.append(snapshot.phase),
    )
    controller.refresh_roots()
    history = LastingSyncHistory("root-1", (), 2, False, False)
    receipts = (LastingSyncWriteReceipt("12:00", "Updated file", "a.md", "A"),)
    controller._state = replace(  # noqa: SLF001 - the phase a walk left behind
        controller.snapshot,
        phase=phase,
        status_line="Sync root activated.",
        receipt_line="3 applied · listed under Receipts",
        history=history,
        write_receipts=receipts,
        root_page=1,
        root_page_count=1,
    )
    roots = controller.snapshot.roots
    assert roots, "the fake runtime seeds one root"
    epoch_before = controller._lifecycle_epoch  # noqa: SLF001
    published.clear()

    assert controller.begin_add_from_files() is True

    snapshot = controller.snapshot
    assert snapshot.phase == "choose"
    assert snapshot.status_line == "Nothing chosen yet."
    assert snapshot.receipt_line == ""
    assert snapshot.roots == roots
    assert snapshot.root_page == 1
    assert snapshot.root_page_count == 1
    assert snapshot.history == LastingSyncHistory()
    assert snapshot.receipts == ()
    assert snapshot.write_receipts == receipts
    assert snapshot.lasting_available is True
    assert published == ["choose"]
    assert controller._lifecycle_epoch > epoch_before  # noqa: SLF001


@pytest.mark.parametrize("phase", ("checking", "activating"))
async def test_begin_add_from_files_keeps_a_running_step(phase: str) -> None:
    """TASK-34000.17 AC#2: a check or activation still running is shown, not reset."""

    runtime = _Runtime()
    published: list[str] = []
    controller = LibraryNotesSyncController(
        runtime=runtime,
        import_controller=_ImportController(),
        publish_snapshot=lambda snapshot: published.append(snapshot.phase),
    )
    controller._state = replace(  # noqa: SLF001 - a step in flight
        controller.snapshot, phase=phase, status_line="Checking changes…"
    )
    epoch_before = controller._lifecycle_epoch  # noqa: SLF001
    published.clear()

    assert controller.begin_add_from_files() is False

    assert controller.snapshot.phase == phase
    assert controller.snapshot.status_line == "Checking changes…"
    assert published == []
    assert controller._lifecycle_epoch == epoch_before  # noqa: SLF001


@pytest.mark.parametrize("phase", ("checking", "activating"))
async def test_the_folder_list_keeps_a_running_step(phase: str) -> None:
    """TASK-34000.72: opening or paging the list does not end a running step."""

    controller = LibraryNotesSyncController(
        runtime=_Runtime(), import_controller=_ImportController()
    )
    controller.refresh_roots()
    controller._state = replace(controller.snapshot, phase=phase)  # noqa: SLF001
    epoch = controller._lifecycle_epoch  # noqa: SLF001

    controller.return_to_roots()
    controller.set_root_page(1)

    assert controller.snapshot.phase == phase
    assert controller._lifecycle_epoch == epoch  # noqa: SLF001


@pytest.mark.parametrize("held", ("review_setup", "conflict_labels"))
async def test_a_setup_review_that_comes_too_late_lets_go_of_its_folder(
    held: str,
) -> None:
    """TASK-34000.72: the screen went away during the check, so no page will
    ever release the folder the review holds."""

    runtime = _Runtime()
    started = asyncio.Event()
    release = asyncio.Event()

    async def review_setup(_setup: object) -> ReconciliationPlan:
        return _conflict_plan(root_id="provisional-root", token=TOKEN)

    runtime.review_setup = review_setup
    answer = getattr(runtime, held)

    async def delayed(*args: object) -> object:
        started.set()
        await release.wait()
        return await answer(*args)

    setattr(runtime, held, delayed)
    controller = LibraryNotesSyncController(
        runtime=runtime, import_controller=_ImportController()
    )
    controller.choose_relationship("keep_synced")
    controller.set_setup("display_name", "Held")
    controller.set_setup("folder", "/tmp/held")
    pending = asyncio.create_task(controller.check_setup())
    await wait_for_signal(started, what="setup review start")

    controller.invalidate_for_remount()
    release.set()
    await pending

    assert ("abandon_setup", "provisional-root") in runtime.calls
    assert controller.snapshot.phase != "review"


@pytest.mark.parametrize("left", ("during the check", "on its review"))
async def test_a_folder_that_cannot_be_released_is_logged(left: str) -> None:
    """TASK-34000.72: the folder stays locked until a restart, as a repeated
    release gets the same answer, so the log has to say so."""

    from loguru import logger

    runtime = _Runtime()
    started = asyncio.Event()
    release = asyncio.Event()

    async def review_setup(_setup: object) -> ReconciliationPlan:
        started.set()
        await release.wait()
        return _conflict_plan(root_id="provisional-root", token=TOKEN)

    async def refuse(_root_id: str) -> None:
        raise RuntimeError("lock_release_failed in /Users/someone/private")

    runtime.review_setup = review_setup
    runtime.abandon_setup = refuse
    controller = LibraryNotesSyncController(
        runtime=runtime, import_controller=_ImportController()
    )
    controller.choose_relationship("keep_synced")
    controller.set_setup("display_name", "Held")
    controller.set_setup("folder", "/tmp/held")
    lines: list[str] = []
    sink_id = logger.add(lambda message: lines.append(str(message)), level="WARNING")
    try:
        pending = asyncio.create_task(controller.check_setup())
        await wait_for_signal(started, what="setup review start")
        if left == "during the check":
            controller.invalidate_for_remount()
        release.set()
        await pending
        if left == "on its review":
            await controller.abandon_setup()
    finally:
        logger.remove(sink_id)

    (line,) = (line for line in lines if "setup folder not released" in line)
    assert "RuntimeError" in line
    assert "private" not in line


@pytest.mark.parametrize(
    "method", ("pause_root", "resolve_cleanup", "apply_reviewed", "request_sync_now")
)
async def test_an_action_that_ends_after_its_page_was_left_clears_the_old_failure(
    method: str,
) -> None:
    """TASK-34000.72: the row must not go on saying "Check failed" over a
    folder the action has just put right."""

    runtime = _Runtime()
    lines: list[str] = []
    controller = LibraryNotesSyncController(
        runtime=runtime,
        import_controller=_ImportController(),
        publish_snapshot=lambda snapshot: lines.append(snapshot.status_line),
    )
    await controller.check_root("root-1")
    controller._record_root_failure(  # noqa: SLF001 - an earlier refusal
        "root-1", RuntimeError("root_paused"), verb="Check"
    )
    failed = controller.snapshot.roots[0].status_label
    started = asyncio.Event()
    release = asyncio.Event()
    answer = getattr(runtime, method)

    async def delayed(*args: object) -> object:
        started.set()
        await release.wait()
        return await answer(*args)

    setattr(runtime, method, delayed)
    step = {
        "pause_root": lambda: controller.pause_root("root-1"),
        "resolve_cleanup": lambda: controller.resolve_cleanup("root-1", "op"),
        "apply_reviewed": lambda: controller.apply_reviewed("root-1", TOKEN),
        "request_sync_now": lambda: controller.sync_now("root-1"),
    }[method]
    lines.clear()
    pending = asyncio.create_task(step())
    await wait_for_signal(started, what=f"{method} start")
    assert lines and lines[-1].endswith("…"), "the page does not say it is running"

    await controller.abandon_setup()
    lines.clear()
    release.set()
    await pending

    assert lines, "the corrected row was never published"
    assert controller.snapshot.roots[0].status_label != failed


async def test_pause_ends_on_the_rows_own_state() -> None:
    """TASK-34000.72: "Working on the folder…" does not stay behind."""

    runtime = _Runtime()
    controller = LibraryNotesSyncController(
        runtime=runtime, import_controller=_ImportController()
    )
    controller.refresh_roots()
    await controller.pause_root("root-1")
    row = controller.snapshot.roots[0]
    assert controller.snapshot.status_line == (
        f"{row.status_label} · Next: {row.next_action_label}."
    )


async def test_an_activation_that_succeeds_without_its_page_is_a_success() -> None:
    """TASK-34000.72: the caller reports ``False`` to the user as a failure,
    and the Notes list re-reads the notes the activation wrote."""

    runtime = _Runtime()
    refreshed: list[bool] = []
    controller = LibraryNotesSyncController(
        runtime=runtime,
        import_controller=_ImportController(),
        refresh_notes=lambda: refreshed.append(True),
    )
    await controller.check_migration("root-1")
    started = asyncio.Event()
    release = asyncio.Event()

    async def activate(_root_id: str, _token: str) -> NotesSyncControlResult:
        started.set()
        await release.wait()
        return NotesSyncControlResult(True, "up_to_date", "sync_now")

    runtime.activate_root = activate
    pending = asyncio.create_task(controller.activate_root("root-1", TOKEN))
    await wait_for_signal(started, what="notes activation start")
    controller.invalidate_for_remount()
    release.set()

    assert await pending is True
    assert refreshed == [True]
