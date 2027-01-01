from __future__ import annotations

import asyncio
import threading
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest

from Tests.UI.background_signals import wait_for_signal
from tldw_chatbook.Notes.note_import_execution_models import (
    ImportExecutionReceipt,
    ImportSessionState,
    approve_note_import_plan,
)
from tldw_chatbook.Notes.note_import_plan_models import (
    ImportAction,
    ImportBounds,
    ImportClassification,
    ImportMatch,
    ImportMatchKind,
    ImportPreviewItem,
    ImportSource,
    ImportSourceKind,
    NoteImportPlan,
    ParsedNotePayload,
    ProposedFolderMembership,
    RootCollisionState,
)
from tldw_chatbook.Notes import note_import_planner
from tldw_chatbook.UI.Library_Modules.library_note_import_controller import (
    LibraryNoteImportController,
)


BOUNDS = ImportBounds(
    max_files=20,
    max_file_bytes=1024 * 1024,
    max_total_bytes=4 * 1024 * 1024,
    max_depth=8,
)


def _plan(path: Path) -> NoteImportPlan:
    item = ImportPreviewItem(
        item_id="item-000001",
        source=ImportSource(
            kind=ImportSourceKind.SELECTED_FILE,
            display_path=path.name,
            source_path=path,
        ),
        payloads=(ParsedNotePayload(title="One", content="Body"),),
        memberships=(
            ProposedFolderMembership(payload_index=0, folder_segments=("Inbox",)),
        ),
        classification=ImportClassification.NEW,
        reason="New source",
        default_action=ImportAction.CREATE_NEW,
        selected_action=ImportAction.CREATE_NEW,
        allowed_actions=(ImportAction.SKIP, ImportAction.CREATE_NEW),
        match=None,
        replace_content=False,
        add_membership=True,
    )
    return NoteImportPlan(
        bounds=BOUNDS,
        items=(item,),
        proposed_folder_paths=(("Inbox",),),
    )


class _FolderRepository:
    def __init__(self) -> None:
        self.calls: list[tuple[int, int]] = []

    def list_children(self, *, parent_id: None, limit: int, offset: int):
        assert parent_id is None
        self.calls.append((limit, offset))
        folders = (
            (SimpleNamespace(name="Inbox"), SimpleNamespace(name="Reference"))
            if offset == 0
            else (SimpleNamespace(name="Later"),)
        )
        return SimpleNamespace(
            folders=folders,
            next_folder_offset=2 if offset == 0 else None,
        )


class _Executor:
    def __init__(
        self,
        calls: list[object],
        receipt: ImportExecutionReceipt,
        error: Exception | None = None,
    ) -> None:
        self.calls = calls
        self.receipt = receipt
        self.error = error

    session_id = str(uuid4())

    def execute(self, approved, *, cancel_event, progress_callback, on_admitted):
        self.calls.append(("execute", approved, cancel_event))
        if self.error is not None:
            raise self.error
        on_admitted(self.session_id)
        return replace(self.receipt, approval_id=approved.approval_id)

    def retry_failed(
        self,
        approved,
        *,
        cancel_event,
        progress_callback,
        expected_session_id,
        on_admitted,
    ):
        assert expected_session_id == self.session_id
        on_admitted(self.session_id)
        self.calls.append(("retry", approved, cancel_event))
        return replace(self.receipt, approval_id=approved.approval_id)


def _receipt(*, retryable: int = 0) -> ImportExecutionReceipt:
    failed = retryable
    state = (
        ImportSessionState.NEEDS_ATTENTION if failed else ImportSessionState.COMPLETED
    )
    return ImportExecutionReceipt(
        approval_id=str(uuid4()),
        state=state,
        total=1,
        completed=1,
        imported=0 if failed else 1,
        updated=0,
        skipped=0,
        failed=failed,
        retryable=retryable,
    )


def _controller(
    *,
    plan: NoteImportPlan,
    calls: list[object],
    repository: _FolderRepository,
    receipt: ImportExecutionReceipt | None = None,
    executor_error: Exception | None = None,
    planning_error: Exception | None = None,
    review_note_reader=None,
    bounds: ImportBounds = BOUNDS,
    vault_detected: bool = False,
) -> LibraryNoteImportController:
    published: list[object] = []
    executor = _Executor(calls, receipt or _receipt(), executor_error)

    def discover(paths, bounds, *, obsidian_mode=False):
        calls.append(("discover", tuple(paths), bounds, obsidian_mode))
        if planning_error is not None:
            raise planning_error
        return SimpleNamespace(vault_detected=vault_detected)

    def parse(
        discovery,
        bounds,
        *,
        destination_folder_segments=None,
        obsidian_mode=False,
    ):
        calls.append(
            (
                "parse",
                discovery,
                bounds,
                tuple(destination_folder_segments or ()),
                obsidian_mode,
            )
        )
        return "batch"

    def classify(batch, bounds, *, prior_observations=()):
        calls.append(("classify", batch, bounds, tuple(prior_observations)))
        return plan

    class Receipts:
        def prior_observations_for_plan_read_only(self, preview):
            calls.append(("observe-read-only", preview))
            return ("prior",)

        def inspect_approved_read_only(self, approved):
            return None

        def close(self):
            pass

    ledger = Receipts()

    def analyze(preview, names):
        calls.append(("analyze", preview, tuple(names)))
        return preview

    def approve(preview):
        approved = approve_note_import_plan(preview)
        calls.append(("approve", preview, approved))
        return approved

    controller = LibraryNoteImportController(
        bounds=bounds,
        database=lambda: "database",
        folder_repository=lambda: repository,
        receipt_repository=lambda: ledger,
        discover_import_sources=discover,
        parse_import_sources=parse,
        classify_import_batch=classify,
        analyze_root_collision=analyze,
        resolve_root_collision=lambda *args, **kwargs: args[0],
        confirm_uncertain_match=lambda preview, item_id: preview,
        apply_item_override=lambda preview, item_id, action, **kwargs: preview,
        approve_note_import_plan=approve,
        executor_factory=lambda db, folders, receipts: executor,
        publish_snapshot=published.append,
        refresh_after_settlement=lambda: calls.append("refresh"),
        review_note_reader=review_note_reader,
    )
    controller._published_for_test = published
    return controller


def test_destination_input_keeps_raw_authority_and_publishes_inline_error(
    tmp_path: Path,
) -> None:
    controller = _controller(
        plan=_plan(tmp_path / "one.md"), calls=[], repository=_FolderRepository()
    )
    controller.begin_selection()
    controller.accept_selected_path(tmp_path / "one.md", is_folder=False)

    controller.set_destination("Inbox//Archive")

    assert controller.snapshot.destination_input == "Inbox//Archive"
    assert controller.snapshot.destination_segments == ()
    assert controller.presentation_snapshot.destination == "Inbox//Archive"
    assert controller.presentation_snapshot.destination_error == (
        "Remove the empty folder between separators."
    )
    assert controller.presentation_snapshot.can_check is False


def test_destination_depth_uses_controller_import_bounds_inline(tmp_path: Path) -> None:
    bounds = replace(BOUNDS, max_depth=32)
    controller = _controller(
        plan=_plan(tmp_path / "one.md"),
        calls=[],
        repository=_FolderRepository(),
        bounds=bounds,
    )
    controller.begin_selection()
    controller.accept_selected_path(tmp_path / "one.md", is_folder=False)

    controller.set_destination("/".join(f"folder-{index}" for index in range(34)))

    snapshot = controller.presentation_snapshot
    assert snapshot.can_check is False
    assert snapshot.destination_error == (
        "Use a destination with 33 folder levels or fewer."
    )
    assert snapshot.check_disabled_reason == snapshot.destination_error
    assert "Could not check" not in snapshot.status_line


@pytest.mark.asyncio
async def test_check_builds_target_context_without_reading_note_body(
    tmp_path: Path,
) -> None:
    source = tmp_path / "one.md"
    base = _plan(source)
    matched = replace(
        base.items[0],
        source=replace(base.items[0].source, display_path="alpha/one.md"),
        classification=ImportClassification.CHANGED_REPEAT,
        default_action=ImportAction.CREATE_NEW,
        selected_action=ImportAction.UPDATE_EXISTING,
        allowed_actions=(
            ImportAction.SKIP,
            ImportAction.CREATE_NEW,
            ImportAction.UPDATE_EXISTING,
        ),
        match=ImportMatch(
            kind=ImportMatchKind.EXACT,
            note_id="existing-1",
            note_version=7,
        ),
        replace_content=False,
    )
    plan = replace(base, items=(matched,))
    controller = _controller(
        plan=plan,
        calls=[],
        repository=_FolderRepository(),
        review_note_reader=lambda note_id: SimpleNamespace(
            title="Existing title",
            version=7,
        ),
    )
    controller.begin_selection()
    controller.accept_selected_path(source, is_folder=False)
    controller.set_destination("Inbox")

    await controller.check()

    item = controller.presentation_snapshot.preview_items[0]
    assert item.name == "alpha/one.md"
    assert item.target_label == "Existing note: Existing title (version 7)."
    assert item.effect_summary == "Keep existing content."
    assert item.membership_summary == "Folder placement: add Inbox."


@pytest.mark.asyncio
async def test_collision_rename_requires_valid_non_colliding_name(
    tmp_path: Path,
) -> None:
    source = tmp_path / "one.md"
    collision = RootCollisionState(proposed_label="Inbox", collides=True)
    plan = replace(_plan(source), root_collision=collision)
    controller = _controller(plan=plan, calls=[], repository=_FolderRepository())
    controller.begin_selection()
    controller.accept_selected_path(source, is_folder=False)
    controller.set_destination("Inbox")
    await controller.check()

    controller.set_collision_name("Inbox")
    assert controller.presentation_snapshot.collision_rename_available is False
    assert controller.presentation_snapshot.collision_rename_error == (
        "That folder name already exists. Enter a different name."
    )
    with pytest.raises(ValueError, match="different folder name"):
        controller.set_collision_choice("renamed_root")

    controller.set_collision_name("Fresh")
    assert controller.presentation_snapshot.collision_rename_available is True
    assert controller.presentation_snapshot.collision_rename_error == ""

    controller.set_collision_name("Ｉｎｂｏｘ")
    assert "already exists" in controller.snapshot.collision_rename_error
    controller.set_collision_name("x" * 256)
    assert "255" in controller.snapshot.collision_rename_error


@pytest.mark.asyncio
async def test_check_runs_exact_read_only_planning_sequence_and_pages_roots(
    tmp_path: Path,
) -> None:
    source = tmp_path / "one.md"
    source.write_text("# One\nBody", encoding="utf-8")
    calls: list[object] = []
    repository = _FolderRepository()
    controller = _controller(plan=_plan(source), calls=calls, repository=repository)

    controller.begin_selection()
    controller.accept_selected_path(source, is_folder=False)
    controller.set_destination("Inbox")
    await controller.check()

    assert [entry[0] for entry in calls if isinstance(entry, tuple)] == [
        "discover",
        "parse",
        "classify",
        "observe-read-only",
        "classify",
        "analyze",
    ]
    assert repository.calls == [(500, 0), (500, 2)]
    assert controller.snapshot.phase.value == "review"


@pytest.mark.asyncio
async def test_execution_crosses_approval_only_on_import_and_uses_exact_object(
    tmp_path: Path,
) -> None:
    source = tmp_path / "one.md"
    source.write_text("# One\nBody", encoding="utf-8")
    calls: list[object] = []
    controller = _controller(
        plan=_plan(source), calls=calls, repository=_FolderRepository()
    )
    controller.begin_selection()
    controller.accept_selected_path(source, is_folder=False)
    controller.set_destination("Inbox")
    await controller.check()
    assert not any(call[0] == "approve" for call in calls if isinstance(call, tuple))

    await controller.approve_and_execute()

    approved = next(
        call[2] for call in calls if isinstance(call, tuple) and call[0] == "approve"
    )
    executed = next(
        call[1] for call in calls if isinstance(call, tuple) and call[0] == "execute"
    )
    assert executed is approved
    assert controller.snapshot.phase.value == "receipt"
    assert calls[-1] == "refresh"


@pytest.mark.asyncio
async def test_duplicate_execution_admission_runs_once_and_survives_outer_cancellation(
    tmp_path: Path,
) -> None:
    source = tmp_path / "one.md"
    controller = _controller(
        plan=_plan(source), calls=[], repository=_FolderRepository()
    )
    controller.begin_selection()
    controller.accept_selected_path(source, is_folder=False)
    controller.set_destination("Inbox")
    await controller.check()
    started = asyncio.Event()
    release = threading.Event()
    loop = asyncio.get_running_loop()
    execute_count = 0

    class GatedExecutor:
        def execute(self, approved, *, cancel_event, progress_callback, on_admitted):
            nonlocal execute_count
            execute_count += 1
            on_admitted(str(uuid4()))
            loop.call_soon_threadsafe(started.set)
            assert release.wait(5)
            return replace(_receipt(), approval_id=approved.approval_id)

    controller._executor_factory = lambda *args: GatedExecutor()
    admitted = controller.admit_execution(retry=False)
    duplicate = controller.admit_execution(retry=False)

    assert admitted is not None
    assert duplicate is None
    await wait_for_signal(started, what="note import execution start")
    admitted.cancel()
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await admitted
    await asyncio.shield(controller._execution)

    assert execute_count == 1
    assert controller.snapshot.phase.value == "receipt"


def test_file_accumulation_and_folder_selection_are_mutually_exclusive(
    tmp_path: Path,
) -> None:
    calls: list[object] = []
    controller = _controller(
        plan=_plan(tmp_path / "one.md"),
        calls=calls,
        repository=_FolderRepository(),
    )
    controller.begin_selection()
    controller.accept_selected_path(tmp_path / "one.md", is_folder=False)
    controller.accept_selected_path(tmp_path / "two.md", is_folder=False)
    assert controller.snapshot.selected_count == 2
    assert controller.snapshot.requires_destination is True

    controller.begin_selection()
    controller.accept_selected_path(tmp_path / "folder", is_folder=True)
    assert controller.snapshot.selected_count == 1
    assert controller.snapshot.selection_is_folder is True
    with pytest.raises(ValueError, match="folder"):
        controller.accept_selected_path(tmp_path / "three.md", is_folder=False)


@pytest.mark.asyncio
async def test_retry_uses_retained_approved_plan_and_refreshes_again(
    tmp_path: Path,
) -> None:
    source = tmp_path / "one.md"
    source.write_text("# One\nBody", encoding="utf-8")
    calls: list[object] = []
    controller = _controller(
        plan=_plan(source),
        calls=calls,
        repository=_FolderRepository(),
        receipt=_receipt(retryable=1),
    )
    controller.begin_selection()
    controller.accept_selected_path(source, is_folder=False)
    controller.set_destination("Inbox")
    await controller.check()
    await controller.approve_and_execute()
    executed = next(
        call[1] for call in calls if isinstance(call, tuple) and call[0] == "execute"
    )

    await controller.retry_failed()

    retried = next(
        call[1] for call in calls if isinstance(call, tuple) and call[0] == "retry"
    )
    assert retried is executed
    assert calls.count("refresh") == 2


@pytest.mark.asyncio
async def test_duplicate_retry_admission_keeps_one_to_thread_call_running(
    tmp_path: Path,
) -> None:
    source = tmp_path / "one.md"
    controller = _controller(
        plan=_plan(source),
        calls=[],
        repository=_FolderRepository(),
        receipt=_receipt(retryable=1),
    )
    controller.begin_selection()
    controller.accept_selected_path(source, is_folder=False)
    controller.set_destination("Inbox")
    await controller.check()
    await controller.approve_and_execute()
    started = threading.Event()
    release = threading.Event()
    retry_count = 0

    class GatedRetryExecutor:
        def retry_failed(
            self,
            approved,
            *,
            cancel_event,
            progress_callback,
            expected_session_id,
            on_admitted,
        ):
            nonlocal retry_count
            retry_count += 1
            started.set()
            assert release.wait(5)
            on_admitted(expected_session_id)
            return replace(_receipt(), approval_id=approved.approval_id)

    controller._executor_factory = lambda *args: GatedRetryExecutor()
    admitted = controller.admit_execution(retry=True)
    duplicate = controller.admit_execution(retry=True)

    assert admitted is not None
    assert duplicate is None
    assert await asyncio.to_thread(started.wait, 5)
    admitted.cancel()
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await admitted
    await asyncio.shield(controller._execution)

    assert retry_count == 1
    assert controller.snapshot.phase.value == "receipt"


@pytest.mark.asyncio
async def test_executor_failure_restores_review_with_bounded_recovery_copy(
    tmp_path: Path,
) -> None:
    source = tmp_path / "one.md"
    source.write_text("# One\nBody", encoding="utf-8")
    calls: list[object] = []
    controller = _controller(
        plan=_plan(source),
        calls=calls,
        repository=_FolderRepository(),
        executor_error=RuntimeError("private path must not surface"),
    )
    controller.begin_selection()
    controller.accept_selected_path(source, is_folder=False)
    controller.set_destination("Inbox")
    await controller.check()

    await controller.approve_and_execute()

    assert controller.snapshot.phase.value == "review"
    assert controller.presentation_snapshot.status_line == (
        "Import did not start. Review the plan and try again."
    )
    assert "private path" not in repr(controller.presentation_snapshot)


@pytest.mark.asyncio
async def test_planning_failure_returns_to_destination_with_actionable_copy(
    tmp_path: Path,
) -> None:
    source = tmp_path / "one.md"
    source.write_text("# One\nBody", encoding="utf-8")
    controller = _controller(
        plan=_plan(source),
        calls=[],
        repository=_FolderRepository(),
        planning_error=OSError("secret filename"),
    )
    controller.begin_selection()
    controller.accept_selected_path(source, is_folder=False)
    controller.set_destination("Inbox")

    with pytest.raises(OSError):
        await controller.check()

    assert controller.snapshot.phase.value == "destination"
    assert controller.presentation_snapshot.status_line == (
        "Could not check these sources. Review the selection and try again."
    )
    assert "secret filename" not in repr(controller.presentation_snapshot)


@pytest.mark.asyncio
@pytest.mark.parametrize("ends", ["done", "failed", "cancelled"])
async def test_the_vault_setting_shown_is_the_one_the_list_was_read_with(
    tmp_path: Path, ends: str
) -> None:
    """TASK-54217: a check that did not finish left the new setting on the old list."""
    source = tmp_path / "one.md"
    plan, calls = _plan(source), []
    controller = _controller(plan=plan, calls=calls, repository=_FolderRepository())
    controller.begin_selection()
    controller.accept_selected_path(source, is_folder=False)
    controller.set_destination("Inbox")
    await controller.check()
    assert controller.snapshot.obsidian_mode is True
    calls.clear()

    read = controller._plan_selection  # noqa: SLF001 - end the check on purpose
    release = threading.Event()

    def read_then_end(selected):
        result = read(selected)
        if ends == "failed":
            raise OSError
        if ends == "cancelled":
            release.wait(15)
        return result

    controller._plan_selection = read_then_end  # noqa: SLF001
    check = asyncio.create_task(controller.check(obsidian_mode=False))
    if ends == "cancelled":
        await asyncio.sleep(0)
        assert controller.snapshot.obsidian_mode is False  # while it runs
        controller.cancel()
        release.set()
    await asyncio.gather(check, return_exceptions=True)

    assert controller.snapshot.phase.value == "review"
    assert controller.snapshot.plan is plan
    assert controller.snapshot.obsidian_mode is (ends != "done")
    if ends != "cancelled":  # there the read may still be on its way
        assert [call[3] for call in calls if call[0] == "discover"] == [False]


@pytest.mark.asyncio
@pytest.mark.parametrize("reading", [False, True], ids=["before the read", "reading"])
async def test_a_second_press_of_the_vault_switch_keeps_the_reviewed_list(
    tmp_path: Path, reading: bool
) -> None:
    """TASK-54217: the check leaves the review at the press, not when its task runs."""
    source = tmp_path / "one.md"
    controller = _controller(
        plan=_plan(source), calls=[], repository=_FolderRepository()
    )
    controller.begin_selection()
    controller.accept_selected_path(source, is_folder=False)
    controller.set_destination("Inbox")
    await controller.check()
    reviewed = controller.snapshot

    first = asyncio.ensure_future(controller.check(obsidian_mode=False))
    assert controller.admit_execution(retry=False) is None  # its list is gone
    if reading:
        await asyncio.sleep(0)
    second = asyncio.ensure_future(controller.check(obsidian_mode=False))
    await asyncio.sleep(0)
    controller.cancel_check()
    await asyncio.wait({first, second})

    assert controller.snapshot.phase.value == "review"
    assert controller.snapshot.plan is reviewed.plan
    assert controller.snapshot.obsidian_mode is True
    await controller.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("ends", ["cancelled", "failed"])
async def test_an_older_check_that_ends_late_leaves_the_newer_one_its_way_back(
    tmp_path: Path, ends: str
) -> None:
    """TASK-54217: it dropped what the newer one goes back to, which then never ended."""
    source, other = tmp_path / "one.md", tmp_path / "two.md"
    controller = _controller(
        plan=_plan(source), calls=[], repository=_FolderRepository()
    )
    controller.begin_selection()
    controller.accept_selected_path(source, is_folder=False)
    controller.set_destination("Inbox")
    release = threading.Event()

    def read(selected):
        release.wait(15)
        raise OSError

    controller._plan_selection = read  # noqa: SLF001 - hold both reads on purpose
    first = asyncio.ensure_future(controller.check())
    await asyncio.sleep(0)
    # A path picked while the first read still runs leaves CHECKING by itself.
    controller.accept_selected_path(other, is_folder=False, replace=True)
    controller.set_destination("Inbox")
    before = controller.snapshot
    assert before.phase.value == "destination"

    rest = controller.check()
    first.cancel()  # as the exclusive worker does, before the newer one starts
    second = asyncio.ensure_future(rest)
    await asyncio.wait({first})
    await asyncio.sleep(0)
    if ends == "cancelled":
        controller.cancel_check()
    release.set()
    await asyncio.wait({second})

    assert controller.snapshot.phase is before.phase
    assert controller.snapshot.selected_paths == before.selected_paths
    await controller.shutdown()


@pytest.mark.asyncio
async def test_review_mutation_preserves_the_current_bounded_page(
    tmp_path: Path,
) -> None:
    source = tmp_path / "one.md"
    source.write_text("# One\nBody", encoding="utf-8")
    base = _plan(source)
    items = tuple(
        replace(
            base.items[0],
            item_id=f"item-{number:06d}",
            source=replace(
                base.items[0].source,
                # A folder each: a run of interchangeable rows collapses to
                # one summary row and would fit on one page (task-32250).
                display_path=f"folder-{number:02d}/note.md",
            ),
        )
        for number in range(1, 27)
    )
    plan = replace(base, items=items)
    controller = _controller(plan=plan, calls=[], repository=_FolderRepository())
    controller.begin_selection()
    controller.accept_selected_path(source, is_folder=False)
    controller.set_destination("Inbox")
    await controller.check()
    controller.set_page(2)

    controller.set_item_action("item-000026", "skip")

    assert controller.snapshot.page.page_number == 2


@pytest.mark.asyncio
async def test_executor_construction_failure_restores_review_and_clears_cancel(
    tmp_path: Path,
) -> None:
    source = tmp_path / "one.md"
    source.write_text("# One\nBody", encoding="utf-8")
    controller = _controller(
        plan=_plan(source), calls=[], repository=_FolderRepository()
    )
    controller.begin_selection()
    controller.accept_selected_path(source, is_folder=False)
    controller.set_destination("Inbox")
    await controller.check()

    def unavailable(*args):
        raise RuntimeError("private authority detail")

    controller._executor_factory = unavailable
    await controller.approve_and_execute()

    assert controller.snapshot.phase.value == "review"
    assert controller._attempt is None
    assert "private authority" not in repr(controller.presentation_snapshot)


@pytest.mark.asyncio
async def test_cancel_sets_the_executor_event_and_waits_for_partial_receipt(
    tmp_path: Path,
) -> None:
    source = tmp_path / "one.md"
    source.write_text("# One\nBody", encoding="utf-8")
    controller = _controller(
        plan=_plan(source), calls=[], repository=_FolderRepository()
    )
    controller.begin_selection()
    controller.accept_selected_path(source, is_folder=False)
    controller.set_destination("Inbox")
    await controller.check()
    started = asyncio.Event()
    release = threading.Event()
    loop = asyncio.get_running_loop()
    passed_cancel_event = None

    class GatedExecutor:
        def execute(self, approved, *, cancel_event, progress_callback, on_admitted):
            nonlocal passed_cancel_event
            passed_cancel_event = cancel_event
            on_admitted(str(uuid4()))
            loop.call_soon_threadsafe(started.set)
            assert release.wait(5)
            return replace(_receipt(), approval_id=approved.approval_id)

    controller._executor_factory = lambda *args: GatedExecutor()
    execution = asyncio.create_task(controller.approve_and_execute())
    await wait_for_signal(started, what="note import cancellation start")

    controller.cancel()

    assert passed_cancel_event is not None and passed_cancel_event.is_set()
    assert controller.snapshot.phase.value == "importing"
    assert controller.snapshot.cancel_requested is True
    assert controller.presentation_snapshot.can_cancel is False
    assert controller.presentation_snapshot.status_line == (
        "Stopping after the current item…"
    )

    release.set()
    await execution
    assert controller.snapshot.phase.value == "receipt"


# --- task-32134 / task-32135 review of the wave -------------------------


def _grouped_plan(source: Path) -> NoteImportPlan:
    """One plan of 30 NEW items, so page 1 holds 25 of them and page 2 five.

    A folder each: interchangeable rows in one folder collapse to a single
    summary row and would then all fit on one page (task-32250).
    """
    base = _plan(source)
    items = tuple(
        replace(
            base.items[0],
            item_id=f"item-{number:06d}",
            source=replace(
                base.items[0].source,
                display_path=f"folder-{number:02d}/note.md",
            ),
        )
        for number in range(1, 31)
    )
    return replace(base, items=items)


def _real_override_controller(plan: NoteImportPlan) -> LibraryNoteImportController:
    """Bind the real planner override so bulk actions can be observed."""
    controller = _controller(plan=plan, calls=[], repository=_FolderRepository())
    controller._apply_override = note_import_planner.apply_item_override
    return controller


@pytest.mark.asyncio
async def test_group_action_changes_exactly_the_rendered_page(tmp_path: Path) -> None:
    """Skip all settles the rows its header counted, and no others."""
    source = tmp_path / "one.md"
    source.write_text("# One\nBody", encoding="utf-8")
    controller = _real_override_controller(_grouped_plan(source))
    controller.begin_selection()
    controller.accept_selected_path(source, is_folder=False)
    controller.set_destination("Inbox")
    await controller.check()

    controller.set_group_action("new", "skip")

    items = controller.snapshot.plan.items
    assert [item.selected_action for item in items[:25]] == [ImportAction.SKIP] * 25
    assert [item.selected_action for item in items[25:]] == [
        ImportAction.CREATE_NEW
    ] * 5
    # Skip cannot carry effects, and Create new must approve membership.
    assert all(not item.replace_content for item in items[:25])
    assert all(not item.add_membership for item in items[:25])

    controller.set_page(2)
    controller.set_group_action("new", "create_new")

    items = controller.snapshot.plan.items
    assert [item.selected_action for item in items[:25]] == [ImportAction.SKIP] * 25
    assert all(item.add_membership for item in items[25:])


@pytest.mark.asyncio
async def test_group_action_ignores_classes_it_did_not_name(tmp_path: Path) -> None:
    """A Skip all on one class leaves every other class alone."""
    source = tmp_path / "one.md"
    source.write_text("# One\nBody", encoding="utf-8")
    plan = _grouped_plan(source)
    unsupported = replace(
        plan.items[0],
        item_id="item-000099",
        source=replace(plan.items[0].source, display_path="cover.png"),
        payloads=(),
        memberships=(),
        classification=ImportClassification.UNSUPPORTED,
        default_action=ImportAction.SKIP,
        selected_action=ImportAction.SKIP,
        allowed_actions=(ImportAction.SKIP,),
        add_membership=False,
    )
    controller = _real_override_controller(
        replace(plan, items=(unsupported, *plan.items[:3]))
    )
    controller.begin_selection()
    controller.accept_selected_path(source, is_folder=False)
    controller.set_destination("Inbox")
    await controller.check()

    controller.set_group_action("unsupported", "skip")

    actions = [item.selected_action for item in controller.snapshot.plan.items]
    assert actions == [ImportAction.SKIP, *([ImportAction.CREATE_NEW] * 3)]


@pytest.mark.asyncio
async def test_group_action_outside_review_is_refused(tmp_path: Path) -> None:
    """A stale bulk press cannot mutate a plan that is not under review."""
    source = tmp_path / "one.md"
    source.write_text("# One\nBody", encoding="utf-8")
    controller = _real_override_controller(_grouped_plan(source))
    controller.begin_selection()
    controller.accept_selected_path(source, is_folder=False)

    with pytest.raises(ValueError):
        controller.set_group_action("new", "skip")


@pytest.mark.asyncio
async def test_group_action_refuses_a_classification_it_cannot_name(
    tmp_path: Path,
) -> None:
    """An unknown group is rejected, not silently applied to nothing."""
    source = tmp_path / "one.md"
    source.write_text("# One\nBody", encoding="utf-8")
    controller = _real_override_controller(_grouped_plan(source))
    controller.begin_selection()
    controller.accept_selected_path(source, is_folder=False)
    controller.set_destination("Inbox")
    await controller.check()
    before = [item.selected_action for item in controller.snapshot.plan.items]

    with pytest.raises(ValueError):
        controller.set_group_action("not-a-classification", "skip")

    assert [item.selected_action for item in controller.snapshot.plan.items] == before


@pytest.mark.asyncio
async def test_clear_selection_resets_the_selection_and_cached_folder_names(
    tmp_path: Path,
) -> None:
    """Clear drops the selection, plan and cached root names, keeping the receipt."""
    source = tmp_path / "one.md"
    source.write_text("# One\nBody", encoding="utf-8")
    controller = _real_override_controller(_grouped_plan(source))
    controller.begin_selection()
    controller.accept_selected_path(source, is_folder=False)
    controller.set_destination("Inbox")
    await controller.check()
    assert controller._existing_top_level_names

    controller.clear_selection()

    snapshot = controller.snapshot
    assert snapshot.selected_paths == ()
    assert snapshot.selection_is_folder is False
    assert snapshot.plan is None
    assert controller._existing_top_level_names == ()
    assert controller.presentation_snapshot.status_line == (
        "Choose one or more files, or one folder."
    )


def test_change_selection_keeps_the_old_source_until_a_path_returns(
    tmp_path: Path,
) -> None:
    """A cancelled Change selection picker leaves the selection untouched."""
    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    second.mkdir()
    controller = _controller(
        plan=_plan(tmp_path / "one.md"), calls=[], repository=_FolderRepository()
    )
    controller.begin_selection()
    controller.accept_selected_path(first, is_folder=True)

    # Cancel: the screen's picker callback never runs, so nothing changes.
    assert controller.snapshot.selected_paths == (first,)

    controller.accept_selected_path(second, is_folder=True, replace=True)

    assert controller.snapshot.selected_paths == (second,)
    assert controller.snapshot.selection_is_folder is True


# --- task-32262 (collision panel default) ---------------------------------


def _directory_plan(root: str = "Inbox") -> NoteImportPlan:
    item = ImportPreviewItem(
        item_id="item-000001",
        source=ImportSource(
            kind=ImportSourceKind.DIRECTORY_MEMBER,
            display_path=f"{root}/one.md",
            source_path=Path("/private/import") / root / "one.md",
        ),
        payloads=(ParsedNotePayload(title="One", content="Body"),),
        memberships=(
            ProposedFolderMembership(payload_index=0, folder_segments=(root,)),
        ),
        classification=ImportClassification.NEW,
        reason="New source",
        default_action=ImportAction.CREATE_NEW,
        selected_action=ImportAction.CREATE_NEW,
        allowed_actions=(ImportAction.SKIP, ImportAction.CREATE_NEW),
        match=None,
        replace_content=False,
        add_membership=True,
    )
    return NoteImportPlan(
        bounds=BOUNDS,
        items=(item,),
        proposed_folder_paths=((root,),),
    )


@pytest.mark.asyncio
async def test_a_detected_collision_opens_with_the_safe_default_selected(
    tmp_path: Path,
) -> None:
    """task-32262 AC#3: no error against an untouched field, a default chosen.

    The real planner analyses and resolves here -- a stub would not prove the
    default the review actually opens with.
    """
    from tldw_chatbook.Notes.note_import_planner import (
        analyze_root_collision,
        resolve_root_collision,
    )

    controller = _controller(
        plan=_directory_plan(), calls=[], repository=_FolderRepository()
    )
    controller._analyze_collision = analyze_root_collision
    controller._resolve_collision = resolve_root_collision
    controller.begin_selection()
    controller.accept_selected_path(tmp_path, is_folder=True)

    await controller.check()

    projected = controller.presentation_snapshot
    assert projected.collision_kind == "root"
    assert projected.collision_choice == "unique_sibling"
    assert projected.collision_rename_input == ""
    assert projected.collision_rename_error == ""
    assert "Inbox (2)" in projected.collision_reason
    assert projected.can_import is True


def _with_update_target(plan: NoteImportPlan) -> NoteImportPlan:
    item = plan.items[0]
    return replace(
        plan,
        items=(
            replace(
                item,
                classification=ImportClassification.CHANGED_REPEAT,
                match=ImportMatch(
                    kind=ImportMatchKind.EXACT, note_id="note-1", note_version=7
                ),
                allowed_actions=(*item.allowed_actions, ImportAction.UPDATE_EXISTING),
            ),
        ),
    )


async def _folder_only_review(plan: NoteImportPlan, *, as_folder: bool = False):
    calls = []
    controller = _controller(
        plan=plan,
        calls=calls,
        repository=_FolderRepository(),
        review_note_reader=lambda _note_id: SimpleNamespace(
            title="Existing", content="Existing body", version=7
        ),
    )
    controller._apply_override = note_import_planner.apply_item_override
    controller._analyze_collision = note_import_planner.analyze_root_collision
    controller._resolve_collision = note_import_planner.resolve_root_collision
    controller.begin_selection()
    selection = plan.items[0].source.source_path
    controller.accept_selected_path(
        selection.parent if as_folder else selection, is_folder=as_folder
    )
    if not as_folder:
        controller.set_destination("Inbox")
    await controller.check()
    return controller, calls


@pytest.mark.asyncio
async def test_folder_only_update_uses_the_reviewed_membership(tmp_path: Path) -> None:
    draft = _with_update_target(_plan(tmp_path / "one.md"))
    controller, _calls = await _folder_only_review(draft)
    item = draft.items[0]
    controller.set_item_action(item.item_id, ImportAction.SKIP.value)
    controller.set_item_action(item.item_id, ImportAction.UPDATE_EXISTING.value)

    chosen = controller.snapshot.plan.items[0]
    assert chosen.selected_action is ImportAction.UPDATE_EXISTING
    assert (chosen.replace_content, chosen.add_membership) == (False, True)
    assert chosen.memberships == item.memberships


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("durable", "admitted", "phase", "action"),
    [
        ("absent", False, "review", ""),
        ("absent", True, "interrupted", "Retry recovery"),
        ("unreadable", False, "interrupted", "Retry recovery"),
        ("running", True, "interrupted", "Retry unfinished items"),
        ("all_settled", True, "interrupted", "Finish recovery"),
        ("completed", True, "receipt", ""),
        ("cancelled", True, "receipt", "Retry unfinished items"),
        ("needs_attention", True, "receipt", "Retry 1 failure"),
    ],
)
async def test_interrupted_execution_follows_exact_durable_outcome(
    tmp_path: Path,
    durable: str,
    admitted: bool,
    phase: str,
    action: str,
) -> None:
    from tldw_chatbook.Notes.note_import_receipts import VerifiedImportReceipt

    controller, calls = await _folder_only_review(_plan(tmp_path / "private-name.md"))
    session_id = str(uuid4())
    reads = []

    def inspect(approved):
        reads.append(approved)
        if durable == "absent":
            return None
        if durable == "unreadable":
            raise RuntimeError("private ledger material")
        state = (
            ImportSessionState.RUNNING
            if durable == "all_settled"
            else ImportSessionState(durable)
        )
        settled = durable in {"completed", "all_settled", "needs_attention"}
        receipt = ImportExecutionReceipt(
            approval_id=approved.approval_id,
            state=state,
            total=1,
            completed=int(settled),
            imported=int(settled and durable != "needs_attention"),
            updated=0,
            skipped=0,
            failed=int(durable == "needs_attention"),
            retryable=int(durable == "needs_attention"),
        )
        return VerifiedImportReceipt(session_id, receipt)

    class BrokenExecutor:
        def execute(self, approved, *, on_admitted, **_kwargs):
            if admitted:
                on_admitted(session_id)
            raise RuntimeError("private target material")

    controller._binding.receipts.inspect_approved_read_only = inspect
    controller._executor_factory = lambda *_: BrokenExecutor()
    await controller.approve_and_execute()
    assert len(reads) == 1
    assert controller.snapshot.phase.value == phase
    assert controller.presentation_snapshot.retry_label == action
    original_approval = next(
        call[2] for call in calls if isinstance(call, tuple) and call[0] == "approve"
    )
    assert reads[0] is original_approval
    if phase != "review":
        assert controller.snapshot.approved_plan is original_approval
        projected = controller.presentation_snapshot
        assert projected.selected_names == () and projected.preview_items == ()
        assert "private" not in repr(projected)
    if phase == "interrupted":
        with pytest.raises(ValueError, match="Resolve the current import"):
            controller.clear_selection()
        if action == "Retry recovery":
            await controller.retry_failed()
            assert reads == [original_approval, original_approval]


@pytest.mark.asyncio
@pytest.mark.parametrize("substitution", ["destructive_draft", "other_plan"])
async def test_substituted_approval_cannot_start_execution(
    tmp_path: Path, substitution: str
) -> None:
    draft = _with_update_target(_plan(tmp_path / "one.md"))
    controller, calls = await _folder_only_review(draft)
    if substitution == "destructive_draft":
        bad_plan = note_import_planner.apply_item_override(
            draft,
            draft.items[0].item_id,
            ImportAction.UPDATE_EXISTING,
            replace_content=True,
        )
        controller._state = replace(controller.snapshot, plan=bad_plan)
    else:
        controller._approve = lambda plan: approve_note_import_plan(replace(plan))

    with pytest.raises(ValueError, match="Import approval"):
        controller.admit_execution(retry=False)
    assert not any(
        call[0] in {"execute", "retry"} for call in calls if isinstance(call, tuple)
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("renamed", [False, True])
async def test_reopened_collision_matches_the_effective_root(renamed: bool) -> None:
    draft = _with_update_target(_directory_plan())
    item_id = draft.items[0].item_id
    if not renamed:
        draft = note_import_planner.apply_item_override(
            draft, item_id, ImportAction.SKIP
        )
    controller, _calls = await _folder_only_review(draft, as_folder=True)
    if renamed:
        controller.set_collision_name("Reviewed root")
        controller.set_collision_choice("renamed_root")
        controller.set_item_action(item_id, "skip")
    controller.set_item_action(item_id, "update_existing")

    expected = "Reviewed root" if renamed else "Inbox (2)"
    assert expected in controller.presentation_snapshot.collision_reason
    assert controller.snapshot.plan.proposed_folder_paths == ((expected,),)


@pytest.mark.asyncio
async def test_retry_inspection_press_cannot_authorize_writes_after_readback(
    tmp_path: Path,
) -> None:
    from tldw_chatbook.Notes.note_import_receipts import VerifiedImportReceipt

    controller, calls = await _folder_only_review(_plan(tmp_path / "one.md"))
    session_id = _Executor.session_id
    observe = []

    def inspect(approved):
        observe.append(approved)
        if len(observe) == 1:
            raise OSError("Readback unavailable")
        return VerifiedImportReceipt(
            session_id,
            replace(
                _receipt(),
                approval_id=approved.approval_id,
                state=ImportSessionState.RUNNING,
                completed=0,
                imported=0,
            ),
        )

    class Broken:
        def execute(self, approved, *, on_admitted, **_kwargs):
            on_admitted(session_id)
            raise OSError("Interrupted")

    real_factory = controller._executor_factory
    controller._executor_factory = lambda *_: Broken()
    controller._binding.receipts.inspect_approved_read_only = inspect
    await controller.approve_and_execute()
    approved = controller.snapshot.approved_plan
    inspect_revision = controller.presentation_snapshot.command_revision
    inspect_wait = controller.admit_execution(
        retry=True, expected_revision=inspect_revision
    )
    assert inspect_wait is not None
    await inspect_wait
    assert controller.presentation_snapshot.retry_label == "Retry unfinished items"
    assert (
        controller.presentation_snapshot.receipt_detail
        == "0 of 1 planned change accounted for."
    )

    controller._executor_factory = real_factory
    assert (
        controller.admit_execution(retry=True, expected_revision=inspect_revision)
        is None
    )
    assert not any(isinstance(call, tuple) and call[0] == "retry" for call in calls)
    resumed = controller.admit_execution(
        retry=True, expected_revision=controller.presentation_snapshot.command_revision
    )
    assert resumed is not None
    await resumed
    assert controller.snapshot.approved_plan is approved
    assert controller.snapshot.receipt.imported == 1


@pytest.mark.asyncio
async def test_shutdown_join_survives_repeated_waiter_cancellation(
    tmp_path: Path,
) -> None:
    controller, _ = await _folder_only_review(_plan(tmp_path / "one.md"))
    reached, release = threading.Event(), threading.Event()

    class Held:
        def execute(self, approved, *, on_admitted, cancel_event, **_kwargs):
            on_admitted(_Executor.session_id)
            reached.set()
            assert release.wait(8)
            assert cancel_event.is_set()
            return replace(_receipt(), approval_id=approved.approval_id)

    controller._executor_factory = lambda *_: Held()
    started = controller.admit_execution(retry=False)
    assert started is not None
    shutdown = None
    try:
        assert await asyncio.to_thread(reached.wait, 5)
        stop = controller._attempt.stop
        shutdown = asyncio.create_task(controller.shutdown())
        assert await asyncio.to_thread(stop.wait, 5)
        for _ in range(2):
            shutdown.cancel()
            await asyncio.sleep(0)
            assert not shutdown.done()
            assert not controller._execution.done()
    finally:
        release.set()
    with pytest.raises(asyncio.CancelledError):
        await shutdown
    await started
    assert controller.snapshot.approved_plan is None
