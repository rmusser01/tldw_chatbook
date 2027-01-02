"""Production-shaped verification for the reviewed Notes/Files/Sync journey."""

from __future__ import annotations

import asyncio
import ast
from dataclasses import replace
import hashlib
import inspect
import json
import os
from collections.abc import Callable
from pathlib import Path
import subprocess
import sys
import textwrap
import threading
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
from textual.widgets import Button, Input, Static, TextArea

from Tests.UI.app_factory import _build_test_app
from Tests.UI.library_notes_bulk_support import until_settled
from Tests.Notes.test_notes_sync_runtime import (
    _Adapter as _RuntimeAdapter,
    _input as _runtime_input,
    _owner as _runtime_owner,
    _pending_operation,
    _store as _runtime_store,
)
from Tests.UI.test_library_file_notes_workspace import (
    _assert_legible_painted_text,
    _production_workspace_context,
    _wait_until,
)
from Tests.UI.test_library_file_notes_git import (
    _row,
    _wait_for_current_git_row_projection,
)
from Tests.UI.test_library_file_notes_git_push import (
    _push_destination_projection,
    _push_workspace_fixture,
)
from Tests.Notes.test_file_notes_git_push_service import _publish_candidate_on_owner
from Tests.UI.test_library_note_import_flow import _open_import_once
from Tests.UI.test_library_shell import (
    LibraryHarness,
    _active_library_screen,
    _seed_conversations,
    _two_conversations,
    _two_notes,
    _wait_for_condition,
    _wait_for_library_shell,
    _wait_for_selector,
)
from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
from tldw_chatbook.Actor_Packs.persona_coordinator import (
    PersonaActorPackCoordinator,
    PersonaActorPackRecoveryResult,
)
from tldw_chatbook.Notes.note_folder_repository import LocalNoteFolderRepository
from tldw_chatbook.Notes.note_import_execution_models import (
    ImportExecutionReceipt,
    ImportSessionState,
)
from tldw_chatbook.Notes.notes_device_state_store import NotesDeviceStateStore
from tldw_chatbook.Notes.notes_device_state_store import (
    NotesSyncBindingRecord,
    NotesSyncRootRecord,
    NotesSyncStoreSetting,
)
from tldw_chatbook.Notes.notes_sync_conflicts import (
    ConflictApplyResult,
    ConflictComparison,
    NotesSyncConflictChoice,
)
from tldw_chatbook.Notes.notes_sync_executor import (
    NotesSyncExecutionResult,
    NotesSyncExecutor,
)
from tldw_chatbook.Notes.notes_sync_models import (
    NotesSyncBindingState,
    NotesSyncDirection,
    NotesSyncOperationState,
    NotesSyncRootState,
)
from tldw_chatbook.Notes.Notes_Library import NotesInteropService
from tldw_chatbook.Notes.notes_scope_service import NotesScopeService
from tldw_chatbook.Notes.file_notes_replica import FileNotesReplica
from tldw_chatbook.Notes.file_notes_git_commit import CommitOutcome
from tldw_chatbook.Notes.file_notes_git_push import (
    PushReviewHandle,
    PushReviewProjection,
    _push_destination_policy_result,
    push_outcome_copy,
)
from tldw_chatbook.Notes.file_notes_git_service import (
    PushExecutionResult,
    PushPreflightResult,
)
from tldw_chatbook.Notes.file_notes_session_owner import SessionGitStatus
from tldw_chatbook.Notes.notes_sync_models import NotesSyncAction, NotesSyncActionKind
from tldw_chatbook.Notes.notes_sync_reconciler import (
    ReconciliationAttention,
    ReconciliationAttentionKind,
    ReconciliationPlan,
    plan_reconciliation,
)
from tldw_chatbook.Notes.notes_sync_runtime import (
    NotesSyncRuntimeOwner,
    NotesSyncControlResult,
    NotesSyncRootRuntimeSnapshot,
    NotesSyncRuntimeSnapshot,
    RuntimeConflictLabel,
    RuntimeConflictReceipt,
    build_notes_sync_runtime_owner,
)
from tldw_chatbook.Notes.notes_sync_filesystem import (
    NotesSyncFilesystemError,
    PosixNotesSyncFilesystem,
)
from tldw_chatbook.UI.Library_Modules import library_note_import_wiring
from tldw_chatbook.UI.Library_Modules.library_notes_sync_controller import (
    LibraryNotesSyncController,
)
from tldw_chatbook.Widgets.Library.library_file_notes_workspace import (
    LibraryFileNotesWorkspace,
)
from tldw_chatbook.Widgets.Library import (
    library_file_notes_git_panel as git_panel_module,
)
from tldw_chatbook.Widgets.Library.library_note_import_canvas import (
    LibraryNoteImportCanvas,
)
from tldw_chatbook.app import TldwCli
from tldw_chatbook.UI.Screens import library_screen as library_screen_module


# The mounted app reads config through its real, source-bound path, which the
# per-test sandbox refuses (`raw_source_selection_changed`) when this file runs
# alone. Its neighbours carry the same marker.
pytestmark = pytest.mark.bootstrap_profile

_REPO_ROOT = Path(__file__).resolve().parents[2]
_LIVE_HELPER = _REPO_ROOT / "Helper_Scripts" / "verify_notes_files_sync_tui.py"


class _JourneyHarness(LibraryHarness):
    """Mount the real Library hierarchy with the exact production CSS stack."""

    CSS_PATH = TldwCli.CSS_PATH


@pytest.fixture(autouse=True)
def _isolate_actor_pack_recovery(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep unrelated startup recovery off the Notes journey test database."""

    monkeypatch.setattr(
        "tldw_chatbook.app.first_profile_created_this_session", lambda: False
    )
    monkeypatch.setattr(
        PersonaActorPackCoordinator,
        "recover",
        lambda _self: PersonaActorPackRecoveryResult(0, 0, 0, ()),
    )


def _runtime(*roots: NotesSyncRootRuntimeSnapshot):
    return SimpleNamespace(
        snapshot=lambda: NotesSyncRuntimeSnapshot("active", "sync_now", roots)
    )


def _assert_inside(outer, inner) -> None:
    assert outer.region.contains_region(inner.region), (
        f"{inner.id} {inner.region} escaped {outer.id} {outer.region}"
    )


def _painted_text(app) -> str:
    return "\n".join(strip.text for strip in app.screen._compositor.render_strips())


def _painted_widget_text(app, widget) -> str:
    """Whatever the compositor paints inside ``widget``'s own region, unwrapped.

    task-32294: a substring check against the whole screen is blind to where
    a line happens to wrap -- the 120x36 arm of
    ``test_lasting_setup_keeps_server_unavailable_copy_painted`` broke
    "...capability not installed" across two rows and failed on
    ``"capability not"`` while the sentence was fully on screen. Cropping to
    the widget and collapsing the wrap gives a strictly stronger check (the
    WHOLE sentence, inside the box that owns it) that no longer encodes one
    terminal width's wrap points.
    """
    strips = list(app.screen._compositor.render_strips())
    region = widget.region
    rows = [
        strips[y].crop(region.x, region.right).text
        for y in range(region.y, min(region.bottom, len(strips)))
    ]
    return " ".join(" ".join(rows).split())


def _seed_real_conflict_authority(
    tmp_path: Path, *, diverge: bool = True
) -> tuple[Path, Path, Path]:
    """Create one real bound root in disposable Notes authorities.

    ``diverge`` (the default) edits both sides after the binding so the root
    holds one real two-sided conflict; ``False`` leaves it clean and up to
    date (task-32519's pause -> resume walk starts from that state).
    """

    notes_path = tmp_path / "notes.sqlite3"
    state_path = tmp_path / "sync.sqlite3"
    sync_root = tmp_path / "folder"
    sync_root.mkdir()
    target = sync_root / "note.md"
    target.write_text("baseline", encoding="utf-8")
    database = CharactersRAGDB(notes_path, client_id="task-97-seed")
    folders = LocalNoteFolderRepository(database)
    assert database.add_note("Joined conflict", "baseline", "note-1") == "note-1"
    folders.create_folder(name="Synced notes", parent_id=None, folder_id="folder-1")
    folders.reconcile_managed(owner_id="root-1", desired=(("folder-1", "note-1"),))
    with PosixNotesSyncFilesystem(sync_root) as filesystem:
        baseline_file = filesystem.observe("note.md")
    baseline_note = database.get_note_by_id("note-1")
    assert baseline_note is not None
    store = NotesDeviceStateStore(state_path)
    store.initialize()
    store.create_root(
        NotesSyncRootRecord(
            root_id="root-1",
            note_scope_id="local_note",
            logical_folder_id="folder-1",
            canonical_path=str(sync_root.resolve()),
            direction=NotesSyncDirection.BIDIRECTIONAL,
            state=NotesSyncRootState.ACTIVE,
        )
    )
    store.set_setting(NotesSyncStoreSetting("cutover_marker", "notes-sync-cutover-v1"))
    store.create_binding(
        NotesSyncBindingRecord(
            binding_id="binding-1",
            root_id="root-1",
            note_scope_id="local_note",
            note_id="note-1",
            normalized_relative_path="note.md",
            stable_identity_digest=NotesSyncExecutor.stable_identity_digest(
                baseline_file
            ),
            state=NotesSyncBindingState.ACTIVE,
            serialization=baseline_file.observation.serialization,
            content_digest=hashlib.sha256(b"baseline").hexdigest(),
            note_version=int(baseline_note["version"]),
        )
    )
    if diverge:
        assert database.update_note(
            "note-1",
            {"title": "Joined conflict", "content": "note side"},
            int(baseline_note["version"]),
        )
        target.write_text("file side", encoding="utf-8")
    database.close_connection()
    return notes_path, state_path, sync_root


async def _start_real_conflict_stack(
    notes_path: Path,
    state_path: Path,
    *,
    refresh_notes: Callable[[], object] | None = None,
) -> tuple[
    NotesSyncRuntimeOwner,
    CharactersRAGDB,
    NotesInteropService,
    LibraryNotesSyncController,
]:
    """Build fresh production runtime/executor/controller objects over disk state."""

    database = CharactersRAGDB(notes_path, client_id="task-97-runtime")
    interop = NotesInteropService(
        base_db_directory=notes_path.parent,
        api_client_id="task-97-runtime",
        global_db_to_use=database,
    )
    scope_service = NotesScopeService(
        local_notes_service=interop,
        server_service=None,
        folder_repository=LocalNoteFolderRepository(database),
    )
    owner = build_notes_sync_runtime_owner(
        notes_scope_service=scope_service,
        cutover_admitted=True,
        profile_process_is_sole=True,
        database_path=state_path,
        migrate_legacy=lambda: None,
        local_user_id="user-1",
        recovery_capacity_bytes=1024 * 1024,
    )
    await owner.start()
    controller = LibraryNotesSyncController(
        runtime=owner,
        import_controller=SimpleNamespace(begin_selection=lambda: None),
        refresh_notes=refresh_notes,
    )
    return owner, database, interop, controller


async def _close_real_conflict_stack(
    owner: NotesSyncRuntimeOwner,
    database: CharactersRAGDB,
    interop: NotesInteropService,
) -> None:
    await owner.shutdown()
    interop.close_all_user_connections()
    database.close_connection()


def test_notes_guide_uses_only_shipped_sync_action_labels() -> None:
    guide = (_REPO_ROOT / "Docs/User_Guide/library/notes.md").read_text()
    normalized = " ".join(guide.split())

    assert "Check changes" in normalized
    assert all(
        label not in normalized
        for label in ("Check folder", "Review attention", "Sync now")
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("edit_both_sides", (False, True))
async def test_real_runtime_resume_after_pause_returns_the_root_to_service(
    tmp_path: Path,
    edit_both_sides: bool,
) -> None:
    """task-32519: Pause -> Resume -> Check on the production runtime.

    Pausing cascades every binding to ``paused``; Resume used to review the
    root before re-activating it, so ``observe_root`` refused the paused
    bindings and every Resume landed in "Failed" with the root still paused
    and the following Check refused as ``sync_root_not_active``.
    """

    notes_path, state_path, sync_root = _seed_real_conflict_authority(
        tmp_path, diverge=False
    )
    owner, database, interop, controller = await _start_real_conflict_stack(
        notes_path, state_path
    )
    try:
        await controller.pause_root("root-1")
        paused = controller.snapshot.roots[0]
        assert (paused.status_label, paused.next_action_label) == ("Ⅱ Paused", "Resume")

        if edit_both_sides:
            note = database.get_note_by_id("note-1")
            assert note is not None
            assert database.update_note(
                "note-1",
                {"title": "Joined conflict", "content": "note side"},
                int(note["version"]),
            )
            (sync_root / "note.md").write_text("file side", encoding="utf-8")

        await controller.resume_root("root-1")

        resumed = controller.snapshot.roots[0]
        assert resumed.status != "failed", controller.snapshot.status_line
        # TASK-34000.72: Resume ends on the row's own words, whatever they are.
        assert controller.snapshot.status_line == (
            f"{resumed.status_label} · Next: {resumed.next_action_label}."
        )
        store = NotesDeviceStateStore(state_path)
        store.initialize()
        assert store.get_root("root-1").state is NotesSyncRootState.ACTIVE
        assert {binding.state for binding in store.list_bindings("root-1")} == {
            NotesSyncBindingState.ACTIVE
        }
        if edit_both_sides:
            assert (resumed.status_label, resumed.next_action_label) == (
                "⚠ Needs attention",
                "Review changes",
            )
        else:
            # TASK-32633 slice (N-03): the healthy label is dated.
            assert resumed.status_label.startswith("✓ Up to date as of ")
            assert resumed.next_action_label == "Check changes"

        await controller.check_root("root-1")

        assert controller.snapshot.phase == "review"
        assert "paused" not in controller.snapshot.status_line.casefold()
        assert "failed" not in controller.snapshot.status_line.casefold()
        review = controller.snapshot.review
        assert review.stale is False
        row = next(item for item in review.rows if item.item_id == "binding-1")
        if edit_both_sides:
            assert row.conflict_eligible
        else:
            assert (row.category, row.effect) == ("safe", "No change")
    finally:
        await _close_real_conflict_stack(owner, database, interop)


@pytest.mark.asyncio
@pytest.mark.parametrize("persisted_status", ("paused", "failed"))
async def test_real_runtime_resumes_a_root_the_old_resume_left_paused_on_disk(
    tmp_path: Path,
    persisted_status: str,
) -> None:
    """task-32519 follow-up: a profile already holding the broken state recovers.

    Before the fix, a failed Resume left the root ``paused`` with every
    binding ``paused`` on disk, and a restart did not recover it: the row
    read "Paused · Resume", Resume and Check failed identically, and a disk
    edit never synced. The store state is rebuilt here exactly as that path
    left it -- the pause cascade plus the last status the old code
    persisted (``failed`` straight after the Resume, ``paused`` once a
    follow-up Check ran) -- and a fresh runtime must Resume it cleanly.
    """

    notes_path, state_path, sync_root = _seed_real_conflict_authority(
        tmp_path, diverge=False
    )
    store = NotesDeviceStateStore(state_path)
    store.initialize()
    store.transition_root("root-1", NotesSyncRootState.PAUSED)
    store.update_root_status("root-1", persisted_status)
    assert {binding.state for binding in store.list_bindings("root-1")} == {
        NotesSyncBindingState.PAUSED
    }
    owner, database, interop, controller = await _start_real_conflict_stack(
        notes_path, state_path
    )
    try:
        await controller.resume_root("root-1")

        resumed = controller.snapshot.roots[0]
        # TASK-32633 slice (N-03): the healthy label is dated.
        assert resumed.status_label.startswith("✓ Up to date as of "), (
            controller.snapshot.status_line
        )
        assert resumed.next_action_label == "Check changes"
        assert store.get_root("root-1").state is NotesSyncRootState.ACTIVE
        assert {binding.state for binding in store.list_bindings("root-1")} == {
            NotesSyncBindingState.ACTIVE
        }

        (sync_root / "note.md").write_text("edited on disk", encoding="utf-8")
        await controller.check_root("root-1")

        assert controller.snapshot.phase == "review"
        row = next(
            item
            for item in controller.snapshot.review.rows
            if item.item_id == "binding-1"
        )
        assert row.category == "safe"
        assert row.effect != "No change"
    finally:
        await _close_real_conflict_stack(owner, database, interop)


@pytest.mark.asyncio
async def test_activating_a_lasting_root_refreshes_a_seeded_notes_list(
    tmp_path: Path,
) -> None:
    """task-32518: on a profile that already holds notes, Activate refreshes the list.

    The lasting-sync path had no counterpart of the import path's
    refresh-after-settlement: activation wrote the synced notes and their
    managed folder to the database, but the Notes list kept its
    pre-activation count and never showed the managed folder row until the
    app was restarted. The fresh-profile walk never saw it because an empty
    list recomposes on its own.
    """

    notes_path = tmp_path / "notes.sqlite3"
    state_path = tmp_path / "sync.sqlite3"
    vault = (tmp_path / "vault").resolve()
    vault.mkdir()
    for index in range(3):
        (vault / f"synced-{index}.md").write_text(
            f"# Synced {index}\n\nbody {index}\n", encoding="utf-8"
        )
    database = CharactersRAGDB(notes_path, client_id="task-32518")
    folders = LocalNoteFolderRepository(database)
    for index in range(2):
        assert database.add_note(
            f"Existing {index}", f"existing body {index}", f"existing-{index}"
        )
    folders.create_folder(
        name="Existing folder", parent_id=None, folder_id="folder-existing"
    )
    interop = NotesInteropService(
        base_db_directory=notes_path.parent,
        api_client_id="task-32518",
        global_db_to_use=database,
    )
    scope_service = NotesScopeService(
        local_notes_service=interop,
        server_service=None,
        folder_repository=folders,
    )
    owner = build_notes_sync_runtime_owner(
        notes_scope_service=scope_service,
        cutover_admitted=True,
        profile_process_is_sole=True,
        database_path=state_path,
        migrate_legacy=lambda: None,
        local_user_id="user-1",
        recovery_capacity_bytes=1024 * 1024,
    )
    await owner.start()
    app = _build_test_app()
    _seed_conversations(app, [])
    app.notes_scope_service = scope_service
    app.notes_sync_runtime_owner = owner
    host = _JourneyHarness(app)
    try:
        async with host.run_test(size=(120, 40)) as pilot:
            screen = _active_library_screen(host)
            await _wait_for_library_shell(screen, pilot)
            screen.query_one("#library-row-browse-notes", Button).press()
            await _wait_for_selector(screen, pilot, "#library-notes-add-from-files")
            await _wait_for_condition(
                pilot,
                lambda: "Notes (2)" in _painted_text(host),
                message="seeded list never painted its count",
            )
            assert "Existing folder" in _painted_text(host)

            screen.query_one("#library-notes-add-from-files", Button).press()
            await _wait_for_selector(screen, pilot, "#notes-add-keep-synced")
            screen.query_one("#notes-add-keep-synced", Button).press()
            await _wait_for_selector(screen, pilot, "#notes-sync-display-name")
            controller = screen._library_notes_sync_controller
            controller.set_setup("display_name", "Vault sync")
            controller.set_setup("folder", str(vault))
            await pilot.pause()
            screen.query_one("#notes-sync-check", Button).press()
            activate = await _wait_for_selector(screen, pilot, "#notes-sync-activate")
            await _wait_for_condition(
                pilot,
                lambda: not activate.disabled,
                message=f"review never admitted activation: {controller.snapshot.status_line}",
            )
            activate.press()
            await _wait_for_selector(screen, pilot, "#notes-sync-receipt")
            assert "3 applied · listed under Receipts" in _painted_text(host)
            assert database.count_notes() == 5
            # TASK-34000.17 AC#4: the receipt's bar routes onward.
            assert screen.query_one("#notes-sync-manage-roots", Button)

            screen.query_one("#notes-sync-back", Button).press()
            await _wait_for_condition(
                pilot,
                lambda: screen._notes_state.view == "list",
                message="lasting Back did not return to Notes",
            )
            await _wait_for_condition(
                pilot,
                lambda: "Notes (5)" in _painted_text(host),
                message="list count never refreshed after activation",
            )
            await _wait_for_condition(
                pilot,
                lambda: "Sync managed" in _painted_text(host),
                message="managed folder row never painted after activation",
            )
            painted = _painted_text(host)
            assert "Vault sync" in painted
            assert "Existing folder" in painted
    finally:
        await owner.shutdown()
        interop.close_all_user_connections()
        database.close_connection()


@pytest.mark.asyncio
async def test_applying_a_reviewed_conflict_refreshes_the_notes_list_once(
    tmp_path: Path,
) -> None:
    """task-32518 AC#2: an apply that changed something refreshes the list.

    A Check alone is mutation-free and must not refresh; the apply that
    resolves the conflict writes the note and must refresh exactly once.
    """

    refreshes: list[str] = []
    notes_path, state_path, _sync_root = _seed_real_conflict_authority(tmp_path)
    owner, database, interop, controller = await _start_real_conflict_stack(
        notes_path, state_path, refresh_notes=lambda: refreshes.append("refresh")
    )
    try:
        await controller.check_root("root-1")
        assert refreshes == []
        reviewed = controller.snapshot.review
        controller.stage_attention_choice(
            "root-1", reviewed.observation_token, "binding-1", "Keep file"
        )

        await controller.apply_reviewed("root-1", reviewed.observation_token)

        assert controller.snapshot.receipts, controller.snapshot.status_line
        assert refreshes == ["refresh"]
    finally:
        await _close_real_conflict_stack(owner, database, interop)


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ("apply", "activate"))
async def test_notes_refresh_follows_the_durable_write_not_the_review_lifecycle(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    operation: str,
) -> None:
    """task-32518 fix round 1: Back during an in-flight apply/activate still refreshes.

    The runtime write is durable before the controller checks its lifecycle;
    ``return_to_roots()`` while the call is in flight moves the epoch, and
    the refresh used to sit behind that early return -- the stale-list
    symptom again, only narrower.
    """

    refreshes: list[str] = []
    notes_path, state_path, _sync_root = _seed_real_conflict_authority(tmp_path)
    owner, database, interop, controller = await _start_real_conflict_stack(
        notes_path, state_path, refresh_notes=lambda: refreshes.append("refresh")
    )
    gate = asyncio.Event()
    try:
        if operation == "apply":
            await controller.check_root("root-1")
            reviewed = controller.snapshot.review
            controller.stage_attention_choice(
                "root-1", reviewed.observation_token, "binding-1", "Keep file"
            )
            real_apply = owner.apply_reviewed

            async def gated_apply(*args: object, **kwargs: object) -> object:
                await gate.wait()
                return await real_apply(*args, **kwargs)

            monkeypatch.setattr(owner, "apply_reviewed", gated_apply)
            in_flight = asyncio.create_task(
                controller.apply_reviewed("root-1", reviewed.observation_token)
            )
        else:
            second = tmp_path / "second"
            second.mkdir()
            (second / "fresh.md").write_text("fresh", encoding="utf-8")
            controller.set_setup("display_name", "Second root")
            controller.set_setup("folder", str(second.resolve()))
            await controller.check_setup()
            reviewed = controller.snapshot.review
            assert reviewed.activation, controller.snapshot.status_line
            real_activate = owner.activate_root

            async def gated_activate(*args: object, **kwargs: object) -> object:
                await gate.wait()
                return await real_activate(*args, **kwargs)

            monkeypatch.setattr(owner, "activate_root", gated_activate)
            in_flight = asyncio.create_task(
                controller.activate_root(reviewed.root_id, reviewed.observation_token)
            )
        await asyncio.sleep(0)
        assert refreshes == []

        controller.return_to_roots()
        gate.set()
        await in_flight

        assert database.count_notes() == (1 if operation == "apply" else 2)
        assert refreshes == ["refresh"]
    finally:
        await _close_real_conflict_stack(owner, database, interop)


@pytest.mark.asyncio
async def test_real_runtime_applies_admitted_safe_action_beside_blocked_move(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observed = _runtime_input()
    base_plan = plan_reconciliation(observed)
    update = base_plan.safe_actions[0]
    move = NotesSyncAction(
        "blocked-move",
        NotesSyncActionKind.MOVE_FILE,
        update.binding_id,
    )
    mixed_plan = replace(base_plan, safe_actions=(move, update))
    monkeypatch.setattr(
        "tldw_chatbook.Notes.notes_sync_runtime.plan_reconciliation",
        lambda _observed: mixed_plan,
    )
    adapter = _RuntimeAdapter([observed] * 4)
    owner, _, _ = _runtime_owner(
        store=_runtime_store(tmp_path),
        admitted=True,
        adapter=adapter,
    )
    await owner.start()
    adapter.executor.executed.clear()
    controller = LibraryNotesSyncController(
        runtime=owner,
        import_controller=SimpleNamespace(begin_selection=lambda: None),
    )
    try:
        await controller.check_root("root-1")
        reviewed = controller.snapshot.review
        assert reviewed.can_apply is True

        await controller.apply_reviewed("root-1", reviewed.observation_token)

        assert [action.kind for action in adapter.executor.executed] == [
            NotesSyncActionKind.UPDATE_NOTE
        ]
        assert controller.snapshot.phase == "receipt"
        assert controller.snapshot.receipt_line.startswith("1 applied")
        assert "invalid review" not in controller.snapshot.status_line
    finally:
        await owner.shutdown()


def test_live_verifier_is_a_checked_in_isolated_entry_point(tmp_path: Path) -> None:
    """The helper proves scratch paths/checksums/teardown before live launch."""
    assert _LIVE_HELPER.is_file()
    evidence = tmp_path / "evidence"
    result = subprocess.run(
        (
            sys.executable,
            str(_LIVE_HELPER),
            "--dry-run",
            "--evidence-dir",
            str(evidence),
        ),
        cwd=_REPO_ROOT,
        check=False,
        env={
            **os.environ,
            "OPENAI_API_KEY": "must-not-reach-child",
            "HTTPS_PROXY": "https://secret-proxy.invalid",
            "SSH_AUTH_SOCK": "/private/secret-agent.sock",
            "GIT_CONFIG_GLOBAL": "/private/secret-gitconfig",
        },
        text=True,
        capture_output=True,
        timeout=20,
    )
    assert result.returncode == 0, result.stderr
    assert "PASS scratch profile teardown" in result.stdout
    manifest = json.loads((evidence / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "PASS"
    assert manifest["profile_is_scratch"] is True
    assert manifest["scratch_paths_valid"] is True
    assert manifest["test_mode"] is True
    assert manifest["first_run_section"] == "first_run"
    assert manifest["first_run_completed"] is True
    assert manifest["model_downloads_offline"] is True
    assert manifest["caller_environment_inherited"] is False
    assert manifest["proxy_environment_scrubbed"] is True
    assert manifest["git_config_isolated"] is True
    assert manifest["repo_byte_stable"] is True
    assert (
        manifest["repo_sentinel_sha256_before"]
        == (manifest["repo_sentinel_sha256_after"])
    )
    assert set(manifest["repo_sentinel_sha256_before"]) == {
        "tldw_chatbook/css/screen_css_scoped.tcss",
        "tldw_chatbook/css/screen_css_self.tcss",
        "tldw_chatbook/css/tldw_cli_modular.tcss",
        "tldw_chatbook/css/widget_defaults_scoped.tcss",
        "tldw_chatbook/css/widget_defaults_self.tcss",
    }
    assert "network_disabled" not in manifest
    child_keys = set(manifest["child_environment_keys"])
    assert not child_keys & {
        "OPENAI_API_KEY",
        "SSH_AUTH_SOCK",
    }
    assert (
        manifest["decoy_default_sha256_before"]
        == manifest["decoy_default_sha256_after"]
    )
    assert Path(manifest["effective_config_relative"]).is_absolute() is False
    assert Path(manifest["data_dir_relative"]).is_absolute() is False
    assert manifest["automated_companion"] == (
        "Tests/UI/test_library_notes_files_sync_journey.py"
    )
    assert manifest["planned_physical_journeys"] == [
        "library_shell",
        "database_notes_new",
        "database_notes_list",
    ]


def test_live_verifier_bounds_every_subprocess_call() -> None:
    source = _LIVE_HELPER.read_text(encoding="utf-8")
    tree = ast.parse(source)
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "subprocess"
        and node.func.attr == "run"
    ]

    assert calls
    assert all(
        any(keyword.arg == "timeout" for keyword in call.keywords) for call in calls
    )


def test_session_git_journey_does_not_delegate_to_other_pytest_tests() -> None:
    """TASK-19012 must drive its own physical journey, not call other tests."""
    tree = ast.parse(Path(__file__).read_text(encoding="utf-8"))
    delegated = [
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
        for alias in node.names
        if alias.name.startswith("test_")
    ]

    assert delegated == []


@pytest.mark.asyncio
@pytest.mark.parametrize("size", ((120, 36), (60, 20)))
async def test_database_notes_import_once_journey_is_painted_focused_and_retained(
    size: tuple[int, int], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Drive the one production chooser and verify its compact physical path."""
    app = _build_test_app()
    _seed_conversations(app, [], notes=_two_notes())
    app.notes_sync_runtime_owner = _runtime()
    host = _JourneyHarness(app)

    async with host.run_test(size=size) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        screen.query_one("#library-row-browse-notes", Button).press()
        await _wait_for_selector(screen, pilot, "#library-notes-add-from-files")
        notes_canvas = screen.query_one("#library-notes-canvas")
        notes_work = screen.query_one("#library-note-work-pane")
        authority = screen.query_one("#library-notes-authority", Static)
        painted = _painted_text(host)
        purpose = str(
            screen.query_one("#library-notes-database-purpose", Static).renderable
        )
        source_strip = screen.query_one("#library-notes-source-strip")
        assert "Library notes | Folder files" in _painted_widget_text(
            host, source_strip
        )
        assert screen.query_one("#library-notes-source-database").has_class("-selected")
        assert not screen.query_one("#library-notes-source-files").has_class(
            "-selected"
        )
        # Below 64 columns the source strip owns the noun, leaving room for
        # the complete status and next action (task-32360).
        status = "Ready · Next: Create a note or add from files."
        expected_authority = status if size[0] < 64 else f"Library notes · {status}"
        assert str(authority.renderable) == expected_authority
        assert _painted_widget_text(host, authority) == expected_authority
        assert "Library's own database" in purpose
        assert "use Sync to mirror" not in purpose
        assert "switch to Folder files" in purpose
        assert "choose Add from files" in purpose
        assert "Library notes" in painted
        assert "Add from files" in painted

        begin_selection = Mock(
            wraps=screen._library_note_import_controller.begin_selection
        )
        monkeypatch.setattr(
            screen._library_note_import_controller,
            "begin_selection",
            begin_selection,
        )
        dialogs: list[object] = []
        screen.app.push_screen = lambda dialog, callback=None: dialogs.append(dialog)
        add_from_files = screen.query_one("#library-notes-add-from-files", Button)
        add_from_files.focus()
        await pilot.pause()
        add_from_files.press()
        import_once = await _wait_for_selector(screen, pilot, "#notes-add-import-once")
        chooser = screen.query_one("#library-note-work-pane")
        await pilot.pause()

        assert screen.query_one("#library-notes-canvas") is notes_canvas
        assert chooser is notes_work
        assert screen.focused is import_once
        painted = _painted_text(host)
        assert "Import once" in painted
        assert "Keep a folder synced" in painted
        _assert_inside(chooser, import_once)
        _assert_inside(chooser, screen.query_one("#notes-sync-back", Button))

        import_once.press()
        await pilot.pause()
        assert begin_selection.call_count == 1
        assert len(dialogs) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("size", ((120, 36), (60, 20)))
async def test_import_once_checks_cancels_then_persists_a_reviewed_receipt(
    size: tuple[int, int],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Review/cancel, import to SQLite, and reopen the receipt at both sizes."""
    notes_path = tmp_path / "notes.sqlite"
    receipt_path = tmp_path / "import-receipts.sqlite"
    source = tmp_path / "review-me.md"
    source.write_text("# Review me\n\nBody", encoding="utf-8")
    database = CharactersRAGDB(notes_path, client_id="task-19012-import")
    folders = LocalNoteFolderRepository(database)
    interop = NotesInteropService(
        base_db_directory=tmp_path,
        api_client_id="task-19012-import",
        global_db_to_use=database,
    )
    scope_service = NotesScopeService(
        local_notes_service=interop,
        server_service=None,
        folder_repository=folders,
    )
    monkeypatch.setattr(
        library_note_import_wiring,
        "get_notes_sync_state_db_path",
        lambda: receipt_path,
    )
    app = _build_test_app()
    _seed_conversations(app, _two_conversations(), notes=[])
    app.chachanotes_db = database
    app.notes_scope_service = scope_service
    host = _JourneyHarness(app)

    try:
        async with host.run_test(size=size) as pilot:
            screen = _active_library_screen(host)
            await _wait_for_library_shell(screen, pilot)
            screen.query_one("#library-row-browse-notes", Button).press()
            await _open_import_once(screen, pilot, source)
            screen.query_one("#note-import-destination").value = "Inbox"
            # One pause is not enough on a busy machine: until the screen has
            # the destination the button is disabled and swallows the press.
            await _wait_for_condition(
                pilot,
                lambda: not screen.query_one("#note-import-check", Button).disabled,
                message="the destination never enabled Check selection",
            )
            screen.query_one("#note-import-check", Button).press()
            await _wait_for_selector(screen, pilot, "#note-import-import")
            assert database.count_notes() == 0
            assert folders.get_folder_by_path(("Inbox",)) is None

            controller = screen._library_note_import_controller
            original_factory = controller._executor_factory
            started = asyncio.Event()
            release = threading.Event()
            loop = asyncio.get_running_loop()
            observed_cancel = None

            class _GatedCancelledExecutor:
                def execute(
                    self, approved, *, cancel_event, progress_callback, on_admitted
                ) -> ImportExecutionReceipt:
                    nonlocal observed_cancel
                    del progress_callback, on_admitted
                    observed_cancel = cancel_event
                    loop.call_soon_threadsafe(started.set)
                    assert release.wait(5)
                    return ImportExecutionReceipt(
                        approval_id=approved.approval_id,
                        state=ImportSessionState.CANCELLED,
                        total=1,
                        completed=0,
                        imported=0,
                        updated=0,
                        skipped=0,
                        failed=0,
                        retryable=0,
                    )

            controller._executor_factory = lambda *_args: _GatedCancelledExecutor()
            screen.query_one("#note-import-import", Button).press()
            try:
                await asyncio.wait_for(started.wait(), timeout=5)
                cancel = await _wait_for_selector(screen, pilot, "#note-import-cancel")
                cancel.press()
                await pilot.pause()
                assert observed_cancel is not None and observed_cancel.is_set()
                assert controller.snapshot.cancel_requested is True
            finally:
                release.set()
            await _wait_for_selector(screen, pilot, "#note-import-receipt")
            assert controller.snapshot.receipt.state is ImportSessionState.CANCELLED
            assert database.count_notes() == 0

            controller._executor_factory = original_factory
            screen.query_one("#library-notes-import-back", Button).press()
            await _wait_for_selector(screen, pilot, "#library-notes-add-from-files")
            await _open_import_once(screen, pilot, source)
            screen.query_one("#note-import-destination").value = "Inbox"
            # One pause is not enough on a busy machine: until the screen has
            # the destination the button is disabled and swallows the press.
            await _wait_for_condition(
                pilot,
                lambda: not screen.query_one("#note-import-check", Button).disabled,
                message="the destination never enabled Check selection",
            )
            screen.query_one("#note-import-check", Button).press()
            await _wait_for_selector(screen, pilot, "#note-import-import")
            assert database.count_notes() == 0
            screen.query_one("#note-import-import", Button).press()
            await _wait_for_selector(screen, pilot, "#note-import-receipt")
            await _wait_for_condition(
                pilot,
                lambda: database.count_notes() == 1,
                message="reviewed import did not persist its one note",
            )

            receipt = controller.snapshot.receipt
            assert receipt.state is ImportSessionState.COMPLETED
            assert receipt.imported == 1
            assert folders.get_folder_by_path(("Inbox",)) is not None
            assert receipt_path.exists()

            # A painted receipt can precede the import canvas's focus replay
            # and the tree read triggered by settlement. Let both finish
            # before moving focus, or the replay can put it back on the body.
            def receipt_ready() -> bool:
                canvases = list(screen.query(LibraryNoteImportCanvas))
                return bool(canvases) and not any(
                    canvas._recompose_required or canvas.has_pending_recompose_callback
                    for canvas in canvases
                )

            await until_settled(pilot, screen, receipt_ready, "settled import receipt")
            receipt_widget = screen.query_one("#note-import-receipt")
            assert _painted_widget_text(host, receipt_widget) == "1 note created"
            back = screen.query_one("#library-notes-import-back", Button)
            back.focus()
            await pilot.pause()
            assert screen.focused is back
            assert str(back.label) in _painted_widget_text(host, back)
            await pilot.press("enter")
            await until_settled(
                pilot,
                screen,
                lambda: (
                    screen.query("#library-notes-import-receipt")
                    and not screen._library_pending_list_entry_focus
                ),
                "Notes list landing before reopening the receipt",
            )
            reopen = screen.query_one("#library-notes-import-receipt", Button)
            reopen.focus()
            await pilot.pause()
            assert screen.focused is reopen
            assert str(reopen.label) in _painted_widget_text(host, reopen)
            await pilot.press("enter")
            receipt_widget = await _wait_for_selector(
                screen, pilot, "#note-import-receipt"
            )
            assert _painted_widget_text(host, receipt_widget) == "1 note created"
            assert controller.snapshot.receipt is receipt
            assert controller.snapshot.latest_receipt is receipt
            assert database.count_notes() == 1
    finally:
        interop.close_all_user_connections()
        database.close_connection()


@pytest.mark.asyncio
@pytest.mark.parametrize("size", ((120, 36), (60, 20)))
async def test_lasting_setup_keeps_server_unavailable_copy_painted(
    size: tuple[int, int],
) -> None:
    """The local setup never makes the missing server capability ambiguous."""
    app = _build_test_app()
    _seed_conversations(app, [], notes=_two_notes())
    app.notes_sync_runtime_owner = _runtime()
    host = _JourneyHarness(app)
    async with host.run_test(size=size) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        screen.query_one("#library-row-browse-notes", Button).press()
        await _wait_for_selector(screen, pilot, "#library-notes-add-from-files")
        screen.query_one("#library-notes-add-from-files", Button).press()
        await _wait_for_selector(screen, pilot, "#notes-add-keep-synced")
        screen.query_one("#notes-add-keep-synced", Button).press()
        server_reason = await _wait_for_selector(
            screen, pilot, "#notes-sync-server-disabled-reason"
        )
        server = screen.query_one("#notes-sync-destination-server", Button)
        assert server.disabled
        assert "server sync-folder capability not installed" in str(
            server_reason.renderable
        )
        screen.query_one("#notes-sync-body").scroll_to_widget(
            server_reason, animate=False
        )
        await pilot.pause()
        # task-32294: the WHOLE reason, inside the reason's own box, with the
        # terminal's wrap collapsed -- not three substrings of the screen.
        assert str(server_reason.renderable).lower() in _painted_widget_text(
            host, server_reason
        ).lower(), _painted_widget_text(host, server_reason)
        assert (
            screen.query_one("#notes-sync-back", Button)
            in host.screen._compositor.visible_widgets
        )
        screen.query_one("#notes-sync-back", Button).press()
        await _wait_for_selector(screen, pilot, "#library-notes-add-from-files")
        assert screen._notes_state.view == "list"


@pytest.mark.asyncio
async def test_lasting_conflict_comparison_uses_named_worker_without_stealing_moved_focus() -> (
    None
):
    """A delayed comparison publishes inline but respects newer keyboard focus."""

    started = asyncio.Event()
    release = asyncio.Event()
    root = NotesSyncRootRuntimeSnapshot("root-1", "needs_attention", "review_changes")
    plan = ReconciliationPlan(
        root_id="root-1",
        observation_token="c" * 64,
        safe_actions=(),
        attention=(
            ReconciliationAttention(
                ReconciliationAttentionKind.CONFLICT,
                "both_sides_changed",
                "bind-1",
            ),
        ),
        skips=(),
        managed_placement_effects=(),
        deletion_groups=(),
    )

    class _ComparisonRuntime:
        def snapshot(self) -> NotesSyncRuntimeSnapshot:
            return NotesSyncRuntimeSnapshot("active", "sync_now", (root,))

        async def check_root(self, root_id: str) -> ReconciliationPlan:
            assert root_id == "root-1"
            return plan

        async def compare_conflict(
            self, root_id: str, observation_token: str, binding_id: str
        ) -> ConflictComparison:
            assert (root_id, observation_token, binding_id) == (
                "root-1",
                "c" * 64,
                "bind-1",
            )
            started.set()
            await release.wait()
            return ConflictComparison(
                binding_id="bind-1",
                note_title="Release note",
                relative_path="notes/release.md",
                note_version=3,
                note_updated_at=None,
                file_modified_ns=42,
                note_character_count=12,
                note_line_count=2,
                file_character_count=20,
                file_line_count=2,
                diff="--- Note\n+++ File\n-old\n+new\n",
                input_elided=False,
                output_elided=False,
            )

        async def conflict_labels(
            self, root_id: str, observation_token: str
        ) -> tuple[RuntimeConflictLabel, ...]:
            assert (root_id, observation_token) == ("root-1", "c" * 64)
            return (RuntimeConflictLabel("bind-1", "Release note", "notes/release.md"),)

    app = _build_test_app()
    _seed_conversations(app, [], notes=_two_notes())
    app.notes_sync_runtime_owner = _ComparisonRuntime()
    host = _JourneyHarness(app)
    async with host.run_test(size=(60, 20)) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        screen.query_one("#library-row-browse-notes", Button).press()
        manage = await _wait_for_selector(
            screen, pilot, "#library-notes-manage-sync-folders"
        )
        manage.press()
        review = await _wait_for_selector(screen, pilot, "#notes-sync-root-review-0")
        review.press()
        view = await _wait_for_selector(screen, pilot, "#notes-sync-conflict-view-0")
        view.focus()
        view.press()
        await asyncio.wait_for(started.wait(), timeout=2)
        comparison_workers = [
            worker
            for worker in screen.workers
            if worker.group == "library_notes_sync_comparison"
        ]
        assert len(comparison_workers) == 1

        moved_focus = screen.query_one("#notes-sync-history-open", Button)
        moved_focus.focus()
        await _wait_for_condition(
            pilot,
            lambda: screen.focused is moved_focus,
            message="focus did not move away from the originating View button",
        )
        release.set()
        await _wait_for_condition(
            pilot,
            lambda: (
                bool(screen.query("#notes-sync-comparison-diff-0"))
                and screen.query_one("#notes-sync-comparison-0").display
            ),
            message="named comparison worker did not publish inline",
        )
        assert screen.focused is moved_focus

        returned = screen.query_one("#notes-sync-comparison-return-0", Button)
        returned.scroll_visible(immediate=True)
        returned.press()
        await _wait_for_condition(
            pilot,
            lambda: screen.focused is view,
            message="Return did not restore the originating View control",
        )

        started.clear()
        release.clear()
        view.press()
        await asyncio.wait_for(started.wait(), timeout=2)
        back = screen.query_one("#notes-sync-back", Button)
        back.press()
        await _wait_for_selector(screen, pilot, "#notes-sync-roots-back")
        release.set()
        await pilot.pause()
        assert screen._notes_state.view == "lasting_roots"
        assert screen._library_notes_sync_controller.snapshot.comparison is None
        assert not screen.query("#notes-sync-comparison-diff-0")


def test_library_unmount_invalidates_lasting_review_before_first_await() -> None:
    """The screen fence is synchronous; controller races cover late facts."""

    tree = ast.parse(
        textwrap.dedent(
            inspect.getsource(library_screen_module.LibraryScreen.on_unmount)
        )
    )
    function = tree.body[0]
    assert isinstance(function, ast.AsyncFunctionDef)
    statements = function.body[1:]
    invalidation_index = next(
        index
        for index, statement in enumerate(statements)
        if isinstance(statement, ast.Expr)
        and isinstance(statement.value, ast.Call)
        and isinstance(statement.value.func, ast.Attribute)
        and statement.value.func.attr == "invalidate_for_remount"
    )
    first_await_index = next(
        index
        for index, statement in enumerate(statements)
        if any(isinstance(node, ast.Await) for node in ast.walk(statement))
    )
    assert invalidation_index < first_await_index


@pytest.mark.asyncio
@pytest.mark.parametrize("recovery_action", ("apply", "undo"))
async def test_lasting_recovery_returns_to_roots_without_blank_add_canvas(
    recovery_action: str,
) -> None:
    token = "c" * 64
    root = NotesSyncRootRuntimeSnapshot("root-1", "needs_attention", "review_changes")
    plan = ReconciliationPlan(
        root_id="root-1",
        observation_token=token,
        safe_actions=(
            NotesSyncAction("action-1", NotesSyncActionKind.UPDATE_NOTE, "bind-1"),
        ),
        attention=(),
        skips=(),
        managed_placement_effects=(),
        deletion_groups=(),
    )

    class _RecoveryRuntime:
        def __init__(self) -> None:
            self.receipts: tuple[RuntimeConflictReceipt, ...] = ()

        def snapshot(self) -> NotesSyncRuntimeSnapshot:
            return NotesSyncRuntimeSnapshot("active", "sync_now", (root,))

        async def check_root(self, root_id: str) -> ReconciliationPlan:
            assert root_id == "root-1"
            return plan

        async def conflict_labels(
            self, root_id: str, observation_token: str
        ) -> tuple[RuntimeConflictLabel, ...]:
            assert (root_id, observation_token) == ("root-1", token)
            return ()

        async def active_conflict_receipts(
            self, root_id: str
        ) -> tuple[RuntimeConflictReceipt, ...]:
            assert root_id == "root-1"
            return self.receipts

        async def apply_reviewed(
            self,
            root_id: str,
            observation_token: str,
            action_ids: tuple[str, ...],
            selections: tuple[object, ...],
        ) -> ConflictApplyResult:
            assert (root_id, observation_token, action_ids, selections) == (
                "root-1",
                token,
                ("action-1",),
                (),
            )
            return ConflictApplyResult((), 0, 0, 0, False, True, True, None)

        async def undo_resolution(
            self, root_id: str, operation_id: str
        ) -> NotesSyncExecutionResult:
            assert (root_id, operation_id) == ("root-1", "operation-1")
            return NotesSyncExecutionResult(
                "undo-operation-1", NotesSyncOperationState.VERIFIED, False
            )

    runtime = _RecoveryRuntime()
    app = _build_test_app()
    _seed_conversations(app, [], notes=_two_notes())
    app.notes_sync_runtime_owner = runtime
    host = _JourneyHarness(app)
    async with host.run_test(size=(60, 20)) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        screen.query_one("#library-row-browse-notes", Button).press()
        manage = await _wait_for_selector(
            screen, pilot, "#library-notes-manage-sync-folders"
        )
        manage.press()
        review = await _wait_for_selector(screen, pilot, "#notes-sync-root-review-0")
        review.press()
        await _wait_for_selector(screen, pilot, "#notes-sync-apply")

        if recovery_action == "apply":
            screen.query_one("#notes-sync-apply", Button).press()
        else:
            runtime.receipts = (
                RuntimeConflictReceipt(
                    "operation-1",
                    "Release note",
                    NotesSyncConflictChoice.KEEP_FILE,
                    "completed",
                    True,
                ),
            )
            controller = screen._library_notes_sync_controller
            await controller.refresh_conflict_receipts("root-1")
            controller._state = replace(  # noqa: SLF001 - mounted receipt setup
                controller.snapshot,
                phase="receipt",
                receipt_line="1 applied · listed under Receipts",
            )
            controller._publish()  # noqa: SLF001 - mounted receipt setup
            undo = await _wait_for_selector(screen, pilot, "#notes-sync-receipt-undo-0")
            undo.press()

        await _wait_for_selector(screen, pilot, "#notes-sync-roots-back")
        assert screen._notes_state.view == "lasting_roots"
        assert not screen.query("#notes-sync-apply")
        assert screen._library_notes_sync_controller.snapshot.phase == "roots"


@pytest.mark.asyncio
async def test_lasting_review_activation_receipt_and_remount_recovery_journey(
    tmp_path: Path,
) -> None:
    """Review attention, activate a clean retry, then recover after remount."""
    token = "a" * 64
    folder = tmp_path / "lasting-root"
    folder.mkdir()

    class _DurableRuntime:
        def __init__(self) -> None:
            self.attention = True
            self.roots: tuple[NotesSyncRootRuntimeSnapshot, ...] = ()
            self.calls: list[tuple[object, ...]] = []

        def snapshot(self) -> NotesSyncRuntimeSnapshot:
            return NotesSyncRuntimeSnapshot("active", "sync_now", self.roots)

        async def review_setup(self, setup) -> ReconciliationPlan:
            self.calls.append(("review_setup", setup.display_name))
            return ReconciliationPlan(
                root_id="setup-root",
                observation_token=token,
                safe_actions=(
                    NotesSyncAction(
                        "create-note-1",
                        NotesSyncActionKind.CREATE_NOTE,
                        "binding-1",
                    ),
                ),
                attention=(
                    ReconciliationAttention(
                        ReconciliationAttentionKind.CONFLICT,
                        "both_changed",
                        "binding-attention",
                    ),
                )
                if self.attention
                else (),
                skips=(),
                managed_placement_effects=(),
                deletion_groups=(),
            )

        async def conflict_labels(
            self, root_id: str, observation_token: str
        ) -> tuple[RuntimeConflictLabel, ...]:
            del root_id, observation_token
            return ()

        async def abandon_setup(self, root_id: str) -> None:
            self.calls.append(("abandon_setup", root_id))

        async def activate_root(
            self, root_id: str, authorization: object
        ) -> NotesSyncControlResult:
            self.calls.append(("activate_root", root_id, authorization))
            self.roots = (
                NotesSyncRootRuntimeSnapshot(root_id, "up_to_date", "sync_now"),
            )
            return NotesSyncControlResult(
                True, "up_to_date", "sync_now", applied_count=1
            )

        async def resolve_cleanup(self, root_id: str, operation_id: str) -> object:
            self.calls.append(("resolve_cleanup", root_id, operation_id))
            self.roots = (
                NotesSyncRootRuntimeSnapshot(root_id, "up_to_date", "sync_now"),
            )
            return object()

    runtime = _DurableRuntime()

    async def enter_setup(screen, pilot) -> None:
        add_from_files = screen.query_one("#library-notes-add-from-files", Button)
        add_from_files.press()
        await _wait_for_selector(screen, pilot, "#notes-add-keep-synced")
        screen.query_one("#notes-add-keep-synced", Button).press()
        await _wait_for_selector(screen, pilot, "#notes-sync-display-name")
        controller = screen._library_notes_sync_controller
        controller.set_setup("display_name", "Reviewed folder")
        controller.set_setup("folder", str(folder))
        await pilot.pause()

    app = _build_test_app()
    _seed_conversations(app, [], notes=_two_notes())
    app.notes_sync_runtime_owner = runtime
    host = _JourneyHarness(app)
    async with host.run_test(size=(60, 20)) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        screen.query_one("#library-row-browse-notes", Button).press()
        await _wait_for_selector(screen, pilot, "#library-notes-add-from-files")
        await enter_setup(screen, pilot)
        screen.query_one("#notes-sync-check", Button).press()
        activate = await _wait_for_selector(screen, pilot, "#notes-sync-activate")
        # WF7-02 (#4457): rows that need attention come first.
        attention_choice = screen.query_one("#notes-sync-attention-0-0", Button)
        assert activate.disabled
        assert attention_choice.disabled
        assert "1 safe · 1 need attention" in _painted_text(host)

        screen.query_one("#notes-sync-back", Button).press()
        await _wait_for_condition(
            pilot,
            lambda: screen._notes_state.view == "list",
            message="lasting Back did not return to Notes",
        )
        assert ("abandon_setup", "setup-root") in runtime.calls

    runtime.attention = False
    activation_app = _build_test_app()
    _seed_conversations(activation_app, [], notes=_two_notes())
    activation_app.notes_sync_runtime_owner = runtime
    activation_host = _JourneyHarness(activation_app)
    async with activation_host.run_test(size=(60, 20)) as pilot:
        screen = _active_library_screen(activation_host)
        await _wait_for_library_shell(screen, pilot)
        screen.query_one("#library-row-browse-notes", Button).press()
        await _wait_for_selector(screen, pilot, "#library-notes-add-from-files")
        await enter_setup(screen, pilot)
        screen.query_one("#notes-sync-check", Button).press()
        activate = await _wait_for_selector(screen, pilot, "#notes-sync-activate")
        assert not activate.disabled
        activate.press()
        await _wait_for_selector(screen, pilot, "#notes-sync-receipt")
        assert "1 applied · listed under Receipts" in _painted_text(activation_host)
        assert ("activate_root", "setup-root", token) in runtime.calls

    runtime.roots = (
        NotesSyncRootRuntimeSnapshot(
            "setup-root", "partial", "resolve_cleanup", "operation-1"
        ),
    )
    restarted_app = _build_test_app()
    _seed_conversations(restarted_app, [], notes=_two_notes())
    restarted_app.notes_sync_runtime_owner = runtime
    restarted = _JourneyHarness(restarted_app)
    async with restarted.run_test(size=(60, 20)) as pilot:
        screen = _active_library_screen(restarted)
        await _wait_for_library_shell(screen, pilot)
        screen.query_one("#library-row-browse-notes", Button).press()
        manage = await _wait_for_selector(
            screen, pilot, "#library-notes-manage-sync-folders"
        )
        manage.press()
        recover = await _wait_for_selector(screen, pilot, "#notes-sync-root-recover-0")
        assert recover.has_class("console-action-primary")
        assert "Partial · Next: Resolve recovery" in _painted_text(restarted)
        recover.press()
        await _wait_for_condition(
            pilot,
            lambda: ("resolve_cleanup", "setup-root", "operation-1") in runtime.calls,
            message="restart recovery did not reach the runtime",
        )
        await _wait_for_condition(
            pilot,
            lambda: "Recovery finished" in _painted_text(restarted),
            message="recovery status did not reach the compositor",
        )
        assert runtime.roots[0].status == "up_to_date"


@pytest.mark.asyncio
@pytest.mark.parametrize("source", ("setup", "root", "migration"))
async def test_check_again_routes_to_its_rendered_review_source(
    tmp_path: Path, source: str
) -> None:
    token = "a" * 64
    root_id = "root-1"
    folder = tmp_path / source
    folder.mkdir()
    root = (
        NotesSyncRootRuntimeSnapshot(
            root_id,
            "paused" if source == "migration" else "needs_attention",
            "review_migration" if source == "migration" else "review_changes",
        ),
    )
    migration_checked, release_migration = asyncio.Event(), asyncio.Event()

    class _SourceRuntime:
        def __init__(self) -> None:
            self.calls: list[tuple[object, ...]] = []

        def snapshot(self) -> NotesSyncRuntimeSnapshot:
            return NotesSyncRuntimeSnapshot(
                "active", "sync_now", () if source == "setup" else root
            )

        @staticmethod
        def _plan(selected_root: str) -> ReconciliationPlan:
            return ReconciliationPlan(
                root_id=selected_root,
                observation_token=token,
                safe_actions=(
                    NotesSyncAction(
                        "action-1", NotesSyncActionKind.UPDATE_NOTE, "binding-1"
                    ),
                ),
                attention=(),
                skips=(),
                managed_placement_effects=(),
                deletion_groups=(),
            )

        async def review_setup(self, _setup: object) -> ReconciliationPlan:
            self.calls.append(("review_setup", "setup-root"))
            return self._plan("setup-root")

        async def check_root(self, selected_root: str) -> ReconciliationPlan:
            self.calls.append(("check_root", selected_root))
            check_count = len([call for call in self.calls if call[0] == "check_root"])
            if source == "migration" and check_count == 1:
                migration_checked.set()
                await release_migration.wait()
            return self._plan(selected_root)

        async def conflict_labels(
            self, _root_id: str, _token: str
        ) -> tuple[RuntimeConflictLabel, ...]:
            return ()

        async def apply_reviewed(self, *_args: object) -> ConflictApplyResult:
            raise ValueError("stale_review")

        async def activate_root(self, *_args: object) -> NotesSyncControlResult:
            raise RuntimeError("activation failed")

        async def abandon_setup(self, selected_root: str) -> None:
            self.calls.append(("abandon_setup", selected_root))

    runtime = _SourceRuntime()
    app = _build_test_app()
    _seed_conversations(app, [], notes=_two_notes())
    app.notes_sync_runtime_owner = runtime
    host = _JourneyHarness(app)
    async with host.run_test(size=(60, 20)) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        screen.query_one("#library-row-browse-notes", Button).press()
        await _wait_for_selector(screen, pilot, "#library-notes-add-from-files")
        if source == "setup":
            screen.query_one("#library-notes-add-from-files", Button).press()
            await _wait_for_selector(screen, pilot, "#notes-add-keep-synced")
            screen.query_one("#notes-add-keep-synced", Button).press()
            await _wait_for_selector(screen, pilot, "#notes-sync-display-name")
            controller = screen._library_notes_sync_controller
            controller.set_setup("display_name", "Source review")
            controller.set_setup("folder", str(folder))
            screen.query_one("#notes-sync-check", Button).press()
        else:
            screen.query_one("#library-notes-manage-sync-folders", Button).press()
            selector = (
                "#notes-sync-root-migration-0"
                if source == "migration"
                else "#notes-sync-root-review-0"
            )
            action = await _wait_for_selector(screen, pilot, selector)
            action.press()
            if source == "migration":
                # Not with the pilot: the screen's own message pump awaits this
                # check, so a pause that starts before the check is reached
                # waits for the pump, and the pump for the release below.
                try:
                    await asyncio.wait_for(migration_checked.wait(), timeout=15)
                    opened_before_await = (
                        screen._notes_state.view == "lasting_add"
                        and screen._notes_state.lasting_origin == "roots"
                    )
                finally:
                    release_migration.set()
                assert opened_before_await

        action_selector = (
            "#notes-sync-apply" if source == "root" else "#notes-sync-activate"
        )
        action = await _wait_for_selector(screen, pilot, action_selector)
        assert screen._library_notes_sync_controller.snapshot.review.source == source
        action.press()
        check_again = await _wait_for_selector(screen, pilot, "#notes-sync-check-again")
        call_name = "review_setup" if source == "setup" else "check_root"
        before = len([call for call in runtime.calls if call[0] == call_name])
        check_again.press()
        await _wait_for_condition(
            pilot,
            lambda: (
                len([call for call in runtime.calls if call[0] == call_name])
                == before + 1
            ),
            message=f"{source} Check again did not route to {call_name}",
        )
        assert screen._library_notes_sync_controller.snapshot.review.source == source


@pytest.mark.asyncio
@pytest.mark.parametrize("source", ("root", "migration"))
@pytest.mark.parametrize("outcome", ("exception", "malformed"))
async def test_failed_persisted_check_again_uses_rendered_source_in_mounted_screen(
    source: str, outcome: str
) -> None:
    token = "a" * 64
    root_id = "root-1"
    root = NotesSyncRootRuntimeSnapshot(
        root_id,
        "paused" if source == "migration" else "needs_attention",
        "review_migration" if source == "migration" else "review_changes",
    )

    class _FailedCheckRuntime:
        def __init__(self) -> None:
            self.calls: list[tuple[object, ...]] = []
            self.attempts = 0

        def snapshot(self) -> NotesSyncRuntimeSnapshot:
            return NotesSyncRuntimeSnapshot("active", "sync_now", (root,))

        async def check_root(self, selected_root: str) -> ReconciliationPlan:
            self.attempts += 1
            self.calls.append(("check_root", selected_root))
            if self.attempts == 1:
                if outcome == "exception":
                    raise RuntimeError("check failed")
                return object()  # type: ignore[return-value]
            return ReconciliationPlan(
                root_id=selected_root,
                observation_token=token,
                safe_actions=(),
                attention=(),
                skips=(),
                managed_placement_effects=(),
                deletion_groups=(),
            )

        async def conflict_labels(
            self, _root_id: str, _token: str
        ) -> tuple[RuntimeConflictLabel, ...]:
            return ()

    runtime = _FailedCheckRuntime()
    app = _build_test_app()
    _seed_conversations(app, [], notes=_two_notes())
    app.notes_sync_runtime_owner = runtime
    host = _JourneyHarness(app)
    async with host.run_test(size=(60, 20)) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        screen.query_one("#library-row-browse-notes", Button).press()
        await _wait_for_selector(screen, pilot, "#library-notes-add-from-files")
        screen.query_one("#library-notes-manage-sync-folders", Button).press()
        selector = (
            "#notes-sync-root-migration-0"
            if source == "migration"
            else "#notes-sync-root-review-0"
        )
        (await _wait_for_selector(screen, pilot, selector)).press()
        retry = await _wait_for_selector(screen, pilot, "#notes-sync-check-again")
        failed = screen._library_notes_sync_controller.snapshot.review

        assert failed.source == source
        assert failed.root_id == root_id
        assert failed.activation is (source == "migration")
        retry.press()
        await _wait_for_condition(
            pilot,
            lambda: runtime.attempts == 2,
            message=f"{source} failed Check again did not reach check_root",
        )
        await _wait_for_selector(
            screen,
            pilot,
            "#notes-sync-activate" if source == "migration" else "#notes-sync-apply",
        )

    assert runtime.calls == [("check_root", root_id), ("check_root", root_id)]


@pytest.mark.asyncio
async def test_lasting_attention_survives_a_fresh_screen_and_prioritizes_review() -> (
    None
):
    """A fresh remount keeps projected attention and its next action."""
    root = NotesSyncRootRuntimeSnapshot(
        "root.attention:opaque",
        "needs_attention",
        "review_changes",
        "op-1",
        display_name="Vault sync",
    )
    for visit in range(2):
        app = _build_test_app()
        _seed_conversations(app, [], notes=_two_notes())
        app.notes_sync_runtime_owner = _runtime(root)
        host = _JourneyHarness(app)
        async with host.run_test(size=(60, 20)) as pilot:
            screen = _active_library_screen(host)
            await _wait_for_library_shell(screen, pilot)
            screen.query_one("#library-row-browse-notes", Button).press()
            manage = await _wait_for_selector(
                screen, pilot, "#library-notes-manage-sync-folders"
            )
            manage.press()
            review = await _wait_for_selector(
                screen, pilot, "#notes-sync-root-review-0"
            )
            await pilot.pause()

            assert review.has_class("console-action-primary"), visit
            assert "Needs attention · Next: Review changes" in _painted_text(host)
            # task-32451: the row is titled with the runtime's name for the
            # root, not a placeholder.
            assert "Vault sync" in _painted_text(host)
            assert "name unavailable" not in _painted_text(host)
            assert screen.query_one("#notes-sync-root-retarget-0", Button).disabled
            retarget = screen.query_one("#notes-sync-root-retarget-0", Button)
            assert retarget.disabled
            assert screen.query_one("#notes-sync-root-disconnect-0", Button).disabled
            _assert_legible_painted_text(
                host,
                retarget,
                "○ Retarget",
                theme_name="textual-dark",
            )
            assert review in host.screen._compositor.visible_widgets
            assert (
                screen.query_one("#notes-sync-roots-back", Button)
                in host.screen._compositor.visible_widgets
            )


@pytest.mark.asyncio
async def test_lasting_runtime_reopens_and_resumes_a_durable_incomplete_journal(
    tmp_path: Path,
) -> None:
    """A new runtime instance claims and resumes an on-disk pending operation."""
    original = _runtime_store(tmp_path)
    _pending_operation(original)
    assert (
        original.get_operation("operation-1").state is NotesSyncOperationState.PENDING
    )

    reopened = NotesDeviceStateStore(tmp_path / "sync.sqlite3")
    adapter = _RuntimeAdapter([_runtime_input()])
    owner, coordinator, _watcher = _runtime_owner(
        store=reopened,
        admitted=True,
        adapter=adapter,
    )

    await owner.start()
    try:
        assert coordinator.acquire_calls == 1
        assert adapter.executor.reconstructed == ["operation-1"]
        assert adapter.executor.resumed == ["operation-1"]
        assert reopened.get_operation("operation-1").state is (
            NotesSyncOperationState.PENDING
        )
        assert owner.snapshot().roots[0].status == "up_to_date"
    finally:
        await owner.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("choice", "label"),
    (
        (NotesSyncConflictChoice.KEEP_FILE, "Keep file"),
        (NotesSyncConflictChoice.KEEP_NOTE, "Keep note"),
        (NotesSyncConflictChoice.KEEP_BOTH, "Keep both"),
        (NotesSyncConflictChoice.SKIP, "Skip for now"),
    ),
)
async def test_real_authority_conflict_choice_journey_is_durable_and_undoable(
    tmp_path: Path,
    choice: NotesSyncConflictChoice,
    label: str,
) -> None:
    """Join Check, comparison, staging, apply, restart, history, and Undo."""

    case = tmp_path / choice.value
    case.mkdir()
    notes_path, state_path, sync_root = _seed_real_conflict_authority(case)
    outside = case / "outside.md"
    outside.write_text("outside sentinel", encoding="utf-8")
    owner, database, interop, controller = await _start_real_conflict_stack(
        notes_path, state_path
    )
    operation_id: str | None = None
    try:
        await controller.check_root("root-1")
        reviewed = controller.snapshot.review
        assert reviewed.rows, controller.snapshot.status_line
        row = next(item for item in reviewed.rows if item.item_id == "binding-1")
        assert row.conflict_eligible
        await controller.show_conflict_comparison(
            "root-1", reviewed.observation_token, "binding-1"
        )
        comparison = controller.snapshot.comparison
        assert comparison is not None
        assert comparison.diff.startswith("--- Note\n+++ File\n")
        controller.return_to_conflict_choices(
            "root-1", reviewed.observation_token, "binding-1"
        )
        controller.stage_attention_choice(
            "root-1", reviewed.observation_token, "binding-1", label
        )
        staged_note = database.get_note_by_id("note-1")
        assert staged_note is not None and staged_note["content"] == "note side"
        assert (sync_root / "note.md").read_text(encoding="utf-8") == "file side"

        await controller.apply_reviewed("root-1", reviewed.observation_token)

        if choice is NotesSyncConflictChoice.SKIP:
            assert controller.snapshot.review.can_apply is False
            assert controller.snapshot.receipts == ()
            assert "cannot be applied" in controller.snapshot.status_line
        else:
            receipt = controller.snapshot.receipts
            assert len(receipt) == 1
            assert receipt[0].choice is choice
            assert receipt[0].undo_available
            operation_id = receipt[0].operation_id
            note = database.get_note_by_id("note-1")
            assert note is not None
            expected_note = (
                "note side"
                if choice is NotesSyncConflictChoice.KEEP_NOTE
                else "file side"
            )
            expected_file = (
                "note side"
                if choice is NotesSyncConflictChoice.KEEP_NOTE
                else "file side"
            )
            assert note["content"] == expected_note
            assert (sync_root / "note.md").read_text(encoding="utf-8") == expected_file
            assert database.count_notes() == (
                2 if choice is NotesSyncConflictChoice.KEEP_BOTH else 1
            )
    finally:
        await _close_real_conflict_stack(owner, database, interop)

    assert outside.read_text(encoding="utf-8") == "outside sentinel"
    with PosixNotesSyncFilesystem(sync_root) as filesystem:
        with pytest.raises(NotesSyncFilesystemError, match="invalid_relative_path"):
            filesystem.observe("../outside.md")

    (
        fresh_owner,
        fresh_database,
        fresh_interop,
        fresh_controller,
    ) = await _start_real_conflict_stack(notes_path, state_path)
    try:
        await fresh_controller.check_root("root-1")
        fresh_token = fresh_controller.snapshot.review.observation_token
        await fresh_controller.show_resolution_history("root-1")
        history = fresh_controller.snapshot.history
        if choice is NotesSyncConflictChoice.SKIP:
            assert history.rows == ()
            unchanged_note = fresh_database.get_note_by_id("note-1")
            assert unchanged_note is not None
            assert unchanged_note["content"] == "note side"
            assert (sync_root / "note.md").read_text(encoding="utf-8") == "file side"
            return

        assert operation_id is not None
        assert len(history.rows) == 1
        assert history.rows[0].operation_id == operation_id
        assert history.rows[0].choice is choice
        assert history.rows[0].undo_available
        await fresh_controller.undo_conflict_resolution(
            "root-1", fresh_token, operation_id, history_page=1
        )
        restored = fresh_database.get_note_by_id("note-1")
        assert restored is not None and restored["content"] == "note side"
        assert (sync_root / "note.md").read_text(encoding="utf-8") == "file side"
        assert fresh_database.count_notes() == 1
        assert fresh_controller.snapshot.history.rows[0].state == "undone"
    finally:
        await _close_real_conflict_stack(fresh_owner, fresh_database, fresh_interop)


@pytest.mark.asyncio
async def test_folder_files_and_session_git_use_supported_40x20_navigator(
    tmp_path: Path,
) -> None:
    """Exercise Folder files and Session Git through the real Library route."""
    root = tmp_path / "scratch-folder-notes"
    root.mkdir()
    (root / "entry.md").write_text("scratch\n", encoding="utf-8")
    subprocess.run(("git", "init", "--quiet", str(root)), check=True, timeout=10)
    replica = FileNotesReplica(":memory:")
    workspace = LibraryFileNotesWorkspace(
        root=root,
        replica=replica,
        poll_interval=10,
    )
    try:
        async with _production_workspace_context(workspace, size=(40, 20)) as pilot:
            await pilot.pause()
            authority = workspace.query_one("#file-notes-authority", Static)
            session_git = workspace.query_one("#file-notes-session-changes", Button)
            assert "Folder files" in _painted_text(pilot.app)
            assert authority in pilot.app.screen._compositor.visible_widgets
            # task-32294 AC#2: at 40x20 the adaptive shell gives the whole
            # width to the navigator and collapses the WORK pane (measured:
            # `#file-notes-work` sits at x=40 w=1, off the right edge), so
            # Session Git -- a work-pane control -- is mounted but not
            # composited. Reopening the pane through its grip does not help
            # either: the button then lands on row 19 of a 20-row terminal,
            # below the pane's own 12 rows. That reachability gap is a
            # PRODUCT gap filed separately; what 40x20 is supposed to show
            # is the navigator, and what this test then proves is that the
            # Session Git route still works from here.
            visible = pilot.app.screen._compositor.visible_widgets
            assert session_git.is_mounted and session_git not in visible
            assert (
                workspace.query_one("#library-file-notes-items-grip", Button)
                in visible
            ), "the grip that reopens the work pane must at least be on screen"

            session_git.focus()
            session_git.press()
            await _wait_until(
                pilot,
                lambda: (
                    bool(workspace.query("#file-notes-git-back"))
                    and workspace.query_one("#file-notes-git-back", Button).display
                ),
                "Session Git did not open at 40x20",
            )
            await pilot.pause()
            # task-32294 AC#2/#3: the ROUTE opens and takes focus at 40x20 --
            # that much is real and is what this test guards. What it cannot
            # claim here is PAINT: Session Git renders inside the work pane,
            # which this width collapses off-screen (see the comment above),
            # so nothing it paints is on screen. Assert the state the press
            # actually changed -- the navigator's mode (measured: "files"
            # without the press) and the focus hand-off below -- rather than
            # `#file-notes-git-back.display`, which is a Button's default
            # True and would survive any regression here. (The git panel's
            # own `display` stays False at this point too: `_sync_navigator_
            # mode` shows it only in the work pane's manage mode.) Making
            # the work pane claim the screen at this width is the product
            # half, filed separately.
            assert workspace._navigator_mode == "git"
            assert getattr(pilot.app.focused, "id", None) in {
                "file-notes-git-back",
                "file-notes-git-rows",
            }
    finally:
        replica.close()


@pytest.mark.asyncio
async def test_session_git_executes_stage_commit_cancel_push_cancel_and_result(
    tmp_path: Path,
) -> None:
    """Physically drive one staged commit and guarded push through Library."""
    owner, binding, replica, service, workspace = _push_workspace_fixture(tmp_path)
    try:
        async with _production_workspace_context(workspace, size=(120, 40)) as pilot:
            session_git = workspace.query_one(
                "#file-notes-session-changes",
                Button,
            )
            session_git.press()
            await _wait_until(
                pilot,
                lambda: len(service.status_calls) == 1,
                "Session Git status did not load",
            )
            await _wait_for_current_git_row_projection(workspace)

            service.rows = (
                _row("owned", group_id=1, unstage_eligible=True),
                _row("owned", group_id=2, unstage_eligible=True),
            )
            workspace.query_one(
                "#file-notes-git-stage-selected",
                Button,
            ).press()
            await _wait_until(
                pilot,
                lambda: (
                    service.stage_calls == [(1,)] and len(service.status_calls) == 2
                ),
                "physical Stage did not publish the refreshed staged rows",
            )
            await _wait_for_current_git_row_projection(workspace)
            commit = workspace.query_one("#file-notes-git-commit-staged", Button)
            assert commit.display and str(commit.label) == "Commit staged (2)"

            commit.press()
            await _wait_until(
                pilot,
                lambda: workspace._git_panel_widget.commit_phase == "form",
                "commit form did not open",
            )
            workspace.query_one(
                "#file-notes-git-commit-subject", Input
            ).value = "Cancelled draft"
            workspace.query_one("#file-notes-git-commit-cancel", Button).press()
            await _wait_until(
                pilot,
                lambda: workspace._git_panel_widget.commit_phase == "list",
                "commit Cancel did not return to Session Git",
            )
            assert service.commit_calls == []

            service.commit_outcomes.append(
                CommitOutcome(
                    "succeeded",
                    "Committed 2 reviewed session notes.",
                    commit_object_id="b" * 40,
                    committed_note_count=2,
                )
            )
            status_generation = owner.next_status_generation(binding)
            assert status_generation is not None
            service.published_commit_status = SessionGitStatus(
                binding_generation=binding.generation,
                status_generation=status_generation,
                state="ready",
                rows=(),
                repository=service.repository,
                head=service.head,
            )
            commit.press()
            await _wait_until(
                pilot,
                lambda: workspace._git_panel_widget.commit_phase == "form",
                "fresh commit form did not open",
            )
            workspace.query_one(
                "#file-notes-git-commit-subject", Input
            ).value = "Reviewed session notes"
            await pilot.pause()
            workspace.query_one("#file-notes-git-commit-review", Button).press()
            await _wait_until(
                pilot,
                lambda: workspace._git_panel_widget.commit_phase == "review",
                "commit review did not render",
            )
            workspace.query_one("#file-notes-git-commit-confirm", Button).press()
            await _wait_until(
                pilot,
                lambda: (
                    len(service.commit_calls) == 1
                    and workspace._git_panel_widget.commit_phase == "list"
                ),
                "reviewed commit result did not settle",
            )
            assert workspace._action_detail == "Committed 2 reviewed session notes."

            _publish_candidate_on_owner(
                owner,
                binding,
                service.repository,
                parent_oid="a" * 40,
                candidate_oid="d" * 40,
            )
            candidate_a = owner.snapshot(binding).push_candidate
            assert candidate_a is not None
            service.head = replace(
                service.head,
                branch=candidate_a.candidate.local_branch_ref,
                object_id=candidate_a.candidate.candidate_oid,
            )
            workspace._rehydrate_git_presentation()
            cancel_release = asyncio.Event()
            service.plan_push_operation(
                "local_proof",
                _push_destination_policy_result("blocked"),
                cancel_release,
            )
            service.cancel_push_result = True
            workspace.query_one("#file-notes-git-push-review", Button).press()
            await _wait_until(
                pilot,
                lambda: (
                    service.push_review_calls == [binding]
                    and workspace._git_panel_widget.push_phase == "checking_candidate"
                ),
                "push review did not enter its cancellable check",
            )
            observer = workspace._push_observer_task
            workspace.query_one("#file-notes-git-push-cancel", Button).press()
            await _wait_until(
                pilot,
                lambda: workspace._git_panel_widget.push_phase == "list",
                "push Cancel did not return to Session Git",
            )
            assert service.cancel_push_calls == [binding]
            cancel_release.set()
            assert observer is not None
            await observer

            _publish_candidate_on_owner(
                owner,
                binding,
                service.repository,
                parent_oid="d" * 40,
                candidate_oid="e" * 40,
            )
            candidate_b = owner.snapshot(binding).push_candidate
            assert candidate_b is not None and candidate_b != candidate_a
            service.head = replace(
                service.head,
                branch=candidate_b.candidate.local_branch_ref,
                object_id=candidate_b.candidate.candidate_oid,
            )
            workspace._rehydrate_git_presentation()
            destination = _push_destination_projection()
            local_release = asyncio.Event()
            preflight_release = asyncio.Event()
            push_release = asyncio.Event()
            handle = object.__new__(PushReviewHandle)
            review = PushReviewProjection(candidate_b.candidate, destination, "origin")
            push_result = PushExecutionResult(
                "succeeded",
                push_outcome_copy("succeeded"),
            )
            service.plan_push_operation(
                "local_proof",
                _push_destination_policy_result("ready", destination),
                local_release,
            )
            service.plan_push_operation(
                "preflight",
                PushPreflightResult("review", handle, review),
                preflight_release,
            )
            service.plan_push_operation("push", push_result, push_release)

            workspace.query_one("#file-notes-git-push-review", Button).press()
            await _wait_until(
                pilot,
                lambda: service.push_review_calls == [binding, binding],
                "fresh candidate push review did not start",
            )
            local_release.set()
            await _wait_until(
                pilot,
                # The dialog is the current screen before it has its buttons.
                lambda: (
                    isinstance(
                        workspace.app.screen,
                        git_panel_module.PushDestinationAuthorizationDialog,
                    )
                    and workspace.app.screen.query("#file-notes-push-auth-confirm")
                ),
                "push destination authorization did not open",
            )
            workspace.app.screen.query_one(
                "#file-notes-push-auth-confirm",
                Button,
            ).press()
            await _wait_until(
                pilot,
                lambda: len(service.authorize_and_check_calls) == 1,
                "authorized push preflight did not start",
            )
            preflight_release.set()
            await _wait_until(
                pilot,
                lambda: workspace._git_panel_widget.push_phase == "review",
                "immutable push review did not render",
            )
            workspace.query_one("#file-notes-git-push-confirm", Button).press()
            await _wait_until(
                pilot,
                lambda: service.push_calls == [binding],
                "reviewed push did not start",
            )
            service.mark_push_child_started()
            push_release.set()
            await _wait_until(
                pilot,
                lambda: workspace._git_panel_widget.push_phase == "result",
                "push result did not render",
            )
            result_copy = workspace.query_one(
                "#file-notes-git-push-result-copy",
                TextArea,
            )
            assert result_copy.text == push_result.outcome.message
            workspace.query_one("#file-notes-git-push-back-session", Button).press()
            await _wait_until(
                pilot,
                lambda: workspace._git_panel_widget.push_phase == "list",
                "push result Back did not return to Session Git",
            )
    finally:
        await workspace.shutdown()
        owner.shutdown()
        replica.close()


# ---------------------------------------------------------------------------
# task-32604: a Chatbook edit inside an active "Both ways" root
# ---------------------------------------------------------------------------


def _production_note_session_port(
    database: CharactersRAGDB,
    interop: NotesInteropService,
    owner: NotesSyncRuntimeOwner | None,
) -> Any:
    """Build the shipped Library save seam over real Notes authorities."""

    from datetime import datetime, timezone

    from tldw_chatbook.UI.Library_Modules.note_session_port import (
        _LibraryDatabaseNoteSessionPort,
    )
    from tldw_chatbook.UI.Screens.library_screen import LibraryScreen

    return _LibraryDatabaseNoteSessionPort(
        run_service_call=LibraryScreen._run_library_service_call,
        notes_scope_service=NotesScopeService(
            local_notes_service=interop,
            server_service=None,
            folder_repository=LocalNoteFolderRepository(database),
        ),
        notes_service=interop,
        user_id="user-1",
        clock=lambda: datetime.now(timezone.utc),
        notes_sync_runtime=lambda: owner,
    )


@pytest.mark.asyncio
async def test_a_chatbook_note_save_reaches_the_file_of_an_active_both_ways_root(
    tmp_path: Path,
) -> None:
    """task-32604 AC#2/AC#4: the editor's save seam signals the sync runtime.

    The polling watcher signs filesystem metadata only, so before this the
    note side produced no hint at all and the pending ``update_file`` was
    never run -- the file kept its old bytes until something touched the
    disk. Drives the shipped ``_LibraryDatabaseNoteSessionPort`` over the
    production runtime/executor/filesystem stack.
    """

    from tldw_chatbook.Library.library_notes_session import PortSaveKind
    from tldw_chatbook.Library.library_notes_state import DatabaseNoteSavePayload

    notes_path, state_path, sync_root = _seed_real_conflict_authority(
        tmp_path, diverge=False
    )
    target = sync_root / "note.md"
    assert target.read_text(encoding="utf-8") == "baseline"
    owner, database, interop, _controller = await _start_real_conflict_stack(
        notes_path, state_path
    )
    try:
        port = _production_note_session_port(database, interop, owner)
        note = database.get_note_by_id("note-1")
        assert note is not None
        reply = await port.save_note(
            "note-1",
            int(note["version"]),
            DatabaseNoteSavePayload(
                title="Joined conflict",
                body="edited in Chatbook",
                keywords=(),
                revision=1,
            ),
        )
        assert reply.kind is PortSaveKind.SAVED
        await owner.settle()
        assert target.read_text(encoding="utf-8") == "edited in Chatbook"
        receipts = await owner.write_receipts("root-1")
        assert [receipt.kind for receipt in receipts] == ["update_file"]
        assert receipts[0].relative_path == "note.md"
    finally:
        await _close_real_conflict_stack(owner, database, interop)


@pytest.mark.asyncio
async def test_a_note_save_without_a_runtime_still_returns_its_saved_reply(
    tmp_path: Path,
) -> None:
    """task-32604: harnesses without a lasting-sync runtime save unchanged."""

    from tldw_chatbook.Library.library_notes_session import PortSaveKind
    from tldw_chatbook.Library.library_notes_state import DatabaseNoteSavePayload

    notes_path, _state_path, _sync_root = _seed_real_conflict_authority(
        tmp_path, diverge=False
    )
    database = CharactersRAGDB(notes_path, client_id="task-32604-no-runtime")
    interop = NotesInteropService(
        base_db_directory=notes_path.parent,
        api_client_id="task-32604-no-runtime",
        global_db_to_use=database,
    )
    try:
        port = _production_note_session_port(database, interop, None)
        note = database.get_note_by_id("note-1")
        assert note is not None
        reply = await port.save_note(
            "note-1",
            int(note["version"]),
            DatabaseNoteSavePayload(
                title="Joined conflict",
                body="no runtime here",
                keywords=(),
                revision=1,
            ),
        )
        assert reply.kind is PortSaveKind.SAVED
        assert database.get_note_by_id("note-1")["content"] == "no runtime here"
    finally:
        interop.close_all_user_connections()
        database.close_connection()


@pytest.mark.asyncio
async def test_check_changes_reprojects_a_root_holding_an_unwritten_note_edit(
    tmp_path: Path,
) -> None:
    """task-32604 AC#1/AC#3: no "✓ Up to date" over a pending ``update_file``.

    The runtime already republishes ``changes_available``/``review_changes``
    during a manual check; ``sync_now`` never re-projected the row, so the
    roots list kept the projection it held before the check -- and the
    canvas offers Review only for ``review_changes``.
    """

    notes_path, state_path, sync_root = _seed_real_conflict_authority(
        tmp_path, diverge=False
    )
    owner, database, interop, controller = await _start_real_conflict_stack(
        notes_path, state_path
    )
    try:
        controller.refresh_roots()
        assert controller.snapshot.roots[0].status == "up_to_date"
        note = database.get_note_by_id("note-1")
        assert note is not None
        assert database.update_note(
            "note-1",
            {"title": "Joined conflict", "content": "note side only"},
            int(note["version"]),
        )
        await controller.sync_now("root-1")
        row = controller.snapshot.roots[0]
        assert row.status == "changes_available"
        assert row.status_label == "◌ Changes available"
        assert row.next_action == "review_changes"
        assert row.next_action_label == "Review changes"
        assert controller.snapshot.phase == "review"
        assert controller.snapshot.status_line == (
            "Manual check finished. 1 change to review."
        )
        # The check itself stays mutation-free.
        assert (sync_root / "note.md").read_text(encoding="utf-8") == "baseline"
    finally:
        await _close_real_conflict_stack(owner, database, interop)


@pytest.mark.asyncio
async def test_check_changes_on_a_clean_root_says_nothing_to_review(
    tmp_path: Path,
) -> None:
    """task-32604 AC#3: an empty plan is named, not offered as a review."""

    notes_path, state_path, _sync_root = _seed_real_conflict_authority(
        tmp_path, diverge=False
    )
    owner, database, interop, controller = await _start_real_conflict_stack(
        notes_path, state_path
    )
    try:
        await controller.sync_now("root-1")
        assert controller.snapshot.status_line == "Nothing to review."
        assert controller.snapshot.phase == "roots"
        assert controller.snapshot.roots[0].status == "up_to_date"
        assert controller.snapshot.roots[0].next_action == "sync_now"
    finally:
        await _close_real_conflict_stack(owner, database, interop)


@pytest.mark.asyncio
async def test_check_changes_lands_on_the_review_it_built_in_a_mounted_screen(
    tmp_path: Path,
) -> None:
    """task-32604 AC#3: "Check changes" reaches the effects it just planned."""

    notes_path, state_path, _sync_root = _seed_real_conflict_authority(
        tmp_path, diverge=False
    )
    owner, database, interop, _controller = await _start_real_conflict_stack(
        notes_path, state_path
    )
    try:
        note = database.get_note_by_id("note-1")
        assert note is not None
        assert database.update_note(
            "note-1",
            {"title": "Joined conflict", "content": "note side only"},
            int(note["version"]),
        )
        app = _build_test_app()
        _seed_conversations(app, [], notes=_two_notes())
        app.notes_sync_runtime_owner = owner
        host = _JourneyHarness(app)
        async with host.run_test(size=(80, 30)) as pilot:
            screen = _active_library_screen(host)
            await _wait_for_library_shell(screen, pilot)
            screen.query_one("#library-row-browse-notes", Button).press()
            await _wait_for_selector(screen, pilot, "#library-notes-manage-sync-folders")
            screen.query_one("#library-notes-manage-sync-folders", Button).press()
            check = await _wait_for_selector(screen, pilot, "#notes-sync-root-check-0")
            assert screen._notes_state.view == "lasting_roots"
            # Final review (Task 10 N-1): the folder list's ‹ Notes names
            # where Enter goes -- "back to notes" -- from the same decision
            # the control and the Escape chip read; the lasting tier paints
            # that label in place of its literal "run action". RED at
            # 29d2272b95: the tier fell back to ``enter run action``.
            roots_back = await _wait_for_selector(screen, pilot, "#notes-sync-roots-back")
            assert screen._library_focus_enter_label(roots_back) == "back to notes"
            screen.set_focus(roots_back)
            await _wait_for_condition(
                pilot,
                lambda: screen.focused is roots_back
                and ("enter", "back to notes") in screen._library_notes_footer_shortcuts(),
                message=(
                    "‹ Notes focused with its Enter chip: "
                    f"{screen._library_notes_footer_shortcuts()!r}"
                ),
            )
            assert ("enter", "run action") not in screen._library_notes_footer_shortcuts()
            check.press()
            await _wait_for_condition(
                pilot,
                lambda: screen._notes_state.view == "lasting_add",
                message="Check changes never reached the review it built",
            )
            assert screen._notes_state.lasting_origin == "roots"
            controller = screen._library_notes_sync_controller
            assert controller.snapshot.phase == "review"
            assert controller.snapshot.review.safe_count == 1
            # The review opened from Manage sync folders: its Back goes to
            # the folder list, and Enter on it says so (the SAME decision as
            # Escape's chip). RED at 29d2272b95 for the same reason.
            review_back = await _wait_for_selector(screen, pilot, "#notes-sync-back")
            assert screen._library_focus_enter_label(review_back) == "back to sync folders"
            screen.set_focus(review_back)
            await _wait_for_condition(
                pilot,
                lambda: screen.focused is review_back
                and ("enter", "back to sync folders")
                in screen._library_notes_footer_shortcuts()
                # 80x30 paints the compact tier: "esc sync folders".
                and dict(screen._library_notes_footer_shortcuts()).get("esc")
                in {"back to sync folders", "sync folders"},
                message=(
                    "the review's Back focused with its Enter chip: "
                    f"{screen._library_notes_footer_shortcuts()!r}"
                ),
            )
            assert ("enter", "run action") not in screen._library_notes_footer_shortcuts()
    finally:
        await _close_real_conflict_stack(owner, database, interop)
