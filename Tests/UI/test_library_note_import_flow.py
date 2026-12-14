"""Retained-shell integration for reviewed one-time Database Notes import."""

from __future__ import annotations

import asyncio
import hashlib
import threading
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
from uuid import uuid4

import pytest
from textual.widgets import Button, Static

from Tests.Notes.test_note_import_obsidian import _build_vault
from Tests.private_profile import private_profile_test
from Tests.UI.app_factory import _build_test_app
from Tests.UI.library_notes_bulk_support import until_settled
from Tests.UI.test_library_shell import (
    LIBRARY_TEST_SIZE,
    LibraryHarness,
    LibraryProductionCSSHarness,
    _active_library_screen,
    _seed_conversations,
    _two_conversations,
    _two_notes,
    _wait_for_library_shell,
    _wait_for_condition,
    _wait_for_selector,
)
from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
from tldw_chatbook.UI.Screens import library_screen as library_screen_module
from tldw_chatbook.UI.Library_Modules import library_note_import_wiring
from tldw_chatbook.Library.library_shell_state import (
    LIBRARY_GLYPH_SELECTED,
    LIBRARY_GLYPH_UNSELECTED,
)
from tldw_chatbook.Library.library_note_import_state import (
    NoteImportPhase,
    initial_note_import_snapshot,
)
from tldw_chatbook.Notes.note_import_execution_models import (
    ImportExecutionReceipt,
    ImportSessionState,
)
from tldw_chatbook.Notes.note_folder_repository import LocalNoteFolderRepository
from tldw_chatbook.Notes.Notes_Library import NotesInteropService
from tldw_chatbook.Notes.notes_scope_service import NotesScopeService
from tldw_chatbook.Notes.notes_sync_runtime import NotesSyncRuntimeSnapshot
from tldw_chatbook.UI.Screens.library_screen import LibraryScreen
from tldw_chatbook.Widgets.Library import LibraryNotesCanvas
from tldw_chatbook.Widgets.Library.library_note_import_canvas import (
    LibraryNoteImportCanvas,
)


pytestmark = [pytest.mark.asyncio, pytest.mark.bootstrap_profile]


def _resolve_picker_immediately(screen, selected_path: Path | None) -> list[object]:
    dialogs: list[object] = []

    def push_screen(dialog, callback=None):
        dialogs.append(dialog)
        if callback is not None:
            screen.run_worker(callback(selected_path))
        return None

    screen.app.push_screen = push_screen
    return dialogs


async def _open_import_once(screen, pilot, selected_path: Path | None) -> list[object]:
    """Enter Import once through the shipped Add-from-files authority chooser."""
    await _wait_for_selector(screen, pilot, "#library-notes-add-from-files")
    dialogs = _resolve_picker_immediately(screen, selected_path)
    screen.query_one("#library-notes-add-from-files").press()
    await _wait_for_selector(screen, pilot, "#notes-add-import-once")
    screen.query_one("#notes-add-import-once").press()
    await _wait_for_selector(
        screen,
        pilot,
        "#note-import-destination"
        if selected_path is not None
        else "#library-notes-import-back",
    )
    return dialogs


def _painted_text(app) -> str:
    return "\n".join(strip.text for strip in app.screen._compositor.render_strips())


def _painted_widget_text(app, widget) -> str:
    """Check the widget's actual painted copy without assuming line breaks."""
    strips = app.screen._compositor.render_strips()
    region = widget.region
    return " ".join(
        " ".join(
            strips[y].crop(region.x, region.right).text
            for y in range(region.y, min(region.bottom, len(strips)))
        ).split()
    )


def _assert_inside(outer, inner) -> None:
    assert outer.region.contains_region(inner.region), (
        f"{inner.id} {inner.region} escaped {outer.id} {outer.region}"
    )


@pytest.mark.parametrize("size", ((120, 36), (60, 20)))
async def test_database_notes_import_once_journey_is_painted_focused_and_retained(
    size: tuple[int, int], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Drive the one production chooser and verify its compact physical path."""
    app = _build_test_app()
    _seed_conversations(app, [], notes=_two_notes())
    app.notes_sync_runtime_owner = SimpleNamespace(
        snapshot=lambda: NotesSyncRuntimeSnapshot("active", "sync_now")
    )
    host = LibraryProductionCSSHarness(app)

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


@private_profile_test
@pytest.mark.parametrize("size", ((120, 36), (60, 20)))
async def test_import_once_checks_cancels_then_persists_a_reviewed_receipt(
    size: tuple[int, int],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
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
    host = LibraryProductionCSSHarness(app)

    try:
        async with host.run_test(size=size) as pilot:
            screen = _active_library_screen(host)
            await _wait_for_library_shell(screen, pilot)
            screen.query_one("#library-row-browse-notes", Button).press()
            await _open_import_once(screen, pilot, source)
            screen.query_one("#note-import-destination").value = "Inbox"
            await pilot.pause()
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
            await pilot.pause()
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


@private_profile_test
async def test_picker_file_enters_destination_without_immediate_note_mutation(
    tmp_path: Path,
    request: pytest.FixtureRequest,
) -> None:
    app = _build_test_app()
    _seed_conversations(app, _two_conversations(), notes=_two_notes())
    host = LibraryHarness(app)
    source = tmp_path / "review-me.md"
    source.write_text("# Review me\nBody", encoding="utf-8")

    async with host.run_test(size=LIBRARY_TEST_SIZE) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        screen.query_one("#library-row-browse-notes").press()
        await _wait_for_selector(screen, pilot, "#library-notes-add-from-files")
        canvas = screen.query_one("#library-notes-canvas", LibraryNotesCanvas)
        dialogs = await _open_import_once(screen, pilot, source)

        assert dialogs
        assert screen.query_one("#library-notes-canvas") is canvas
        assert screen._notes_state.view == "import"
        assert screen._library_note_import_controller.snapshot.selected_paths == (
            source,
        )
        assert app.notes_scope_service.save_calls == []


async def test_import_back_retains_canvas_and_shows_truthful_lasting_availability() -> (
    None
):
    app = _build_test_app()
    app.notes_sync_runtime_owner = SimpleNamespace(
        snapshot=lambda: NotesSyncRuntimeSnapshot("unsupported", "none")
    )
    _seed_conversations(app, _two_conversations(), notes=_two_notes())
    host = LibraryHarness(app)

    async with host.run_test(size=LIBRARY_TEST_SIZE) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        screen.query_one("#library-row-browse-notes").press()
        await _wait_for_selector(screen, pilot, "#library-notes-add-from-files")
        canvas = screen.query_one("#library-notes-canvas", LibraryNotesCanvas)
        await _open_import_once(screen, pilot, None)
        await _wait_for_selector(screen, pilot, "#library-notes-import-back")
        screen.query_one("#library-notes-import-back").press()
        await _wait_for_selector(screen, pilot, "#library-notes-add-from-files")

        assert screen.query_one("#library-notes-canvas") is canvas
        screen.query_one("#library-notes-add-from-files").press()
        await _wait_for_selector(screen, pilot, "#notes-add-keep-synced")
        keep_synced = screen.query_one("#notes-add-keep-synced", Button)
        keep_synced.press()
        await pilot.pause()
        assert screen._library_notes_sync_controller.snapshot.phase == "choose"
        # task-32545 AC#3: was `"unavailable" in status_line.casefold()` -- a
        # proxy for "the line tells the truth", which any rewording breaks
        # silently. The exact sentence is the contract, and it is the same one
        # the disabled Keep-a-folder-synced reason already uses.
        assert screen._library_notes_sync_controller.snapshot.status_line == (
            "Keeping a folder synced isn't ready on this profile yet."
        )
        assert screen.query_one("#notes-add-import-once", Button).disabled is False
        assert screen._notes_state.view == "lasting_add"


async def test_hidden_import_snapshot_is_retained_without_dom_sync() -> None:
    app = _build_test_app()
    _seed_conversations(app, _two_conversations(), notes=_two_notes())
    host = LibraryHarness(app)

    async with host.run_test(size=LIBRARY_TEST_SIZE) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        screen.query_one("#library-row-browse-notes").press()
        await _wait_for_selector(screen, pilot, "#library-notes-add-from-files")
        hidden = replace(
            screen._notes_state.import_snapshot,
            phase="receipt",
            status_line="Import finished.",
            receipt_line="1 imported · 0 updated · 0 skipped · 0 failed",
            receipt_detail="All planned items settled.",
        )
        screen._notes_state.view = "list"

        with patch.object(library_screen_module, "_sync_library_canvas") as sync:
            screen._publish_library_note_import_snapshot(hidden)

        assert screen._notes_state.import_snapshot is hidden
        sync.assert_not_called()


async def test_receipt_back_to_list_can_reopen_the_exact_same_session_receipt() -> None:
    app = _build_test_app()
    _seed_conversations(app, _two_conversations(), notes=_two_notes())
    host = LibraryHarness(app)
    receipt = ImportExecutionReceipt(
        approval_id=str(uuid4()),
        state=ImportSessionState.COMPLETED,
        total=1,
        completed=1,
        imported=1,
        updated=0,
        skipped=0,
        failed=0,
        retryable=0,
    )

    async with host.run_test(size=LIBRARY_TEST_SIZE) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        screen.query_one("#library-row-browse-notes").press()
        await _wait_for_selector(screen, pilot, "#library-notes-add-from-files")
        controller = screen._library_note_import_controller
        controller._state = initial_note_import_snapshot(latest_receipt=receipt)
        controller.revisit_receipt()
        screen._notes_state.view = "import"
        library_screen_module._sync_library_canvas(screen, "notes")
        await _wait_for_selector(screen, pilot, "#library-notes-import-back")

        screen.query_one("#library-notes-import-back").press()
        await _wait_for_selector(screen, pilot, "#library-notes-import-receipt")
        screen.query_one("#library-notes-import-receipt").press()
        await _wait_for_selector(screen, pilot, "#note-import-receipt")

        assert controller.snapshot.receipt is receipt
        assert controller.snapshot.latest_receipt is receipt


async def test_back_during_import_offers_view_and_reopens_same_progress() -> None:
    app = _build_test_app()
    _seed_conversations(app, _two_conversations(), notes=_two_notes())
    host = LibraryHarness(app)

    async with host.run_test(size=LIBRARY_TEST_SIZE) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        screen.query_one("#library-row-browse-notes").press()
        await _wait_for_selector(screen, pilot, "#library-notes-add-from-files")
        controller = screen._library_note_import_controller
        active = replace(controller.snapshot, phase=NoteImportPhase.IMPORTING)
        controller._state = active
        controller.publish()
        screen._notes_state.view = "import"
        library_screen_module._sync_library_canvas(screen, "notes")
        await _wait_for_selector(screen, pilot, "#library-notes-import-back")

        screen.query_one("#library-notes-import-back").press()
        await _wait_for_selector(screen, pilot, "#library-notes-add-from-files")
        reopen = screen.query_one("#library-notes-add-from-files")
        assert reopen.label.plain == "View import"

        begin_selection = Mock()
        picker = Mock()
        controller.begin_selection = begin_selection
        screen._push_library_note_import_picker = picker
        reopen.press()
        await _wait_for_selector(screen, pilot, "#note-import-cancel")

        assert controller.snapshot is active
        # Rewritten 2026-10-29 (TASK-34000.40 fix round 1, review R0 M-7): the
        # re-entry lands on the progress region, not on Cancel import -- a
        # blind Enter after "View import" must not cancel a running import.
        # Cancel import stays painted and one Tab away.
        await _wait_for_condition(
            pilot,
            lambda: getattr(screen.focused, "id", None) == "note-import-body",
            message=lambda: f"re-entry focused {screen.focused!r}",
        )
        assert not screen.query_one("#note-import-cancel", Button).disabled
        begin_selection.assert_not_called()
        picker.assert_not_called()


async def test_import_handler_has_no_screen_owned_waiter() -> None:
    admitted = asyncio.get_running_loop().create_future()
    controller = SimpleNamespace(
        admit_execution=Mock(side_effect=(admitted, None)),
    )
    screen = SimpleNamespace(
        _library_note_import_controller=controller,
        _notes_state=SimpleNamespace(view="import"),
        _library_notes_mutation_fenced=lambda: False,
        _notify_library_note_import_failure=Mock(),
        run_worker=Mock(),
        is_attached=True,
    )
    screen.app = SimpleNamespace(screen=screen)
    first = LibraryNoteImportCanvas.ImportRequested(1)
    second = LibraryNoteImportCanvas.ImportRequested(1)

    LibraryScreen.handle_library_note_import_execute(screen, first)
    LibraryScreen.handle_library_note_import_execute(screen, second)
    assert controller.admit_execution.call_count == 2
    screen.run_worker.assert_not_called()
    assert not admitted.cancelled()


async def test_last_receipt_is_hidden_while_a_new_selection_is_active() -> None:
    receipt = ImportExecutionReceipt(
        approval_id=str(uuid4()),
        state=ImportSessionState.COMPLETED,
        total=1,
        completed=1,
        imported=1,
        updated=0,
        skipped=0,
        failed=0,
        retryable=0,
    )
    idle = initial_note_import_snapshot(latest_receipt=receipt)
    selecting = replace(
        idle,
        phase=NoteImportPhase.DESTINATION,
        selected_paths=(Path("next.md"),),
    )

    assert idle.can_revisit_receipt is True
    assert selecting.can_revisit_receipt is False


@private_profile_test
async def test_real_file_backed_screen_check_is_read_only_then_import_refreshes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
) -> None:
    notes_path = tmp_path / "notes.sqlite"
    receipt_path = tmp_path / "import-receipts.sqlite"
    source = tmp_path / "review-me.md"
    source.write_text("# Review me\n\nBody", encoding="utf-8")
    database = CharactersRAGDB(notes_path, client_id="library-import-e2e")
    folders = LocalNoteFolderRepository(database)
    interop = NotesInteropService(
        base_db_directory=tmp_path,
        api_client_id="library-import-e2e",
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
    host = LibraryHarness(app)

    try:
        async with host.run_test(size=LIBRARY_TEST_SIZE) as pilot:
            screen = _active_library_screen(host)
            await _wait_for_library_shell(screen, pilot)
            screen.query_one("#library-row-browse-notes").press()
            await _open_import_once(screen, pilot, source)
            screen.query_one("#note-import-destination").value = "Inbox"
            await pilot.pause()

            schema_before = tuple(
                database.get_connection()
                .execute(
                    "SELECT type, name, tbl_name, sql FROM sqlite_master "
                    "ORDER BY type, name"
                )
                .fetchall()
            )
            version_before = (
                database.get_connection().execute("PRAGMA user_version").fetchone()[0]
            )
            assert database.count_notes() == 0
            assert folders.get_folder_by_path(("Inbox",)) is None
            assert not receipt_path.exists()

            screen.query_one("#note-import-check").press()
            await _wait_for_selector(screen, pilot, "#note-import-import")

            schema_after_check = tuple(
                database.get_connection()
                .execute(
                    "SELECT type, name, tbl_name, sql FROM sqlite_master "
                    "ORDER BY type, name"
                )
                .fetchall()
            )
            assert schema_after_check == schema_before
            assert (
                database.get_connection().execute("PRAGMA user_version").fetchone()[0]
                == version_before
            )
            assert database.count_notes() == 0
            assert folders.get_folder_by_path(("Inbox",)) is None
            assert not receipt_path.exists()

            screen.query_one("#note-import-import").press()
            await _wait_for_selector(screen, pilot, "#note-import-receipt")
            await _wait_for_condition(
                pilot,
                lambda: screen._local_source_counts.get("notes") == 1,
                message="Imported note never refreshed the local Notes count.",
            )
            await _wait_for_condition(
                pilot,
                lambda: (
                    (projection := screen._build_library_notes_tree_projection())
                    is not None
                    and any(row.label == "Inbox" for row in projection.rows)
                ),
                message="Imported folder never refreshed the Notes tree.",
            )

            assert database.count_notes() == 1
            assert folders.get_folder_by_path(("Inbox",)) is not None
            assert receipt_path.exists()
            assert screen._library_note_import_controller.snapshot.receipt.imported == 1
    finally:
        interop.close_all_user_connections()
        database.close_connection()


async def test_hidden_import_fences_notes_mutations_until_receipt(
    tmp_path: Path,
) -> None:
    app = _build_test_app()
    _seed_conversations(app, _two_conversations(), notes=_two_notes())
    host = LibraryHarness(app)
    receipt = ImportExecutionReceipt(
        approval_id=str(uuid4()),
        state=ImportSessionState.COMPLETED,
        total=1,
        completed=1,
        imported=1,
        updated=0,
        skipped=0,
        failed=0,
        retryable=0,
    )

    async with host.run_test(size=LIBRARY_TEST_SIZE) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        screen.query_one("#library-row-browse-notes").press()
        await _wait_for_selector(screen, pilot, "#library-notes-add-from-files")
        controller = screen._library_note_import_controller
        active = replace(controller.snapshot, phase=NoteImportPhase.IMPORTING)
        controller._state = active
        controller.publish()
        screen._notes_state.view = "import"
        library_screen_module._sync_library_canvas(screen, "notes")
        await _wait_for_selector(screen, pilot, "#library-notes-import-back")
        screen.query_one("#library-notes-import-back").press()
        await _wait_for_selector(screen, pilot, "#library-notes-add-from-files")

        # task-32172 put "#library-notes-sort" back: the folder tree
        # composes it again, and it fences with the rest while an import
        # operation is running.
        for selector in (
            "#library-notes-new",
            "#library-notes-sort",
            "#library-notes-select-toggle",
            "#library-notes-export",
        ):
            assert screen.query_one(selector, Button).disabled is True
        assert all(button.disabled for button in screen.query(".library-notes-row"))
        view_import = screen.query_one("#library-notes-add-from-files", Button)
        assert view_import.disabled is False
        assert view_import.label.plain == "View import"
        assert screen._begin_library_notes_operation("export") is None
        with patch.object(screen, "run_worker") as run_worker:
            screen._schedule_library_notes_tree_mutation(
                "create_folder", name="Blocked", parent_id=None
            )
        run_worker.assert_not_called()
        assert screen._begin_library_note_create() is None

        view_import.press()
        await _wait_for_selector(screen, pilot, "#note-import-cancel")
        assert controller.snapshot is active
        screen.query_one("#library-notes-import-back").press()
        await _wait_for_selector(screen, pilot, "#library-notes-add-from-files")

        settled = replace(
            active,
            phase=NoteImportPhase.RECEIPT,
            receipt=receipt,
            latest_receipt=receipt,
            cancel_requested=False,
        )
        controller._state = settled
        controller.publish()
        library_screen_module._sync_library_canvas(screen, "notes")
        await pilot.pause()

        # task-32172 put "#library-notes-sort" back: the folder tree
        # composes it again, and it fences with the rest while an import
        # operation is running.
        for selector in (
            "#library-notes-new",
            "#library-notes-sort",
            "#library-notes-select-toggle",
            "#library-notes-export",
        ):
            assert screen.query_one(selector, Button).disabled is False
        assert all(not button.disabled for button in screen.query(".library-notes-row"))
        screen.query_one("#library-notes-add-from-files").press()
        await _wait_for_selector(screen, pilot, "#notes-add-import-once")
        assert screen._notes_state.view == "lasting_add"


@private_profile_test
async def test_real_import_then_back_offers_last_import_and_names_the_skips(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
) -> None:
    """A settled import leaves Last import on the list and names what it skipped.

    Task-32134 AC#2 and task-32130 AC#3 through the shipped path: a real
    folder import, the shipped Back to Notes button, then the button the
    Notes list renders from ``can_revisit_receipt``.
    """
    notes_path = tmp_path / "notes.sqlite"
    receipt_path = tmp_path / "import-receipts.sqlite"
    vault = tmp_path / "vault"
    vault.mkdir()
    (vault / "keeper.md").write_text("# Keeper\n\nBody", encoding="utf-8")
    (vault / "app.json").write_text('{"livePreview": true}', encoding="utf-8")
    (vault / "empty.md").write_text("   \n", encoding="utf-8")
    database = CharactersRAGDB(notes_path, client_id="library-import-skips")
    folders = LocalNoteFolderRepository(database)
    interop = NotesInteropService(
        base_db_directory=tmp_path,
        api_client_id="library-import-skips",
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
    host = LibraryHarness(app)

    try:
        async with host.run_test(size=LIBRARY_TEST_SIZE) as pilot:
            screen = _active_library_screen(host)
            await _wait_for_library_shell(screen, pilot)
            screen.query_one("#library-row-browse-notes").press()
            # A folder selection renders no destination input, so this opens
            # the chooser directly rather than through _open_import_once.
            await _wait_for_selector(screen, pilot, "#library-notes-add-from-files")
            _resolve_picker_immediately(screen, vault)
            screen.query_one("#library-notes-add-from-files").press()
            await _wait_for_selector(screen, pilot, "#notes-add-import-once")
            screen.query_one("#notes-add-import-once").press()
            await _wait_for_selector(screen, pilot, "#note-import-check")

            screen.query_one("#note-import-check").press()
            await _wait_for_selector(screen, pilot, "#note-import-import")
            screen.query_one("#note-import-import").press()
            await _wait_for_selector(screen, pilot, "#note-import-skipped")

            receipt = screen._library_note_import_controller.snapshot.receipt
            assert (receipt.imported, receipt.skipped) == (1, 2)
            projection = screen._library_note_import_controller.presentation_snapshot
            assert projection.skipped_count == 2
            assert dict(projection.skipped_items) == {
                "vault/app.json": "Not a note file (app configuration).",
                "vault/empty.md": "Empty file — nothing to import.",
            }
            # task-32258: the counted outcome is stated once, on the receipt
            # line; the quiet detail reconciles the two denominators. 3 = one
            # create plus two skips, which pins the shared planned-change unit
            # against the real ledger on the real flow.
            assert projection.receipt_line == "1 note created · 2 files skipped"
            assert projection.receipt_detail == (
                "3 planned changes from 3 reviewed sources."
            )

            # The shipped Back to Notes button, not Escape.
            screen.query_one("#library-notes-import-back").press()
            await _wait_for_selector(screen, pilot, "#library-notes-import-receipt")
            assert (
                screen._library_notes_canvas_kwargs()["import_receipt_available"]
                is True
            )

            screen.query_one("#library-notes-import-receipt").press()
            await _wait_for_selector(screen, pilot, "#note-import-skipped")
    finally:
        interop.close_all_user_connections()
        database.close_connection()



def _vault_tree_digest(root: Path) -> str:
    """Return one digest over every path and byte under `root`."""
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*")):
        digest.update(str(path.relative_to(root)).encode("utf-8"))
        digest.update(b"\x00")
        if path.is_file():
            digest.update(path.read_bytes())
        digest.update(b"\x01")
    return digest.hexdigest()


def _review_text(screen) -> str:
    """Return the rendered review copy of the import canvas."""
    return "\n".join(
        str(static.renderable)
        for static in screen.query("#note-import-body Static")
    )


async def _reach_import_review(screen, pilot, source: Path) -> None:
    await _wait_for_selector(screen, pilot, "#library-notes-add-from-files")
    _resolve_picker_immediately(screen, source)
    screen.query_one("#library-notes-add-from-files").press()
    await _wait_for_selector(screen, pilot, "#notes-add-import-once")
    screen.query_one("#notes-add-import-once").press()
    await _wait_for_selector(screen, pilot, "#note-import-check")
    screen.query_one("#note-import-check").press()
    await _wait_for_selector(screen, pilot, "#note-import-import")


@contextmanager
def _import_ready_host(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Yield a Library harness whose Import once has real local authorities."""
    database = CharactersRAGDB(tmp_path / "notes.sqlite", client_id="library-obsidian")
    folders = LocalNoteFolderRepository(database)
    interop = NotesInteropService(
        base_db_directory=tmp_path,
        api_client_id="library-obsidian",
        global_db_to_use=database,
    )
    monkeypatch.setattr(
        library_note_import_wiring,
        "get_notes_sync_state_db_path",
        lambda: tmp_path / "import-receipts.sqlite",
    )
    app = _build_test_app()
    _seed_conversations(app, _two_conversations(), notes=[])
    app.chachanotes_db = database
    app.notes_scope_service = NotesScopeService(
        local_notes_service=interop,
        server_service=None,
        folder_repository=folders,
    )
    try:
        yield LibraryHarness(app)
    finally:
        interop.close_all_user_connections()
        database.close_connection()


@private_profile_test
async def test_obsidian_review_defaults_on_shows_skips_and_never_touches_the_vault(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
) -> None:
    """A detected vault reviews with the toggle on, and toggling re-checks it."""
    vault = _build_vault(tmp_path / "vault")
    digest_before = _vault_tree_digest(vault)

    with _import_ready_host(tmp_path, monkeypatch) as host:
        async with host.run_test(size=LIBRARY_TEST_SIZE) as pilot:
            screen = _active_library_screen(host)
            await _wait_for_library_shell(screen, pilot)
            screen.query_one("#library-row-browse-notes").press()
            await _reach_import_review(screen, pilot, vault)

            toggle = screen.query_one("#note-import-obsidian-mode", Button)
            assert str(toggle.label) == f"{LIBRARY_GLYPH_SELECTED} Obsidian vault"
            assert "skips .obsidian" in str(
                screen.query_one("#note-import-obsidian-reason", Static).renderable
            )
            review = _review_text(screen)
            assert "Skipped (3)" in review
            assert "Obsidian configuration" in review
            assert "Obsidian trash" in review
            assert "Obsidian template" in review
            assert "Failed (" not in review
            # task-32135 folds the effect into the one-line row and strips
            # its trailing period; title, keywords and link count still read
            # out of the same sentence.
            assert (
                "Library review · keywords project, ux, alias: notes-review, "
                "alias: lib-review · 3 links" in review
            )

            toggle.press()
            await _wait_for_condition(
                pilot,
                lambda: str(
                    screen.query_one("#note-import-obsidian-mode", Button).label
                ).startswith(LIBRARY_GLYPH_UNSELECTED),
                message="Turning Obsidian vault off never re-ran the check.",
            )
            review_off = _review_text(screen)
            # Off means the plain walk: no vault-level skip survives, and the
            # config tree is walked file by file. Those files are still not
            # "Failed" rows -- task-32130 reclassified an app config file as
            # SKIPPED with its own reason whatever the Obsidian toggle says.
            assert "Obsidian configuration" not in review_off
            assert "Obsidian trash" not in review_off
            assert "Obsidian template" not in review_off
            assert "vault/.obsidian/app.json" in review_off
            assert "Not a note file (app configuration)" in review_off

            assert _vault_tree_digest(vault) == digest_before


@private_profile_test
async def test_a_plain_folder_offers_no_obsidian_toggle(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
) -> None:
    """The vault toggle appears only for a folder that really is a vault."""
    folder = tmp_path / "Plain"
    (folder / "Templates").mkdir(parents=True)
    (folder / "Templates" / "Daily.md").write_text(
        "# Daily\n\nBody.\n", encoding="utf-8"
    )

    with _import_ready_host(tmp_path, monkeypatch) as host:
        async with host.run_test(size=LIBRARY_TEST_SIZE) as pilot:
            screen = _active_library_screen(host)
            await _wait_for_library_shell(screen, pilot)
            screen.query_one("#library-row-browse-notes").press()
            await _reach_import_review(screen, pilot, folder)

            assert not screen.query("#note-import-obsidian-mode")
            assert "Daily" in _review_text(screen)


@private_profile_test
async def test_importing_a_vault_writes_notes_and_never_writes_to_the_vault(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
) -> None:
    """Import once copies an Obsidian vault without touching a byte of it."""
    vault = _build_vault(tmp_path / "vault")
    digest_before = _vault_tree_digest(vault)

    with _import_ready_host(tmp_path, monkeypatch) as host:
        async with host.run_test(size=LIBRARY_TEST_SIZE) as pilot:
            screen = _active_library_screen(host)
            await _wait_for_library_shell(screen, pilot)
            screen.query_one("#library-row-browse-notes").press()
            await _reach_import_review(screen, pilot, vault)

            screen.query_one("#note-import-import", Button).press()
            await _wait_for_selector(screen, pilot, "#note-import-receipt")

            receipt = screen._library_note_import_controller.snapshot.receipt
            assert receipt is not None
            assert (receipt.imported, receipt.failed) == (6, 0)
            assert _vault_tree_digest(vault) == digest_before
