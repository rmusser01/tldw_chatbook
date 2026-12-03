""""View N imported notes" shows what the import made (TASK-34000.30, N-27).

After "Import completed. 10 notes created", the receipt's button showed the
Notes list with "▸ md-folder" collapsed beside the other folders and none of
the ten notes visible. Boots of the real ``LibraryScreen`` with the
production stylesheet over a real ChaChaNotes database (the folder-picker
file's seeded tree, every folder collapsed), a settled import receipt, and
a real click on the receipt's button. "First imported note" is the
receipt's import order, not the tree's sort order: the tree lists a folder's
notes newest first, so the first note imported sorts LAST in its folder --
below the fold at 120x36 and 60x24, where the list is a few rows tall.

The last test is the review's shape end to end: a real Import once of a
folder of ten ``.md`` files into the same database, through the shipped
Add from files -> Import once -> Check -> Import buttons, then a real click
on the receipt's "View 10 imported notes".
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import replace
from uuid import uuid4

import pytest
from textual.widgets import Button

from Tests.UI.test_library_notes_folder_picker_lists_every_folder import (
    _mounted,
    _notes_collapsed,
    _painted,
    _painted_list,
    _wait,
)
from Tests.UI.test_library_shell import _wait_for_selector
from tldw_chatbook.Library.library_note_import_state import NoteImportPhase
from tldw_chatbook.Notes.note_folder_repository import LocalNoteFolderRepository
from tldw_chatbook.Notes.note_import_execution_models import (
    ImportExecutionReceipt,
    ImportSessionState,
)
from tldw_chatbook.UI.Screens import library_screen as library_screen_module

pytestmark = [pytest.mark.asyncio, pytest.mark.bootstrap_profile]


def _seed_import(tree, *, parent: str | None = None) -> tuple[str, list[str]]:
    """Ten notes in md-folder (optionally under ``parent``), in import order.

    A few ms apart: ``last_modified`` has millisecond resolution, and the
    tree's newest-first order breaks a tie arbitrarily.
    """
    repository = LocalNoteFolderRepository(tree.profile.db)
    folder = repository.create_folder(name="md-folder", parent_id=parent)
    note_ids = []
    for index in range(1, 11):
        note_id = tree.profile.db.add_note(f"Imported {index:02d}", "body")
        repository.attach_manual(folder_id=folder.folder_id, note_id=note_id)
        note_ids.append(note_id)
        time.sleep(0.003)
    return folder.folder_id, note_ids


async def _click_settled(host, pilot, selector: str) -> None:
    """Click ``selector`` once it is on screen, uncovered and settled.

    Pilot reads the button's cells, then pauses before MouseDown; a repaint
    in that gap drops the click. Ready on two polls running (the same
    button in the same cells) before the real click is sent.
    """
    library = host.screen
    placed = None

    def clickable() -> bool:
        nonlocal placed
        found = library.query(selector)
        if not found:
            placed = None
            return False
        button = found.first()
        ready = (
            not button.disabled
            and button.region.area > 0
            and button.region.offset in library.size.region
            and library.get_widget_at(*button.region.offset)[0] is button
        )
        before, placed = placed, ((button, button.region) if ready else None)
        return ready and placed == before

    await _wait(
        pilot,
        clickable,
        lambda: f"{selector} on screen, enabled and settled: {_painted(host)}",
    )
    assert await pilot.click(selector), f"the click on {selector} hit nothing"


async def _view_imported(host, screen, pilot, note_ids, folder_ids) -> None:
    receipt = ImportExecutionReceipt(
        approval_id=str(uuid4()),
        state=ImportSessionState.COMPLETED,
        total=len(note_ids),
        completed=len(note_ids),
        imported=len(note_ids),
        updated=0,
        skipped=0,
        failed=0,
        retryable=0,
        _note_ids=tuple(note_ids),
        _folder_ids=tuple(folder_ids),
    )
    controller = screen._library_note_import_controller
    controller._state = replace(
        controller.snapshot,
        phase=NoteImportPhase.RECEIPT,
        receipt=receipt,
        latest_receipt=receipt,
    )
    controller.publish()
    screen._notes_state.view = "import"
    library_screen_module._sync_library_canvas(screen, "notes")
    await _wait_for_selector(screen, pilot, "#note-import-view-notes")
    await _click_settled(host, pilot, "#note-import-view-notes")


def _focused_note(screen) -> str | None:
    return getattr(screen.focused, "note_id", None)


def _in_view(host, screen) -> bool:
    focused = screen.focused
    lists = list(screen.query("#library-notes-list"))
    return bool(
        focused is not None
        and lists
        and focused in host.screen._compositor.visible_widgets
        and lists[0].region.contains_region(focused.region)
    )


def _folder_note_ids(screen, folder_id: str) -> list[str]:
    """The note rows mounted under ``folder_id``, in tree order."""
    return [
        row.note_id
        for row in screen.query(".library-notes-tree-note-row")
        if getattr(row, "folder_id", "") == folder_id
    ]


#: AC#12's three sizes. At 120x36 and 60x24 the list is a few rows tall,
#: so the target starts below the fold.
SIZES = [(160, 45), (120, 36), (60, 24)]


@pytest.mark.parametrize("size", SIZES, ids=[f"{w}x{h}" for w, h in SIZES])
async def test_view_imported_notes_opens_the_destination_on_its_first_imported_note(
    tmp_path, size
) -> None:
    """AC#3. RED on dev: md-folder stays collapsed, focus on the first row."""
    host, tree = _mounted(tmp_path)
    folder_id, note_ids = _seed_import(tree)
    async with host.run_test(size=size) as pilot:
        screen = await _notes_collapsed(host, pilot)
        await _view_imported(host, screen, pilot, note_ids, (folder_id,))
        await _wait(
            pilot,
            lambda: folder_id in screen._notes_state.tree_expanded_ids
            and _focused_note(screen) == note_ids[0]
            and _in_view(host, screen),
            lambda: (
                "the first imported note was not revealed: "
                f"expanded={sorted(screen._notes_state.tree_expanded_ids)} "
                f"focused={screen.focused!r}"
            ),
        )
        # The target is the receipt's first, not the tree's: it sorts last.
        assert _folder_note_ids(screen, folder_id) == list(reversed(note_ids))
        assert "Imported 01" in _painted_list(host, screen)
        assert screen._notes_state.navigation_status == ""
        if size != (160, 45):
            # Below the fold before the arrival scrolled it into view.
            assert screen.query_one("#library-notes-list").scroll_y > 0


async def test_a_nested_destination_opens_every_ancestor(tmp_path) -> None:
    """Review Focus 3: md-folder two levels deep -- both ancestors open."""
    host, tree = _mounted(tmp_path)
    projects = tree.ids["/Projects"]
    folder_id, note_ids = _seed_import(tree, parent=projects)
    async with host.run_test(size=(160, 45)) as pilot:
        screen = await _notes_collapsed(host, pilot)
        await _view_imported(host, screen, pilot, note_ids, (folder_id,))
        await _wait(
            pilot,
            lambda: {projects, folder_id} <= screen._notes_state.tree_expanded_ids
            and _focused_note(screen) == note_ids[0]
            and _in_view(host, screen),
            lambda: (
                "the nested destination was not revealed: "
                f"expanded={sorted(screen._notes_state.tree_expanded_ids)} "
                f"focused={screen.focused!r}"
            ),
        )


async def test_a_first_note_that_no_longer_exists_lands_on_the_notes_page(
    tmp_path,
) -> None:
    """Review Focus 3 (guard): a missing note falls back to today's landing."""
    host, tree = _mounted(tmp_path)
    folder_id, note_ids = _seed_import(tree)
    async with host.run_test(size=(160, 45)) as pilot:
        screen = await _notes_collapsed(host, pilot)
        await _view_imported(
            host, screen, pilot, [str(uuid4()), *note_ids], (folder_id,)
        )

        def first_note_row():
            rows = list(screen.query(".library-notes-tree-note-row"))
            return rows[0] if rows else None

        await _wait(
            pilot,
            lambda: screen.focused is not None
            and screen.focused is first_note_row()
            and screen._notes_state.navigation_status == "",
            lambda: (
                f"no fallback landing: focused={screen.focused!r} "
                f"status={screen._notes_state.navigation_status!r}"
            ),
        )
        assert folder_id not in screen._notes_state.tree_expanded_ids


async def test_a_user_who_moves_during_the_reveal_keeps_their_focus(
    tmp_path, monkeypatch
) -> None:
    """The reveal moves focus only while the arrival's landing is armed.

    The locator is held at the service seam until the user has clicked the
    filter. Every focus write after that click is recorded: none lands on a
    note row, and the folder still opens.
    """
    host, tree = _mounted(tmp_path)
    folder_id, note_ids = _seed_import(tree)
    scope = tree.profile.scope_service
    real_locate = scope.locate_note_tree_placement
    gate = asyncio.Event()

    async def held_locate(**kwargs):
        await gate.wait()
        return await real_locate(**kwargs)

    monkeypatch.setattr(scope, "locate_note_tree_placement", held_locate)
    async with host.run_test(size=(160, 45)) as pilot:
        screen = await _notes_collapsed(host, pilot)
        await _view_imported(host, screen, pilot, note_ids, (folder_id,))
        await _wait(
            pilot,
            lambda: screen._notes_state.navigation_status == "Locating note…"
            and _focused_note(screen) not in (None, ""),
            lambda: (
                "the held reveal behind the landed first row: "
                f"status={screen._notes_state.navigation_status!r} "
                f"focused={screen.focused!r}"
            ),
        )
        await _click_settled(host, pilot, "#library-notes-filter")
        await _wait(
            pilot,
            lambda: getattr(screen.focused, "id", None) == "library-notes-filter",
            lambda: f"the click to focus the filter: {screen.focused!r}",
        )
        writes: list = []
        real_set_focus = screen.set_focus

        def recording_set_focus(widget, *args, **kwargs):
            writes.append(widget)
            return real_set_focus(widget, *args, **kwargs)

        monkeypatch.setattr(screen, "set_focus", recording_set_focus)
        gate.set()
        await _wait(
            pilot,
            lambda: folder_id in screen._notes_state.tree_expanded_ids
            and screen._notes_state.navigation_status == ""
            and not any(
                worker.group == "library_notes_locator" and not worker.is_finished
                for worker in screen.workers
            ),
            "the released reveal to finish",
        )
        await pilot.pause(0.5)  # any repaint the reveal queued has run
        rows = [
            widget
            for widget in writes
            if widget is not None and widget.has_class("library-notes-tree-note-row")
        ]
        assert rows == [], f"the reveal moved focus onto a note row: {rows!r}"
        assert getattr(screen.focused, "id", None) == "library-notes-filter"


async def test_a_real_folder_import_then_view_reveals_its_first_imported_note(
    tmp_path, monkeypatch
) -> None:
    """AC#3 end to end: md-folder's ten files imported for real, then a click."""
    source = tmp_path / "import-source" / "md-folder"
    source.mkdir(parents=True)
    for index in range(1, 11):
        (source / f"note-{index:02d}.md").write_text(
            f"# Imported {index:02d}\n\nBody {index}.\n", encoding="utf-8"
        )
    monkeypatch.setattr(
        library_screen_module,
        "get_notes_sync_state_db_path",
        lambda: tmp_path / "import-receipts.sqlite",
    )
    host, tree = _mounted(tmp_path)
    async with host.run_test(size=(160, 45)) as pilot:
        screen = await _notes_collapsed(host, pilot)

        # The directory picker is a seam this task does not change: answer
        # it with the folder, as a user choosing md-folder would.
        def push_screen(dialog, callback=None, *args, **kwargs):
            if callback is not None:
                screen.run_worker(callback(source))

        monkeypatch.setattr(screen.app, "push_screen", push_screen)
        await _click_settled(host, pilot, "#library-notes-add-from-files")
        await _click_settled(host, pilot, "#notes-add-import-once")
        await _click_settled(host, pilot, "#note-import-check")
        await _click_settled(host, pilot, "#note-import-import")
        await _wait_for_selector(screen, pilot, "#note-import-receipt")
        receipt = screen._library_note_import_controller.snapshot.receipt
        assert receipt is not None
        assert (receipt.imported, receipt.failed) == (10, 0), receipt
        md_folder = LocalNoteFolderRepository(tree.profile.db).get_folder_by_path(
            ("md-folder",)
        )
        assert md_folder is not None
        # The receipt's import order (private on dev; the handler reads it
        # through ``first_note_id``, asserted after the arrival).
        first = receipt._note_ids[0]
        assert tree.profile.db.get_note_by_id(first)["title"] == "Imported 01"
        view = screen.query_one("#note-import-view-notes", Button)
        assert str(view.label) == "View 10 imported notes"

        await _click_settled(host, pilot, "#note-import-view-notes")
        await _wait(
            pilot,
            lambda: md_folder.folder_id in screen._notes_state.tree_expanded_ids
            and _focused_note(screen) == first
            and _in_view(host, screen),
            lambda: (
                "the imported folder's first note was not revealed: "
                f"expanded={sorted(screen._notes_state.tree_expanded_ids)} "
                f"focused={screen.focused!r}"
            ),
        )
        assert receipt.first_note_id == first
        painted = _painted_list(host, screen)
        assert "▾ md-folder" in painted, painted
        assert "Imported 01" in painted, painted
        assert screen._notes_state.navigation_status == ""
