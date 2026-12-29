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
import threading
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
    _unsettled,
    _wait,
)
from Tests.UI.test_library_shell import _wait_for_selector
from Tests.private_profile import private_profile_test
from tldw_chatbook.Library.library_note_import_state import NoteImportPhase
from tldw_chatbook.Notes.note_folder_repository import LocalNoteFolderRepository
from tldw_chatbook.Notes.note_import_execution_models import (
    ImportExecutionReceipt,
    ImportSessionState,
)
from tldw_chatbook.UI.Library_Modules import library_note_import_wiring
from tldw_chatbook.UI.Screens import library_screen as library_screen_module

pytestmark = [pytest.mark.asyncio, pytest.mark.bootstrap_profile]


def _seed_import(
    tree, *, parent: str | None = None, count: int = 10, root: bool = False
) -> tuple[str, list[str]]:
    """``count`` notes in md-folder (optionally under ``parent``), in import
    order -- or, with ``root``, filed in no folder (an import into the Notes
    root; the folder id is then ``""``).

    A few ms apart: ``last_modified`` has millisecond resolution, and the
    tree's newest-first order breaks a tie arbitrarily.
    """
    repository = LocalNoteFolderRepository(tree.profile.db)
    folder_id = ""
    if not root:
        folder = repository.create_folder(name="md-folder", parent_id=parent)
        folder_id = folder.folder_id
    note_ids = []
    for index in range(1, count + 1):
        note_id = tree.profile.db.add_note(f"Imported {index:02d}", "body")
        if folder_id:
            repository.attach_manual(folder_id=folder_id, note_id=note_id)
        note_ids.append(note_id)
        time.sleep(0.003)
    return folder_id, note_ids


def _hold_locator(tree, monkeypatch) -> asyncio.Event:
    """Hold the Notes locator's service read until the returned event is set."""
    scope = tree.profile.scope_service
    real_locate = scope.locate_note_tree_placement
    gate = asyncio.Event()

    async def held_locate(**kwargs):
        await gate.wait()
        return await real_locate(**kwargs)

    monkeypatch.setattr(scope, "locate_note_tree_placement", held_locate)
    return gate


async def _reveal_held_behind_the_landing(screen, pilot) -> None:
    """The reveal is waiting on its read; the landing has taken the first row."""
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


def _hold_the_landing_window_open(monkeypatch) -> None:
    """Keep the first-row landing's settle window (2.0 s in production) open.

    A slow machine can take longer than any short window to mount the rows, and
    a window that closes first puts focus on New or the filter, not on the row.
    """
    monkeypatch.setattr(
        library_screen_module, "LIBRARY_LIST_ENTRY_FOCUS_ARMED_SECONDS", 60.0
    )


def _close_the_landing_window(screen) -> None:
    """Close the window with no input, by what its timer runs when it is up."""
    assert screen._library_pending_list_entry_focus, (
        f"the landing was already disarmed: focused={screen.focused!r}"
    )
    screen._expire_library_list_entry_focus()
    assert not screen._library_pending_list_entry_focus


async def _click_settled(host, pilot, selector: str, *, held: str = "") -> None:
    """Click ``selector`` once it is on screen, uncovered and settled.

    Pilot reads the button's cells, then pauses before MouseDown; a repaint
    in that gap drops the click, or presses the button's replacement and
    reports a miss. Entering Notes starts reads that repaint the list when
    they land, so the same button in the same cells on two polls running is
    not enough: no Library worker or Notes repaint may be pending either
    (``_unsettled``). ``held`` names a worker group the test holds open.
    """
    library = host.screen
    placed = None

    def clickable() -> bool:
        nonlocal placed
        found = library.query(selector)
        if not found or _unsettled(host, library, held=held):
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
        lambda: (
            f"{selector} on screen, enabled and settled "
            f"(pending: {_unsettled(host, library, held=held)}): {_painted(host)}"
        ),
    )
    assert await pilot.click(selector), f"the click on {selector} hit nothing"


async def _view_imported(
    host,
    screen,
    pilot,
    note_ids,
    folder_ids,
    *,
    filed=False,
    recovered=False,
    partial=False,
    click=True,
) -> None:
    receipt = ImportExecutionReceipt(
        approval_id=str(uuid4()),
        state=ImportSessionState.NEEDS_ATTENTION
        if partial
        else ImportSessionState.COMPLETED,
        total=len(note_ids) + int(partial),
        completed=len(note_ids) + int(partial),
        imported=0 if filed else len(note_ids),
        updated=len(note_ids) if filed else 0,
        skipped=0,
        failed=int(partial),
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
        count_only_receipt=recovered,
        latest_count_only_receipt=recovered,
    )
    controller.publish()
    screen._notes_state.view = "import"
    library_screen_module._sync_library_canvas(screen, "notes")
    await _wait_for_selector(screen, pilot, "#note-import-view-notes")
    if click:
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
            lambda: (
                {projects, folder_id} <= screen._notes_state.tree_expanded_ids
                and _focused_note(screen) == note_ids[0]
                and _in_view(host, screen)
            ),
            lambda: (
                "the nested destination was not revealed: "
                f"expanded={sorted(screen._notes_state.tree_expanded_ids)} "
                f"focused={screen.focused!r}"
            ),
        )


@pytest.mark.parametrize("receipt_kind", ["filed", "recovered", "partial"])
async def test_generic_receipt_returns_without_revealing_a_note(
    tmp_path, monkeypatch, receipt_kind
) -> None:
    host, tree = _mounted(tmp_path)
    folder_id, note_ids = _seed_import(tree, count=2)
    located = []
    real_locate = tree.profile.scope_service.locate_note_tree_placement

    async def record_location(**kwargs):
        located.append(kwargs)
        return await real_locate(**kwargs)

    monkeypatch.setattr(
        tree.profile.scope_service, "locate_note_tree_placement", record_location
    )
    async with host.run_test(size=(120, 36)) as pilot:
        screen = await _notes_collapsed(host, pilot)
        await _view_imported(
            host,
            screen,
            pilot,
            note_ids,
            (folder_id,),
            filed=receipt_kind == "filed",
            recovered=receipt_kind == "recovered",
            partial=receipt_kind == "partial",
        )
        await _wait(
            pilot,
            lambda: (
                screen._notes_state.view == "list"
                and _focused_note(screen) not in (None, "", *note_ids)
            ),
            "the ordinary Notes-list landing",
        )
        assert located == []
        assert folder_id not in screen._notes_state.tree_expanded_ids


async def test_a_queued_receipt_press_does_not_act_on_a_newer_receipt(tmp_path) -> None:
    host, tree = _mounted(tmp_path)
    folder_id, note_ids = _seed_import(tree, count=2)
    async with host.run_test(size=(120, 36)) as pilot:
        screen = await _notes_collapsed(host, pilot)
        await _view_imported(host, screen, pilot, note_ids, (folder_id,), click=False)
        button = screen.query_one("#note-import-view-notes", Button)
        owner = screen._library_note_import_controller
        button.press()
        # The queued press belongs to the previous presentation revision.
        owner.revisit_receipt()
        await pilot.pause()
        assert screen._notes_state.view == "import"
        assert folder_id not in screen._notes_state.tree_expanded_ids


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


async def test_a_reveal_that_outlasts_the_landing_window_still_focuses_the_note(
    tmp_path, monkeypatch
) -> None:
    """Review I-1: only real input cancels the focus move, never the clock.

    The locator is held at the service seam until the first-row landing's
    settle window has closed with no input at all. RED before the fix: that
    timer cleared the flag the reveal read as "the user moved".
    """
    _hold_the_landing_window_open(monkeypatch)
    host, tree = _mounted(tmp_path)
    folder_id, note_ids = _seed_import(tree)
    gate = _hold_locator(tree, monkeypatch)
    async with host.run_test(size=(120, 36)) as pilot:
        screen = await _notes_collapsed(host, pilot)
        await _view_imported(host, screen, pilot, note_ids, (folder_id,))
        await _reveal_held_behind_the_landing(screen, pilot)
        _close_the_landing_window(screen)
        gate.set()
        await _wait(
            pilot,
            lambda: folder_id in screen._notes_state.tree_expanded_ids
            and _focused_note(screen) == note_ids[0]
            and _in_view(host, screen),
            lambda: (
                "the slow reveal's note was not focused: "
                f"expanded={sorted(screen._notes_state.tree_expanded_ids)} "
                f"focused={screen.focused!r}"
            ),
        )


def _focus_key(widget) -> str:
    """A focused control's identity across repaints (row ids are positional)."""
    return getattr(widget, "note_id", "") or str(getattr(widget, "id", ""))


@pytest.mark.parametrize(
    "window",
    [
        # A click on the filter while the first-row landing is still armed.
        "armed-click",
        # Tab after the landing's settle window closed: only the reveal's own
        # hand-off can tell this input from no input.
        "closed-tab",
    ],
)
async def test_a_user_who_moves_during_the_reveal_keeps_their_focus(
    tmp_path, monkeypatch, window
) -> None:
    """The reveal moves focus only until the user's own input.

    The locator is held at the service seam until the user has clicked or
    pressed a key. Every focus write after that input is recorded: none
    lands on the imported note, focus stays where the input put it, and the
    folder still opens.
    """
    _hold_the_landing_window_open(monkeypatch)
    host, tree = _mounted(tmp_path)
    folder_id, note_ids = _seed_import(tree)
    gate = _hold_locator(tree, monkeypatch)
    async with host.run_test(size=(160, 45)) as pilot:
        screen = await _notes_collapsed(host, pilot)
        await _view_imported(host, screen, pilot, note_ids, (folder_id,))
        await _reveal_held_behind_the_landing(screen, pilot)
        if window == "armed-click":
            assert screen._library_pending_list_entry_focus
            await _click_settled(
                host, pilot, "#library-notes-filter", held="library_notes_locator"
            )
            await _wait(
                pilot,
                lambda: getattr(screen.focused, "id", None) == "library-notes-filter",
                lambda: f"the click to focus the filter: {screen.focused!r}",
            )
        else:
            _close_the_landing_window(screen)
            landed = _focus_key(screen.focused)
            await pilot.press("tab")
            await _wait(
                pilot,
                lambda: screen.focused is not None
                and _focus_key(screen.focused) != landed,
                lambda: f"Tab to move focus: {screen.focused!r}",
            )
        chosen = _focus_key(screen.focused)
        assert chosen != note_ids[0]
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
        onto_note = [
            widget
            for widget in writes
            if getattr(widget, "note_id", "") == note_ids[0]
        ]
        assert onto_note == [], f"the reveal moved focus onto the note: {onto_note!r}"
        assert _focus_key(screen.focused) == chosen, screen.focused


async def test_input_in_the_landing_refresh_withdraws_the_focus_move(
    tmp_path, monkeypatch
) -> None:
    """Review M-1: the hand-off is read when the focus sync recomposes.

    A key pressed between the reveal's focus sync and its recompose is
    simulated by what ``on_key`` runs first for any key -- the first-row
    landing's disarm and the hand-off withdrawal every real-input site
    runs -- right after that sync is queued: a window one refresh wide that
    no key press can be timed into. No focus write reaches the note.
    """
    host, tree = _mounted(tmp_path)
    folder_id, note_ids = _seed_import(tree)
    gate = _hold_locator(tree, monkeypatch)
    async with host.run_test(size=(160, 45)) as pilot:
        screen = await _notes_collapsed(host, pilot)
        real_sync = screen._sync_library_notes_tree_canvas_if_present
        injected: list[str] = []

        def sync_then_input(**kwargs):
            real_sync(**kwargs)
            identity = kwargs.get("notes_focus_identity")
            if kwargs.get("then") is not None and identity is not None:
                injected.append(identity.semantic_role)
                screen._disarm_library_list_entry_focus()
                screen._withdraw_library_notes_pending_focus_handoffs()

        monkeypatch.setattr(
            screen, "_sync_library_notes_tree_canvas_if_present", sync_then_input
        )
        await _view_imported(host, screen, pilot, note_ids, (folder_id,))
        await _reveal_held_behind_the_landing(screen, pilot)
        writes: list = []
        real_set_focus = screen.set_focus

        def recording_set_focus(widget, *args, **kwargs):
            writes.append(widget)
            return real_set_focus(widget, *args, **kwargs)

        monkeypatch.setattr(screen, "set_focus", recording_set_focus)
        gate.set()
        await _wait(
            pilot,
            lambda: bool(injected)
            and not any(
                worker.group == "library_notes_locator" and not worker.is_finished
                for worker in screen.workers
            ),
            lambda: f"the reveal's focus sync (injected: {injected})",
        )
        await pilot.pause(0.5)  # the focus sync's recompose has run
        assert injected[0].startswith("note-placement:"), injected
        onto_note = [
            widget
            for widget in writes
            if getattr(widget, "note_id", "") == note_ids[0]
        ]
        assert onto_note == [], f"the landing ignored the input: {onto_note!r}"
        assert _focused_note(screen) != note_ids[0], screen.focused


@pytest.mark.parametrize(
    ("shape", "count"),
    [
        # Review M-2: the first imported note sorts last of 45 -- page 3 of
        # its folder's 20-row slices (the User Guide's own example created 59).
        ("past-one-page", 45),
        # Review M-2: an import into the Notes root has an empty folder path.
        ("notes-root", 10),
    ],
)
async def test_the_first_imported_note_is_revealed_in_other_destination_shapes(
    tmp_path, shape, count
) -> None:
    """Pins: focus and in view only (a paged slice never mounts every row)."""
    host, tree = _mounted(tmp_path)
    folder_id, note_ids = _seed_import(tree, count=count, root=shape == "notes-root")
    async with host.run_test(size=(120, 36)) as pilot:
        screen = await _notes_collapsed(host, pilot)
        await _view_imported(
            host, screen, pilot, note_ids, (folder_id,) if folder_id else ()
        )
        await _wait(
            pilot,
            lambda: _focused_note(screen) == note_ids[0] and _in_view(host, screen),
            lambda: (
                f"the {shape} destination's first imported note was not revealed: "
                f"expanded={sorted(screen._notes_state.tree_expanded_ids)} "
                f"focused={screen.focused!r}"
            ),
        )
        assert getattr(screen.focused, "folder_id", None) == folder_id
        if folder_id:
            assert folder_id in screen._notes_state.tree_expanded_ids


async def test_a_click_waits_for_the_reads_that_repaint_the_list(
    tmp_path, monkeypatch
) -> None:
    """CI run 52271750512: "the click on #library-notes-add-from-files hit nothing".

    Entering Notes also reads Recently deleted, and the list repaints when that
    read lands. Here one lands at the worst moment: between Pilot's lookup of the
    button and its MouseDown. A click that waits for the read is sent later.
    """
    host, tree = _mounted(tmp_path)
    scope = tree.profile.scope_service
    real_read = scope.list_deleted_notes
    # Not an asyncio.Event: the read runs in a worker thread with its own loop.
    landed = threading.Event()

    async def held_read(**kwargs):
        landed.wait(60.0)
        return await real_read(**kwargs)

    selector = "#library-notes-add-from-files"
    async with host.run_test(size=(160, 45)) as pilot:
        screen = await _notes_collapsed(host, pilot)
        await _wait(pilot, lambda: not _unsettled(host, screen), "the entry reads")
        try:
            monkeypatch.setattr(scope, "list_deleted_notes", held_read)
            screen._refresh_library_notes_trash()
            real_click, real_pause = pilot.click, pilot.pause
            aimed_at: Button | None = None
            polls = 0

            async def pause(*args):
                nonlocal polls
                if aimed_at is not None and not landed.is_set():
                    landed.set()  # the click did not wait for the read
                    await _wait(
                        pilot,
                        lambda: any(
                            button is not aimed_at and button.region.area
                            for button in screen.query(selector)
                        ),
                        "the repaint to replace the button",
                    )
                    return
                polls += 1
                if polls == 10:  # two polls are enough for a click that does not wait
                    landed.set()
                await real_pause(*args)

            async def click(target):
                nonlocal aimed_at
                aimed_at = screen.query_one(target, Button)
                return await real_click(target)

            monkeypatch.setattr(pilot, "pause", pause)
            monkeypatch.setattr(pilot, "click", click)
            await _click_settled(host, pilot, selector)
            await _wait_for_selector(screen, pilot, "#notes-add-import-once")
        finally:
            landed.set()  # a failure above must not leave the reader blocked


@private_profile_test
async def test_a_real_folder_import_then_view_reveals_its_first_imported_note(
    tmp_path, monkeypatch, request: pytest.FixtureRequest
) -> None:
    """AC#3 end to end: md-folder's ten files imported for real, then a click."""
    source = tmp_path / "import-source" / "md-folder"
    source.mkdir(parents=True)
    for index in range(1, 11):
        (source / f"note-{index:02d}.md").write_text(
            f"# Imported {index:02d}\n\nBody {index}.\n", encoding="utf-8"
        )
    monkeypatch.setattr(
        library_note_import_wiring,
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

        # Settlement also schedules a real tree reload and a source-count
        # refresh. A button can be painted before those repaints replace it.
        await _wait(
            pilot,
            lambda: (
                bool(screen._notes_state.tree_branches)
                and all(
                    not branch.loading
                    for branch in screen._notes_state.tree_branches.values()
                )
                and not any(
                    worker.group == "library_source_snapshot" and not worker.is_finished
                    for worker in host.workers
                )
            ),
            "the import's Notes refresh to settle",
        )
        await _click_settled(host, pilot, "#note-import-view-notes")
        await _wait(
            pilot,
            lambda: (
                md_folder.folder_id in screen._notes_state.tree_expanded_ids
                and _focused_note(screen) == first
                and _in_view(host, screen)
            ),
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
