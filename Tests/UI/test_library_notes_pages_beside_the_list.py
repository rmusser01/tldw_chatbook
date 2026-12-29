"""TASK-56843: the keyboard between a full-pane Notes page and the list beside it.

Add from files, Import once and Manage sync folders fill the Work pane, and the
Notes list closes to its grip. F6 led out of these pages but never back in. A
list the reader opened there closed again at the next repaint, and when that
came from the end of an Apply or an activation, nothing had focus any more.

These walks press real keys on the real Library screen with its production CSS.
"""

from __future__ import annotations

import asyncio
import contextlib
from dataclasses import replace
from typing import get_args

import pytest
from textual import events
from textual.app import ComposeResult
from textual.containers import Vertical
from textual.widget import Widget
from textual.widgets import Button

from Tests.Library.test_library_note_import_state import _plan
from Tests.UI.app_factory import _build_test_app
from Tests.UI.consolidated_css import ConsolidatedCSSApp
from Tests.UI.pump_probe import key
from Tests.UI.removal_window import until
from Tests.UI.test_library_notes_files_sync_journey import (
    _isolate_actor_pack_recovery,  # noqa: F401 - autouse fixture, re-exported
)
from Tests.UI.test_library_shell import (
    LIBRARY_TEST_SIZE,
    LibraryGlobalKeyProductionCSSHarness,
    _active_library_screen,
    _seed_conversations,
    _two_notes,
    _wait_for_condition,
    _wait_for_library_shell,
    _wait_for_notes_entry_focus_landing,
    _wait_for_selector,
)
from tldw_chatbook.app import TldwCli
from tldw_chatbook.Library.library_note_import_state import (
    LibraryNoteImportSnapshot,
    NoteImportPhase,
)
from tldw_chatbook.Library.library_notes_lasting_sync_state import (
    LastingSyncHistory,
    LastingSyncPhase,
    initial_lasting_sync_snapshot,
)
from tldw_chatbook.Notes.notes_sync_conflicts import ConflictApplyResult
from tldw_chatbook.Notes.notes_sync_models import (
    NotesSyncAction,
    NotesSyncActionKind,
    NotesSyncControlResult,
)
from tldw_chatbook.Notes.notes_sync_reconciler import ReconciliationPlan
from tldw_chatbook.Notes.notes_sync_runtime import (
    NotesSyncRootRuntimeSnapshot,
    NotesSyncRuntimeSnapshot,
)
from tldw_chatbook.UI.Library_Modules.screen_constants import (
    LIBRARY_NOTES_FULL_CANVAS_VIEWS,
)
from tldw_chatbook.UI.Screens import library_screen as library_screen_module
from tldw_chatbook.Widgets.Library.library_note_import_canvas import (
    LibraryNoteImportCanvas,
)
from tldw_chatbook.Widgets.Library.library_note_work_pane import (
    LibraryNoteWorkPane,
)
from tldw_chatbook.Widgets.Library.library_notes_add_from_files_canvas import (
    LibraryNotesAddFromFilesCanvas,
)
from tldw_chatbook.Widgets.Library.library_notes_canvas import LibraryNotesCanvas
from tldw_chatbook.Widgets.workbench_focus import (
    focus_relative_workbench_pane,
    widget_has_visible_region,
)

pytestmark = [pytest.mark.asyncio, pytest.mark.bootstrap_profile]

RAIL = "library-search-input"
RAIL_GRIP = "library-browse-library-grip"
GRIP = "library-browse-items-grip"
FILTER = "library-notes-filter"

#: Room for the list beside the page, and a terminal where the list covers it.
SIZES = ((235, 52), (80, 24))

ADD, ROOTS = "#library-notes-add-from-files", "#library-notes-manage-sync-folders"
#: How each page opens from the list, and where F6 lands on it.
PAGES = {
    "lasting_add": ((ADD,), "notes-add-import-once"),
    "import": ((ADD, "#notes-add-import-once"), "note-import-add-source"),
    "lasting_roots": ((ROOTS,), "notes-sync-roots-back"),
}


#: The note that a sync brings in.
SYNCED = "note-synced"


class _Runtime:
    """An active sync runtime whose check, Apply and activation end when told to."""

    def __init__(self, notes) -> None:
        self.notes = notes
        self.started = asyncio.Event()
        self.finish = asyncio.Event()

    def snapshot(self) -> NotesSyncRuntimeSnapshot:
        return NotesSyncRuntimeSnapshot(
            "active",
            "sync_now",
            (
                NotesSyncRootRuntimeSnapshot(
                    "root-1", "changes_available", "review_changes"
                ),
            ),
        )

    async def check_root(self, root_id: str) -> ReconciliationPlan:
        action = NotesSyncAction("action", NotesSyncActionKind.UPDATE_NOTE, "binding")
        return ReconciliationPlan(
            root_id=root_id,
            observation_token="f" * 64,
            safe_actions=(action,),
            attention=(),
            skips=(),
            managed_placement_effects=(),
            deletion_groups=(),
        )

    async def request_sync_now(self, root_id: str) -> ReconciliationPlan:
        await self._run()
        return await self.check_root(root_id)

    async def review_setup(self, _setup: object) -> ReconciliationPlan:
        return await self.check_root("provisional-root")

    async def _run(self) -> None:
        self.started.set()
        await self.finish.wait()
        self.bring_a_note_in()

    def bring_a_note_in(self) -> None:
        """A sync that changes nothing repaints nothing."""
        first, *_ = self.notes.notes
        self.notes.notes += (first | {"id": SYNCED, "title": "From the folder"},)

    async def apply_reviewed(self, *_review: object) -> ConflictApplyResult:
        await self._run()
        return ConflictApplyResult(
            results=(),
            safe_completed=1,
            conflicts_resolved=0,
            unresolved_conflicts=0,
            attention_remains=True,
            needs_recovery=True,
            partial=True,
            fresh_plan=None,
        )

    async def activate_root(self, _root_id, _token) -> NotesSyncControlResult:
        await self._run()
        return NotesSyncControlResult(True, "up_to_date", "sync_now", 1)

    async def abandon_setup(self, _root_id: str) -> None:
        return None


@pytest.fixture(autouse=True)
def _rows_may_come_late(monkeypatch) -> None:
    """The list moves focus to its first row for 2 s only; a busy machine needs longer."""
    monkeypatch.setattr(
        library_screen_module, "LIBRARY_LIST_ENTRY_FOCUS_ARMED_SECONDS", 60.0
    )


@pytest.fixture
def list_comes_last(monkeypatch) -> None:
    """The list is rebuilt after the page beside it, as a long one is."""
    mount_all = LibraryNotesCanvas.mount_all

    async def mount_late(canvas, widgets) -> None:
        late = 0.15 if canvas.id == "library-notes-canvas" else 0.05
        await asyncio.sleep(late)
        await mount_all(canvas, widgets)
        await asyncio.sleep(late)

    monkeypatch.setattr(LibraryNotesCanvas, "mount_all", mount_late)


@contextlib.asynccontextmanager
async def _in_notes(size: tuple[int, int] = LIBRARY_TEST_SIZE, more: int = 0):
    """Library ▸ Notes, two notes and ``more``, focus settled on the first one."""
    app = _build_test_app()
    notes = _two_notes()
    notes += [notes[0] | {"id": f"m-{i}", "title": f"Note {i}"} for i in range(more)]
    _seed_conversations(app, [], notes=notes)
    app.notes_sync_runtime_owner = _Runtime(app.notes_scope_service)
    host = LibraryGlobalKeyProductionCSSHarness(app)
    async with host.run_test(size=size) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        screen.query_one("#library-row-browse-notes", Button).press()
        await _wait_for_notes_entry_focus_landing(screen, pilot)
        yield host, pilot, screen


def _focus(screen) -> str | None:
    return getattr(screen.focused, "id", None)


async def _press(pilot, screen, name: str) -> str | None:
    """Press a key and say which control has focus then."""
    await pilot.press(name)
    await pilot.pause()
    return _focus(screen)


async def _go_to(pilot, screen, widget: Widget) -> None:
    """Focus a control and wait until it has scrolled into view."""
    screen.set_focus(widget)
    await _wait_for_condition(
        pilot,
        lambda: widget_has_visible_region(widget),
        message=f"{widget!r} did not scroll into view",
    )
    await pilot.wait_for_scheduled_animations()


async def _use(pilot, screen, selector: str) -> None:
    """Press Enter on a button, once it is there and enabled."""
    button = await _wait_for_selector(screen, pilot, selector)
    await _wait_for_condition(
        pilot, lambda: not button.disabled, message=f"{selector} stayed disabled"
    )
    await _go_to(pilot, screen, button)
    await pilot.press("enter")


async def _open(pilot, screen, view: str) -> None:
    """Open one of the pages from the list."""
    steps, first = PAGES[view]
    for step in steps:
        await _use(pilot, screen, step)
    if view == "import":  # its file picker opens over the page
        await _wait_for_condition(
            pilot, lambda: not screen.is_active, message="no picker opened"
        )
        await pilot.press("escape")
    await _wait_for_selector(screen, pilot, f"#{first}")
    assert screen._notes_state.view == view


def _list_is_open(screen) -> bool:
    return screen.query_one("#library-notes-canvas").region.width > 0


def _rail_is_open(screen) -> bool:
    return screen.query_one("#library-rail").region.width > 0


async def _toggle(pilot, screen, grip_id: str, *, opens: bool) -> None:
    """Press Enter on the grip of the list, or on that of the Library rail."""
    is_open = _list_is_open if grip_id == GRIP else _rail_is_open
    grip = screen.query_one(f"#{grip_id}")
    # A button ignores the keyboard for the 0.2 s that it paints a press.
    await _wait_for_condition(
        pilot, lambda: not grip.has_class("-active"), message="the grip stayed pressed"
    )
    screen.set_focus(grip)
    await pilot.pause()
    await pilot.press("enter")
    await _wait_for_condition(
        pilot,
        lambda: is_open(screen) is opens,
        message=f"{grip_id} did not {'open' if opens else 'close'} its pane",
    )


async def _toggle_list(pilot, screen, *, opens: bool) -> None:
    await _toggle(pilot, screen, GRIP, opens=opens)


@pytest.mark.parametrize(
    "size, rail",
    [(LIBRARY_TEST_SIZE, RAIL), (SIZES[1], RAIL_GRIP)],
    ids=["wide", "narrow"],
)
@pytest.mark.parametrize("view", sorted(LIBRARY_NOTES_FULL_CANVAS_VIEWS))
async def test_f6_leads_into_each_full_pane_page_and_out_again(
    view, size, rail
) -> None:
    """A new page fails here until ``PAGES`` says where F6 lands on it.

    A grip stands in for a closed pane, and for a page that the list covers.
    """
    page = PAGES[view][1]
    async with _in_notes(size) as (_host, pilot, screen):
        await _open(pilot, screen, view)
        screen.set_focus(screen.query_one(f"#{page}"))
        await pilot.pause()
        there = [await _press(pilot, screen, "f6") for _ in range(4)]
        assert there == [rail, GRIP, page, rail]
        back = [await _press(pilot, screen, "shift+f6") for _ in range(4)]
        assert back == [page, GRIP, rail, page]

        await _toggle_list(pilot, screen, opens=True)
        assert _focus(screen) == FILTER
        covered = size == SIZES[1]
        beside = [await _press(pilot, screen, "f6") for _ in range(4)]
        page_or_grip = GRIP if covered else page
        assert beside == [page_or_grip, rail, FILTER, page_or_grip]
        if covered:
            await _toggle_list(pilot, screen, opens=False)
            assert _focus(screen) == page


async def test_tab_stays_in_manage_sync_folders() -> None:
    """TASK-32585: two keys to the first folder, not 34 through the Library rail."""
    back = "notes-sync-roots-back"
    async with _in_notes() as (_host, pilot, screen):
        await _open(pilot, screen, "lasting_roots")
        await _wait_for_condition(
            pilot, lambda: _focus(screen) == back, message="no control took focus"
        )
        assert [await _press(pilot, screen, "tab") for _ in range(6)] == [
            "notes-sync-roots-body",
            "notes-sync-root-review-0",
            "notes-sync-root-check-0",
            "notes-sync-root-pause-0",
            "notes-sync-receipts-retry",
            back,
        ]


async def _review(pilot, screen, confirm: str, folder) -> None:
    """Open a review: of a folder's changes to apply, or of one to activate."""
    if confirm == "apply":
        await _open(pilot, screen, "lasting_roots")
        await _use(pilot, screen, "#notes-sync-root-review-0")
    else:
        await _open(pilot, screen, "lasting_add")
        await _use(pilot, screen, "#notes-add-keep-synced")
        await _wait_for_selector(screen, pilot, "#notes-sync-check")
        controller = screen._library_notes_sync_controller
        controller.set_setup("display_name", "Field notes")
        controller.set_setup("folder", str(folder))
        await _use(pilot, screen, "#notes-sync-check")
    await _wait_for_selector(screen, pilot, f"#notes-sync-{confirm}")


@contextlib.asynccontextmanager
async def _while_it_runs(host, screen, confirm: str):
    """Start the Apply, the activation or the check; it ends with the block.

    The screen awaits it and answers no press until then, so input goes in as a
    terminal sends it (``key``, ``_click``): ``pilot`` would wait for the screen.
    """
    runtime = screen.app_instance.notes_sync_runtime_owner
    button = screen.query_one(f"#notes-sync-{confirm}")
    screen.set_focus(button)
    key(host, "enter")
    try:
        await until(runtime.started.is_set, "the run did not start", 15)
        await until(lambda: not _repainting(screen), "the page never came to rest")
        yield
    finally:
        runtime.finish.set()


def _repainting(screen) -> bool:
    return any(
        pane._recompose_required or pane.recompose_in_flight
        for pane in screen.query("#library-notes-canvas, #library-note-work-pane")
    )


def _listed(screen) -> set[str]:
    """The notes in the list, also while it is closed."""
    return {row.note_id for row in screen.query(".library-notes-row")}


def _click(host, widget: Widget, *kinds: type[events.MouseEvent]) -> None:
    """Click on a widget, or send it other mouse events."""
    x, y = widget.region.x + 1, widget.region.y + 1
    for kind in kinds or (events.MouseDown, events.MouseUp):
        event = kind(None, x, y, 0, 0, 1, False, False, False, screen_x=x, screen_y=y)
        event.set_sender(host)
        host._driver.send_message(event)


async def _scroll_the_list(host, pilot, screen) -> float:
    """Turn the wheel over the list, and say how far down it is then."""
    listing = screen.query_one("#library-notes-list")
    _click(host, listing, *[events.MouseScrollDown] * 3)
    await _wait_for_condition(
        pilot, lambda: listing.scroll_offset.y > 3, message="it did not scroll"
    )
    await pilot.wait_for_scheduled_animations()
    return listing.scroll_offset.y


async def _wait_for_notes(pilot, screen, there: bool) -> None:
    """Wait until Library ▸ Notes is in view, or until something else is."""
    await _wait_for_condition(
        pilot,
        lambda: any(s.display for s in screen.query(".library-notes-route")) is there,
        message=f"Library ▸ Notes is {'not' if there else 'still'} in view",
    )


async def _settled(pilot, screen, listed: set[str]) -> None:
    """Wait for the repaints that follow a sync, and for what they do with focus."""

    def at_rest() -> bool:
        return (
            _listed(screen) == listed
            and not _repainting(screen)
            # The Library's own refresh takes the focus away until it ends.
            and screen._library_entry_focus_capture is None
        )

    for _ in range(20):
        await _wait_for_condition(
            pilot,
            at_rest,
            message=lambda: f"no rest; the list shows {_listed(screen)}",
        )
        await pilot.pause(0.3)
        if at_rest():
            return
    raise AssertionError("the Library kept repainting")


async def _assert_reading_the_list(pilot, screen, *, or_on: str = "") -> None:
    """The list is open, and what has the focus is in it (or named) and in view."""
    assert _list_is_open(screen), "the list closed under the reader"
    assert screen.focused is not None, "nothing has focus"
    if _focus(screen) != or_on:
        assert screen.query_one("#library-notes-canvas") in screen.focused.ancestors
    await _wait_for_condition(  # Textual may scroll there with an animation
        pilot,
        lambda: widget_has_visible_region(screen.focused),
        timeout=5,
        message="the control with the focus stays out of view",
    )


@pytest.mark.parametrize("size", SIZES, ids=["wide", "narrow"])
@pytest.mark.parametrize("confirm", ["apply", "activate"])
async def test_a_list_opened_while_a_sync_runs_stays_open_with_the_focus_in_it(
    confirm, size, tmp_path
) -> None:
    """The click on the grip is answered when the run ends; then all repaints.

    Answered while the list is being rebuilt, it finds nothing there to focus: the
    focus stays on the grip, which is on screen too.
    """
    async with _in_notes(size) as (host, pilot, screen):
        await _review(pilot, screen, confirm, tmp_path)
        after = _listed(screen) | {SYNCED}
        async with _while_it_runs(host, screen, confirm):
            _click(host, screen.query_one(f"#{GRIP}"))
            await until(lambda: _focus(screen) == GRIP, "the click missed the grip")
        await _settled(pilot, screen, after)
        await _assert_reading_the_list(pilot, screen, or_on=GRIP)


@pytest.mark.parametrize("size", SIZES, ids=["wide", "narrow"])
async def test_the_end_of_a_sync_leaves_the_focus_on_the_grip_that_f6_reached(
    size, tmp_path
) -> None:
    """Enter must still open the list, not press what the repaint put there."""
    async with _in_notes(size) as (host, pilot, screen):
        await _review(pilot, screen, "apply", tmp_path)
        after = _listed(screen) | {SYNCED}
        async with _while_it_runs(host, screen, "apply"):
            key(host, "shift+f6")
            await until(lambda: _focus(screen) == GRIP, "Shift+F6 missed the grip")
        await _settled(pilot, screen, after)
        assert _focus(screen) == GRIP
        await _press(pilot, screen, "enter")
        await _assert_reading_the_list(pilot, screen)


async def test_the_filter_beside_a_page_keeps_the_focus_when_a_sync_ends(
    tmp_path,
) -> None:
    """The list was open already: the reader waits for the run in its filter."""
    async with _in_notes(SIZES[0]) as (host, pilot, screen):
        await _review(pilot, screen, "apply", tmp_path)
        await _toggle_list(pilot, screen, opens=True)
        after = _listed(screen) | {SYNCED}
        async with _while_it_runs(host, screen, "apply"):
            assert _list_is_open(screen), "the list closed when the run began"
            _click(host, screen.query_one(f"#{FILTER}"))
            await until(lambda: _focus(screen) == FILTER, "the click missed the filter")
        await _settled(pilot, screen, after)
        await _assert_reading_the_list(pilot, screen)
        assert _focus(screen) == FILTER


@pytest.mark.parametrize("size", SIZES, ids=["wide", "narrow"])
async def test_a_note_removed_under_the_reader_leaves_the_focus_in_the_list(
    size,
) -> None:
    """Not on a button of the page, which the list even covers when narrow."""
    async with _in_notes(size) as (_host, pilot, screen):
        await _open(pilot, screen, "lasting_roots")
        await _toggle_list(pilot, screen, opens=True)
        screen.set_focus(screen.query(".library-notes-row").first())
        await pilot.pause()
        gone = screen.focused.note_id
        after = _listed(screen) - {gone}
        notes = screen.app_instance.notes_scope_service
        notes.notes = tuple(note for note in notes.notes if note["id"] != gone)
        screen._notes_controller._refresh_after_library_note_import()
        await _settled(pilot, screen, after)
        await _assert_reading_the_list(pilot, screen)


@pytest.mark.parametrize("view", sorted(LIBRARY_NOTES_FULL_CANVAS_VIEWS))
@pytest.mark.usefixtures("list_comes_last")
async def test_a_row_far_down_the_list_beside_a_page_keeps_the_focus(view) -> None:
    """Whether the page publishes its next step, twice in a row, or a note comes in."""
    async with _in_notes((235, 40), more=17) as (_host, pilot, screen):
        await _open(pilot, screen, view)
        await _toggle_list(pilot, screen, opens=True)
        row = screen.query(".library-notes-row").last()
        assert not widget_has_visible_region(row), "the list needs no scrolling"
        await _go_to(pilot, screen, row)
        await _assert_reading_the_list(pilot, screen)

        listed = _listed(screen)
        canvas = screen.query_one("#library-notes-canvas")
        ran = asyncio.Event()
        library_screen_module._sync_library_canvas(screen, "notes")
        await until(lambda: canvas.focus_before_prune, "the row was not replaced")
        library_screen_module._sync_library_canvas(screen, "notes", then=ran.set)
        await _settled(pilot, screen, listed)
        assert ran.is_set(), "what the second one does next waits for another page"
        await _assert_reading_the_list(pilot, screen)
        assert screen.focused.note_id == row.note_id

        screen.app_instance.notes_sync_runtime_owner.bring_a_note_in()
        screen._notes_controller._refresh_after_library_note_import()
        await _settled(pilot, screen, listed | {SYNCED})
        await _assert_reading_the_list(pilot, screen)
        assert screen.focused.note_id == row.note_id


@pytest.mark.parametrize("view", sorted(LIBRARY_NOTES_FULL_CANVAS_VIEWS))
async def test_the_list_open_beside_a_page_takes_no_focus_from_it(view) -> None:
    """The reader is on the page when a note comes in."""
    async with _in_notes(SIZES[0]) as (_host, pilot, screen):
        await _open(pilot, screen, view)
        await _toggle_list(pilot, screen, opens=True)
        after = _listed(screen) | {SYNCED}
        assert await _press(pilot, screen, "f6") == PAGES[view][1]
        screen.app_instance.notes_sync_runtime_owner.bring_a_note_in()
        screen._notes_controller._refresh_after_library_note_import()
        await _settled(pilot, screen, after)
        assert _list_is_open(screen), "the list closed under the reader"
        assert _focus(screen) == PAGES[view][1]


@pytest.mark.parametrize("place", ["filter", "row", "page"])
@pytest.mark.usefixtures("list_comes_last")
async def test_the_list_beside_a_page_stays_where_the_reader_scrolled_it(place) -> None:
    """Also when the row with the focus is out of view, and when repaints overlap."""
    async with _in_notes((235, 40), more=17) as (host, pilot, screen):
        await _open(pilot, screen, "lasting_roots")
        await _toggle_list(pilot, screen, opens=True)
        focused = {
            "filter": f"#{FILTER}",
            "row": ".library-notes-row",
            "page": f"#{PAGES['lasting_roots'][1]}",
        }[place]
        await _go_to(pilot, screen, screen.query(focused).first())
        scrolled = await _scroll_the_list(host, pilot, screen)
        name, listed = _focus(screen), _listed(screen)

        def has_layout() -> list[bool]:
            return [bool(each.size) for each in screen.query("#library-notes-list")]

        for second_repaint in (
            # When the first is asked for,
            lambda: has_layout() == [True],
            # when it has removed the list and the page,
            lambda: not has_layout() and not screen.query("#notes-sync-roots-body"),
            # when the new list is there, and when that waits for its layout.
            lambda: _repainting(screen) and has_layout() == [False],
            lambda: not _repainting(screen) and has_layout() == [False],
        ):
            with host.batch_update():  # no layout before the block ends
                library_screen_module._sync_library_canvas(screen, "notes")
                await until(second_repaint, "the moment never came")
                library_screen_module._sync_library_canvas(screen, "notes")
            await _settled(pilot, screen, listed)
            assert screen.query_one("#library-notes-list").scroll_offset.y == scrolled
            assert _focus(screen) == name


@pytest.mark.parametrize("beside", [False, True], ids=["before", "beside"])
@pytest.mark.parametrize("view", sorted(LIBRARY_NOTES_FULL_CANVAS_VIEWS))
async def test_the_row_that_gets_the_focus_after_a_page_is_in_view(
    view, beside
) -> None:
    """Enter opens it. The list was scrolled before the page opened, or beside it."""
    async with _in_notes((235, 40), more=17) as (host, pilot, screen):
        if beside:
            await _open(pilot, screen, view)
            await _toggle_list(pilot, screen, opens=True)
        await _scroll_the_list(host, pilot, screen)
        if not beside:
            await _open(pilot, screen, view)
        await _press(pilot, screen, "escape")
        await _wait_for_notes_entry_focus_landing(screen, pilot)
        await _settled(pilot, screen, _listed(screen))
        await _assert_reading_the_list(pilot, screen)


async def test_newer_notes_do_not_push_the_row_with_the_focus_out_of_view() -> None:
    """The new list has no scrollbar yet when it finds its place: only force moves it."""
    async with _in_notes((235, 40), more=17) as (_host, pilot, screen):
        await _open(pilot, screen, "lasting_roots")
        await _toggle_list(pilot, screen, opens=True)
        rows = list(screen.query(".library-notes-row"))
        await _go_to(pilot, screen, rows[8])
        screen.query_one("#library-notes-list").scroll_home(animate=False)
        await pilot.pause(0.1)
        assert widget_has_visible_region(rows[8]), "the row is not at the top"
        notes = screen.app_instance.notes_scope_service
        newer = {"last_modified": "2099-01-01T00:00:00Z"}
        new = [notes.notes[0] | newer | {"id": f"new-{i}"} for i in range(9)]
        notes.notes = (*new, *notes.notes)
        screen._notes_controller._refresh_after_library_note_import()
        listed = {note["id"] for note in new} | {row.note_id for row in rows[:11]}
        await _settled(pilot, screen, listed)
        await _assert_reading_the_list(pilot, screen)
        assert screen.focused.note_id == rows[8].note_id


async def test_a_repaint_right_after_a_scroll_leaves_the_list_there() -> None:
    """The screen still has the rows where they were before the scroll.

    Newer notes bring two repaints, and the second can come at such a moment. It
    took the row with the focus for one in view, and moved the list back to it.
    """
    async with _in_notes((235, 40), more=17) as (_host, pilot, screen):
        await _open(pilot, screen, "lasting_roots")
        await _toggle_list(pilot, screen, opens=True)
        row = screen.query(".library-notes-row").first()
        await _go_to(pilot, screen, row)
        listing = screen.query_one("#library-notes-list")
        listing.scroll_end(animate=False, immediate=True)
        scrolled = listing.scroll_offset.y
        assert scrolled > row.virtual_region.y, "the row is still in view"
        library_screen_module._sync_library_canvas(screen, "notes")
        await _settled(pilot, screen, _listed(screen))
        assert screen.focused.note_id == row.note_id
        assert screen.query_one("#library-notes-list").scroll_offset.y == scrolled


async def test_a_repaint_beside_a_page_lets_the_reader_type_on_in_the_filter() -> None:
    """Focus selects the text of a filter: the next letter took the place of it."""
    async with _in_notes(SIZES[0]) as (_host, pilot, screen):
        await _open(pilot, screen, "lasting_roots")
        await _toggle_list(pilot, screen, opens=True)
        await pilot.press(*"reipes", "home", "right", "right")
        library_screen_module._sync_library_canvas(screen, "notes")
        await _settled(pilot, screen, _listed(screen))
        await _press(pilot, screen, "c")
        assert screen.query_one(f"#{FILTER}").value == "recipes"


@pytest.mark.usefixtures("list_comes_last")
async def test_an_import_review_leaves_the_focus_in_the_list(
    monkeypatch, tmp_path
) -> None:
    """On the button that the page starts with, Enter would start the import."""
    async with _in_notes(SIZES[0]) as (_host, pilot, screen):
        await _open(pilot, screen, "import")
        owner = screen._library_note_import_controller
        checked = asyncio.Event()

        async def plan() -> tuple:
            await checked.wait()
            return _plan(), (), (), False, None

        monkeypatch.setattr(
            owner, "_start_read", lambda *_: asyncio.create_task(plan())
        )
        owner.accept_selected_path(tmp_path)
        await _use(pilot, screen, "#note-import-check")
        await _toggle_list(pilot, screen, opens=True)
        row = screen.query(".library-notes-row").first()
        screen.set_focus(row)
        checked.set()
        await _wait_for_selector(screen, pilot, "#note-import-import")
        await _settled(pilot, screen, {"n-1", "n-2"})
        await _assert_reading_the_list(pilot, screen)
        assert screen.focused.note_id == row.note_id


async def test_a_key_typed_in_the_list_during_a_check_acts_there() -> None:
    """It is answered at the end, just before the review takes the page's place."""
    async with _in_notes(SIZES[0]) as (host, pilot, screen):
        await _open(pilot, screen, "lasting_roots")
        await _toggle_list(pilot, screen, opens=True)
        listed = _listed(screen)
        async with _while_it_runs(host, screen, "root-check-0"):
            key(host, "shift+f6")
            await until(lambda: _focus(screen) == FILTER, "Shift+F6 missed the filter")
            waiting = screen.message_queue_size
            key(host, "down")
            await until(
                lambda: screen.message_queue_size > waiting,
                "the key did not reach the screen",
            )
        await _wait_for_selector(screen, pilot, "#notes-sync-apply")
        await _settled(pilot, screen, listed)
        await _assert_reading_the_list(pilot, screen)
        assert _focus(screen) == "library-notes-tree-folder-0"


@pytest.mark.parametrize(
    "view, button",
    [
        ("lasting_roots", ADD),
        ("lasting_add", ADD),
        ("lasting_add", ROOTS),
        ("import", ROOTS),
    ],
)
async def test_a_page_opened_from_the_list_beside_another_closes_it(
    view, button
) -> None:
    """On a narrow terminal the list would hide the new page and its focus."""
    async with _in_notes(SIZES[1]) as (_host, pilot, screen):
        await _open(pilot, screen, view)
        await _toggle_list(pilot, screen, opens=True)
        await _use(pilot, screen, button)
        await _wait_for_condition(
            pilot,
            lambda: not _list_is_open(screen),
            message="the list still covers the page",
        )
        await _settled(pilot, screen, _listed(screen))
        assert screen.query_one("#library-note-work-pane") in screen.focused.ancestors
        assert widget_has_visible_region(screen.focused)


async def test_escape_in_a_review_closes_the_list_beside_it(tmp_path) -> None:
    """It goes back to the folders. Hidden by the list, Enter would press them."""
    async with _in_notes(SIZES[1]) as (_host, pilot, screen):
        await _review(pilot, screen, "apply", tmp_path)
        await _toggle_list(pilot, screen, opens=True)
        await _press(pilot, screen, "escape")
        await _wait_for_selector(screen, pilot, "#notes-sync-roots-back")
        await _settled(pilot, screen, _listed(screen))
        assert not _list_is_open(screen), "the list still covers the page"
        assert widget_has_visible_region(screen.focused)


async def test_a_note_opened_from_the_list_beside_a_page_shows() -> None:
    """There the list was opened for the page; on a narrow terminal it covers both."""
    async with _in_notes(SIZES[1]) as (_host, pilot, screen):
        await _open(pilot, screen, "lasting_roots")
        await _toggle_list(pilot, screen, opens=True)
        await _use(pilot, screen, ".library-notes-row")
        title = await _wait_for_selector(screen, pilot, "#library-note-title")
        await _settled(pilot, screen, _listed(screen))
        assert not _list_is_open(screen), "the list still covers the note"
        assert widget_has_visible_region(title)


@pytest.mark.parametrize("page", [None, "lasting_roots"], ids=["plain", "page"])
async def test_the_list_takes_no_focus_while_it_opens_a_note(page, monkeypatch) -> None:
    """The next key would act on the list then: ``n`` would make a new note."""
    mount_all = LibraryNoteWorkPane.mount_all

    async def mount_late(pane, widgets) -> None:
        await asyncio.sleep(0.3)
        await mount_all(pane, widgets)

    async with _in_notes(SIZES[0]) as (_host, pilot, screen):
        if page:
            await _open(pilot, screen, page)
            await _toggle_list(pilot, screen, opens=True)
        await _go_to(pilot, screen, screen.query(".library-notes-row").first())
        monkeypatch.setattr(LibraryNoteWorkPane, "mount_all", mount_late)
        seen: list[Widget | None] = []
        screen.watch(screen, "focused", lambda each: seen.append(each), init=False)
        await pilot.press("enter")
        await _wait_for_condition(
            pilot,
            lambda: _focus(screen) == "library-note-body",
            message=lambda: f"the note did not take the focus: {seen}",
        )
        canvas = screen.query_one("#library-notes-canvas")
        assert not [each for each in seen if each and canvas in each.ancestors]


@pytest.mark.parametrize("view", sorted(LIBRARY_NOTES_FULL_CANVAS_VIEWS))
@pytest.mark.usefixtures("list_comes_last")
async def test_the_buttons_of_the_list_work_beside_a_page(view) -> None:
    """What they focus next is in the list, also if the page is not repainted."""
    async with _in_notes((235, 40), more=30) as (_host, pilot, screen):
        await _open(pilot, screen, view)
        await _toggle_list(pilot, screen, opens=True)
        first_page = _listed(screen)
        await _use(pilot, screen, "#library-notes-sort")
        await _settled(pilot, screen, first_page)
        assert _focus(screen) == "library-notes-sort-newest"
        await pilot.press("enter")
        await _settled(pilot, screen, first_page)
        assert _focus(screen) == "library-notes-sort"

        await _use(pilot, screen, ".library-notes-tree-pager")
        await _wait_for_condition(
            pilot,
            lambda: _listed(screen) > first_page,
            message="no more notes were loaded",
        )
        await _settled(pilot, screen, _listed(screen))
        await _assert_reading_the_list(pilot, screen)
        assert screen.focused.note_id not in first_page


@pytest.mark.parametrize(
    "size, page",
    [(SIZES[0], "lasting_roots"), ((120, 36), None)],
    ids=["page", "plain"],
)
async def test_the_list_stays_open_when_it_is_opened_after_an_escape(
    size, page
) -> None:
    """Escape in the plain list put the Library rail first in every later layout."""
    async with _in_notes(size) as (_host, pilot, screen):
        assert await _press(pilot, screen, "escape") == RAIL
        await _press(pilot, screen, "f6")
        if page:
            await _open(pilot, screen, page)
        await _toggle_list(pilot, screen, opens=True)
        library_screen_module._sync_library_canvas(screen, "notes")
        await _settled(pilot, screen, _listed(screen))
        await _assert_reading_the_list(pilot, screen)


async def test_the_rail_stays_closed_when_it_is_closed_after_an_escape() -> None:
    """The same rule for the other grip."""
    async with _in_notes(SIZES[0]) as (_host, pilot, screen):
        assert await _press(pilot, screen, "escape") == RAIL
        screen.set_focus(screen.query_one("#library-browse-library-grip"))
        await _press(pilot, screen, "enter")
        library_screen_module._sync_library_canvas(screen, "notes")
        await _settled(pilot, screen, _listed(screen))
        assert not screen._notes_state.reader_layout.library_open


@pytest.mark.parametrize("size, room", [(SIZES[0], True), (SIZES[1], False)])
async def test_the_rail_opened_beside_a_page_and_its_list_stays_open(
    size, room
) -> None:
    """The list the reader opened first gives way only if there is no room for both."""
    async with _in_notes(size) as (_host, pilot, screen):
        await _open(pilot, screen, "lasting_roots")
        await _toggle_list(pilot, screen, opens=True)
        if _rail_is_open(screen):
            await _toggle(pilot, screen, RAIL_GRIP, opens=False)
        await _toggle(pilot, screen, RAIL_GRIP, opens=True)
        assert _list_is_open(screen) is room
        library_screen_module._sync_library_canvas(screen, "notes")
        await _settled(pilot, screen, _listed(screen))
        assert _rail_is_open(screen), "the next repaint closed the rail"
        assert _list_is_open(screen) is room


async def test_the_grip_beside_a_page_counts_for_that_visit_only() -> None:
    """A page closes the list when it opens, whatever the reader has saved."""
    async with _in_notes(SIZES[0]) as (_host, pilot, screen):
        await _open(pilot, screen, "lasting_roots")
        assert not _list_is_open(screen)
        await _toggle_list(pilot, screen, opens=True)
        await _use(pilot, screen, "#notes-sync-root-review-0")
        await _wait_for_selector(screen, pilot, "#notes-sync-apply")
        assert _list_is_open(screen), "the next page closed the list again"
        await _use(pilot, screen, "#notes-sync-back")
        await _use(pilot, screen, "#notes-sync-roots-back")
        await _wait_for_notes_entry_focus_landing(screen, pilot)

        await _open(pilot, screen, "lasting_roots")
        assert not _list_is_open(screen), "an earlier visit kept the list open"
        await _toggle_list(pilot, screen, opens=True)
        await _toggle_list(pilot, screen, opens=False)
        await _use(pilot, screen, "#notes-sync-roots-back")
        await _wait_for_notes_entry_focus_landing(screen, pilot)
        assert _list_is_open(screen), "closing it beside the page closed it for good"


@pytest.mark.parametrize(
    "away, back",
    [
        ("library-row-browse-media", "library-row-browse-notes"),
        ("library-notes-source-files", "library-notes-source-database"),
    ],
)
async def test_the_list_is_closed_when_the_reader_comes_back_to_import_once(
    away, back
) -> None:
    """The page stays as it is while Media or Folder files is open."""
    async with _in_notes(SIZES[1]) as (_host, pilot, screen):
        await _open(pilot, screen, "import")
        await _toggle_list(pilot, screen, opens=True)
        listed = _listed(screen)
        for button, there in ((away, False), (back, True)):
            screen.query_one(f"#{button}", Button).press()
            await _wait_for_notes(pilot, screen, there)
        await _settled(pilot, screen, listed)
        assert screen._notes_state.view == "import"
        assert not _list_is_open(screen), "the list covers the page"


@pytest.mark.parametrize(
    "view, place, after_a_note",
    [
        ("lasting_add", "notes-add-keep-synced", False),
        ("import", "library-notes-import-back", False),
        ("lasting_roots", "notes-sync-root-review-0", False),
        ("lasting_roots", "notes-sync-root-review-0", True),
        ("lasting_add", FILTER, False),
        ("lasting_roots", FILTER, True),
        ("import", GRIP, False),
    ],
)
async def test_folder_files_and_back_leads_to_the_page(
    view, place, after_a_note
) -> None:
    """The focus goes back to where it was, or else to the page's own control.

    The list beside the page closes on that way. A row of it, the first or that of
    the note read last, got the focus before, and took it along.
    """
    async with _in_notes(SIZES[0]) as (_host, pilot, screen):
        listed = _listed(screen)
        if after_a_note:
            await _use(pilot, screen, ".library-notes-row")
            await _wait_for_selector(screen, pilot, "#library-note-title")
            await _settled(pilot, screen, listed)
            await _use(pilot, screen, "#library-note-back")
            await _settled(pilot, screen, listed)
        await _open(pilot, screen, view)
        await _toggle_list(pilot, screen, opens=True)
        await _go_to(pilot, screen, screen.query_one(f"#{place}"))
        for button, there in (("files", False), ("database", True)):
            await _use(pilot, screen, f"#library-notes-source-{button}")
            await _wait_for_notes(pilot, screen, there)
        await _settled(pilot, screen, listed)
        assert not _list_is_open(screen)
        assert _focus(screen) == (PAGES[view][1] if place == FILTER else place)
        assert widget_has_visible_region(screen.focused)


async def _filter(pilot, screen) -> set[str]:
    """Filter the list for one of its two notes, and say which one that is."""
    await _go_to(pilot, screen, screen.query_one(f"#{FILTER}"))
    await pilot.press(*"retro", "enter")
    await _settled(pilot, screen, {"n-1"})
    return {"n-1"}


async def _import_a_note_while_in_folder_files(pilot, screen) -> None:
    """Leave for Folder files, and let an import end there."""
    await _use(pilot, screen, "#library-notes-source-files")
    await _wait_for_notes(pilot, screen, False)
    notes = screen.app_instance.notes_scope_service
    notes.notes = (notes.notes[0] | {"id": "new"}, *notes.notes)
    screen._notes_controller._refresh_after_library_note_import()
    await _wait_for_condition(
        pilot,
        lambda: not screen._library_notes_rows_reloading(screen._notes_state),
        message="the notes were not read again",
    )


@pytest.mark.parametrize("after_a_note", [False, True], ids=["", "after a note"])
@pytest.mark.parametrize("filtered", [False, True], ids=["all", "filtered"])
async def test_the_list_beside_a_page_has_what_came_while_folder_files_was_open(
    filtered, after_a_note
) -> None:
    """No repaint reaches the list there, not even the one at the end of an import."""
    async with _in_notes(SIZES[0]) as (_host, pilot, screen):
        listed = await _filter(pilot, screen) if filtered else _listed(screen)
        if after_a_note:
            await _use(pilot, screen, ".library-notes-row")
            await _wait_for_selector(screen, pilot, "#library-note-title")
            await _settled(pilot, screen, listed)
            await _use(pilot, screen, "#library-note-back")
            await _settled(pilot, screen, listed)
        await _open(pilot, screen, "import")
        await _go_to(pilot, screen, screen.query_one(f"#{PAGES['import'][1]}"))
        await _import_a_note_while_in_folder_files(pilot, screen)
        await _use(pilot, screen, "#library-notes-source-database")
        await _wait_for_notes(pilot, screen, True)
        await _settled(pilot, screen, listed | {"new"})
        assert _focus(screen) == PAGES["import"][1]


async def test_a_search_cut_off_by_escape_leaves_the_list_as_it_was() -> None:
    """The search on the way back began with an empty list, and that stayed."""
    async with _in_notes(SIZES[0]) as (_host, pilot, screen):
        listed = await _filter(pilot, screen)
        await _open(pilot, screen, "lasting_roots")
        await _import_a_note_while_in_folder_files(pilot, screen)
        notes, answer = screen.app_instance.notes_scope_service, asyncio.Event()
        search = notes.search_note_tree_placements

        async def slow_search(**asked):
            await answer.wait()
            return await search(**asked)

        notes.search_note_tree_placements = slow_search
        await _use(pilot, screen, "#library-notes-source-database")
        await _wait_for_notes(pilot, screen, True)
        await _press(pilot, screen, "escape")
        await _wait_for_condition(
            pilot,
            lambda: screen._notes_state.view == "list",
            message="the page is still open",
        )
        answer.set()
        await _settled(pilot, screen, listed)


@pytest.mark.parametrize(
    "opener, ends, view",
    [
        ("sort", "cancel", "import"),
        ("sort", "cancel", "lasting_roots"),
        *(
            ("select-toggle", "done", v)
            for v in sorted(LIBRARY_NOTES_FULL_CANVAS_VIEWS)
        ),
        ("select-actions", "cancel", "lasting_roots"),
    ],
)
async def test_escape_beside_a_page_acts_where_the_focus_is(opener, ends, view) -> None:
    """In the list it closes a chooser or ends select mode. On the page it leaves.

    The footer says which of the two.
    """
    async with _in_notes(SIZES[0]) as (_host, pilot, screen):

        def says() -> str:
            return dict(screen._library_notes_footer_shortcuts())["esc"]

        await _open(pilot, screen, view)
        await _toggle_list(pilot, screen, opens=True)
        await _go_to(pilot, screen, screen.query_one(f"#{FILTER}"))
        assert says() == "back to notes", "there is nothing to end in the list"
        if opener == "select-actions":  # they need a selected note
            await _use(pilot, screen, "#library-notes-select-toggle")
            await _use(pilot, screen, "#library-notes-select-all")
        for on_the_page in (False, True):
            await _use(pilot, screen, f"#library-notes-{opener}")
            await _settled(pilot, screen, _listed(screen))
            if on_the_page:
                assert await _press(pilot, screen, "f6") == PAGES[view][1]
            assert says() == ("back to notes" if on_the_page else ends)
            await _press(pilot, screen, "escape")
            await _settled(pilot, screen, _listed(screen))
            left = screen._notes_state.view == "list"
            assert left is on_the_page
            assert left or _focus(screen) == f"library-notes-{opener}"
        await _assert_reading_the_list(pilot, screen)


async def test_new_note_does_not_name_a_sort_chooser_left_open_in_the_list() -> None:
    """Escape goes back to Notes there, whatever is open in the list."""
    async with _in_notes(SIZES[0]) as (_host, pilot, screen):
        await _use(pilot, screen, "#library-notes-sort")
        await _settled(pilot, screen, _listed(screen))
        await _use(pilot, screen, "#library-row-create-note")
        await _wait_for_selector(screen, pilot, "#library-notes-create-blank")
        says = dict(screen._library_notes_footer_shortcuts())["esc"]
        assert says == "back to notes"


class _WorkPane(ConsolidatedCSSApp):
    """One page alone in the Work pane."""

    CSS_PATH = TldwCli.CSS_PATH

    def __init__(self, page: Widget) -> None:
        super().__init__()
        self.page = page

    def compose(self) -> ComposeResult:
        with Vertical(id="library-note-work-pane"):
            yield self.page

    def f6(self) -> str | None:
        """Come into the pane with F6: which control has focus then?"""
        self.screen.set_focus(None)
        work = library_screen_module.LibraryScreen._NOTES_WORKBENCH_FOCUS_TARGETS[2:]
        landed = focus_relative_workbench_pane(self.screen, work, direction=1)
        return landed.id if landed else None


@pytest.mark.parametrize(
    "phase, stale",
    [*((phase, False) for phase in get_args(LastingSyncPhase)), ("review", True)],
)
async def test_f6_lands_where_add_from_files_itself_puts_the_focus(
    phase, stale
) -> None:
    """In every step. A wait has no safe control: F6 lands on its text."""
    start = initial_lasting_sync_snapshot(lasting_available=True)
    page = LibraryNotesAddFromFilesCanvas(
        replace(
            start,
            phase=phase,
            review=replace(start.review, root_id="root-1", stale=stale),
            history=LastingSyncHistory("root-1"),
        )
    )
    app = _WorkPane(page)
    async with app.run_test(size=(120, 40)):
        page.focus_first_safe_control()
        own = app.focused.id if app.focused else "notes-sync-body"
        assert app.f6() == own


@pytest.mark.parametrize("phase", list(NoteImportPhase))
async def test_f6_into_import_once_never_lands_on_import_or_cancel(phase) -> None:
    """Enter right after F6 must not start an import nor stop one."""
    page = LibraryNoteImportCanvas(
        LibraryNoteImportSnapshot(
            phase=phase.value,
            selected_names=(),
            selection_kind="",
            destination="",
            status_line="",
            preview_items=(),
            page=1,
            page_count=1,
            can_check=False,
            check_disabled_reason="",
            can_import=True,
            import_disabled_reason="",
            can_cancel=True,
        )
    )
    choosing = phase in {NoteImportPhase.SELECT, NoteImportPhase.DESTINATION}
    app = _WorkPane(page)
    async with app.run_test(size=(120, 40)):
        assert app.f6() == (
            "note-import-add-source" if choosing else "note-import-body"
        )
