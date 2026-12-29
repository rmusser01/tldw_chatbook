# test_library_notes_clicks_during_repaint.py
# Description: TASK-49936 -- a click that lands while the Notes list repaints
# acts on the control it was aimed at, or on nothing.
"""
The real ``LibraryScreen`` with the production stylesheet over a real
ChaChaNotes database, one boot for the list and one for the pages in the pane
beside it. Every click is a real press and release through the driver
(``pilot.click`` skips ``App.on_event``, where they got lost), and every repaint
a real one: a Recently deleted read that lands. It is stopped with the old
controls gone and the new ones not in yet. The screen still shows the old ones,
and that is what the user clicks.

Base (fadf070af2): each of these clicks did nothing.

``test_repaint_click_guard.py`` has the rules in detail.
"""

from __future__ import annotations

import asyncio
import contextlib
import sqlite3

import pytest
from textual import events
from textual.widgets import Button, Input, TextArea

from Tests.UI.app_factory import _build_test_app
from Tests.UI.library_notes_bulk_support import (
    NotesSeed,
    folder_row,
    note_rows,
    notes_ready,
    notes_settled,
    row_for,
)
from Tests.UI.removal_window import until
from Tests.UI.test_library_notes_trash_pages_and_purges import _TrashSeed
from Tests.UI.test_library_notes_trash_pages_and_purges_extended import _open_trash
from Tests.UI.test_library_shell import LibraryProductionCSSHarness, _seed_conversations
from tldw_chatbook.Library.library_shell_state import (
    LIBRARY_ROW_BROWSE_MEDIA,
    LIBRARY_ROW_BROWSE_NOTES,
)
from tldw_chatbook.UI.Screens.library_screen import LibraryScreen
from tldw_chatbook.Utils.text_selection_crash_guard import TextualAppGuards
from tldw_chatbook.Widgets.Library.library_notes_canvas import LibraryNotesCanvas

pytestmark = [pytest.mark.asyncio, pytest.mark.bootstrap_profile]

WAIT = 60.0


@pytest.fixture(autouse=True)
def _patient(monkeypatch) -> None:
    for helper in (
        "library_notes_bulk_support",
        "test_library_notes_trash_pages_and_purges",
    ):
        monkeypatch.setattr(f"Tests.UI.{helper}.WAIT", WAIT)
    # The app gives up on a note after 3 s and on its sources after 5 s. That is
    # too short for a test at a busy machine's pace, and says nothing about clicks.
    for limit in (
        "LIBRARY_NOTE_LOAD_DEADLINE_SECONDS",
        "LIBRARY_SOURCE_SNAPSHOT_TIMEOUT_SECONDS",
    ):
        monkeypatch.setattr(f"tldw_chatbook.UI.Screens.library_screen.{limit}", WAIT)


class _Host(TextualAppGuards, LibraryProductionCSSHarness):
    """The harness with ``TldwCli``'s guards. It counts the input it has taken."""

    taken = 0

    async def on_event(self, event: events.Event) -> None:
        is_input = isinstance(event, events.InputEvent) and not event.is_forwarded
        await super().on_event(event)
        self.taken += is_input


def _mounted(seed) -> _Host:
    app = _build_test_app()
    _seed_conversations(app, [])
    app.chachanotes_db = seed.profile.db
    app.notes_scope_service = seed.profile.scope_service
    app.notes_service = seed.profile.interop
    host = _Host(app, screen=LibraryScreen(app))
    app.notify = host.notify
    return host


async def _settled(host, screen) -> None:
    """Wait until Notes is laid out and nothing is left that would repaint it."""

    def settled() -> bool:
        return (
            notes_settled(screen)
            and not (screen._layout_required or screen._scroll_required)
            and all(worker.is_finished for worker in host.workers)
            and getattr(host, "_held_input", None) is None
        )

    # What is still queued then takes up to 20 turns of the event loop. On a busy
    # machine no span of time is sure to be enough for that, so count turns: each
    # sleep is two at least.
    calm = 0
    try:
        async with asyncio.timeout(WAIT):
            while calm < 50:
                await asyncio.sleep(0.001 if calm else 0.005)
                calm = calm + 1 if settled() else 0
    except TimeoutError:
        busy = [worker for worker in host.workers if not worker.is_finished]
        raise AssertionError(f"Notes does not come to rest: {busy}") from None


def _send(host, event: events.Event) -> None:
    event.set_sender(host)
    host._driver.send_message(event)


def _click(host, at) -> None:
    for kind in (events.MouseDown, events.MouseUp):
        _send(host, kind(None, *at, 0, 0, 1, False, False, False))


async def _click_during_a_repaint(
    host, screen, find, change=None, repaint=None, typed=""
) -> None:
    """Click the control ``find()`` returns while the list or page it is on
    repaints, after ``change()``. The key ``typed`` comes first, and waits for the
    repaint as well."""
    await _settled(host, screen)
    control = find()
    canvas = next(
        node for node in control.ancestors if isinstance(node, LibraryNotesCanvas)
    )
    at = control.region.offset + (1, 0)
    assert screen.get_widget_at(*at)[0] is control
    stopped, go_on = asyncio.Event(), asyncio.Event()

    async def held(*args, **kwargs):
        del canvas.mount_all
        stopped.set()
        with contextlib.suppress(TimeoutError):  # a failed test must still end
            await asyncio.wait_for(go_on.wait(), WAIT)
        await canvas.mount_all(*args, **kwargs)

    canvas.mount_all = held
    if change is not None:
        change()
    (repaint or screen._refresh_library_notes_trash)()
    await until(stopped.is_set, "there was no repaint", WAIT)
    if typed:
        _send(host, events.Key(typed, typed))
        await until(lambda: canvas._next_callbacks, "the key does not wait", WAIT)
    taken = host.taken + 2
    _click(host, at)
    await until(lambda: host.taken >= taken, "the click did not come in", WAIT)
    go_on.set()
    await _settled(host, screen)


async def _started(host) -> None:
    """Wait until the Library has started. The helpers that open a page look for its
    row once, and the rail is still rebuilt after the Library says it is loaded."""
    screen = host.screen
    row = f"#library-row-{LIBRARY_ROW_BROWSE_NOTES}"
    await until(
        lambda: screen._library_loaded and screen.query(row), "no Library", WAIT
    )
    await _settled(host, screen)


async def _offsets_shown_by_a_repaint(
    host, screen, monkeypatch, repaint=None, of="#library-notes-list", y=3
) -> set[int]:
    """Scroll the list down and let it repaint. Return every offset it is shown at:
    in a frame at the top, other rows would be under the mouse."""
    await _settled(host, screen)
    old = screen.query_one(of)
    old.scroll_to(y=y, animate=False, force=True, immediate=True)
    await _settled(host, screen)
    assert round(old.scroll_y) == y, "the list is too short to scroll"
    shown: set[int] = set()
    layout = screen._refresh_layout

    def seen(*args, **kwargs):
        layout(*args, **kwargs)
        for listing in screen.query(of):
            if listing is not old and listing.container_size:
                shown.add(round(listing.scroll_y))

    with monkeypatch.context() as patch:
        patch.setattr(screen, "_refresh_layout", seen)
        (repaint or screen._refresh_library_notes_trash)()
        await until(lambda: shown, "there was no repaint", WAIT)
        await _settled(host, screen)
    return shown


async def test_a_click_during_a_repaint_of_the_list_acts_on_its_control(
    tmp_path, monkeypatch
) -> None:
    seed = NotesSeed(tmp_path)
    with sqlite3.connect(tmp_path / "notes.sqlite3") as connection:
        # An old date: a click on a row that says "now" is dropped if it says "1m"
        # after the repaint.
        connection.execute(
            "UPDATE notes SET content = ?, last_modified = ? WHERE title = 'Soup'",
            ("line\n" * 99, "2026-10-26T11:00:00.000Z"),
        )
    host = _mounted(seed)
    service = seed.profile.scope_service
    recipes = {seed.note_ids["Soup"], seed.note_ids["Bread"]}

    async def at_once(read, **query):  # not in a thread
        return read(**query)

    async with host.run_test(size=(160, 45)) as pilot:
        await _started(host)
        screen = await notes_ready(host, pilot)
        edits: list[dict[str, str]] = []
        monkeypatch.setattr(
            screen._library_note_session, "mutate", lambda **text: edits.append(text)
        )

        def click(find, change=None, repaint=None):
            return _click_during_a_repaint(host, screen, find, change, repaint)

        async def opened(title: str) -> None:
            def is_open() -> bool:
                note = screen._library_note_session.snapshot
                return (
                    note is not None
                    and note.note_id == seed.note_ids[title]
                    and bool(screen.query("#library-note-save"))
                )

            await until(is_open, f"{title} did not open", WAIT)
            await _settled(host, screen)

        def offsets_shown(*what):
            return _offsets_shown_by_a_repaint(host, screen, monkeypatch, *what)

        async def go_to(row: str, page: str) -> None:
            _click(host, screen.query_one(f"#library-row-{row}").region.offset)
            await until(
                lambda: any(each.region for each in screen.query(page)), page, WAIT
            )
            await _settled(host, screen)

        # What was typed at New before the click must not end up in the filter.
        screen.query_one("#library-notes-new").focus()
        await _click_during_a_repaint(
            host, screen, lambda: screen.query_one("#library-notes-filter"), typed="z"
        )
        field = screen.query_one("#library-notes-filter", Input)
        assert (screen.focused, field.value) == (field, "")

        await click(lambda: folder_row(screen, "Recipes"))
        await until(
            lambda: recipes <= {row.note_id for row in note_rows(screen)},
            "Recipes did not open",
            WAIT,
        )

        assert await offsets_shown() == {3}
        # Also when Dismiss, on a deletion's receipt, puts focus on the first note.
        dismiss = screen._notes_controller.handle_library_note_delete_receipt_dismiss
        pressed = Button.Pressed(screen.query_one("#library-notes-new", Button))
        assert await offsets_shown(lambda: dismiss(pressed)) == {3}, "Dismiss"
        # But whoever comes back to Notes sees the first note. Also if the notes are
        # there at once: a list that is empty for a moment goes to its top anyway.
        await go_to(LIBRARY_ROW_BROWSE_MEDIA, "#library-media-canvas")
        with monkeypatch.context() as patch:
            patch.setattr(service, "_run_folder_repository", at_once)
            await go_to(LIBRARY_ROW_BROWSE_NOTES, "#library-notes-canvas")
        listing = screen.query_one("#library-notes-list")
        assert listing.max_scroll_y >= 3 and round(listing.scroll_y) == 0

        def open_trip() -> None:
            _click(host, row_for(screen, "Trip Lisbon").region.offset)

        assert await offsets_shown(open_trip) == {3}, "a note opens"
        await opened("Trip Lisbon")

        # Two quick clicks: opening the first note repaints the list.
        await click(
            lambda: row_for(screen, "Reading list"),
            repaint=lambda: _click(host, row_for(screen, "Ideas inbox").region.offset),
        )
        await opened("Reading list")
        assert await offsets_shown() == {3}, "with a note open"

        # "Locating note…" moves no note either.
        lines = [row_for(screen, "Bread").region.y]
        locate = service.locate_note_tree_placement

        async def located(**what):
            status = "#library-notes-navigation-status"
            await until(
                lambda: any(row.region for row in screen.query(status)),
                "the list does not say that it looks for the note",
                WAIT,
            )
            lines.append(row_for(screen, "Bread").region.y)
            return await locate(**what)

        with monkeypatch.context() as patch:
            patch.setattr(service, "locate_note_tree_placement", located)
            await click(lambda: row_for(screen, "Soup"))
            await opened("Soup")
        assert len(lines) > 1 and len(set(lines)) == 1, lines
        # Nor does the open note's text move, with its cursor in view.
        screen.query_one("#library-note-save").focus()
        screen.query_one("#library-note-body", TextArea).move_cursor((33, 0))
        assert await offsets_shown(None, "#library-note-body", 30) == {30}
        # Or a note that is opened right after another counts as changed, and is saved.
        assert edits == [], "nobody edited a note"

        # "Remove placement" takes the SELECTED note out of its folder, at once.
        # A click on Soup's must not remove Bread, selected in the meantime.
        removed: list[str] = []
        monkeypatch.setattr(
            screen,
            "_schedule_library_notes_tree_mutation",
            lambda operation, **what: removed.append(what["note_id"]),
        )

        def remove() -> Button:
            return screen.query_one("#library-notes-placement-remove", Button)

        def select_bread() -> None:
            bread = row_for(screen, "Bread").placement_id
            screen._notes_state.tree_selected_placement_id = bread

        await click(remove, select_bread)
        assert removed == []

        await click(remove)
        assert removed == [seed.note_ids["Bread"]]

        # A new note comes first in its folder. The list goes to its top to show it.
        # (With a note open, New builds the whole screen anew.)
        _click(host, screen.query_one("#library-note-back").region.offset)
        await until(
            lambda: screen._notes_state.view == "list", "the note stays open", WAIT
        )
        await _settled(host, screen)
        screen.query_one("#library-notes-list").scroll_end(
            animate=False, force=True, immediate=True
        )
        await _settled(host, screen)
        _click(host, screen.query_one("#library-notes-new").region.offset)
        await until(
            lambda: screen.query("#library-notes-create-blank"), "no page", WAIT
        )
        await _settled(host, screen)
        _click(host, screen.query_one("#library-notes-create-blank").region.offset)

        def new_rows() -> list[Button]:
            known = {"", *seed.note_ids.values()}
            return [row for row in note_rows(screen) if row.note_id not in known]

        await until(
            lambda: screen._notes_state.view == "editor" and new_rows(),
            "the new note is not open, or not in the list",
            WAIT,
        )
        await _settled(host, screen)
        [row] = new_rows()
        listing = screen.query_one("#library-notes-list")
        assert listing.region.contains_region(row.region)
        assert listing.max_scroll_y > row.virtual_region.y, "in view at any offset"

        # With another order or filter other notes are first, so the list starts at
        # its top.
        monkeypatch.setattr(service, "_run_folder_repository", at_once)
        oldest = Button()
        oldest.choice_value = "oldest"
        sort = screen._notes_controller.handle_library_notes_sort_choice
        assert await offsets_shown(lambda: sort(Button.Pressed(oldest))) == {0}
        assert screen.query_one("#library-notes-list").max_scroll_y >= 3
        assert await offsets_shown(
            lambda: screen._apply_library_notes_filter("Note")
        ) == {0}
        assert screen.query_one("#library-notes-list").max_scroll_y >= 3


async def test_a_click_during_a_repaint_of_the_pane_acts_on_its_control(
    tmp_path, monkeypatch
) -> None:
    """Recently deleted, where a note restored elsewhere moves the rows below it
    up, and the New note page."""
    seed = _TrashSeed(tmp_path, count=45)
    titles = list(seed.ids)
    db = seed.profile.db
    host = _mounted(seed)

    def restored_elsewhere(title: str):
        # A deletion is a note's second version.
        return lambda: db.restore_note(seed.ids[title], expected_version=2)

    async with host.run_test(size=(160, 45)) as pilot:
        await _started(host)
        screen = await _open_trash(host, pilot, count=len(titles))

        def restore_of(title: str) -> Button:
            for button in screen.query(".library-notes-trash-restore").results(Button):
                if button.note_id == seed.ids[title]:
                    return button
            raise AssertionError(f"no Restore for {title!r}")

        def click(find, change=None, repaint=None):
            return _click_during_a_repaint(host, screen, find, change, repaint)

        # The first note goes, so every row moves up by one: Restore restores
        # the note it was next to.
        await click(lambda: restore_of(titles[3]), restored_elsewhere(titles[0]))
        left = set(titles) - {titles[0], titles[3]}
        await until(lambda: seed.deleted() == left, "the note was not restored", WAIT)

        # The clicked row itself goes: the click must not restore the next note.
        await click(lambda: restore_of(titles[5]), restored_elsewhere(titles[5]))
        left -= {titles[5]}
        assert seed.deleted() == left

        # A click on a title focuses that row's Restore.
        await click(
            lambda: restore_of(titles[8]).parent.query_one("Static"),
            restored_elsewhere(titles[1]),
        )
        assert screen.focused is restore_of(titles[8])
        left -= {titles[1]}
        assert seed.deleted() == left

        # Where a page has to be scrolled, the next one is shown at its end as well:
        # in a frame at the top, a row's Restore would be where Next was.
        await pilot.resize_terminal(160, 30)
        await _settled(host, screen)

        def press(which: str) -> None:
            _click(
                host, screen.query_one(f"#library-notes-trash-{which}").region.offset
            )

        listing = "#library-notes-trash-list"
        end = screen.query_one(listing).max_scroll_y
        assert end >= 3
        for which, page in ("next", 2), ("previous", 1):
            assert await _offsets_shown_by_a_repaint(
                host,
                screen,
                monkeypatch,
                lambda which=which: press(which),
                listing,
                end,
            ) == {end}
            assert screen._notes_state.trash.page == page

        # Two quick clicks go two pages on.
        await click(
            lambda: screen.query_one("#library-notes-trash-next"),
            repaint=lambda: press("next"),
        )
        await until(lambda: screen._notes_state.trash.page == 3, "not page 3", WAIT)
        assert seed.deleted() == left

        screen.query_one("#library-row-create-note", Button).press()
        await until(
            lambda: screen.query("#library-note-from-template"),
            "no New note page",
            WAIT,
        )
        await click(lambda: screen.query_one("#library-note-from-template"))
        assert screen.query(".library-notes-template-row")
