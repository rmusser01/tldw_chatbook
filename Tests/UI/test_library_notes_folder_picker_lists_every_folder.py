"""The Notes folder pickers list every folder; a moved-into folder lists its notes.

TASK-34000.28 (N-23, N-28), review notes-library-ux-review-2026-10-02,
verified on ``bc64fb2272``:

- N-23: on a fresh visit with every folder collapsed, Move note offered only
  the top-level folders -- "Projects / Thesis" and "Study / Japanese" were
  missing until their parents were expanded -- and the dialog was titled
  only "Move note". The picker was a ``Select`` over the branches the tree
  had loaded this visit.
- N-28: moving a folder into a collapsed folder opened the destination with
  the moved folder but none of the destination's own notes; collapsing and
  re-expanding it showed them. The locator that expanded it loaded only the
  folders slice it walked.

Two boots of the real ``LibraryScreen`` with the production stylesheet over
a real ChaChaNotes database whose folders are created through
``LocalNoteFolderRepository``; every folder is collapsed on arrival. Every
claim is a real key press or click and what the user then sees (painted
text), plus the database read back through a second connection.

Each choice is made exactly once and must succeed. Until N-24 (TASK-34000.28
AC#5) was fixed, about one folder mutation in five here failed with SQLITE_
BUSY_SNAPSHOT (517) and this file re-made a choice that ended in that
notice; the repository's mutations now take the write lock up front
(``BEGIN IMMEDIATE``), so the tolerance is gone. The harness stays
``LibraryProductionCSSHarness``: a full ``TldwCli`` boot's deferred Notes
wiring seeds its own ``Agent_Lessons`` root at no fixed moment after first
paint, which moves the picker's exact folder total (lessons-testing-evidence,
"A full `TldwCli` Pilot boot writes into the test's own database after first
paint") -- unrelated to N-24, and still true.
"""

from __future__ import annotations

import asyncio
import sqlite3
from collections.abc import Callable

import pytest
from textual.widgets import Button, Input, TextArea

from Tests.UI.app_factory import _build_test_app
from Tests.UI.library_quit_guard_support import SIZE, _NotesProfile, _open_notes, _until
from Tests.UI.test_library_shell import (
    LibraryProductionCSSHarness,
    _active_library_screen,
    _FakeSkillsScopeService,
    _seed_conversations,
    _wait_for_library_shell,
)
from tldw_chatbook.Library.library_notes_tree_paging import NotesBranchKey
from tldw_chatbook.Notes.note_folder_repository import LocalNoteFolderRepository
from tldw_chatbook.UI.Screens.library_screen import LibraryScreen
from tldw_chatbook.Widgets.Library.library_note_folder_dialog import (
    LibraryNoteFolderTargetDialog,
)
from tldw_chatbook.Widgets.Library.library_notes_canvas import LibraryNotesCanvas

pytestmark = [pytest.mark.asyncio, pytest.mark.bootstrap_profile]

#: A behaviour wait: long enough for a slice load under CI contention, short
#: enough that a RED arm names its reason in seconds.
WAIT = 10.0

#: Every folder the seed creates, as the picker labels them, in path order.
ALL_FOLDERS = [
    "Projects",
    "Projects / App launch",
    "Projects / Thesis",
    "Study",
    "Study / Japanese",
]

#: Notes filed in Study before the folder move (N-28's "its own notes").
STUDY_NOTES = ("Kanji drills", "Grammar cheat sheet")

#: The notice every folder mutation here must end in.
UPDATED = "Folder organization updated."


class _Tree:
    """``_NotesProfile``'s two unfiled notes plus the review's nested folders.

    One more note lives in ``Projects / Thesis`` and two in ``Study``.
    """

    def __init__(self, tmp_path) -> None:
        self.profile = _NotesProfile(tmp_path)
        repository = LocalNoteFolderRepository(self.profile.db)
        projects = repository.create_folder(name="Projects", parent_id=None)
        thesis = repository.create_folder(name="Thesis", parent_id=projects.folder_id)
        launch = repository.create_folder(
            name="App launch", parent_id=projects.folder_id
        )
        study = repository.create_folder(name="Study", parent_id=None)
        japanese = repository.create_folder(name="Japanese", parent_id=study.folder_id)
        outline = self.profile.db.add_note("Thesis outline", "- chapter one")
        repository.attach_manual(folder_id=thesis.folder_id, note_id=outline)
        for title in STUDY_NOTES:
            note_id = self.profile.db.add_note(title, f"{title} body")
            repository.attach_manual(folder_id=study.folder_id, note_id=note_id)
        self.ids = {
            folder.path: folder.folder_id
            for folder in (projects, thesis, launch, study, japanese)
        }


def _mounted(tmp_path) -> tuple[LibraryProductionCSSHarness, _Tree]:
    """The real Library hierarchy over the seeded tree, production CSS."""
    app = _build_test_app()
    # Notes owns this fixture; optional Skills filesystem startup is unrelated.
    app.skills_scope_service = _FakeSkillsScopeService(available=[])
    _seed_conversations(app, [])
    tree = _Tree(tmp_path)
    app.chachanotes_db = tree.profile.db
    app.notes_scope_service = tree.profile.scope_service
    app.notes_service = tree.profile.interop
    return LibraryProductionCSSHarness(app, screen=LibraryScreen(app)), tree


def _memberships(tmp_path) -> list[tuple[str, str]]:
    """Every live ``(note_id, folder_id)`` placement, read through a second
    connection to the test's own database file -- what a relaunch would see.
    """
    with sqlite3.connect(tmp_path / "notes.sqlite3") as connection:
        return sorted(
            connection.execute(
                "SELECT note_id, folder_id FROM note_folder_memberships "
                "WHERE deleted = 0"
            ).fetchall()
        )


def _painted(host) -> str:
    return "\n".join(strip.text for strip in host.screen._compositor.render_strips())


def _painted_list(host, screen) -> str:
    """The Notes list's painted rows only (the tree, not the editor or rail)."""
    strips = list(host.screen._compositor.render_strips())
    lists = list(screen.query("#library-notes-list"))
    if not lists:
        return ""
    region = lists[0].region
    return "\n".join(
        strips[y].crop(region.x, region.right).text
        for y in range(region.y, min(region.bottom, len(strips)))
    )


def _picker_rows(host) -> list[str]:
    return [
        str(row.label)
        for row in host.screen.query(".library-note-folder-target-row").results(Button)
    ]


async def _wait(pilot, predicate, what) -> None:
    """``_until`` with a message that may be a callable (read at raise time)."""
    try:
        await _until(pilot, predicate, "", timeout=WAIT)
    except AssertionError:
        raise AssertionError(
            f"timed out waiting for {what() if callable(what) else what}"
        ) from None


def _record_mutations(screen, monkeypatch) -> list[tuple[str, dict, bool, str]]:
    """Record every folder mutation the screen runs, passing each through.

    Not a fake: the real ``_execute_library_notes_tree_mutation`` runs
    (service, repository, reconcile, locator); the record is what it was
    asked for -- the picker's answer -- and whether it committed.
    """
    outcomes: list[tuple[str, dict, bool, str]] = []
    real = screen._execute_library_notes_tree_mutation

    async def recorded(operation, **payload):
        ok = await real(operation, **payload)
        asked = {key: value for key, value in payload.items() if key[0] != "_"}
        outcomes.append((operation, asked, ok, screen._notes_state.notice))
        return ok

    monkeypatch.setattr(screen, "_execute_library_notes_tree_mutation", recorded)
    return outcomes


async def _notes_collapsed(host, pilot) -> LibraryScreen:
    """Boot into Notes; wait until the root folders paint, every one collapsed."""
    screen = _active_library_screen(host)
    await _wait_for_library_shell(screen, pilot)
    await _open_notes(screen, pilot)

    def settled() -> bool:
        folders = screen._notes_state.tree_branches.get(NotesBranchKey(None, "folders"))
        return (
            folders is not None
            and folders.freshness == "fresh"
            and not folders.loading
            and "▸ Projects" in _painted(host)
            and "▸ Study" in _painted(host)
        )

    await _wait(pilot, settled, "the collapsed root folder rows")
    assert not screen._notes_state.tree_expanded_ids
    return screen


async def _leave_text_fields(screen, pilot) -> None:
    """Tab until a non-text control holds focus (a printable key would type)."""
    for _ in range(12):
        if screen.focused is not None and not isinstance(
            screen.focused, (Input, TextArea)
        ):
            return
        await pilot.press("tab")
        await pilot.pause()
    raise AssertionError(f"no non-text control took focus ({screen.focused!r})")


def _unsettled(host, library, *, held: str = "") -> list[str]:
    """What can still move or replace a Notes button under a click.

    Pilot reads the button's cells, then pauses before MouseDown. A relayout
    in that gap sends the click to whatever moved there; a repaint drops a
    Click aimed at the button it replaces.

    ``held`` names a worker group the test itself is holding open.
    """
    pending = [
        f"worker {worker.group}"
        for worker in library.workers
        if worker.node is library and not worker.is_finished and worker.group != held
    ]
    # An open batch holds the layout pass, so every region read is the old one.
    if host._batch_count:
        pending.append("an open batch")
    if library._recompose_required:
        pending.append("a screen repaint")
    if library._layout_required:
        pending.append("a layout")
    # The list and the work pane; the two import pages repaint on their own.
    for canvas in library.query(LibraryNotesCanvas):
        if canvas._recompose_required or not canvas._children_ready:
            pending.append(f"a repaint of {canvas.id}")
    for page in library.query(
        "LibraryNoteImportCanvas, LibraryNotesAddFromFilesCanvas"
    ):
        if page._recompose_required:
            pending.append(f"a repaint of {page.id}")
    return pending


async def _open_picker(
    host,
    pilot,
    button_id: str,
    *,
    expected_x: Callable[[Button], int] | None = None,
) -> LibraryNoteFolderTargetDialog:
    """Click ``button_id`` once it is settled; return the picker it opens.

    ``expected_x`` is asked last, on every pass that finds a settled button that
    would take the click, so it must keep its answer for the same button. A
    repaint can replace the button between passes; the new one is then asked for.
    """
    # Pilot captures coordinates before yielding; a nonzero region may be stale.
    library = host.screen
    placed = None
    try:
        async with asyncio.timeout(WAIT):
            while True:
                # Pace the readiness poll while native slice reads are pending.
                await pilot.pause(0.02)
                await library.wait_for_refresh()
                found = library.query(button_id)
                if not found or _unsettled(host, library):
                    placed = None
                    continue
                button = found.first()
                ready = (
                    button.is_attached
                    and button.is_mounted
                    and button.display
                    and button.visible
                    and not button.disabled
                    and not button.loading
                    and button.region.area > 0
                    and library._selected_library_notes_tree_row() is not None
                    and button.region.offset in host.screen.size.region
                    and (host.mouse_captured is None or host.mouse_captured is button)
                    and host.screen.get_widget_at(*button.region.offset)[0] is button
                    and (expected_x is None or button.region.x == expected_x(button))
                )
                # Pilot yields after reading the coordinates. Require the same
                # actionable button in the same cells on consecutive refreshes.
                before, placed = placed, ((button, button.region) if ready else None)
                if ready and placed == before:
                    break
    except TimeoutError:
        raise AssertionError(
            f"timed out waiting for {button_id} painted, enabled and settled "
            f"(found {len(library.query(button_id))}, "
            f"pending: {_unsettled(host, library)}): {_painted(host)}"
        ) from None
    await pilot.click(button_id)
    await _wait(
        pilot,
        lambda: isinstance(host.screen, LibraryNoteFolderTargetDialog),
        lambda: (
            f"{button_id} to open the folder picker (top "
            f"{type(host.screen).__name__}, selected row "
            f"{library._selected_library_notes_tree_row()!r}): {_painted(host)}"
        ),
    )
    picker = host.screen
    await _wait(
        pilot,
        lambda: bool(_picker_rows(host)),
        lambda: f"the picker's first page: {_painted(host)}",
    )
    assert picker.focused is picker.query_one(
        "#library-note-folder-target-filter", Input
    )
    return picker


async def _choose(
    host, pilot, screen, outcomes, *, button_id: str, query: str, rows, total: str
) -> tuple[str, dict, bool, str]:
    """Open the picker, type ``query``, wait for ``rows`` and ``total``, Down + Enter.

    Returns the mutation the choice ran.
    """
    ran = len(outcomes)
    picker = await _open_picker(host, pilot, button_id)
    await pilot.press(*query)
    # TASK-50078: "stud" lists the same rows as "study". Until the list answers
    # all of ``query``, Down only asks for it and Enter may choose nothing.
    await _wait(
        pilot,
        lambda: (
            picker._shown_query == query
            and _picker_rows(host) == rows
            and total in _painted(host)
        ),
        lambda: (
            f"the list narrowed to {rows} ({total}) for {query!r}: "
            f"{_picker_rows(host)} for {picker._shown_query!r} "
            f"{_painted(host)}"
        ),
    )
    await pilot.press("down")
    # Focus moves in a later callback; until then Enter still goes to the filter.
    await _wait(
        pilot,
        lambda: picker.focused is picker._rows()[0],
        lambda: f"Down to focus the first folder ({picker.focused!r})",
    )
    await pilot.press("enter")
    await _wait(pilot, lambda: host.screen is screen, "the picker to choose")
    await _wait(pilot, lambda: len(outcomes) > ran, "the chosen mutation to run")
    return outcomes[-1]


@pytest.mark.parametrize(
    "pending_layout", [False, True], ids=["settled", "pending-layout"]
)
async def test_move_note_picker_offers_nested_folders_on_a_fresh_visit_and_narrows_by_typing(
    tmp_path, monkeypatch, pending_layout
) -> None:
    """AC#4: every active folder at any depth, a named title, type-to-filter."""
    host, tree = _mounted(tmp_path)
    note_id = tree.profile.note_id
    presses: dict[Button.Pressed, tuple[Button, int]] = {}

    def observe_move(message) -> None:
        if (
            isinstance(message, Button.Pressed)
            and message.button.id == "library-notes-placement-move"
            and message not in presses
        ):
            presses[message] = (message.button, message.button.region.x)

    async with host.run_test(
        size=SIZE, message_hook=observe_move if pending_layout else None
    ) as pilot:
        screen = await _notes_collapsed(host, pilot)
        outcomes = _record_mutations(screen, monkeypatch)
        await _leave_text_fields(screen, pilot)

        # g, then Down to the unfiled "Ideas inbox"; Enter opens it, which
        # selects its placement for the list's Move note action.
        await pilot.press("g")
        for _ in range(8):
            await pilot.pause()
            if getattr(screen.focused, "note_id", "") == note_id:
                break
            await pilot.press("down")
        assert getattr(screen.focused, "note_id", "") == note_id, screen.focused
        await pilot.press("enter")
        await _wait(
            pilot,
            lambda: (
                screen._library_note_session.snapshot is not None
                and screen._library_note_session.snapshot.note_id == note_id
            ),
            "the note to open",
        )
        before = _memberships(tmp_path)

        if pending_layout:
            await _wait(
                pilot,
                lambda: (
                    bool(screen.query("#library-notes-placement-move"))
                    and not screen.query_one("#library-notes-placement-move").disabled
                    and screen.query_one("#library-notes-placement-move").region.area
                    > 0
                ),
                "the Move control before arming pending layout",
            )
            armed: dict[Button, int] = {}

            def arm(button: Button) -> int:
                """Queue one layout frame for ``button``; return the x it ends at."""
                if button not in armed:
                    # A nonzero region can still precede a queued layout frame.
                    previous_region = button.region
                    button.styles.offset = (2, 0)
                    assert button.region == previous_region
                    armed[button] = previous_region.x + 2
                return armed[button]

            presses.clear()
            try:
                # TASK-50078: armed inside the wait. A Notes list repaint can
                # replace the button while the wait runs, and a button armed out
                # here was then waited for after it had gone.
                await _open_picker(
                    host, pilot, "#library-notes-placement-move", expected_x=arm
                )
                # Read the originating press before the modal can retire the button.
                assert list(presses.values()) == list(armed.items())[-1:]
            finally:
                for button in armed:
                    button.styles.offset = None
        else:
            await _open_picker(host, pilot, "#library-notes-placement-move")
        # Nested under COLLAPSED parents the tree never loaded.
        nested = ("Projects / Thesis", "Projects / App launch", "Study / Japanese")
        await _wait(
            pilot,
            # TASK-48721: the total repaints in place, while the rows mounted
            # before it still wait for their layout, so wait for their paint too.
            lambda: (
                _picker_rows(host) == ALL_FOLDERS
                and all(text in _painted(host) for text in ("5 folders", *nested))
            ),
            lambda: (
                f"every folder with its total: {_picker_rows(host)} {_painted(host)}"
            ),
        )
        painted = _painted(host)
        assert 'Move "Ideas inbox" to…' in painted, painted
        for path in nested:
            assert path in painted, f"{path!r} is not painted: {painted}"
        assert not screen._notes_state.tree_expanded_ids

        # Review focus: Escape asks for no mutation at all, and every
        # placement in the database is exactly as it was.
        await pilot.press("escape")
        await _wait(pilot, lambda: host.screen is screen, "the picker to close")
        await pilot.pause(0.3)
        assert outcomes == []
        assert _memberships(tmp_path) == before

        # Add to folder reads the same all-folders page and names the note
        # (fix round 1: the title and the nested rows had no pin).
        await _open_picker(host, pilot, "#library-notes-placement-add")
        await _wait(
            pilot,
            lambda: _picker_rows(host) == ALL_FOLDERS and "5 folders" in _painted(host),
            lambda: f"Add to folder's rows: {_picker_rows(host)} {_painted(host)}",
        )
        assert 'Add "Ideas inbox" to folder…' in _painted(host), _painted(host)
        await pilot.press("escape")
        await _wait(pilot, lambda: host.screen is screen, "Add to folder to close")
        await pilot.pause(0.3)
        assert outcomes == []
        assert _memberships(tmp_path) == before

        operation, asked, ok, notice = await _choose(
            host,
            pilot,
            screen,
            outcomes,
            button_id="#library-notes-placement-move",
            query="thes",
            rows=["Projects / Thesis"],
            total="1 folder",
        )
        assert (operation, asked["destination_folder_id"], ok, notice) == (
            "move_placement",
            tree.ids["/Projects/Thesis"],
            True,
            UPDATED,
        ), outcomes
        # One choice, one mutation: nothing else was asked for.
        assert len(outcomes) == 1, outcomes
        # Exactly one placement added -- the note in Thesis -- and nothing else
        # written (the move's source is Unfiled, so nothing is detached).
        assert _memberships(tmp_path) == sorted(
            [*before, (note_id, tree.ids["/Projects/Thesis"])]
        )


async def test_moving_a_folder_into_a_collapsed_folder_shows_the_destinations_notes(
    tmp_path, monkeypatch
) -> None:
    """AC#7: the destination lists its own notes AND the moved folder, unasked."""
    host, tree = _mounted(tmp_path)
    async with host.run_test(size=SIZE) as pilot:
        screen = await _notes_collapsed(host, pilot)
        outcomes = _record_mutations(screen, monkeypatch)

        projects = next(
            row
            for row in screen.query(".library-notes-folder-row").results(Button)
            if getattr(row, "folder_id", "") == tree.ids["/Projects"]
        )
        await pilot.click(projects)
        await _wait(
            pilot,
            lambda: bool(screen.query("#library-notes-folder-move")),
            "the folder toolbar's Move folder",
        )
        await _open_picker(host, pilot, "#library-notes-folder-move")
        # A folder cannot move into itself or beneath itself.
        await _wait(
            pilot,
            lambda: (
                _picker_rows(host) == ["Top level", "Study", "Study / Japanese"]
                and "2 folders" in _painted(host)
            ),
            lambda: f"Projects' subtree left out: {_picker_rows(host)}",
        )
        assert 'Move folder "Projects" to…' in _painted(host)
        await pilot.press("escape")
        await _wait(pilot, lambda: host.screen is screen, "the picker to close")
        assert outcomes == []

        operation, asked, ok, notice = await _choose(
            host,
            pilot,
            screen,
            outcomes,
            button_id="#library-notes-folder-move",
            query="study",
            rows=["Study", "Study / Japanese"],
            total="2 folders",
        )
        assert (operation, asked["parent_id"], ok, notice) == (
            "move_folder",
            tree.ids["/Study"],
            True,
            UPDATED,
        ), outcomes
        # One choice, one mutation: nothing else was asked for.
        assert len(outcomes) == 1, outcomes

        def destination_lists_its_contents() -> bool:
            # TASK-48721: after the move, Study's folders and its notes reload in
            # two workers, and either can paint first ("Loading folders…" holds
            # the other's place), so wait for both.
            _, study, below = _painted_list(host, screen).partition("▾ Study")
            return bool(study) and all(
                row in below for row in ("Projects", *STUDY_NOTES)
            )

        await _wait(
            pilot,
            destination_lists_its_contents,
            lambda: (
                "Projects and Study's own notes under ▾ Study after the move: "
                f"{_painted_list(host, screen)}"
            ),
        )
        painted = _painted_list(host, screen)
        study = painted.index("▾ Study")
        assert painted.index("Projects", study) > study, painted
        for title in STUDY_NOTES:
            assert painted.index(title) > study, painted
