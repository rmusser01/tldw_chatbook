"""An owed Notes tree reload survives a Folder files visit (TASK-34000.30).

Follow-up (b) of the TASK-34000.30 re-verification: a visit refresh that a
running Notes mutation held back is owed to the interlock's release. When
that release lands while Folder files owns the canvas, the debt used to be
cleared without a reload, so returning to Library notes showed the
pre-visit tree.

- The first test boots the production app on Library (the shared Folder
  files harness), with unlinked Folder files, the real release and the real
  "Library notes" switch, and checks the debt is paid exactly once.
- The second seeds two Database notes and puts the user on the second note
  row by real keys. A note is added while Folder files owns the canvas. It
  checks that the paid reload shows that note and that the user's row is
  focused again: the browse receipt still lands after the reload.
"""

from __future__ import annotations

import pytest
from textual.widgets import Button

import Tests.UI._optional_module_stubs  # noqa: F401
from Tests.UI.test_library_file_notes_workspace import (
    LibraryHarness,
    _build_test_app,
    _production_workspace_context,
    _seed_conversations,
    _two_conversations,
    _two_notes,
    _wait_for_library_shell,
    _wait_until,
)
from tldw_chatbook.Library.library_shell_state import LIBRARY_ROW_BROWSE_NOTES
from tldw_chatbook.Notes.file_notes_replica import FileNotesReplica
from tldw_chatbook.UI.Screens.library_screen import LibraryScreen
from tldw_chatbook.Widgets.Library.library_file_notes_workspace import (
    LibraryFileNotesWorkspace,
)

pytestmark = [pytest.mark.asyncio, pytest.mark.bootstrap_profile]


async def test_returning_from_folder_files_pays_an_owed_tree_reload_once(
    monkeypatch,
) -> None:
    """RED on dev: the release erased the debt, so no reload ever runs.

    No focus check here: this harness switches sources with ``Button.press()``
    and never focuses anything in the empty Database list, so the return
    lands focus on nothing with or without a debt (measured). The second
    test checks where focus lands.
    """
    replica = FileNotesReplica(":memory:")
    workspace = LibraryFileNotesWorkspace(root=None, replica=replica)
    try:
        async with _production_workspace_context(workspace, size=(160, 45)) as pilot:
            screen = pilot.app.screen
            controller = screen._notes_controller
            assert screen._file_notes_active()
            # A visit refresh held back by a running Notes mutation ...
            screen._notes_state.mutation_in_flight = True
            controller._tree_reload_owed = True
            # ... and the mutation settles while Folder files owns the canvas.
            screen._release_library_notes_mutation()

            loads: list[int] = []
            real_load = screen._request_library_notes_tree_initial_load

            def counted_load() -> None:
                loads.append(1)
                real_load()

            monkeypatch.setattr(
                screen, "_request_library_notes_tree_initial_load", counted_load
            )
            epoch_before = screen._notes_state.tree_topology_epoch
            screen.query_one("#library-notes-source-database", Button).press()
            await _wait_until(
                pilot,
                lambda: screen._notes_state.source == "database" and bool(loads),
                "returning to Library notes never paid the owed tree reload",
            )
            await pilot.pause()
            assert loads == [1]
            assert controller._tree_reload_owed is False
            assert screen._notes_state.tree_topology_epoch > epoch_before
    finally:
        await workspace.shutdown()
        replica.close()


def _note_row(screen: LibraryScreen, note_id: str):
    return next(
        (
            row
            for row in screen.query(".library-notes-row")
            if getattr(row, "note_id", None) == note_id
        ),
        None,
    )


async def test_the_paid_reload_shows_the_new_note_and_refocuses_the_users_row(
    monkeypatch,
) -> None:
    """The paid reload shows the change, and the user's row is focused again.

    RED on dev: the debt was erased, so the note added during the visit
    never shows. Guard for the order of the return: the reload runs after
    the browse receipt's restore. When it ran before it, its canvas sync
    captured focus while focus was on nothing and replayed the navigator's
    fallback, the filter. That landing voided the receipt's restore guard,
    so focus stayed on the filter and the user's row was lost.
    """
    app = _build_test_app()
    _seed_conversations(app, _two_conversations(), notes=_two_notes())
    replica = FileNotesReplica(":memory:")
    workspace = LibraryFileNotesWorkspace(root=None, replica=replica)
    screen = LibraryScreen(app, file_notes_workspace_factory=lambda: workspace)
    try:
        async with LibraryHarness(app, screen=screen).run_test(size=(160, 45)) as pilot:
            await _wait_for_library_shell(screen, pilot)
            await screen._select_library_rail_row(LIBRARY_ROW_BROWSE_NOTES)
            await _wait_until(
                pilot,
                lambda: _note_row(screen, "n-2") is not None
                and screen.focused is not None,
                "the Database list never settled with both note rows",
            )
            # The user walks to the second note row by keyboard: the filter,
            # then Down past the Unfiled row and the first note.
            assert await pilot.click("#library-notes-filter")
            await _wait_until(
                pilot,
                lambda: getattr(screen.focused, "id", "") == "library-notes-filter",
                f"the filter never took focus: {screen.focused!r}",
            )
            for _ in range(4):
                if screen.focused is _note_row(screen, "n-2"):
                    break
                previous = screen.focused
                await pilot.press("down")
                await _wait_until(
                    pilot,
                    lambda previous=previous: screen.focused is not previous,
                    f"Down did not move focus from {previous!r}",
                )
            assert screen.focused is _note_row(screen, "n-2"), screen.focused

            assert await pilot.click("#library-notes-source-files")
            await _wait_until(
                pilot,
                lambda: screen._file_notes_active() and workspace.is_mounted,
                "Folder files never took the canvas",
            )
            # A note written elsewhere while a Notes mutation held back the
            # visit refresh; the mutation settles under Folder files.
            service = app.notes_scope_service
            service.notes = (
                *service.notes,
                {
                    "id": "n-3",
                    "title": "Added during the visit",
                    "content": "charlie",
                    "last_modified": "2026-07-08T09:00:00+00:00",
                    "version": 1,
                    "keywords": [],
                },
            )
            controller = screen._notes_controller
            screen._notes_state.mutation_in_flight = True
            controller._tree_reload_owed = True
            screen._release_library_notes_mutation()
            assert _note_row(screen, "n-3") is None

            loads: list[int] = []
            real_load = screen._request_library_notes_tree_initial_load

            def counted_load() -> None:
                loads.append(1)
                real_load()

            monkeypatch.setattr(
                screen, "_request_library_notes_tree_initial_load", counted_load
            )
            assert await pilot.click("#library-notes-source-database")
            await _wait_until(
                pilot,
                lambda: _note_row(screen, "n-3") is not None,
                "the note added during the Folder files visit never showed",
            )
            await _wait_until(
                pilot,
                lambda: screen.focused is not None
                and screen.focused is _note_row(screen, "n-2"),
                f"the paid reload lost the user's note row: {screen.focused!r}",
            )
            # Settled: still there one beat later, and paid exactly once.
            await pilot.pause(0.1)
            assert screen.focused is _note_row(screen, "n-2"), screen.focused
            assert loads == [1]
            assert controller._tree_reload_owed is False
    finally:
        await workspace.shutdown()
        replica.close()
