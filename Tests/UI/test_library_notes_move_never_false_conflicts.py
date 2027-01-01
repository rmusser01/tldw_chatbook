"""A genuine folder conflict names itself and offers Refresh; a delete
leaves nothing selected for Move note.

TASK-34000.28 (N-24), review notes-library-ux-review-2026-10-02: the verifier
saw 4 of 7 Move note operations fail with "That folder changed elsewhere —
refresh and try aga…" (truncated, no Refresh control) and nothing written,
and after a delete Move note and Add to folder stayed enabled.

The real ``LibraryScreen`` with the production stylesheet over a real
ChaChaNotes database (9 folders, 30 notes, 10 of them unfiled) whose folders
and placements are created through ``LocalNoteFolderRepository``. Every
claim is a real press, typed keys in the folder picker, and what the user
then sees (painted text), plus the database read back through a second
connection. The ten-move run (AC#5) is in ``..._extended.py`` beside this
file: about 3 s a move does not fit this lane.
"""

from __future__ import annotations

import asyncio
import contextlib
import sqlite3
import time
from dataclasses import replace
from types import SimpleNamespace
from uuid import uuid4

import pytest
from textual import events
from textual._context import active_message_pump
from textual.widgets import Button, Input, TextArea

import tldw_chatbook.Notes.note_folder_repository as folder_repository_module
from Tests.UI.app_factory import _build_test_app
from Tests.UI.library_notes_bulk_support import notes_settled
from Tests.UI.library_quit_guard_support import (
    SIZE,
    _NotesProfile,
    _open_notes,
    _open_notes_settled,
    _until,
)
from Tests.UI.test_library_notes_trash_pages_and_purges import (
    _mounted as _mounted_with_trash,
    _settled_on,
)
from Tests.UI.test_library_shell import (
    LIBRARY_TEST_SIZE,
    _FakeSkillsScopeService,
    LibraryGlobalKeyProductionCSSHarness,
    LibraryProductionCSSHarness,
    _active_library_screen,
    _build_test_app as _build_shell_app,
    _hold_notes_placements,
    _seed_conversations,
    _start_a_waiting_notes_entry,
    _two_conversations,
    _two_media_items,
    _two_notes,
    _wait_for_library_shell,
    _wait_for_notes_entry_focus_landing,
    _wait_for_selector,
)
from tldw_chatbook.Library.library_note_import_state import NoteImportPhase
from tldw_chatbook.Library.library_notes_state import LibraryNotesFocusIdentity
from tldw_chatbook.Library.library_notes_tree_paging import NotesBranchKey
from tldw_chatbook.Notes.file_notes_replica import FileNotesReplica
from tldw_chatbook.Notes.note_folder_repository import LocalNoteFolderRepository
from tldw_chatbook.Notes.note_import_execution_models import (
    ImportExecutionReceipt,
    ImportSessionState,
)
from tldw_chatbook.UI.Screens import library_screen as library_screen_module
from tldw_chatbook.UI.Screens.library_screen import LibraryScreen
from tldw_chatbook.Widgets.Library.library_canvas_sync import WaitingKeys, repaints
from tldw_chatbook.Widgets.Library.library_file_notes_workspace import (
    LibraryFileNotesWorkspace,
)
from tldw_chatbook.Widgets.Library.library_note_folder_dialog import (
    LibraryNoteFolderTargetDialog,
)
from tldw_chatbook.Widgets.adaptive_pane_shell import AdaptivePaneGrip
from tldw_chatbook.app_keep_alive import _exception_frames, retire_dead_pump

pytestmark = [pytest.mark.asyncio, pytest.mark.bootstrap_profile]

#: A behaviour wait: long enough for a slice load under CI contention, short
#: enough that a RED arm names its reason in seconds.
WAIT = 10.0

#: The success notice every move must end in.
UPDATED = "Folder organization updated."

#: The review's nine folders (path -> parent path), created in this order.
FOLDERS = (
    ("Journal", None),
    ("Meetings", None),
    ("Projects", None),
    ("App launch", "Projects"),
    ("Thesis", "Projects"),
    ("Recipes", None),
    ("Research", None),
    ("Study", None),
    ("Japanese", "Study"),
)

#: Two notes in each folder, three in Journal and in Meetings (20).
FILED = {
    "Journal": ("Journal day one", "Journal day two", "Journal day three"),
    "Meetings": ("Standup notes", "Retro notes", "Planning notes"),
    "Projects": ("Projects roadmap", "Projects budget"),
    "App launch": ("Launch checklist", "Launch press kit"),
    "Thesis": ("Thesis outline", "Thesis sources"),
    "Recipes": ("Pancakes", "Ramen"),
    "Research": ("Paper notes", "Reading queue"),
    "Study": ("Kanji drills", "Grammar sheet"),
    "Japanese": ("Hiragana", "Katakana"),
}

#: Eight more unfiled notes beside ``_NotesProfile``'s two (10 unfiled).
UNFILED = tuple(f"Loose note {index}" for index in range(1, 9))

#: Ten moves of ten different notes, Unfiled and foldered alternately:
#: ``(title, source folder or None, picker query, destination path)``. Each
#: foldered source is the previous move's destination, which the locator
#: has just expanded, so its rows are on screen without a further key.
MOVES = (
    ("Ideas inbox", None, "journ", "Journal"),
    ("Journal day one", "Journal", "meet", "Meetings"),
    ("Reading list", None, "recip", "Recipes"),
    ("Pancakes", "Recipes", "resea", "Research"),
    ("Loose note 1", None, "thes", "Projects / Thesis"),
    ("Thesis outline", "Thesis", "japan", "Study / Japanese"),
    ("Loose note 2", None, "launch", "Projects / App launch"),
    ("Launch checklist", "App launch", "journ", "Journal"),
    ("Loose note 3", None, "meet", "Meetings"),
    ("Standup notes", "Meetings", "recip", "Recipes"),
)


class _Profile:
    """The review's seeded power profile, cut to 9 folders and 30 notes."""

    def __init__(self, tmp_path) -> None:
        self.profile = _NotesProfile(tmp_path)
        db = self.profile.db
        repository = LocalNoteFolderRepository(db)
        self.folder_ids: dict[str, str] = {}
        for name, parent in FOLDERS:
            folder = repository.create_folder(
                name=name,
                parent_id=self.folder_ids[parent] if parent else None,
            )
            self.folder_ids[name] = folder.folder_id
        self.note_ids = {
            "Ideas inbox": self.profile.note_id,
            "Reading list": self.profile.other_id,
        }
        for title in UNFILED:
            self.note_ids[title] = db.add_note(title, f"{title} body")
        for folder, titles in FILED.items():
            for title in titles:
                note_id = db.add_note(title, f"{title} body")
                repository.attach_manual(
                    folder_id=self.folder_ids[folder], note_id=note_id
                )
                self.note_ids[title] = note_id
        assert len(self.note_ids) == 30


def _mounted(tmp_path) -> tuple[LibraryProductionCSSHarness, _Profile]:
    """The real Library hierarchy over the seeded profile, production CSS."""
    app = _build_test_app()
    # Notes owns this fixture; optional Skills filesystem startup is unrelated.
    app.skills_scope_service = _FakeSkillsScopeService(available=[])
    _seed_conversations(app, [])
    seeded = _Profile(tmp_path)
    app.chachanotes_db = seeded.profile.db
    app.notes_scope_service = seeded.profile.scope_service
    app.notes_service = seeded.profile.interop
    return LibraryProductionCSSHarness(app, screen=LibraryScreen(app)), seeded


def _placements(tmp_path) -> dict[str, set[str]]:
    """Every live note's folders, read through a second connection."""
    with sqlite3.connect(tmp_path / "notes.sqlite3") as connection:
        rows = connection.execute(
            "SELECT note_id, folder_id FROM note_folder_memberships WHERE deleted = 0"
        ).fetchall()
    placements: dict[str, set[str]] = {}
    for note_id, folder_id in rows:
        placements.setdefault(note_id, set()).add(folder_id)
    return placements


def _painted(host) -> str:
    return "\n".join(strip.text for strip in host.screen._compositor.render_strips())


def _picker_rows(host) -> list[str]:
    return [
        str(row.label)
        for row in host.screen.query(".library-note-folder-target-row").results(Button)
    ]


def _note_rows(screen) -> list[Button]:
    return list(screen.query(".library-notes-tree-note-row").results(Button))


async def _wait(pilot, predicate, what) -> None:
    """``_until`` with a message that may be a callable (read at raise time)."""
    try:
        await _until(pilot, predicate, "", timeout=WAIT)
    except AssertionError:
        raise AssertionError(
            f"timed out waiting for {what() if callable(what) else what}"
        ) from None


def _record_conflict_sites(monkeypatch) -> list[tuple[str, int | None, str]]:
    """Record every repository translation into ``FolderConflictError``.

    Wraps the three module-level translators the repository's mutations call
    (looked up by name at call time) and records the site plus the SQLite
    extended error code it saw, then re-raises exactly as before.
    """
    sites: list[tuple[str, int | None, str]] = []

    def sqlite_code(exc: BaseException) -> tuple[int | None, str]:
        pending: list[BaseException] = [exc]
        seen: set[int] = set()
        while pending:
            current = pending.pop()
            if id(current) in seen:
                continue
            seen.add(id(current))
            if isinstance(current, sqlite3.Error):
                return (
                    getattr(current, "sqlite_errorcode", None),
                    str(getattr(current, "sqlite_errorname", "")),
                )
            for link in (current.__cause__, current.__context__):
                if link is not None:
                    pending.append(link)
        return None, ""

    for name in (
        "_raise_mutation_operational_error",
        "_raise_wrapped_repository_error",
        "_raise_membership_integrity_error",
    ):
        real = getattr(folder_repository_module, name)

        def recorded(exc, *, _real=real, _name=name):
            code, code_name = sqlite_code(exc)
            sites.append((_name, code, code_name))
            return _real(exc)

        monkeypatch.setattr(folder_repository_module, name, recorded)
    return sites


def _record_mutations(screen, monkeypatch) -> list[tuple[str, dict, bool, str]]:
    """Record every folder mutation the screen runs, passing each through."""
    outcomes: list[tuple[str, dict, bool, str]] = []
    real = screen._execute_library_notes_tree_mutation

    async def recorded(operation, **payload):
        ok = await real(operation, **payload)
        asked = {key: value for key, value in payload.items() if key[0] != "_"}
        outcomes.append((operation, asked, ok, screen._notes_state.notice))
        return ok

    monkeypatch.setattr(screen, "_execute_library_notes_tree_mutation", recorded)
    return outcomes


async def _notes_ready(host, pilot) -> LibraryScreen:
    """Boot into Notes; wait until the root folders and Unfiled paint."""
    screen = _active_library_screen(host)
    await _wait_for_library_shell(screen, pilot)
    await _open_notes(screen, pilot)

    def settled() -> bool:
        folders = screen._notes_state.tree_branches.get(NotesBranchKey(None, "folders"))
        return (
            folders is not None
            and folders.freshness == "fresh"
            and not folders.loading
            and "▸ Journal" in _painted(host)
        )

    await _wait(pilot, settled, "the root folder rows")
    return screen


async def _press(pilot, host, screen, find, done, what, *, key="") -> None:
    """Press the button ``find()`` returns now, until ``done()`` holds.

    The previous move's tree reads land at no fixed moment, and the canvas
    recompose they cause can prune the pressed button before its ``Pressed``
    message is handled -- measured: the Move note instance read
    ``is_attached`` True at the press and False 2.5 s later with no picker,
    and the press was simply gone. So the CURRENT button is pressed again,
    but only once the one pressed is provably detached, nothing opened, and
    a further beat has passed for a press already on its way.

    ``key`` presses by that real key instead; ``find()`` then returns the
    button that holds focus.
    """
    deadline = time.monotonic() + WAIT
    pressed: Button | None = None
    while not done():
        if time.monotonic() > deadline:
            raise AssertionError(f"timed out waiting for {what()}")
        if pressed is None or not pressed.is_attached:
            if pressed is not None:
                # Detached with nothing done: one beat for a press already
                # on its way before pressing the button that replaced it.
                await pilot.pause(0.3)
                if done():
                    return
                assert host.screen is screen, f"a dialog opened: {host.screen!r}"
            button = find()
            if button is not None and button.is_attached:
                pressed = button
                if key:
                    await pilot.press(key)
                else:
                    button.press()
        await pilot.pause(0.02)


def _row_for(screen, note_id: str, folder_id: str | None) -> Button | None:
    for row in _note_rows(screen):
        if row.note_id == note_id and (row.folder_id or None) == folder_id:
            return row
    return None


async def _move(host, pilot, screen, outcomes, seeded, move) -> tuple:
    """One Move note: press the row, Move note, type, Down, Enter.

    Starts as soon as the source row is in the tree -- for a foldered note
    that is the row the previous move's locator just revealed -- and returns
    as soon as the mutation itself returns, never waiting for the tree's
    follow-up reads to settle.
    """
    title, source, query, destination = move
    note_id = seeded.note_ids[title]
    source_id = seeded.folder_ids[source] if source else None
    await _wait(
        pilot,
        lambda: _row_for(screen, note_id, source_id) is not None,
        lambda: f"{title!r}'s row in {source or 'Unfiled'}",
    )
    await _press(
        pilot,
        host,
        screen,
        lambda: _row_for(screen, note_id, source_id),
        lambda: (
            (selected := screen._selected_library_notes_tree_row()) is not None
            and selected.note_id == note_id
            and bool(screen.query("#library-notes-placement-move"))
            and not screen._library_notes_mutation_fenced()
        ),
        lambda: f"{title!r} selected with Move note offered",
    )
    return await _pick(
        host,
        pilot,
        screen,
        outcomes,
        opener="#library-notes-placement-move",
        query=query,
        destination=destination,
        what=title,
    )


async def _pick(
    host, pilot, screen, outcomes, *, opener, query, destination, what
) -> tuple:
    """Open the folder picker with ``opener``, type, Down, Enter.

    Returns the mutation the choice ran (``_record_mutations``' record).
    """
    ran = len(outcomes)
    await _press(
        pilot,
        host,
        screen,
        lambda: next(iter(screen.query(opener)), None),
        lambda: isinstance(host.screen, LibraryNoteFolderTargetDialog),
        lambda: f"the folder picker for {what!r}",
    )
    await _wait(
        pilot,
        lambda: bool(_picker_rows(host)),
        f"the folder picker's rows for {what!r}",
    )
    await pilot.press(*query)
    await _wait(
        pilot,
        lambda: (
            _picker_rows(host)[:1] == [destination]
            and host.screen._shown_query == query
        ),
        lambda: f"the list narrowed to {destination!r}: {_picker_rows(host)}",
    )
    await pilot.press("down", "enter")
    await _wait(pilot, lambda: host.screen is screen, "the picker to choose")
    await _wait(pilot, lambda: len(outcomes) > ran, f"{what!r}'s mutation to run")
    return outcomes[-1]


def _painted_text_of(host, widget) -> str:
    """What ``widget``'s region paints, its lines joined by single spaces."""
    strips = list(host.screen._compositor.render_strips())
    region = widget.region
    lines = [
        strips[y].crop(region.x, region.right).text.strip()
        for y in range(region.y, min(region.bottom, len(strips)))
    ]
    return " ".join(line for line in lines if line)


def _status_line(host, screen) -> str:
    matches = list(screen.query("#library-notes-status-row"))
    return _painted_text_of(host, matches[0]) if matches else ""


def _laid_out(screen, selector: str) -> bool:
    """``selector`` is on screen now, not merely mounted behind a hidden pane."""
    return any(
        widget.display and widget.region.area > 0 for widget in screen.query(selector)
    )


def _pointer_target_ready(screen, selector: str) -> bool:
    """Wait out the delete's final recompose and its stale compositor hit map."""
    canvases = list(screen.query("#library-notes-canvas"))
    buttons = list(screen.query(selector).results(Button))
    if not canvases or not buttons:
        return False
    canvas, button = canvases[0], buttons[0]
    if (
        not canvas.display
        or not canvas._children_ready
        or canvas._recompose_required
        or screen._library_notes_mutation_fenced()
        or not button.is_attached
        or not button.display
        or not button.region.area
    ):
        return False
    target, _offset = screen.get_widget_and_offset_at(*button.region.offset)
    return target is button


def _folder_row(screen, folder_id: str) -> Button | None:
    for row in screen.query(".library-notes-folder-row").results(Button):
        if getattr(row, "folder_id", "") == folder_id:
            return row
    return None


async def test_after_deleting_the_selected_note_move_and_add_act_on_nothing(
    tmp_path, monkeypatch
) -> None:
    """AC#6 (owner ruling on question 3): once the selected note is deleted,
    nothing stays selected, so Move note and Add to folder act on nothing --
    not on the neighbour the tree would otherwise have selected."""
    host, seeded = _mounted(tmp_path)
    async with host.run_test(size=SIZE) as pilot:
        screen = await _notes_ready(host, pilot)
        outcomes = _record_mutations(screen, monkeypatch)
        note_id = seeded.note_ids["Loose note 4"]
        await _press(
            pilot,
            host,
            screen,
            lambda: _row_for(screen, note_id, None),
            lambda: (
                screen._library_note_session.snapshot is not None
                and screen._library_note_session.snapshot.note_id == note_id
                and bool(screen.query("#library-note-context"))
            ),
            lambda: "'Loose note 4' open in the editor",
        )
        selected = screen._selected_library_notes_tree_row()
        assert selected is not None and selected.note_id == note_id

        for control, then in (
            ("#library-note-context", "#library-note-context-delete"),
            ("#library-note-context-delete", "#library-note-delete-confirm"),
        ):
            await _press(
                pilot,
                host,
                screen,
                lambda control=control: next(iter(screen.query(control)), None),
                lambda then=then: _laid_out(screen, then),
                lambda then=then, control=control: f"{then} after {control}",
            )
        await _press(
            pilot,
            host,
            screen,
            lambda: next(iter(screen.query("#library-note-delete-confirm")), None),
            lambda: "✓ deleted · Loose note 4" in _painted(host),
            lambda: f"the delete receipt: {_painted(host)}",
        )
        await _wait(
            pilot,
            lambda: (
                _row_for(screen, note_id, None) is None
                and "○ Move note" in _painted(host)
            ),
            lambda: f"the note gone and Move note withdrawn: {_painted(host)}",
        )

        assert screen._notes_state.tree_selected_placement_id == ""
        assert not list(screen.query(".library-notes-tree-note-row.is-selected"))
        painted = _painted(host)
        assert "○ Add to folder" in painted and "○ Move note" in painted, painted
        # The receipt can paint before the delete's Trash read rebuilds the canvas.
        await _wait(
            pilot,
            lambda: (
                not screen._library_notes_mutation_fenced()
                and (trash := screen._notes_state.trash) is not None
                and any(row.note_id == note_id for row in trash.rows)
            ),
            "the delete and its Trash publication to finish",
        )
        for control in (
            "#library-notes-placement-move",
            "#library-notes-placement-add",
        ):
            await _wait(
                pilot,
                lambda control=control: _pointer_target_ready(screen, control),
                lambda control=control: f"the settled pointer target for {control}",
            )
            button = screen.query_one(control, Button)
            assert button.disabled, control
            assert await pilot.click(control), control
            await pilot.pause(0.3)
            assert host.screen is screen, f"{control} opened {host.screen!r}"
        # The seam both buttons call refuses too, whatever the buttons say.
        screen._choose_library_notes_placement_target(move=True)
        screen._choose_library_notes_placement_target(move=False)
        await pilot.pause(0.3)
        assert host.screen is screen, host.screen
        assert outcomes == []


async def test_a_genuine_conflict_offers_a_working_refresh(
    tmp_path, monkeypatch
) -> None:
    """AC#6: a folder changed behind the tree -> the notice names it, in full,
    with a Refresh control; Refresh reloads the tree and clears the notice,
    and the same move then succeeds against the reloaded folder."""
    # The reload after Refresh is a real 30-note tree; give the entry the
    # same budget as every other wait here, so CI load cannot close its
    # window before the rows arrive.
    monkeypatch.setattr(
        library_screen_module, "LIBRARY_LIST_ENTRY_FOCUS_ARMED_SECONDS", WAIT
    )
    host, seeded = _mounted(tmp_path)
    recipes = seeded.folder_ids["Recipes"]
    async with host.run_test(size=SIZE) as pilot:
        screen = await _notes_ready(host, pilot)
        outcomes = _record_mutations(screen, monkeypatch)
        await _press(
            pilot,
            host,
            screen,
            lambda: _folder_row(screen, recipes),
            lambda: (
                (selected := screen._selected_library_notes_tree_row()) is not None
                and selected.folder_id == recipes
                and bool(screen.query("#library-notes-folder-move"))
            ),
            lambda: "Recipes selected with Move folder offered",
        )
        loaded_version = _folder_row(screen, recipes).folder_version
        # Behind the tree: another session changes Recipes.
        with sqlite3.connect(tmp_path / "notes.sqlite3") as connection:
            connection.execute(
                "UPDATE note_folders SET version = version + 1 WHERE id = ?",
                (recipes,),
            )

        _operation, asked, ok, _notice = await _pick(
            host,
            pilot,
            screen,
            outcomes,
            opener="#library-notes-folder-move",
            query="resea",
            destination="Research",
            what="Recipes",
        )
        assert (asked["expected_version"], ok) == (loaded_version, False), outcomes

        conflict = "This folder was changed elsewhere since the tree loaded."
        await _wait(
            pilot,
            lambda: (
                conflict in _status_line(host, screen)
                and "Refresh" in _status_line(host, screen)
            ),
            lambda: (
                f"the whole conflict sentence and Refresh: "
                f"{_status_line(host, screen)!r}"
            ),
        )
        assert "…" not in _status_line(host, screen)
        assert screen._notes_state.notice_refresh_offered is True

        # M5 (fix round 1): Refresh has a portable focus role. A background
        # canvas sync while it holds focus -- the real Trash reload here --
        # recomposes it, and focus returns to the NEW Refresh, not to the
        # filter fallback (measured on e9ec76b170: the filter).
        refresh = screen.query_one("#library-notes-notice-refresh", Button)
        screen.set_focus(refresh)
        await _wait(pilot, lambda: screen.focused is refresh, "Refresh focused")
        assert screen._library_notes_semantic_role(refresh) == "notice-refresh"
        trash = screen._notes_state.trash
        screen._refresh_library_notes_trash()
        await _wait(
            pilot,
            lambda: (
                screen._notes_state.trash is not trash
                and screen.focused is not None
                and screen.focused is not refresh
                and screen.focused.id == "library-notes-notice-refresh"
            ),
            lambda: f"focus kept on the recomposed Refresh: {screen.focused!r}",
        )
        assert (
            screen._library_notes_role_target(
                LibraryNotesFocusIdentity(
                    stage="notes",
                    region="navigator",
                    note_id=None,
                    semantic_role="notice-refresh",
                )
            )
            is screen.focused
        )

        # A real Enter on the focused Refresh, repeated on the recomposed one
        # if a late canvas sync pruned it before its press was handled.
        await _press(
            pilot,
            host,
            screen,
            lambda: (
                screen.focused
                if screen.focused is not None
                and screen.focused.id == "library-notes-notice-refresh"
                else None
            ),
            lambda: not screen._notes_state.notice,
            lambda: f"Refresh taken: {_status_line(host, screen)!r}",
            key="enter",
        )
        await _wait(
            pilot,
            lambda: (
                not screen._notes_state.notice
                and (row := _folder_row(screen, recipes)) is not None
                and row.folder_version == loaded_version + 1
            ),
            lambda: f"the tree reloaded: {_status_line(host, screen)!r}",
        )
        await _wait(
            pilot,
            lambda: (
                conflict not in _painted(host)
                and not screen.query("#library-notes-notice-refresh")
            ),
            lambda: f"the notice and Refresh gone: {_status_line(host, screen)!r}",
        )
        assert screen._notes_state.notice_refresh_offered is False

        # Where focus lands: Refresh starts a fresh visit, and the list-entry
        # focus it arms waits for the reloaded rows and lands on the first
        # note row (TASK-41129; it used to race the reload and take the
        # filter whenever no row had mounted yet). Waited on, never read
        # straight after a mount.
        def first_note_row():
            rows = list(screen.query(".library-notes-row"))
            return rows[0] if rows else None

        # Refresh also reloads Trash. Reproduce a late result once the entry
        # has finished retrying, so a pending tick cannot mask a lost row.
        await _wait(
            pilot,
            lambda: (
                first_note_row() is not None
                and screen.focused is first_note_row()
                and screen._library_list_entry_focus_retry_timer is None
                and not any(
                    branch.loading
                    for branch in screen._notes_state.tree_branches.values()
                )
            ),
            lambda: (
                f"focus on the first note row after Refresh: "
                f"{getattr(screen.focused, 'id', screen.focused)!r}, rows="
                f"{len(screen.query('.library-notes-row'))}, pending="
                f"{screen._library_pending_list_entry_focus}"
            ),
        )
        assert screen._library_pending_list_entry_focus
        previous_row = screen.focused
        trash = screen._notes_state.trash
        screen._refresh_library_notes_trash()
        await _wait(
            pilot,
            lambda: (
                screen._notes_state.trash is not trash
                and not previous_row.is_attached
                and first_note_row() is not None
                and screen.focused is first_note_row()
            ),
            lambda: f"first row focused after the Trash repaint: {screen.focused!r}",
        )
        landed = screen.focused
        # And a real key still works on the recomposed screen: Tab moves on.
        await pilot.press("tab")
        await _wait(
            pilot,
            lambda: screen.focused is not None and screen.focused is not landed,
            lambda: f"Tab to move focus off the first row: {screen.focused!r}",
        )

        # The reloaded tree carries the new version: the same move now works.
        await _press(
            pilot,
            host,
            screen,
            lambda: _folder_row(screen, recipes),
            lambda: (
                (selected := screen._selected_library_notes_tree_row()) is not None
                and selected.folder_id == recipes
                and bool(screen.query("#library-notes-folder-move"))
            ),
            lambda: "Recipes selected again",
        )
        _operation, asked, ok, notice = await _pick(
            host,
            pilot,
            screen,
            outcomes,
            opener="#library-notes-folder-move",
            query="resea",
            destination="Research",
            what="Recipes",
        )
        assert (asked["expected_version"], ok, notice) == (
            loaded_version + 1,
            True,
            UPDATED,
        ), outcomes


async def test_new_note_keeps_focus_after_a_targeted_notes_refresh(tmp_path) -> None:
    """A completed background refresh preserves the user's real Tab to New."""
    host, _seeded = _mounted(tmp_path)
    async with host.run_test(size=SIZE) as pilot:
        screen = await _notes_ready(host, pilot)
        assert await pilot.click("#library-notes-filter")
        await _wait(
            pilot,
            lambda: screen.focused is screen.query_one("#library-notes-filter"),
            "filter focused",
        )
        await pilot.press("tab")
        await _wait(
            pilot,
            lambda: screen.focused is screen.query_one("#library-notes-new"),
            "Tab reaches New",
        )
        previous = screen.focused
        screen._refresh_library_notes_trash()
        await _wait(
            pilot,
            lambda: (
                not previous.is_attached
                and bool(screen.query("#library-notes-new"))
                and screen.focused is screen.query_one("#library-notes-new")
            ),
            lambda: f"New retains focus after its replacement: {screen.focused!r}",
        )


class _Host(LibraryGlobalKeyProductionCSSHarness):
    """``keys`` lists those the app has handed out, or the screen has kept back."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.keys: list[str] = []

    async def on_event(self, event) -> None:
        new = isinstance(event, events.Key) and not event.is_forwarded
        await super().on_event(event)
        if new:
            self.keys.append(event.key)


def _fake_notes_library(*, held: bool = False, notes=None):
    """Two notes (or ``notes``) and two media items over the shell's fake services.

    With ``held``, the Notes placements load waits while ``hold["on"]`` until
    ``release`` is set (TASK-41129's waiting entry).
    """
    app = _build_shell_app()
    _seed_conversations(
        app,
        _two_conversations(),
        notes=notes or _two_notes(),
        media=_two_media_items(),
    )
    hold, release = _hold_notes_placements(app) if held else (None, None)
    return _Host(app), hold, release


def _focus_is(screen, widget_id: str) -> bool:
    """Focus is on ``widget_id`` and Tab can reach it."""
    focused = screen.focused
    return (
        focused is not None
        and focused.id == widget_id
        and focused in screen.focus_chain
    )


async def test_view_imported_notes_lands_on_the_notes_page() -> None:
    """TASK-41504 AC#2: Import once's receipt action "View N imported notes"
    lands where TASK-41128's exits do (owner: "Library notes page/blank
    center"): the first note row, not the filter."""
    host, _hold, _release = _fake_notes_library()
    async with host.run_test(size=LIBRARY_TEST_SIZE) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        screen.query_one("#library-row-browse-notes").press()
        await _wait_for_notes_entry_focus_landing(screen, pilot)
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
        view = await _wait_for_selector(screen, pilot, "#note-import-view-notes")
        await pilot.click(view)
        await _wait_for_notes_entry_focus_landing(screen, pilot)
        await pilot.pause(0.5)
        assert _focus_is(screen, "library-notes-tree-note-1"), screen.focused


@pytest.mark.parametrize(
    ("act", "target", "expected"),
    [
        pytest.param(
            "tab",
            "library-notes-source-database",
            "library-notes-source-database",
            id="tab",
        ),
        pytest.param(
            "click",
            "library-browse-library-grip",
            "library-browse-library-grip",
            id="grip-click",
        ),
        # Out of scope, unchanged: TASK-34000.89 owns the rail search box,
        # which a sync still moves to the Notes rail row.
        pytest.param(
            "click", "library-search-input", "library-row-browse-notes", id="rail-search"
        ),
    ],
)
async def test_a_notes_canvas_sync_keeps_focus_on_a_control_outside_the_canvas(
    act, target, expected, monkeypatch
) -> None:
    """TASK-41600: the user's Tab or grip click during a waiting Notes entry
    keeps focus when the held rows arrive. The rows' canvas sync used to
    replay an identity with no role for these controls, which fell back to
    the Notes filter, although the control sits outside the repainted canvas
    and was never replaced."""
    monkeypatch.setattr(
        library_screen_module, "LIBRARY_LIST_ENTRY_FOCUS_ARMED_SECONDS", 10.0
    )
    host, hold, release = _fake_notes_library(held=True)
    async with host.run_test(size=LIBRARY_TEST_SIZE) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await _start_a_waiting_notes_entry(screen, pilot, "media-switch", hold)
        if act == "tab":
            await pilot.press("tab")
        else:
            await pilot.click(f"#{target}")
        await _wait(
            pilot,
            lambda: _focus_is(screen, target),
            lambda: f"{act} to land on {target}: {screen.focused!r}",
        )
        assert not screen._library_pending_list_entry_focus
        release.set()
        await _wait_for_selector(screen, pilot, ".library-notes-row")
        await pilot.pause(0.5)  # the rows' sync has restored by now
        assert _focus_is(screen, expected), f"after the rows: {screen.focused!r}"


async def test_a_click_while_a_notes_sync_repaints_keeps_its_target(monkeypatch) -> None:
    """Review r16fo-rev1: a click that lands while a Notes canvas sync is
    repainting keeps its target. The restore used to compare the widget
    focused when the sync began, so it replayed the old row's identity over
    the click. The click's focus half is done here exactly as Textual's
    MouseDown forwarding does it: ``get_focusable_widget_at``, then
    ``set_focus``.
    """
    host, _hold, _release = _fake_notes_library()
    async with host.run_test(size=LIBRARY_TEST_SIZE) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        screen.query_one("#library-row-browse-notes").press()
        await _wait_for_notes_entry_focus_landing(screen, pilot)
        await _wait(
            pilot,
            lambda: not screen._library_pending_list_entry_focus,
            "the entry window to close",
        )
        grip = screen.query_one("#library-browse-library-grip")
        restore = screen._restore_library_notes_after_targeted_sync

        def click_the_grip_then_restore(*args, **kwargs):
            region = grip.region
            screen.set_focus(screen.get_focusable_widget_at(region.x, region.y))
            return restore(*args, **kwargs)

        monkeypatch.setattr(
            screen,
            "_restore_library_notes_after_targeted_sync",
            click_the_grip_then_restore,
        )
        library_screen_module._sync_library_canvas(screen, "notes")
        await _wait(
            pilot,
            lambda: _focus_is(screen, "library-browse-library-grip"),
            lambda: f"the clicked grip to keep focus: {screen.focused!r}",
        )
        await pilot.pause(0.5)
        assert _focus_is(screen, "library-browse-library-grip"), screen.focused


NOTE_ROW = "library-notes-tree-note-1"
FILTER = "library-notes-filter"
RAIL_SEARCH = "library-search-input"
LOAD_MORE = "library-notes-tree-pager-root-placements-more"
BY_ID = "context-action:control"


def _hold_the_next_repaint(canvas, monkeypatch, moment: str):
    """Stop ``canvas``'s next repaint until ``release`` is set: before it
    starts (``"asked"``), between its old controls and its new ones
    (``"gone"``), or else with the new ones in and focus still to be put back."""
    reached, release = asyncio.Event(), asyncio.Event()

    async def wait() -> None:
        reached.set()
        # Bounded: a test that failed first must still be able to close the app.
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(release.wait(), 3 * WAIT)

    if moment in ("asked", "stuck"):
        canvas.call_later(wait)  # the repaint comes behind it
        return reached, release
    real = canvas.mount_all

    async def held(*args, **kwargs) -> None:
        monkeypatch.setattr(canvas, "mount_all", real)
        if moment != "gone":
            await real(*args, **kwargs)
        await wait()
        if moment == "gone":
            await real(*args, **kwargs)

    monkeypatch.setattr(canvas, "mount_all", held)
    return reached, release


async def _on_the_notes_list(host, pilot, row: str = NOTE_ROW):
    """Open Library ▸ Notes and wait until it has settled on its list."""
    screen = _active_library_screen(host)
    await _wait_for_library_shell(screen, pilot)
    screen.query_one("#library-row-browse-notes").press()
    await _wait(
        pilot,
        lambda: screen.query(f"#{row}")
        and not screen._library_pending_list_entry_focus
        and notes_settled(screen),
        "the list, and its entry window to close",
    )
    return screen


async def _soon(predicate, what: str) -> None:
    """``_wait`` without ``pilot``, which first waits for every widget's queue:
    here one is blocked, or has ended."""
    late = time.monotonic() + WAIT
    while not predicate():
        assert time.monotonic() < late, f"timed out waiting for {what}"
        await asyncio.sleep(0.01)


async def _send_input(host, screen, act: str, control=None, at=None) -> None:
    """Send one real key, or a click at ``at``, and let the app act on it.

    Through the driver: ``pilot`` waits for every widget's queue first, and a
    held repaint blocks its canvas's. Several keys with commas go at once.

    Five are not input. ``"next"`` is a Tab's action, and ``"up"`` a Tab that
    has come up to the app, where that action is still to run. ``"queued"`` is
    the second half of ``control.focus()``, which Textual does a moment later.
    ``"disable"`` turns off the focused control, which makes Textual move focus
    to a neighbour. ``"again"`` asks for another repaint.
    """
    before, sent = screen.focused, []
    host.keys.clear()
    if act == "next":
        screen.action_focus_next()
    elif act == "up":
        tab = events.Key("tab", None).set_sender(host)
        tab._set_forwarded()
        host.post_message(tab)
    elif act == "queued":
        screen.set_focus(control)
    elif act == "disable":
        before.disabled = True
    elif act == "again":
        library_screen_module._sync_library_canvas(screen, "notes")
    elif act == "click":
        sent = [
            kind(None, *at, 0, 0, 1, False, False, False, screen_x=at[0], screen_y=at[1])
            for kind in (events.MouseDown, events.MouseUp)
        ]
    else:
        characters = {"slash": "/", "space": " "}
        sent = [
            events.Key(key, characters.get(key, key if len(key) == 1 else None))
            for key in act.split(",")
        ]
    for event in sent:
        event.set_sender(host)
        host._driver.send_message(event)
    late = time.monotonic() + WAIT
    while len(host.keys) < len(sent) and screen.focused is before:
        await asyncio.sleep(0.01)
        assert time.monotonic() < late, f"{act!r} had no effect on {before!r}"
    for _ in range(30):  # a key may move focus a little later, or wait
        if screen.focused is not before:
            return
        await asyncio.sleep(0.01)


SCROLLED_AWAY = "a row scrolled out of view"
WITH_A_NOTE_OPEN = "Shift+Tab in the note pane"
#: Here the list is one row high, and the control to end on starts out of view.
SHORT_LIST = {"Tab below the fold", "a move, then asked again", SCROLLED_AWAY}

#: Where focus starts, what moves it, where it must end, and when the input
#: comes: with the repaint ``"asked"`` for and not started, or ``"mounted"`` and
#: focus not yet put back; ``"cleared"`` is the latter with nothing focused. The
#: last value is how many repaints follow each other.
NEWER_MOVES = {
    # As in PR 4461's CI run 51860832151.
    "a click in Notes": (NOTE_ROW, "click", FILTER, "asked", 1),
    "a click in the rail": (NOTE_ROW, "click", RAIL_SEARCH, "mounted", 1),
    "a click from the rail": (
        "library-row-browse-notes", "click", FILTER, "asked", 1,
    ),
    "the / key": (NOTE_ROW, "slash", FILTER, "mounted", 1),
    # The screen asked for the move just before, and the filter is gone by now.
    "the / key on its way": (NOTE_ROW, "queued", FILTER, "mounted", 1),
    "F6": (NOTE_ROW, "f6", RAIL_SEARCH, "mounted", 1),
    # Tab goes on from the control the repaint removed, not from the pane grip
    # Textual parked focus on.
    "Tab": ("library-notes-new", "tab", "library-notes-sort", "mounted", 1),
    # The repaint started while it was on its way up.
    "Tab on its way": ("library-notes-new", "up", "library-notes-sort", "mounted", 1),
    # For 2 s after a list is entered the app takes focus off that grip.
    "Tab with nothing focused": (NOTE_ROW, "tab", LOAD_MORE, "cleared", 1),
    # The second repaint starts with focus still parked.
    "Tab over two repaints": (NOTE_ROW, "tab", LOAD_MORE, "mounted", 2),
    # Export and New folder have no focus role.
    "Shift+Tab without a role": (
        "library-notes-folder-new", "shift+tab", "library-notes-export", "mounted", 1,
    ),
    # Every key waits, or the next one would overtake Tab.
    "Tab, then /": ("library-notes-new", "tab slash", FILTER, "mounted", 1),
    "Tab, then a click": (
        "library-notes-new", "tab click", RAIL_SEARCH, "mounted", 1,
    ),
    # The canvas has its own restore for "Load more".
    "a click off Load more": (LOAD_MORE, "click", FILTER, "asked", 1),
    # The list goes back to where it was scrolled, but must show the control.
    "Tab below the fold": (NOTE_ROW, "next", LOAD_MORE, "asked", 1),
    # Both requests restore, the older one last and with the older offset.
    "a move, then asked again": (LOAD_MORE, "queued again", NOTE_ROW, "asked", 1),
    # Not a move: nobody chose the neighbour Textual picks. Dev had this right.
    "a control turned off": (
        "library-notes-new", "disable", "library-notes-new", "asked", 1,
    ),
    # Nor is this. A control without a role lost focus to the filter.
    "no input": ("library-notes-export", "", "library-notes-export", "mounted", 1),
    # Nor this, with two requests again. The user scrolled with the wheel.
    SCROLLED_AWAY: (NOTE_ROW, "again", NOTE_ROW, "asked", 1),
    # The other canvas. Shift+Tab goes from its first control to its last.
    WITH_A_NOTE_OPEN: (
        "library-note-back", "shift+tab", "library-note-body", "mounted", 1,
    ),
}


async def test_a_newer_click_or_key_beats_an_older_repaints_restore(monkeypatch) -> None:
    """TASK-49587: a Notes repaint puts focus back where it was when the
    repaint removed it, not where it was when the repaint was asked for. The
    latter undid the user's click or key in between."""
    monkeypatch.setattr(library_screen_module, "LIBRARY_NOTES_TREE_PAGE_SIZE", 1)
    host, _hold, _release = _fake_notes_library()
    async with host.run_test(size=LIBRARY_TEST_SIZE) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        screen.query_one("#library-row-browse-notes").press()
        await _wait(
            pilot,
            lambda: screen.query(f"#{LOAD_MORE}")
            and not screen._library_pending_list_entry_focus
            and notes_settled(screen),
            "the list, and its entry window to close",
        )
        canvas = screen.query_one("#library-notes-canvas")
        lost = {}
        for case, (start, acts, target, moment, repaints) in NEWER_MOVES.items():
            if case in SHORT_LIST:
                rows = screen.query_one("#library-notes-list").region.height
                canvas.styles.max_height = canvas.region.height - rows + 1
            if case == WITH_A_NOTE_OPEN:
                screen.query_one(f"#{NOTE_ROW}").press()
                await _until(
                    pilot,
                    lambda: screen.query("#library-note-body") and notes_settled(screen),
                    "the note to open",
                    timeout=3 * WAIT,  # the first editor in a process is slow
                )
                canvas = screen.query_one("#library-note-work-pane")
            screen.set_focus(screen.query_one(f"#{start}"))
            await pilot.pause()
            assert _focus_is(screen, start), f"{case}: starts on {screen.focused!r}"
            if case == SCROLLED_AWAY:
                screen.query_one("#library-notes-list").scroll_end(animate=False)
                await pilot.pause()
            offset = screen.query_one("#library-notes-list").scroll_offset
            control = screen.query_one(f"#{target}")
            at = control.region.center
            hidden = not screen.can_view_entire(control)
            assert hidden == (case in SHORT_LIST), case
            release = asyncio.Event()
            for _ in range(repaints):
                reached, release_next = _hold_the_next_repaint(
                    canvas, monkeypatch, moment
                )
                library_screen_module._sync_library_canvas(screen, "notes")
                release.set()
                await asyncio.wait_for(reached.wait(), WAIT)
                release = release_next
            if moment == "cleared":
                screen.set_focus(None)
            for act in acts.split():
                await _send_input(host, screen, act, control, at)
            release.set()
            await _wait(pilot, lambda: notes_settled(screen), f"{case}: the repaint")
            await pilot.pause(0.3)
            now = screen.query_one("#library-notes-list").scroll_offset
            if not _focus_is(screen, target):
                lost[case] = getattr(screen.focused, "id", None)
            elif case == SCROLLED_AWAY:
                if now != offset:
                    lost[case] = f"the list went from {offset} to {now}"
            elif not screen.can_view_entire(screen.focused):
                lost[case] = f"{target}, out of view"
            canvas.styles.max_height = None
        assert not lost, f"focus went elsewhere after: {lost}"


RAIL_ROW = "library-row-browse-notes"
#: Keys typed during one repaint: where focus starts and what the filter holds
#: (``|`` is its cursor), the keys, the same afterwards, and when they come.
KEYS_IN_A_ROW = {
    # Focus came back with all the text selected, so a letter replaced it.
    "letters in the filter": (FILTER, "al|", "p h", FILTER, "alph|", "mounted"),
    "a letter at the cursor": (FILTER, "a|l", "x", FILTER, "ax|l", "mounted"),
    "Backspace": (FILTER, "al|", "backspace x", FILTER, "ax|", "mounted"),
    # The old filter would take them, and the new one be made without them.
    "letters just before": (FILTER, "al|", "p h", FILTER, "alph|", "asked"),
    "letters the old filter still has to type": (
        FILTER, "al|", "p h", FILTER, "alph|", "handed out",
    ),
    # The canvas puts focus back itself if no follow-up did.
    "the canvas's own repaint": (FILTER, "al|", "p h", FILTER, "alph|", "own"),
    # The screen gets to the letter only when focus is back in the filter.
    "a busy screen": (FILTER, "al|", "p h", FILTER, "alph|", "busy"),
    # Each key goes to where the one before it has moved focus. An "n" that is
    # not for the filter makes a new note.
    "/, then text": (NOTE_ROW, "|", "slash n e w", FILTER, "new|", "mounted"),
    "Down three times": (
        NOTE_ROW, "|", "down down down", "library-notes-tree-note-4", "|", "mounted",
    ),
    "Tab, then Enter": (
        "library-notes-new", "|", "tab enter", "library-notes-sort-newest", "|",
        "mounted",
    ),
    "marking two rows": (
        NOTE_ROW, "|", "space down space", "library-notes-tree-note-2", "|", "mounted",
    ),
    # All at once, as when the app was busy: no repaint is on its way here.
    "Down three times at once": (
        NOTE_ROW, "|", "down down down", "library-notes-tree-note-4", "|", "at once",
    ),
    "/, then text at once": (NOTE_ROW, "|", "slash n e w", FILTER, "new|", "at once"),
    # These need a control of the list, wherever focus is.
    "/ from the rail": (RAIL_ROW, "|", "slash", FILTER, "|", "gone"),
    "F6 from the rail": (RAIL_ROW, "|", "f6", FILTER, "|", "gone"),
    # The Tab acts when the repaint is done, and New gets the Enter. This comes
    # last, because it leaves the list.
    "Tab before it is asked for, then Enter": (
        FILTER, "|", "tab enter", "library-notes-create-blank", "|", "stuck",
    ),
}


async def test_keys_typed_during_a_notes_repaint_act_in_order(monkeypatch) -> None:
    """TASK-49587: the keys that wait for a repaint do what they would have
    done without it, one after the other."""
    notes = [
        {**_two_notes()[0], "id": f"n-{number}", "title": f"Note {number}"}
        for number in range(1, 5)
    ]
    host, _hold, _release = _fake_notes_library(notes=notes)
    async with host.run_test(size=LIBRARY_TEST_SIZE) as pilot:
        screen = await _on_the_notes_list(host, pilot, "library-notes-tree-note-4")
        canvas = screen.query_one("#library-notes-canvas")

        listing = screen._notes_state

        async def press(selector: str, done) -> None:
            screen.query_one(selector).press()
            await _wait(pilot, lambda: done() and notes_settled(screen), selector)

        def state() -> tuple:
            box = screen.query_one(f"#{FILTER}")
            at = box.cursor_position
            return (
                getattr(screen.focused, "id", None), f"{box.value[:at]}|{box.value[at:]}",
            )

        wrong = {}
        for case, (start, before, keys, target, after, moment) in KEYS_IN_A_ROW.items():
            marking = case == "marking two rows"
            if marking:
                await press("#library-notes-select-toggle", lambda: listing.select_mode)
            box = screen.query_one(f"#{FILTER}")
            box.value = before.replace("|", "")
            box.cursor_position = before.index("|")
            screen.set_focus(screen.query_one(f"#{start}"), from_app_focus=True)
            await pilot.pause()
            assert state() == (start, before), f"{case}: starts at {state()}"
            release = asyncio.Event()
            if moment == "at once":
                keys = keys.replace(" ", ",")
            else:
                reached, release = _hold_the_next_repaint(canvas, monkeypatch, moment)
                if moment == "handed out":  # but not typed yet
                    for letter in keys.split():
                        screen.focused._forward_event(events.Key(letter, letter))
                    keys = ""
                elif moment == "stuck":  # the first key, behind the repaint
                    await asyncio.wait_for(reached.wait(), WAIT)
                    first, keys = keys.split(maxsplit=1)
                    await _send_input(host, screen, first)
                if moment == "own":
                    canvas.refresh(recompose=True)
                else:
                    library_screen_module._sync_library_canvas(screen, "notes")
                await asyncio.wait_for(reached.wait(), WAIT)
            free = asyncio.Event()
            if moment == "busy":
                screen.call_later(free.wait)
            for key in keys.split():
                await _send_input(host, screen, key)
            release.set()
            if moment == "busy":
                await _soon(lambda: _focus_is(screen, start), "the restore")
            free.set()
            # Not only the repaint: the last key can ask for another one.
            with contextlib.suppress(AssertionError):
                await _until(
                    pilot,
                    lambda: notes_settled(screen) and state() == (target, after),
                    "the keys",
                    timeout=3,
                )
            await pilot.pause(0.5)
            await _wait(pilot, lambda: notes_settled(screen), f"{case}: the repaint")
            if state() != (target, after):
                wrong[case] = state()
            if marking:
                if listing.row_selection.ordered_ids != ("n-1", "n-2"):
                    wrong[case] = listing.row_selection.ordered_ids
                await press(
                    "#library-notes-select-toggle", lambda: not listing.select_mode
                )
            if listing.sort_choices_visible:
                await press(
                    "#library-notes-sort", lambda: not listing.sort_choices_visible
                )
        assert not wrong, f"focus, and the filter, after: {wrong}"


async def test_a_key_on_its_way_when_a_click_or_a_repaint_comes(monkeypatch) -> None:
    """TASK-49587, second review: the screen is busy, so a key that the app has
    handed out has not acted yet. A click drops it, and what is typed after the
    click does not wait. If a repaint starts now, the key waits and is not lost,
    but it is still for the control that it was typed on."""
    host, _hold, _release = _fake_notes_library()
    async with host.run_test(size=LIBRARY_TEST_SIZE) as pilot:
        screen = await _on_the_notes_list(host, pilot)

        @contextlib.asynccontextmanager
        async def on_its_way(key: str, control: str):
            screen.set_focus(screen.query_one(f"#{control}"))
            await pilot.pause()
            free = asyncio.Event()
            screen.call_later(free.wait)
            try:
                await _send_input(host, screen, key)
                yield
            finally:
                free.set()

        box = screen.query_one(f"#{FILTER}")
        async with on_its_way("tab", "library-notes-new"):
            await _send_input(host, screen, "click", box, box.region.center)
            for letter in "abc":
                await _send_input(host, screen, letter)
            await _soon(lambda: box.value == "abc", "the letters")
        await pilot.pause(0.5)
        # Tab would have moved on from the box.
        assert _focus_is(screen, FILTER) and screen.focused.value == "abc"

        canvas = screen.query_one("#library-notes-canvas")
        for typed_on, moves_to in (
            (FILTER, NOTE_ROW),
            ("library-notes-new", NOTE_ROW),
            ("library-notes-new", "library-notes-new"),
        ):
            async with on_its_way("enter", typed_on):
                screen.set_focus(screen.query_one(f"#{moves_to}"))
                reached, release = _hold_the_next_repaint(
                    canvas, monkeypatch, "mounted"
                )
                library_screen_module._sync_library_canvas(screen, "notes")
                await asyncio.wait_for(reached.wait(), WAIT)
            await _soon(lambda: screen._waiting_keys._keys, "Enter to come up")
            release.set()
            await _soon(lambda: _focus_is(screen, moves_to), "the restore")
            await pilot.pause(0.5)
            # Enter was not for the note that has focus now.
            assert screen._notes_state.view == "list" or typed_on == moves_to
        assert screen.query("#library-notes-create-blank")

        # And with no repaint in the way when the key has come up.
        await _send_input(host, screen, "escape")
        await _wait(pilot, lambda: screen.query(f"#{NOTE_ROW}"), "the list")
        await _wait(pilot, lambda: notes_settled(screen), "the list to settle")
        async with on_its_way("enter", "library-notes-new"):
            screen.set_focus(screen.query_one(f"#{NOTE_ROW}"))
        await pilot.pause(0.5)
        assert _focus_is(screen, NOTE_ROW) and screen._notes_state.view == "list"


async def test_a_second_press_on_load_more_does_not_close_a_pane(monkeypatch) -> None:
    """TASK-49587, second review: "Load more" parks focus on the Library grip
    until its rows are there. A second Enter or Space pressed that grip, which
    closed the pane and saved that."""
    notes = [
        {**_two_notes()[0], "id": f"n-{number}", "title": f"Note {number}"}
        for number in range(1, 5)
    ]
    saved = []

    async def save(self, *preference, **_kwargs) -> None:
        saved.append(preference)

    monkeypatch.setattr(LibraryScreen, "_persist_library_reader_preference", save)
    monkeypatch.setattr(library_screen_module, "LIBRARY_NOTES_TREE_PAGE_SIZE", 1)
    host, hold, loaded = _fake_notes_library(held=True, notes=notes)
    async with host.run_test(size=LIBRARY_TEST_SIZE) as pilot:
        screen = await _on_the_notes_list(host, pilot, LOAD_MORE)
        canvas = screen.query_one("#library-notes-canvas")
        hold["on"] = True
        # During the repaint, and right after it while the rows still load.
        for number, (second, during) in enumerate(
            (("enter", True), ("space", True), ("enter", False)), 2
        ):
            row = f"library-notes-tree-note-{number}"
            screen.set_focus(screen.query_one(f"#{LOAD_MORE}"))
            await pilot.pause()
            loaded.clear()
            reached, release = _hold_the_next_repaint(canvas, monkeypatch, "mounted")
            await _send_input(host, screen, "enter")
            await asyncio.wait_for(reached.wait(), WAIT)
            if not during:
                release.set()
                while canvas.recompose_in_flight:
                    await asyncio.sleep(0)
            await _send_input(host, screen, second)
            release.set()
            loaded.set()
            await _wait(
                pilot,
                lambda: screen.query(f"#{row}") and notes_settled(screen),
                "the next row",
            )
            await pilot.pause(0.5)
            assert not saved, second
            # Focus goes to the new row, and the second key does nothing there.
            assert _focus_is(screen, row) and screen._notes_state.view == "list"


async def test_keys_right_after_leaving_a_note_go_on_from_its_row(
    tmp_path, monkeypatch
) -> None:
    """TASK-49587, third review: after Escape, focus was parked on a pane's grip
    until the list had been read again. Down did nothing there, and Enter closed
    the pane and saved that. A folder opened meanwhile stays open."""
    plain, seeded = _mounted(tmp_path)
    host, saved = _Host(plain.app_instance, screen=LibraryScreen(plain.app_instance)), []

    async def save(self, *preference, **_kwargs) -> None:
        saved.append(preference)

    monkeypatch.setattr(LibraryScreen, "_persist_library_reader_preference", save)
    async with host.run_test(size=LIBRARY_TEST_SIZE) as pilot:
        screen = await _notes_ready(host, pilot)
        await _wait(
            pilot, lambda: _note_rows(screen) and notes_settled(screen), "the notes"
        )
        first, second, *_ = [row.note_id for row in _note_rows(screen)]
        journal, state = seeded.folder_ids["Journal"], screen._notes_state

        def shows(note_id: str) -> bool:
            return (
                state.selected_note_id == note_id
                and _laid_out(screen, "#library-note-body")
                and notes_settled(screen)
            )

        _row_for(screen, first, None).press()
        await _wait(pilot, lambda: shows(first), "the first note")
        _folder_row(screen, journal).press()
        await _wait(
            pilot,
            lambda: journal in state.tree_expanded_ids and notes_settled(screen),
            "the folder to open",
        )
        screen.set_focus(screen.query_one("#library-note-body"))
        await pilot.pause()
        never = asyncio.Event().wait
        monkeypatch.setattr(screen, "_list_local_source_snapshot", never)
        for key in ("escape", "down", "enter"):
            await _send_input(host, screen, key)
        await _wait(
            pilot, lambda: shows(second), lambda: f"the next note: {screen.focused!r}"
        )
        assert not saved
        assert journal in state.tree_expanded_ids


@pytest.mark.parametrize("left", ["escape", "enter", "click"])
async def test_leaving_a_note_in_a_small_window_lands_on_its_row(
    tmp_path, left
) -> None:
    """TASK-49587: the list takes the whole window there, and the layout puts
    focus on its filter. That is not the user's move."""
    plain, _seeded = _mounted(tmp_path)
    host = _Host(plain.app_instance, screen=LibraryScreen(plain.app_instance))
    async with host.run_test(size=(60, 52)) as pilot:
        screen = await _notes_ready(host, pilot)
        await _wait(
            pilot, lambda: _note_rows(screen) and notes_settled(screen), "the notes"
        )
        row = _note_rows(screen)[-1]
        screen.set_focus(row)
        await pilot.press("enter")
        await _wait(
            pilot,
            lambda: (
                _laid_out(screen, "#library-note-body")
                and screen._notes_state.selected_note_id == row.note_id
                and notes_settled(screen)
            ),
            "the note",
        )
        if left == "click":
            assert await pilot.click("#library-note-back")
        else:
            back = "#library-note-body" if left == "escape" else "#library-note-back"
            screen.set_focus(screen.query_one(back))
            await pilot.press(left)
        await _wait(
            pilot,
            lambda: screen._notes_state.view == "list" and notes_settled(screen),
            "the list",
        )
        assert getattr(screen.focused, "note_id", None) == row.note_id, screen.focused


@pytest.mark.parametrize("opened", ["from the list", "elsewhere"])
@pytest.mark.parametrize("clicked", ["library-notes-filter", "library-search-input"])
@pytest.mark.parametrize("saving", [False, True])
@pytest.mark.parametrize("asked", ["escape", "back"])
async def test_a_click_right_after_leaving_a_note_keeps_the_focus(
    tmp_path, monkeypatch, asked, saving, clicked, opened
) -> None:
    """TASK-49587, fifth review: focus went back to the note's row, at once or
    when the list had been read again, and what was typed was lost. Escape with
    focus on another control still goes to the row."""
    plain, _seeded = _mounted(tmp_path)
    host = _Host(plain.app_instance, screen=LibraryScreen(plain.app_instance))

    async def save(self, *_preference, **_kwargs) -> None:
        """The panes that are open are not saved."""

    monkeypatch.setattr(LibraryScreen, "_persist_library_reader_preference", save)
    async with host.run_test(size=(235, 52)) as pilot:
        screen = await _notes_ready(host, pilot)
        await _wait(
            pilot, lambda: _note_rows(screen) and notes_settled(screen), "the notes"
        )
        note_id, state = _note_rows(screen)[0].note_id, screen._notes_state

        async def open_note() -> None:
            _row_for(screen, note_id, None).press()
            await _wait(
                pilot,
                lambda: (
                    state.selected_note_id == note_id
                    and _laid_out(screen, "#library-note-body")
                    and notes_settled(screen)
                ),
                "the note",
            )

        def click(selector: str) -> list[events.MouseEvent]:
            x, y = screen.query_one(selector).region.center
            return [
                kind(None, x, y, 0, 0, 1, False, False, False, screen_x=x, screen_y=y)
                for kind in (events.MouseDown, events.MouseUp)
            ]

        def send(*sent: events.Event) -> None:
            for event in sent:
                host._driver.send_message(event.set_sender(host))

        def listed() -> bool:
            return (
                state.view == "list"
                and not state.pending_focus_waits_for_snapshot
                and notes_settled(screen)
            )

        await open_note()
        if clicked == "library-search-input":
            screen.query_one("#library-browse-library-grip").press()
        await _wait(pilot, lambda: _laid_out(screen, f"#{clicked}"), "the control")
        if opened == "elsewhere":  # by a link, for example
            state.browse_return_receipt = None
        screen.set_focus(screen.query_one("#library-note-body"))
        flush = screen._flush_library_note_save
        started, saved = asyncio.Event(), asyncio.Event()

        async def slow_flush():
            started.set()
            await asyncio.wait_for(saved.wait(), WAIT)
            return await flush()

        if saving:
            monkeypatch.setattr(screen, "_flush_library_note_save", slow_flush)
        leave = (
            [events.Key("escape", None)]
            if asked == "escape"
            else click("#library-note-back")
        )
        typed = [*click(f"#{clicked}"), *(events.Key(key, key) for key in "zq")]
        rows, set_focus = [], screen.set_focus

        def watched(widget, *args, **kwargs) -> None:
            if getattr(widget, "note_id", None):
                rows.append(widget)
            set_focus(widget, *args, **kwargs)

        monkeypatch.setattr(screen, "set_focus", watched)
        if saving:
            send(*leave)
            await asyncio.wait_for(started.wait(), WAIT)
            send(*typed)
            if asked == "back":  # Escape keeps the app's queue busy until then
                box = screen.query_one(f"#{clicked}")
                await _soon(lambda: box.value == "zq", "the click and the letters")
            saved.set()
        else:  # all at once: the click acts before the note starts to close
            send(*leave, *typed)
        await _wait(pilot, listed, "the list")
        box = screen.query_one(f"#{clicked}")
        assert screen.focused is box and box.value == "zq", repr(screen.focused)
        assert not rows, "a note's row had focus for a moment"

        if clicked == "library-search-input" and asked == "escape" and not saving:
            await open_note()
            screen.set_focus(box)
            await pilot.pause()
            send(events.Key("escape", None))
            await _wait(pilot, listed, "the list again")
            assert screen.focused is _row_for(screen, note_id, None)


@pytest.mark.parametrize("dies", ["library-notes-new", "library-notes-canvas"])
async def test_an_error_in_a_handler_leaves_the_keyboard_alive(dies) -> None:
    """TASK-49587, second review: an error that the app survives ends the queue
    of a widget, which still takes callbacks but never runs them. If a key was
    in there, or waited for a repaint of that widget, all later ones waited for
    good: the keyboard was dead on every Library page."""
    host, _hold, _release = _fake_notes_library()
    errors = []

    def survive(error: Exception) -> None:
        errors.append(str(error))
        retire_dead_pump(host, active_message_pump.get(), _exception_frames(error))

    def fail() -> None:
        raise RuntimeError("planned")

    host._handle_exception = survive  # as the app does outside of tests
    async with host.run_test(size=LIBRARY_TEST_SIZE) as pilot:
        screen = await _on_the_notes_list(host, pilot)
        screen.set_focus(screen.query_one("#library-notes-new"))
        await pilot.pause()
        widget, free = screen.query_one(f"#{dies}"), asyncio.Event()
        widget.call_later(free.wait)
        widget.call_later(fail)
        if dies == "library-notes-canvas":
            widget.refresh(recompose=True)
        await _send_input(host, screen, "tab")
        free.set()
        await _soon(lambda: not widget.is_attached, f"{dies} to go")
        await asyncio.sleep(0.5)
        before = screen.focused
        await _send_input(host, screen, "tab")
        await _soon(lambda: screen.focused is not before, "Tab to work")
        assert errors == ["planned"]


async def test_enter_twice_during_a_notes_repaint_does_one_thing(
    tmp_path, monkeypatch
) -> None:
    """TASK-49587, review of PR 4483: a second Enter waited for the repaint that
    the first one caused, and then acted on whatever had focus by then. It added
    a line to the note just opened, pressed Undo after a delete, and restored
    the next note of the Trash."""
    plain, seed = _mounted_with_trash(tmp_path, 3)
    app = plain.app_instance
    host = _Host(app, screen=LibraryScreen(app))
    async with host.run_test(size=SIZE) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await _open_notes_settled(screen, pilot)
        await _until(pilot, lambda: notes_settled(screen), "the list")

        async def press_twice(control, canvas, keys, shows=lambda: True) -> None:
            """Press the first of ``keys`` on ``control``, and the others during
            the repaint of ``canvas`` that ``shows`` what the first one did."""
            pane = screen.query_one(canvas)
            screen.set_focus(screen.query_one(control))
            await pilot.pause()
            reached, release = _hold_the_next_repaint(pane, monkeypatch, "mounted")
            first, *others = keys.split()
            await _send_input(host, screen, first)
            await asyncio.wait_for(reached.wait(), WAIT)
            while not shows():
                following, release_next = _hold_the_next_repaint(
                    pane, monkeypatch, "mounted"
                )
                release.set()
                reached, release = following, release_next
                await asyncio.wait_for(reached.wait(), WAIT)
            for key in others:
                await _send_input(host, screen, key)
            release.set()

        async def press_on_note(note_id: str, keys: str) -> None:
            row = next(
                row
                for row in screen.query(".library-notes-tree-note-row")
                if row.note_id == note_id
            )
            await press_twice(f"#{row.id}", "#library-note-work-pane", keys)

        async def open_note(note_id: str, keys: str) -> tuple[str, str]:
            """Its title and its text, with what ``keys`` typed into it."""
            await press_on_note(note_id, keys)
            title = seed.profile.note(note_id)["title"]
            await _until(
                pilot,
                lambda: _focus_is(screen, "library-note-body")
                and screen.query_one("#library-note-title").value == title
                and notes_settled(screen),
                "the note",
                timeout=3 * WAIT,  # the first editor in a process is slow
            )
            await pilot.pause(0.3)
            return title, screen.focused.text

        # Open a note. What was typed at the list is not for the note.
        note_id, other_id = seed.profile.note_id, seed.profile.other_id
        for opened, keys in (
            (other_id, "enter slash f o o"),
            (other_id, "enter n backspace"),
        ):
            title, text = await open_note(opened, keys)
            assert text == seed.profile.note(opened)["content"], keys
        # Escape does the same from the list and from the note: it goes back.
        await press_on_note(note_id, "enter escape")
        await _until(
            pilot,
            lambda: screen._notes_state.view == "list" and notes_settled(screen),
            "the list again",
        )
        title, text = await open_note(note_id, "enter enter h i")
        assert text == seed.profile.note(note_id)["content"]

        # Delete it. Focus ends on Undo.
        screen.query_one("#library-note-context").press()
        await _until(
            pilot, lambda: _laid_out(screen, "#library-note-context-delete"), "Info"
        )
        screen.query_one("#library-note-context-delete").press()
        await _until(
            pilot, lambda: _focus_is(screen, "library-note-delete-cancel"), "the question"
        )
        await press_twice(
            "#library-note-delete-confirm",
            "#library-notes-canvas",
            "enter enter",
            lambda: screen.query("#library-notes-delete-undo")
            and not screen._library_notes_mutation_fenced(),
        )
        await _settled_on(
            pilot,
            host,
            screen,
            lambda: notes_settled(screen)
            and _focus_is(screen, "library-notes-delete-undo"),
            lambda: f"the deleted note's Undo: {screen.focused!r}",
        )
        assert title in seed.deleted()

        # Restore it from the Trash, where the next note takes its place.
        await pilot.click("#library-notes-trash-open")
        top = "library-notes-trash-restore-0"

        def top_note() -> str:
            return next((row.note_id for row in screen.query(f"#{top}")), "")

        await _settled_on(
            pilot,
            host,
            screen,
            lambda: _focus_is(screen, top) and top_note() == note_id,
            lambda: f"the Trash: {screen.focused!r}",
        )
        await press_twice(
            f"#{top}",
            "#library-notes-canvas",
            "r r",
            lambda: top_note() != note_id and not screen._library_notes_mutation_fenced(),
        )
        await _settled_on(
            pilot, host, screen, lambda: _focus_is(screen, top), "the next row"
        )
        await pilot.pause(0.3)
        still_deleted = {"Deleted 01", "Deleted 02", "Deleted 03"}
        assert seed.deleted() == still_deleted

        # x asks first. The Enter after it was for the question, which takes a
        # moment to open, not for Restore.
        library_screen_module._sync_library_canvas(screen, "notes")
        reached, release = _hold_the_next_repaint(
            screen.query_one("#library-notes-canvas"), monkeypatch, "mounted"
        )
        await asyncio.wait_for(reached.wait(), WAIT)
        for key in ("x", "enter"):
            await _send_input(host, screen, key)
        release.set()
        await _until(pilot, lambda: host.screen is not screen, "the question")
        await pilot.pause(0.3)
        assert seed.deleted() == still_deleted

        # In the app it waits for a deletion plan, with focus still on Restore.
        host.screen.dismiss(False)
        await _settled_on(
            pilot, host, screen, lambda: _focus_is(screen, top), "the row again"
        )
        asked, ready = asyncio.Event(), asyncio.Event()

        async def plan(*_note, **_server) -> None:
            asked.set()
            await ready.wait()

        app.server_sync_service = SimpleNamespace(prepare_library_note_purge=plan)
        app.chachanotes_db = seed.profile.db
        await _send_input(host, screen, "x")
        await asyncio.wait_for(asked.wait(), WAIT)
        await _send_input(host, screen, "enter")
        await pilot.pause(0.3)
        assert seed.deleted() == still_deleted
        # Another row can be restored meanwhile.
        other = screen.query_one("#library-notes-trash-restore-1")
        still_deleted.remove(other.note_title)
        other.press()
        # The Restore repaints once more after it has let go of the notes.
        await _settled_on(
            pilot,
            host,
            screen,
            lambda: seed.deleted() == still_deleted and notes_settled(screen),
            "the other row's note",
        )
        ready.set()
        await _until(pilot, lambda: host.screen is not screen, "the question")
        # A press can also arrive when the question is already open.
        screen.query_one(f"#{top}").press()
        await pilot.pause(0.5)
        assert seed.deleted() == still_deleted


async def _on_a_grip(screen) -> None:
    """Wait until focus is on a pane grip, no repaint is on its way, and the key
    before has taken effect: what is typed then does not wait."""
    late = time.monotonic() + WAIT
    waiting = screen._waiting_keys
    while True:
        canvases = screen.query("#library-notes-canvas, #library-note-work-pane")
        state = (
            screen.focused,
            [canvas.id for canvas in canvases if repaints(canvas)],
            waiting._sent,
            list(waiting._keys),
        )
        if isinstance(state[0], AdaptivePaneGrip) and not any(state[1:]):
            return
        assert time.monotonic() < late, f"no key-ready grip: {state}"
        await asyncio.sleep(0.01)


@contextlib.asynccontextmanager
async def _notes_with_a_held_change(tmp_path, monkeypatch, size=SIZE):
    """Notes over a real database, where a new or restored note stops halfway.

    Yields what the tests use. While ``held.on``, the note is in the database but
    the screen hears of it only after ``held.release``. ``held.saved`` lists the
    pane settings that were to be saved.
    """
    held = SimpleNamespace(release=asyncio.Event(), saved=[], on=False)
    call = LibraryScreen._run_library_service_call

    async def halfway(service, *args, **kwargs):
        result = await call(service, *args, **kwargs)
        name = getattr(service, "__name__", "")
        if held.on and name in ("save_note", "restore_note"):
            await held.release.wait()
        return result

    async def save(self, *preference, **_kwargs) -> None:
        held.saved.append(preference)

    monkeypatch.setattr(
        LibraryScreen, "_run_library_service_call", staticmethod(halfway)
    )
    monkeypatch.setattr(LibraryScreen, "_persist_library_reader_preference", save)
    plain, held.seed = _mounted_with_trash(tmp_path, 1)
    host = _Host(plain.app_instance, screen=LibraryScreen(plain.app_instance))
    async with host.run_test(size=size) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await _open_notes_settled(screen, pilot)
        await _until(pilot, lambda: notes_settled(screen), "the list")
        yield host, pilot, screen, held
        held.release.set()


async def _delete_a_note(host, pilot, screen, held) -> None:
    """Delete a note in its editor. Focus ends on Undo."""
    row = next(
        row
        for row in screen.query(".library-notes-tree-note-row")
        if row.note_id == held.seed.profile.other_id
    )
    row.press()
    await _until(
        pilot,
        lambda: _focus_is(screen, "library-note-body") and notes_settled(screen),
        "the note",
        timeout=3 * WAIT,  # the first editor in a process is slow
    )
    screen.query_one("#library-note-context").press()
    await _until(
        pilot, lambda: _laid_out(screen, "#library-note-context-delete"), "Info"
    )
    screen.query_one("#library-note-context-delete").press()
    await _until(
        pilot, lambda: _focus_is(screen, "library-note-delete-cancel"), "the question"
    )
    screen.query_one("#library-note-delete-confirm").press()
    await _settled_on(
        pilot,
        host,
        screen,
        lambda: _focus_is(screen, "library-notes-delete-undo"),
        lambda: f"Undo: {screen.focused!r}",
    )


@pytest.mark.parametrize(
    ("typed", "size"),
    [(typed, SIZE) for typed in ("enter", "space", "i", "slash", "h,i,n,t", "n,i")]
    # Here the list closes for the New note page, and the layout moves focus.
    + [("enter", (80, 24)), ("space", (80, 24))],
)
async def test_a_key_right_after_n_closes_no_pane_and_runs_no_command(
    tmp_path, monkeypatch, typed, size
) -> None:
    """TASK-51367: until the new note's title has focus, it can be parked on the
    Library pane's grip with no repaint on its way. Enter closed that pane, and
    that was saved. ``i`` opened Import media, and ``/`` went to the filter."""
    async with _notes_with_a_held_change(tmp_path, monkeypatch, size) as parts:
        host, pilot, screen, held = parts
        preferences = screen._notes_state.reader_preferences
        before = len(held.seed.profile.rows())
        held.on = True
        if not typed.startswith("n,"):  # else all of it is typed at once
            await _send_input(host, screen, "n")
            await _on_a_grip(screen)
        await _send_input(host, screen, typed)
        await pilot.pause(0.3)
        assert not held.saved
        # Nor anything else. A repaint of something else can come in between.
        await _on_a_grip(screen)
        held.on = False
        held.release.set()
        await _until(
            pilot,
            lambda: _focus_is(screen, "library-note-title") and notes_settled(screen),
            f"the title: {screen.focused!r}",
            timeout=3 * WAIT,
        )
        await pilot.pause(0.3)
        assert not held.saved
        assert screen._notes_state.reader_preferences == preferences
        assert _focus_is(screen, "library-note-title")
        assert screen._notes_state.filter == ""
        assert screen._library_selected_row_id == "browse-notes"
        assert len(held.seed.profile.rows()) == before + 1


@pytest.mark.parametrize("typed", ["enter", "space", "enter,enter"])
async def test_a_key_right_after_undo_closes_no_pane(
    tmp_path, monkeypatch, typed
) -> None:
    """TASK-51367: the same after Undo for a deleted note, until its row has
    focus: a second Enter on Undo closed the Library pane."""
    async with _notes_with_a_held_change(tmp_path, monkeypatch) as parts:
        host, pilot, screen, held = parts
        await _delete_a_note(host, pilot, screen, held)
        held.on = True
        await _send_input(host, screen, "enter")
        await _on_a_grip(screen)
        await _send_input(host, screen, typed)
        await pilot.pause(0.3)
        assert not held.saved
        # Nor anything else. A repaint of something else can come in between.
        await _on_a_grip(screen)
        held.on = False
        held.release.set()
        note_id = held.seed.profile.other_id
        await _settled_on(
            pilot,
            host,
            screen,
            lambda: getattr(screen.focused, "note_id", None) == note_id,
            lambda: f"the note's row: {screen.focused!r}",
        )
        assert not held.saved
        assert screen._notes_state.reader_layout.library_open
        assert screen._notes_state.view == "list"


@pytest.mark.parametrize("saving", [False, True])
async def test_a_pane_grip_the_user_chose_takes_enter_and_space(
    tmp_path, monkeypatch, saving
) -> None:
    """TASK-51367: only a grip that nobody chose ignores Enter. One that the user
    clicked or tabbed to works, also while a new note is still being saved."""
    async with _notes_with_a_held_change(tmp_path, monkeypatch) as parts:
        host, pilot, screen, held = parts
        grip = screen.query_one("#library-browse-library-grip")
        if saving:
            held.on = True
            await _send_input(host, screen, "n")
            await _on_a_grip(screen)
            assert screen.focused is grip

        async def toggles(act: str, open_after: bool) -> None:
            count = len(held.saved)
            # Textual's button takes no press for 0.2 s after the one before.
            await _soon(lambda: not grip.has_class("-active"), "the flash to end")
            if act == "click":
                assert await pilot.click(f"#{grip.id}")
            else:
                await _send_input(host, screen, act)
            await _until(
                pilot,
                lambda: screen._notes_state.reader_layout.library_open is open_after
                and len(held.saved) == count + 1,
                f"{act} to toggle the pane",
            )
            await pilot.pause()

        await toggles("click", False)
        await toggles("enter", True)  # focus goes into the pane
        chain = screen.focus_chain
        screen.set_focus(chain[chain.index(grip) - 1])
        await pilot.pause()
        await _send_input(host, screen, "tab")
        assert screen.focused is grip
        await toggles("space", False)
        await toggles("space", True)


def test_a_grip_that_keeps_its_focus_works_again_after_a_moment() -> None:
    """TASK-51367: if focus stays on a grip nobody chose, Enter is not dead for
    good. The second starts when nothing runs any more, not before."""
    grip = AdaptivePaneGrip(
        "library", open=True, pane_label="Library", destination_class="grip"
    )
    work = SimpleNamespace(group="library_note_mutation", is_finished=False)
    screen = SimpleNamespace(
        focused=grip,
        focus_place=object(),
        workers=[work],
        _library_notes_workflow_active=lambda: True,
        _notes_state=SimpleNamespace(create_running=False),
    )
    waiting = WaitingKeys(screen)

    def ignored(key: str, at: float) -> bool:
        event = events.Key(key, " " if key == "space" else None)
        event.time = at
        return waiting._comes_too_early(event)

    assert ignored("enter", 10.0)
    assert ignored("space", 15.0), "still running"
    work.is_finished = True
    assert ignored("enter", 15.1) and ignored("enter", 16.0)
    assert not ignored("tab", 16.0) and not ignored("n", 16.0), "not a press"
    assert not ignored("enter", 16.2)
    screen.focus_place = object()  # focus was elsewhere, and is parked again
    assert ignored("enter", 20.0)
    screen._library_notes_workflow_active = lambda: False
    assert not ignored("enter", 20.1), "the panes of other pages"
    screen._library_notes_workflow_active = lambda: True
    screen.focus_place = grip
    assert not ignored("enter", 20.1), "chosen"


#: The control the repaint was asked on, the one focus was last put on, what the
#: latter's successor does, the captured identity, and the one to restore (its
#: last item: does the list scroll there).
FOLLOWED = {
    # Nobody moved: what the capture says, unless it caught no role.
    "nobody moved": ("it", "gone", "on", ("notes", "old"), ("notes", "old", 7, False)),
    "asked for while parked": (
        "it", "gone", "on", ("notes", ""), ("notes", "new", 7, False),
    ),
    "no role, not replaced": (
        "it", "here, no role", "on", ("notes", ""), ("notes", "", 7, False),
    ),
    "no focus yet": ("it", None, "on", ("notes", ""), ("notes", "", 7, False)),
    # Nor here: a newer request's restore just gave focus to its successor.
    "its successor": (
        "its old self", "here", "on", ("notes", "old"), ("notes", "old", 7, False),
    ),
    "its successor, no role": (
        "its old self, no role", "here, no role", "on",
        ("notes", ""), ("notes", BY_ID, 7, False),
    ),
    # Moved, and the old scroll offset may hide the control.
    "moved": ("another", "gone", "on", ("notes", "old"), ("notes", "new", 7, True)),
    "moved, no roles": (
        "another, no role", "gone, no role", "on",
        ("notes", ""), ("notes", BY_ID, 7, True),
    ),
    # By then an action's own follow-up has put focus elsewhere.
    "moved, and on": (
        "another", "gone", "left", ("notes", "old"), ("notes", "new", 7, False),
    ),
    # The rail's scroll offset must not be applied to the list.
    "moved from the rail": (
        "another", "gone", "on", ("rail", "old"), ("notes", "new", None, True),
    ),
    # Still there, on any pane: found by its id.
    "moved, not replaced": (
        "another", "here", "on", ("notes", "old"), ("notes", BY_ID, 7, True),
    ),
    # Its successor is off: a restore there would leave focus on the grip.
    "moved, turned off": (
        "another", "gone", "off", ("notes", "old"), ("notes", "old", 7, False),
    ),
    # A row that a closed folder hides: back to the one before.
    "moved, no successor": (
        "another", "gone", "none", ("notes", "old"), ("notes", "old", 7, False),
    ),
}


@pytest.mark.parametrize(
    ("asked_on", "place", "target", "asked", "expected"),
    FOLLOWED.values(),
    ids=FOLLOWED,
)
async def test_the_identity_a_notes_repaint_restores(
    asked_on, place, target, asked, expected
) -> None:
    """TASK-49587: which control ``follow_notes_focus`` names, and whether it
    scrolls there."""
    from tldw_chatbook.Widgets.Library.library_canvas_sync import follow_notes_focus

    def widget(role, attached=False, id="control"):
        return SimpleNamespace(id=id, role=role, is_attached=attached, note_id=None)

    scrolled, later = [], []
    here = bool(place) and place.startswith("here")
    control = place and widget("" if "no role" in place else "new", here)
    successor = target != "none" and SimpleNamespace(
        focusable=target != "off", scroll_visible=lambda **how: scrolled.append(how)
    )
    screen = SimpleNamespace(
        focus_place={
            "it": control,
            "its old self": widget("new"),
            "its old self, no role": widget(""),
            "another": widget("old"),
            "another, no role": widget("", id="other"),
        }[asked_on],
        focused=control if here else None,
        _library_notes_semantic_role=lambda widget: getattr(widget, "role", ""),
        _library_notes_role_target=lambda identity: successor or None,
        call_after_refresh=lambda call, *args, **how: call(*args, **how),
        call_later=lambda *call, **how: later.append((call, how)),
    )
    follow = follow_notes_focus(screen)
    screen.focus_place = control
    stage, role = asked
    restored = follow(
        LibraryNotesFocusIdentity(
            stage=stage, region="navigator", note_id="note-1", semantic_role=role,
            scroll_offset=7,
        )
    )
    screen.focused = None if target == "left" else successor  # the restore's part
    for (call, *args), how in later:
        call(*args, **how)
    assert (
        restored.stage, restored.semantic_role, restored.scroll_offset, bool(scrolled)
    ) == expected


@pytest.mark.parametrize(
    ("page", "pane", "waits_for"),
    [
        ("still", "still", "list"),
        ("due", "still", "page"),
        ("still", "due", "pane"),
        ("still", "in flight", "pane"),  # it has just mounted that page
        ("going", "in flight", "pane"),
        (None, "due", "pane"),
        (None, "still", "list"),  # a folder sync page: it repaints by itself
    ],
)
async def test_a_notes_restore_waits_for_the_canvas_that_repaints(
    page, pane, waits_for
) -> None:
    """TASK-49587: ``repainting_notes_canvas``, for a page the work pane may hold."""
    from tldw_chatbook.Widgets.Library.library_canvas_sync import (
        repainting_notes_canvas,
    )

    def canvas(state, pages=()):
        return SimpleNamespace(
            _recompose_required=state == "due",
            recompose_in_flight=state == "in flight",
            _pruning=state == "going",
            query=lambda _selector: pages,
        )

    canvases = {"list": canvas("due"), "page": canvas(page)}
    canvases["pane"] = canvas(pane, [canvases["page"]] if page else [])
    assert (
        repainting_notes_canvas(canvases["pane"], canvases["list"])
        is canvases[waits_for]
    )


@pytest.mark.parametrize(
    ("happens", "sent"),
    [
        ("nothing", ["down", "enter"]),
        ("a click", []),
        # Enter could press a button in the dialog.
        ("a dialog", []),
        # Enter would act on that control. Down moves on from there.
        ("focus goes elsewhere", ["down", "enter"]),
        # They would change that text. F1 is not for the text.
        ("focus goes to a text", ["f1"]),
        ("focus goes to a box", ["f1"]),
        # It has no more callbacks to give, so the key goes on as it is.
        ("the canvas closes", None),
        # After an error it still took the callback, but never runs it.
        ("the canvas dies", ["down", "enter"]),
    ],
)
async def test_keys_that_wait_for_a_notes_repaint(happens, sent) -> None:
    """TASK-49587: which keys ``WaitingKeys`` sends after the repaint, and that
    none can get stuck: a key typed later always gets through."""
    # A stand-in for the screen, whose queues are one list. What the canvas is
    # asked to do later comes after its repaint.
    queue, after_the_repaint, got = [], [], []

    def later(*call) -> bool:
        queue.append(call)
        return True

    async def on_event(key) -> None:
        assert not waiting.hold(key)  # the app asks about these too
        assert key.typed_on is screen.focus_place, "noted when it was typed"
        got.append(key.key)

    async def work() -> None:
        while queue:
            call, *args = queue.pop(0)
            if (coroutine := call(*args)) is not None:
                await coroutine

    def control(name: str) -> SimpleNamespace:
        return SimpleNamespace(id=name, ancestors=[app], ancestors_with_self=[app])

    app = SimpleNamespace(
        id=None, call_later=later, on_event=on_event, _task=None, is_running=True
    )
    canvas = control("library-notes-canvas")
    canvas.call_later = lambda *call: after_the_repaint.append(call) or True
    canvas._recompose_required = canvas.is_running = True
    canvas._task = asyncio.get_running_loop().create_future()
    screen = SimpleNamespace(
        app=app,
        focused=control("a neighbour"),
        focus_place=control("the control"),
        is_active=True,
        query=lambda selector: [canvas],
        workers=[],
        _library_notes_semantic_role=lambda control: "",
        _library_notes_workflow_active=lambda: True,
    )
    waiting = WaitingKeys(screen)
    if happens == "the canvas closes":
        canvas.call_later = lambda *call: False
        assert not waiting.hold(events.Key("enter", None))
        return
    before = {
        "focus goes elsewhere": ["enter"],
        "focus goes to a text": ["f1", "n", "backspace"],
        "focus goes to a box": ["f1", "n", "backspace"],
    }
    for key in [*before.get(happens, []), "down", "enter"]:
        assert waiting.hold(events.Key(key, key if len(key) == 1 else None))
    await work()
    assert not got
    waiting.drop(None)  # a click that hits no control
    if happens == "a click":
        waiting.drop(control("undo"))
    elif happens == "a dialog":
        screen.is_active = False
    elif happens == "focus goes elsewhere":
        screen.focus_place = control("undo")
        # Typed after the others, so it says nothing about what those were for.
        assert waiting.hold(events.Key("down", None))
    elif happens == "focus goes to a text":
        screen.focus_place = TextArea(id="library-note-body")
    elif happens == "focus goes to a box":
        screen.focus_place = Input(id="library-note-title")
    screen.focused = screen.focus_place
    if happens == "the canvas dies":
        canvas.is_running = False
        canvas._task.set_result(None)
        await asyncio.sleep(0)
    else:
        canvas._recompose_required = False
        queue += after_the_repaint
    await work()
    assert got == sent
    screen.is_active = canvas.is_running = True
    screen.focused = screen.focus_place = control("the control")
    key = events.Key("enter", None)
    assert not waiting.hold(key)
    # A click drops it while it is on its way. It can come up to the app all the
    # same, and must not start to wait there.
    waiting.drop(control("undo"))
    canvas._recompose_required, screen.focused = True, control("a neighbour")
    key._set_forwarded()
    assert not waiting.hold(key)
    assert waiting.hold(events.Key("enter", None))


async def test_a_notes_canvas_sync_still_restores_a_grip_the_user_did_not_choose() -> None:
    """TASK-41600: only a click or Tab keeps a grip through a Notes sync.

    Focus the app itself put on a grip is restored as before, to the
    navigator's fallback, the filter. Keeping it broke Import once's picker
    return. Focus that Textual parked there goes back to the control it came
    from ("a control turned off" above, TASK-49587).
    """
    host, _hold, _release = _fake_notes_library()
    async with host.run_test(size=LIBRARY_TEST_SIZE) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        screen.query_one("#library-row-browse-notes").press()
        await _wait_for_notes_entry_focus_landing(screen, pilot)
        await _wait(
            pilot,
            lambda: not screen._library_pending_list_entry_focus,
            "the entry window to close",
        )
        screen.set_focus(screen.query_one("#library-browse-library-grip"))
        await _wait(
            pilot,
            lambda: _focus_is(screen, "library-browse-library-grip"),
            "focus on the grip",
        )
        library_screen_module._sync_library_canvas(screen, "notes")
        await _wait(
            pilot,
            lambda: _focus_is(screen, "library-notes-filter"),
            lambda: f"the sync to restore the filter: {screen.focused!r}",
        )


@pytest.mark.parametrize(
    ("journey", "linked", "size", "expected"),
    [
        pytest.param(
            # TASK-34000.30 (N-37): unlinked, the empty state's Choose folder….
            "switch", False, LIBRARY_TEST_SIZE, "file-notes-empty-choose",
            id="switch-no-folder",
        ),
        pytest.param(
            "switch", True, LIBRARY_TEST_SIZE, "file-notes-search", id="switch-linked"
        ),
        pytest.param(
            "rail-entry", False, LIBRARY_TEST_SIZE, "file-notes-empty-choose",
            id="rail-entry-no-folder",
        ),
        pytest.param(
            "rail-entry", True, LIBRARY_TEST_SIZE, "file-notes-search",
            id="rail-entry-linked",
        ),
        # Review r16fo-rev1: below 120 columns the Files pane is closed, so
        # its search box is hidden; Change… (the same button) takes focus.
        pytest.param(
            "switch", True, (80, 24), "file-notes-choose-root",
            id="switch-linked-80x24",
        ),
    ],
)
async def test_folder_files_focus_lands_on_a_visible_files_control(
    journey, linked, size, expected, tmp_path, monkeypatch
) -> None:
    """TASK-41601: Folder files hides the Database Notes shell, filter and
    rows mounted. Switching to Folder files left focus on that hidden filter
    (a Database canvas sync's restore), and a Notes rail entry ended on a
    files search box hidden with the unlinked Files pane. Both now land on
    the Folder files entry target, inside ``screen.focus_chain``: the Files
    search box when the Files pane shows it, otherwise Choose folder… (or
    Change…, with a folder linked)."""
    replica = FileNotesReplica(":memory:")
    host, _hold, _release = _fake_notes_library()
    async with host.run_test(size=size) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        if linked:
            root = tmp_path / "vault"
            root.mkdir()
            (root / "note.md").write_text("note", encoding="utf-8")
            screen._notes_state.file_notes_workspace_factory = lambda: (
                LibraryFileNotesWorkspace(root=root, replica=replica)
            )
        screen.query_one("#library-row-browse-notes").press()
        await _wait_for_notes_entry_focus_landing(screen, pilot)
        # Every focus write into the Database Notes shell, which the switch
        # hides, from the switch on.
        database = screen.query_one(".library-notes-route")
        hidden = []
        set_focus = screen.set_focus

        def recording_set_focus(widget, *args, **kwargs):
            if widget is not None and database in widget.ancestors:
                hidden.append(widget)
            return set_focus(widget, *args, **kwargs)

        monkeypatch.setattr(screen, "set_focus", recording_set_focus)
        await pilot.click("#library-notes-source-files")

        def where() -> str:
            focused = screen.focused
            reachable = focused is not None and focused in screen.focus_chain
            return f"{journey}: focus on {focused!r} (in the focus chain: {reachable})"

        if journey == "rail-entry":
            # Folder files has its own rail; the Database one is hidden.
            await _wait(pilot, screen._file_notes_active, "Folder files to open")
            await pilot.pause(0.5)
            rail_row = next(
                row
                for row in screen.query("#library-row-browse-notes")
                if row in screen.focus_chain
            )
            await pilot.click(rail_row)
        await _wait(pilot, lambda: _focus_is(screen, expected), where)
        await _wait(
            pilot,
            lambda: not screen._library_pending_list_entry_focus,
            "the entry window to close",
        )
        await pilot.pause(0.5)
        assert _focus_is(screen, expected), where()
        # Not even for a moment on the hidden Database Notes shell.
        assert not hidden, f"focus went to hidden Database Notes controls: {hidden!r}"
        workspace = screen._notes_state.file_notes_workspace
    if workspace is not None:
        await workspace.shutdown()
    replica.close()


async def test_the_folder_files_layout_sync_reads_the_workspaces_real_width(
    tmp_path,
) -> None:
    """TASK-41601, review r16fo-rev2: the deterministic pin for the width
    refresh. The workspace learns its width from its own Resize, which can
    arrive after the first layout sync; two width-0 Resizes left it
    ``narrow``, and that sync opened the Files pane at 80 columns. Here the
    stale flag is set by hand, so no timing is involved."""
    replica = FileNotesReplica(":memory:")
    host, _hold, _release = _fake_notes_library()
    async with host.run_test(size=(80, 24)) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        root = tmp_path / "vault"
        root.mkdir()
        (root / "note.md").write_text("note", encoding="utf-8")
        screen._notes_state.file_notes_workspace_factory = lambda: (
            LibraryFileNotesWorkspace(root=root, replica=replica)
        )
        screen.query_one("#library-row-browse-notes").press()
        await _wait_for_notes_entry_focus_landing(screen, pilot)
        await pilot.click("#library-notes-source-files")
        await _wait(
            pilot,
            lambda: _focus_is(screen, "file-notes-choose-root"),
            lambda: f"Folder files to settle: {screen.focused!r}",
        )
        workspace = screen._notes_state.file_notes_workspace
        shell = workspace.query_one("#library-file-notes-reader-shell")
        assert workspace.size.width >= 80 and not shell.items.display

        workspace._narrow = True  # what two width-0 Resizes leave behind
        screen._sync_library_file_notes_reader_layout_from_shell()
        assert not workspace.narrow, "the sync kept the stale narrow flag"
        assert not shell.items.display, "the sync opened the Files pane at 80 columns"
    await workspace.shutdown()
    replica.close()


@pytest.mark.unit
async def test_waiting_keys_recovers_after_text_key_handler_raises() -> None:
    """Batch 5 (#4584): an exception from app.on_event on a text key must not
    leave WaitingKeys._sent stuck non-None and deadlock future keyboard input."""
    from textual import events
    from textual.widgets import Input
    from tldw_chatbook.Widgets.Library.library_canvas_sync import WaitingKeys

    box = Input(id="library-notes-filter")
    delivered: list[str] = []
    fail_once = {"yes": True}

    async def on_event(event: events.Key) -> None:
        if fail_once["yes"]:
            fail_once["yes"] = False
            raise RuntimeError("boom in text handler")
        delivered.append(event.key)

    app = SimpleNamespace(on_event=on_event, call_later=lambda *_a, **_k: None)
    screen = SimpleNamespace(
        app=app,
        is_active=True,
        focused=box,
        focus_place=box,
        query=lambda _sel: [],
        workers=[],
        _library_notes_semantic_role=lambda _w: "filter",
        _library_notes_workflow_active=lambda: True,
    )
    waiting = WaitingKeys(screen)
    waiting._aim = waiting._name(box)
    waiting._keys.extend([events.Key("a", "a"), events.Key("b", "b")])
    with pytest.raises(RuntimeError, match="boom in text handler"):
        await waiting._send()
    assert waiting._sent is None
    await waiting._send()
    assert delivered == ["b"]
