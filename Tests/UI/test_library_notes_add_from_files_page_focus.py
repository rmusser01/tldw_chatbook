"""TASK-50217: the Add from files page keeps the keyboard when it changes.

Enter on "Keep a folder synced" turned the page into its form, but focus ended
on the Items pane's grip, so the next keys worked that pane. The page rebuilds
itself inside a Work pane that stays: nothing put focus back afterwards, and
the sync's follow-ups waited on the pane until the page was left.

These walks run on the real Library screen with its production CSS. What the
page does on its own is pinned beside its other widget tests.
"""

from __future__ import annotations

import asyncio
import contextlib
import time
from dataclasses import replace

import pytest
from textual import events
from textual.widget import Widget
from textual.widgets import Button, Input

from Tests.UI.app_factory import _build_test_app
from Tests.UI.removal_window import until
from Tests.UI.test_library_notes_files_sync_journey import (
    _isolate_actor_pack_recovery,  # noqa: F401 - autouse fixture, re-exported
)
from Tests.UI.test_library_shell import (
    LIBRARY_TEST_SIZE,
    LibraryProductionCSSHarness,
    _active_library_screen,
    _seed_conversations,
    _two_notes,
    _wait_for_condition,
    _wait_for_library_shell,
    _wait_for_notes_entry_focus_landing,
    _wait_for_selector,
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
from tldw_chatbook.UI.Library_Modules.canvas_sync import _sync_library_canvas
from tldw_chatbook.UI.Screens import library_screen as library_screen_module
from tldw_chatbook.Widgets.Library.library_note_work_pane import LibraryNoteWorkPane
from tldw_chatbook.Widgets.Library.library_notes_add_from_files_canvas import (
    LibraryNotesAddFromFilesCanvas,
)

pytestmark = [pytest.mark.asyncio, pytest.mark.bootstrap_profile]

#: Wide enough for the Notes list to stay open beside the page.
LIST_BESIDE_THE_PAGE = (235, 52)
FIRST_ROW = "library-notes-tree-note-1"


class _Runtime:
    """An active sync runtime with one folder; each check finds 250 changes."""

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
        return ReconciliationPlan(
            root_id=root_id,
            observation_token="f" * 64,
            safe_actions=tuple(
                NotesSyncAction(
                    f"action-{index}",
                    NotesSyncActionKind.UPDATE_NOTE,
                    f"binding-{index}",
                )
                for index in range(250)
            ),
            attention=(),
            skips=(),
            managed_placement_effects=(),
            deletion_groups=(),
        )

    request_sync_now = check_root

    async def review_setup(self, _setup: object) -> ReconciliationPlan:
        return await self.check_root("provisional-root")

    async def apply_reviewed(self, *_review: object) -> ConflictApplyResult:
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
        return NotesSyncControlResult(True, "up_to_date", "sync_now", 250)

    async def abandon_setup(self, _root_id: str) -> None:
        return None


class _FailingRuntime(_Runtime):
    """Neither way to confirm a review writes anything: both need recovery."""

    async def apply_reviewed(self, *_review: object) -> ConflictApplyResult:
        return replace(await super().apply_reviewed(), safe_completed=0)

    async def activate_root(self, _root_id, _token) -> NotesSyncControlResult:
        return NotesSyncControlResult(False, "needs_attention", "review_changes")


class _LateRuntime(_Runtime):
    """A check from the folder list is answered when the test says so."""

    def __init__(self) -> None:
        self.answer = asyncio.Event()

    async def request_sync_now(self, root_id: str) -> ReconciliationPlan:
        await self.answer.wait()
        return await self.check_root(root_id)


class _UnchangedRuntime(_LateRuntime):
    """The folder and the notes are the same: a check finds nothing to review."""

    def snapshot(self) -> NotesSyncRuntimeSnapshot:
        return NotesSyncRuntimeSnapshot(
            "active",
            "sync_now",
            (NotesSyncRootRuntimeSnapshot("root-1", "up_to_date", "sync_now"),),
        )

    async def request_sync_now(self, root_id: str) -> ReconciliationPlan:
        return replace(await super().request_sync_now(root_id), safe_actions=())


@pytest.fixture(autouse=True)
def _rows_may_come_late(monkeypatch) -> None:
    """The list moves focus to its first row for 2 s only; a busy machine needs longer."""
    monkeypatch.setattr(
        library_screen_module, "LIBRARY_LIST_ENTRY_FOCUS_ARMED_SECONDS", 60.0
    )


@contextlib.asynccontextmanager
async def _in_notes(
    size: tuple[int, int] = LIBRARY_TEST_SIZE, runtime: type[_Runtime] = _Runtime
):
    """Library ▸ Notes, two notes, focus settled on the first one."""
    app = _build_test_app()
    _seed_conversations(app, [], notes=_two_notes())
    app.notes_sync_runtime_owner = runtime()
    host = LibraryProductionCSSHarness(app)
    async with host.run_test(size=size) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        screen.query_one("#library-row-browse-notes", Button).press()
        await _wait_for_notes_entry_focus_landing(screen, pilot)
        yield host, pilot, screen


def _focus(screen) -> str | None:
    return getattr(screen.focused, "id", None)


async def _use(pilot, screen, selector: str, act: str = "enter") -> Button:
    """Work a button as a reader does: go to it and press Enter, or click it."""
    button = await _wait_for_selector(screen, pilot, selector)
    await _wait_for_condition(
        pilot, lambda: not button.disabled, message=f"{selector} stayed disabled"
    )
    if act == "click":
        assert await pilot.click(selector), f"{selector} was covered"
    else:
        screen.set_focus(button)
        await pilot.pause()
        await pilot.press("enter")
    return button


async def _landing(pilot, screen, used: Button, want: str) -> str:
    """Say where focus rests once ``used`` is gone with the page it was on.

    Waits for ``want``, then that nothing queued moves focus on from there.
    Returns "" if it does, so a walk can list every step that went wrong.
    """
    await _wait_for_condition(
        pilot, lambda: not used.is_attached, message=f"{used.id} was never replaced"
    )
    deadline = time.monotonic() + 15
    while _focus(screen) != want and time.monotonic() < deadline:
        await pilot.pause(0.02)
    await pilot.pause(0.3)
    got = _focus(screen)
    return "" if got == want else f"{used.id}: focus on {got}, not {want}"


async def _fill_the_form(pilot, screen, folder) -> None:
    await _wait_for_selector(screen, pilot, "#notes-sync-check")
    controller = screen._library_notes_sync_controller
    controller.set_setup("display_name", "Field notes")
    controller.set_setup("folder", str(folder))
    await pilot.pause()


def _follow_ups_waiting(screen) -> list[str]:
    """The Notes panes that still hold a follow-up for a later rebuild."""
    return [
        pane.id
        for pane in screen.query("#library-notes-canvas, #library-note-work-pane")
        if pane.has_pending_recompose_callback
    ]


async def _walk(pilot, screen, steps, folder, act: str = "enter") -> None:
    """Use one control after the other; fail with every landing that was wrong."""
    wrong = []
    for selector, want in steps:
        if selector == "#notes-sync-check":
            await _fill_the_form(pilot, screen, folder)
        used = await _use(pilot, screen, selector, act)
        wrong.append(await _landing(pilot, screen, used, want))
        if waiting := _follow_ups_waiting(screen):
            # They would all run at once, over whatever page comes next.
            wrong.append(f"{selector}: follow-ups wait on {waiting}")
    assert not any(wrong), "\n".join(filter(None, wrong))


@pytest.mark.parametrize("act", ["enter", "click"])
async def test_the_keyboard_stays_on_the_page_through_a_setup(act, tmp_path) -> None:
    """Every step of a setup, by Enter and by click, and back to the list."""
    steps = [
        ("#library-notes-add-from-files", "notes-add-import-once"),
        ("#notes-add-keep-synced", "notes-sync-display-name"),
        ("#notes-sync-check", "notes-sync-back"),  # the review's first page
        ("#notes-sync-page-next", "notes-sync-page-next"),
        # Next is disabled on the last page; Previous is where to go from there.
        ("#notes-sync-page-next", "notes-sync-page-previous"),
        ("#notes-sync-activate", "notes-sync-back"),  # the receipt
        ("#notes-sync-manage-roots", "notes-sync-roots-back"),
        ("#notes-sync-roots-back", FIRST_ROW),
    ]
    async with _in_notes() as (_host, pilot, screen):
        await _walk(pilot, screen, steps, tmp_path, act)


async def test_a_review_opened_from_manage_sync_folders_has_the_keyboard(
    tmp_path,
) -> None:
    """Both ways into the page from the folder list, and the way back to it."""
    steps = [
        ("#library-notes-manage-sync-folders", "notes-sync-roots-back"),
        ("#notes-sync-root-check-0", "notes-sync-back"),
        ("#notes-sync-back", "notes-sync-roots-back"),
        ("#notes-sync-root-review-0", "notes-sync-back"),
        # An Apply that needs recovery ends on the folder list by itself. This
        # one wrote a note first, so another sync follows.
        ("#notes-sync-apply", "notes-sync-roots-back"),
    ]
    async with _in_notes() as (_host, pilot, screen):
        await _walk(pilot, screen, steps, tmp_path)


async def test_a_step_that_fails_ends_on_the_folder_list_with_the_keyboard(
    tmp_path,
) -> None:
    """Nothing was written, so no other sync comes to restore focus."""
    steps = [
        ("#library-notes-manage-sync-folders", "notes-sync-roots-back"),
        ("#notes-sync-root-review-0", "notes-sync-back"),
        ("#notes-sync-apply", "notes-sync-roots-back"),
        ("#notes-sync-roots-back", FIRST_ROW),
        ("#library-notes-add-from-files", "notes-add-import-once"),
        ("#notes-add-keep-synced", "notes-sync-display-name"),
        ("#notes-sync-check", "notes-sync-back"),
        ("#notes-sync-activate", "notes-sync-roots-back"),
    ]
    async with _in_notes(runtime=_FailingRuntime) as (_host, pilot, screen):
        await _walk(pilot, screen, steps, tmp_path)


async def test_a_check_answered_while_the_list_repaints_opens_with_the_keyboard() -> (
    None
):
    """Two repaints in a row: the second starts where the first left focus."""
    async with _in_notes(runtime=_LateRuntime) as (host, pilot, screen):
        await _use(pilot, screen, "#library-notes-manage-sync-folders")
        check = await _wait_for_selector(screen, pilot, "#notes-sync-root-check-0")
        await pilot.pause(0.3)
        async with _held_repaint(LibraryNoteWorkPane, check):
            host.app_instance.notes_sync_runtime_owner.answer.set()
            await until(
                lambda: screen._notes_state.view == "lasting_add",
                "the answer did not open the review",
            )
        await _wait_for_selector(screen, pilot, "#notes-sync-apply")
        assert not await _landing(pilot, screen, check, "notes-sync-back")


async def test_a_check_that_finds_nothing_keeps_the_keyboard_on_its_folder() -> None:
    """Two repaints of the list in a row, and only the second restores focus.

    It takes a control other than the one in use for a move by the reader. So the
    first one must not go to "‹ Notes": a second Enter would then leave the list.
    """
    async with _in_notes(runtime=_UnchangedRuntime) as (host, pilot, screen):
        await _use(pilot, screen, "#library-notes-manage-sync-folders")
        check = await _wait_for_selector(screen, pilot, "#notes-sync-root-check-0")
        await pilot.pause(0.3)
        pane = screen.query_one(LibraryNoteWorkPane)
        async with _held_repaint(LibraryNoteWorkPane, check):
            host.app_instance.notes_sync_runtime_owner.answer.set()
            await until(
                lambda: pane._recompose_required, "the answer did not repaint the list"
            )
        await _wait_for_condition(
            pilot,
            lambda: not (pane._recompose_required or pane.recompose_in_flight),
            message="the repaints did not end",
        )
        assert not await _landing(pilot, screen, check, "notes-sync-root-check-0")


async def test_a_picker_closed_over_import_once_leaves_the_keyboard_there() -> None:
    """Import once opens its file picker over the page that has just changed."""
    async with _in_notes() as (host, pilot, screen):
        await _use(pilot, screen, "#library-notes-add-from-files")
        used = await _use(pilot, screen, "#notes-add-import-once")
        await _wait_for_condition(
            pilot, lambda: host.screen is not screen, message="no picker opened"
        )
        await pilot.pause(0.3)
        await pilot.press("escape")
        await _wait_for_condition(
            pilot, lambda: host.screen is screen, message="the picker stayed open"
        )
        assert not await _landing(pilot, screen, used, "note-import-add-source")


async def test_a_review_that_opens_in_an_inactive_window_is_found_on_return() -> None:
    """A check can take a while, and the reader looks at another window."""
    async with _in_notes() as (host, pilot, screen):
        await _use(pilot, screen, "#library-notes-manage-sync-folders")
        check = await _wait_for_selector(screen, pilot, "#notes-sync-root-check-0")
        await pilot.pause(0.3)
        screen.set_focus(check)
        _send(host, events.AppBlur())
        await until(lambda: screen.focused is None, "the window stayed active")
        check.press()
        await _wait_for_selector(screen, pilot, "#notes-sync-apply")
        await pilot.pause(0.3)
        assert screen.focused is None
        _send(host, events.AppFocus())
        assert not await _landing(pilot, screen, check, "notes-sync-back")


async def test_add_from_files_in_the_list_beside_the_page_starts_it_over() -> None:
    """The page stays, so the opening's own landing rides the list's repaint."""
    async with _in_notes(LIST_BESIDE_THE_PAGE) as (_host, pilot, screen):
        await _use(pilot, screen, "#library-notes-add-from-files")
        await _use(pilot, screen, "#notes-add-keep-synced")
        await _wait_for_selector(screen, pilot, "#notes-sync-display-name")
        await _use(pilot, screen, "#library-browse-items-grip")
        add = await _wait_for_selector(screen, pilot, "#library-notes-add-from-files")
        await _wait_for_condition(
            pilot,
            lambda: add.region.width > 0,
            message="the grip did not open the list beside the page",
        )
        used = await _use(pilot, screen, "#library-notes-add-from-files")
        assert not await _landing(pilot, screen, used, "notes-add-import-once")


@contextlib.asynccontextmanager
async def _held_repaint(repaints: type[Widget], button: Button):
    """Press ``button`` and stop the repaint it causes between old and new.

    The old controls are gone by then, the new ones not there yet.
    """
    emptied, refill = asyncio.Event(), asyncio.Event()
    mount_all = repaints.mount_all

    def held_mount_all(self, widgets, **kwargs):
        async def held() -> None:
            emptied.set()
            await refill.wait()
            await mount_all(self, widgets, **kwargs)

        return held()

    button.screen.set_focus(button)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(repaints, "mount_all", held_mount_all)
        button.press()
        try:
            await until(emptied.is_set, "nothing repainted")
            yield
        finally:
            refill.set()


@pytest.mark.parametrize("act", ["shift+f6", "click"])
@pytest.mark.parametrize(
    "opener, pressed, repaints, lands",
    [
        (
            "#library-notes-add-from-files",
            "#notes-add-keep-synced",
            LibraryNotesAddFromFilesCanvas,
            "#notes-sync-display-name",
        ),
        (
            "#library-notes-manage-sync-folders",
            "#notes-sync-root-review-0",
            LibraryNoteWorkPane,
            "#notes-sync-apply",
        ),
    ],
    ids=["the-page", "the-pane-it-opens-in"],
)
async def test_a_move_made_during_the_repaint_is_kept(
    opener, pressed, repaints, lands, act
) -> None:
    """The reader goes somewhere else meanwhile: the page must not take focus back."""
    async with _in_notes() as (host, pilot, screen):
        await _use(pilot, screen, opener)
        button = await _wait_for_selector(screen, pilot, pressed)
        await pilot.pause(0.3)
        async with _held_repaint(repaints, button):
            parked = screen.focused
            if act == "click":
                _click(host, screen.query_one("#library-search-input"))
            else:
                _press(host, act)
            # A key may have to wait until the new step is there (TASK-49587).
            with contextlib.suppress(AssertionError):
                await until(lambda: screen.focused is not parked, act, timeout=1)
        await _wait_for_selector(screen, pilot, lands)
        await pilot.pause(0.5)
        pane = screen.query_one("#library-note-work-pane")
        assert pane not in screen.focused.ancestors, _focus(screen)
        if act == "click":
            assert _focus(screen) == "library-search-input"


async def test_a_tab_pressed_during_the_repaint_stays_on_the_page() -> None:
    """It has nowhere to go yet. From the neighbour Textual picks, it left the page."""
    async with _in_notes() as (host, pilot, screen):
        await _use(pilot, screen, "#library-notes-add-from-files")
        keep = await _wait_for_selector(screen, pilot, "#notes-add-keep-synced")
        await pilot.pause(0.3)
        async with _held_repaint(LibraryNotesAddFromFilesCanvas, keep):
            _press(host, "tab")
            await asyncio.sleep(0.2)
        await _wait_for_selector(screen, pilot, "#notes-sync-display-name")
        await pilot.pause(0.5)
        page = screen.query_one(LibraryNotesAddFromFilesCanvas)
        assert page in screen.focused.ancestors, _focus(screen)


async def test_a_follow_up_runs_while_the_page_stays_open() -> None:
    """A sync's own follow-up waited until the page was left, and with it the
    mark that Library has painted its latest sources."""
    async with _in_notes() as (_host, pilot, screen):
        await _use(pilot, screen, "#library-notes-add-from-files")
        await _use(pilot, screen, "#notes-add-keep-synced")
        name = await _wait_for_selector(screen, pilot, "#notes-sync-display-name")
        screen.set_focus(name)
        await pilot.press("a", "b", "left")
        ran = []
        _sync_library_canvas(screen, "notes", then=lambda: ran.append(True))
        await _wait_for_condition(
            pilot, lambda: ran, message="the follow-up never ran", timeout=5
        )
        await pilot.pause(0.3)
        assert ran == [True]
        assert _follow_ups_waiting(screen) == []
        # The form is patched in place, so typing goes on where it was.
        assert screen.focused is name
        assert isinstance(name, Input)
        assert (name.value, name.cursor_position) == ("ab", 1)


def _send(host, event: events.Event) -> None:
    """Hand ``event`` to the app as the terminal driver does, without waiting."""
    event.set_sender(host)
    host._driver.send_message(event)


def _press(host, key: str) -> None:
    _send(host, events.Key(key, "\t" if key == "tab" else None))


def _click(host, widget) -> None:
    x, y = widget.region.x + 2, widget.region.y + widget.region.height // 2
    for kind in (events.MouseDown, events.MouseUp):
        _send(
            host,
            kind(None, x, y, 0, 0, 1, False, False, False, screen_x=x, screen_y=y),
        )
