"""Receipts say when sync history could not be read (TASK-34000.30, N-19).

Review notes-library-ux-review-2026-10-02, N-19: Manage sync folders ▸
Receipts read "No writes yet." when a folder's write history could not be
read (the runtime refuses while sync admission is still closed, just after
launch), read only the roots on the visible page, and were never re-read
while the list stayed open. Controller cases drive the real
``LibraryNotesSyncController`` over the recording runtime port; canvas
cases paint the real roots canvas with the production stylesheet; the
Retry case boots the real Library screen.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import replace
from types import SimpleNamespace

import pytest
from textual.widgets import Button

from Tests.UI.Library_Modules.test_library_notes_sync_controller import (
    _ImportController,
    _Runtime,
)
from Tests.UI.app_factory import _build_test_app
from Tests.UI.test_library_notes_w4_sync_roots import _Host, _frame
from Tests.UI.test_library_shell import (
    LibraryProductionCSSHarness,
    _active_library_screen,
    _seed_conversations,
    _two_conversations,
    _two_notes,
    _wait_for_condition,
    _wait_for_library_shell,
    _wait_for_selector,
)
from tldw_chatbook.Library.library_notes_lasting_sync_state import (
    LastingSyncRootRow,
    initial_lasting_sync_snapshot,
)
from tldw_chatbook.Library.library_shell_state import LIBRARY_ROW_BROWSE_NOTES
from tldw_chatbook.Notes.notes_sync_runtime import (
    NotesSyncRootRuntimeSnapshot,
    NotesSyncRuntimeSnapshot,
    RuntimeWriteReceipt,
)
from tldw_chatbook.UI.Library_Modules import library_notes_sync_attention as attention
from tldw_chatbook.UI.Library_Modules.library_notes_sync_controller import (
    _ROOT_PAGE_SIZE,
    LibraryNotesSyncController,
)
from tldw_chatbook.Widgets.Library.library_notes_sync_roots_canvas import (
    LibraryNotesSyncRootsCanvas,
)

pytestmark = [pytest.mark.asyncio, pytest.mark.bootstrap_profile]

COMPLETED_AT = 1_757_780_000_000_000_000
NOT_ADMITTED = "notes_sync_cutover_not_admitted"


def _sam() -> RuntimeWriteReceipt:
    return RuntimeWriteReceipt(
        "operation-1", "update_file", COMPLETED_AT, "People/Sam.md", "Sam"
    )


def _controller(root_ids, write_receipts) -> LibraryNotesSyncController:
    runtime = _Runtime()
    roots = tuple(
        NotesSyncRootRuntimeSnapshot(root_id, "up_to_date", "sync_now")
        for root_id in root_ids
    )
    runtime.snapshot = lambda: NotesSyncRuntimeSnapshot("active", "sync_now", roots)
    runtime.write_receipts = write_receipts
    return LibraryNotesSyncController(
        runtime=runtime, import_controller=_ImportController()
    )


def _painted(app) -> str:
    return " ".join(_frame(app).split())


async def _until(predicate, message: str, *, seconds: float = 15.0) -> None:
    """Poll ``predicate`` on the event loop without waiting for the screen.

    ``pilot.pause`` waits for the screen to drain its messages, which never
    happens while one of its handlers awaits a held read.
    """
    deadline = time.monotonic() + seconds
    while not predicate():
        if time.monotonic() >= deadline:
            raise AssertionError(message)
        await asyncio.sleep(0.02)


async def test_an_unreadable_history_never_paints_no_writes_yet() -> None:
    """AC#1. RED on dev: the empty copy paints over the refused read."""

    async def write_receipts(root_id: str, *, limit: int = 20):
        if root_id == "root-1":
            raise RuntimeError(NOT_ADMITTED)
        return ()

    controller = _controller(("root-1", "root-2"), write_receipts)
    await controller.refresh_receipts()
    app = _Host(controller.snapshot)
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        painted = _painted(app)
        assert "No writes yet" not in painted
        assert "Couldn't read sync history for 1 folder." in painted
        retry = app.query_one("#notes-sync-receipts-retry", Button)
        assert retry.display and not retry.disabled and retry.focusable


async def test_no_writes_yet_only_when_every_history_was_read() -> None:
    """AC#1: the empty copy is the all-read case; before any read the section
    says it is reading; two failures say "folders". RED on dev: TypeError
    for the missing ``write_receipts_read`` field (capability-absent)."""
    row = LastingSyncRootRow(
        "root-1", "Vault", "up_to_date", "sync_now", "✓ Up to date", "Check changes"
    )
    unread = replace(
        initial_lasting_sync_snapshot(lasting_available=True),
        phase="roots",
        roots=(row,),
    )
    read = replace(unread, write_receipts_read=True)
    app = _Host(unread)
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        painted = _painted(app)
        assert "Reading sync history…" in painted
        assert "No writes yet" not in painted
    app = _Host(read)
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        assert "No writes yet" in _painted(app)
        assert not app.query("#notes-sync-receipts-retry")
    app = _Host(replace(read, write_receipts_unreadable=2))
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        painted = _painted(app)
        assert "Couldn't read sync history for 2 folders." in painted
        assert "No writes yet" not in painted


class _RetryHost(_Host):
    def __init__(self, snapshot) -> None:
        super().__init__(snapshot)
        self.retries = 0

    def on_library_notes_sync_roots_canvas_receipts_retry_requested(
        self, message: LibraryNotesSyncRootsCanvas.ReceiptsRetryRequested
    ) -> None:
        self.retries += 1


async def test_retry_asks_for_a_receipts_reread() -> None:
    """AC#1: Retry is a real control that posts its own message."""
    snapshot = replace(
        initial_lasting_sync_snapshot(lasting_available=True),
        phase="roots",
        write_receipts_unreadable=1,
    )
    app = _RetryHost(snapshot)
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        app.query_one("#notes-sync-receipts-retry", Button).press()
        await pilot.pause()
        assert app.retries == 1


async def test_receipts_cover_roots_beyond_the_first_page() -> None:
    """AC#2. RED on dev: only the visible page of roots was read."""
    tail = f"root-{_ROOT_PAGE_SIZE + 4}"

    async def write_receipts(root_id: str, *, limit: int = 20):
        if root_id == tail:
            return (
                RuntimeWriteReceipt(
                    "operation-tail", "update_file", COMPLETED_AT, "Tail.md", "Tail"
                ),
            )
        return ()

    controller = _controller(
        tuple(f"root-{index}" for index in range(_ROOT_PAGE_SIZE + 5)),
        write_receipts,
    )
    assert len(controller.snapshot.roots) == _ROOT_PAGE_SIZE
    await controller.refresh_receipts()
    assert controller.snapshot.root_page == 1
    assert [r.relative_path for r in controller.snapshot.write_receipts] == ["Tail.md"]
    assert controller.snapshot.write_receipts_unreadable == 0


async def test_a_root_turning_active_rereads_receipts_while_the_list_is_open() -> None:
    """AC#2. RED on dev: only the rows were re-projected; no re-read ran."""
    state = {"runtime": "starting", "admitted": False}
    runtime = _Runtime()
    root = NotesSyncRootRuntimeSnapshot("root-1", "up_to_date", "sync_now")
    runtime.snapshot = lambda: NotesSyncRuntimeSnapshot(
        state["runtime"], "sync_now", (root,)
    )

    async def write_receipts(root_id: str, *, limit: int = 20):
        if not state["admitted"]:
            raise RuntimeError(NOT_ADMITTED)
        return (_sam(),)

    runtime.write_receipts = write_receipts
    controller = LibraryNotesSyncController(
        runtime=runtime, import_controller=_ImportController()
    )
    await controller.refresh_receipts()
    assert controller.snapshot.write_receipts_unreadable == 1

    workers: list[tuple[object, dict]] = []
    host = SimpleNamespace(
        _library_notes_view="lasting_roots",
        _library_notes_sync_controller=controller,
        run_worker=lambda work, **kwargs: workers.append((work, kwargs)),
    )
    state.update(runtime="active", admitted=True)
    assert attention.refresh_manage_sync_folders_rows(host) is True
    assert [kwargs for _, kwargs in workers] == [
        {"exclusive": True, "group": "library_notes_sync_receipts"}
    ]
    work = workers[0][0]
    # A callable, never a coroutine object: an exclusive worker superseded
    # before it starts would leave a never-awaited coroutine
    # (``schedule_library_notes_sync_attention``'s own rule).
    assert callable(work) and not asyncio.iscoroutine(work)
    await work()
    assert controller.snapshot.write_receipts_unreadable == 0
    assert [r.relative_path for r in controller.snapshot.write_receipts] == [
        "People/Sam.md"
    ]


async def test_retry_rereads_a_history_that_could_not_be_read(monkeypatch) -> None:
    """AC#1 (+ Review Focus 4) on the real Library screen.

    While the first read is still running the list composes saying it is
    reading (the read is held open, as a real history read on a worker
    thread is, so the list composes before it answers). A Retry while the runtime
    still refuses keeps the failure line and focus on Retry; a Retry after
    admission opens paints the receipt and lands focus on the list's
    ‹ Notes. "No writes yet" is never composed: every composition of the
    roots canvas -- its first mount and every recompose -- is recorded from
    before the list opens, widget by widget as the canvas yields them, so a
    frame that flashed and was replaced still fails the test (the
    TASK-41601 rule for "never" claims). RED on dev: "No writes yet" is
    composed while the first read is still running.
    """
    composed: list[list[str]] = []
    real_compose = LibraryNotesSyncRootsCanvas.compose

    def recording_compose(canvas):
        yielded: list[str] = []
        composed.append(yielded)
        for child in real_compose(canvas):
            yielded.append(child.id or "")
            yield child

    monkeypatch.setattr(LibraryNotesSyncRootsCanvas, "compose", recording_compose)
    state = {"admitted": False, "reads": 0}
    first_read = asyncio.Event()

    async def write_receipts(root_id: str, *, limit: int = 20):
        state["reads"] += 1
        if state["reads"] == 1:
            await first_read.wait()
        if not state["admitted"]:
            raise RuntimeError(NOT_ADMITTED)
        return (_sam(),)

    async def abandon_setup(_root_id: str) -> None:
        return None

    app = _build_test_app()
    _seed_conversations(app, _two_conversations(), notes=_two_notes())
    root = NotesSyncRootRuntimeSnapshot("root-1", "up_to_date", "sync_now")
    app.notes_sync_runtime_owner = SimpleNamespace(
        snapshot=lambda: NotesSyncRuntimeSnapshot("active", "sync_now", (root,)),
        abandon_setup=abandon_setup,
        write_receipts=write_receipts,
    )
    host = LibraryProductionCSSHarness(app)
    async with host.run_test(size=(160, 45)) as pilot:
        # A failed assertion must not leave the first read held open: the
        # screen's open handler awaits it, and teardown would wait forever.
        try:
            screen = _active_library_screen(host)
            await _wait_for_library_shell(screen, pilot)
            screen.query_one(f"#library-row-{LIBRARY_ROW_BROWSE_NOTES}").press()
            await _wait_for_selector(screen, pilot, "#library-notes-manage-sync-folders")
            screen.query_one("#library-notes-manage-sync-folders", Button).press()

            # The first read has not answered, and the list is already
            # composed: it says it is reading. The screen's open handler
            # awaits that read, so the screen neither repaints nor drains
            # (``pilot.pause`` would time out) until it answers -- what the
            # list composed meanwhile is what its next frame can show if the
            # read's own recompose has not landed yet.
            await _until(
                lambda: any("notes-sync-receipts-heading" in ids for ids in composed),
                "Manage sync folders never composed while the first read ran",
            )
            assert state["reads"] == 1 and not first_read.is_set()
            before_read = [ids for ids in composed if "notes-sync-receipts-heading" in ids]
            assert not any("notes-sync-receipts-empty" in ids for ids in before_read), (
                "'No writes yet' was composed before the first read answered"
            )
            assert all("notes-sync-receipts-reading" in ids for ids in before_read)

            first_read.set()
            retry = await _wait_for_selector(screen, pilot, "#notes-sync-receipts-retry")
            painted = " ".join(_frame(host).split())
            assert "Couldn't read sync history for 1 folder." in painted
            assert "No writes yet" not in painted

            # Still refused: the line stays and focus stays on Retry.
            retry.focus()
            await pilot.pause()
            reads = state["reads"]
            retry.press()
            await _wait_for_condition(
                pilot,
                lambda: state["reads"] > reads,
                message="Retry never re-read the history",
            )
            # The refused re-read publishes and the list recomposes: wait for
            # the replaced Retry, then for focus to settle.
            await _wait_for_condition(
                pilot,
                lambda: screen.query_one("#notes-sync-receipts-retry", Button)
                is not retry,
                message="the refused re-read never repainted Receipts",
            )
            await pilot.pause()
            painted = " ".join(_frame(host).split())
            assert "Couldn't read sync history for 1 folder." in painted
            assert "No writes yet" not in painted
            assert getattr(screen.focused, "id", None) == "notes-sync-receipts-retry"

            # Admission opens: the next Retry paints the receipt.
            state["admitted"] = True
            screen.query_one("#notes-sync-receipts-retry", Button).press()
            await _wait_for_condition(
                pilot,
                lambda: "Wrote note to file" in _frame(host)
                and not screen.query("#notes-sync-receipts-retry"),
                message="Retry after admission never painted the receipt",
            )
            await pilot.pause()
            painted = " ".join(_frame(host).split())
            assert "Couldn't read sync history" not in painted
            assert "No writes yet" not in painted
            assert getattr(screen.focused, "id", None) == "notes-sync-roots-back"
            assert composed, "the roots canvas was never composed"
            flashed = [ids for ids in composed if "notes-sync-receipts-empty" in ids]
            assert flashed == [], (
                f"'No writes yet' was composed {len(flashed)} time(s) "
                f"out of {len(composed)} compositions"
            )
        finally:
            first_read.set()


async def test_a_runtime_settling_rereads_receipts_while_the_list_is_open() -> None:
    """AC#2 on the real Library screen: a settled runtime re-reads Receipts.

    ``refresh_notes_sync_runtime`` (the runtime's done-callback) re-projects
    the rows and publishes them itself, so the attention refresh that
    publication schedules finds the rows unchanged and re-reads nothing; the
    re-read is that method's own. Driven on the mounted screen. RED on dev:
    the open list never re-reads, so the receipt never paints.
    """
    state = {"admitted": False, "reads": 0}

    async def write_receipts(root_id: str, *, limit: int = 20):
        state["reads"] += 1
        if not state["admitted"]:
            raise RuntimeError(NOT_ADMITTED)
        return (_sam(),)

    async def abandon_setup(_root_id: str) -> None:
        return None

    app = _build_test_app()
    _seed_conversations(app, _two_conversations(), notes=_two_notes())
    root = NotesSyncRootRuntimeSnapshot("root-1", "up_to_date", "sync_now")
    app.notes_sync_runtime_owner = SimpleNamespace(
        snapshot=lambda: NotesSyncRuntimeSnapshot("active", "sync_now", (root,)),
        abandon_setup=abandon_setup,
        write_receipts=write_receipts,
    )
    host = LibraryProductionCSSHarness(app)
    async with host.run_test(size=(160, 45)) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        screen.query_one(f"#library-row-{LIBRARY_ROW_BROWSE_NOTES}").press()
        await _wait_for_selector(screen, pilot, "#library-notes-manage-sync-folders")
        screen.query_one("#library-notes-manage-sync-folders", Button).press()
        await _wait_for_selector(screen, pilot, "#notes-sync-receipts-heading")
        await _wait_for_condition(
            pilot,
            lambda: state["reads"] == 1 and "Receipts" in _frame(host),
            message="Manage sync folders never read Receipts on opening",
        )
        assert "Wrote note to file" not in _frame(host)

        state["admitted"] = True
        screen.refresh_notes_sync_runtime()
        await _wait_for_condition(
            pilot,
            lambda: "Wrote note to file" in _frame(host),
            message="the settled runtime never re-read Receipts on the open list",
        )
        # One re-read: the receipts' own publication re-reads nothing.
        await pilot.pause()
        assert state["reads"] == 2
