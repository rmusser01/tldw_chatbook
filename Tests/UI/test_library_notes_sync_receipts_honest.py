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
    project_write_receipt,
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


#: 181 characters: past the 160 a receipt label may hold, well inside the
#: 4096 a synced file's relative path may be (fix round 1, Critical 1).
LONG_PATH = (
    "Projects/"
    + "x" * (181 - len("Projects/") - len("/Long note.md"))
    + "/Long note.md"
)


def _long_receipt() -> RuntimeWriteReceipt:
    return RuntimeWriteReceipt(
        "operation-long", "update_file", COMPLETED_AT, LONG_PATH, "Long"
    )


def _library_host(write_receipts) -> LibraryProductionCSSHarness:
    """The real Library screen over a one-root runtime answering ``write_receipts``."""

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
    return LibraryProductionCSSHarness(app)


async def _open_manage_sync_folders(host, pilot):
    screen = _active_library_screen(host)
    await _wait_for_library_shell(screen, pilot)
    screen.query_one(f"#library-row-{LIBRARY_ROW_BROWSE_NOTES}").press()
    await _wait_for_selector(screen, pilot, "#library-notes-manage-sync-folders")
    screen.query_one("#library-notes-manage-sync-folders", Button).press()
    return screen


def _record_roots_compositions(monkeypatch) -> list[list[str]]:
    """Record every roots-canvas composition, widget id by widget id."""
    composed: list[list[str]] = []
    real_compose = LibraryNotesSyncRootsCanvas.compose

    def recording_compose(canvas):
        yielded: list[str] = []
        composed.append(yielded)
        for child in real_compose(canvas):
            yielded.append(child.id or "")
            yield child

    monkeypatch.setattr(LibraryNotesSyncRootsCanvas, "compose", recording_compose)
    return composed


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


async def test_a_resolved_conflicts_receipt_says_which_side_got_the_text() -> None:
    from tldw_chatbook.Notes.notes_sync_executor import _RESOLUTION_JOURNAL_ACTIONS

    def effect(kind: str) -> str:
        return project_write_receipt(replace(_sam(), kind=kind)).effect

    for kind, action in _RESOLUTION_JOURNAL_ACTIONS.items():
        assert effect(kind) == effect(action.value) != "Synced", kind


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
    composed = _record_roots_compositions(monkeypatch)
    state = {"admitted": False, "reads": 0}
    first_read = asyncio.Event()

    async def write_receipts(root_id: str, *, limit: int = 20):
        state["reads"] += 1
        if state["reads"] == 1:
            await first_read.wait()
        if not state["admitted"]:
            raise RuntimeError(NOT_ADMITTED)
        return (_sam(),)

    host = _library_host(write_receipts)
    async with host.run_test(size=(160, 45)) as pilot:
        # A failed assertion must not leave the first read held open: the
        # screen's open handler awaits it, and teardown would wait forever.
        try:
            screen = await _open_manage_sync_folders(host, pilot)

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

    host = _library_host(write_receipts)
    async with host.run_test(size=(160, 45)) as pilot:
        screen = await _open_manage_sync_folders(host, pilot)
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


# --- fix round 1 (review of 81d4b04e46) ------------------------------------


async def test_a_long_receipt_path_is_shortened_not_fatal() -> None:
    """Critical 1 (b). RED on 81d4b04e46: a 181-character path raised
    ``ValueError: item_label must be bounded single-line text`` out of
    ``refresh_receipts`` (a receipt label holds 160)."""
    assert len(LONG_PATH) == 181

    async def write_receipts(root_id: str, *, limit: int = 20):
        return (_long_receipt(),)

    controller = _controller(("root-1",), write_receipts)
    await controller.refresh_receipts()
    snapshot = controller.snapshot
    assert snapshot.write_receipts_read and snapshot.write_receipts_unreadable == 0
    shown = snapshot.write_receipts[0].relative_path
    assert len(shown) == 160
    assert shown.startswith("Projects/xxx") and shown.endswith("…Long note.md")
    app = _Host(snapshot)
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        painted = _painted(app)
        assert "Wrote note to file" in painted and "note.md · Long" in painted
        assert "Couldn't read sync history" not in painted


async def test_a_receipt_that_cannot_be_shown_counts_its_folder_unreadable() -> None:
    """Critical 1 (a): a history that was read but cannot be projected is a
    history that could not be read -- counted, with Retry -- and never
    aborts the other folders. RED on 81d4b04e46: the projection sat
    outside the per-root guard, so ``refresh_receipts`` raised."""

    async def write_receipts(root_id: str, *, limit: int = 20):
        if root_id == "root-1":
            # Forced: no real path carries a control character (the runtime's
            # normalizer refuses one), so only the projection can fail here.
            return (
                RuntimeWriteReceipt(
                    "operation-bad", "update_file", COMPLETED_AT, "Bad\nname.md", "Bad"
                ),
            )
        return (_sam(),)

    controller = _controller(("root-1", "root-2"), write_receipts)
    await controller.refresh_receipts()
    snapshot = controller.snapshot
    assert snapshot.write_receipts_read
    assert snapshot.write_receipts_unreadable == 1
    assert [r.relative_path for r in snapshot.write_receipts] == ["People/Sam.md"]
    app = _Host(snapshot)
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        painted = _painted(app)
        assert "Couldn't read sync history for 1 folder." in painted
        assert "People/Sam.md" in painted
        assert app.query_one("#notes-sync-receipts-retry", Button).focusable


async def test_an_older_read_finishing_last_never_overwrites_a_newer_one() -> None:
    """Minor 2: the open path's read and a background re-read can overlap;
    the read that started last is the one shown. RED on 81d4b04e46: the
    older read published last and replaced the newer receipts."""
    gate = asyncio.Event()
    calls = {"n": 0}

    async def write_receipts(root_id: str, *, limit: int = 20):
        calls["n"] += 1
        if calls["n"] == 1:
            await gate.wait()
            return ()
        return (_sam(),)

    controller = _controller(("root-1",), write_receipts)
    older = asyncio.create_task(controller.refresh_receipts())
    await asyncio.sleep(0)
    assert calls["n"] == 1, "the older read is held open"
    await controller.refresh_receipts()
    assert [r.relative_path for r in controller.snapshot.write_receipts] == [
        "People/Sam.md"
    ]
    gate.set()
    await older
    assert [r.relative_path for r in controller.snapshot.write_receipts] == [
        "People/Sam.md"
    ]


async def test_reopening_the_list_never_composes_the_last_reads_empty_copy(
    monkeypatch,
) -> None:
    """Minor 3: "No writes yet." from the previous visit is not composed while
    the reopened list reads again. RED on 81d4b04e46: ``write_receipts_read``
    stayed set, so the reopen composed the old empty copy before its read."""
    composed = _record_roots_compositions(monkeypatch)
    hold = asyncio.Event()
    state = {"reads": 0, "hold": False}

    async def write_receipts(root_id: str, *, limit: int = 20):
        state["reads"] += 1
        if state["hold"]:
            await hold.wait()
        return ()

    host = _library_host(write_receipts)
    async with host.run_test(size=(160, 45)) as pilot:
        try:
            screen = await _open_manage_sync_folders(host, pilot)
            await _wait_for_condition(
                pilot,
                lambda: "No writes yet" in _frame(host),
                message="the first visit never read an empty history",
            )
            screen.query_one("#notes-sync-roots-back", Button).press()
            await _wait_for_selector(
                screen, pilot, "#library-notes-manage-sync-folders"
            )
            await _wait_for_condition(
                pilot,
                lambda: not screen.query("#notes-sync-receipts-heading"),
                message="‹ Notes never left Manage sync folders",
            )
            composed.clear()
            state["hold"] = True
            screen.query_one("#library-notes-manage-sync-folders", Button).press()
            await _until(
                lambda: any("notes-sync-receipts-heading" in ids for ids in composed),
                "the reopened list never composed while its read ran",
            )
            assert state["reads"] == 2 and not hold.is_set()
            assert not any("notes-sync-receipts-empty" in ids for ids in composed), (
                "the previous visit's 'No writes yet' was composed before the "
                "reopened list's read answered"
            )
            hold.set()
            await _wait_for_condition(
                pilot,
                lambda: "No writes yet" in _frame(host),
                message="the reopened list never showed its own read",
            )
        finally:
            hold.set()


async def test_long_paths_and_a_failing_reread_never_stick_or_exit() -> None:
    """Critical 1 on the real screen, open path and worker path.

    A long path opens as a shortened receipt, never a "Reading…" that never
    ends; a background re-read (here the settled-runtime one) over the same
    path keeps it; and a background re-read that raises is logged while the
    app keeps running (Textual exits the app when a worker raises). RED on
    81d4b04e46: the open read raised, so the list stayed on "Reading sync
    history…".
    """
    from loguru import logger

    state = {"reads": 0}

    async def write_receipts(root_id: str, *, limit: int = 20):
        state["reads"] += 1
        return (_long_receipt(),)

    records: list[str] = []
    sink = logger.add(lambda message: records.append(str(message)), level="WARNING")
    host = _library_host(write_receipts)
    try:
        async with host.run_test(size=(160, 45)) as pilot:
            screen = await _open_manage_sync_folders(host, pilot)
            await _wait_for_condition(
                pilot,
                lambda: "note.md · Long" in " ".join(_frame(host).split()),
                message=lambda: (
                    "the open list never showed the long-path receipt; it says "
                    + (
                        "'Reading sync history…'"
                        if "Reading sync history" in " ".join(_frame(host).split())
                        else "something else"
                    )
                ),
            )
            painted = " ".join(_frame(host).split())
            assert "Reading sync history" not in painted
            assert "Couldn't read sync history" not in painted

            screen.refresh_notes_sync_runtime()
            await _wait_for_condition(
                pilot,
                lambda: state["reads"] == 2,
                message="the settled runtime never re-read Receipts",
            )
            await pilot.pause()
            assert host.return_code is None
            assert "note.md · Long" in " ".join(_frame(host).split())

            controller = screen._library_notes_sync_controller

            async def refused() -> None:
                raise RuntimeError("receipts_projection_failed")

            controller.refresh_receipts = refused
            screen.refresh_notes_sync_runtime()
            await _wait_for_condition(
                pilot,
                lambda: host.return_code is not None
                or any("error_type=RuntimeError" in r for r in records),
                message="the failing re-read neither exited nor was logged",
            )
            assert host.return_code is None, "a failing re-read exited the app"
            await pilot.pause()
            assert host.return_code is None, "a failing re-read exited the app"
            assert "note.md · Long" in " ".join(_frame(host).split())
    finally:
        logger.remove(sink)


async def test_back_from_a_review_rereads_receipts_on_the_list() -> None:
    """Fix round 1 (Minor 3): every arrival at Manage sync folders reads
    Receipts. ‹ Sync folders from a review opened on the list used to show
    whatever the last read said -- here, nothing -- while the review may just
    have written. RED on 81d4b04e46: no read follows ‹ Sync folders, so the
    write never shows."""
    runtime = _Runtime()
    state = {"reads": 0}

    async def write_receipts(root_id: str, *, limit: int = 20):
        state["reads"] += 1
        return () if state["reads"] == 1 else (_sam(),)

    runtime.write_receipts = write_receipts
    # The runtime offers this root's review, so the row's Review opens it.
    root = NotesSyncRootRuntimeSnapshot("root-1", "changes_available", "review_changes")
    runtime.snapshot = lambda: NotesSyncRuntimeSnapshot("active", "sync_now", (root,))
    app = _build_test_app()
    _seed_conversations(app, _two_conversations(), notes=_two_notes())
    app.notes_sync_runtime_owner = runtime
    host = LibraryProductionCSSHarness(app)
    async with host.run_test(size=(160, 45)) as pilot:
        screen = await _open_manage_sync_folders(host, pilot)
        await _wait_for_condition(
            pilot,
            lambda: "No writes yet" in _frame(host),
            message="the list never read an empty history on opening",
        )
        screen.query_one("#notes-sync-root-review-0", Button).press()
        back = await _wait_for_selector(screen, pilot, "#notes-sync-back")
        await _wait_for_condition(
            pilot,
            lambda: "Sync folders" in str(
                screen.query_one("#notes-sync-back", Button).label
            ),
            message="the review never offered ‹ Sync folders",
        )
        back = screen.query_one("#notes-sync-back", Button)
        assert state["reads"] == 1
        back.press()
        await _wait_for_condition(
            pilot,
            lambda: "Wrote note to file" in _frame(host),
            message="‹ Sync folders never re-read Receipts",
        )
        assert state["reads"] == 2
        painted = " ".join(_frame(host).split())
        assert "No writes yet" not in painted
        assert "Reading sync history" not in painted
