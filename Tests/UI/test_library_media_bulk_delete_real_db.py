"""Real-DB reproduction for task-31220: the bulk-delete write, as seen by a fresh reader.

Critique #5 reported a ``✓ deleted · 1 item · in Trash`` receipt over a row a
direct DB query still showed with ``is_trash=0``. These tests answer three
factual questions against a REAL ``MediaDatabase`` under ``tmp_path`` and a
REAL mounted ``LibraryScreen`` (never the user's database):

1. is the write visible to a *fresh* connection right after the receipt?
2. can a long-lived ``MediaDatabase`` opened before the commit (the
   assessments' own read method) still report the OLD value?
3. under a contended write lock, does the receipt correctly stay empty and
   the ``_library_media_bulk_delete_in_flight`` interlock release?

The oracle is always a brand-new ``sqlite3.connect`` -- never the connection
the app wrote through.
"""

import sqlite3
import threading
from contextlib import contextmanager

import pytest
from loguru import logger
from textual.widgets import Button, Static

from tldw_chatbook.DB.Client_Media_DB_v2 import MediaDatabase
from tldw_chatbook.Media import LocalMediaReadingService, MediaReadingScopeService
from tldw_chatbook.UI.Library_Modules.library_media_controller import (
    LibraryMediaController,
)
from tldw_chatbook.UI.Screens.library_screen import LibraryScreen
from Tests.UI.app_factory import _build_test_app
from Tests.UI.test_library_shell import (
    LibraryHarness,
    _painted_text,
    _seed_conversations,
    _wait_for_condition,
    _wait_for_library_shell,
    _wait_for_selector,
)


def _seed(db: MediaDatabase, count: int) -> list[int]:
    """Insert ``count`` active media rows, returning their backing ids."""
    ids: list[int] = []
    for index in range(count):
        media_id, _, _ = db.add_media_with_keywords(
            title=f"BulkDelete seed {index}",
            content=f"bulk delete seed body {index} unique",
            media_type="article",
            keywords=["bulk"],
        )
        ids.append(int(media_id))
    return ids


def _real_media_host(tmp_path, *, items: int):
    """Mount a real ``LibraryScreen`` over a real file-backed ``MediaDatabase``.

    Returns ``(host, screen, db, db_path)``. The screen is built before mount
    so callers hold it without querying the screen stack; ``screen_media_ids``
    is only meaningful once ``_browse_media`` has applied a Media page.
    """
    db_path = str(tmp_path / "media.db")
    db = MediaDatabase(db_path=db_path, client_id="task-31220")
    _seed(db, items)

    app = _build_test_app()
    app.library_new_profile_admission = False
    _seed_conversations(app, [], media=[])
    app.media_reading_scope_service = MediaReadingScopeService(
        LocalMediaReadingService(db), None
    )
    # Record notifications instead of routing them through a non-running App.
    notified: list[tuple[str, dict]] = []
    app.notify = lambda message, **kwargs: notified.append((str(message), kwargs))
    app.library_media_notifications = notified

    screen = LibraryScreen(app)
    host = LibraryHarness(app, screen=screen)
    return host, screen, db, db_path


async def _browse_media(screen, pilot) -> None:
    """Open Browse ▸ Media and wait for a real page to apply."""
    await _wait_for_library_shell(screen, pilot)
    screen.query_one("#library-row-browse-media", Button).press()
    controller = screen._library_media_browse_controller
    await _wait_for_condition(
        pilot,
        lambda: controller.applied_result is not None,
        message="Media page never applied from the real service.",
    )


def screen_media_ids(screen) -> tuple[str, ...]:
    """The canonical ``local:media:<id>`` ids the Media list is showing."""
    return tuple(
        str(item["id"])
        for item in screen._library_media_browse_controller.retained_items
    )


def _backing(media_id: str) -> int:
    return int(media_id.rsplit(":", 1)[1])


def _fresh_is_trash(db_path: str, media_id: int) -> int:
    """Read ``is_trash`` over a BRAND NEW connection -- the durable oracle."""
    conn = sqlite3.connect(db_path)
    try:
        row = conn.execute(
            "SELECT is_trash FROM Media WHERE id=?", (media_id,)
        ).fetchone()
    finally:
        conn.close()
    return int(row[0])


async def _run_bulk_delete(screen, media_ids: tuple[str, ...]) -> None:
    """Drive the worker body exactly as ``handle_library_media_bulk_delete_confirm``
    does: arm the interlock and open the mutation fence first."""
    screen._media_state.bulk_delete_in_flight = True
    screen._media_controller._begin_library_media_mutation()
    await LibraryMediaController._delete_library_media_selection(
        screen._media_controller, media_ids
    )


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile  # TASK-41772: _build_test_app reads config
async def test_bulk_delete_write_is_visible_to_a_fresh_reader_and_receipt_matches(
    tmp_path,
):
    """Finding 1: single-instance, a ✓ receipt implies a durable is_trash=1."""
    host, screen, db, db_path = _real_media_host(tmp_path, items=3)
    try:
        async with host.run_test(size=(235, 52)) as pilot:
            await _browse_media(screen, pilot)
            ids = screen_media_ids(screen)
            assert len(ids) == 3
            target = ids[0]
            assert _fresh_is_trash(db_path, _backing(target)) == 0

            await _run_bulk_delete(screen, (target,))
            await pilot.pause()

            assert _fresh_is_trash(db_path, _backing(target)) == 1
            assert screen._media_state.delete_receipt_ids == (target,)
            assert screen._media_state.bulk_delete_in_flight is False
            assert host.app_instance.library_media_notifications == []
            # Every other seeded row is untouched.
            for other in ids[1:]:
                assert _fresh_is_trash(db_path, _backing(other)) == 0
    finally:
        db.close_connection()


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile  # TASK-41772: _build_test_app reads config
async def test_long_lived_reader_connection_can_miss_the_write_the_receipt_reports(
    tmp_path,
):
    """Finding 2: reproduces the critique-#5 assessments' read method -- a
    ``MediaDatabase`` opened (and read through) BEFORE the app's commit. The
    fresh connection is the oracle; whatever the long-lived reader sees is
    recorded, not asserted."""
    host, screen, db, db_path = _real_media_host(tmp_path, items=2)
    reader = MediaDatabase(db_path=db_path, client_id="assessor")
    try:
        async with host.run_test(size=(235, 52)) as pilot:
            await _browse_media(screen, pilot)
            ids = screen_media_ids(screen)
            target = ids[0]
            backing = _backing(target)

            before = reader.get_media_by_id(backing, include_trash=True)
            assert int(before["is_trash"]) == 0  # the reader is open and warm

            await _run_bulk_delete(screen, (target,))
            await pilot.pause()

            assert screen._media_state.delete_receipt_ids == (target,)
            stale_view = int(
                reader.get_media_by_id(backing, include_trash=True)["is_trash"]
            )
            fresh_view = _fresh_is_trash(db_path, backing)
            print(
                f"[task-31220] long-lived reader saw is_trash={stale_view}; "
                f"fresh connection saw is_trash={fresh_view}"
            )
            assert fresh_view == 1
    finally:
        reader.close_connection()
        db.close_connection()


@contextmanager
def _writer_slot_held(other: MediaDatabase):
    """Hold ``other``'s writer slot on a thread of its own.

    Another app instance is another process. Here it must at least be another
    thread: storage admission of an open ``transaction()`` is kept per thread
    and task, so one held on the event loop's thread fails every other task's
    config read with ``RecoveryRequired('operation_provenance_invalid')``
    (TASK-41772).

    Yields:
        Whether the holder's connection really is inside its transaction.
    """
    entered, release = threading.Event(), threading.Event()
    in_transaction: list[bool] = []

    def hold() -> None:
        with other.transaction(immediate=True) as held:
            in_transaction.append(held.in_transaction)
            entered.set()
            release.wait(timeout=60)
        other.close_connection()

    holder = threading.Thread(target=hold, daemon=True)
    holder.start()
    try:
        assert entered.wait(timeout=30), "The second instance never took the slot."
        yield in_transaction[0]
        assert holder.is_alive(), "The slot was not held to the end."
    finally:
        release.set()
        holder.join(timeout=30)


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile  # TASK-41772: _build_test_app reads config
async def test_contended_write_never_paints_a_success_receipt(tmp_path):
    """Finding 3: another instance holds the write lock -- no ✓, the per-item
    failure is logged and notified, and the interlock still releases.

    The contended write fails immediately -- measured 1.05s for the test
    body, so no busy timeout is waited out. ``mark_as_trash`` runs under the
    house DEFERRED ``BEGIN``, and SQLite cannot park a read transaction
    waiting to upgrade to a writer (it would deadlock), so the promotion
    returns ``SQLITE_BUSY`` at once rather than honouring ``busy_timeout``.

    Qodo on #2412: the writer slot is reserved through the project's own
    ``transaction(immediate=True)`` on a SECOND independent
    ``MediaDatabase`` -- the contention a user actually hits is between two
    app instances, not between the app and a hand-rolled connection, and
    the context manager's exit releases the lock on every path.
    """
    host, screen, db, db_path = _real_media_host(tmp_path, items=2)
    other = MediaDatabase(db_path=db_path, client_id="other-instance")
    warnings: list[dict] = []
    sink = logger.add(
        lambda message: warnings.append(dict(message.record)),
        level="WARNING",
        filter=lambda record: record["name"].endswith(
            ("library_screen", "library_media_controller")
        ),
    )
    try:
        with _writer_slot_held(other) as in_transaction:
            # The lock is genuinely held, not merely requested: only the
            # IMMEDIATE begin reserves the writer slot (control run: with
            # ``immediate=False`` the app's delete succeeds and paints
            # ``('local:media:2',)``).
            assert in_transaction is True
            async with host.run_test(size=(235, 52)) as pilot:
                await _browse_media(screen, pilot)
                ids = screen_media_ids(screen)
                target = ids[0]

                await _run_bulk_delete(screen, (target,))
                await pilot.pause()

                assert screen._media_state.delete_receipt_ids == ()
                assert screen._media_state.bulk_delete_in_flight is False
                assert _fresh_is_trash(db_path, _backing(target)) == 0
                notified = host.app_instance.library_media_notifications
                # TASK-34000.32 (ADR-067 amendment point 4): a refused item
                # leaves the selection, and the warning says so.
                title = db.get_media_by_id(_backing(target))["title"]
                assert [message for message, _ in notified] == [
                    f'Could not delete 1 of 1 selected media item ("{title}"); '
                    "it left the selection."
                ]
                assert all(
                    kwargs.get("severity") == "warning" for _, kwargs in notified
                )
                # The per-item failure itself, not just its aggregate side
                # effects: the delete loop's own warning must have been raised.
                assert "Failed to delete Library media item in bulk delete." in [
                    record["message"] for record in warnings
                ]
        # The interlock the contention raised is released with the lock: a
        # fresh writer succeeds where the contended one was refused.
        with other.transaction(immediate=True):
            pass
    finally:
        logger.remove(sink)
        other.close_connection()
        db.close_connection()


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile  # TASK-41772: _build_test_app reads config
async def test_rows_still_open_while_the_page_sits_behind_the_stale_gate(tmp_path):
    """task-31220: recovery is never gated by what it recovers from.

    Critique #5 sat behind ``Media changed; retry to load a current page.``
    with every row disabled -- the gate is about a page whose ORDER and
    MEMBERSHIP may have moved, which says nothing about whether an item the
    list is still showing can be read. Pressing a row must load it.
    """
    host, screen, db, db_path = _real_media_host(tmp_path, items=3)
    try:
        async with host.run_test(size=(235, 52)) as pilot:
            await _browse_media(screen, pilot)
            controller = screen._library_media_browse_controller
            target = screen_media_ids(screen)[1]

            # Exactly the state a committed bulk delete leaves behind.
            screen._media_controller._begin_library_media_mutation()
            controller.reconcile_committed_mutation(remove_ids=())
            screen._media_state.mutation_scope = None
            screen._media_state.mutation_authority = None
            screen._media_controller._sync_library_media_browse_state(None)
            await pilot.pause()

            assert controller.freshness == "stale"
            assert controller.stale_copy == (
                "Media changed; retry to load a current page."
            )
            assert screen._media_state.bulk_delete_in_flight is False

            row = next(
                button
                for button in screen.query(".library-media-row")
                if str(getattr(button, "media_id", "")) == target
            )
            assert row.disabled is False
            row.press()
            await pilot.pause()

            assert screen._media_state.selected_media_id == target
    finally:
        db.close_connection()


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile  # TASK-41772: _build_test_app reads config
async def test_retry_paints_a_new_reason_every_time_the_refresh_fails(tmp_path):
    """Step 5's substitute for the live outage: a failing request seam.

    The briefed live simulation (a scratch profile whose media DB path is a
    directory) cannot reach this state at all -- with no first page there is
    no stale gate, only the cold ``Couldn't load media`` error. So the outage
    is injected here instead, at the real mounted surface: a real page
    applies, the service then times out, and the pager's own status Static is
    read after each of two Retry presses.
    """
    host, screen, db, db_path = _real_media_host(tmp_path, items=3)
    try:
        async with host.run_test(size=(235, 52)) as pilot:
            await _browse_media(screen, pilot)
            controller = screen._library_media_browse_controller

            # Stale the page exactly as a committed mutation does.
            screen._media_controller._begin_library_media_mutation()
            controller.reconcile_committed_mutation(remove_ids=())
            screen._media_state.mutation_scope = None
            screen._media_state.mutation_authority = None
            screen._media_controller._sync_library_media_browse_state(None)
            await pilot.pause()
            status = screen.query_one("#library-media-status", Static)
            assert "Media changed" in str(status.renderable)

            service = host.app_instance.media_reading_scope_service

            outages: list[None] = []

            async def _times_out(**_kwargs):
                outages.append(None)
                raise TimeoutError

            service.search_media = _times_out

            painted: list[str] = []
            for attempt in (1, 2):
                screen.query_one("#library-media-retry", Button).press()
                # Not loading until the press is handled, too (TASK-41772).
                await _wait_for_condition(
                    pilot,
                    lambda n=attempt: len(outages) == n and not controller.loading,
                    message="The failed retry never settled.",
                )
                await pilot.pause()
                painted.append(
                    str(screen.query_one("#library-media-status", Static).renderable)
                )

            assert painted == ["Couldn't retry · timed out"] * 2
            # Recovery is never gated by what it recovers from.
            rows = screen.query(".library-media-row")
            assert len(rows) == 3
            assert all(row.disabled is False for row in rows)
            assert screen.query_one("#library-media-retry", Button).disabled is False
    finally:
        db.close_connection()


def _painted_rail_media_count(host, screen) -> str:
    """The rail's ``Media (N)`` row exactly as the compositor paints it."""
    row = screen.query_one("#library-row-browse-media", Button)
    return " ".join(_painted_text(host, row.region).split())


async def _wait_for_painted_media_count(host, screen, pilot, count: int) -> None:
    """Wait until the rail paints this count; the row may be remounting."""
    await _wait_for_condition(
        pilot,
        lambda: f"Media ({count})" in _painted_rail_media_count(host, screen),
        message=lambda: (
            f"The rail painted {_painted_rail_media_count(host, screen)!r}, "
            f"not Media ({count})."
        ),
    )


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile  # TASK-41772: _build_test_app reads config
async def test_rail_media_count_returns_to_the_restored_total_after_undo(tmp_path):
    """task-31943 AC#1/#2: the rail's painted ``Media N`` after delete + Undo.

    Live (PR E Task 3, 2026-09-05) the rail kept the post-delete number
    after Undo restored the rows. The count and the row sample are two
    different things -- the count is the library TOTAL, the sample is a
    bounded recent list -- and Undo derived its increment from the sample's
    de-dup result instead of from what was actually restored.

    The oracle here is the PAINTED rail row, not ``_local_source_counts``.
    """
    host, screen, db, db_path = _real_media_host(tmp_path, items=3)
    try:
        async with host.run_test(size=(235, 52)) as pilot:
            await _browse_media(screen, pilot)
            ids = screen_media_ids(screen)
            assert len(ids) == 3
            await _wait_for_painted_media_count(host, screen, pilot, 3)

            await _run_bulk_delete(screen, ids[:2])
            await pilot.pause()
            assert screen._media_state.delete_receipt_ids == ids[:2]
            await _wait_for_painted_media_count(host, screen, pilot, 1)

            screen.query_one("#library-media-bulk-delete-undo", Button).press()
            # The flag is also clear until the press is handled; only a
            # finished Undo has consumed the receipt (TASK-41772).
            await _wait_for_condition(
                pilot,
                lambda: (
                    not screen._media_state.bulk_delete_in_flight
                    and screen._media_state.delete_receipt_ids == ()
                ),
                message="The bulk-delete Undo never settled.",
            )
            await pilot.pause()

            # Both restored rows are durably back...
            for media_id in ids[:2]:
                assert _fresh_is_trash(db_path, _backing(media_id)) == 0
            # ...and the rail says so, without leaving the screen.
            await _wait_for_painted_media_count(host, screen, pilot, 3)
    finally:
        db.close_connection()


# --- TASK-34000.32 (L-19, ADR-067 amendment point 4; Task 6 review I-1) -----
# ``LocalMediaReadingService.delete_media_item`` answers ``ok`` for an id that
# is already in Trash, so a bulk Delete counted an item trashed elsewhere as
# its own: in the confirm, on the receipt, off the rail, and back on Undo.

_WARNING = {"severity": "warning", "markup": False}


def _delete_skipped(db: MediaDatabase, media_id: str) -> str:
    """Delete's named report for one item gone elsewhere (fix round 2)."""
    title = db.get_media_by_id(_backing(media_id), include_trash=True)["title"]
    return (
        f'Delete skipped 1 selected item that is no longer in the Library ("{title}"); '
        "it left the selection."
    )


async def _select_media_rows(screen, pilot, count: int) -> tuple[str, ...]:
    """Enter select mode and check the first ``count`` rows, in order."""
    await _wait_for_selector(screen, pilot, "#library-media-row-0")
    screen.query_one("#library-media-select-toggle", Button).press()
    await _wait_for_selector(screen, pilot, "#library-media-select-all")
    await _wait_for_selector(screen, pilot, "#library-media-row-0")
    for index in range(count):
        screen.query_one(f"#library-media-row-{index}", Button).press()
    await _wait_for_condition(
        pilot,
        lambda: screen._media_state.row_selection.count == count,
        message="The basket never filled.",
    )
    return screen._media_state.row_selection.ordered_ids


async def _trash_elsewhere(host, screen, pilot, db, media_id: str, *, rail: int) -> None:
    """Trash ``media_id`` behind the screen's back, then re-read the Library's
    counts the way a resume does, so the rail is true before the delete."""
    assert db.mark_as_trash(_backing(media_id)) is True
    await screen._refresh_local_source_snapshot().wait()  # an exclusive @work
    await _wait_for_painted_media_count(host, screen, pilot, rail)


def _painted_copy(host, screen, selector: str) -> str:
    widget = screen.query_one(selector, Static)
    return " ".join(_painted_text(host, widget.region).split())


async def _confirm_bulk_delete(screen, pilot) -> None:
    screen.query_one("#library-media-bulk-delete-confirm", Button).press()
    await _wait_for_condition(
        pilot,
        lambda: (
            not screen._media_state.bulk_delete_in_flight
            and screen._media_state.delete_receipt_ids != ()
        ),
        message="The bulk delete never settled on a receipt.",
    )
    await _wait_for_condition(
        pilot,
        lambda: bool(screen.query("#library-media-bulk-delete-receipt-copy")),
        message="The receipt never painted.",
    )
    await pilot.pause()


async def _undo_bulk_delete(screen, pilot) -> None:
    screen.query_one("#library-media-bulk-delete-undo", Button).press()
    await _wait_for_condition(
        pilot,
        lambda: (
            not screen._media_state.bulk_delete_in_flight
            and screen._media_state.delete_receipt_ids == ()
        ),
        message="The bulk-delete Undo never settled.",
    )
    await pilot.pause()


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile  # TASK-41772: _build_test_app reads config
async def test_bulk_delete_names_and_drops_an_item_trashed_before_it_armed(tmp_path):
    """Arming Delete resolves the basket: the item trashed elsewhere is named
    and leaves the selection, the confirm and the receipt count the rest, the
    rail drops by what this delete trashed, and Undo leaves the item in Trash.

    RED on ffc5ada61a: Delete armed without a word (``No Delete notice: []``).
    """
    host, screen, db, db_path = _real_media_host(tmp_path, items=4)
    notified = host.app_instance.library_media_notifications
    try:
        async with host.run_test(size=(235, 52)) as pilot:
            await _browse_media(screen, pilot)
            await _wait_for_painted_media_count(host, screen, pilot, 4)
            gone, *kept = await _select_media_rows(screen, pilot, 3)
            await _trash_elsewhere(host, screen, pilot, db, gone, rail=3)

            screen.query_one("#library-media-delete-selected", Button).press()
            await _wait_for_condition(
                pilot,
                lambda: _delete_skipped(db, gone) in [message for message, _ in notified],
                message=lambda: f"No Delete notice: {notified!r}",
            )
            assert gone not in screen._media_state.row_selection.ids
            await _wait_for_condition(
                pilot,
                lambda: bool(screen.query("#library-media-bulk-delete-confirm-copy")),
                message="The confirm never armed.",
            )
            await pilot.pause()
            copy = _painted_copy(host, screen, "#library-media-bulk-delete-confirm-copy")
            assert "Delete 2 selected items?" in copy, copy

            await _confirm_bulk_delete(screen, pilot)
            assert screen._media_state.delete_receipt_ids == tuple(kept)
            receipt = _painted_copy(host, screen, "#library-media-bulk-delete-receipt-copy")
            assert "deleted · 2 items · in Trash" in receipt, receipt
            # 4 seeded, 1 trashed elsewhere (the rail already knew), 2 here.
            await _wait_for_painted_media_count(host, screen, pilot, 1)

            await _undo_bulk_delete(screen, pilot)
            assert _fresh_is_trash(db_path, _backing(gone)) == 1
            assert [_fresh_is_trash(db_path, _backing(k)) for k in kept] == [0, 0]
            await _wait_for_painted_media_count(host, screen, pilot, 3)
            assert notified == [(_delete_skipped(db, gone), _WARNING)]
    finally:
        db.close_connection()


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile  # TASK-41772: _build_test_app reads config
async def test_bulk_delete_confirm_drops_an_item_trashed_after_it_armed(tmp_path):
    """The confirm resolves the basket again right before the delete calls:
    an item trashed elsewhere while the question stood is named and dropped,
    and the receipt, the rail and Undo cover only what this delete trashed.

    RED on ffc5ada61a: the confirm went through without a word (the notice
    assert after it failed on ``[]``).
    """
    host, screen, db, db_path = _real_media_host(tmp_path, items=4)
    notified = host.app_instance.library_media_notifications
    try:
        async with host.run_test(size=(235, 52)) as pilot:
            await _browse_media(screen, pilot)
            await _wait_for_painted_media_count(host, screen, pilot, 4)
            first, gone, last = await _select_media_rows(screen, pilot, 3)

            screen.query_one("#library-media-delete-selected", Button).press()
            await _wait_for_condition(
                pilot,
                lambda: bool(screen.query("#library-media-bulk-delete-confirm-copy")),
                message="The confirm never armed.",
            )
            await pilot.pause()
            copy = _painted_copy(host, screen, "#library-media-bulk-delete-confirm-copy")
            assert "Delete 3 selected items?" in copy, copy
            await _trash_elsewhere(host, screen, pilot, db, gone, rail=3)
            assert screen._media_state.confirming_bulk_delete is True

            await _confirm_bulk_delete(screen, pilot)
            assert _delete_skipped(db, gone) in [message for message, _ in notified], notified
            assert gone not in screen._media_state.row_selection.ids
            assert screen._media_state.delete_receipt_ids == (first, last)
            receipt = _painted_copy(host, screen, "#library-media-bulk-delete-receipt-copy")
            assert "deleted · 2 items · in Trash" in receipt, receipt
            await _wait_for_painted_media_count(host, screen, pilot, 1)

            await _undo_bulk_delete(screen, pilot)
            assert _fresh_is_trash(db_path, _backing(gone)) == 1
            assert [_fresh_is_trash(db_path, _backing(k)) for k in (first, last)] == [0, 0]
            await _wait_for_painted_media_count(host, screen, pilot, 3)
            assert notified == [(_delete_skipped(db, gone), _WARNING)]
    finally:
        db.close_connection()


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile  # TASK-41772: _build_test_app reads config
async def test_bulk_delete_never_claims_an_item_trashed_during_its_own_calls(
    tmp_path, monkeypatch
):
    """Task 6b review, minor 1: the confirm's read cannot see an item another
    writer trashes while the per-item calls run. The local trash call now
    says so (``already_trashed``), and the loop treats that item as not
    trashed by this delete: named, kept off the receipt and the rail
    decrement, and left in Trash by Undo.

    RED on 5e8d022ccc: the receipt named all three items.
    """
    host, screen, db, db_path = _real_media_host(tmp_path, items=4)
    notified = host.app_instance.library_media_notifications
    service = host.app_instance.media_reading_scope_service
    real_delete = service.delete_media_item
    try:
        async with host.run_test(size=(235, 52)) as pilot:
            await _browse_media(screen, pilot)
            await _wait_for_painted_media_count(host, screen, pilot, 4)
            first, gone, last = await _select_media_rows(screen, pilot, 3)
            raced: list[int] = []

            async def racing_delete(**kwargs):
                # The other writer lands after the confirm's read, while this
                # delete is still working through its calls.
                if not raced:
                    raced.append(_backing(gone))
                    assert db.mark_as_trash(_backing(gone)) is True
                return await real_delete(**kwargs)

            monkeypatch.setattr(service, "delete_media_item", racing_delete)
            screen.query_one("#library-media-delete-selected", Button).press()
            await _wait_for_condition(
                pilot,
                lambda: bool(screen.query("#library-media-bulk-delete-confirm")),
                message="The confirm never armed.",
            )
            await pilot.pause()
            await _confirm_bulk_delete(screen, pilot)

            assert raced == [_backing(gone)]
            assert screen._media_state.delete_receipt_ids == (first, last)
            receipt = _painted_copy(host, screen, "#library-media-bulk-delete-receipt-copy")
            assert "deleted · 2 items · in Trash" in receipt, receipt
            # The rail drops by what this delete trashed (4 - 2). The other
            # writer's trash is the next snapshot read's to count.
            await _wait_for_painted_media_count(host, screen, pilot, 2)
            assert notified == [(_delete_skipped(db, gone), _WARNING)]

            await _undo_bulk_delete(screen, pilot)
            assert _fresh_is_trash(db_path, _backing(gone)) == 1
            assert [_fresh_is_trash(db_path, _backing(k)) for k in (first, last)] == [0, 0]
    finally:
        db.close_connection()
