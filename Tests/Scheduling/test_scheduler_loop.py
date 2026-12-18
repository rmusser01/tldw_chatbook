"""Tests for the SchedulerLoop and PriorityQueue."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from unittest.mock import AsyncMock, patch

import pytest

from tldw_chatbook.Scheduling.db.scheduled_tasks_db import (
    DORMANT_TRANSFER_STATES,
    ScheduledTasksDB,
)
from tldw_chatbook.Scheduling.models import ScheduledTask, TaskStatus
from tldw_chatbook.Scheduling.scheduler.loop import SchedulerLoop
from tldw_chatbook.Scheduling.scheduler.queue import PriorityQueue
from tldw_chatbook.Scheduling.services.briefing_projection import BriefingProjection
from tldw_chatbook.Scheduling.services.watchlist_projection import WatchlistProjection

# The real emergency-stop reader uses the guarded config imported at collection.
# Retain that already-selected private source; per-test rebinding fails closed.
pytestmark = pytest.mark.bootstrap_profile


@pytest.fixture
def db(tmp_path):
    """Yield a temporary ScheduledTasksDB instance."""
    database = ScheduledTasksDB(tmp_path / "scheduler.db")
    try:
        yield database
    finally:
        database.close()


def _create_reminder(database, title, next_run_at, **kwargs):
    """Helper to create a one-time reminder task."""
    return database.create_reminder_task(
        owner_id="local",
        title=title,
        schedule_kind="one_time",
        next_run_at=next_run_at,
        **kwargs,
    )


# ---------------------------------------------------------------------------
# SchedulerLoop tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_scheduler_triggers_due_reminder(db):
    _create_reminder(db, "Test", "2026-01-01T00:00:00+00:00")
    handler = AsyncMock()
    loop = SchedulerLoop(
        db,
        handlers={"reminder": handler},
        clock=lambda: datetime(2026, 1, 1, tzinfo=timezone.utc),
    )
    loop.queue.load()
    await loop.tick()
    handler.assert_awaited_once()


@pytest.mark.asyncio
async def test_scheduler_does_not_trigger_future_reminder(db):
    _create_reminder(db, "Future", "2026-01-02T00:00:00+00:00")
    handler = AsyncMock()
    loop = SchedulerLoop(
        db,
        handlers={"reminder": handler},
        clock=lambda: datetime(2026, 1, 1, tzinfo=timezone.utc),
    )
    loop.queue.load()
    await loop.tick()
    handler.assert_not_awaited()


@pytest.mark.asyncio
async def test_scheduler_ignores_disabled_reminder(db):
    _create_reminder(db, "Disabled", "2026-01-01T00:00:00+00:00", enabled=False)
    handler = AsyncMock()
    loop = SchedulerLoop(
        db,
        handlers={"reminder": handler},
        clock=lambda: datetime(2026, 1, 1, tzinfo=timezone.utc),
    )
    loop.queue.load()
    await loop.tick()
    handler.assert_not_awaited()


@pytest.mark.asyncio
async def test_scheduler_dispatches_multiple_reminders_in_order(db):
    _create_reminder(db, "Second", "2026-01-01T00:00:02+00:00")
    _create_reminder(db, "First", "2026-01-01T00:00:01+00:00")
    _create_reminder(db, "Third", "2026-01-01T00:00:03+00:00")
    handler = AsyncMock()
    loop = SchedulerLoop(
        db,
        handlers={"reminder": handler},
        clock=lambda: datetime(2026, 1, 1, 0, 0, 5, tzinfo=timezone.utc),
    )
    loop.queue.load()
    await loop.tick()
    assert handler.await_count == 3
    titles = [call.args[0]["title"] for call in handler.await_args_list]
    assert titles == ["First", "Second", "Third"]


@pytest.mark.asyncio
async def test_scheduler_continues_after_handler_exception(db):
    _create_reminder(db, "First", "2026-01-01T00:00:00+00:00")
    _create_reminder(db, "Second", "2026-01-01T00:00:00+00:00")

    handler = AsyncMock(side_effect=[Exception("boom"), None])
    loop = SchedulerLoop(
        db,
        handlers={"reminder": handler},
        clock=lambda: datetime(2026, 1, 1, tzinfo=timezone.utc),
    )
    loop.queue.load()

    with patch("tldw_chatbook.Scheduling.scheduler.loop.logger") as mock_logger:
        await loop.tick()

    assert handler.await_count == 2
    mock_logger.exception.assert_called_once()


@pytest.mark.asyncio
async def test_scheduler_missing_handler_is_no_op(db):
    _create_reminder(db, "Orphan", "2026-01-01T00:00:00+00:00")
    loop = SchedulerLoop(
        db,
        handlers={},
        clock=lambda: datetime(2026, 1, 1, tzinfo=timezone.utc),
    )
    loop.queue.load()
    await loop.tick()


@pytest.mark.asyncio
async def test_scheduler_run_stop_lifecycle(db, tmp_path):
    _create_reminder(db, "Lifecycle", "2026-01-01T00:00:00+00:00")
    tick_finished = asyncio.Event()
    handler = AsyncMock()
    loop = SchedulerLoop(
        db,
        emergency_stop_path=tmp_path / "stop.json",
        handlers={"reminder": handler},
        poll_interval=60,
        clock=lambda: datetime(2026, 1, 1, tzinfo=timezone.utc),
    )

    # Stop wakes an idle loop. A handler returning still leaves the durable
    # dispatch write outstanding, which belongs to the tick, not shutdown.
    tick = loop.tick

    async def observe_tick():
        await tick()
        tick_finished.set()

    loop.tick = observe_tick
    task = asyncio.create_task(loop.run())
    try:
        # Native DB startup and first dispatch can outlast the shutdown budget.
        await asyncio.wait_for(tick_finished.wait(), timeout=10.0)
        loop.stop()
        await asyncio.wait_for(task, timeout=1.0)
    finally:
        loop.stop()
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
    handler.assert_awaited_once()


@pytest.mark.asyncio
async def test_scheduler_periodically_reloads_queue(db):
    _create_reminder(db, "Initial", "2026-01-01T00:00:00+00:00")
    handler = AsyncMock()
    loop = SchedulerLoop(
        db,
        handlers={"reminder": handler},
        poll_interval=0.001,
        clock=lambda: datetime(2026, 1, 1, tzinfo=timezone.utc),
        queue_reload_interval_ticks=2,
    )

    reloaded = asyncio.Event()
    owner = asyncio.get_running_loop()

    def signal_reload():
        if mock_load.call_count >= 2:
            owner.call_soon_threadsafe(reloaded.set)

    with patch.object(loop.queue, "load", side_effect=signal_reload) as mock_load:
        task = asyncio.create_task(loop.run())
        try:
            await asyncio.wait_for(reloaded.wait(), timeout=2)
        finally:
            loop.stop()
            await asyncio.wait_for(task, timeout=1.0)

    assert mock_load.call_count >= 2


def test_reload_requests_are_thread_safe_monotonic_tokens(db):
    """Concurrent callers receive unique request identities in request order."""
    loop = SchedulerLoop(db, handlers={})

    with ThreadPoolExecutor(max_workers=8) as pool:
        tokens = list(pool.map(lambda _index: loop.request_reload(), range(16)))

    assert all(token is not None for token in tokens)
    assert sorted(token.value for token in tokens) == list(range(1, 17))


@pytest.mark.asyncio
async def test_stopped_scheduler_never_acknowledges_reload_request(db):
    """A request token alone is not evidence that any queue load occurred."""
    loop = SchedulerLoop(db, handlers={})
    wait_for_reload = getattr(loop, "wait_for_reload", None)

    assert wait_for_reload is not None, "SchedulerLoop must expose bounded reload waits"
    token = loop.request_reload()
    assert await wait_for_reload(token, timeout=0.01) is False


@pytest.mark.asyncio
async def test_reload_request_wakes_sleeping_loop_and_waits_for_real_load(db):
    """A worker-thread request wakes a long-poll loop and acks after load."""
    loop = SchedulerLoop(db, handlers={}, poll_interval=60)

    loaded = asyncio.Event()
    owner = asyncio.get_running_loop()
    with patch.object(
        loop.queue, "load", side_effect=lambda: owner.call_soon_threadsafe(loaded.set)
    ) as load:
        task = asyncio.create_task(loop.run())
        await asyncio.wait_for(loaded.wait(), timeout=10)
        token = await asyncio.to_thread(loop.request_reload)

        assert await loop.wait_for_reload(token, timeout=0.5) is True
        assert load.call_count >= 2
        loop.stop()
        await asyncio.wait_for(task, timeout=1.0)


@pytest.mark.asyncio
async def test_reload_request_during_tick_is_not_erased_before_sleep(db, tmp_path):
    """A request racing an active handler still wakes the next queue load."""
    _create_reminder(db, "Busy", "2026-01-01T00:00:00+00:00")
    entered = asyncio.Event()
    release = asyncio.Event()

    async def handler(_task):
        entered.set()
        await release.wait()

    loop = SchedulerLoop(
        db,
        emergency_stop_path=tmp_path / "stop.json",
        handlers={"reminder": handler},
        poll_interval=60,
        clock=lambda: datetime(2026, 1, 1, tzinfo=timezone.utc),
    )
    task = asyncio.create_task(loop.run())
    await asyncio.wait_for(entered.wait(), timeout=10.0)

    token = await asyncio.to_thread(loop.request_reload)
    release.set()

    # Allow for durable ledger I/O, still well below the 60-second poll.
    assert await loop.wait_for_reload(token, timeout=5.0) is True
    loop.stop()
    await asyncio.wait_for(task, timeout=1.0)


@pytest.mark.asyncio
async def test_initial_load_coalesces_and_acknowledges_every_covered_token(db):
    """One successful load may acknowledge all requests captured before it."""
    loop = SchedulerLoop(db, handlers={}, poll_interval=60)
    first = loop.request_reload()
    second = loop.request_reload()

    loaded = asyncio.Event()
    owner = asyncio.get_running_loop()
    with patch.object(
        loop.queue, "load", side_effect=lambda: owner.call_soon_threadsafe(loaded.set)
    ) as load:
        task = asyncio.create_task(loop.run())
        await asyncio.wait_for(loaded.wait(), timeout=10)

        assert await loop.wait_for_reload(first, timeout=0.5) is True
        assert await loop.wait_for_reload(second, timeout=0.5) is True
        assert load.call_count == 1
        loop.stop()
        await asyncio.wait_for(task, timeout=1.0)


@pytest.mark.asyncio
async def test_failed_queue_load_never_acknowledges_covered_reload_token(db):
    """A raised queue load closes the loop without acknowledging its token."""
    loop = SchedulerLoop(db, handlers={}, poll_interval=60)

    loaded = asyncio.Event()
    owner = asyncio.get_running_loop()

    def fail_reload():
        if load.call_count > 1:
            raise RuntimeError("boom")
        owner.call_soon_threadsafe(loaded.set)

    with patch.object(loop.queue, "load", side_effect=fail_reload) as load:
        task = asyncio.create_task(loop.run())
        # Request only once the initial load has captured its coverage, so the
        # token belongs to the raising load. `running` alone is not that point:
        # since TASK-33620.15.24 storage admission resolves off the loop before
        # the initial load, and a request made then is (correctly) covered by
        # the initial, successful load.
        await asyncio.wait_for(loaded.wait(), timeout=10)
        token = loop.request_reload()

        assert await loop.wait_for_reload(token, timeout=0.5) is False
        with pytest.raises(RuntimeError, match="boom"):
            await task


# ---------------------------------------------------------------------------
# PriorityQueue tests
# ---------------------------------------------------------------------------


def test_queue_loads_and_sorts_due_reminders(db):
    _create_reminder(db, "B", "2026-01-01T00:00:02+00:00")
    _create_reminder(db, "A", "2026-01-01T00:00:01+00:00")
    queue = PriorityQueue(db)
    queue.load()

    assert len(queue) == 2
    assert queue.peek()["title"] == "A"


def test_queue_pop_due_returns_only_due_items(db):
    _create_reminder(db, "Due", "2026-01-01T00:00:00+00:00")
    _create_reminder(db, "Future", "2026-01-02T00:00:00+00:00")
    queue = PriorityQueue(db)
    queue.load()

    now = datetime(2026, 1, 1, tzinfo=timezone.utc)
    due = queue.pop_due(now)

    assert len(due) == 1
    assert due[0]["title"] == "Due"
    assert len(queue) == 1


def test_queue_push_maintains_order(db):
    queue = PriorityQueue(db)
    queue.push({"title": "Late", "next_run_at": "2026-01-01T00:00:02+00:00"})
    queue.push({"title": "Early", "next_run_at": "2026-01-01T00:00:01+00:00"})
    queue.push({"title": "Mid", "next_run_at": "2026-01-01T00:00:01.5+00:00"})

    titles = [
        item["title"]
        for item in queue.pop_due(datetime(2026, 1, 2, tzinfo=timezone.utc))
    ]
    assert titles == ["Early", "Mid", "Late"]


@pytest.mark.parametrize("count", [128, 512, 2048])
def test_catchup_drain_moves_only_linear_references(db, count):
    class CountedItems(list):
        visits = 0
        shifts = 0

        def __iter__(self):
            for item in super().__iter__():
                self.visits += 1
                yield item

        def pop(self, index=-1):
            if index == 0:
                self.shifts += len(self) - 1
            return super().pop(index)

        def __delitem__(self, key):
            if isinstance(key, slice):
                self.shifts += len(self) - key.indices(len(self))[1]
            super().__delitem__(key)

    queue = PriorityQueue(db)
    now = datetime(2026, 1, 1, tzinfo=timezone.utc)
    items = CountedItems(
        {"id": i, "next_run_at": now.isoformat()} for i in range(count)
    )
    items.extend({"id": i, "next_run_at": "2027-01-01"} for i in range(4))
    queue._items = items
    assert [row["id"] for row in queue.pop_due(now)] == list(range(count))
    assert items.visits + items.shifts <= 2 * (count + 4)
    assert len(queue) == 4
    before = items.visits
    assert queue.pop_due(now) == []
    assert items.visits - before <= 1


def test_queue_peek_returns_none_when_empty(db):
    queue = PriorityQueue(db)
    queue.load()
    assert queue.peek() is None


def test_queue_reload_rebuilds_from_database(db):
    _create_reminder(db, "Original", "2026-01-01T00:00:00+00:00")
    queue = PriorityQueue(db)
    queue.load()
    assert len(queue) == 1

    _create_reminder(db, "Added", "2026-01-01T00:00:01+00:00")
    queue.reload()
    assert len(queue) == 2


def test_queue_pop_due_skips_items_without_next_run_at(db):
    queue = PriorityQueue(db)
    queue.push({"title": "NoRunAt"})
    queue.push({"title": "Due", "next_run_at": "2026-01-01T00:00:00+00:00"})
    due = queue.pop_due(datetime(2026, 1, 1, tzinfo=timezone.utc))
    assert len(due) == 1
    assert due[0]["title"] == "Due"
    assert len(queue) == 0


def test_queue_pop_due_normalizes_naive_run_at(db):
    """TASK-38607: a naive run_at string used to raise TypeError at the
    comparison (naive <= aware), terminating tick()/run() on every
    restart. Naive stamps are interpreted as UTC, like the DB layer's
    ``_parse_utc_iso``."""
    queue = PriorityQueue(db)
    queue.push({"title": "NaiveDue", "next_run_at": "2026-01-01T00:00:00"})
    queue.push({"title": "Aware", "next_run_at": "2026-01-01T00:00:01+00:00"})

    due = queue.pop_due(datetime(2026, 1, 1, 0, 0, 30, tzinfo=timezone.utc))

    # The naive row (00:00:00) is treated as UTC and sorts before the
    # aware 00:00:01 row; both are due at 00:00:30.
    assert [item["title"] for item in due] == ["NaiveDue", "Aware"]
    assert len(queue) == 0


def test_queue_pop_due_skips_junk_run_at_without_raising(db):
    """A hand-edited junk timestamp must be skipped and logged like load()
    discards rows without a run time -- never raised out of pop_due."""
    queue = PriorityQueue(db)
    queue.push({"title": "Junk", "next_run_at": "not-a-timestamp"})
    queue.push({"title": "Due", "next_run_at": "2026-01-01T00:00:00+00:00"})

    due = queue.pop_due(datetime(2026, 1, 1, tzinfo=timezone.utc))

    assert [item["title"] for item in due] == ["Due"]
    assert len(queue) == 0


def test_queue_pop_due_tick_survives_poison_row(db):
    """The scheduler tick path (pop_due) survives a poison row and keeps
    dispatching the valid rows behind it (unit-level, no real loop)."""
    queue = PriorityQueue(db)
    queue.push({"title": "Poison", "next_run_at": "2026-01-01T00:00:00"})  # naive
    queue.push({"title": "Junk", "next_run_at": ""})  # discarded as no-run-at
    queue.push({"title": "Valid", "next_run_at": "2026-01-01T00:00:00+00:00"})

    due = queue.pop_due(datetime(2026, 1, 1, 1, tzinfo=timezone.utc))

    assert {item["title"] for item in due} == {"Poison", "Valid"}
    assert len(queue) == 0


# ---------------------------------------------------------------------------
# Automation-definition feed (schedules-handoff PR-2, Task 5)
# ---------------------------------------------------------------------------


def test_queue_arms_a_qualifying_automation_definition(db):
    """A local, configured, due `recurring_question` definition is a real
    queue row tagged `type="automation_definition"`, sorted alongside
    everything else -- not a projection (spec §7.2)."""
    def_id = db.create_automation_definition(
        owner_id="local",
        family="recurring_question",
        name="Daily standup question",
        next_run_at="2026-01-01T00:00:01+00:00",
    )
    _create_reminder(db, "Reminder", "2026-01-01T00:00:02+00:00")

    queue = PriorityQueue(db)
    queue.load()

    assert len(queue) == 2
    first = queue.peek()
    assert first["id"] == def_id
    assert first["type"] == "automation_definition"


@pytest.mark.parametrize("dormant_state", list(DORMANT_TRANSFER_STATES))
def test_queue_never_arms_a_dormant_transfer_automation_definition(db, dormant_state):
    """spec §6.1 ruling 2: only DORMANT_TRANSFER_STATES sit out (was "any
    non-NULL transfer_state" pre-PR-5; this test used the "to_server_sent"
    dormant state both before and after the correction, so its assertion
    is unchanged -- see the sibling arms_ test below for the corrected
    two-state exclusion's new coverage)."""
    def_id = db.create_automation_definition(
        owner_id="local",
        family="recurring_question",
        name="Mid-handoff",
        next_run_at="2026-01-01T00:00:01+00:00",
    )
    db.update_automation_definition(def_id, transfer_state=dormant_state)

    queue = PriorityQueue(db)
    queue.load()

    assert len(queue) == 0


@pytest.mark.parametrize("armed_state", ["to_server_pending", "to_server_failed"])
def test_queue_arms_a_non_dormant_transfer_automation_definition(db, armed_state):
    """Corrects the pre-PR-5 any-non-NULL exclusion (spec §6.1 ruling 2): a
    merely-queued or failed transfer keeps arming at the queue layer too."""
    def_id = db.create_automation_definition(
        owner_id="local",
        family="recurring_question",
        name="Queued or failed handoff",
        next_run_at="2026-01-01T00:00:01+00:00",
    )
    db.update_automation_definition(def_id, transfer_state=armed_state)

    queue = PriorityQueue(db)
    queue.load()

    assert [item["id"] for item in queue._items] == [def_id]


def test_queue_never_arms_a_server_scoped_automation_definition(db):
    """Defense in depth (Task 5 brief): the queue-level `is_server_scoped_owner`
    guard drops a server-owned definition even though the accessor's own
    `owner_id="local"` filter already would have."""
    db.create_automation_definition(
        owner_id="server:42",
        family="recurring_question",
        name="Server-owned",
        next_run_at="2026-01-01T00:00:01+00:00",
    )

    queue = PriorityQueue(db)
    queue.load()

    assert len(queue) == 0


@pytest.mark.parametrize("dormant_state", list(DORMANT_TRANSFER_STATES))
def test_queue_never_arms_a_dormant_transfer_reminder_default_path(db, dormant_state):
    """Reminder-side parity with the definitions guard above, default
    (no `now=`) load path -- spec §6.1 ruling 2."""
    armed_id = _create_reminder(db, "Armed", "2026-01-01T00:00:01+00:00")
    dormant_id = _create_reminder(db, "Dormant", "2026-01-01T00:00:02+00:00")
    db.update_reminder_task(dormant_id, transfer_state=dormant_state)

    queue = PriorityQueue(db)
    queue.load()

    ids = {item["id"] for item in queue._items}
    assert armed_id in ids
    assert dormant_id not in ids


@pytest.mark.parametrize("dormant_state", list(DORMANT_TRANSFER_STATES))
def test_queue_never_arms_a_dormant_transfer_reminder_due_before_path(
    db, dormant_state
):
    """Same guard, the back-compat `now=`-provided load path
    (`reminders_due_before`)."""
    now = datetime(2026, 1, 1, tzinfo=timezone.utc)
    armed_id = _create_reminder(db, "Armed", now.isoformat())
    dormant_id = _create_reminder(db, "Dormant", now.isoformat())
    db.update_reminder_task(dormant_id, transfer_state=dormant_state)

    queue = PriorityQueue(db)
    queue.load(now=now)

    ids = {item["id"] for item in queue._items}
    assert armed_id in ids
    assert dormant_id not in ids


@pytest.mark.asyncio
@pytest.mark.parametrize("dormant_state", list(DORMANT_TRANSFER_STATES))
async def test_dispatch_rechecks_transfer_state_after_the_queue_snapshot(
    db, dormant_state
):
    """Final review I6: `pop_due` filters the snapshot by time ALONE, so a
    transfer push landing between `queue.load()` and the actual dispatch
    (it CASes the row and creates the server task while an earlier task in
    the same due list is awaited) left the loop firing a row that was by
    then live on the server -- one local fire plus one server fire."""
    task_id = _create_reminder(db, "Moving", "2026-01-01T00:00:00+00:00")
    handler = AsyncMock()
    loop = SchedulerLoop(
        db,
        handlers={"reminder": handler},
        clock=lambda: datetime(2026, 1, 1, tzinfo=timezone.utc),
    )
    loop.queue.load()
    assert len(loop.queue) == 1, "armed at snapshot time"

    # The interleaving: the sync's push disarms the row after the
    # snapshot, before this tick reaches it.
    db.update_reminder_task(task_id, transfer_state=dormant_state)

    await loop.tick()

    handler.assert_not_awaited()


@pytest.mark.asyncio
async def test_dispatch_rechecks_owner_after_the_queue_snapshot(db):
    """Same window, the other half of "armed": a completed transfer flips
    `owner_id` to the server scope (ADR-077 single-owner execution)."""
    task_id = _create_reminder(db, "Moved", "2026-01-01T00:00:00+00:00")
    handler = AsyncMock()
    loop = SchedulerLoop(
        db,
        handlers={"reminder": handler},
        clock=lambda: datetime(2026, 1, 1, tzinfo=timezone.utc),
    )
    loop.queue.load()

    db.update_reminder_task(task_id, owner_id="server:1", server_id="srv-1")

    await loop.tick()

    handler.assert_not_awaited()


@pytest.mark.asyncio
async def test_dispatch_recheck_still_fires_an_unchanged_row(db):
    """The guard refuses only on a positively-read disqualifying row --
    the ordinary path must be untouched."""
    _create_reminder(db, "Normal", "2026-01-01T00:00:00+00:00")
    handler = AsyncMock()
    loop = SchedulerLoop(
        db,
        handlers={"reminder": handler},
        clock=lambda: datetime(2026, 1, 1, tzinfo=timezone.utc),
    )
    loop.queue.load()

    await loop.tick()

    handler.assert_awaited_once()


class _FakeWatchlistProjection(WatchlistProjection):
    """Projection stub that returns canned jobs without touching SubscriptionsDB."""

    def __init__(self, jobs):
        # Bypass the base-class __init__ which expects a SubscriptionsDB.
        self._jobs = jobs

    def list_jobs(self, owner_id: str = "local") -> list[ScheduledTask]:
        return list(self._jobs)


@pytest.mark.asyncio
async def test_tick_dispatches_reminder_by_default_type(db):
    _create_reminder(db, "Untyped", "2026-01-01T00:00:00+00:00")
    handler = AsyncMock()
    loop = SchedulerLoop(
        db,
        handlers={"reminder": handler},
        clock=lambda: datetime(2026, 1, 1, tzinfo=timezone.utc),
    )
    loop.queue.load()
    await loop.tick()
    handler.assert_awaited_once()
    assert handler.await_args.args[0].get("type") is None


@pytest.mark.asyncio
async def test_tick_dispatches_watchlist_job(db):
    projection = _FakeWatchlistProjection(
        [
            ScheduledTask(
                id="watchlist:42",
                title="My Feed",
                type="watchlist_job",
                status=TaskStatus.WAITING,
                next_run_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
            ),
        ]
    )
    reminder_handler = AsyncMock()
    watchlist_handler = AsyncMock()
    loop = SchedulerLoop(
        db,
        handlers={
            "reminder": reminder_handler,
            "watchlist_job": watchlist_handler,
        },
        clock=lambda: datetime(2026, 1, 1, tzinfo=timezone.utc),
        watchlist_projection=projection,
    )
    loop.queue.load()
    await loop.tick()
    reminder_handler.assert_not_awaited()
    watchlist_handler.assert_awaited_once()
    assert watchlist_handler.await_args.args[0]["id"] == "watchlist:42"


@pytest.mark.asyncio
async def test_tick_skips_unregistered_task_type(db):
    projection = _FakeWatchlistProjection(
        [
            ScheduledTask(
                id="watchlist:7",
                title="Unknown",
                type="unknown_job",
                status=TaskStatus.WAITING,
                next_run_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
            ),
        ]
    )
    watchlist_handler = AsyncMock()
    loop = SchedulerLoop(
        db,
        handlers={"watchlist_job": watchlist_handler},
        clock=lambda: datetime(2026, 1, 1, tzinfo=timezone.utc),
        watchlist_projection=projection,
    )
    loop.queue.load()
    await loop.tick()
    watchlist_handler.assert_not_awaited()


@pytest.mark.asyncio
async def test_tick_logs_handler_exception_with_task_type(db):
    _create_reminder(db, "Boom", "2026-01-01T00:00:00+00:00")
    handler = AsyncMock(side_effect=Exception("boom"))
    loop = SchedulerLoop(
        db,
        handlers={"reminder": handler},
        clock=lambda: datetime(2026, 1, 1, tzinfo=timezone.utc),
    )
    loop.queue.load()

    with patch("tldw_chatbook.Scheduling.scheduler.loop.logger") as mock_logger:
        await loop.tick()

    handler.assert_awaited_once()
    mock_logger.exception.assert_called_once()
    message = mock_logger.exception.call_args.args[0]
    kwargs = mock_logger.exception.call_args.kwargs
    assert "{task_type}" in message
    assert kwargs.get("task_type") == "reminder"
    assert kwargs.get("task_id") is not None


def test_queue_loads_watchlist_projection(db):
    projection = _FakeWatchlistProjection(
        [
            ScheduledTask(
                id="watchlist:1",
                title="Feed A",
                type="watchlist_job",
                status=TaskStatus.WAITING,
                next_run_at=datetime(2026, 1, 1, 0, 0, 1, tzinfo=timezone.utc),
            ),
            ScheduledTask(
                id="watchlist:2",
                title="Feed B",
                type="watchlist_job",
                status=TaskStatus.WAITING,
                next_run_at=datetime(2026, 1, 1, 0, 0, 2, tzinfo=timezone.utc),
            ),
        ]
    )
    queue = PriorityQueue(db, watchlist_projection=projection)
    queue.load()

    now = datetime(2026, 1, 1, 0, 0, 5, tzinfo=timezone.utc)
    due = queue.pop_due(now)
    assert len(due) == 2
    ids = {item["id"] for item in due}
    assert ids == {"watchlist:1", "watchlist:2"}
    assert len(queue) == 0


def test_queue_ignores_watchlist_jobs_without_next_run(db):
    projection = _FakeWatchlistProjection(
        [
            ScheduledTask(
                id="watchlist:1",
                title="Has Run",
                type="watchlist_job",
                status=TaskStatus.WAITING,
                next_run_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
            ),
            ScheduledTask(
                id="watchlist:2",
                title="No Run",
                type="watchlist_job",
                status=TaskStatus.WAITING,
                next_run_at=None,
            ),
        ]
    )
    queue = PriorityQueue(db, watchlist_projection=projection)
    queue.load()

    assert len(queue) == 1
    assert queue.peek()["id"] == "watchlist:1"


# ---------------------------------------------------------------------------
# Briefing projection wiring (briefings phase 4, task 3)
# ---------------------------------------------------------------------------


class _FakeBriefingProjection(BriefingProjection):
    """Projection stub that returns canned jobs without touching SubscriptionsDB."""

    def __init__(self, jobs):
        # Bypass the base-class __init__ which expects a SubscriptionsDB.
        self._jobs = jobs

    def list_jobs(self, owner_id: str = "local", *, now=None) -> list[ScheduledTask]:
        return list(self._jobs)


def test_queue_loads_briefing_projection(db):
    """Mechanism half of the config-gate seam: when a briefing projection
    IS wired, its due jobs really do reach the queue -- mirrors
    `test_queue_loads_watchlist_projection` exactly, generalized minimally
    (a second named parameter, not a projections list)."""
    projection = _FakeBriefingProjection(
        [
            ScheduledTask(
                id="briefing:1",
                title="Watchlist A",
                type="briefing_job",
                status=TaskStatus.WAITING,
                next_run_at=datetime(2026, 1, 1, 0, 0, 1, tzinfo=timezone.utc),
            ),
        ]
    )
    queue = PriorityQueue(db, briefing_projection=projection)
    queue.load()

    now = datetime(2026, 1, 1, 0, 0, 5, tzinfo=timezone.utc)
    due = queue.pop_due(now)
    assert len(due) == 1
    assert due[0]["id"] == "briefing:1"
    assert due[0]["type"] == "briefing_job"


def test_queue_with_no_briefing_projection_loads_no_briefing_jobs(db):
    """The other half of the config-gate seam: `app.py` passes `None` for
    `briefing_projection` when `briefing_schedules_enabled` is off
    (`test_config_flags.py` pins that wiring by source inspection, since
    booting the whole app to prove it is prohibitively heavy for a unit
    test). This pins what `None` actually does: nothing is loaded, however
    due a schedule might otherwise be -- there is no code path by which an
    un-wired queue could still dispatch a briefing."""
    queue = PriorityQueue(db, briefing_projection=None)
    queue.load()

    assert len(queue) == 0


def test_queue_loads_both_watchlist_and_briefing_projections_together(db):
    """Both projections are independent and additive -- neither wiring the
    other on or off."""
    watchlist_projection = _FakeWatchlistProjection(
        [
            ScheduledTask(
                id="watchlist:1",
                title="Feed A",
                type="watchlist_job",
                status=TaskStatus.WAITING,
                next_run_at=datetime(2026, 1, 1, 0, 0, 1, tzinfo=timezone.utc),
            ),
        ]
    )
    briefing_projection = _FakeBriefingProjection(
        [
            ScheduledTask(
                id="briefing:1",
                title="Watchlist A",
                type="briefing_job",
                status=TaskStatus.WAITING,
                next_run_at=datetime(2026, 1, 1, 0, 0, 2, tzinfo=timezone.utc),
            ),
        ]
    )
    queue = PriorityQueue(
        db,
        watchlist_projection=watchlist_projection,
        briefing_projection=briefing_projection,
    )
    queue.load()

    assert len(queue) == 2
    now = datetime(2026, 1, 1, 0, 0, 5, tzinfo=timezone.utc)
    ids = {item["id"] for item in queue.pop_due(now)}
    assert ids == {"watchlist:1", "briefing:1"}


@pytest.mark.asyncio
async def test_scheduler_loop_dispatches_a_due_briefing_job(db):
    """End-to-end through `SchedulerLoop.__init__`'s own `briefing_projection`
    parameter (the thread this task adds alongside `watchlist_projection`),
    not just through `PriorityQueue` directly."""
    projection = _FakeBriefingProjection(
        [
            ScheduledTask(
                id="briefing:1",
                title="Watchlist A",
                type="briefing_job",
                status=TaskStatus.WAITING,
                next_run_at=datetime(2026, 1, 1, 0, 0, 1, tzinfo=timezone.utc),
            ),
        ]
    )
    handler = AsyncMock()
    loop = SchedulerLoop(
        db,
        handlers={"briefing_job": handler},
        clock=lambda: datetime(2026, 1, 1, 0, 0, 5, tzinfo=timezone.utc),
        briefing_projection=projection,
    )
    loop.queue.load()

    await loop.tick()

    handler.assert_awaited_once()
    dispatched_task = handler.await_args.args[0]
    assert dispatched_task["id"] == "briefing:1"


# ---------------------------------------------------------------------------
# UAT finding 3a: dispatch -> UI fanout (`on_reminder_dispatched`)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_on_reminder_dispatched_fires_after_a_successful_fire(db):
    """The callback must fire AFTER `mark_reminder_dispatched` commits, not
    before -- a UI refresh triggered from it must see the row's NEW fired
    state (enabled=False, next_run_at=None for a one-time reminder), never
    the stale pre-fire snapshot."""
    task_id = _create_reminder(db, "Test", "2026-01-01T00:00:00+00:00")
    handler = AsyncMock()
    calls: list[str] = []
    loop = SchedulerLoop(
        db,
        handlers={"reminder": handler},
        clock=lambda: datetime(2026, 1, 1, tzinfo=timezone.utc),
        on_reminder_dispatched=lambda tid: calls.append(tid),
    )
    loop.queue.load()
    await loop.tick()

    handler.assert_awaited_once()
    assert calls == [task_id]
    row = db.get_reminder_task(task_id)
    assert row["enabled"] == 0, (
        "the callback must fire AFTER the row's fired state lands"
    )
    assert row["next_run_at"] is None


@pytest.mark.asyncio
async def test_on_reminder_dispatched_fires_after_a_failed_handler_too(db):
    """A handler that raises still calls `mark_reminder_dispatched`
    (recording the failed attempt) -- the row's bucket/status can still
    change (e.g. its retry/missed state), so the UI must still hear
    about it."""
    task_id = _create_reminder(db, "Test", "2026-01-01T00:00:00+00:00")
    handler = AsyncMock(side_effect=RuntimeError("boom"))
    calls: list[str] = []
    loop = SchedulerLoop(
        db,
        handlers={"reminder": handler},
        clock=lambda: datetime(2026, 1, 1, tzinfo=timezone.utc),
        on_reminder_dispatched=lambda tid: calls.append(tid),
    )
    loop.queue.load()

    with patch("tldw_chatbook.Scheduling.scheduler.loop.logger"):
        await loop.tick()

    assert calls == [task_id]


@pytest.mark.asyncio
async def test_on_reminder_dispatched_callback_failure_does_not_break_dispatch(db):
    """Same tolerance as `on_queue_changed`: a broken callback must never
    fail the dispatch itself."""
    task_id = _create_reminder(db, "Test", "2026-01-01T00:00:00+00:00")
    handler = AsyncMock()

    def boom(_task_id):
        raise RuntimeError("bad callback")

    loop = SchedulerLoop(
        db,
        handlers={"reminder": handler},
        clock=lambda: datetime(2026, 1, 1, tzinfo=timezone.utc),
        on_reminder_dispatched=boom,
    )
    loop.queue.load()
    await loop.tick()

    handler.assert_awaited_once()
    row = db.get_reminder_task(task_id)
    assert row["enabled"] == 0, "the dispatch itself must still have succeeded"


def test_on_reminder_dispatched_defaults_to_none_and_is_optional():
    """Several existing tests build a `SchedulerLoop` via `__new__`,
    bypassing `__init__` -- `_notify_reminder_dispatched` must tolerate a
    missing attribute, not just a `None` one."""
    loop = SchedulerLoop.__new__(SchedulerLoop)
    # No `on_reminder_dispatched` attribute at all -- must not raise.
    loop._notify_reminder_dispatched("some-id")


# --- Review of #2921, round 3, T14a: the first dispatch can be gated -----------


def _loop_with_recorded_ticks(db, monkeypatch):
    """A loop whose run() is cleared to execute and whose ticks are counted
    instead of dispatched (the execution scope is the profile's, and is not
    what these tests are about)."""
    from contextlib import contextmanager

    from tldw_chatbook.Scheduling.scheduler import loop as loop_module

    @contextmanager
    def allowed(*args, **kwargs):
        yield True

    monkeypatch.setattr(loop_module, "execution_scope", allowed)
    loop = SchedulerLoop(db, handlers={}, poll_interval=0.001)
    ticks: list[int] = []

    async def tick():
        ticks.append(1)

    async def nothing(*args, **kwargs):
        return None

    loop.tick = tick
    loop._reload_queue = nothing
    loop._reconcile_and_prune_run_ledger = nothing
    loop.report_configuration = lambda: None
    return loop, ticks


@pytest.mark.asyncio
async def test_first_dispatch_waits_for_a_registered_startup_gate(db, monkeypatch):
    loop, ticks = _loop_with_recorded_ticks(db, monkeypatch)
    gate = asyncio.Event()
    loop.first_dispatch_gates.append(gate.wait)

    task = asyncio.create_task(loop.run())
    await asyncio.sleep(0.1)
    assert ticks == [], "nothing is dispatched while a startup gate is shut"

    gate.set()
    for _ in range(200):
        if ticks:
            break
        await asyncio.sleep(0.005)
    loop.stop()
    await asyncio.wait_for(task, timeout=2.0)

    assert ticks, "and dispatch starts as soon as it opens"
    assert loop.first_dispatch_gates == [], "a gate is waited for once"


@pytest.mark.asyncio
async def test_first_dispatch_does_not_wait_forever_for_a_stuck_gate(db, monkeypatch):
    loop, ticks = _loop_with_recorded_ticks(db, monkeypatch)
    loop._FIRST_DISPATCH_GATE_TIMEOUT_SECONDS = 0.05
    loop.first_dispatch_gates.append(asyncio.Event().wait)  # never opens

    task = asyncio.create_task(loop.run())
    for _ in range(400):
        if ticks:
            break
        await asyncio.sleep(0.005)
    loop.stop()
    await asyncio.wait_for(task, timeout=2.0)

    assert ticks, "startup work that hangs must not stop the scheduler"


@pytest.mark.asyncio
async def test_a_loop_with_no_startup_gate_dispatches_as_before(db, monkeypatch):
    loop, ticks = _loop_with_recorded_ticks(db, monkeypatch)

    task = asyncio.create_task(loop.run())
    for _ in range(200):
        if ticks:
            break
        await asyncio.sleep(0.005)
    loop.stop()
    await asyncio.wait_for(task, timeout=2.0)

    assert ticks


# --- Review of #2921, round 4: a public way to wait out storage maintenance ------
#
# Dreams' boot reconcile writes the stores the scheduler works on without
# being dispatched by it, and waited on the private ``_maintenance_open``
# event -- which ``stop()`` also sets, to wake its own waiters. A waiter
# woken that way went on to write under a capture that was still open.


@pytest.mark.asyncio
async def test_wait_for_maintenance_admission_waits_out_a_capture(db, monkeypatch):
    loop, _ticks = _loop_with_recorded_ticks(db, monkeypatch)
    assert (
        await asyncio.wait_for(loop.wait_for_maintenance_admission(), timeout=1.0)
        is True
    )

    loop._maintenance_close_admission()
    waiter = asyncio.create_task(loop.wait_for_maintenance_admission())
    await asyncio.sleep(0.05)
    assert not waiter.done(), "held while a capture has admission closed"

    loop._maintenance_resume()
    assert await asyncio.wait_for(waiter, timeout=1.0) is True


@pytest.mark.asyncio
async def test_wait_for_maintenance_admission_says_no_when_stop_wakes_it(
    db, monkeypatch
):
    loop, _ticks = _loop_with_recorded_ticks(db, monkeypatch)
    loop._maintenance_close_admission()
    waiter = asyncio.create_task(loop.wait_for_maintenance_admission())
    await asyncio.sleep(0.05)

    loop.stop()  # wakes every waiter; the capture is still open

    assert await asyncio.wait_for(waiter, timeout=1.0) is False
