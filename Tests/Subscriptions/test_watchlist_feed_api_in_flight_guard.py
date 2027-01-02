"""Durable claims coordinate scheduled and manual feed checks."""

from __future__ import annotations

import asyncio

import pytest

from tldw_chatbook.DB.Subscriptions_DB import SubscriptionsDB
from tldw_chatbook.Subscriptions.local_watchlists_service import (
    LocalWatchlistsService,
)

pytestmark = [pytest.mark.unit, pytest.mark.bootstrap_profile]


async def _run_check(service: LocalWatchlistsService, source_id: int) -> dict:

    launched = await service.launch_run(source_id=source_id)
    assert launched["_claim_acquired"]
    return await service.execute_run(launched["run_id"])


def _gate_feed_checks(monkeypatch, gate: asyncio.Event, started: asyncio.Event):
    """Make FeedMonitor.check_feed block on `gate`, counting entries."""
    from tldw_chatbook.Subscriptions import monitoring_engine

    calls: list[int] = []

    async def gated_check_feed(self, config, *args, **kwargs):
        calls.append(1)
        started.set()
        await gate.wait()
        return [
            {
                "title": "Item",
                "url": "https://example.com/feed/1",
                "content": "body",
            }
        ]

    monkeypatch.setattr(monitoring_engine.FeedMonitor, "check_feed", gated_check_feed)
    return calls


@pytest.mark.asyncio
async def test_cancelled_winner_releases_claim(tmp_path, monkeypatch):
    db = SubscriptionsDB(tmp_path / "subs.db", "test")
    source = db.add_subscription(
        name="Feed", type="rss", source="https://example.com/rss"
    )
    service = LocalWatchlistsService(db_factory=lambda: db)
    gate, started = asyncio.Event(), asyncio.Event()
    calls = _gate_feed_checks(monkeypatch, gate, started)
    winner = asyncio.create_task(_run_check(service, source))
    await asyncio.wait_for(started.wait(), 10)
    winner.cancel()
    with pytest.raises(asyncio.CancelledError):
        await winner
    gate.set()
    result = await _run_check(service, source)
    assert result["status"] == "completed"
    assert len(calls) == 2


@pytest.mark.asyncio
async def test_distinct_feed_sources_still_check_concurrently(tmp_path, monkeypatch):
    """The guard is per-source: two different feeds must not block each other."""
    db = SubscriptionsDB(tmp_path / "subs.db", "test")
    first = db.add_subscription(
        name="Feed one", type="rss", source="https://example.com/one.xml"
    )
    second = db.add_subscription(
        name="Feed two", type="rss", source="https://example.com/two.xml"
    )
    service_a = LocalWatchlistsService(db_factory=lambda: db)
    service_b = LocalWatchlistsService(db_factory=lambda: db)

    gate = asyncio.Event()
    started = asyncio.Event()
    calls = _gate_feed_checks(monkeypatch, gate, started)

    task_a = asyncio.create_task(_run_check(service_a, first))
    await asyncio.wait_for(started.wait(), timeout=10)
    started.clear()
    task_b = asyncio.create_task(_run_check(service_b, second))
    await asyncio.wait_for(started.wait(), 10)
    gate.set()
    await asyncio.wait_for(task_a, timeout=10)
    await asyncio.wait_for(task_b, timeout=10)

    assert len(calls) == 2, (
        "two DIFFERENT feed sources must both check; the guard is keyed per "
        f"source, but only {len(calls)} check(s) ran"
    )


@pytest.mark.asyncio
async def test_a_failed_feed_check_releases_the_guard(tmp_path, monkeypatch):
    """A raise must not strand the source as permanently in flight."""
    from tldw_chatbook.Subscriptions import monitoring_engine

    db = SubscriptionsDB(tmp_path / "subs.db", "test")
    source_id = db.add_subscription(
        name="A feed", type="rss", source="https://example.com/feed.xml"
    )
    service = LocalWatchlistsService(db_factory=lambda: db)

    async def boom(self, config, *args, **kwargs):
        raise RuntimeError("feed exploded")

    monkeypatch.setattr(monitoring_engine.FeedMonitor, "check_feed", boom)
    await _run_check(service, source_id)

    calls: list[int] = []

    async def ok(self, config, *args, **kwargs):
        calls.append(1)
        return []

    monkeypatch.setattr(monitoring_engine.FeedMonitor, "check_feed", ok)
    await _run_check(service, source_id)

    assert calls == [1], (
        "the next check never ran: the failed check stranded the in-flight claim"
    )


class _RecordingDispatcher:
    """The real notification seam, counted.

    `LocalWatchlistsService._dispatch_alert_notification` calls
    `dispatcher.dispatch(...)` once per triggered alert rule, so counting
    calls here counts exactly what the user would see arrive in their
    notification inbox.
    """

    def __init__(self) -> None:
        self.calls: list[dict] = []

    def dispatch(self, **kwargs) -> dict:
        self.calls.append(dict(kwargs))
        return {"id": len(self.calls)}


def _stats_row(db: SubscriptionsDB, source_id: int) -> dict:
    """Today's `subscription_stats` aggregate for one source, as a dict."""
    row = db.conn.execute(
        "SELECT checks_performed, successful_checks, new_items_found, "
        "items_ingested FROM subscription_stats WHERE subscription_id = ?",
        (source_id,),
    ).fetchone()
    return dict(row) if row is not None else {}


@pytest.mark.asyncio
async def test_overlapping_feed_check_alerts_once_and_counts_statistics_once(
    tmp_path, monkeypatch
):
    from tldw_chatbook.Scheduling.scheduler.handlers.watchlist_check_handler import (
        WatchlistCheckHandler,
    )

    db = SubscriptionsDB(tmp_path / "subs.db", "test")
    source_id = db.add_subscription(
        name="A feed", type="rss", source="https://example.com/feed.xml"
    )
    dispatcher = _RecordingDispatcher()
    scheduler_service = LocalWatchlistsService(
        db_factory=lambda: db, notification_dispatcher=dispatcher
    )
    ui_service = LocalWatchlistsService(
        db_factory=lambda: db, notification_dispatcher=dispatcher
    )
    # Fires whenever a check ingests at least one item -- i.e. exactly once
    # per check that really happened.
    await scheduler_service.create_alert_rule(
        name="New items",
        condition_type="items_above",
        condition_value={"threshold": 0},
        source_id=source_id,
    )

    gate = asyncio.Event()
    started = asyncio.Event()
    calls = _gate_feed_checks(monkeypatch, gate, started)
    handler = WatchlistCheckHandler(db, watchlists_service=scheduler_service)
    scheduled = asyncio.create_task(handler.handle({"id": f"watchlist:{source_id}"}))
    try:
        await asyncio.wait_for(started.wait(), 10)
        receipt = await ui_service.launch_run(source_id=source_id)
        assert receipt["_claim_acquired"] is False
    finally:
        gate.set()
        await asyncio.wait_for(scheduled, 10)
    joined = await asyncio.wait_for(
        ui_service.wait_for_terminal_run(receipt["run_id"]), 10
    )
    assert joined["status"] == "completed"
    assert len(calls) == 1
    assert len(dispatcher.calls) == 1, (
        f"the alert notification fired {len(dispatcher.calls)} times for one "
        "overlapping check; the user is told twice about one set of items"
    )

    stats = _stats_row(db, source_id)
    assert stats.get("checks_performed") == 1, (
        f"statistics double-counted the overlap: {stats}"
    )
    assert stats.get("successful_checks") == 1, stats
    assert stats.get("new_items_found") == 1, stats
    assert stats.get("items_ingested") == 1, stats
