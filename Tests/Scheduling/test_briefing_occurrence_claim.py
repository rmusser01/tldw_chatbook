"""Scheduled admission is one durable transaction, including across processes."""

import asyncio
import functools
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from threading import Barrier

import pytest

from tldw_chatbook.DB.Subscriptions_DB import SubscriptionsDB
from tldw_chatbook.Scheduling.scheduler.handlers.briefing_handler import (
    BriefingJobHandler,
)
from tldw_chatbook.Scheduling.services.briefing_projection import (
    BriefingProjection,
    ScheduledBriefingClaim,
    BriefingNotDue,
)
from tldw_chatbook.Subscriptions.briefing_service import generate_briefing
from tldw_chatbook.Subscriptions.watchlist_bundle_service import WatchlistBundleService

pytestmark = [pytest.mark.unit, pytest.mark.bootstrap_profile]
NOW = datetime(2027, 11, 7, 8, 30, tzinfo=UTC)


@pytest.fixture
def saved(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "fixture-api-key")
    db = SubscriptionsDB(tmp_path / "clock.db", "test")
    lists = WatchlistBundleService(db)
    wid = lists.create(name="Morning")["id"]
    sid = db.add_subscription(
        name="Feed", type="rss", source="https://example.org/feed"
    )
    lists.add_source(wid, sid)
    db.record_check_result(sid)
    db.set_watchlist_briefing_settings(
        wid,
        briefing_local_time="01:30",
        briefing_timezone="America/Los_Angeles",
        now=NOW - timedelta(days=3),
    )
    task = BriefingProjection(db).list_jobs(now=NOW)[0].model_dump(mode="json")
    assert (task["schedule_revision"], task["due_local_date"]) == (1, "2027-11-07")
    yield db, wid, task
    db.close_all_connections()


def _claim(task, now=NOW):
    return ScheduledBriefingClaim(
        task["schedule_revision"], task["due_local_date"], lambda: now, lambda: True
    )


def test_racing_connections_interruption_and_second_fold(saved, tmp_path):
    db, wid, task = saved
    other = SubscriptionsDB(tmp_path / "clock.db", "second")
    barrier = Barrier(2)

    def admit(store):
        barrier.wait()
        try:
            return store.accept_briefing(
                wid, created_at=NOW.isoformat(), scheduled_claim=_claim(task)
            )["_claim_acquired"]
        except BriefingNotDue:
            return False

    with ThreadPoolExecutor(2) as pool:
        assert sorted(pool.map(admit, (db, other))) == [False, True]
    assert len(db.list_briefings(wid)) == 1
    assert (
        other.get_briefing_schedule(wid)["briefing_last_claimed_date"] == "2027-11-07"
    )
    other.close_all_connections()
    reopened = SubscriptionsDB(tmp_path / "clock.db", "restart")
    later = NOW + timedelta(hours=1)
    assert BriefingProjection(reopened).list_jobs(now=later)[0].next_run_at == datetime(
        2027, 11, 8, 9, 30, tzinfo=UTC
    )
    with pytest.raises(BriefingNotDue):
        reopened.accept_briefing(
            wid, created_at=later.isoformat(), scheduled_claim=_claim(task, later)
        )
    reopened.close_all_connections()


def test_manual_overlap_leaves_due_slot_pending(saved):
    db, wid, task = saved
    manual = db.accept_briefing(wid, created_at=NOW.isoformat())
    assert not db.accept_briefing(
        wid, created_at=NOW.isoformat(), scheduled_claim=_claim(task)
    )["_claim_acquired"]
    assert db.get_briefing_schedule(wid)["briefing_last_claimed_date"] is None
    db.update_briefing(manual["id"], status="failed")
    assert db.accept_briefing(
        wid, created_at=NOW.isoformat(), scheduled_claim=_claim(task)
    )["_claim_acquired"]


class _CheckedBeforeTheSlotWasTaken(ScheduledBriefingClaim):
    """A claim whose check passed just before another admission took its slot."""

    def check(self, row, preset_id):
        return NOW


def test_a_slot_taken_after_the_check_raises_the_not_due_the_handler_catches(saved):
    """The store's own lost-slot raise is the class the scheduler catches.

    TASK-47820 moved BriefingNotDue into Scheduling.models, so the DB raises
    it without importing a Scheduling service; briefing_projection re-exports
    that class, and briefing_handler catches it from there. BEGIN IMMEDIATE
    keeps a real interleaving out of reach, so a claim whose check passes
    stands in for one.
    """
    db, wid, task = saved
    first = db.accept_briefing(
        wid, created_at=NOW.isoformat(), scheduled_claim=_claim(task)
    )
    assert first["_claim_acquired"]
    db.update_briefing(first["id"], status="failed")
    late = _CheckedBeforeTheSlotWasTaken(
        task["schedule_revision"], task["due_local_date"], lambda: NOW, lambda: True
    )
    with pytest.raises(BriefingNotDue):
        db.accept_briefing(wid, created_at=NOW.isoformat(), scheduled_claim=late)
    assert [row["id"] for row in db.list_briefings(wid)] == [first["id"]]


async def _dispatch(handler, task):
    await handler.handle(task)
    await asyncio.gather(*handler._pending_generations)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "change",
    [
        "off",
        "gate",
        "early",
        "resume_before_slot",
        "yesterday",
        "revision",
        "missing",
        "server",
        "edit",
        "manual_interval",
        "deleted",
    ],
)
async def test_no_charge_or_attempt_for_stale_work(saved, change):
    db, wid, task = saved
    now = NOW
    if change == "off":
        db.set_watchlist_briefing_settings(wid, briefing_cadence_seconds=None)
    elif change == "early":
        now -= timedelta(seconds=1)
    elif change == "resume_before_slot":
        # Tomorrow’s 01:30 is one hour later in UTC after the DST change.
        now += timedelta(days=1)
    elif change == "yesterday":
        now += timedelta(days=1, hours=3)
    elif change == "revision":
        task["schedule_revision"] = 0
    elif change == "missing":
        del task["schedule_revision"]
    elif change == "server":
        task["owner_id"] = "server:wrong"
    elif change == "edit":
        db.set_watchlist_briefing_settings(
            wid,
            briefing_local_time="00:01",
            briefing_timezone="UTC",
            now=NOW - timedelta(days=1),
        )
    elif change == "manual_interval":
        db.set_watchlist_briefing_settings(wid, briefing_cadence_seconds=3600)
        task = BriefingProjection(db).list_jobs(now=NOW)[0].model_dump(mode="json")
        m = db.accept_briefing(wid, created_at=NOW.isoformat())
        db.update_briefing(m["id"], status="failed")
    elif change == "deleted":
        with db.transaction() as conn:
            conn.execute("DELETE FROM watchlists WHERE id=?", (wid,))
    history = db.list_briefings(wid)
    notices = []
    reloads = []
    handler = BriefingJobHandler(
        db,
        request_reload=lambda: reloads.append(1),
        clock=lambda: now,
        admission_open=lambda: change != "gate",
        on_history_changed=notices.append,
    )
    await _dispatch(handler, task)
    assert db.list_briefings(wid) == history
    assert not notices
    if change in {"early", "manual_interval", "resume_before_slot", "yesterday"}:
        assert reloads == [1]


@pytest.mark.asyncio
@pytest.mark.parametrize("result", ["empty", "failed", "complete"])
async def test_late_delivery_and_duplicate_ticks(saved, result):
    db, wid, task = saved
    if result != "empty":
        with db.transaction() as conn:
            conn.execute(
                """INSERT INTO subscription_items(subscription_id,title,url,created_at)
            VALUES ((SELECT subscription_id FROM watchlist_sources WHERE watchlist_id=?),?,?,?)""",
                (wid, "News", "https://example.org/news", NOW.isoformat()),
            )
    calls = []

    def chat(**kwargs):
        calls.append(1)
        if result == "failed":
            raise RuntimeError("offline")
        return "News"

    notices = []
    reloads = []
    handler = BriefingJobHandler(
        db,
        generate=functools.partial(generate_briefing, chat=chat),
        clock=lambda: NOW + timedelta(hours=1),
        on_history_changed=notices.append,
        request_reload=lambda: reloads.append(1),
    )
    await _dispatch(handler, task)
    await _dispatch(handler, task)
    assert [r["status"] for r in db.list_briefings(wid)] == [result]
    assert len(calls) == int(result != "empty")
    assert notices == [wid] and reloads
    assert BriefingProjection(db).list_jobs(now=NOW)[0].due_local_date == "2027-11-08"


def test_enable_after_disabled_startup_restores_dispatch(monkeypatch):
    from Tests.UI.app_factory import _build_test_app

    # The factory forces every boot setting to its default. Recreate the
    # disabled startup wiring, including the missing dispatch handler.
    app = _build_test_app()
    loop = app.scheduler_loop
    app.apply_briefing_schedules_enabled(False)
    loop.handlers.pop("briefing_job", None)
    app._briefing_job_handler = None
    assert loop.queue.briefing_projection is None
    app.apply_briefing_schedules_enabled(True)
    handler = loop.handlers["briefing_job"]
    assert handler is app._briefing_job_handler
    loop.running = True
    monkeypatch.setattr(loop, "_read_emergency_stop", lambda: False)
    try:
        assert handler._admission_open()
        loop._maintenance_closed = True
        assert not handler._admission_open()
        loop._maintenance_closed = False
        monkeypatch.setattr(loop, "_read_emergency_stop", lambda: True)
        assert not handler._admission_open()
        monkeypatch.setattr(loop, "_read_emergency_stop", lambda: False)
        app.apply_briefing_schedules_enabled(False)
        assert not handler._admission_open()
    finally:
        loop.running = False


@pytest.mark.asyncio
async def test_return_from_sleep_and_manual_overlap_reproject(saved, monkeypatch):
    from tldw_chatbook.Subscriptions.briefing_service import _claim_briefing
    from tldw_chatbook.Scheduling.scheduler.handlers import briefing_handler

    db, wid, task = saved
    reloads = []
    handler = BriefingJobHandler(
        db,
        clock=lambda: NOW + timedelta(days=1, hours=3),
        request_reload=lambda: reloads.append(1),
    )
    await _dispatch(handler, task)
    assert reloads == [1] and not db.list_briefings(wid)
    monkeypatch.setattr(briefing_handler, "OVERLAP_RETRY_SECONDS", 0.01)
    with _claim_briefing(wid):
        await _dispatch(handler, task)
        await _dispatch(handler, task)
    await asyncio.sleep(0.05)
    assert reloads == [1, 1]
    assert not db.list_briefings(wid)


@pytest.mark.asyncio
async def test_missing_preset_uses_defaults_even_when_choices_are_paged(
    saved, monkeypatch
):
    from tldw_chatbook.UI.Watchlists_Modules.briefing_reader import (
        read_watchlist_briefing_state,
    )

    db, wid, task = saved
    pid = db.insert_briefing_preset(
        "Custom", roster_json="[]", provider="openai", model="outside-page"
    )
    db.set_watchlist_briefing_settings(wid, default_preset_id=pid)
    monkeypatch.setattr(db, "list_briefing_presets", lambda: [])
    settings, choices, _ = read_watchlist_briefing_state(db, wid)
    assert settings["provider_setup"].model == "outside-page"
    assert choices[0]["id"] == pid
    db.delete_briefing_preset(pid)
    handler = BriefingJobHandler(db, clock=lambda: NOW)
    await _dispatch(handler, task)
    assert [(row["status"], row["preset_id"]) for row in db.list_briefings(wid)] == [
        ("empty", None)
    ]
