"""Real SQLite admission, preview and mounted Watchlists checks (TASK-47560.2)."""

import asyncio
import json
from datetime import datetime, timedelta, timezone

import pytest

from Tests.Watchlists.test_watchlists_artifacts_pane import (
    _open_schedule_draft,
    _confirm_schedule,
)

from tldw_chatbook.DB.Subscriptions_DB import SubscriptionsDB
from tldw_chatbook.Scheduling.services.briefing_projection import BriefingProjection
from tldw_chatbook.Subscriptions.briefing_selection import DEFAULT_ITEM_CAP
from tldw_chatbook.Subscriptions.briefing_service import generate_briefing
from tldw_chatbook.Subscriptions.watchlist_bundle_service import WatchlistBundleService
from tldw_chatbook.Tools.watchlists_command_service import WatchlistsCommandService

pytestmark = pytest.mark.bootstrap_profile

NOW = datetime(2026, 12, 16, 12, tzinfo=timezone.utc)


@pytest.fixture
def watchlist(tmp_path):
    # Generation uses thread-local connections, so share a real temp file.
    db = SubscriptionsDB(tmp_path / "subscriptions.db", "test")
    service = WatchlistBundleService(db)
    try:
        yield db, service, service.create("News")["id"]
    finally:
        db.close()


def _member(db, service, wid, name="News"):
    sid = db.add_subscription(
        name=name, type="rss", source=f"https://example.com/{name}"
    )
    service.add_source(wid, sid)
    return sid


def _item(db, sid, title, age=0):
    with db.transaction() as conn:
        return conn.execute(
            "INSERT INTO subscription_items(subscription_id, title, url, created_at) "
            "VALUES (?, ?, ?, ?)",
            (
                sid,
                title,
                f"https://example.com/{title}",
                (NOW - timedelta(days=age)).isoformat(),
            ),
        ).lastrowid


@pytest.mark.unit
@pytest.mark.asyncio
async def test_empty_membership_cannot_create_an_attempt_or_enable_schedule(watchlist):
    db, _, wid = watchlist
    with pytest.raises(ValueError, match="source"):
        await generate_briefing(db, wid, chat=lambda **_: pytest.fail("model called"))
    assert db.list_briefings(wid) == []
    with pytest.raises(ValueError, match="source"):
        db.set_watchlist_briefing_settings(wid, briefing_cadence_seconds=3600)
    assert db.list_briefing_schedules() == []


@pytest.mark.unit
def test_auto_paused_source_is_not_counted_as_polling(watchlist):
    from tldw_chatbook.Subscriptions.briefing_readiness import inspect_inputs

    db, service, wid = watchlist
    _member(db, service, wid)
    paused = _member(db, service, wid, "Broken")
    with db.transaction() as conn:
        conn.execute("UPDATE subscriptions SET is_paused=1 WHERE id=?", (paused,))
    assert inspect_inputs(db, wid, now=NOW).paused_count == 1


@pytest.mark.unit
def test_commands_flag_pending_members_and_recheck_before_each_write(watchlist):
    db, service, wid = watchlist
    sid = _member(db, service, wid)
    commands = WatchlistsCommandService(
        runtime_source_loader=lambda: "local",
        create_sources_batch=None,
        create_collection=None,
        update_collection_sources=None,
        set_briefing_schedule=db.set_watchlist_briefing_settings,
        accept_briefing=lambda wid, preset: db.accept_briefing(
            wid, created_at=NOW.isoformat(), preset_id=preset
        ),
    )
    args = {"collection_id": f"local:watchlist:{wid}"}
    activate = {**args, "cadence": "every_24_hours"}
    saved = json.loads(commands.set_briefing_schedule(activate))
    assert saved["status"] == "ok"
    assert saved["input_state"] == "unchecked"
    assert saved["next_eligible_at"] is None
    assert "pending" in saved["recovery"].lower()
    assert saved["checked_count"] == 0 and saved["member_count"] == 1
    assert BriefingProjection(db).list_jobs() == []
    prior = db.insert_briefing(wid, status="complete")
    service.remove_source(wid, sid)
    for reply in (
        commands.generate_briefing(args),
        commands.set_briefing_schedule(activate),
    ):
        result = json.loads(reply)
        assert result["status"] == "invalid_argument"
        assert "source" in result["message"]
    assert [row["id"] for row in db.list_briefings(wid)] == [prior]
    assert db.list_briefing_schedules()[0]["member_count"] == 0
    assert BriefingProjection(db).list_jobs() == []
    off = json.loads(commands.set_briefing_schedule({**args, "cadence": "off"}))
    assert off["status"] == "ok" and not db.list_briefing_schedules()


@pytest.mark.unit
def test_schedule_waits_for_a_current_success_and_allows_partial_or_quiet(watchlist):
    db, service, wid = watchlist
    sid = _member(db, service, wid)
    db.set_watchlist_briefing_settings(wid, briefing_cadence_seconds=86400)
    projection = BriefingProjection(db)
    assert projection.list_jobs() == []
    db.record_check_result(sid, error="offline")
    assert projection.list_jobs() == []
    db.record_check_result(sid)
    assert len(projection.list_jobs()) == 1  # Healthy quiet day
    other = _member(db, service, wid, "Other")
    db.record_check_result(other, error="offline")
    assert len(projection.list_jobs()) == 1  # Partial coverage
    db.record_check_result(sid, error="offline")
    assert projection.list_jobs() == []  # Older success cannot mask a failure
    db.record_check_result(other)
    assert len(projection.list_jobs()) == 1
    assert db.list_briefing_schedules()[0]["last_attempt_at"] is None


@pytest.mark.unit
def test_preview_distinguishes_health_eligibility_and_queue_without_writing(watchlist):
    from tldw_chatbook.Subscriptions.briefing_readiness import inspect_inputs

    db, service, wid = watchlist

    def preview():
        before = db.conn.total_changes
        snapshot = inspect_inputs(db, wid, now=NOW)
        assert db.conn.total_changes == before
        return snapshot

    assert inspect_inputs(db, None, now=NOW).state == "no_scope"
    assert (preview().state, preview().eligible_count) == ("no_sources", 0)
    sid = _member(db, service, wid)
    assert preview().state == "unchecked"
    db.record_check_result(sid, error="offline")
    assert preview().state == "checks_failed"
    db.record_check_result(sid)
    old = _item(db, sid, "Old", age=8)
    quiet = preview()
    assert (quiet.state, quiet.checked_count, quiet.eligible_count) == ("quiet", 1, 0)
    assert quiet.last_checked_at
    db.set_watchlist_briefing_settings(wid, selection_mode="curated")
    assert preview().state == "needs_picks"
    db.set_item_briefing_queued(old, True)
    assert (preview().state, preview().mode, preview().titles) == (
        "ready",
        "curated",
        ("Old",),
    )
    db.set_watchlist_briefing_settings(wid, selection_mode="auto_featured")
    second = _member(db, service, wid, "Second")
    assert preview().state == "partial"
    db.record_check_result(second, error="offline")
    partial = preview()
    assert (partial.state, partial.member_count, partial.failed_count) == (
        "partial",
        2,
        1,
    )
    assert (partial.featured_count, partial.eligible_count) == (1, 1)
    db.record_check_result(sid, error="latest failed")
    assert preview().state == "checks_failed"
    assert db.list_briefings(wid) == [] and db.latest_completed_watermark(wid) is None


@pytest.mark.unit
def test_preview_bounds_titles_and_reports_only_items_actually_selected(watchlist):
    from tldw_chatbook.Subscriptions.briefing_readiness import inspect_inputs

    db, service, wid = watchlist
    sid = _member(db, service, wid)
    db.record_check_result(sid)
    ids = [
        _item(db, sid, f"Item {i} " + "x" * 200) for i in range(DEFAULT_ITEM_CAP + 3)
    ]
    snapshot = inspect_inputs(db, wid, now=NOW)
    assert (snapshot.eligible_count, snapshot.overflow_count) == (DEFAULT_ITEM_CAP, 3)
    assert len(snapshot.titles) == 5 and max(map(len, snapshot.titles)) <= 120
    assert snapshot.item_ids == tuple(reversed(ids[3:]))
    assert snapshot.titles[0].startswith(f"Item {DEFAULT_ITEM_CAP + 2} ")


@pytest.mark.asyncio
@pytest.mark.ui
async def test_check_now_reloads_verified_quiet_and_explicitly_waits(monkeypatch):
    from textual.widgets import Button, Static
    from Tests.UI.app_factory import _build_test_app
    from Tests.Watchlists.test_watchlists_artifacts_pane import (
        _open_artifacts,
        _wire_schedule_command,
    )
    from tldw_chatbook.Subscriptions.briefing_service import BriefingProvider
    from tldw_chatbook.UI.Watchlists_Modules import briefing_reader

    app = _build_test_app()
    service = app.watchlist_bundle_service
    db = service.db
    wid = service.create("Updates")["id"]
    sid = _member(db, service, wid)
    monkeypatch.setattr(
        briefing_reader,
        "inspect_briefing_provider",
        lambda preset: BriefingProvider(
            provider="test", model="fixture", endpoint="test"
        ),
    )
    monkeypatch.setattr(app, "watchlists_operation_coordinator", None, raising=False)
    calls = []

    async def check(*, runtime_backend, source_id):
        calls.append((runtime_backend, source_id))
        db.record_check_result(source_id)
        return {"status": "completed"}

    async with _open_artifacts(app, wid, size=(100, 30), visual=True) as (
        screen,
        pilot,
        host,
    ):
        monkeypatch.setattr(screen._controller, "check_now", check)
        assert screen.query_one("#artifacts-generate-button", Button).disabled
        assert calls == []
        assert await pilot.click("#artifacts-input-check")
        await pilot.pause()
        await host.workers.wait_for_complete()
        await pilot.pause()
        assert calls == [("local", sid)]
        async with asyncio.timeout(10):
            while not screen.query("#artifacts-input-status"):
                await pilot.pause(0.05)
        assert "No new items" in str(
            screen.query_one("#artifacts-input-status", Static).content
        )
        assert db.list_briefings(wid) == []
        dialog = await _interval_draft(screen, pilot, host)
        assert "Schedule anyway" in str(
            dialog.query_one("#briefing-schedule-save", Button).label
        )
        assert "Quiet attempts write no text" in str(
            dialog.query_one("#briefing-schedule-preview", Static).content
        )
        await pilot.press("escape")
        await pilot.pause()
        assert not db.list_briefing_schedules()
        _wire_schedule_command(app)
        dialog = await _interval_draft(screen, pilot, host)
        await _confirm_schedule(dialog, pilot, host)
        assert db.list_briefing_schedules()[0]["briefing_cadence_seconds"] == 86400
        assert db.list_briefings(wid) == []


@pytest.mark.asyncio
@pytest.mark.ui
@pytest.mark.parametrize("change", ["preset", "mode", "inputs", "provider", "scope"])
async def test_quiet_schedule_rechecks_review_after_waiting_for_write_lock(
    monkeypatch, change
):
    from textual.widgets import Button, Select
    from Tests.UI.app_factory import _build_test_app
    from Tests.Watchlists.test_watchlists_artifacts_pane import (
        _open_artifacts,
        _seed_watchlist,
        _wire_schedule_command,
    )
    from tldw_chatbook.Subscriptions.briefing_service import BriefingProvider
    from tldw_chatbook.UI.Watchlists_Modules import briefing_reader
    from tldw_chatbook.UI.Watchlists_Modules.watchlist_tree import TreeScope

    monkeypatch.setenv("OPENAI_API_KEY", "fixture-api-key")
    app = _build_test_app()
    wid = _seed_watchlist(app, items=0)
    service = app.watchlist_bundle_service
    other = service.create("Other")["id"]
    db = service.db
    _wire_schedule_command(app)
    async with _open_artifacts(app, wid) as (screen, pilot, host):
        dialog = await _interval_draft(screen, pilot, host, 43200)
        async with screen._briefing_settings_write_lock:
            dialog.query_one("#briefing-schedule-save", Button).press()
            await pilot.pause()
            if change == "preset":
                preset = db.insert_briefing_preset("Replacement", roster_json="[]")
                db.set_watchlist_briefing_settings(wid, default_preset_id=preset)
            elif change == "mode":
                db.set_watchlist_briefing_settings(wid, selection_mode="curated")
            elif change == "inputs":
                _member(db, service, wid)
            elif change == "provider":
                monkeypatch.setattr(
                    briefing_reader,
                    "inspect_briefing_provider",
                    lambda preset: BriefingProvider(
                        provider="test", model="changed", endpoint="test"
                    ),
                )
            else:
                screen.tree_scope = TreeScope(kind="watchlist", watchlist_id=other)
        await host.workers.wait_for_complete()
        await pilot.pause()
        assert not db.list_briefing_schedules()
        assert host.screen is dialog
        assert dialog.query_one("#briefing-schedule-interval", Select).value == 43200


@pytest.mark.asyncio
@pytest.mark.ui
async def test_failed_schedule_write_retains_draft(monkeypatch):
    from textual.widgets import Select
    from Tests.UI.app_factory import _build_test_app
    from Tests.Watchlists.test_watchlists_artifacts_pane import (
        _open_artifacts,
        _seed_watchlist,
        _wire_schedule_command,
    )

    monkeypatch.setenv("OPENAI_API_KEY", "fixture-api-key")
    app = _build_test_app()
    wid = _seed_watchlist(app)
    _wire_schedule_command(app)
    monkeypatch.setattr(
        app.watchlists_command_service,
        "set_briefing_schedule",
        lambda args, **kwargs: '{"status":"invalid_argument"}',
    )
    async with _open_artifacts(app, wid) as (screen, pilot, host):
        dialog = await _interval_draft(screen, pilot, host)
        await _confirm_schedule(dialog, pilot, host)
        assert host.screen is dialog
        assert dialog.query_one("#briefing-schedule-interval", Select).value == 86400
        assert not app.subscriptions_db.list_briefing_schedules()


@pytest.mark.asyncio
@pytest.mark.ui
async def test_preview_shows_current_selection_and_off_survives_last_member_removal():
    from textual.widgets import Button, Static
    from Tests.UI.app_factory import _build_test_app
    from Tests.Watchlists.test_watchlists_artifacts_pane import (
        _open_artifacts,
        _seed_watchlist,
        _wire_schedule_command,
    )

    app = _build_test_app()
    service = app.watchlist_bundle_service
    db = service.db
    wid = _seed_watchlist(app)
    db.set_watchlist_briefing_settings(wid, briefing_cadence_seconds=86400)
    db.insert_briefing(wid, status="complete")
    _wire_schedule_command(app)
    async with _open_artifacts(app, wid, size=(160, 42), visual=True) as (
        screen,
        pilot,
        host,
    ):
        before = db.conn.total_changes
        assert await pilot.click("#artifacts-preview-inputs")
        await pilot.pause()
        text = str(screen.query_one("#artifacts-input-preview", Static).content)
        assert "Story 1" in text and "Story 0" in text and "7 days" in text
        assert db.conn.total_changes == before
        service.remove_source(wid, service.list_sources(wid)[0])
        screen._request_briefings_refresh()
        await host.workers.wait_for_complete()
        await pilot.pause()
        assert "blocked" in str(
            screen.query_one("#artifacts-input-status", Static).content
        )
        assert screen.query_one("#artifacts-generate-button", Button).disabled
        receipt = str(screen.query_one("#artifacts-automation-receipt", Static).content)
        assert "blocked" in receipt and "Next attempt eligible" not in receipt
        dialog = await _open_schedule_draft(screen, pilot, host, stop=True)
        await _confirm_schedule(dialog, pilot, host)
        assert not db.list_briefing_schedules()
        assert len(db.list_briefings(wid)) == 1


@pytest.mark.asyncio
@pytest.mark.ui
async def test_artifacts_check_stays_local_after_server_sources(monkeypatch):
    from Tests.UI.app_factory import _build_test_app
    from Tests.Watchlists.test_watchlists_artifacts_pane import _open_artifacts

    app = _build_test_app()
    bundle = app.watchlist_bundle_service
    wid = bundle.create("Personal")["id"]
    source = _member(bundle.db, bundle, wid)
    monkeypatch.setattr(app, "watchlists_operation_coordinator", None, raising=False)
    calls = []

    async def check(*, runtime_backend, source_id):
        calls.append((runtime_backend, source_id))
        bundle.db.record_check_result(source_id)
        return {"status": "completed"}

    async with _open_artifacts(app, wid) as (screen, pilot, host):
        monkeypatch.setattr(screen._controller, "check_now", check)
        screen.runtime_backend = "server"
        await pilot.pause()
        await host.workers.wait_for_complete()
        assert screen.runtime_backend == "server"
        assert screen.query_one("#watchlists-backend-select").disabled
        screen.query_one("#artifacts-input-check").press()
        await pilot.pause()
        await host.workers.wait_for_complete()
        await pilot.pause()
        # The check worker queues its own read-only history refresh.
        for _ in range(80):
            if screen._briefing_inputs and screen._briefing_inputs.state == "quiet":
                break
            await pilot.pause(0.05)
        assert calls == [("local", source)]
        assert screen._briefing_inputs.state == "quiet"
        assert screen.runtime_backend == "server"


@pytest.mark.parametrize("state", ["unchecked", "checks_failed"])
def test_pending_schedule_receipt_waits_for_successful_check(state):
    from tldw_chatbook.UI.Watchlists_Modules.briefing_receipts import (
        briefing_schedule_receipt,
    )

    receipt = briefing_schedule_receipt(
        {"cadence_seconds": 86400, "input_state": state, "next_eligible_at": NOW},
        saved=False,
        gate_enabled=True,
        scheduler_running=True,
    )
    assert "successful feed check" in receipt
    assert "Next attempt eligible" not in receipt


async def _interval_draft(screen, pilot, host, seconds=86400):
    from textual.widgets import Select

    dialog = await _open_schedule_draft(screen, pilot, host)
    dialog.query_one("#briefing-schedule-kind", Select).value = "interval"
    dialog.query_one("#briefing-schedule-interval", Select).value = seconds
    await pilot.pause()
    return dialog


def test_feed_receipt_separates_success_from_failure_and_polling(watchlist):
    from tldw_chatbook.Subscriptions.briefing_readiness import inspect_inputs
    from tldw_chatbook.UI.Watchlists_Modules.briefing_receipts import (
        briefing_schedule_receipt,
        local_schedule_time,
    )

    db, service, wid = watchlist
    first = _member(db, service, wid)
    _member(db, service, wid, "Other")
    with db.transaction() as conn:
        conn.execute(
            "UPDATE subscriptions SET last_checked=?, last_successful_check=?, is_paused=1 WHERE id=?",
            (
                (NOW - timedelta(days=1)).isoformat(),
                (NOW - timedelta(days=2)).isoformat(),
                first,
            ),
        )
    snapshot = inspect_inputs(db, wid, now=NOW)
    payload = dict(
        db.get_briefing_schedule(wid), input_snapshot=snapshot, polling=False
    )
    text = briefing_schedule_receipt(
        payload, saved=False, gate_enabled=True, scheduler_running=True
    )
    assert (
        "Feed checks · off" in text and "Check manually" in text and "Sources" in text
    )
    assert "1 paused" in text and "1 overdue" in text and "1 never checked" in text
    assert "1 failed" in text and local_schedule_time(NOW - timedelta(days=2)) in text
    assert "Off for News" in text and "Pause feed checks" in text


def test_active_receipt_leads_with_next_attempt_and_discloses_stopped_runtime():
    from tldw_chatbook.UI.Watchlists_Modules.briefing_receipts import (
        briefing_schedule_receipt,
    )

    payload = dict(
        collection_name="Daily",
        cadence_seconds=86400,
        next_eligible_at=NOW,
        reload_acknowledged=True,
    )
    text = briefing_schedule_receipt(
        payload, saved=True, gate_enabled=True, scheduler_running=True
    )
    assert (
        text.startswith("Next attempt") and "Daily" in text and "reloaded" not in text
    )
    assert "Open latest" in text and "Library Reports" in text
    assert "Turn off" in text and "Ctrl+5" in text
    stopped = briefing_schedule_receipt(
        payload, saved=True, gate_enabled=True, scheduler_running=False
    )
    assert "stopped" in stopped and "· active" not in stopped


def test_briefing_choices_page_includes_off_and_uses_written_history(watchlist):
    db, service, wid = watchlist
    other = service.create("Another")["id"]
    _member(db, service, wid)
    db.insert_briefing(wid, status="complete")
    db.insert_briefing(wid, status="empty")
    db.set_watchlist_briefing_settings(wid, briefing_cadence_seconds=125)
    before = db.conn.total_changes
    assert [row["watchlist_id"] for row in db.list_briefing_choices(1, 0)] == [other]
    (row,) = db.list_briefing_choices(1, 1)
    assert row == db.get_briefing_schedule(wid)
    assert not db.list_briefing_choices(1, 2)
    assert db.conn.total_changes == before


def test_feed_status_handles_never_checked_partial_and_fully_paused(watchlist):
    from tldw_chatbook.Subscriptions.briefing_readiness import inspect_inputs
    from tldw_chatbook.UI.Watchlists_Modules.briefing_receipts import feed_check_status

    db, service, wid = watchlist
    first = _member(db, service, wid)
    _member(db, service, wid, "Second")

    def status():
        return feed_check_status(inspect_inputs(db, wid, now=NOW), True)

    assert "2 never checked" in status() and "Last successful check Never" in status()
    db.record_check_result(first)
    with db.transaction() as conn:
        conn.execute("UPDATE subscriptions SET is_active = 0 WHERE id = ?", (first,))
    assert "1 paused" in status() and "1 never checked" in status()
    with db.transaction() as conn:
        conn.execute("UPDATE subscriptions SET is_paused = 1")
    assert "all paused" in status() and "Check manually" in status()


def test_rail_projects_each_clock_once_and_preserves_stopped_history(
    watchlist, monkeypatch
):
    from tldw_chatbook.Scheduling.services.briefing_projection import (
        next_briefing_eligibility,
    )
    from tldw_chatbook.UI.Watchlists_Modules.briefing_receipts import (
        local_schedule_time,
    )
    from tldw_chatbook.UI.Watchlists_Modules.watchlist_tree import read_rail_watchlists

    db, service, wid = watchlist
    daily = service.create("Daily")["id"]
    checked = _member(db, service, wid)
    pending = _member(db, service, daily, "Daily")
    db.record_check_result(checked)
    db.insert_briefing(wid, status="complete")
    db.insert_briefing(wid, status="empty")
    db.set_watchlist_briefing_settings(wid, briefing_cadence_seconds=9000)
    db.set_watchlist_briefing_settings(
        daily, briefing_local_time="08:00", briefing_timezone="Asia/Kathmandu"
    )
    batches = []
    read = db.list_briefing_schedules

    def counted():
        batches.append(True)
        return read()

    monkeypatch.setattr(db, "list_briefing_schedules", counted)
    before = db.conn.total_changes
    rows = {row["id"]: row for row in read_rail_watchlists(service)}
    assert batches == [True] and db.conn.total_changes == before
    assert "successful check" in rows[daily]["briefing_status"]
    due = next_briefing_eligibility(db.get_briefing_schedule(wid))
    assert local_schedule_time(due) in rows[wid]["briefing_status"]
    db.record_check_result(pending)
    db.set_watchlist_briefing_settings(wid, briefing_cadence_seconds=None)
    rows = {row["id"]: row for row in read_rail_watchlists(service)}
    assert rows[wid]["has_briefing"] and "briefing_status" not in rows[wid]
    due = next_briefing_eligibility(db.get_briefing_schedule(daily))
    assert local_schedule_time(due) in rows[daily]["briefing_status"]
