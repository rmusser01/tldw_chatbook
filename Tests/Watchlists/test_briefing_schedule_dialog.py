"""Confirm recurrence explicitly from either local Watchlists entry point."""

from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import pytest
from textual.widgets import Button, Input, Select, Static

from Tests.UI.app_factory import _build_test_app
from Tests.Watchlists.test_watchlists_artifacts_pane import (
    _FakeChat,
    _confirm_schedule,
    _open_artifacts,
    _open_schedule_draft as _edit,
    _painted_widget,
    _press_generate,
    _seed_watchlist,
    _use_fake_chat,
    _wait_for_schedule_draft,
    _wire_schedule_command,
)

pytestmark = [pytest.mark.ui, pytest.mark.asyncio, pytest.mark.bootstrap_profile]


@pytest.fixture(autouse=True)
def _provider(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "fixture-api-key")


@pytest.mark.parametrize("size", [(100, 30), (160, 42), (235, 52)])
async def test_both_clocks_are_visible_and_escape_keeps_legacy_value(size):
    app = _build_test_app()
    wid = _seed_watchlist(app)
    db = app.subscriptions_db
    db.set_watchlist_briefing_settings(wid, briefing_cadence_seconds=125)
    async with _open_artifacts(app, wid, size=size, visual=True) as (
        screen,
        pilot,
        host,
    ):
        before = db.conn.total_changes
        dialog = await _edit(screen, pilot, host)
        kind = dialog.query_one("#briefing-schedule-kind", Select)
        interval = dialog.query_one("#briefing-schedule-interval", Select)
        assert kind.value == "interval"
        assert interval.value == "custom"
        assert dialog.query_one("#briefing-schedule-seconds", Input).value == "125"
        assert dialog.query_one("#briefing-schedule-save").disabled
        interval.value = "hours"
        await pilot.pause()
        assert dialog.query_one("#briefing-schedule-hours", Input).value == ""
        assert dialog.query_one("#briefing-schedule-save").disabled
        interval.value = 86400
        await pilot.pause()
        assert "Every 24 hours" in _painted_widget(dialog, interval)
        preview = dialog.query_one("#briefing-schedule-preview", Static)
        assert "First attempt now" in _painted_widget(dialog, preview)
        assert "May use quota immediately" in _painted_widget(dialog, preview)
        kind.value = "daily_local"
        dialog.query_one("#briefing-schedule-zone", Select).value = "Asia/Kathmandu"
        await pilot.pause()
        for control in ("time", "zone", "save", "back"):
            widget = dialog.query_one(f"#briefing-schedule-{control}")
            assert widget in dialog._compositor.visible_widgets
            assert dialog.region.contains_region(widget.region)
        assert "Asia/Kathmandu" in _painted_widget(dialog, preview)
        assert db.conn.total_changes == before
        await pilot.press("escape")
        await pilot.pause()
        assert host.screen is screen
        assert db.conn.total_changes == before
        assert db.list_briefing_schedules()[0]["briefing_cadence_seconds"] == 125


async def test_fixed_start_reloads_and_turn_off_preserves_history_and_feeds(
    monkeypatch,
):
    from tldw_chatbook.Scheduling.services.briefing_projection import (
        next_briefing_eligibility,
    )

    from tldw_chatbook.UI.Screens import watchlists_collections_screen
    from tldw_chatbook.UI.Watchlists_Modules import briefing_schedule_dialog
    from tldw_chatbook.config import get_cli_setting

    def polling_off(section, key, default):
        return (
            False
            if key == "watchlist_checks_enabled"
            else get_cli_setting(section, key, default)
        )

    for module in (watchlists_collections_screen, briefing_schedule_dialog):
        monkeypatch.setattr(module, "get_cli_setting", polling_off)
    app = _build_test_app()
    wid = _seed_watchlist(app)
    db = app.subscriptions_db
    service = app.watchlist_bundle_service
    sources = service.list_sources(wid)
    history = db.insert_briefing(wid, status="complete")
    preset = db.insert_briefing_preset("Analyst", roster_json="[]")
    db.set_watchlist_briefing_settings(wid, default_preset_id=preset)
    _wire_schedule_command(app)
    async with _open_artifacts(app, wid, size=(100, 30), visual=True) as (
        screen,
        pilot,
        host,
    ):
        dialog = await _edit(screen, pilot, host)
        dialog.query_one("#briefing-schedule-kind", Select).focus()
        await pilot.press("enter", "down", "enter")
        zone = dialog.query_one("#briefing-schedule-zone", Select)
        zone.focus()
        await pilot.press("enter", *"kathmandu", "enter")
        assert zone.value == "Asia/Kathmandu"
        field = dialog.query_one("#briefing-schedule-time", Input)
        field.value = "25:22"
        await pilot.pause()
        assert dialog.query_one("#briefing-schedule-save", Button).disabled
        assert "23:59" in str(
            dialog.query_one("#briefing-schedule-status", Static).content
        )
        field.value = "08:17"
        await pilot.pause()
        preview = str(dialog.query_one("#briefing-schedule-preview", Static).content)
        details = str(dialog.query_one("#briefing-schedule-details", Static).content)
        for phrase in (
            "Morning AI Brief",
            "Last checked",
            "Last successful check",
            "Feed checks · off",
            "Check manually",
            "Last text written",
            "quota",
            "Library",
            "Reports",
        ):
            assert phrase in details
        await _confirm_schedule(dialog, pilot, host)
        assert host.screen is screen
        row = db.get_briefing_schedule(wid)
        assert row["briefing_timezone"] == "Asia/Kathmandu"
        assert row["briefing_local_time"] == "08:17"
        assert row["briefing_cadence_seconds"] is None
        due = next_briefing_eligibility(row).astimezone(ZoneInfo("Asia/Kathmandu"))
        assert f"{due:%Y-%m-%d %H:%M} Asia/Kathmandu" in preview
        assert "Morning AI Brief" in screen._briefing_schedule_receipt
        assert "Check manually" in screen._briefing_schedule_receipt
        latest = screen.query_one("#briefing-open-latest", Button)
        assert latest in screen._compositor.visible_widgets, (
            latest.region,
            latest.parent.region,
        )
        assert "Open latest" in _painted_widget(screen, latest), (
            latest.region,
            latest.parent.region,
        )
        assert await pilot.click("#briefing-open-latest", offset=(3, 0))
        await pilot.pause()
        await host.workers.wait_for_complete()
        await pilot.pause()
        assert screen._selected_briefing["id"] == history
        assert (
            f"{due:%Y-%m-%d %H:%M} Asia/Kathmandu" in screen._briefing_schedule_receipt
        )
        assert "08:17 Asia/Kathmandu" in screen._briefing_scope_label()
        assert "Check manually" in screen._briefing_schedule_receipt
        assert (
            "schedule anyway"
            not in str(
                screen.query_one("#artifacts-input-status", Static).content
            ).lower()
        )
        monkeypatch.setattr(screen, "_briefing_schedules_enabled", lambda: False)
        monkeypatch.delenv("OPENAI_API_KEY")
        dialog = await _edit(screen, pilot, host, stop=True)
        assert dialog.query_one("#briefing-schedule-kind", Select).value == "off"
        assert "already in progress" in str(
            dialog.query_one("#briefing-schedule-preview", Static).content
        )
        await _confirm_schedule(dialog, pilot, host)
        assert not db.list_briefing_schedules()
        assert "Pause feed checks" in screen._briefing_schedule_receipt
        assert service.list_sources(wid) == sources
        assert [r["id"] for r in db.list_briefings(wid)] == [history]
        assert db.get_briefing_schedule(wid)["default_briefing_preset_id"] == preset
        assert (
            db.conn.execute(
                "SELECT is_active FROM subscriptions WHERE id=?", (sources[0],)
            ).fetchone()[0]
            == 1
        )


@pytest.mark.parametrize("rescheduled", [False, True])
async def test_stop_after_feed_refresh_still_checks_schedule_revision(rescheduled):
    app = _build_test_app()
    wid = _seed_watchlist(app)
    db = app.subscriptions_db
    (source,) = app.watchlist_bundle_service.list_sources(wid)
    with db.transaction() as conn:
        conn.execute(
            "UPDATE subscriptions SET last_checked = ?, last_successful_check = ? WHERE id = ?",
            ("2025-01-01 00:00:00", "2025-01-01 00:00:00", source),
        )
    db.record_check_result(source, error="offline")
    db.set_watchlist_briefing_settings(wid, briefing_cadence_seconds=86400)
    _wire_schedule_command(app)
    async with _open_artifacts(app, wid) as (screen, pilot, host):
        dialog = await _edit(screen, pilot, host, stop=True)
        assert dialog.row["input_snapshot"].failed_count == 1
        db.record_check_result(source)
        if rescheduled:
            db.set_watchlist_briefing_settings(wid, briefing_cadence_seconds=3600)
        await _confirm_schedule(dialog, pilot, host)
        if rescheduled:
            assert host.screen is dialog
            assert db.get_briefing_schedule(wid)["briefing_cadence_seconds"] == 3600
            assert "Review again" in str(
                dialog.query_one("#briefing-schedule-status", Static).content
            )
        else:
            assert host.screen is screen
            assert not db.list_briefing_schedules()
            assert "Last successful check" in screen._briefing_schedule_receipt
            assert "1 failed" not in screen._briefing_schedule_receipt
            from tldw_chatbook.UI.Watchlists_Modules.briefing_receipts import (
                local_schedule_time,
            )

            previous = local_schedule_time(
                dialog.row["input_snapshot"].last_successful_check
            )
            assert previous not in screen._briefing_schedule_receipt


async def test_guided_edit_of_saved_queued_schedule_warns_without_requiring_picks():
    from Tests.Watchlists.test_first_briefing_setup import _wait

    app = _build_test_app()
    wid = _seed_watchlist(app)
    db = app.subscriptions_db
    db.set_watchlist_briefing_settings(
        wid, selection_mode="curated", briefing_cadence_seconds=86400
    )
    _wire_schedule_command(app)
    async with _open_artifacts(app, None, visual=True) as (screen, pilot, host):
        await pilot.click("#artifacts-start-setup")
        await _wait(pilot, lambda: host.screen.query(f"#briefing-list-{wid}"), "picker")
        await pilot.pause()
        assert await pilot.click(f"#briefing-list-{wid}", offset=(3, 0))
        await _wait(pilot, lambda: screen.query("#artifacts-input-off"), "saved clock")
        assert screen._guided_briefing()
        dialog = await _edit(screen, pilot, host)
        dialog.query_one("#briefing-schedule-interval", Select).value = 43200
        await pilot.pause()
        assert "Queue items in Read" in str(
            dialog.query_one("#briefing-schedule-preview", Static).content
        )
        assert not dialog.query_one("#briefing-schedule-save", Button).disabled
        await _confirm_schedule(dialog, pilot, host)
        assert host.screen is screen
        assert db.get_briefing_schedule(wid)["briefing_cadence_seconds"] == 43200
        assert not db.list_briefings(wid)


async def test_receipt_read_failure_does_not_undo_stop_or_show_old_health(monkeypatch):
    from tldw_chatbook.UI.Watchlists_Modules import briefing_schedule_dialog

    app = _build_test_app()
    wid = _seed_watchlist(app)
    db = app.subscriptions_db
    db.set_watchlist_briefing_settings(wid, briefing_cadence_seconds=86400)
    _wire_schedule_command(app)
    async with _open_artifacts(app, wid) as (screen, pilot, host):
        dialog = await _edit(screen, pilot, host, stop=True)

        def unavailable(*args, **kwargs):
            raise RuntimeError("feed status unavailable")

        monkeypatch.setattr(briefing_schedule_dialog, "inspect_inputs", unavailable)
        await _confirm_schedule(dialog, pilot, host)
        assert host.screen is screen
        assert not db.list_briefing_schedules()
        assert "Pause feed checks" in screen._briefing_schedule_receipt
        assert "Last successful check" not in screen._briefing_schedule_receipt


@pytest.mark.parametrize("action", ["schedule", "generate"])
async def test_polling_timestamp_alone_does_not_invalidate_review(monkeypatch, action):
    app = _build_test_app()
    wid = _seed_watchlist(app)
    db = app.subscriptions_db
    (source,) = app.watchlist_bundle_service.list_sources(wid)
    earlier = (datetime.now(timezone.utc) - timedelta(minutes=1)).isoformat()
    with db.transaction() as conn:
        conn.execute(
            "UPDATE subscriptions SET last_checked = ?, last_successful_check = ? WHERE id = ?",
            (earlier, earlier, source),
        )
    chat = _FakeChat()
    _use_fake_chat(monkeypatch, chat)
    _wire_schedule_command(app)
    async with _open_artifacts(app, wid) as (screen, pilot, host):
        if action == "schedule":
            dialog = await _edit(screen, pilot, host)
            dialog.query_one("#briefing-schedule-kind", Select).value = "interval"
            await pilot.pause()
            db.record_check_result(source)
            await _confirm_schedule(dialog, pilot, host)
            assert host.screen is screen
            assert db.get_briefing_schedule(wid)["briefing_cadence_seconds"] == 86400
        else:
            db.record_check_result(source)
            await _press_generate(screen, pilot, app, wid)
            assert len(chat.calls) == 1


async def test_crossing_fixed_slot_and_revision_change_both_require_another_review(
    monkeypatch,
):
    from tldw_chatbook.UI.Watchlists_Modules import briefing_schedule_dialog

    app = _build_test_app()
    wid = _seed_watchlist(app)
    db = app.subscriptions_db
    _wire_schedule_command(app)
    now = datetime(2027, 1, 2, 7, 59, tzinfo=timezone.utc)
    monkeypatch.setattr(briefing_schedule_dialog, "_now", lambda: now)
    async with _open_artifacts(app, wid) as (screen, pilot, host):
        dialog = await _edit(screen, pilot, host)
        dialog.query_one("#briefing-schedule-kind", Select).value = "daily_local"
        dialog.query_one("#briefing-schedule-zone", Select).value = "UTC"
        await pilot.pause()
        preview = dialog.query_one("#briefing-schedule-preview", Static)
        assert "2027-01-02 08:00 UTC" in str(preview.content)
        now = datetime(2027, 1, 2, 8, 0, tzinfo=timezone.utc)
        await _confirm_schedule(dialog, pilot, host)
        assert not db.list_briefing_schedules()
        assert "2027-01-03 08:00 UTC" in str(preview.content)
        db.set_watchlist_briefing_settings(wid, briefing_cadence_seconds=9000)
        await _confirm_schedule(dialog, pilot, host)
        assert db.get_briefing_schedule(wid)["briefing_cadence_seconds"] == 9000
        assert "Review again" in str(
            dialog.query_one("#briefing-schedule-status", Static).content
        )
        assert "9000 seconds" in str(
            dialog.query_one("#briefing-schedule-details", Static).content
        )
        assert (
            dialog.query_one("#briefing-schedule-kind", Select).value == "daily_local"
        )
        dialog.query_one("#briefing-schedule-back", Button).press()
        await pilot.pause()
        assert host.screen is screen
        assert db.get_briefing_schedule(wid)["briefing_cadence_seconds"] == 9000


async def test_quiet_guide_can_confirm_custom_interval_after_check():
    app = _build_test_app()
    wid = _seed_watchlist(app, items=0)
    db = app.subscriptions_db
    _wire_schedule_command(app)
    async with _open_artifacts(app, wid, size=(100, 30), visual=True) as (
        screen,
        pilot,
        host,
    ):
        assert await pilot.click("#artifacts-start-setup")
        await pilot.pause()
        await host.workers.wait_for_complete()
        await pilot.pause()
        assert screen.query("#briefing-setup-quiet")
        assert await pilot.click("#artifacts-edit-schedule")
        await pilot.pause()
        await host.workers.wait_for_complete()
        await pilot.pause()
        dialog = host.screen
        dialog.query_one("#briefing-schedule-kind", Select).value = "interval"
        dialog.query_one("#briefing-schedule-interval", Select).value = "custom"
        dialog.query_one("#briefing-schedule-seconds", Input).value = "9000"
        await pilot.pause()
        save = dialog.query_one("#briefing-schedule-save", Button)
        assert str(save.label) == "Schedule anyway"
        assert not db.list_briefing_schedules()
        save.focus()
        await pilot.press("enter")
        await host.workers.wait_for_complete()
        await pilot.pause()
        assert host.screen is screen
        assert db.get_briefing_schedule(wid)["briefing_cadence_seconds"] == 9000
        assert not db.list_briefings(wid)
        assert not screen._guided_briefing()


async def test_member_replacement_after_ui_review_is_rechecked_inside_writer(
    monkeypatch,
):
    """A competing edit after dispatch cannot silently change the reviewed feeds."""
    app = _build_test_app()
    wid = _seed_watchlist(app, items=0)
    db = app.subscriptions_db
    service = app.watchlist_bundle_service
    original = service.list_sources(wid)[0]
    replacement = db.add_subscription(
        name="Second", type="rss", source="https://example.org/second"
    )
    db.record_check_result(replacement)
    writer = db.set_watchlist_briefing_settings
    observed = []

    def change_then_write(watchlist_id, **kwargs):
        if not observed:
            service.remove_source(wid, original)
            service.add_source(wid, replacement)
        observed.append(db.conn.in_transaction)
        return writer(watchlist_id, **kwargs)

    monkeypatch.setattr(db, "set_watchlist_briefing_settings", change_then_write)
    _wire_schedule_command(app)
    async with _open_artifacts(app, wid) as (screen, pilot, host):
        dialog = await _edit(screen, pilot, host)
        dialog.query_one("#briefing-schedule-kind", Select).value = "interval"
        await pilot.pause()
        await _confirm_schedule(dialog, pilot, host)
        assert observed == [False]
        assert service.list_sources(wid) == [replacement]
        assert not db.list_briefing_schedules()
        assert host.screen is dialog
        assert "Review again" in str(
            dialog.query_one("#briefing-schedule-status", Static).content
        )
        assert dialog.query_one("#briefing-schedule-interval", Select).value == 86400
        await _confirm_schedule(dialog, pilot, host)
        assert host.screen is screen
        assert db.get_briefing_schedule(wid)["briefing_cadence_seconds"] == 86400


async def test_failed_write_during_resize_retains_reviewed_interval(monkeypatch):
    import asyncio
    import threading

    app = _build_test_app()
    wid = _seed_watchlist(app)
    db = app.subscriptions_db
    waiting = asyncio.Event()
    release = threading.Event()
    loop = asyncio.get_running_loop()
    calls = []

    def fail_write(watchlist_id, **kwargs):
        calls.append(watchlist_id)
        loop.call_soon_threadsafe(waiting.set)
        release.wait(timeout=10)
        raise OSError("fixture write failure")

    monkeypatch.setattr(db, "set_watchlist_briefing_settings", fail_write)
    _wire_schedule_command(app)
    async with _open_artifacts(app, wid, size=(160, 42), visual=True) as (
        screen,
        pilot,
        host,
    ):
        dialog = await _edit(screen, pilot, host)
        kind = dialog.query_one("#briefing-schedule-kind", Select)
        for value in ("interval", "daily_local", "interval"):
            kind.value = value
            await pilot.pause()
        await pilot.press("escape")
        await pilot.pause()
        assert not calls
        dialog = await _edit(screen, pilot, host)
        dialog.query_one("#briefing-schedule-kind", Select).value = "interval"
        interval = dialog.query_one("#briefing-schedule-interval", Select)
        interval.value = 43200
        await pilot.pause()
        confirm = dialog.query_one("#briefing-schedule-save", Button)
        confirm.press()
        try:
            await asyncio.wait_for(waiting.wait(), timeout=5)
            await pilot.resize_terminal(100, 30)
            assert confirm.disabled
        finally:
            release.set()
        await host.workers.wait_for_complete()
        await pilot.pause()
        assert calls == [wid] and not db.list_briefing_schedules()
        assert host.screen is dialog and interval.value == 43200
        assert "Could not save" in str(
            dialog.query_one("#briefing-schedule-status", Static).content
        )
        assert not confirm.disabled


@pytest.mark.parametrize("kind", ["daily_local", "interval"])
async def test_ready_guide_can_schedule_without_writing_first(monkeypatch, kind):
    from Tests.Watchlists.test_first_briefing_setup import _wait

    app = _build_test_app()
    wid = _seed_watchlist(app)
    db = app.subscriptions_db
    chat = _FakeChat()
    _use_fake_chat(monkeypatch, chat)
    _wire_schedule_command(app)
    async with _open_artifacts(app, wid, size=(80, 24), visual=True) as (
        screen,
        pilot,
        host,
    ):
        screen.query_one("#artifacts-start-setup", Button).press()
        await _wait(
            pilot,
            lambda: getattr(screen.focused, "id", None) == "artifacts-preview-inputs",
            "guided preview",
        )
        await pilot.press("tab")
        assert screen.focused is screen.query_one("#artifacts-generate-button")
        await pilot.press("tab")
        await pilot.wait_for_scheduled_animations()
        choice = screen.query_one("#artifacts-edit-schedule", Button)
        assert choice.has_focus
        assert "Choose a schedule" in _painted_widget(screen, choice)
        await pilot.press("enter")
        dialog = await _wait_for_schedule_draft(screen, pilot, host)
        dialog.query_one("#briefing-schedule-kind", Select).value = kind
        if kind == "daily_local":
            # Keep this test away from a slot crossing during confirmation.
            due = datetime.now(ZoneInfo("Asia/Kathmandu")) + timedelta(hours=12)
            dialog.query_one("#briefing-schedule-time", Input).value = f"{due:%H:%M}"
            dialog.query_one("#briefing-schedule-zone", Select).value = "Asia/Kathmandu"
        await pilot.pause()
        dialog.query_one("#briefing-schedule-save").focus()
        await pilot.pause()
        preview = _painted_widget(
            dialog, dialog.query_one("#briefing-schedule-preview")
        )
        if kind == "daily_local":
            assert "Next attempt" in preview
            assert f"{due:%Y-%m-%d %H:%M} Asia/Kathmandu" in preview
        else:
            assert (
                "First attempt now" in preview
                and "May use quota immediately" in preview
            )
        assert "Chatbook is open" in preview and "paid API quota" in preview
        assert dialog.row["provider_setup"].model_used in preview
        assert "Queued first" in str(
            dialog.query_one("#briefing-schedule-details", Static).content
        )
        assert not db.list_briefing_schedules() and not db.list_briefings(wid)
        assert not chat.calls
        await pilot.press("enter")
        await _wait(
            pilot,
            lambda: host.screen is screen and screen.query("#artifacts-input-off"),
            "saved schedule",
        )
        assert len(db.list_briefing_schedules()) == 1
        row = db.get_briefing_schedule(wid)
        if kind == "daily_local":
            assert row["briefing_timezone"] == "Asia/Kathmandu"
            assert row["briefing_local_time"] == f"{due:%H:%M}"
        else:
            assert row["briefing_cadence_seconds"] == 86400
        assert not chat.calls and not db.list_briefings(wid)
        assert (
            str(screen.query_one("#artifacts-edit-schedule", Button).label)
            == "Edit schedule"
        )
        assert screen.query("#artifacts-input-off")


@pytest.mark.parametrize(
    ("unit", "value", "seconds", "label"),
    [("hours", "1", 3600, "Every 1 hour"), ("days", "1", 86400, "Every 24 hours")],
)
async def test_new_off_draft_explains_clocks_and_saves_exact_units(
    unit, value, seconds, label
):
    app = _build_test_app()
    wid = _seed_watchlist(app)
    db = app.subscriptions_db
    _wire_schedule_command(app)
    async with _open_artifacts(app, wid, size=(80, 24), visual=True) as (
        screen,
        pilot,
        host,
    ):
        dialog = await _edit(screen, pilot, host)
        preview = dialog.query_one("#briefing-schedule-preview", Static)
        save = dialog.query_one("#briefing-schedule-save", Button)
        assert not save.display
        assert "Saved · Off" in _painted_widget(dialog, preview)
        assert "daily time" in _painted_widget(dialog, preview)
        assert "rolling interval" in _painted_widget(dialog, preview)
        assert "Turn off briefing" not in str(
            dialog.query_one("#briefing-schedule-details", Static).content
        )
        kind = dialog.query_one("#briefing-schedule-kind", Select)
        timing = dialog.query_one("#briefing-schedule-timing", Static)
        kind.value = "daily_local"
        dialog.query_one("#briefing-schedule-zone", Select).value = "Asia/Kathmandu"
        await pilot.pause()
        for word in ("travel", "Older days", "repeated minute", "next valid minute"):
            assert word in str(timing.content)
        kind.value = "interval"
        interval = dialog.query_one("#briefing-schedule-interval", Select)
        interval.value = unit
        await pilot.pause()
        field = dialog.query_one(f"#briefing-schedule-{unit}", Input)
        assert field.display and save.display
        for invalid in ("0", "-1", "1.5", "745", "100000000"):
            field.value = invalid
            await pilot.pause()
            assert save.disabled
        field.value = value
        await pilot.pause()
        assert not save.disabled
        save.focus()
        await pilot.pause()
        assert label in _painted_widget(dialog, preview)
        for word in ("manual", "quiet", "failed", "daylight saving"):
            assert word in str(timing.content)
        await _confirm_schedule(dialog, pilot, host)
        assert db.get_briefing_schedule(wid)["briefing_cadence_seconds"] == seconds
        assert label in screen._briefing_schedule_receipt


async def test_guide_rechecks_model_and_coverage_before_activation(monkeypatch):
    from Tests.Watchlists.test_first_briefing_setup import _wait
    from tldw_chatbook.Subscriptions.briefing_service import BriefingProvider
    from tldw_chatbook.UI.Watchlists_Modules import briefing_reader

    app = _build_test_app()
    wid = _seed_watchlist(app)
    db = app.subscriptions_db
    sid = app.watchlist_bundle_service.list_sources(wid)[0]
    _wire_schedule_command(app)
    route = BriefingProvider("test", "first", issue="Missing key")
    monkeypatch.setattr(
        briefing_reader, "inspect_briefing_provider", lambda preset: route
    )
    async with _open_artifacts(app, wid) as (screen, pilot, host):
        screen.query_one("#artifacts-start-setup", Button).press()
        await _wait(pilot, lambda: screen.query("#briefing-setup-back"), "guide")
        assert screen.query("#artifacts-provider-settings")
        assert not screen.query("#artifacts-edit-schedule")

        route = BriefingProvider("test", "first", "fixture")
        db.record_check_result(sid, error="Check failed")
        screen._request_briefings_refresh(read_only=True)
        await _wait(
            pilot, lambda: screen.query("#artifacts-input-runs"), "failed check"
        )
        assert not screen.query("#artifacts-edit-schedule")

        db.record_check_result(sid)
        screen._request_briefings_refresh(read_only=True)
        await _wait(pilot, lambda: screen.query("#artifacts-edit-schedule"), "ready")
        dialog = await _edit(screen, pilot, host)
        dialog.query_one("#briefing-schedule-kind", Select).value = "interval"
        await pilot.pause()
        route = BriefingProvider("test", "replacement", "fixture")
        await _confirm_schedule(dialog, pilot, host)
        assert host.screen is dialog
        assert "Review again" in str(
            dialog.query_one("#briefing-schedule-status", Static).content
        )
        assert "replacement" in str(
            dialog.query_one("#briefing-schedule-details", Static).content
        )
        assert not db.list_briefing_schedules() and not db.list_briefings(wid)
        await pilot.press("escape")


@pytest.mark.parametrize("pointer", [False, True], ids=["keyboard", "pointer"])
async def test_edit_saved_interval_without_a_time_zone_database(monkeypatch, pointer):
    """Editing an interval stays available even when a daily time cannot be resolved."""
    from Tests.Watchlists.test_first_briefing_setup import _activate, _wait
    from tldw_chatbook.UI.Watchlists_Modules import briefing_schedule_dialog

    monkeypatch.setattr(briefing_schedule_dialog, "available_timezones", lambda: set())
    app = _build_test_app()
    wid = _seed_watchlist(app)
    db = app.subscriptions_db
    db.set_watchlist_briefing_settings(wid, briefing_cadence_seconds=43_200)
    before = db.get_briefing_schedule(wid)
    _wire_schedule_command(app)
    async with _open_artifacts(app, wid, size=(160, 42), visual=True) as (
        screen,
        pilot,
        host,
    ):

        async def choose(field, index, key):
            select = host.screen.query_one(f"#briefing-schedule-{field}", Select)
            if pointer:
                await pilot.click(select, offset=(2, 0))
                assert select.expanded
                overlay = select.query_one("SelectOverlay")
                y = overlay.content_region.y - overlay.region.y + index
                await pilot.click(overlay, offset=(3, y))
            else:
                assert select.has_focus
                await pilot.press("enter", key, "enter")
            await pilot.pause()

        if pointer:
            assert await pilot.click("#artifacts-edit-schedule")
        else:
            await _activate(pilot, screen, "#artifacts-edit-schedule")
        dialog = await _wait_for_schedule_draft(screen, pilot, host)
        await choose("kind", 1, "up")
        save = dialog.query_one("#briefing-schedule-save", Button)
        assert save.disabled
        assert "No time zones available" in _painted_widget(
            dialog, dialog.query_one("#briefing-schedule-status")
        )
        assert db.get_briefing_schedule(wid) == before
        await choose("kind", 2, "down")
        if not pointer:
            await pilot.press("tab")
        await choose("interval", 1, "down")
        assert "Every 24 hours" in _painted_widget(
            dialog, dialog.query_one("#briefing-schedule-preview")
        )
        assert not save.disabled
        if pointer:
            assert await pilot.click(save)
        else:
            await _activate(pilot, dialog, "#briefing-schedule-save")
        await _wait(pilot, lambda: host.screen is screen, "edited schedule")
        stored = db.get_briefing_schedule(wid)
        assert stored["briefing_cadence_seconds"] == 86_400
        assert (
            stored["briefing_schedule_revision"]
            == before["briefing_schedule_revision"] + 1
        )
        assert not db.list_briefings(wid)
