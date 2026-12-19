"""Confirm recurrence explicitly from either local Watchlists entry point."""

import asyncio
import threading
from contextlib import asynccontextmanager
from datetime import datetime, timezone

import pytest
from textual.widgets import Button, Input, Select, Static

from Tests.UI.app_factory import _build_test_app
from Tests.UI.test_app_quit_in_flight_modals import (
    _assert_ctrl_q_quits,
    _assert_ctrl_q_waits_for,
    _click_when_shown,
    _recording_cleanup,
)
from Tests.UI.test_app_quit_under_modal import _dialogs_titled, _until
from Tests.Watchlists.test_watchlists_artifacts_pane import (
    _open_artifacts,
    _open_schedule_draft as _edit,
    _confirm_schedule,
    _painted_widget,
    _seed_watchlist,
    _wire_schedule_command,
)
from tldw_chatbook.Widgets.quit_while_working import QUIT_ANYWAY_TITLE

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
        interval.value = 86400
        await pilot.pause()
        assert "Every 24 hours" in _painted_widget(dialog, interval)
        preview = dialog.query_one("#briefing-schedule-preview", Static)
        assert "First attempt now" in _painted_widget(dialog, preview)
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
            "Feed checks",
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
        from zoneinfo import ZoneInfo

        due = next_briefing_eligibility(row).astimezone(ZoneInfo("Asia/Kathmandu"))
        assert f"{due:%Y-%m-%d %H:%M} Asia/Kathmandu" in preview
        assert "Morning AI Brief" in screen._briefing_schedule_receipt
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
        monkeypatch.setattr(screen, "_briefing_schedules_enabled", lambda: False)
        monkeypatch.delenv("OPENAI_API_KEY")
        dialog = await _edit(screen, pilot, host, stop=True)
        assert dialog.query_one("#briefing-schedule-kind", Select).value == "off"
        assert "already in progress" in str(
            dialog.query_one("#briefing-schedule-preview", Static).content
        )
        await _confirm_schedule(dialog, pilot, host)
        assert not db.list_briefing_schedules()
        assert service.list_sources(wid) == sources
        assert [r["id"] for r in db.list_briefings(wid)] == [history]
        assert db.get_briefing_schedule(wid)["default_briefing_preset_id"] == preset
        assert (
            db.conn.execute(
                "SELECT is_active FROM subscriptions WHERE id=?", (sources[0],)
            ).fetchone()[0]
            == 1
        )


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


# --- Ctrl+Q while a schedule is being saved (TASK-47820) ----------------------


def _hold_schedule_writes(monkeypatch, db, *, fail: bool):
    """Hold each schedule write on its command thread until released.

    Install before the app mounts: ``_wire_watchlists_command_service``
    binds ``db.set_watchlist_briefing_settings`` once, at mount.

    Args:
        monkeypatch: The test's monkeypatch.
        db: The app's SubscriptionsDB.
        fail: Raise after the release instead of writing.

    Returns:
        ``(writing, release)``: an asyncio event set when a write starts, and
        the threading event that lets it go on.
    """
    loop = asyncio.get_running_loop()
    writing = asyncio.Event()
    release = threading.Event()
    writer = db.set_watchlist_briefing_settings

    def held(watchlist_id, **kwargs):
        loop.call_soon_threadsafe(writing.set)
        release.wait(timeout=10)
        if fail:
            raise OSError("fixture write failure")
        return writer(watchlist_id, **kwargs)

    monkeypatch.setattr(db, "set_watchlist_briefing_settings", held)
    return writing, release


@asynccontextmanager
async def _schedule_dialog_in_the_app(monkeypatch, *, fail: bool):
    """Run the real TldwCli on Watchlists > Briefings with the schedule open.

    Ctrl+Q's quit walk belongs to TldwCli, so these tests cannot use the
    DestinationHarness the rest of this file runs in. The irreversible
    shutdown is replaced by a recorder (``_recording_cleanup``). The draft
    is a reviewed 24-hour interval, ready to save; a briefing written just
    now makes its first attempt due tomorrow, so the real scheduler does not
    start one when the save lands.

    Yields:
        ``(app, pilot, screen, dialog, cleanups, wid, writing, release)``;
        see ``_hold_schedule_writes`` for the last two.
    """
    from tldw_chatbook.UI.Screens.watchlists_collections_screen import (
        WatchlistsCollectionsScreen,
    )
    from tldw_chatbook.UI.Watchlists_Modules.briefing_schedule_dialog import (
        BriefingScheduleDialog,
    )
    from tldw_chatbook.UI.Watchlists_Modules.watchlist_tree import TreeScope

    app = _build_test_app(configured_default="watchlists_collections")
    wid = _seed_watchlist(app)
    app.subscriptions_db.insert_briefing(wid, status="complete")
    cleanups = _recording_cleanup(app, monkeypatch)
    writing, release = _hold_schedule_writes(monkeypatch, app.subscriptions_db, fail=fail)
    try:
        async with app.run_test(size=(160, 42)) as pilot:
            # Wait for the boot navigation to land on Items first: set earlier,
            # the section is reset to Items under load (seen 2 runs in 4).
            await _until(
                pilot,
                lambda: (
                    isinstance(app.screen, WatchlistsCollectionsScreen)
                    and bool(app.screen.query("#items-refresh-button"))
                ),
                "the Watchlists screen's Items section",
                timeout=15.0,
            )
            screen = app.screen
            await pilot.pause(0.2)
            screen.tree_scope = TreeScope(kind="watchlist", watchlist_id=wid)
            screen.active_section = "artifacts"

            def schedule_button_ready() -> bool:
                found = screen.query("#artifacts-edit-schedule")
                return bool(found) and not found.first(Button).disabled

            await _until(
                pilot, schedule_button_ready, "the Briefings schedule button", timeout=15.0
            )
            assert screen.active_section == "artifacts"
            await pilot.pause(0.2)
            screen.query_one("#artifacts-edit-schedule", Button).press()
            await _until(
                pilot,
                lambda: isinstance(app.screen, BriefingScheduleDialog),
                "the schedule dialog",
                timeout=10.0,
            )
            dialog = app.screen
            await pilot.pause(0.2)
            dialog.query_one("#briefing-schedule-kind", Select).value = "interval"
            save = dialog.query_one("#briefing-schedule-save", Button)
            await _until(pilot, lambda: not save.disabled, "a reviewed interval draft")
            assert "Next attempt" in str(
                dialog.query_one("#briefing-schedule-preview", Static).content
            )
            yield app, pilot, screen, dialog, cleanups, wid, writing, release
    finally:
        release.set()


async def test_ctrl_q_waits_for_a_schedule_save_and_quits_when_none_runs(
    monkeypatch,
):
    """Escape is refused while the schedule saves; Ctrl+Q must not quit past it.

    Each save gets its own first refusal, and once no save runs Ctrl+Q quits:
    Escape would drop the unsaved draft without asking too.
    """
    async with _schedule_dialog_in_the_app(monkeypatch, fail=True) as (
        app,
        pilot,
        _screen,
        dialog,
        cleanups,
        wid,
        writing,
        release,
    ):
        save = dialog.query_one("#briefing-schedule-save", Button)
        for attempt in (1, 2):
            save.press()
            await asyncio.wait_for(writing.wait(), timeout=5)
            assert dialog.saving
            await _assert_ctrl_q_waits_for(app, pilot, dialog, cleanups, "schedule")
            await pilot.press("escape")
            await pilot.pause(0.2)
            assert app.screen is dialog, "Escape is refused mid-save"
            release.set()
            await _until(pilot, lambda: not dialog.saving, f"save {attempt} to fail")
            await _until(pilot, lambda: not save.disabled, "the draft to re-review")
            writing.clear()
            release.clear()
            app.clear_notifications()
        assert not app.subscriptions_db.list_briefing_schedules()
        assert app.screen is dialog
        await _assert_ctrl_q_quits(
            app, pilot, cleanups, "Ctrl+Q to quit once no save was running"
        )


async def test_a_schedule_saved_under_the_quit_question_closes_after_wait(
    monkeypatch,
):
    """A save that lands under "Quit while still working?" closes after Wait.

    The question covers the dialog, and only the top screen may be dismissed
    (ADR-299), so the dialog keeps its close and finishes it once Wait
    uncovers it, instead of sitting over the saved schedule.
    """
    async with _schedule_dialog_in_the_app(monkeypatch, fail=False) as (
        app,
        pilot,
        screen,
        dialog,
        cleanups,
        wid,
        writing,
        release,
    ):
        dialog.query_one("#briefing-schedule-save", Button).press()
        await asyncio.wait_for(writing.wait(), timeout=5)
        await _assert_ctrl_q_waits_for(app, pilot, dialog, cleanups, "schedule")
        await pilot.press("ctrl+q")
        await _until(
            pilot,
            lambda: bool(_dialogs_titled(app, QUIT_ANYWAY_TITLE)) or bool(cleanups),
            "the repeated Ctrl+Q to ask before quitting past the save",
            timeout=5.0,
        )
        assert cleanups == [], "a repeated Ctrl+Q quit without asking"
        question = _dialogs_titled(app, QUIT_ANYWAY_TITLE)[0]
        assert app.screen is question

        release.set()
        await _until(pilot, lambda: not dialog.saving, "the save to land")
        assert (
            app.subscriptions_db.get_briefing_schedule(wid)["briefing_cadence_seconds"]
            == 86400
        )
        await pilot.pause(0.2)
        assert app.screen is question, "the dialog's close must not pop the question"
        assert dialog in app.screen_stack, "covered, the dialog cannot close yet"

        await _click_when_shown(app, pilot, "#cancel-button")  # Wait
        await _until(
            pilot,
            lambda: dialog not in app.screen_stack,
            "the saved schedule dialog to close once Wait uncovered it",
        )
        assert app.screen is screen
        await _until(
            pilot,
            lambda: app._quit_in_progress is False,
            "the quit guard to clear after Wait",
        )
        assert cleanups == []
