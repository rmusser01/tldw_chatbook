"""Release UX scenarios for activity, selection and scheduling."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from textual.app import App
from textual.widgets import Button

from tldw_chatbook.DB.Subscriptions_DB import SubscriptionsDB
from tldw_chatbook.Subscriptions.watchlist_bundle_service import WatchlistBundleService
from tldw_chatbook.UI.Watchlists_Modules.activity_evidence import (
    briefing_inputs,
    notification_evidence,
)
from tldw_chatbook.UI.Watchlists_Modules.artifacts_pane import (
    ArtifactsPane,
    BriefingCadenceChanged,
    ReviewBriefingInputs,
)
from tldw_chatbook.UI.Watchlists_Modules.runs_pane import RunsPane


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile
async def test_next_selection_and_historical_inputs_diverge_after_arrival(tmp_path):
    from datetime import datetime, timedelta, timezone

    from tldw_chatbook.Subscriptions.briefing_service import generate_briefing
    from tldw_chatbook.Subscriptions.item_persist import persist_subscription_item

    db = SubscriptionsDB(tmp_path / "inputs.db", "preview")
    groups = WatchlistBundleService(db)
    group = groups.create(name="Desk")["id"]
    feed = db.add_subscription(name="Site", type="rss", source="https://a.invalid/rss")
    groups.add_source(group, feed)

    def add(title, days):
        with db.transaction() as conn:
            return persist_subscription_item(
                conn,
                feed,
                dict(
                    title=title,
                    url=f"https://a.invalid/{title}",
                    content=title,
                    content_hash=title,
                    content_kind="article",
                    content_format="text",
                ),
                run_id=None,
                now=(datetime.now(timezone.utc) - timedelta(days=days)).isoformat(),
            )

    add("Earlier", 9)
    cited = add("Within", 2)
    first = briefing_inputs(db, group, "auto_featured", None)
    assert "Earlier" not in first and "Within" in first
    later = add("Later", 1)

    def fail(**kwargs):
        raise RuntimeError("Simulated provider failure")

    failed = await generate_briefing(
        db, group, provider="openai", model="stub", chat=fail
    )
    assert failed["status"] == "failed"
    from tldw_chatbook.UI.Screens.watchlists_collections_screen import (
        WatchlistsCollectionsScreen,
    )

    state = WatchlistsCollectionsScreen._read_watchlist_briefing_settings(db, group)
    history = WatchlistsCollectionsScreen._schedule_history_copy(state)
    assert "(failed)" in history and "Last success: Never" in history
    retried = briefing_inputs(db, group, "auto_featured", failed["id"])
    assert "no completed coverage" in retried and "2 selected" in retried
    saved = await generate_briefing(
        db,
        group,
        provider="openai",
        model="stub",
        chat=lambda **kwargs: f"Test [item {cited}]",
    )
    assert saved["status"] == "complete"
    result = briefing_inputs(db, group, "auto_featured", saved["id"])
    assert "Next briefing · 0 selected" in result
    assert "2 selected · 1 cited" in result
    assert f"Cited · #{cited} · Site · Within" in result
    assert f"Uncited · #{later} · Site · Later" in result


def test_replay_shows_loaded_scope_threshold_and_skipped_conditions():
    run = dict(
        status="completed", found_count=10, processed_count=7, backend="local", job_id=5
    )
    rule = dict(
        backend="local",
        name="Desk",
        enabled=True,
        condition_type="error_rate_above",
        condition_value={"threshold": 0.25},
    )
    rules = [
        rule,
        dict(rule, job_id=6, name="Other source"),
        dict(rule, backend="server", name="Remote"),
        dict(rule, name="Muted", enabled=False),
        dict(rule, name="Zero", condition_type="no_items"),
    ]
    text = RunsPane._stats_text(run, rules)
    assert "not historical alerts" in text and "> 0.25 · Match" in text
    assert "Muted · disabled" in text and "Zero · retained = 0 · No match" in text
    assert "Remote" not in text and "Other source" not in text
    for status in ("running", "queued"):
        assert "Loaded rules" not in RunsPane._stats_text(
            dict(run, status=status), rules
        )
    failed = dict(rule, condition_type="run_failed")
    assert "status = failed · Match" in RunsPane._stats_text(
        dict(run, status="failed"), [failed]
    )


def test_local_rule_inputs_and_server_boundary():
    run = dict(status="completed", found_count=10, processed_count=7, backend="local")
    text = RunsPane._stats_text(run)
    assert "7 retained of 10" in text and "30.00%" in text
    run.update(found_count=0, processed_count=0)
    assert "error rate 0.00%" in RunsPane._stats_text(run)
    run.update(backend="server")
    assert "Rule inputs" not in RunsPane._stats_text(run)


@pytest.mark.bootstrap_profile
def test_preview_queue_coverage_per_watchlist_and_capture_limits():
    db = SubscriptionsDB(":memory:", "preview")
    groups = WatchlistBundleService(db)
    first = groups.create(name="First")["id"]
    second = groups.create(name="Second")["id"]
    feed = db.add_subscription(name="Site", type="rss", source="https://a.invalid/rss")
    groups.add_source(first, feed)
    groups.add_source(second, feed)
    with db.transaction() as conn:
        conn.executemany(
            "INSERT INTO subscription_items (subscription_id, url, title, queued_for_briefing) "
            "VALUES (?, ?, ?, 1)",
            [(feed, f"https://a.invalid/{n}", f"Story {n}") for n in range(41)],
        )
    saved = db.insert_briefing(first)
    db.update_briefing(saved, status="complete", body_markdown="Summary")
    with db.transaction() as conn:
        conn.execute(
            "INSERT INTO briefing_items (briefing_id, item_id, featured, provenance_version) "
            "VALUES (?, 41, 1, 1)",
            (saved,),
        )
    one = briefing_inputs(db, first, "curated", saved)
    two = briefing_inputs(db, second, "curated", None)
    assert "0 omitted" in one and "1 selected · 0 cited" in one
    assert "1 omitted" in two and "Story 40" in two
    assert db.list_briefings(second) == []


@pytest.mark.asyncio
async def test_notification_exact_identity_missing_and_mismatched_backend():
    row = dict(
        source_backend="local", source_entity_id="9", source_entity_kind="watchlist_run"
    )
    controller = SimpleNamespace(
        get_run=AsyncMock(
            return_value=dict(run_id=9, backend="local", source_title="Desk")
        ),
        get_item_content=AsyncMock(return_value=None),
    )
    assert "No verified" in await notification_evidence(row, "server", controller, None)
    controller.get_run.assert_not_called()
    assert "Desk" in await notification_evidence(row, "local", controller, None)
    row["source_entity_kind"] = "watchlist_item"
    assert "missing" in await notification_evidence(row, "local", controller, None)
    row["source_entity_kind"] = "briefing"
    db = SimpleNamespace(
        get_briefing=lambda i: dict(id=i, status="complete", body_markdown="Saved text")
    )
    assert "Saved text" in await notification_evidence(row, "local", controller, db)


@pytest.mark.asyncio
async def test_stored_schedule_can_be_cleared_while_globally_disabled():
    events = []

    class Host(App):
        def compose(self):
            pane = ArtifactsPane()
            pane.set_reactive(ArtifactsPane.can_generate, True)
            pane.set_reactive(ArtifactsPane.briefing_schedules_enabled, False)
            pane.set_reactive(ArtifactsPane.briefing_cadence_seconds, 86400)
            yield pane

        def on_briefing_cadence_changed(self, event: BriefingCadenceChanged):
            events.append(event.seconds)

        def on_review_briefing_inputs(self, event: ReviewBriefingInputs):
            events.append("preview")

    host = Host()
    async with host.run_test(size=(120, 40)) as pilot:
        assert host.query_one("#artifacts-cadence-select").disabled
        for action in ("inputs", "off"):
            host.query_one(f"#artifacts-{action}", Button).focus()
            await pilot.press("enter")
        assert events == ["preview", None]


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_schedule_settings_recovery_and_stopped_scheduler(monkeypatch):
    from tldw_chatbook.UI.Screens import watchlists_collections_screen as screen_module
    from Tests.Watchlists.test_watchlists_artifacts_pane import (
        _build_test_app,
        _open_artifacts,
        _seed_watchlist,
        _settle_workers,
    )

    app = _build_test_app()
    group = _seed_watchlist(app)
    app.watchlist_bundle_service.db.set_watchlist_briefing_settings(
        group, briefing_cadence_seconds=86400
    )

    def missing():
        raise RuntimeError("No provider")

    monkeypatch.setattr(screen_module, "default_briefing_provider", missing)
    monkeypatch.setattr(
        screen_module.WatchlistsCollectionsScreen,
        "_briefing_schedules_enabled",
        lambda *args: False,
    )
    async with _open_artifacts(app, group) as (screen, pilot, host):
        await _settle_workers(host)
        await pilot.pause()
        pane = screen.query_one(ArtifactsPane)
        assert pane.default_provider_display == ArtifactsPane.MISSING_PROVIDER
        assert "No saved provider/model" in str(
            pane.query_one("#artifacts-scope-note").renderable
        )
        assert "inactive" in pane.automation_receipt
        receipt = screen._briefing_schedule_receipt_copy(
            dict(
                cadence_seconds=86400,
                scheduler_running=False,
                global_gate_enabled=True,
                reload_acknowledged=True,
            ),
            saved=True,
        )
        assert "scheduler is stopped" in receipt and "scheduler reloaded" not in receipt
        assert "while the app is open" in receipt
        requests = []
        post = screen.post_message

        def capture(message):
            if isinstance(message, screen_module.NavigateToScreen):
                requests.append(message)
                return True
            return post(message)

        monkeypatch.setattr(screen, "post_message", capture)
        pane.query_one("#artifacts-schedule-settings", Button).press()
        await pilot.pause()
        assert len(requests) == 1
        assert requests[0].screen_name == "settings"
        assert requests[0].screen_context == {"category": "schedules"}
