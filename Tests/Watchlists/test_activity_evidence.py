"""Release UX scenarios for activity, selection and scheduling."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from textual.app import App
from textual.widgets import Button

from tldw_chatbook.DB.Subscriptions_DB import SubscriptionsDB
from tldw_chatbook.Subscriptions.watchlist_bundle_service import WatchlistBundleService
from tldw_chatbook.UI.Watchlists_Modules.activity_evidence import (
    notification_evidence,
    saved_briefing_inputs,
)
from tldw_chatbook.UI.Watchlists_Modules.artifacts_pane import (
    ArtifactsPane,
    ReviewBriefingInputs,
)
from tldw_chatbook.UI.Watchlists_Modules.runs_pane import RunsPane


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile
async def test_saved_inputs_separate_cited_articles_and_failed_attempts(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("OPENAI_API_KEY", "fixture-api-key")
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
    later = add("Later", 1)

    def fail(**kwargs):
        raise RuntimeError("Simulated provider failure")

    failed = await generate_briefing(
        db, group, provider="openai", model="stub", chat=fail
    )
    assert failed["status"] == "failed"
    assert "no completed coverage" in saved_briefing_inputs(db, group, failed["id"])
    saved = await generate_briefing(
        db,
        group,
        provider="openai",
        model="stub",
        chat=lambda **kwargs: f"Test [item {cited}]",
    )
    assert saved["status"] == "complete"
    result = saved_briefing_inputs(db, group, saved["id"])
    assert "Earlier" not in result
    assert "2 selected · 1 cited" in result
    assert f"Cited · #{cited} · Site · Within" in result
    assert f"Uncited · #{later} · Site · Later" in result
    other = groups.create(name="Other")["id"]
    assert "no longer available" in saved_briefing_inputs(db, other, saved["id"])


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
    thirds = RunsPane._stats_text(dict(run, found_count=3, processed_count=2), rules)
    assert "rate 0.333333 > 0.25 · Match" in thirds
    assert "could not be loaded" in RunsPane._stats_text(run, None)
    assert "could not be loaded" not in RunsPane._stats_text(run)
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
    # A run the in-flight guard made check nothing never evaluated its rules.
    text = RunsPane._stats_text(dict(run, dispositions={"skipped": 2, "error": 0}))
    assert "Rules not evaluated" in text and "Rule inputs" not in text
    run.update(backend="server")
    assert "Rule inputs" not in RunsPane._stats_text(run)


@pytest.mark.asyncio
async def test_notification_exact_identity_missing_and_mismatched_backend():
    row = dict(
        source_backend="local", source_entity_id="9", source_entity_kind="watchlist_run"
    )
    controller = SimpleNamespace(
        get_run=AsyncMock(
            return_value=dict(run_id=9, backend="local", source_title="Desk")
        ),
    )
    assert "No verified" in await notification_evidence(row, "server", controller, None)
    controller.get_run.assert_not_called()
    assert "Desk" in await notification_evidence(row, "local", controller, None)
    controller.get_run.return_value = dict(run_id=8, backend="local")
    assert "missing" in await notification_evidence(row, "local", controller, None)
    row["source_entity_kind"] = "briefing"
    assert "unavailable" in await notification_evidence(row, "local", controller, None)
    db = SimpleNamespace(
        get_briefing=lambda i: dict(id=i, status="complete", body_markdown="Saved text")
    )
    assert "Saved text" in await notification_evidence(row, "local", controller, db)


@pytest.mark.asyncio
async def test_a_written_briefing_offers_the_inputs_it_used():
    events = []

    class Host(App):
        def compose(self):
            pane = ArtifactsPane()
            row = dict(id=4, status="complete", body_markdown="Saved text")
            pane.set_reactive(ArtifactsPane.briefings, [row])
            pane.set_reactive(ArtifactsPane.selected_briefing, row)
            yield pane

        def on_review_briefing_inputs(self, event: ReviewBriefingInputs):
            events.append(event)

    host = Host()
    async with host.run_test(size=(120, 40)) as pilot:
        host.query_one("#artifacts-inputs", Button).press()
        await pilot.pause()
        assert len(events) == 1
