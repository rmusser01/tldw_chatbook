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
