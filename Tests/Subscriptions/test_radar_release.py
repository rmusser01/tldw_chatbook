"""Repeatable release measurement. All external effects are in-process recordings."""

from contextlib import closing
from datetime import UTC, datetime, timedelta
import json
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from Tests.Subscriptions import test_radar_collection as shared
from Tests.Subscriptions.test_radar_revisions import queue
from tldw_chatbook.Subscriptions import briefing_service, radar_briefing
from tldw_chatbook.Subscriptions.briefing_selection import select_briefing_items

pytestmark = [pytest.mark.bootstrap_profile, pytest.mark.asyncio]


@pytest.mark.parametrize("enabled", [False, True], ids=["disabled", "enabled"])
async def test_offline_release(tmp_path, monkeypatch, enabled):
    clock = [datetime(2026, 12, 10, 12, tzinfo=UTC)]
    monkeypatch.setattr(shared.radar, "now_utc", lambda: clock[0])
    early = dict(
        shared.PAPER, abstract="Memory increased.", published_date="2026-12-09"
    )
    late = dict(
        early,
        id="2",
        title="Late memory",
        doi="10.1234/y",
        url="https://example.org/b",
        published_date="2026-12-08",
    )
    requests, unauthorized, charges, reports = [], [], [], []
    alerts = Mock()
    path = tmp_path / "radar.db"
    stage = "first"
    expected_requests = {
        ("first", "arxiv", 1),
        ("first", "openalex", 1),
        ("failure", "arxiv", 2),
        ("resume", "arxiv", 2),
        ("replay", "arxiv", 1),
        ("replay", "openalex", 1),
        ("replay", "arxiv", 2),
    }

    async def fetch(profile, provider, window):
        key = (stage, provider, window.page)
        requests.append(key)
        if (
            profile.query != "memory"
            or key not in expected_requests
            or requests.count(key) != 1
        ):
            unauthorized.append(key)
        if provider == "openalex":
            return shared.ProviderPage(provider, "memory", "complete", (early,), 1)
        if window.page == 1:
            return shared.ProviderPage(provider, "memory", "truncated", (early,), 2)
        if stage == "failure":
            return shared.ProviderPage(provider, "memory", "failed", reason="transient")
        return shared.ProviderPage(provider, "memory", "complete", (late,), 2)

    # The second page must fail in a later check for this recovery scenario.
    monkeypatch.setattr(shared.radar, "PAGES_PER_CHECK", 1)
    monkeypatch.setattr(shared.radar, "fetch_page", fetch)
    if not enabled:
        monkeypatch.setattr(
            briefing_service,
            "inspect_briefing_provider",
            lambda *_: briefing_service.BriefingProvider(issue="disabled"),
        )

    def record(kind, options):
        if (
            not enabled
            or options["model"] != "m"
            or options["api_endpoint"] not in ("local", "local-llm")
        ):
            unauthorized.append(kind)
        size = 128 + len(
            (
                options["system_message"] + options["messages_payload"][0]["content"]
            ).encode()
        )
        cap = options["max_tokens"]
        charges.append((kind, size + cap, (size + 2 * cap) / 1_000_000))

    def analyze(**options):
        record("analysis", options)
        return json.dumps(
            {"findings": "Memory increased.", "sample": "Invented sample"}
        )

    def service(db):
        return shared.LocalWatchlistsService(
            db_factory=lambda: db, radar_policy=Mock(), notification_dispatcher=alerts
        )

    async def publish(db, wid, expected):
        selection = select_briefing_items(db, wid, mode="auto", now=clock[0])
        assert {i["item_id"] for i in selection.items} == expected
        q = queue(db, clock)
        q.pricing = lambda *_: SimpleNamespace(input_per_mtok=1, output_per_mtok=2)
        q.chat = analyze
        await q.step()

        def brief(**options):
            record("briefing", options)
            return " ".join(f"Memory increased. [item {i}]" for i in sorted(expected))

        report = await briefing_service.generate_briefing(
            db, wid, chat=brief, provider="local_llm", model="m", now=clock[0]
        )
        if not enabled:
            assert report["status"] == "failed" and "disabled" in report["error"]
            return
        assert report["status"] == "complete"
        body = radar_briefing.report_with_warnings(db, db.get_briefing(report["id"]))[
            "body_markdown"
        ]
        assert set(briefing_service.extract_citation_ids(body)) == expected
        assert (
            "Unverified model interpretation" in body and "Invented sample" not in body
        )
        quotes = body.split("## Exact quotations")[-1]
        assert "Verification unavailable" not in body
        assert quotes.count("Memory increased.") == len(expected)
        reports.append(report["id"])

    start = perf_counter()
    with closing(shared.SubscriptionsDB(path)) as db:
        lists = shared.WatchlistBundleService(db)
        a, b = [lists.create(name)["id"] for name in ("First", "Second")]
        sid = shared.radar.save_watch(
            db,
            "Research",
            shared.RadarProfile(query="memory", limit=1),
            watchlist_id=a,
            frequency=3600,
        )
        lists.add_source(b, sid)
        local = service(db)
        await local.create_alert_rule(
            name="New",
            condition_type="items_above",
            condition_value={"threshold": 0},
            source_id=sid,
        )
        if enabled:
            queue(db, clock).enable(sid, "local", "m", tokens=50000, usd=1)
        result = await shared.check(local, sid)
        (first,) = db.get_reader_items_page(watchlist_id=a).items
        assert first["title"] == early["title"] and result["stats"]["incomplete"]
        assert (
            db.conn.execute(
                "SELECT count(DISTINCT provider) FROM radar_observations"
            ).fetchone()[0]
            == 2
        )
        elapsed = perf_counter() - start
        stage = "failure"
        failed = await shared.check(local, sid)
        assert failed["stats"]["radar"]["arxiv"]["state"] == "transient"
        await publish(db, a, {first["id"]})
        assert alerts.dispatch.call_count == 1

    stage = "resume"
    clock[0] += timedelta(minutes=5)
    with closing(shared.SubscriptionsDB(path)) as db:
        local = service(db)
        resumed = await shared.check(local, sid)
        assert resumed["stats"]["items_ingested"] == 1
        assert requests[-1] == ("resume", "arxiv", 2)
        all_items = {
            row["id"] for row in db.get_reader_items_page(watchlist_id=b).items
        }
        assert len(all_items) == 2
        await publish(db, a, all_items - {first["id"]} if enabled else all_items)
        await publish(db, b, all_items)
        stage = "replay"
        for _ in range(2):
            replay = await shared.check(local, sid)
            assert replay["stats"]["items_ingested"] == 0
        assert alerts.dispatch.call_count == 2
        assert len(db.get_reader_items_page(watchlist_id=a).items) == 2
        assert not unauthorized and set(requests) == expected_requests
        assert [c[0] for c in charges] == (
            ["analysis", "briefing", "analysis", "briefing", "briefing"]
            if enabled
            else []
        )
        usage = db.conn.execute(
            "SELECT sum(tokens),sum(usd) FROM radar_usage"
        ).fetchone()
        if enabled:
            assert usage[0] == sum(c[1] for c in charges if c[0] == "analysis")
            assert usage[1] == pytest.approx(
                sum(c[2] for c in charges if c[0] == "analysis")
            )
        else:
            assert usage[0] is None
        verified = resolved = unsupported = 0
        for rid in reports:
            for row in db.conn.execute(
                """SELECT p.*,i.content FROM radar_passages p
                      JOIN subscription_items i ON i.id=p.item_id WHERE briefing_id=?""",
                (rid,),
            ):
                verified += 1
                if (
                    row["field"] == "findings"
                    and row["section"] == "abstract"
                    and row["content"][row["start_offset"] : row["end_offset"]]
                    == "Memory increased."
                ):
                    resolved += 1
                else:
                    unsupported += 1
        assert verified == resolved == (4 if enabled else 0) and not unsupported
        print(
            "RADAR_RELEASE",
            json.dumps(
                dict(
                    enabled=enabled,
                    first_seconds=round(elapsed, 3),
                    requests=requests,
                    alerts=alerts.dispatch.call_count,
                    papers=len(all_items),
                    published=len(reports),
                    rejected_samples=sum(c[0] == "analysis" for c in charges),
                    duplicates=alerts.dispatch.call_count - 2,
                    unsupported=unsupported,
                    verified=verified,
                    resolved=resolved,
                    unauthorized=len(unauthorized),
                    models=charges,
                    tokens=sum(c[1] for c in charges),
                    estimated_usd=round(sum(c[2] for c in charges), 6),
                )
            ),
        )
