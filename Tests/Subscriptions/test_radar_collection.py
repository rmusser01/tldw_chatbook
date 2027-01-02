"""Real subscription claims and reader persistence with scripted provider pages."""

import asyncio
from datetime import UTC, datetime, timedelta
from unittest.mock import Mock

import pytest

from tldw_chatbook.DB.Subscriptions_DB import SubscriptionsDB
from tldw_chatbook.DB.research_radar import RadarProfile, RadarStore
from tldw_chatbook.Research_Interop.radar import ProviderPage
from tldw_chatbook.Scheduling.scheduler.handlers.watchlist_check_handler import (
    WatchlistCheckHandler,
)
from tldw_chatbook.Scheduling.services.watchlist_projection import WatchlistProjection
from tldw_chatbook.Subscriptions.local_watchlists_service import LocalWatchlistsService
from tldw_chatbook.Subscriptions.watchlist_bundle_service import WatchlistBundleService
from tldw_chatbook.Subscriptions import radar_collection as radar

pytestmark = [pytest.mark.bootstrap_profile, pytest.mark.asyncio]

PAPER = dict(
    id="1",
    title="Agent memory",
    doi="10.1234/x",
    url="https://example.org/a",
    abstract="Study",
)


@pytest.fixture
def setup(tmp_path, monkeypatch):
    db = SubscriptionsDB(tmp_path / "test.db")
    bundles = WatchlistBundleService(db)
    wid = bundles.create(name="Lab")["id"]
    sid = radar.save_watch(
        db,
        "Agents",
        RadarProfile(query="agents", limit=1),
        watchlist_id=wid,
        frequency=3600,
    )
    clock = [datetime(2026, 12, 10, tzinfo=UTC)]
    monkeypatch.setattr(radar, "now_utc", lambda: clock[0])
    # One page per check keeps the resume paths in reach of a two-page fixture.
    monkeypatch.setattr(radar, "PAGES_PER_CHECK", 1)
    monkeypatch.setattr(radar, "PAGE_PAUSE", 0)
    service = LocalWatchlistsService(db_factory=lambda: db, radar_policy=Mock())
    yield db, service, sid, wid, clock
    db.close()


async def check(service, sid):
    run = await service.launch_run(source_id=sid)
    assert run["_claim_acquired"]
    return await service.execute_run(run["run_id"])


async def test_projection_overlap_and_read(setup, monkeypatch):
    db, service, sid, wid, clock = setup
    gate = asyncio.Event()
    started = asyncio.Event()
    calls = []

    async def fetch(profile, provider, window):
        calls.append(provider)
        started.set()
        await gate.wait()
        return ProviderPage(provider, "agents", "complete", (PAPER,), 1)

    monkeypatch.setattr(radar, "fetch_page", fetch)
    task = WatchlistProjection(db).list_jobs()[0]
    handler = WatchlistCheckHandler(db, watchlists_service=service)
    scheduled = asyncio.create_task(handler.handle({"id": task.id}))
    await asyncio.wait_for(started.wait(), 10)
    joined = await service.launch_run(source_id=sid)
    assert not joined["_claim_acquired"]
    gate.set()
    await scheduled
    assert sorted(calls) == ["arxiv", "openalex"]
    assert len(db.get_reader_items_page(watchlist_id=wid).items) == 1
    assert db.conn.execute("SELECT count(*) FROM radar_observations").fetchone()[0] == 2
    assert (await check(service, sid))["stats"]["items_ingested"] == 0
    saved = RadarStore(db).get(sid)
    RadarStore(db).edit(sid, saved.revision, saved.profile, paused=True, frequency=3600)
    await handler.handle({"id": task.id})
    assert len(calls) == 4
    RadarStore(db).edit(sid, 2, saved.profile, paused=False, frequency=3600)
    await handler.handle({"id": task.id})
    assert len(calls) == 6
    service.radar_policy.require_allowed.side_effect = PermissionError("private")
    denied = await check(service, sid)
    assert denied["status"] == "failed" and len(calls) == 6
    assert "private" not in str(denied)


async def test_partial_restart_rate_limit_late_and_catchup(setup, monkeypatch):
    db, service, sid, wid, clock = setup
    calls = []

    async def fetch(profile, provider, window):
        calls.append((provider, window.page, window.start, window.end))
        if provider == "openalex" and len(calls) <= 2:
            return ProviderPage(provider, "agents", "failed", reason="rate_limited")
        if len(calls) > 4:
            return ProviderPage(provider, "agents", "complete", (), 0)
        return ProviderPage(
            provider,
            "agents",
            "truncated" if provider == "arxiv" and window.page == 1 else "complete",
            (dict(PAPER, id=str(window.page), doi=f"10.1234/{window.page}"),),
            2 if provider == "arxiv" else 1,
        )

    monkeypatch.setattr(radar, "fetch_page", fetch)
    first = await check(service, sid)
    assert "rate_limited" in str(first["stats"]["radar"])
    assert "truncated" in str(first["stats"]["radar"])
    with_db = SubscriptionsDB(db.db_path_str)
    try:
        reopened = LocalWatchlistsService(
            db_factory=lambda: with_db, radar_policy=Mock()
        )
        second = await check(reopened, sid)
        assert second["stats"]["items_ingested"] == 1
        assert calls[-1][:2] == ("arxiv", 2)
        clock[0] += timedelta(hours=1)
        await check(reopened, sid)
        assert len(calls) == 4 and calls[-1][:2] == ("openalex", 1)
        clock[0] += timedelta(days=30)
        catchup = await check(reopened, sid)
        assert calls[-1][2] <= calls[0][3] and calls[-1][3] < clock[0].date()
        assert "stale" in str(catchup["stats"]["radar"])
        assert len(db.get_reader_items_page(watchlist_id=wid).items) == 2
    finally:
        with_db.close()


async def test_stale_and_rollback(setup, monkeypatch):
    db, service, sid, wid, clock = setup

    async def fetch(profile, provider, window):
        return ProviderPage(provider, "agents", "complete", (PAPER,), 1)

    monkeypatch.setattr(radar, "fetch_page", fetch)
    with db.transaction() as conn:
        conn.execute(
            "CREATE TRIGGER broken BEFORE INSERT ON radar_progress BEGIN SELECT RAISE(ABORT,'fault'); END"
        )
    assert (await check(service, sid))["status"] == "failed"
    assert not db.get_reader_items_page(watchlist_id=wid).items
    db.conn.execute("DROP TRIGGER broken")

    async def stale(profile, provider, window):
        if provider == "arxiv":
            RadarStore(db).edit(
                sid, 1, RadarProfile(query="different"), paused=False, frequency=3600
            )
        return await fetch(profile, provider, window)

    monkeypatch.setattr(radar, "fetch_page", stale)
    await check(service, sid)
    assert not db.get_reader_items_page(watchlist_id=wid).items
    assert not db.conn.execute("SELECT * FROM radar_progress").fetchall()


async def test_failed_and_empty_receipts_are_distinct(setup, monkeypatch):
    from tldw_chatbook.UI.Watchlists_Modules.runs_pane import RunsPane

    db, service, sid, wid, clock = setup
    state = "failed"

    async def fetch(profile, provider, window):
        return ProviderPage(provider, "secret payload", state, (), 0)

    monkeypatch.setattr(radar, "fetch_page", fetch)
    failed = await check(service, sid)
    assert failed["status"] == "failed"
    detail = RunsPane._stats_text(failed)
    assert "arxiv" in detail and "failed" in detail and "Next check" in detail
    assert "secret payload" not in detail
    assert "incomplete" in radar.reader_label(radar.read_coverage(db), [sid])
    state = "complete"
    result = await check(service, sid)
    assert "0 records" in RunsPane._stats_text(result)
    assert "quiet" in radar.reader_label(radar.read_coverage(db), [sid])
    clock[0] += timedelta(days=2)
    assert "incomplete" in radar.reader_label(radar.read_coverage(db), [sid])


async def test_real_provider_pages_late_arrival_and_alert_replay(setup, monkeypatch):
    from types import SimpleNamespace
    from tldw_chatbook.Research_Interop import academic_providers as api

    db, service, sid, wid, clock = setup
    dispatcher = service.notification_dispatcher = Mock()
    await service.create_alert_rule(
        name="New",
        condition_type="items_above",
        condition_value={"threshold": 0},
        source_id=sid,
    )
    sent = {}
    record = "2612.00001"

    def response(client, method, url, **kwargs):
        sent[url] = kwargs["params"]
        if url == api.ARXIV_API_ENDPOINT:
            return SimpleNamespace(
                text=f"""<feed xmlns="http://www.w3.org/2005/Atom"
                xmlns:opensearch="http://a9.com/-/spec/opensearch/1.1/">
                <opensearch:totalResults>1</opensearch:totalResults>
                <entry><id>http://arxiv.org/abs/{record}v1</id><title>Agents</title>
                <published>2026-12-09T12:00:00Z</published></entry></feed>"""
            )
        return SimpleNamespace(
            text='{"meta":{"count":1},"results":[{"id":"https://openalex.org/W1","doi":"https://doi.org/10.48550/arxiv.2612.00001","title":"Agents"}]}'
        )

    monkeypatch.setattr(api, "_request_with_retries", response)
    assert (await check(service, sid))["stats"]["items_ingested"] == 1
    a = sent[api.ARXIV_API_ENDPOINT]
    assert "submittedDate:[20261204" in a["search_query"]
    assert int(a["start"]) == 0 and int(a["max_results"]) == 1
    oa = sent[api.OPENALEX_API_BASE + "/works"]
    assert (
        oa["page"] == 1
        and oa["filter"]
        == "from_publication_date:2026-12-04,to_publication_date:2026-12-10"
    )
    assert (await check(service, sid))["stats"]["items_ingested"] == 0
    assert dispatcher.dispatch.call_count == 1
    clock[0] += timedelta(days=1)
    record = "2612.00002"
    assert (await check(service, sid))["stats"]["items_ingested"] == 1
    assert "submittedDate:[20261209" in sent[api.ARXIV_API_ENDPOINT]["search_query"]
    assert len(db.get_reader_items_page(watchlist_id=wid).items) == 2
    assert dispatcher.dispatch.call_count == 2


async def test_bad_record_does_not_block_healthy_page(setup, monkeypatch):
    db, service, sid, wid, clock = setup

    async def fetch(profile, provider, window):
        raw = PAPER if provider == "arxiv" else dict(PAPER, url="file:///secret")
        return ProviderPage(provider, "agents", "complete", (raw,), 1)

    monkeypatch.setattr(radar, "fetch_page", fetch)
    result = await check(service, sid)
    assert result["stats"]["items_ingested"] == 1
    assert "invalid_record" in str(result["stats"]["radar"])
    assert "secret" not in str(result)


async def test_retry_does_not_starve_new_dates_or_change_due_time(setup, monkeypatch):
    db, service, sid, wid, clock = setup
    requests = []

    async def fetch(profile, provider, window):
        requests.append((provider, window.end))
        if provider == "openalex":
            return ProviderPage(provider, "agents", "failed", reason="rate_limited")
        return ProviderPage(provider, "agents", "complete", (), 0)

    monkeypatch.setattr(radar, "fetch_page", fetch)
    first = await check(service, sid)
    clock[0] += timedelta(minutes=5)
    wait = await check(service, sid)
    assert len(requests) == 2
    assert wait["stats"]["next_check"] == first["stats"]["next_check"]
    clock[0] += timedelta(days=1)
    await check(service, sid)
    # The two authorized fetches are concurrent. Check each provider's window.
    assert sorted(requests[2:]) == [
        ("arxiv", clock[0].date()),
        ("openalex", (clock[0] - timedelta(days=1)).date()),
    ]


async def test_runs_renders_coverage_on_selection(setup, monkeypatch):
    from textual.app import App
    from textual.widgets import Static
    from tldw_chatbook.UI.Watchlists_Modules.runs_pane import RunsPane

    db, service, sid, wid, clock = setup

    async def fetch(profile, provider, window):
        return ProviderPage(provider, "secret", "failed", reason="short_page")

    monkeypatch.setattr(radar, "fetch_page", fetch)
    result = await check(service, sid)

    class Host(App):
        def compose(self):
            yield RunsPane()

    app = Host()
    async with app.run_test(size=(110, 38)) as pilot:
        app.query_one(RunsPane).selected_run = result
        await pilot.pause()
        detail = str(app.query_one("#runs-detail-stats", Static).content)
        assert "short_page" in detail and "Next check" in detail
        assert "openalex" in detail and "arxiv" in detail and "secret" not in detail
