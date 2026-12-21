"""Local Radar audit regressions with real claims, SQLite and scripted requests."""

import asyncio
from contextlib import closing
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from Tests.Subscriptions import test_radar_collection as shared
from tldw_chatbook.DB.Subscriptions_DB import SubscriptionsDB
from tldw_chatbook.DB.research_radar import RadarStore
from tldw_chatbook.Research_Interop.radar import ProviderPage
from tldw_chatbook.Subscriptions import radar_collection as radar
from tldw_chatbook.Subscriptions.radar_analysis import AnalysisQueue
from tldw_chatbook.Subscriptions.watchlist_bundle_service import WatchlistBundleService

setup = shared.setup
pytestmark = [pytest.mark.bootstrap_profile, pytest.mark.asyncio]


def queue(db, chat):
    return AnalysisQueue(
        db,
        policy=Mock(),
        chat=chat,
        route=lambda: SimpleNamespace(ready=True, endpoint="local", model="m"),
        pricing=lambda *_: SimpleNamespace(input_per_mtok=1, output_per_mtok=2),
    )


@pytest.mark.parametrize("remove", ["single", "batch", "delete"])
async def test_final_detach_requires_explicit_resume_after_restart(
    setup, monkeypatch, remove
):
    db, service, sid, wid, _ = setup
    bundles = WatchlistBundleService(db)
    other = bundles.create(name="Shared")["id"]
    bundles.add_source(other, sid)
    bundles.remove_source(wid, sid)
    requests = []

    async def fetch(profile, provider, window):
        requests.append(provider)
        return ProviderPage(provider, "q", "complete", (shared.PAPER,), 1)

    monkeypatch.setattr(radar, "fetch_page", fetch)
    task = shared.WatchlistProjection(db).list_jobs()[0]
    handler = shared.WatchlistCheckHandler(db, watchlists_service=service)
    await handler.handle({"id": task.id})
    assert len(requests) == 2
    chat = Mock(return_value="{}")
    q = queue(db, chat)
    q.enable(sid, "local", "m", tokens=5000, usd=1)
    if remove == "single":
        bundles.remove_source(other, sid)
    elif remove == "batch":
        bundles.update_sources(other, add_ids=[], remove_ids=[sid])
    else:
        bundles.delete(other)
    await handler.handle({"id": task.id})
    await shared.check(service, sid)
    await q.step()
    assert (len(requests), chat.call_count) == (2, 0)
    with closing(SubscriptionsDB(db.db_path_str)) as restored:
        WatchlistBundleService(restored).add_source(wid, sid)
        assert len(restored.get_reader_items_page(watchlist_id=wid).items) == 1
        reopened = shared.LocalWatchlistsService(
            db_factory=lambda: restored, radar_policy=Mock()
        )
        await shared.check(reopened, sid)
        q = queue(restored, chat)
        await q.step()
        assert (len(requests), chat.call_count) == (2, 0)
        store = RadarStore(restored)
        saved = store.get(sid)
        store.edit(sid, saved.revision, saved.profile, frequency=3600, paused=False)
        await shared.check(reopened, sid)
        await q.step()
        assert (len(requests), chat.call_count) == (4, 0)
        assert not restored.conn.execute("SELECT * FROM radar_usage").fetchall()
        q.enable(sid, "local", "m", tokens=5000, usd=1)
        await q.step()
        assert chat.call_count == 1
        assert restored.conn.execute("SELECT usd FROM radar_usage").fetchone()[0] > 0


@pytest.mark.parametrize("revoke", ["detach", "owner", "policy"])
async def test_authority_changes_before_commit(setup, monkeypatch, tmp_path, revoke):
    db, service, sid, wid, _ = setup
    gate = asyncio.Event()
    ready = asyncio.Event()

    async def fetch(profile, provider, window):
        ready.set()
        await gate.wait()
        return ProviderPage(provider, "q", "complete", (shared.PAPER,), 1)

    monkeypatch.setattr(radar, "fetch_page", fetch)
    with closing(SubscriptionsDB(tmp_path / "replacement.db")) as other:
        task = asyncio.create_task(shared.check(service, sid))
        await asyncio.wait_for(ready.wait(), 10)
        if revoke == "detach":
            WatchlistBundleService(db).remove_source(wid, sid)
        elif revoke == "owner":
            service.db_factory = lambda: other
        else:
            service.radar_policy.require_allowed.return_value = False
        gate.set()
        result = await task
        assert result["status"] == "failed"
        assert not other.conn.execute("SELECT id FROM local_watchlist_runs").fetchall()
        assert not db.conn.execute("SELECT * FROM radar_progress").fetchall()
        assert not db.conn.execute("SELECT * FROM radar_observations").fetchall()
        assert (
            db.conn.execute("SELECT status FROM local_watchlist_runs").fetchone()[0]
            == "failed"
        )


@pytest.mark.parametrize("revoke", ["detach", "policy", "owner"])
async def test_revoked_before_dispatch_does_not_bill(setup, monkeypatch, revoke):
    db, service, sid, wid, _ = setup

    async def fetch(profile, provider, window):
        return ProviderPage(provider, "q", "complete", (shared.PAPER,), 1)

    monkeypatch.setattr(radar, "fetch_page", fetch)
    await shared.check(service, sid)
    chat = Mock(return_value="{}")
    q = queue(db, chat)
    q.enable(sid, "local", "m", tokens=5000, usd=1)
    claim = q.claim

    def gated_claim():
        job = claim()
        assert job
        if revoke == "detach":
            WatchlistBundleService(db).remove_source(wid, sid)
        elif revoke == "policy":
            q.policy.require_allowed.return_value = False
        else:
            q.policy = Mock()
        return job

    monkeypatch.setattr(q, "claim", gated_claim)
    await q.step()
    chat.assert_not_called()
    assert tuple(
        db.conn.execute(
            "SELECT coalesce(sum(tokens),0),coalesce(sum(usd),0) FROM radar_usage"
        ).fetchone()
    ) == (0, 0)


async def test_server_arxiv_identity_contract_and_explicit_links(setup, monkeypatch):
    from tldw_chatbook.Research_Interop import academic_providers as api
    from tldw_chatbook.Subscriptions.radar_history import history

    db, service, sid, _, _ = setup
    # tldw_server Research/discovery gateway adapter's public fixture cases.
    for raw, base in (
        ("2601.01234v2", "2601.01234"),
        ("0704.0001v12", "0704.0001"),
        ("math.GT/0309136v1", "math.gt/0309136"),
        ("cond-mat/0207270", "cond-mat/0207270"),
    ):
        assert api._arxiv_doi("http://arxiv.org/abs/" + raw) == "10.48550/arxiv." + base
    for bad in (
        "hep-th",
        "hep-th/9901",
        "2401.00001v0",
        "2401.00001/extra",
        "2401.00001?private",
    ):
        assert api._arxiv_doi("https://arxiv.org/abs/" + bad) is None
    assert api._arxiv_doi("https://notarxiv.org/abs/2401.00001") is None
    RadarStore(db).edit(
        sid,
        1,
        radar.RadarProfile(query="q", providers=("arxiv",)),
        frequency=3600,
        paused=False,
    )

    def request(*args, **kwargs):
        return SimpleNamespace(
            text="""<feed xmlns="http://www.w3.org/2005/Atom"
        xmlns:opensearch="http://a9.com/-/spec/opensearch/1.1/"
        xmlns:arxiv="http://arxiv.org/schemas/atom">
        <opensearch:totalResults>2</opensearch:totalResults>
        <entry><id>http://arxiv.org/abs/hep-th/9901001v1</id><title>Study</title>
        <arxiv:doi>DOI: 10.5555/SHARED.DISCOVERY.2026</arxiv:doi></entry>
        <entry><id>http://arxiv.org/abs/hep-th/9901002v1</id><title>Study</title></entry>
        </feed>"""
        )

    monkeypatch.setattr(api, "_request_with_retries", request)
    assert (await shared.check(service, sid))["stats"]["items_ingested"] == 2
    assert (await shared.check(service, sid))["stats"]["items_ingested"] == 0
    assert [
        tuple(r)
        for r in db.conn.execute(
            "SELECT record_id,version,doi,item_id FROM radar_observations ORDER BY item_id"
        )
    ] == [
        ("hep-th/9901001", "1", "10.48550/arxiv.hep-th/9901001", 1),
        ("hep-th/9901002", "1", "10.48550/arxiv.hep-th/9901002", 2),
    ]
    assert "10.5555/shared.discovery.2026" in str(history(db, 1))
    assert "10.5555/shared.discovery.2026" not in str(history(db, 2))


async def test_review_conflicts_on_restart_without_duplicate_alerts(setup, monkeypatch):
    import re
    from textual.app import App
    from textual.widgets import Static
    from tldw_chatbook.Subscriptions import radar_briefing
    from tldw_chatbook.UI.Watchlists_Modules import radar_details
    from tldw_chatbook.UI.Watchlists_Modules.runs_pane import RunsPane

    db, service, sid, wid, _ = setup
    RadarStore(db).edit(
        sid, 1, radar.RadarProfile(query="q", limit=3), frequency=3600, paused=False
    )
    dispatcher = service.notification_dispatcher = Mock()
    await service.create_alert_rule(
        name="New",
        condition_type="items_above",
        condition_value={"threshold": 0},
        source_id=sid,
    )
    changed = False

    async def fetch(profile, provider, window):
        records = (shared.PAPER,)
        if changed:
            records = (
                dict(shared.PAPER, doi="10.1234/b"),
                dict(
                    shared.PAPER, id="2", doi="10.1234/c", url="https://example.org/b"
                ),
            )
        return ProviderPage(provider, "q", "complete", records, len(records))

    monkeypatch.setattr(radar, "fetch_page", fetch)
    await shared.check(service, sid)
    changed = True
    assert (await shared.check(service, sid))["stats"]["items_ingested"] == 1
    replay = await shared.check(service, sid)
    assert replay["stats"]["incomplete"]
    assert dispatcher.dispatch.call_count == 2
    text = RunsPane._stats_text(replay)
    assert "2 unresolved" in text and "Radar analysis" in text
    assert len(db.get_reader_items_page(watchlist_id=wid).items) == 2
    with closing(SubscriptionsDB(db.db_path_str)) as restored:
        assert "conflict" in radar.reader_label(radar.read_coverage(restored), [sid])
        assert (
            restored.conn.execute("SELECT complete FROM radar_days").fetchone()[0] == 0
        )
        items = [dict(item_id=1, source_id=sid, title="Agent memory", content="Study")]
        radar_briefing.annotate(restored, wid, items)
        assert "conflict" in radar_briefing.finalize(
            "Body", items, re.compile(r"\[item (\d+)\]")
        )
        q = queue(restored, Mock())
        monkeypatch.setattr(radar_details, "default_route", q.route)
        host = App()
        async with host.run_test() as pilot:
            await host.push_screen(
                radar_details.AnalysisDialog(
                    q, sid, lambda: True, *radar_details._read(q, sid, None)
                )
            )
            await pilot.pause()
            panel = str(host.screen.query_one("#radar-conflicts", Static).content)
            assert all(
                part in panel
                for part in (
                    "arxiv",
                    "openalex",
                    "10.1234/x",
                    "10.1234/b",
                    "Agent memory",
                )
            )
            assert panel.count("10.1234/b") == 2


async def test_existing_truncated_arxiv_aliases_require_review_before_replay(
    setup, monkeypatch
):
    db, service, sid, _, _ = setup

    async def fetch(profile, provider, window):
        url = "https://arxiv.org/abs/hep-th/9901001v1"
        p = dict(shared.PAPER, id=url, url=url, doi="10.48550/arxiv.hep-th/9901001")
        if provider == "arxiv":
            return ProviderPage(provider, "q", "complete", (p,), 1)
        return ProviderPage(provider, "q", "complete", (), 0)

    monkeypatch.setattr(radar, "fetch_page", fetch)
    await shared.check(service, sid)
    with db.transaction() as conn:
        conn.execute("UPDATE radar_works SET doi='10.48550/arxiv.hep-th'")
        conn.execute("UPDATE radar_observations SET doi='10.48550/arxiv.hep-th'")
        conn.execute("INSERT INTO radar_aliases VALUES ('arxiv','hep-th/9901002',1)")
        conn.execute(
            """INSERT INTO radar_observations(source_id,provider,record_id,version,doi,title,item_id)
            VALUES (?,'arxiv','hep-th/9901002','1','10.48550/arxiv.hep-th','Other',1)""",
            (sid,),
        )
        conn.execute("UPDATE subscription_items SET status='reviewed'")
    assert radar.read_coverage(db)[sid] == "conflict"
    assert (await shared.check(service, sid))["stats"]["conflicts"] == 2
    assert [
        tuple(row)
        for row in db.conn.execute("SELECT id,status FROM subscription_items")
    ] == [(1, "reviewed")]
    assert (
        db.conn.execute(
            "SELECT count(*) FROM radar_observations WHERE item_id=1"
        ).fetchone()[0]
        == 2
    )


@pytest.mark.parametrize(
    "invalid",
    [
        {"abstract": ["private"]},
        {"authors": {"private": 1}},
        {"published_date": [2026]},
        {"title": []},
        {"updates": [{"type": "correction", "DOI": ["private"]}]},
        {"retracted": "true"},
        {"relations": {"is-version-of": [None]}},
        {"issued": [[]]},
    ],
)
async def test_malformed_sibling_isolated_and_retryable(setup, monkeypatch, invalid):
    db, service, sid, wid, _ = setup
    calls = []
    bad = True

    async def fetch(profile, provider, window):
        calls.append(provider)
        paper = shared.PAPER
        if provider == "openalex":
            paper = dict(
                shared.PAPER,
                id="2",
                url="https://example.org/b",
                doi="10.1234/b",
                **(invalid if bad else {}),
            )
        return ProviderPage(provider, "q", "complete", (paper,), 1)

    monkeypatch.setattr(radar, "fetch_page", fetch)
    result = await shared.check(service, sid)
    assert result["stats"]["items_ingested"] == 1
    assert "private" not in str(result)
    states = result["stats"]["radar"]
    assert states["arxiv"]["through"] and states["openalex"]["through"] is None
    assert states["openalex"]["state"] == "invalid_record"
    bad = False
    assert (await shared.check(service, sid))["stats"]["items_ingested"] == 1
    assert sorted(calls) == ["arxiv", "openalex", "openalex"]
    assert len(db.get_reader_items_page(watchlist_id=wid).items) == 2


@pytest.mark.parametrize(
    "total,items",
    [
        (0, [shared.PAPER]),
        (1, [shared.PAPER, shared.PAPER]),
        (2, [shared.PAPER, shared.PAPER]),
    ],
)
async def test_impossible_exhaustion_fails_preview(monkeypatch, total, items):
    from tldw_chatbook.Research_Interop import academic_providers as api

    monkeypatch.setattr(
        api, "search_openalex", lambda **kw: dict(total_results=total, items=items)
    )
    (page,) = await radar.preview_pages(
        radar.RadarProfile(query="q", providers=("openalex",), limit=2)
    )
    assert page.status == "failed" and page.reason == "inconsistent_page"


@pytest.mark.parametrize("defect", ["duplicate", "total", "oversize", "empty"])
async def test_consistent_partial_final_page_after_restart(setup, monkeypatch, defect):
    from datetime import timedelta

    db, service, sid, wid, clock = setup
    RadarStore(db).edit(
        sid, 1, radar.RadarProfile(query="q", limit=2), frequency=3600, paused=False
    )

    def paper(i):
        return dict(
            shared.PAPER, id=str(i), doi=f"10.1234/{i}", url=f"https://example.org/{i}"
        )

    mode = "empty"

    async def fetch(profile, provider, window):
        if provider == "arxiv" or mode == "empty":
            return ProviderPage(provider, "q", "complete", (), 0)
        if window.page == 1:
            return ProviderPage(provider, "q", "truncated", (paper(1), paper(2)), 3)
        records = (paper(3),)
        total = 3
        if mode == "bad":
            if defect == "duplicate":
                records = (paper(1),)
            elif defect == "total":
                total = 4
                records = (paper(3), paper(4))
            elif defect == "oversize":
                records = (paper(3), paper(4), paper(5))
            else:
                records = ()
                total = 2
        return ProviderPage(provider, "q", "complete", records, total)

    monkeypatch.setattr(radar, "fetch_page", fetch)
    assert not (await shared.check(service, sid))["stats"]["incomplete"]
    assert radar.read_coverage(db)[sid] == "quiet"
    clock[0] += timedelta(days=1)
    mode = "bad"
    await shared.check(service, sid)
    with closing(SubscriptionsDB(db.db_path_str)) as restored:
        reopened = shared.LocalWatchlistsService(
            db_factory=lambda: restored, radar_policy=Mock()
        )
        receipt = await shared.check(reopened, sid)
        assert receipt["stats"]["incomplete"]
        assert "inconsistent_page" in radar.run_detail(receipt["stats"])
        assert receipt["stats"]["radar"]["openalex"]["through"] == "2026-12-10"
        assert radar.read_coverage(restored)[sid] == "incomplete"

        def day():
            return restored.conn.execute(
                "SELECT complete FROM radar_days ORDER BY day DESC LIMIT 1"
            ).fetchone()[0]

        assert day() == 0
        mode = "good"
        for _ in range(2):
            if not (await shared.check(reopened, sid))["stats"]["incomplete"]:
                break
        assert day() == 1 and radar.read_coverage(restored)[sid] == "complete"
        assert len(restored.get_reader_items_page(watchlist_id=wid).items) == 3


async def test_recheck_membership_after_policy_gate(setup, monkeypatch):
    db, service, sid, wid, _ = setup

    async def fetch(profile, provider, window):
        return ProviderPage(provider, "q", "complete", (shared.PAPER,), 1)

    monkeypatch.setattr(radar, "fetch_page", fetch)
    await shared.check(service, sid)
    chat = Mock(return_value="{}")
    q = queue(db, chat)
    q.enable(sid, "local", "m", tokens=5000, usd=1)

    def detach(**_):
        WatchlistBundleService(db).remove_source(wid, sid)

    q.policy.require_allowed.side_effect = detach
    await q.step()
    chat.assert_not_called()
    assert db.conn.execute("SELECT sum(tokens) FROM radar_usage").fetchone()[0] == 0
