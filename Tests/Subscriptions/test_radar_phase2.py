"""Regression coverage for stable identity, publication notices and opt-in analysis."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tldw_chatbook.DB.Subscriptions_DB import SubscriptionsDB
from tldw_chatbook.DB.research_radar import RadarStore
from tldw_chatbook.Research_Interop import academic_providers as api, radar
from tldw_chatbook.Subscriptions import radar_collection as collection
from Tests.Subscriptions.test_radar_collection import check, PAPER

from Tests.Subscriptions import test_radar_collection as shared

setup = shared.setup

pytestmark = [pytest.mark.bootstrap_profile, pytest.mark.asyncio]


async def test_namesakes_filters_and_affiliation_change(monkeypatch, setup):
    db, service, sid, wid, clock = setup
    sent = []

    def request(client, method, url, **kw):
        sent.append((url, kw))
        if url.endswith("/authors"):
            data = {
                "results": [
                    {
                        "id": "https://openalex.org/A" + str(i),
                        "display_name": "J Smith",
                        "last_known_institutions": [{"display_name": org}],
                    }
                    for i, org in enumerate(("East", "West"), 1)
                ]
            }
        elif url.endswith("/sources"):
            data = {
                "results": [
                    {"id": f"S{i}", "display_name": "Science", "issn_l": f"1000-000{i}"}
                    for i in (1, 2)
                ]
            }
        else:
            data = {
                "meta": {"count": 2},
                "results": [
                    {
                        "id": f"https://openalex.org/W{i}",
                        "type": "article",
                        "primary_location": {"source": {"id": "S1"}},
                        "authorships": [
                            {"author": {"id": f"A{i}"}, "institutions": [{"id": "I2"}]}
                        ],
                    }
                    for i in (1, 2)
                ],
            }
        return SimpleNamespace(text=json.dumps(data))

    monkeypatch.setattr(api, "_request_with_retries", request)
    assert hasattr(radar, "lookup_entities")
    authors = await radar.lookup_entities("author", "J Smith")
    assert "West" in authors["A2"] and "East" in authors["A1"]
    journals = await radar.lookup_entities("journal", "Science")
    assert "1000-0002" in journals["S2"]
    for key in ("author", "journal", "institution"):
        with pytest.raises(ValueError):
            radar.RadarProfile(query="agents", **{key: "J Smith"})
    profile = radar.RadarProfile(
        query="agents",
        providers=("openalex",),
        author="A1",
        journal="S1",
        publication_type="article",
    )
    RadarStore(db).edit(sid, 1, profile, frequency=3600, paused=False)
    await check(service, sid)
    assert len(db.get_reader_items_page(watchlist_id=wid).items) == 1
    assert RadarStore(db).get(sid).profile.author == "A1"
    assert "author.id:A1" in sent[-1][1]["params"]["filter"]
    assert "primary_location.source.id:S1" in sent[-1][1]["params"]["filter"]
    assert not collection.matches(
        profile.model_copy(update={"institution": "I1"}),
        {
            "author_ids": ["A1"],
            "institution_ids": ["I2"],
            "journal": "S1",
            "publication_type": "article",
        },
    )


async def test_provider_matrix_and_crossref_bounds(monkeypatch):
    assert hasattr(radar, "CAPABILITIES")
    assert set(radar.CAPABILITIES) == set(
        "arxiv openalex semantic_scholar crossref pubmed biorxiv medrxiv zenodo figshare osf".split()
    )
    for name, reason in radar.CAPABILITIES.items():
        if name not in ("arxiv", "openalex", "crossref"):
            assert reason
            with pytest.raises(ValueError):
                radar.RadarProfile(query="topic", providers=(name,))
    calls = []

    def request(client, method, url, **kw):
        calls.append((url, kw))
        return SimpleNamespace(text='{"message":{"items":[]}}')

    monkeypatch.setattr(api, "_request_with_retries", request)
    profile = radar.RadarProfile(query="topic", providers=("crossref",), limit=4)
    window = collection.Window(start="2026-10-03", end="2026-10-04", page=2)
    result = await collection.fetch_page(profile, "crossref", window)
    assert result.status == "failed"
    params = calls[0][1]["params"]
    assert params == {
        "query": "topic",
        "rows": 4,
        "offset": 4,
        "filter": "from-update-date:2026-10-03,until-update-date:2026-10-04",
    }
    assert not calls[0][1].get("headers")
    blocked = profile.model_copy(update={"author": "A1"})
    assert (
        await collection.fetch_page(blocked, "crossref", window)
    ).status == "unsupported"
    assert len(calls) == 1


async def test_explicit_history_replay_and_preservation(setup, monkeypatch):
    db, service, sid, wid, clock = setup
    assert db.conn.execute("SELECT version FROM schema_version").fetchone()[0] == 10
    profile = radar.RadarProfile(query="agents", providers=("crossref",))
    RadarStore(db).edit(sid, 1, profile, frequency=3600, paused=False)
    papers = [
        {
            "DOI": "10.1234/a",
            "title": ["Agents"],
            "issued": {"date-parts": [[2025, 1, 1]]},
            "relation": {"is-preprint-of": [{"id-type": "doi", "id": "10.1234/b"}]},
        },
        {"DOI": "10.1234/b", "title": ["Agents"]},
        {"DOI": "10.1234/other", "title": ["Agents"]},
    ]

    def request(*args, **kw):
        return SimpleNamespace(
            text=json.dumps(
                {"message": {"total-results": len(papers), "items": papers}}
            )
        )

    monkeypatch.setattr(api, "_request_with_retries", request)
    assert (await check(service, sid))["stats"]["items_ingested"] == 3
    db.conn.execute("UPDATE subscription_items SET status='reviewed'")
    db.conn.commit()
    papers[0]["title"] = ["Tidied title"]
    for n, kind in enumerate(("correction", "retraction"), 1):
        papers.append(
            {
                "DOI": f"10.1234/u{n}",
                "title": ["Update"],
                "update-to": [
                    {
                        "type": kind,
                        "DOI": "10.1234/b",
                        "updated": {"date-parts": [[2026, 2, n]]},
                    }
                ],
            }
        )
    assert (await check(service, sid))["stats"]["items_ingested"] == 2
    assert (await check(service, sid))["stats"]["items_ingested"] == 0
    assert (
        db.conn.execute(
            "SELECT count(*) FROM subscription_items WHERE status='reviewed'"
        ).fetchone()[0]
        == 3
    )
    from tldw_chatbook.Subscriptions.radar_history import history

    rows = history(db, 1)
    assert "retraction" in str(rows) and "2026-02-02" in str(rows)
    assert "10.1234/other" not in str(rows) and "https://doi.org/10.1234/a" in str(rows)
    assert len([row for row in rows if row["kind"] == "correction"]) == 1
    assert not any(r["kind"] == "retraction" for r in history(db, 3))


async def test_optional_analysis_lease_limits_and_replay(setup, monkeypatch):
    db, service, sid, wid, clock = setup
    assert db.conn.execute("SELECT version FROM schema_version").fetchone()[0] == 10
    from tldw_chatbook.Subscriptions.radar_analysis import AnalysisQueue

    async def fetch(profile, provider, window):
        return radar.ProviderPage(provider, "agents", "complete", (PAPER,), 1)

    monkeypatch.setattr(collection, "fetch_page", fetch)
    route = SimpleNamespace(endpoint="openai", model="m", ready=True)
    chat = Mock(return_value=json.dumps({"inference": "a summary"}))
    price = SimpleNamespace(input_per_mtok=1, output_per_mtok=2)
    options = dict(
        policy=Mock(),
        route=lambda: route,
        chat=chat,
        pricing=lambda *_: price,
        now=lambda: clock[0].timestamp(),
    )
    q = AnalysisQueue(db, **options)
    assert (await check(service, sid))["status"] == "completed"
    await q.step()
    chat.assert_not_called()
    q.enable(sid, "openai", "m", tokens=1, usd=1)
    await q.step()
    assert "token" in q.summary(sid)
    q.enable(sid, "openai", "m", tokens=20000, usd=0.000001)
    await q.step()
    assert "cost" in q.summary(sid)
    price = None
    await q.step()
    assert "pricing" in q.summary(sid)
    chat.assert_not_called()
    price = SimpleNamespace(input_per_mtok=1, output_per_mtok=2)
    q.enable(sid, "openai", "m", tokens=20000, usd=1)
    route.model = "changed"
    await q.step()
    chat.assert_not_called()
    route.model = "m"
    await asyncio.gather(q.step(), q.step())
    assert chat.call_count == 1
    assert "a summary" in q.results(1)
    from contextlib import closing

    with closing(SubscriptionsDB(db.db_path_str)) as reopened:
        other = AnalysisQueue(reopened, **options)
        await other.step()
        assert chat.call_count == 1
        route.model = "m2"
        other.enable(sid, "openai", "m2", tokens=50000, usd=1)
        chat.side_effect = RuntimeError("outage")
        from datetime import timedelta

        for _ in range(5):
            await other.step()
            clock[0] += timedelta(minutes=20)
        assert chat.call_count == 4
        assert "failed 1" in other.summary(sid)
        assert (await check(service, sid))["status"] == "completed"
        other.retry(sid)
        first = other.claim()
        assert first and not q.claim()
        clock[0] += timedelta(minutes=20)
        second = q.claim()
        assert second and not other.finish(first, "late result")
        q.disable(sid)
        assert not q.finish(second, "cancelled result")
        assert json.loads(q.results(1)) == {"inference": "a summary"}


async def test_revision_and_retraction_retained_with_derived_evidence(
    setup, monkeypatch
):
    from tldw_chatbook.Subscriptions.radar_analysis import AnalysisQueue
    from tldw_chatbook.Subscriptions.radar_history import history
    from tldw_chatbook.UI.Watchlists_Modules.radar_details import HistoryDialog
    from textual.app import App
    from textual.widgets import Static

    db, service, sid, wid, clock = setup
    version = 1
    withdrawn = False

    async def fetch(profile, provider, window):
        paper = dict(
            PAPER,
            id=f"https://arxiv.org/abs/2410.001v{version}"
            if provider == "arxiv"
            else "W3",
            retracted=withdrawn,
            updated="2026-09-01",
        )
        return radar.ProviderPage(provider, "agents", "complete", (paper,), 1)

    monkeypatch.setattr(collection, "fetch_page", fetch)
    await check(service, sid)
    route = SimpleNamespace(ready=True, endpoint="local", model="local")
    q = AnalysisQueue(
        db,
        policy=Mock(),
        route=lambda: route,
        chat=Mock(return_value=json.dumps({"inference": "Earlier evidence"})),
        pricing=lambda *_: SimpleNamespace(input_per_mtok=0, output_per_mtok=0),
    )
    q.enable(sid, "local", "local", tokens=5000, usd=1)
    await q.step()
    version = 2
    assert (await check(service, sid))["stats"]["items_ingested"] == 1
    withdrawn = True
    assert (await check(service, sid))["stats"]["items_ingested"] == 1
    assert (await check(service, sid))["stats"]["items_ingested"] == 0
    rows = history(db, 1)
    assert {r["version"] for r in rows} == {"1", "2", ""}
    assert json.loads(q.results(1)) == {"inference": "Earlier evidence"}
    app = App()
    async with app.run_test() as pilot:
        await app.push_screen(HistoryDialog(rows, q.results(1)))
        await pilot.pause()
        assert app.screen.query("#radar-warning")
        assert any(
            "Earlier evidence" in str(widget.content)
            for widget in app.screen.query(Static)
        )
        assert app.screen.query("#radar-open-original")


async def test_unavailable_adapter_cannot_contaminate_others(setup, monkeypatch):
    db, service, sid, wid, clock = setup
    profile = radar.RadarProfile(
        query="agents", providers=("arxiv", "openalex", "crossref")
    )
    RadarStore(db).edit(sid, 1, profile, frequency=3600, paused=False)
    sent = []

    def response(client, method, url, **kwargs):
        sent.append((url, kwargs))
        if "crossref" in url:
            raise api.AcademicProviderError("http 429 from private")
        if "openalex" in url:
            return SimpleNamespace(text='{"meta":{"count":0},"results":[]}')
        return SimpleNamespace(
            text='<feed xmlns="http://www.w3.org/2005/Atom" xmlns:opensearch="http://a9.com/-/spec/opensearch/1.1/"><opensearch:totalResults>0</opensearch:totalResults></feed>'
        )

    monkeypatch.setenv("SEMANTIC_SCHOLAR_API_KEY", "private-key")
    monkeypatch.setattr(api, "_request_with_retries", response)
    result = await check(service, sid)
    assert result["stats"]["incomplete"]
    assert [result["stats"]["radar"][p]["state"] for p in profile.providers] == [
        "complete",
        "complete",
        "rate_limited",
    ]
    assert len(sent) == 3 and "private" not in str(sent) + str(result)
    assert all(args["max_retries"] == 0 for _, args in sent)


async def test_identity_affiliation_must_belong_to_the_selected_author():
    profile = radar.RadarProfile(
        query="agents", providers=("openalex",), author="A1", institution="I2"
    )
    work = {
        "authorships": [
            {"author": {"id": "A1"}, "institutions": [{"id": "I1"}]},
            {"author": {"id": "A2"}, "institutions": [{"id": "I2"}]},
        ]
    }
    assert not collection.matches(profile, api._openalex_metadata(work))
    work["authorships"][0]["institutions"].append({"id": "I2"})
    assert collection.matches(profile, api._openalex_metadata(work))


async def test_analysis_daily_reservations_survive_restart_and_shared_lists(
    setup, monkeypatch
):
    from datetime import timedelta
    from tldw_chatbook.Subscriptions.radar_analysis import AnalysisQueue
    from tldw_chatbook.Subscriptions.watchlist_bundle_service import (
        WatchlistBundleService,
    )

    db, service, sid, wid, clock = setup
    lists = WatchlistBundleService(db)
    lists.add_source(lists.create("Second")["id"], sid)

    async def fetch(profile, provider, window):
        return radar.ProviderPage(
            provider, "agents", "complete", (dict(PAPER, doi=f"10.1234/{provider}"),), 1
        )

    monkeypatch.setattr(collection, "fetch_page", fetch)
    await check(service, sid)
    chat = Mock(return_value=json.dumps({"inference": "analysis"}))
    route = SimpleNamespace(ready=True, endpoint="test", model="m")
    q = AnalysisQueue(
        db,
        policy=Mock(),
        route=lambda: route,
        chat=chat,
        now=lambda: clock[0].timestamp(),
        pricing=lambda *_: SimpleNamespace(input_per_mtok=1, output_per_mtok=1),
    )
    q.enable(sid, "test", "m", tokens=1200, usd=10)
    assert "pending 2" in q.summary(sid)
    await q.step()
    assert "1/hour" in q.summary(sid)
    await q.step()
    assert "tokens" in q.summary(sid) and chat.call_count == 1
    clock[0] += timedelta(days=1)
    await q.step()
    assert chat.call_count == 2 and "pending 0" in q.summary(sid)
