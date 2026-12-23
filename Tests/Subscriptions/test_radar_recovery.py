"""Offline regression cases for the remaining Research Radar audit findings."""

import json
from contextlib import closing
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from Tests.Subscriptions import test_radar_collection as shared
from Tests.Subscriptions.test_radar_final_audit import pages, publish
from Tests.Subscriptions.test_radar_revisions import queue
from Tests.Subscriptions.test_radar_windows import configure
from tldw_chatbook.DB.Subscriptions_DB import SubscriptionsDB
from tldw_chatbook.DB.research_radar import Publication, RadarStore
from tldw_chatbook.Research_Interop import academic_providers as api
from tldw_chatbook.Research_Interop.radar import ProviderPage
from tldw_chatbook.Subscriptions import radar_analysis, radar_history, radar_trends
from tldw_chatbook.Subscriptions import radar_collection as radar
from tldw_chatbook.Subscriptions.watchlist_bundle_service import WatchlistBundleService

setup = shared.setup
pytestmark = pytest.mark.bootstrap_profile


def reopen(db):
    return shared.LocalWatchlistsService(db_factory=lambda: db, radar_policy=Mock())


@pytest.mark.asyncio
@pytest.mark.parametrize("base", ["2601.01234", "hep-th/9901001"])
async def test_arxiv_continuation_rejects_revision_then_recovers(
    setup, monkeypatch, base
):
    db, service, sid, _, clock = setup
    configure(db, sid, providers=("arxiv",))
    ids = [base + "v1"]

    async def fetch(profile, provider, window):
        raw = dict(
            shared.PAPER, id="https://arxiv.org/abs/" + ids[window.page - 1], doi=None
        )
        return ProviderPage(
            provider,
            "q",
            "complete" if window.page == len(ids) else "truncated",
            (raw,),
            len(ids),
        )

    monkeypatch.setattr(radar, "fetch_page", fetch)
    await shared.check(service, sid)
    bound = clock[0].date().isoformat()
    clock[0] += timedelta(days=1)
    ids.append(base + "v2")
    await shared.check(service, sid)
    with closing(SubscriptionsDB(db.db_path_str)) as restored:
        service = reopen(restored)

        async def check():
            return (await shared.check(service, sid))["stats"]["radar"]["arxiv"]

        gap = await check()
        assert gap["state"] == "inconsistent_page" and gap["through"] == bound
        ids[1] = "2601.12345v1"
        assert (await check())["state"] == "truncated"
        assert (await check())["through"] == clock[0].date().isoformat()
        ids[:] = [base + "v2"]
        assert (await check())["state"] == "complete"
        assert {
            r[0]
            for r in restored.conn.execute(
                "SELECT version FROM radar_evidence WHERE record_id=?", (base,)
            )
        } == {"1", "2"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "bad",
    [
        dict(doi="invalid"),
        dict(primary_location={"landing_page_url": "https://user@example.org/a"}),
        dict(id="W1"),
        {},
    ],
)
async def test_dated_preview_matches_saved_validation_and_isolates_siblings(
    setup, monkeypatch, bad
):
    db, service, sid, _, clock = setup
    window = radar.Window(start=clock[0].date(), end=clock[0].date())

    def request(self, method, url, **kwargs):
        if "arxiv" in url:
            body = f"""<feed xmlns="http://www.w3.org/2005/Atom" xmlns:opensearch="http://a9.com/-/spec/opensearch/1.1/" xmlns:arxiv="http://arxiv.org/schemas/atom"><opensearch:totalResults>1</opensearch:totalResults><entry><title>Paper</title><id>https://arxiv.org/abs/2601.01234{version}</id><arxiv:doi>broken</arxiv:doi></entry></feed>"""
        else:
            body = json.dumps({"meta": {"count": 1}, "results": [alex]})
        return SimpleNamespace(status_code=200, text=body)

    monkeypatch.setattr(api.httpx.Client, "request", request)
    alex = {"id": "https://openalex.org/W1", "title": "Paper", **bad}
    # A broken journal DOI is only a hint. A missing version is malformed.
    version = "v1" if bad else ""
    profile = configure(db, sid, providers=("openalex", "arxiv"))
    invalid, valid = ("openalex", "arxiv") if bad else ("arxiv", "openalex")
    before = db.conn.total_changes
    preview = await radar.fetch_page(profile, invalid, window)
    sibling = await radar.fetch_page(profile, valid, window)
    assert db.conn.total_changes == before and window.seen == []
    assert (
        preview.reason == "invalid_record"
        and not preview.items
        and preview.effective_query
    )
    assert sibling.status == "complete" and sibling.count == 1
    run = (await shared.check(service, sid))["stats"]
    assert "retry" in radar.run_detail(run).lower()
    stats = run["radar"]
    assert (
        stats[invalid]["state"] == "invalid_record"
        and stats[invalid]["through"] is None
    )
    assert stats[valid]["state"] == "complete"


def test_malformed_doi_and_legacy_claims_are_not_collapsed(setup):
    db, _, sid, _, _ = setup
    for value in (
        "10.1234/a%ZZ",
        "10.1234/a%00",
        "https://doi.org/10.1234/%20",
        "https://doi.org.evil/10.1234/x",
        "10.1234/%FF",
    ):
        with pytest.raises(ValueError):
            Publication.normalize_doi(value)
    store = RadarStore(db)
    old = Publication(
        provider="openalex", record_id="A", doi="10.1234/x?ref=old", title="Title"
    )
    work = store.observe(sid, old).work_id
    resolver = "https://doi.org/10.1234/x?ref=old"
    assert store.observe(
        sid,
        Publication(provider="openalex", record_id="A", doi=resolver, title="Title"),
    ).conflict
    assert (
        store.observe(
            sid,
            Publication(
                provider="crossref", record_id="B", doi=resolver, title="Title"
            ),
        ).work_id
        != work
    )
    assert store.conflict_counts(sid)[sid] == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("first", ["openalex", "crossref"])
async def test_same_revision_cross_provider_after_restart_one_per_source(
    setup, monkeypatch, first
):
    db, service, sid, wid, clock = setup
    second = "openalex" if first == "crossref" else "crossref"
    profile = configure(db, sid, providers=(first, second))
    lists = WatchlistBundleService(db)
    other = lists.create("Other")["id"]
    lists.add_source(other, sid)
    independent = radar.save_watch(
        db,
        "Independent",
        profile,
        new_list="Separate",
        watchlist_id=None,
        frequency=3600,
    )
    rows = {
        "openalex": dict(shared.PAPER, id="W1", title="A"),
        "crossref": dict(shared.PAPER, id="10.1234/x", title="B"),
    }
    pages(monkeypatch, rows)
    for source in (sid, independent):
        assert (await shared.check(service, source))["stats"]["items_ingested"] == 1
    with db.transaction() as conn:
        conn.execute("UPDATE subscription_items SET status='reviewed' WHERE id=1")
    rows[first].update(abstract="New finding.")
    assert (await shared.check(service, sid))["stats"]["items_ingested"] == 1
    with closing(SubscriptionsDB(db.db_path_str)) as restored:
        service = reopen(restored)
        rows[second].update(abstract=" New   finding. ", title="Cleaned")
        for source, expected in ((sid, 0), (independent, 1), (sid, 0)):
            assert (await shared.check(service, source))["stats"][
                "items_ingested"
            ] == expected
        assert restored.get_item_status(1) == "reviewed"
        assert {
            r["provider"]
            for r in radar_history.history(restored, 3)
            if r["kind"] == "revision"
        } == set(rows)
        for linked in (wid, other):
            assert len(restored.get_reader_items_page(watchlist_id=linked).items) == 2
            report = await publish(restored, linked, "Revised [item 3]", clock[0])
            assert report["status"] == "complete"
            assert (await publish(restored, linked, "Replay", clock[0]))[
                "status"
            ] == "empty"
        rows[first].update(title="Metadata")
        assert (await shared.check(service, sid))["stats"]["items_ingested"] == 0
        rows[second].update(abstract="Another change.")
        assert (await shared.check(service, sid))["stats"]["items_ingested"] == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("malformed", ["not json", '{"unsupported":"text"}'])
async def test_unusable_response_requires_explicit_billed_retry(
    setup, monkeypatch, malformed
):
    db, service, sid, wid, clock = setup
    pages(monkeypatch, {"openalex": shared.PAPER})
    await shared.check(service, sid)
    q = queue(db, clock)
    q.chat = Mock(side_effect=[malformed, '{"method":"absent","findings":"Study"}'])
    q.enable(sid, "local", "m", tokens=5000, usd=1)
    await q.step()
    assert "unusable 1" in q.summary(sid) and "completions 0/hour" in q.summary(sid)
    assert not radar_analysis.ready_cards(db, [1]) and not q.results(1)
    assert (await publish(db, wid, "Paper [item 1]", clock[0]))["status"] == "complete"

    def used():
        return db.conn.execute("SELECT tokens FROM radar_usage").fetchone()[0]

    charged = used()
    await q.step()
    assert q.chat.call_count == 1 and charged > 0
    q.enable(sid, "local", "m", tokens=charged, usd=1)
    q.retry(sid)
    await q.step()
    assert "tokens" in q.summary(sid) and used() == charged
    q.enable(sid, "local", "m", tokens=5000, usd=1)
    q.policy.require_allowed.return_value = False
    await q.step()
    assert used() == charged and q.chat.call_count == 1
    q.policy.require_allowed.return_value = True
    await q.step()
    assert used() == 2 * charged and q.chat.call_count == 2
    assert set(radar_analysis.ready_cards(db, [1])[1].passages) == {"findings"}
    assert "completions 1/hour" in q.summary(sid)


@pytest.mark.asyncio
@pytest.mark.parametrize("abstract", ["memory evidence", ""])
async def test_discovery_receipts_survive_revisions_and_late_alias(
    setup, monkeypatch, abstract
):
    db, service, sid, _, clock = setup
    end = clock[0].date()
    original = dict(
        shared.PAPER, id="W1", doi=None, title="Early agents", abstract=abstract
    )
    rows = {"openalex": original}
    pages(monkeypatch, rows)
    await shared.check(service, sid)

    def report(database):
        return radar_trends.report(
            database, sid, ["early", "agents", "later", "memory"], days=1, end=end
        )

    before = report(db)
    assert before[0].counts == (0, 0, 1) and before[4].counts == (0, 0, 1)
    assert before[3].counts[-1] == int(bool(abstract))
    clock[0] += timedelta(days=1)
    rows["arxiv"] = dict(
        shared.PAPER, id="2601.01234v1", title="Later", abstract="Later"
    )
    await shared.check(service, sid)
    original.update(doi=shared.PAPER["doi"], title="Later", abstract="Later")
    await shared.check(service, sid)
    with closing(SubscriptionsDB(db.db_path_str)) as restored:
        assert report(restored) == before
        with restored.transaction() as conn:
            conn.execute(
                "DELETE FROM radar_evidence WHERE retrieved LIKE ?",
                (end.isoformat() + "%",),
            )
        missing = report(restored)[0]
        assert (
            "discovery evidence unavailable" in missing.text
            and not missing.papers
            and missing.totals[-1] == 1
        )


@pytest.mark.asyncio
async def test_resolvers_converge_without_losing_reader_state(setup, monkeypatch):
    db, service, sid, wid, _ = setup
    configure(db, sid, providers=("openalex", "crossref"))
    crossref = []
    alex = {
        "id": "https://openalex.org/W1",
        "title": "Study",
        "doi": "https://doi.org/10.1234%2FX?ref=feed#section",
    }

    def request(client, method, url, **kwargs):
        payload = (
            {"meta": {"count": 1}, "results": [alex]}
            if "openalex" in url
            else {"message": {"items": crossref, "total-results": len(crossref)}}
        )
        return SimpleNamespace(text=json.dumps(payload))

    monkeypatch.setattr(api, "_request_with_retries", request)
    assert (await shared.check(service, sid))["stats"]["items_ingested"] == 1
    with db.transaction() as conn:
        conn.execute("UPDATE subscription_items SET status='reviewed' WHERE id=1")
    with closing(SubscriptionsDB(db.db_path_str)) as restored:
        service = reopen(restored)
        crossref.append({"DOI": "DOI: 10.1234/X", "title": ["Study"]})
        for raw in ("10.1234/x", "http://dx.doi.org/10.1234/X?feed=2"):
            alex["doi"] = raw
            assert (await shared.check(service, sid))["stats"]["items_ingested"] == 0
        assert restored.get_item_status(1) == "reviewed"
        assert len(restored.get_reader_items_page(watchlist_id=wid).items) == 1
        assert {
            tuple(r)
            for r in restored.conn.execute(
                "SELECT DISTINCT provider,doi,url FROM radar_evidence"
            )
        } == {
            (p, "10.1234/x", "https://doi.org/10.1234/x")
            for p in ("crossref", "openalex")
        }


@pytest.mark.asyncio
async def test_malformed_legacy_job_and_explicit_attempt_limit(setup, monkeypatch):
    db, service, sid, _, clock = setup
    pages(monkeypatch, {"openalex": shared.PAPER})
    await shared.check(service, sid)
    q = queue(db, clock)
    q.enable(sid, "local", "m", tokens=10000, usd=1)
    job = q.claim()
    assert q.finish(job, '{"findings":null}')
    assert not radar_analysis.ready_cards(db, [1])[1].passages
    assert "completions 1/hour" in q.summary(sid)
    with db.transaction() as conn:
        conn.execute("UPDATE radar_jobs SET result='legacy malformed'")
    assert not radar_analysis.ready_cards(db, [1]) and "unusable 1" in q.summary(sid)
    with closing(SubscriptionsDB(db.db_path_str)) as restored:
        q = queue(restored, clock)
        route = q.route()
        q.route = lambda: route
        route.model = "other"
        q.retry(sid)
        assert not q.claim() and "model" in q.summary(sid)
        route.model = "m"
        for attempt in range(1, radar_analysis.MAX_ATTEMPTS):
            q.retry(sid)
            current = q.claim()
            assert current["attempts"] == attempt
            q.retry(sid)
            assert not q.claim() and not q.finish(job, "{}")
            assert q.finish(current, "not json") and not q.claim()
        q.retry(sid)
        assert not q.claim() and "unusable 1" in q.summary(sid)


def test_old_version_sensitive_cursor_cannot_establish_coverage():
    window = radar.Window(
        start="2026-10-10", end="2026-10-11", page=2, expected_total=2, seen=["a" * 64]
    )
    row = dict(shared.PAPER, id="2601.01234v2")
    result = radar._check_window(
        "arxiv", window, ProviderPage("arxiv", "q", "complete", (row,), 2), 1
    )
    assert result.reason == "inconsistent_page"
