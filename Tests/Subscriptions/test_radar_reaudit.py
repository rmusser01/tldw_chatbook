"""Re-audit regressions at real collection, analysis and review boundaries."""

from contextlib import closing
from datetime import timedelta
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from Tests.Subscriptions import test_radar_collection as shared
from Tests.Subscriptions.test_radar_final_audit import pages, publish, OPENALEX, ARXIV
from Tests.Subscriptions.test_radar_recovery import reopen
from Tests.Subscriptions.test_radar_review import paper
from Tests.Subscriptions.test_radar_revisions import queue
from Tests.Subscriptions.test_radar_windows import configure
from tldw_chatbook.DB.Subscriptions_DB import SubscriptionsDB
from tldw_chatbook.DB.research_radar import RadarStore
from tldw_chatbook.Research_Interop import academic_providers as api, radar
from tldw_chatbook.Subscriptions import (
    radar_analysis as analysis,
    radar_briefing as briefing,
    radar_collection as collection,
    radar_pairs as pairs,
    radar_review as review,
    radar_synthesis as synthesis,
)
from tldw_chatbook.Subscriptions.watchlist_bundle_service import WatchlistBundleService

setup = shared.setup
pytestmark = [pytest.mark.bootstrap_profile, pytest.mark.asyncio]


@pytest.mark.parametrize("action", ["single", "batch", "delete", "shared", "unsent"])
async def test_relink_respects_retry_consent(setup, monkeypatch, action):
    db, service, sid, wid, clock = setup
    profile = configure(db, sid, providers=("openalex",))
    pages(monkeypatch, {"openalex": shared.PAPER})
    await shared.check(service, sid)
    chat = Mock(return_value="malformed")
    q = queue(db, clock)
    q.chat = chat
    q.enable(sid, "local", "m", tokens=5000, usd=1)
    if action != "unsent":
        await q.step()
    bundles = WatchlistBundleService(db)
    if action == "shared":
        bundles.add_source(bundles.create("Other")["id"], sid)
    if action == "delete":
        bundles.delete(wid)
        wid = bundles.create("Replacement")["id"]
    elif action == "batch":
        bundles.update_sources(wid, add_ids=[], remove_ids=[sid])
    else:
        bundles.remove_source(wid, sid)
    with closing(SubscriptionsDB(db.db_path_str)) as restored:
        bundles = WatchlistBundleService(restored)
        store = RadarStore(restored)
        q = queue(restored, clock)
        q.chat = chat
        for attempt in range(1, analysis.MAX_ATTEMPTS + 1):
            bundles.add_source(wid, sid)
            store.edit(
                sid, store.get(sid).revision, profile, paused=False, frequency=3600
            )
            q.enable(sid, "local", "m", tokens=5000, usd=1)
            await q.step()
            assert "unusable 1" in q.summary(sid)
            assert chat.call_count == attempt
            charged = restored.conn.execute(
                "SELECT tokens FROM radar_usage"
            ).fetchone()[0]
            if attempt == 1:
                unit = charged
            assert charged == attempt * unit > 0
            q.retry(sid)
            await q.step()
            assert chat.call_count == min(attempt + 1, analysis.MAX_ATTEMPTS)
            bundles.remove_source(wid, sid)


@pytest.mark.parametrize(
    ("context", "quote"),
    [
        ("We found no evidence that Recall improved.", "Recall improved."),
        ("Recall improved only in controls.", "Recall improved"),
        ("Recall improved. Recall improved.", "Recall improved."),
        ("No change.", "Sleep study 1"),
        pytest.param(
            "A" * 4957 + ". Recall improved. Only in controls.",
            "Recall improved.",
            id="truncated",
        ),
    ],
)
async def test_unsafe_findings_cannot_escape_stored_cards(setup, context, quote):
    db, _, sid, wid, clock = setup
    item = paper(db, sid, 1, context=context, finding=quote)
    with db.transaction() as conn:
        conn.execute(
            "UPDATE subscription_items SET created_at=?", (clock[0].isoformat(),)
        )
    p = review.papers_for(db, sid, [item])[0]
    assert p.card.passage("method") and not p.card.passage("findings")
    from tldw_chatbook.UI.Watchlists_Modules.radar_details import _read

    _, raw, read_card, _, _ = _read(queue(db, clock), sid, item)
    assert not raw and read_card == p.card
    assert "withheld" in read_card.render().lower()
    assert "Reported finding" not in synthesis._addition(p, "unknown").content
    report = await publish(db, wid, "Study [item 1]", clock[0])
    assert report["status"] == "complete"
    assert not db.conn.execute(
        "SELECT 1 FROM radar_passages WHERE field='findings'"
    ).fetchone()
    items = [dict(item_id=item, title=p.title, content=p.abstract)]
    briefing.annotate(db, wid, items)
    assert "Findings ·" not in items[0]["card"]
    # A legacy report may still bind a cropped quotation alongside valid fields.
    start = p.abstract.find(quote)
    with db.transaction() as conn:
        conn.execute(
            """INSERT INTO radar_passages
            (briefing_id,item_id,field,job_key,version,section,start_offset,end_offset)
            SELECT briefing_id,item_id,'findings',job_key,version,?,?,?
            FROM radar_passages WHERE field='method'""",
            (
                "abstract" if start >= 0 else "title",
                max(0, start),
                max(0, start) + len(quote),
            ),
        )
    preview = briefing.report_with_warnings(db, report)
    for current in (preview, await briefing.refresh_for_export(db, preview)):
        body = current["body_markdown"]
        assert "· method ·" in body and "Verification unavailable" in body
        assert "· findings ·" not in body


def study(
    idx,
    method="randomized trial",
    sample="40 adults",
    question="Does sleep help?",
    claims=None,
):
    text = f"{method}. {sample}. Recall improved. {question}"
    result = dict(
        method=method, sample=sample, question=question, findings="Recall improved."
    )
    result.update(claims or {})
    card = analysis.PaperCard.parse(json.dumps(result), title="Study", abstract=text)
    return review.Paper(idx, idx, "Study", "https://example.org/b", text, card, ())


@pytest.mark.parametrize(
    "changes",
    [
        dict(method="nonrandomized trial", claims={"method": "randomized trial"}),
        dict(sample="older adults", claims={"sample": "adults"}),
        dict(
            question="High dose: Does sleep help?",
            claims={"question": "Does sleep help?"},
        ),
        dict(
            method="randomized trial. Not a randomized trial",
            claims={"method": "randomized trial"},
        ),
    ],
)
async def test_study_context(changes):
    a = study(1)
    assert pairs.classify(a, study(2, sample="80 adults")) == "replication"
    assert pairs.classify(a, study(2, **changes)) in ("uncertain", "incomparable")


def adapters(monkeypatch, records, arxiv=ARXIV, submitted="2026-12-10T23:00:00Z"):
    def response(client, method, url, **kwargs):
        if url == api.ARXIV_API_ENDPOINT:
            text = f"""<feed xmlns="http://www.w3.org/2005/Atom" xmlns:opensearch="http://a9.com/-/spec/opensearch/1.1/"><opensearch:totalResults>1</opensearch:totalResults><entry><id>{arxiv}</id><title>Paper</title><published>{submitted}</published></entry></feed>"""
        else:
            params = kwargs["params"]
            start = (params["page"] - 1) * params["per-page"]
            rows = [
                {
                    "title": "Paper",
                    "primary_location": {
                        "landing_page_url": "https://example.org/same"
                    },
                    **record,
                }
                for record in records
            ]
            text = json.dumps(
                {
                    "meta": {"count": len(rows)},
                    "results": rows[start : start + params["per-page"]],
                }
            )
        return SimpleNamespace(text=text)

    monkeypatch.setattr(api, "_request_with_retries", response)


async def test_openalex_equivalence_across_pages_and_restart(setup, monkeypatch):
    db, service, sid, _, clock = setup
    configure(db, sid, providers=("openalex",))
    records = [dict(id="W1")]
    adapters(monkeypatch, records)

    async def check():
        return (await shared.check(service, sid))["stats"]["radar"]["openalex"]

    bound = (await check())["through"]
    assert bound
    clock[0] += timedelta(days=1)
    records.append(dict(id=OPENALEX))
    preview = await collection.fetch_page(
        radar.RadarProfile(query="agents", limit=2),
        "openalex",
        collection.Window(start="2026-12-09", end="2026-12-11"),
    )
    assert preview.reason == "inconsistent_page" and not preview.items
    assert (await check())["state"] == "truncated"
    with closing(SubscriptionsDB(db.db_path_str)) as restored:
        service = reopen(restored)
        gap = await check()
        assert gap["state"] == "inconsistent_page" and gap["through"] == bound
        records[1]["id"] = "W2"
        assert (await check())["state"] == "truncated"
        assert (await check())["state"] == "complete"
        records[:] = [dict(id=OPENALEX)]
        assert (await check())["state"] == "complete"
        assert (
            restored.conn.execute("SELECT count(*) FROM radar_works").fetchone()[0] == 2
        )
        assert (
            restored.conn.execute("SELECT count(*) FROM subscription_items").fetchone()[
                0
            ]
            == 2
        )


@pytest.mark.parametrize(
    "provider,key",
    [
        ("arxiv", ARXIV + "?ref=feed"),
        ("arxiv", ARXIV + "#top"),
        ("openalex", "W1bad"),
        ("openalex", OPENALEX + "?v=1"),
    ],
)
async def test_invalid_provider_keys(monkeypatch, provider, key):
    adapters(monkeypatch, [dict(id=key)], arxiv=key)
    w = collection.Window(start="2026-12-04", end="2026-12-10")
    page = await collection.fetch_page(radar.RadarProfile(query="a"), provider, w)
    assert page.reason == "invalid_record"


async def test_dates_fence_preview_runs_reports_and_retry(setup, monkeypatch):
    db, service, sid, wid, clock = setup
    profile = configure(db, sid, providers=("openalex", "arxiv"))
    row = dict(id=OPENALEX, publication_date="2012-12-10")
    adapters(monkeypatch, [row])
    window = collection.Window(start="2026-12-04", end="2026-12-10")
    assert (
        await collection.fetch_page(profile, "openalex", window)
    ).reason == "outside_window"
    stats = (await shared.check(service, sid))["stats"]
    assert stats["radar"]["arxiv"]["through"] == "2026-12-10"
    assert stats["radar"]["openalex"]["through"] is None
    detail = collection.run_detail(stats)
    assert "outside_window" in detail and "Retry" in detail
    report = await publish(db, wid, "Paper [item 1]", clock[0])
    assert (
        "Coverage incomplete" in report["body_markdown"]
        and "Runs" in report["body_markdown"]
    )
    row.update(publication_date="2026-12-04")
    with closing(SubscriptionsDB(db.db_path_str)) as restored:
        result = await shared.check(reopen(restored), sid)
        assert result["stats"]["radar"]["openalex"]["through"] == "2026-12-10"


@pytest.mark.parametrize(
    "provider,value,expected,days",
    [
        ("arxiv", "2026-12-03T23:30:00-01:00", "complete", ["2026-12-04"]),
        ("arxiv", "2026-12-10T23:30:00-01:00", "outside_window", []),
        ("openalex", "2026-12-10", "complete", ["2026-12-10"]),
        ("openalex", "2026-12-03", "outside_window", []),
        ("openalex", "2025", "outside_window", []),
        ("openalex", "2026", "complete", []),
        ("openalex", "2026-11", "outside_window", []),
        ("openalex", "2026-12", "complete", []),
        ("openalex", "2026-02-31", "invalid_record", []),
        ("openalex", None, "complete", []),
        ("crossref", "2026-12-11T00:30:00+01:00", "complete", ["2026-12-10"]),
        ("crossref", "2026-12-04T00:30:00+01:00", "outside_window", []),
        ("crossref", None, "complete", []),
        ("crossref", "bad", "invalid_record", []),
    ],
)
async def test_frozen_date_basis(provider, value, expected, days):
    row = dict(
        shared.PAPER,
        published_date="1999-01-01" if provider == "crossref" else value,
        updated=value,
    )
    page = radar.ProviderPage(provider, "q", "complete", (row,), 1)
    w = collection.Window(start="2026-12-04", end="2026-12-10")
    result = collection._check_window(provider, w, page, 1)
    assert (result.reason or result.status) == expected
    assert [d.isoformat() for d in collection._provider_dates(result)] == days


async def test_legacy_short_key_and_conflicting_aliases(setup, monkeypatch):
    db, service, sid, _, _ = setup
    configure(db, sid, providers=("openalex",))
    adapters(monkeypatch, [dict(id=OPENALEX)])
    with db.transaction() as conn:
        conn.execute("INSERT INTO radar_works(id) VALUES(41)")
        conn.execute("INSERT INTO radar_aliases VALUES('openalex','W1',41)")
    await shared.check(service, sid)
    assert db.conn.execute("SELECT count(*) FROM radar_works").fetchone()[0] == 1
    with db.transaction() as conn:
        conn.execute("UPDATE subscription_items SET status='reviewed'")
        conn.execute("INSERT INTO radar_works(id) VALUES(42)")
        conn.execute("INSERT INTO radar_aliases VALUES('openalex',?,42)", (OPENALEX,))
    await shared.check(service, sid)
    assert RadarStore(db).conflict_counts(sid) == {sid: 1}
    assert db.conn.execute("SELECT count(*) FROM radar_works").fetchone()[0] == 2
    assert [r[0] for r in db.conn.execute("SELECT status FROM subscription_items")] == [
        "reviewed"
    ]


async def test_direct_observations_use_the_same_work_key(setup):
    db, _, sid, _, _ = setup
    store = RadarStore(db)

    def observe(identifier, doi=None):
        return store.observe(
            sid,
            radar.Publication(
                provider="openalex", record_id=identifier, title="Study", doi=doi
            ),
        )

    work = observe("W4")
    assert observe("https://openalex.org/W4", "10.1234/first") == work
    assert observe("W4", "10.1234/other").conflict
    assert store.conflict_counts(sid) == {sid: 1}


async def test_older_confirmation_cannot_escape_into_reports_or_note_additions(
    setup, monkeypatch
):

    db, _, sid, wid, clock = setup
    a = paper(db, sid, 1, sample="young adults")
    b = paper(db, sid, 2, sample="older adults")
    with db.transaction() as conn:
        conn.execute(
            "UPDATE subscription_items SET created_at=?", (clock[0].isoformat(),)
        )
        conn.execute(
            """UPDATE radar_jobs SET result=json_set(result,'$.sample','adults')"""
        )
    with monkeypatch.context() as old:
        old.setattr(pairs, "_intact_context", lambda paper: True)
        old.setattr(pairs, "CLASSIFIER_VERSION", "sentence-3")
        pairs.judge(db, pairs.inspect_pair(db, sid, a, b), "confirmed")
        report = await publish(db, wid, "Evidence [item 1]", clock[0])
        assert "confirmed replication" in report["body_markdown"]
    assert (
        "confirmed replication"
        not in briefing.report_with_warnings(db, report)["body_markdown"]
    )
    result = SimpleNamespace(papers=review.papers_for(db, sid, (a, b)))
    session = SimpleNamespace(
        db=db,
        source=sid,
        check=Mock(),
        validate=AsyncMock(return_value={a: "?", b: "?"}),
    )
    changes = await synthesis._changes(session, result, SimpleNamespace(content=""))
    assert len(changes) == 2 and all(
        "Human-confirmed" not in c.content for c in changes
    )
    current = pairs.inspect_pair(db, sid, a, b)
    assert (
        current.kind == "uncertain"
        and "young adults" in current.text
        and "older adults" in current.text
    )


async def test_intact_qualified_finding_keeps_coordinates_through_export(setup):
    db, _, sid, wid, clock = setup
    sentence = "Recall increased by 0.1, below our threshold."
    item = paper(db, sid, 1, finding=sentence)
    with db.transaction() as conn:
        conn.execute(
            "UPDATE subscription_items SET created_at=?", (clock[0].isoformat(),)
        )
    p = review.papers_for(db, sid, [item])[0]
    span = p.card.passage("findings")
    assert span.section == "abstract" and p.abstract[span.start : span.end] == sentence
    assert sentence in synthesis._addition(p, "unknown").content
    report = await publish(db, wid, "Study [item 1]", clock[0])
    preview = briefing.report_with_warnings(db, report)
    exported = await briefing.refresh_for_export(db, preview)
    assert f"abstract [{span.start},{span.end})" in exported["body_markdown"]
    assert sentence in exported["body_markdown"]


async def test_arxiv_decorated_revision_keeps_bound_and_original_link(
    setup, monkeypatch
):
    db, service, sid, _, clock = setup
    configure(db, sid, providers=("arxiv",))

    async def fetch(identifier):
        adapters(monkeypatch, [], arxiv=identifier)
        return (await shared.check(service, sid))["stats"]["radar"]["arxiv"]

    bound = (await fetch(ARXIV))["through"]
    with db.transaction() as conn:
        conn.execute("UPDATE subscription_items SET status='reviewed'")
    clock[0] += timedelta(days=1)
    new = ARXIV[:-1] + "2"
    gap = await fetch(new + "?ref=feed")
    assert gap["through"] == bound and gap["state"] == "invalid_record"
    assert (await fetch(new))["through"] == "2026-12-11"
    assert {
        tuple(row) for row in db.conn.execute("SELECT version,url FROM radar_evidence")
    } == {("1", ARXIV), ("2", new)}
    assert (
        db.conn.execute(
            "SELECT status FROM subscription_items WHERE url=?", (ARXIV,)
        ).fetchone()[0]
        == "reviewed"
    )


@pytest.mark.parametrize(
    "deposit,expected",
    [
        ({"date-parts": [[2018, 1, 1]]}, "outside_window"),
        ({"date-parts": [[2026, 12]]}, "complete"),
        ({"date-parts": [[2026, 13]]}, "invalid_record"),
        ({"timestamp": 0}, "outside_window"),
        ({"date-time": "2026-12-04T00:00:00Z"}, "complete"),
    ],
)
async def test_crossref_deposit_fallbacks(monkeypatch, deposit, expected):
    def request(*args, **kwargs):
        row = {
            "DOI": "10.1234/old",
            "title": ["Paper"],
            "issued": {"date-parts": [[2018, 1, 1]]},
            "deposited": deposit,
        }
        return SimpleNamespace(
            text=json.dumps({"message": {"total-results": 1, "items": [row]}})
        )

    monkeypatch.setattr(api, "_request_with_retries", request)
    result = await collection.fetch_page(
        radar.RadarProfile(query="memory"),
        "crossref",
        collection.Window(start="2026-12-04", end="2026-12-10"),
    )
    assert (result.reason or result.status) == expected
