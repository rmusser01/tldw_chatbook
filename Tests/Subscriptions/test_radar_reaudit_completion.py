"""Regression cases for evidence, briefing selection, and dated collection."""

from contextlib import closing
from datetime import timedelta
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from Tests.Subscriptions import test_radar_collection as shared
from Tests.Subscriptions.test_radar_final_audit import OPENALEX, pages, publish
from Tests.Subscriptions.test_radar_reaudit import adapters
from Tests.Subscriptions.test_radar_recovery import reopen
from Tests.Subscriptions.test_radar_revisions import queue
from Tests.Subscriptions.test_radar_windows import configure
from tldw_chatbook.DB.Subscriptions_DB import SubscriptionsDB
from tldw_chatbook.DB.research_radar import RadarStore
from tldw_chatbook.Research_Interop import radar
from tldw_chatbook.Subscriptions import (
    briefing_service,
    radar_analysis as analysis,
    radar_briefing as briefing,
    radar_collection as collection,
    radar_history as history,
)
from tldw_chatbook.Subscriptions.watchlist_bundle_service import WatchlistBundleService

setup = shared.setup
pytestmark = [pytest.mark.bootstrap_profile, pytest.mark.asyncio]


@pytest.mark.parametrize("restored", ["Original evidence.", "Different conclusion."])
async def test_missing_text_is_a_gap_until_restored(setup, monkeypatch, restored):
    db, service, sid, wid, clock = setup
    configure(db, sid, providers=("openalex",))
    row = dict(shared.PAPER, id=OPENALEX, abstract="Original evidence.")
    pages(monkeypatch, {"openalex": row})
    await shared.check(service, sid)
    q = queue(db, clock)
    q.enable(sid, "local", "m", tokens=5000, usd=1)
    q.chat = Mock(return_value='{"findings":"Original evidence."}')
    await q.step()
    report = await publish(db, wid, "Study [item 1]", clock[0])
    assert analysis.ready_cards(db, [1])
    row.pop("abstract")
    for value in (None, "  "):
        if value:
            row["abstract"] = value
        assert (await shared.check(service, sid))["stats"]["items_ingested"] == 0
    assert not analysis.ready_cards(db, [1])
    assert (
        "Verification unavailable"
        in briefing.report_with_warnings(db, report)["body_markdown"]
    )
    assert "abstract unavailable" in str(history.history(db, 1)).lower()
    assert "Original evidence." in str(history.history(db, 1))
    assert (
        db.conn.execute("SELECT content FROM subscription_items WHERE id=1").fetchone()[
            0
        ]
        == "Original evidence."
    )
    q.enable(sid, "local", "m", tokens=5000, usd=1, approve_changes=True)
    assert q.claim() is None
    items = [dict(item_id=1, title=row["title"], content="Original evidence.")]
    briefing.annotate(db, wid, items)
    assert (
        "Original evidence."
        not in briefing_service.build_briefing_prompt(items, set(), 0)[1]
    )
    with closing(SubscriptionsDB(db.db_path_str)) as live:
        row["abstract"] = restored
        same = restored == "Original evidence."
        for expected in (int(not same), 0):
            assert (await shared.check(reopen(live), sid))["stats"][
                "items_ingested"
            ] == expected
        assert bool(analysis.ready_cards(live, [1])) == same
        assert queue(live, clock).claim() is None
        assert q.chat.call_count == 1
        row.update(abstract=None, retracted=True)
        await shared.check(reopen(live), sid)
        assert "retraction" in str(history.notices_for(live, [1]))


async def test_title_only_initial_and_second_supplier(setup, monkeypatch):
    db, service, sid, _, clock = setup
    configure(db, sid, providers=("openalex", "crossref"))
    rows = {"openalex": dict(shared.PAPER, id=OPENALEX, abstract=None)}
    pages(monkeypatch, rows)
    await shared.check(service, sid)
    rows["openalex"]["abstract"] = "First observed."
    assert (await shared.check(service, sid))["stats"]["items_ingested"] == 0
    rows["crossref"] = dict(
        shared.PAPER, id=shared.PAPER["doi"], abstract="Other input."
    )
    await shared.check(service, sid)
    rows["crossref"]["abstract"] = None
    assert (await shared.check(service, sid))["stats"]["items_ingested"] == 0
    assert not history.notices_for(db, [1])
    q = queue(db, clock)
    q.enable(sid, "local", "m", tokens=5000, usd=1)
    rows["openalex"]["abstract"] = None
    await shared.check(service, sid)
    assert not q.claim()
    rows["openalex"]["abstract"] = "First observed."
    await shared.check(service, sid)
    assert q.claim()["content"] == "First observed."


async def test_revisions_group_by_work_and_text_with_queued_priority(
    setup, monkeypatch
):
    db, service, sid, wid, clock = setup
    profile = configure(db, sid, providers=("openalex",))
    alt = collection.save_watch(
        db, "Other watch", profile, watchlist_id=wid, frequency=3600
    )
    lists = WatchlistBundleService(db)
    other = lists.create("Independent")["id"]
    for source in (sid, alt):
        lists.add_source(other, source)
    db.set_watchlist_briefing_settings(wid, selection_mode="auto_featured")
    row = dict(shared.PAPER, id=OPENALEX)
    pages(monkeypatch, {"openalex": row})

    async def collect(sources, abstract):
        clock[0] += timedelta(minutes=1)
        for source in sources:
            row.update(
                title=f"Title {source}",
                url=f"https://example.org/{source}",
                abstract=abstract,
            )
            await shared.check(service, source)

    await collect((sid, alt), "Original.")
    for target in (wid, other):
        await publish(db, target, "Discovery [item 1]", clock[0])
    await collect((alt, sid), "New evidence.")
    ids = [
        r[0]
        for r in db.conn.execute(
            "SELECT change_item FROM radar_evidence WHERE change_item IS NOT NULL ORDER BY change_item"
        )
    ]
    assert len(ids) == 2
    db.set_item_briefing_queued(ids[-1], True)
    before = db.latest_completed_watermark(wid)

    async def generate(target, chat):
        return await briefing_service.generate_briefing(
            db, target, chat=chat, provider="local_llm", model="m", now=clock[0]
        )

    failed = await generate(wid, Mock(side_effect=RuntimeError("offline")))
    assert failed["status"] == "failed" and db.latest_completed_watermark(wid) == before
    chat = Mock(return_value=f"Revision [item {ids[0]}]")
    report = await generate(wid, chat)
    prompt = chat.call_args.kwargs["messages_payload"][-1]["content"]
    assert prompt.count("Kind: academic publication update") == 1
    assert prompt.count("New evidence.") == 1 and "Queued by you" in prompt
    assert f"### [item {ids[-1]}]" in prompt
    for item, source in zip(ids, (alt, sid), strict=True):
        assert (
            f"[item {item}]" in prompt and f"[item {item}]" in report["body_markdown"]
        )
        assert f"https://example.org/{source}" in report["body_markdown"]
        assert f"https://example.org/{source}" in prompt
    assert db.latest_completed_watermark(other) == before
    assert (await generate(other, chat))["status"] == "complete"
    assert {
        r[0]
        for r in db.conn.execute(
            "SELECT item_id FROM briefing_items WHERE briefing_id=?", (report["id"],)
        )
    } == set(ids)
    await collect((sid, alt), "New evidence.")
    assert (await generate(wid, chat))["status"] == "empty"
    await collect((alt,), "A distinct change.")
    await collect((sid,), "Another change.")
    await generate(wid, chat)
    assert (
        chat.call_args.kwargs["messages_payload"][-1]["content"].count(
            "Kind: academic publication update"
        )
        == 2
    )


async def test_original_jobs_resolve_together_across_restart(setup, monkeypatch):
    db, service, sid, wid, clock = setup
    configure(db, sid, providers=("openalex",))
    lists = WatchlistBundleService(db)
    other = lists.create("Second list")["id"]
    lists.add_source(other, sid)
    pages(
        monkeypatch,
        {
            "openalex": dict(
                shared.PAPER, id=OPENALEX, abstract="First sentence. Second sentence."
            )
        },
    )
    await shared.check(service, sid)
    q = queue(db, clock)
    reports = []
    sentences = ["First sentence.", "Second sentence."]
    for target, model, sentence in zip(
        (wid, other), ("m", "m2"), sentences, strict=True
    ):
        clock[0] += timedelta(minutes=1)
        q.route = lambda model=model: SimpleNamespace(
            ready=True, endpoint="local", model=model
        )
        q.enable(sid, "local", model, tokens=5000, usd=1)
        assert q.finish(q.claim(), json.dumps({"findings": sentence}))
        reports.append(await publish(db, target, "Evidence [item 1]", clock[0]))
    with closing(SubscriptionsDB(db.db_path_str)) as live:
        rows = [live.get_briefing(r["id"]) for r in reports]
        previews = briefing.reports_with_warnings(live, rows)
        for n, view in enumerate(previews):
            assert (
                sentences[n] in view["body_markdown"]
                and sentences[1 - n] not in view["body_markdown"]
            )
            assert (
                sentences[n]
                in (await briefing.refresh_for_export(live, view))["body_markdown"]
            )
        with live.transaction() as conn:
            conn.execute("UPDATE radar_observations SET version='2'")
        assert all(
            "Verification unavailable" in view["body_markdown"]
            for view in briefing.reports_with_warnings(live, rows)
        )
        with live.transaction() as conn:
            conn.execute("UPDATE radar_observations SET version=''")
        WatchlistBundleService(live).remove_source(wid, sid)
        assert (
            "Verification unavailable"
            in (await briefing.refresh_for_export(live, previews[0]))["body_markdown"]
        )
        with live.transaction() as conn:
            conn.execute("UPDATE radar_jobs SET result='malformed' WHERE model='m2'")
        assert (
            "Verification unavailable"
            in briefing.report_with_warnings(live, rows[1])["body_markdown"]
        )


async def test_partial_coverage_is_consistent(setup, monkeypatch):
    db, service, sid, wid, clock = setup
    pages(monkeypatch, {"openalex": shared.PAPER})
    await shared.check(service, sid)

    def verify(complete, detail):
        empty = briefing.empty_coverage(db, wid, "curated")
        states = collection.read_coverage(db)
        items = [dict(item_id=1, title="Agent memory", content="Study")]
        briefing.annotate(db, wid, items)
        assert (states[sid] == "complete") == complete
        assert ("Radar coverage complete" in empty) == complete
        assert bool(items[0].get("coverage_warning")) != complete
        assert detail in empty and "run " in empty and "agents" not in empty
        if not complete:
            body = briefing.finalize(
                "Text", items, briefing_service._CITATION_ID_PATTERN
            )
            assert detail in body and "Coverage incomplete" in body

    verify(True, "arxiv quiet")
    with db.transaction() as conn:
        conn.execute("DELETE FROM radar_progress WHERE provider='arxiv'")
    verify(False, "arxiv unchecked")
    await shared.check(service, sid)
    verify(True, "arxiv quiet")
    with db.transaction() as conn:
        conn.execute(
            "UPDATE radar_progress SET cursor=json_set(cursor,'$.checked_at',NULL) WHERE provider='arxiv'"
        )
    verify(False, "arxiv late")
    with db.transaction() as conn:
        conn.execute("UPDATE radar_progress SET cursor='bad' WHERE provider='arxiv'")
    verify(False, "arxiv incomplete")
    with db.transaction() as conn:
        conn.execute(
            "INSERT INTO radar_conflicts VALUES(?, 'openalex', 'W1', '', '10.1234/y', 'Excluded title')",
            (sid,),
        )
    verify(False, "identifier conflict")
    assert collection.read_coverage(db)[sid] == "conflict"


async def test_publications_validated_once_per_page(setup, monkeypatch):
    db, service, sid, _, clock = setup
    profile = configure(db, sid, providers=("openalex",))
    rows = [dict(id=OPENALEX), dict(id="W2")]
    adapters(monkeypatch, rows)
    calls = Mock(wraps=radar.publication)
    monkeypatch.setattr(radar, "publication", calls)
    monkeypatch.setattr(collection, "publication", calls, raising=False)
    for expected in ("truncated", "complete"):
        calls.reset_mock()
        receipt = (await shared.check(service, sid))["stats"]["radar"]["openalex"]
        assert receipt["state"] == expected and calls.call_count == 1
        assert "W1" not in str(receipt) and "W2" not in str(receipt)
        assert receipt["basis"] == "publication" and receipt["count"] == 1
        assert (receipt["start"], receipt["end"]) == ("2026-12-04", "2026-12-10")
        assert receipt["through"] == ("2026-12-10" if expected == "complete" else None)
        assert "items" not in receipt and "seen" not in receipt
    # Malformed DOIs stop in the adapter. Bad links reach publication
    # validation once for preview and once for the independent saved check.
    for defect, expected_count in [
        (dict(doi="bad"), 0),
        (dict(primary_location={"landing_page_url": "https://user@example.org/a"}), 2),
    ]:
        rows[:] = [dict(id=OPENALEX, **defect)]
        calls.reset_mock()
        preview = await collection.fetch_page(
            profile,
            "openalex",
            collection.Window(start=clock[0].date(), end=clock[0].date()),
        )
        assert preview.reason == "invalid_record"
        stats = (await shared.check(service, sid))["stats"]
        assert stats["radar"]["openalex"]["state"] == preview.reason
        assert calls.call_count == expected_count
        assert stats["items_ingested"] == 0


async def test_validated_snapshot_is_immutable_and_cannot_authorize_a_changed_profile(
    setup, monkeypatch
):
    from dataclasses import replace

    db, service, sid, _, clock = setup
    profile = configure(db, sid, providers=("openalex",))
    adapters(monkeypatch, [dict(id=OPENALEX)])
    calls = Mock(wraps=radar.publication)
    monkeypatch.setattr(radar, "publication", calls)
    fetch = collection.fetch_page

    async def change_during_fetch(request, provider, window):
        page = await fetch(request, provider, window)
        with pytest.raises(TypeError):
            page.items[0]["title"] = "Replacement"
        forged = replace(page, items=(dict(shared.PAPER, doi="bad"),))
        assert (
            collection._check_window(provider, window, forged, 1).reason
            == "invalid_record"
        )
        store = RadarStore(db)
        store.edit(
            sid,
            store.get(sid).revision,
            profile.model_copy(update={"query": "changed"}),
            paused=False,
            frequency=3600,
        )
        return page

    monkeypatch.setattr(collection, "fetch_page", change_during_fetch)
    result = await shared.check(service, sid)
    assert calls.call_count == 1 and result["status"] == "failed"
    assert not db.conn.execute("SELECT 1 FROM radar_progress").fetchone()
    assert not db.conn.execute("SELECT 1 FROM radar_evidence").fetchone()


async def test_filtered_gap_blocks_previous_claim_without_storing_excluded_text(
    setup, monkeypatch
):
    db, service, sid, _, clock = setup
    configure(db, sid, providers=("openalex",), required=("evidence",))
    row = dict(shared.PAPER, id=OPENALEX, abstract="Original evidence.")
    pages(monkeypatch, {"openalex": row})
    await shared.check(service, sid)
    q = queue(db, clock)
    q.enable(sid, "local", "m", tokens=5000, usd=1)
    assert q.finish(q.claim(), '{"findings":"Original evidence."}')
    row.update(title="Excluded title", abstract=None)
    await shared.check(service, sid)
    assert not analysis.ready_cards(db, [1])
    assert "Excluded title" not in str(history.history(db, 1))
    row.update(title=shared.PAPER["title"], abstract="Original evidence.")
    assert (await shared.check(service, sid))["stats"]["items_ingested"] == 0
    assert analysis.ready_cards(db, [1])


@pytest.mark.parametrize("kind", ["version", "retraction"])
async def test_matching_text_never_combines_versions_or_editorial_notices(
    setup, monkeypatch, kind
):
    db, service, sid, wid, clock = setup
    provider = "arxiv" if kind == "version" else "openalex"
    profile = configure(db, sid, providers=(provider,))
    other = collection.save_watch(
        db, "Second", profile, watchlist_id=wid, frequency=3600
    )
    row = dict(shared.PAPER)
    pages(monkeypatch, {provider: row})

    async def collect():
        for version, source in enumerate((sid, other), 1):
            row["id"] = (
                f"https://arxiv.org/abs/2601.01234v{version}"
                if kind == "version"
                else OPENALEX
            )
            await shared.check(service, source)

    await collect()
    await publish(db, wid, "Discovery [item 1]", clock[0])
    clock[0] += timedelta(minutes=1)
    if kind == "version":
        row["abstract"] = "Changed abstract."
    else:
        row["retracted"] = True
    await collect()
    chat = Mock(return_value="Updates [item 3]")
    result = await briefing_service.generate_briefing(
        db, wid, chat=chat, provider="local_llm", model="m", now=clock[0]
    )
    prompt = chat.call_args.kwargs["messages_payload"][-1]["content"]
    assert result["status"] == "complete" and prompt.count("### [item ") == 2
    assert (
        prompt.count("Changed abstract." if kind == "version" else "Editorial warning")
        == 2
    )
