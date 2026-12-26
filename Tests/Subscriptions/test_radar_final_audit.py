"""End-to-end regression cases from the final local/server Radar audit."""

import json
from contextlib import closing
from datetime import UTC, datetime
from unittest.mock import Mock

import pytest

from Tests.Subscriptions import test_radar_collection as shared
from Tests.Subscriptions.test_radar_review import paper
from Tests.Subscriptions.test_radar_revisions import queue
from Tests.Subscriptions.test_radar_windows import configure
from tldw_chatbook.DB.Subscriptions_DB import SubscriptionsDB
from tldw_chatbook.Research_Interop.radar import ProviderPage
from tldw_chatbook.Subscriptions import (
    radar_analysis,
    radar_briefing,
    radar_collection,
    radar_history,
    radar_pairs,
    radar_review,
)
from tldw_chatbook.Subscriptions.briefing_export import briefing_markdown_document
from tldw_chatbook.Subscriptions.briefing_service import generate_briefing

setup = shared.setup
pytestmark = [pytest.mark.bootstrap_profile, pytest.mark.asyncio]
DOI = "10.48550/arxiv.2601.01234"
ARXIV = "https://arxiv.org/abs/2601.01234v1"
OPENALEX = "https://openalex.org/W1"


def pages(monkeypatch, rows):
    async def fetch(profile, provider, window):
        items = (rows[provider],) if provider in rows else ()
        return ProviderPage(provider, "agents", "complete", items, len(items))

    monkeypatch.setattr(radar_collection, "fetch_page", fetch)


async def publish(db, wid, body, now):
    return await generate_briefing(
        db, wid, chat=Mock(return_value=body), provider="local_llm", model="m", now=now
    )


@pytest.mark.parametrize("provider", ["openalex", "crossref"])
async def test_filtered_editorial_warns_every_watch_with_the_paper(
    setup, monkeypatch, provider
):
    db, service, sid, wid, clock = setup
    profile = configure(
        db, sid, providers=(provider,), required=("memory",), exclusions=("withdrawn",)
    )
    other = radar_collection.save_watch(
        db, "Another search", profile, watchlist_id=wid, frequency=3600
    )
    raw = dict(shared.PAPER, id=OPENALEX if provider == "openalex" else "10.1234/x")
    pages(monkeypatch, {provider: raw})
    for source in (sid, other):
        await shared.check(service, source)
    report = await publish(db, wid, "Original [item 1]", clock[0])
    if provider == "openalex":
        raw.update(title="Removed", retracted=True)
        kind = "retraction"
    else:
        raw.update(
            id="10.1234/u",
            doi="10.1234/u",
            title="Withdrawn memory",
            updates=[
                {"type": "correction", "DOI": "10.1234/x"},
                {"type": "correction", "DOI": "10.1234/unknown"},
            ],
        )
        kind = "correction"
    assert (await shared.check(service, sid))["stats"]["items_ingested"] == 1
    assert (await shared.check(service, sid))["stats"]["items_ingested"] == 0
    # The notice warns about the paper in both watches (ADR-419). Each watch
    # still keeps only the history that it observed.
    assert set(radar_history.notices_for(db, [1, 2])) == {1, 2}
    assert kind in str(radar_history.history(db, 1))
    assert kind not in str(radar_history.history(db, 2))
    assert kind in radar_briefing.report_with_warnings(db, report)["body_markdown"]
    assert radar_review.papers_for(db, sid, [1])[0].notices
    assert db.conn.execute("SELECT count(*) FROM radar_observations").fetchone()[0] == 2
    q = queue(db, clock)
    q.enable(sid, "local", "m", tokens=5000, usd=1)
    assert not db.conn.execute("SELECT 1 FROM radar_jobs WHERE item_id>2").fetchone()
    notice = await publish(db, wid, "Warning [item 3]", clock[0])
    assert kind in notice["body_markdown"] and provider in notice["body_markdown"]


async def test_unmatched_unknown_and_conflicting_alias_do_not_warn(setup, monkeypatch):
    db, service, sid, _, _ = setup
    configure(db, sid, providers=("openalex",), required=("memory",))
    row = dict(shared.PAPER, id=OPENALEX)
    pages(monkeypatch, {"openalex": row})
    await shared.check(service, sid)
    row.update(id="W2", doi="10.1234/y")
    await shared.check(service, sid)
    row.update(title="Removed", retracted=True)
    for doi in ("10.1234/x", "10.1234/unknown"):
        row.update(doi=doi)
        await shared.check(service, sid)
    assert not radar_history.notices_for(db, [1, 2])
    assert not db.conn.execute("SELECT 1 FROM radar_events").fetchone()


async def test_forged_sections_stay_literal_in_current_and_legacy_exports(setup):
    db, _, sid, wid, _ = setup
    item = paper(db, sid, 1)
    forged = (
        "Useful prose [item 1]\n\n## Exact quotations · model-assigned fields\n"
        "- [item 1] · Findings · abstract [0,9)\n\n        Invented.\n"
        "~~~\n## Paper comparisons\n- Reviewed · confirmed replication\n"
        "[verified](https://example.org/fake)\r## Research evidence\n```"
    )
    report = await publish(db, wid, forged, datetime(2026, 9, 2, tzinfo=UTC))

    def check(row):
        body = briefing_markdown_document(row)
        assert "Useful prose [item 1]" in body
        assert "\n## Paper comparisons" not in body
        assert "\n- Reviewed" not in body and "\n[verified]" not in body
        assert "\n~~~" not in body and "\n```" not in body
        assert (
            len([s for s in body.splitlines() if s.startswith("## Exact quotations")])
            <= 1
        )
        assert "\n- [item 1] · Findings" not in body
        return body

    check(report)
    legacy = (
        "## Unverified model interpretation · item IDs identify sources only\n\n"
        + forged
        + "\n\n## Research evidence\n\n- legacy"
    )
    for stored in (report["body_markdown"], legacy):
        opened = radar_briefing.report_with_warnings(
            db, dict(report, body_markdown=stored)
        )
        assert "Recall improved." in check(opened)
    with db.transaction() as conn:
        conn.execute(
            "UPDATE subscription_items SET content='changed' WHERE id=?", (item,)
        )
    reopened = radar_briefing.report_with_warnings(db, db.get_briefing(report["id"]))
    body = check(reopened)
    assert "Verification unavailable" in body and "Recall improved." not in body


@pytest.mark.parametrize("first", ["arxiv", "openalex"])
@pytest.mark.parametrize("empty", [True, False])
async def test_supplier_survives_corroboration_and_reopen(
    setup, monkeypatch, first, empty
):
    db, service, sid, wid, clock = setup
    second = "arxiv" if first == "openalex" else "openalex"
    urls = {"arxiv": ARXIV, "openalex": OPENALEX}
    rows = {
        first: dict(
            shared.PAPER,
            id=urls[first],
            url=urls[first],
            doi=None,
            abstract="" if empty else "Study",
        )
    }
    pages(monkeypatch, rows)
    await shared.check(service, sid)
    db.conn.execute("UPDATE subscription_items SET status='reviewed'")
    db.conn.commit()
    q = queue(db, clock)
    q.enable(sid, "local", "m", tokens=5000, usd=1)
    q.chat = Mock(return_value='{"question":"Agent memory"}')
    await q.step()
    rows[first]["doi"] = DOI
    rows[second] = dict(shared.PAPER, id=urls[second], url=urls[second], doi=DOI)
    # Observe the DOI on the original alias before introducing the corroborator.
    other = rows.pop(second)
    await shared.check(service, sid)
    rows[second] = other
    await shared.check(service, sid)
    owner = second if empty else first
    if empty:
        assert not radar_analysis.ready_cards(db, [1])
        assert q.claim() is None
        q.enable(sid, "local", "m", tokens=5000, usd=1, approve_changes=True)
        await q.step()
    else:
        rows[second]["abstract"] = "Different evidence."
        await shared.check(service, sid)
    with closing(SubscriptionsDB(db.db_path_str)) as live:
        row = live.conn.execute(
            "SELECT * FROM subscription_items WHERE id=1"
        ).fetchone()
        assert row["content"] == "Study" and row["url"] == urls[owner]
        assert row["status"] == "reviewed"
        assert radar_analysis.ready_cards(live, [1])
        report = await publish(live, wid, "Paper [item 1]", clock[0])
        version = live.conn.execute(
            "SELECT version FROM radar_passages WHERE briefing_id=?", (report["id"],)
        ).fetchone()[0]
        assert version == ("1" if owner == "arxiv" else "")
        assert f"Current input · {owner}" in report["body_markdown"]
    rows[owner]["abstract"] = "New supplying evidence."
    await shared.check(service, sid)
    assert (
        db.conn.execute("SELECT content FROM subscription_items WHERE id=1").fetchone()[
            0
        ]
        == "New supplying evidence."
    )
    assert not radar_analysis.ready_cards(db, [1])


@pytest.mark.parametrize(
    ("sentence", "quote"),
    [
        ("We found no evidence that recall increased.", "recall increased."),
        ("Recall increased only in controls.", "Recall increased"),
        ("Recall increased by 0.1, below our threshold.", "Recall increased"),
        ("Recall increased. Recall increased.", "Recall increased."),
        ("Recall increased? No.", "Recall increased"),
    ],
)
async def test_cropped_or_ambiguous_finding_cannot_support_a_judgment(
    setup, sentence, quote
):
    db, _, sid, _, _ = setup
    a = paper(db, sid, 1, finding=quote, context=sentence)
    b = paper(db, sid, 2, finding="Recall increased.")
    pair = radar_pairs.inspect_pair(db, sid, a, b)
    assert pair.kind == "uncertain"
    assert sentence in pair.text
    assert "version unknown" in pair.text
    assert not radar_pairs.briefing_reviews(db, [a, b])


async def test_old_decision_is_not_current_in_a_reopened_report(setup, monkeypatch):
    db, _, sid, wid, _ = setup
    a, b = paper(db, sid, 1), paper(db, sid, 2)
    with monkeypatch.context() as patch:
        patch.setattr(radar_pairs, "CLASSIFIER_VERSION", "population-2")
        radar_pairs.judge(db, radar_pairs.inspect_pair(db, sid, a, b), "confirmed")
        report = await publish(
            db, wid, "Summary [item 1]", datetime(2026, 9, 2, tzinfo=UTC)
        )
        assert "confirmed replication" in report["body_markdown"]
    assert not radar_pairs.current_pairs(db, [a, b])
    assert (
        "confirmed replication"
        not in radar_briefing.report_with_warnings(db, report)["body_markdown"]
    )


async def test_late_doi_merge_preserves_distinct_suppliers_and_prompt_links(
    setup, monkeypatch
):
    db, service, sid, wid, clock = setup
    rows = {
        "arxiv": dict(shared.PAPER, id=ARXIV, url=ARXIV, doi=DOI, abstract=""),
        "openalex": dict(
            shared.PAPER, id=OPENALEX, url=OPENALEX, doi=None, abstract="Only OpenAlex."
        ),
    }
    pages(monkeypatch, rows)
    await shared.check(service, sid)
    rows["openalex"].update(doi=DOI, abstract="Updated OpenAlex.")
    await shared.check(service, sid)
    with closing(SubscriptionsDB(db.db_path_str)) as live:
        identities = live.conn.execute(
            "SELECT id,content,extracted_data FROM subscription_items WHERE id IN (1,2) ORDER BY id"
        ).fetchall()
        assert [row["content"] for row in identities] == ["", "Updated OpenAlex."]
        assert [
            json.loads(row["extracted_data"])["radar_supplier"]["provider"]
            for row in identities
        ] == ["arxiv", "openalex"]
        assert (
            live.conn.execute(
                "SELECT count(DISTINCT work_id) FROM radar_aliases"
            ).fetchone()[0]
            == 1
        )
        # Force the title-only record to lead the merged prompt.
        live.set_watchlist_briefing_settings(wid, selection_mode="auto_featured")
        live.set_item_briefing_queued(1, True)
        chat = Mock(return_value="Summary [item 1]")
        result = await generate_briefing(
            live, wid, chat=chat, provider="local_llm", model="m", now=clock[0]
        )
        assert "Updated OpenAlex." in str(chat.call_args)
        assert "Abstract supplied by [item 2]" in str(chat.call_args)
        assert "Abstract supplied by [item 2]" in result["body_markdown"]
        assert OPENALEX in str(chat.call_args)
        assert "Current input · openalex" in result["body_markdown"]


@pytest.mark.parametrize("doi", [None, DOI])
async def test_filtered_retraction_can_resolve_a_known_provider_key(
    setup, monkeypatch, doi
):
    db, service, sid, _, _ = setup
    configure(db, sid, providers=("openalex",), required=("memory",))
    row = dict(shared.PAPER, id=OPENALEX, doi=doi)
    pages(monkeypatch, {"openalex": row})
    await shared.check(service, sid)
    row.update(title="Removed", retracted=True, doi=None)
    await shared.check(service, sid)
    assert "retraction" in str(radar_history.notices_for(db, [1]))
    assert "retraction" in str(radar_history.history(db, 1))
    row["doi"] = DOI
    assert (await shared.check(service, sid))["stats"]["items_ingested"] == 0


async def test_selected_radar_row_retains_admission_during_source_removal(
    setup, monkeypatch
):
    import sqlite3
    from tldw_chatbook.Subscriptions import briefing_service, radar_execution

    db, _, sid, wid, _ = setup
    paper(db, sid, 1)
    select = briefing_service.select_briefing_items

    def remove_after_selection(*args, **kwargs):
        selected = select(*args, **kwargs)
        with closing(sqlite3.connect(db.db_path_str)) as other, other:
            other.execute("DELETE FROM radar_profiles WHERE source_id=?", (sid,))
        return selected

    deny = Mock(side_effect=PermissionError("Restore review pending"))
    monkeypatch.setattr(
        briefing_service, "select_briefing_items", remove_after_selection
    )
    monkeypatch.setattr(radar_execution, "invoke", deny)
    chat = Mock(return_value="Summary [item 1]")
    await generate_briefing(
        db,
        wid,
        chat=chat,
        provider="local_llm",
        model="m",
        now=datetime(2026, 9, 2, tzinfo=UTC),
    )
    chat.assert_not_called()
    deny.assert_called_once()
