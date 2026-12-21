"""Closure audit regressions for versioned briefings and local Library comparisons."""

import re
from contextlib import closing
from datetime import UTC, datetime, timedelta
from unittest.mock import Mock

import pytest

from Tests.Subscriptions import test_radar_collection as shared
from Tests.Subscriptions import test_radar_review as review_fixture
from Tests.Subscriptions.test_radar_final_audit import pages, publish
from Tests.Subscriptions.test_radar_windows import configure
from tldw_chatbook.DB.Subscriptions_DB import SubscriptionsDB
from tldw_chatbook.Subscriptions import (
    briefing_service,
    radar_briefing as briefing,
    radar_collection as collection,
    radar_review as review,
    radar_synthesis as synthesis,
)
from tldw_chatbook.Subscriptions.watchlist_bundle_service import WatchlistBundleService

setup = shared.setup
library = review_fixture.library
pytestmark = [pytest.mark.bootstrap_profile, pytest.mark.asyncio]


async def generate(db, wid, chat, clock):
    return await briefing_service.generate_briefing(
        db, wid, chat=chat, provider="local_llm", model="m", now=clock[0]
    )


@pytest.fixture
async def revisions(setup, monkeypatch):
    db, service, sid, wid, clock = setup
    # Publication timestamps use wall time. Advance provider receipts from that clock.
    clock[0] = datetime.now(UTC)
    profile = configure(db, sid, providers=("openalex",))
    alt = collection.save_watch(db, "Second", profile, watchlist_id=wid, frequency=3600)
    lists = WatchlistBundleService(db)
    other = lists.create("Independent")["id"]
    lists.add_source(other, sid)
    db.set_watchlist_briefing_settings(wid, selection_mode="auto_featured")
    row = dict(shared.PAPER, id="https://openalex.org/W1")
    pages(monkeypatch, {"openalex": row})

    async def collect(source, abstract, **changes):
        clock[0] += timedelta(minutes=1)
        row.update(abstract=abstract, **changes)
        await shared.check(service, source)

    for source in (sid, alt):
        await collect(source, "Initial.")
    discovery = await publish(db, wid, "Initial [item 1]", clock[0])
    await publish(db, other, "Initial [item 1]", clock[0])
    for source in (sid, alt):
        await collect(source, "Recall improved.")
    db.set_item_briefing_queued(4, True)
    return collect, other, discovery


@pytest.mark.parametrize("change", ["new", "cleanup", "replay"])
async def test_recheck_nonleading_revision_during_generation(setup, revisions, change):
    db, _, sid, wid, clock = setup
    collect, other, _ = revisions
    prompts = []

    async def model(**options):
        prompts.append(options["messages_payload"][-1]["content"])
        if change == "new":
            await collect(sid, "Recall declined.")
        elif change == "cleanup":
            await collect(
                sid, "Recall   improved.", title="Edited", url="https://example.org/new"
            )
        else:
            await collect(sid, "Recall improved.")
        return "Old conclusion [item 4]"

    result = await generate(db, wid, model, clock)
    assert result["status"] == "complete"
    assert "### [item 4]" in prompts[0] and "[item 3]" in prompts[0]
    assert prompts[0].count("Recall improved.") == 1
    body = result["body_markdown"]
    if change != "new":
        assert "Old conclusion" in body and "withheld" not in body
        return
    assert "Old conclusion" not in body and "withheld" in body
    assert "revised evidence [item 3]" in body
    assert db.latest_completed_watermark(wid) == 4
    for target in (wid, other):
        chat = Mock(return_value="New [item 5]")
        assert (await generate(db, target, chat, clock))["status"] == "complete"
        assert "Recall declined." in str(chat.call_args)


async def test_revision_report_tracks_only_its_own_newer_receipts(setup, revisions):
    db, _, sid, wid, clock = setup
    collect, _, discovery = revisions
    report = await publish(db, wid, "Earlier [item 3]", clock[0])
    await collect(sid, "Recall improved.", url="https://example.org/moved")
    with closing(SubscriptionsDB(db.db_path_str)) as live:
        before = briefing.report_with_warnings(live, live.get_briefing(report["id"]))
        assert "Historical report" not in before["body_markdown"]
        await collect(sid, "Recall declined.")
        exported = await briefing.refresh_for_export(live, before)
    latest = await publish(db, wid, "Later [item 5]", clock[0])
    with closing(SubscriptionsDB(db.db_path_str)) as live:
        rows = [live.get_briefing(r["id"]) for r in (discovery, report, latest)]
        first, middle, last = briefing.reports_with_warnings(live, rows)
        assert "[item 3] revised evidence" in middle["body_markdown"]
        assert "[item 4] revised evidence" not in middle["body_markdown"]
        assert exported["body_markdown"] == middle["body_markdown"]
        assert "Historical report" not in last["body_markdown"]
        assert "[item 1] revised evidence" in first["body_markdown"]
        assert "[item 3] revised evidence" not in first["body_markdown"]
        assert (
            live.get_briefing(report["id"])["body_markdown"] == report["body_markdown"]
        )
        await collect(sid, "Recall declined.", retracted=True)
        assert (
            "retraction"
            in briefing.report_with_warnings(live, rows[1])["body_markdown"]
        )


@pytest.mark.parametrize(
    "reverse,duplicate", [(False, False), (True, False), (True, True), (False, True)]
)
async def test_unknown_version_requires_unambiguous_matching_text(
    setup, monkeypatch, reverse, duplicate
):
    db, service, sid, wid, clock = setup
    profile = configure(db, sid, providers=("arxiv",))
    second = collection.save_watch(
        db, "Second", profile, watchlist_id=wid, frequency=3600
    )
    third = collection.save_watch(
        db,
        "Third",
        profile.model_copy(update={"providers": ("openalex",)}),
        watchlist_id=wid,
        frequency=3600,
    )
    row = dict(shared.PAPER)
    pages(monkeypatch, {"arxiv": row, "openalex": row})
    observations = [
        (sid, "https://arxiv.org/abs/2601.01234v1", "First finding."),
        (second, "https://arxiv.org/abs/2601.01234v2", "Second finding."),
        (
            third,
            "https://openalex.org/W1",
            "Second finding." if duplicate else "Journal finding.",
        ),
    ]
    if reverse:
        observations.reverse()
    for source, identifier, abstract in observations:
        row.update(id=identifier, abstract=abstract)
        await shared.check(service, source)
    db.set_watchlist_briefing_settings(wid, selection_mode="auto_featured")
    db.set_item_briefing_queued(1, True)
    before = db.latest_completed_watermark(wid)
    failed = await generate(db, wid, Mock(side_effect=RuntimeError("offline")), clock)
    assert failed["status"] == "failed" and db.latest_completed_watermark(wid) == before
    chat = Mock(return_value="Result [item 1]")
    result = await generate(db, wid, chat, clock)
    prompt = chat.call_args.kwargs["messages_payload"][-1]["content"]
    # Either unqueued duplicate may lead its own block. The queued item leads first.
    assert "Queued by you" in prompt
    assert prompt.split("### ", 1)[1].startswith("[item 1]")
    assert prompt.count("Kind: academic paper") == (2 if duplicate else 3)
    for item, (_, _, abstract) in enumerate(observations, 1):
        assert prompt.count(abstract) == 1
        block = next(section for section in prompt.split("### ") if abstract in section)
        assert f"[item {item}]" in block
    assert {
        r[0]
        for r in db.conn.execute(
            "SELECT item_id FROM briefing_items WHERE briefing_id=?", (result["id"],)
        )
    } == {1, 2, 3}
    assert (await generate(db, wid, chat, clock))["status"] == "empty"


async def test_late_match_is_cited_and_agrees_with_note_draft(setup, library):
    db, _, sid, _, _ = setup
    app, port, _ = library
    finding = "Neuroplasticity increased."
    item = review_fixture.paper(db, sid, 1, finding=finding)
    text = "comparison " * 55 + finding
    ref = review_fixture.REF
    source = await port.save_note(
        ref,
        review_fixture.ResearchNoteSaveRequest(
            title="Evidence", content=text, tags=("study",)
        ),
    )
    target = await review_fixture.make_note(port)
    session = review.ReviewSession(app, db, sid, lambda: True)
    selected = [
        s
        for s in await session.catalog(ref)
        if s.kind == "note" and s.item == source.note_id
    ]
    result = await session.compare(ref, [item], selected, consent=True)
    draft = await synthesis.propose(session, result, target.note_id)
    assert "Shared wording in 1/1" in draft.diff
    overlap, novelty = result.text.split("Possible novelty")
    assert finding in overlap and finding not in novelty
    match = re.search(r"· (\d+)–(\d+)\] (.+)", overlap)
    assert match and finding in match[3]
    assert text[int(match[1]) : int(match[2])] == match[3]
    app.service_policy_enforcer.require_allowed.side_effect = PermissionError
    with pytest.raises(PermissionError):
        await session.validate(result)


@pytest.mark.parametrize("hit", [False, True])
@pytest.mark.parametrize("truncated", [False, True])
async def test_library_never_shows_unqualified_prefix(hit, truncated):
    prefix = "Results from " + "many " * 52 + "sites show memory improved"
    if truncated:
        sentence = ("large " * 900 + prefix)[-5000:]
    else:
        sentence = prefix + " only in controls, not in treated participants."
    paper = review.Paper(
        7,
        1,
        "Study",
        "https://example.org/7",
        sentence,
        None,
        (),
        abstract_truncated=truncated,
    )
    source = review.Source("note", "1", "1", "Note")
    body = "Memory improved." if hit else "Oceans."
    result = review.retrieve((paper,), [(source, body)])
    if truncated:
        assert "memory improved" not in result and "incomplete" in result.lower()
        assert "item 7" in result and "original" in result.lower()
    else:
        overlap, novelty = result.split("Possible novelty")
        assert sentence in (overlap if hit else novelty)


async def test_repeated_late_wording_keeps_source_offsets_and_short_control():
    source = review.Source("note", "1", "1", "Note")
    text = ("comparison " * 48 + "Memory improved. ") * 2
    paper = review.Paper(1, 1, "Study", "", "Memory improved. Fish migrated.", None, ())
    result = review.retrieve((paper,), [(source, text)])
    overlap, novel = result.split("Possible novelty")
    assert "Memory improved." in overlap and "Fish migrated." in novel
    hits = re.findall(r"· (\d+)–(\d+)\] (.*?)(?= · \[|\n|$)", overlap)
    assert hits
    for start, end, quote in hits:
        assert quote == text[int(start) : int(end)] and "Memory improved." in quote


async def test_citation_keeps_exact_qualified_sentence_when_it_fits():
    source = review.Source("note", "1", "1", "Note")
    sentence = "comparison " * 29 + "memory improved only in controls."
    text = "introductory " * 16 + sentence + " unrelated" * 12
    paper = review.Paper(1, 1, "Study", "", sentence, None, ())
    result = review.retrieve((paper,), [(source, text)])
    assert sentence in result.split(" ↔ ")[1]
