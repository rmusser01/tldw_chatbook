"""Current evidence, durable consent and controlled-clock Radar regressions."""

import json
from contextlib import closing
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from Tests.Subscriptions import test_radar_collection as shared
from Tests.Subscriptions.test_radar_insights import add
from Tests.Subscriptions.test_radar_review import correction, paper
from Tests.Subscriptions.test_radar_windows import configure
from tldw_chatbook.DB.Subscriptions_DB import SubscriptionsDB
from tldw_chatbook.Research_Interop.radar import ProviderPage
from tldw_chatbook.Subscriptions import (
    radar_analysis as analysis,
    radar_briefing,
    radar_history,
    radar_pairs,
)
from tldw_chatbook.Subscriptions.briefing_service import generate_briefing
from tldw_chatbook.Subscriptions.watchlist_bundle_service import WatchlistBundleService

setup = shared.setup
pytestmark = [pytest.mark.bootstrap_profile, pytest.mark.asyncio]


async def test_notice_before_generation_and_retraction_during_generation(setup):
    db, _, sid, wid, _ = setup
    a = paper(db, sid, 1, finding="False claim.")
    b = paper(db, sid, 2, finding="Still valid.")
    correction(db, sid, a, 1)

    def generate(chat):
        return generate_briefing(
            db,
            wid,
            chat=chat,
            provider="local_llm",
            model="m",
            now=datetime(2026, 9, 2, tzinfo=UTC),
        )

    chat = Mock(return_value="Still valid. [item 2]")
    result = await generate(chat)
    assert result["status"] == "complete"
    prompt = str(chat.call_args)
    assert "False claim." not in prompt and "correction" in prompt.lower()
    assert "Still valid." in prompt and "correction" in result["body_markdown"].lower()
    c = paper(db, sid, 3, finding="Withdrawn result.")

    def retract(**kwargs):
        with db.transaction() as conn:
            conn.execute(
                "INSERT INTO radar_events VALUES(?,?,?,?,?,?,?,?)",
                (
                    sid,
                    "10.1234/r",
                    "10.1234/3",
                    "retraction",
                    "crossref",
                    None,
                    "https://example.org/r",
                    None,
                ),
            )
        return "Withdrawn result. [item 3]"

    changed = await generate(retract)
    assert changed["status"] == "complete"
    assert (
        "Withdrawn result." not in changed["body_markdown"]
        and "retraction" in changed["body_markdown"].lower()
    )
    correction(db, sid, b, 2)
    older = radar_briefing.report_with_warnings(db, db.get_briefing(result["id"]))
    assert "[item 2]" in older["body_markdown"].split("Still valid.")[0]
    assert db.get_briefing(result["id"])["body_markdown"] == result["body_markdown"]
    assert c not in analysis.ready_cards(db, [c])


async def test_revision_receipts_keep_one_reader_and_one_change_across_lists(
    setup, monkeypatch
):
    db, service, sid, wid, clock = setup
    configure(db, sid, providers=("openalex",))
    bundles = WatchlistBundleService(db)
    other = bundles.create("Other")["id"]
    bundles.add_source(other, sid)
    raw = dict(shared.PAPER, doi=None, abstract="Stable evidence.")

    async def fetch(*args):
        return ProviderPage("openalex", "agents", "complete", (raw,), 1)

    monkeypatch.setattr(shared.radar, "fetch_page", fetch)

    async def check():
        clock[0] += timedelta(hours=1)
        return (await shared.check(service, sid))["stats"]["items_ingested"]

    assert await check() == 1
    original = db.get_reader_items_page(watchlist_id=wid).items[0]["id"]
    db.conn.execute(
        "UPDATE subscription_items SET status='reviewed' WHERE id=?", (original,)
    )
    db.conn.commit()
    raw.update(
        doi="10.1234/x", url="https://example.org/clean", abstract=" Stable  evidence. "
    )
    assert await check() == 0 and await check() == 0
    assert db.get_item_status(original) == "reviewed"
    raw.update(abstract="Revised evidence.")
    assert await check() == 1 and await check() == 0
    rows = db.conn.execute(
        "SELECT * FROM radar_evidence WHERE item_id=? ORDER BY run_id", (original,)
    ).fetchall()
    assert len(rows) == 5 and len({r["fingerprint"] for r in rows}) == 2
    assert rows[0]["abstract"] == "Stable evidence." and rows[-1]["url"] == raw["url"]
    assert rows[-1]["retrieved"] == clock[0].isoformat()
    assert len(db.get_reader_items_page(watchlist_id=other).items) == 2
    assert (
        db.conn.execute(
            "SELECT content FROM subscription_items WHERE id=?", (original,)
        ).fetchone()[0]
        == "Revised evidence."
    )
    assert any(r["kind"] == "revision" for r in radar_history.history(db, original))
    db.delete_subscription(sid)
    assert not db.conn.execute("SELECT * FROM radar_evidence").fetchall()


def queue(db, clock):
    return analysis.AnalysisQueue(
        db,
        policy=Mock(),
        now=lambda: clock[0].timestamp(),
        route=lambda: SimpleNamespace(ready=True, endpoint="local", model="m"),
        pricing=lambda *_: SimpleNamespace(input_per_mtok=0, output_per_mtok=0),
    )


async def test_revisions_require_reapproval_and_keep_exact_job_keys(setup, monkeypatch):
    db, _, sid, wid, clock = setup
    lists = WatchlistBundleService(db)
    lists.add_source(lists.create("Shared")["id"], sid)
    item = add(db, sid, "Title", 1, abstract="Initial result")
    q = queue(db, clock)

    def approve(q):
        q.enable(sid, "local", "m", tokens=30000, usd=1, approve_changes=True)

    approve(q)
    job = q.claim()
    assert q.finish(job, json.dumps({"inference": "old"}))
    with db.transaction() as conn:
        conn.execute(
            "UPDATE subscription_items SET content='Corrected result' WHERE id=?",
            (item,),
        )
    assert "stale 1" in q.summary(sid)
    q.retry(sid)
    q.enable(sid, "local", "m", tokens=30000, usd=1)
    assert not q.claim()
    with closing(SubscriptionsDB(db.db_path_str)) as reopened:
        q = queue(reopened, clock)
        assert not q.claim()
        approve(q)
        approve(q)
        current = q.claim()
        assert q.finish(current, json.dumps({"inference": "new"})) and not q.claim()
        monkeypatch.setattr(analysis, "SYSTEM", analysis.SYSTEM + " revised")
        assert "stale 1" in q.summary(sid) and not q.claim()
        approve(q)
        q.disable(sid)
        assert not q.claim()
        approve(q)
        assert (
            q.finish(q.claim(), json.dumps({"inference": "prompt"})) and not q.claim()
        )
        assert {
            json.loads(r[0])["inference"]
            for r in reopened.conn.execute("SELECT result FROM radar_jobs")
        } == {"old", "new", "prompt"}
        assert (
            reopened.conn.execute("SELECT count(*) FROM radar_jobs").fetchone()[0] == 3
        )


async def test_queue_net_throughput_and_remaining_discovery(setup):
    db, _, sid, _, clock = setup
    for n in range(1, 53):
        add(db, sid, "Paper", n)
    q = queue(db, clock)
    q.enable(sid, "local", "m", tokens=50000, usd=1)
    assert "unadmitted 2" in q.summary(sid)
    job = q.claim()
    q.finish(job, "{}")
    summary = q.summary(sid)
    assert "arrivals 52" in summary and "drain unknown" in summary
    clock[0] += timedelta(minutes=61)
    q.finish(q.claim(), None)
    q.retry(sid)
    q.finish(q.claim(), "{}")
    with closing(SubscriptionsDB(db.db_path_str)) as reopened:
        summary = queue(reopened, clock).summary(sid)
        assert "arrivals 0" in summary and "drain 3000 min" in summary
    add(db, sid, "New", 53)
    statements = []
    db.conn.set_trace_callback(statements.append)
    try:
        q.enable(sid, "local", "m", tokens=1, usd=1)
    finally:
        db.conn.set_trace_callback(None)
    assert sum("FROM radar_jobs" in sql for sql in statements) < 5
    assert "arrivals 1" in q.summary(sid) and "drain unknown" in q.summary(sid)
    assert not q.claim()
    clock[0] += timedelta(minutes=1)
    assert "tokens" in q.summary(sid) and "drain unknown" in q.summary(sid)


async def test_pairs_require_comparable_context_and_invalidate_old_rules(
    setup, monkeypatch
):
    db, _, sid, _, _ = setup
    a = paper(db, sid, 1, sample="40", question="Does sleep help adults?")
    b = paper(
        db,
        sid,
        2,
        sample="40",
        question="Does training help children?",
        finding="Recall declined.",
    )
    first = radar_pairs.inspect_pair(db, sid, a, b)
    assert first.kind == "incomparable" and "population" in first.text.lower()
    young = paper(db, sid, 21, sample="18 years old")
    older = paper(db, sid, 22, sample="65 years old")
    assert radar_pairs.inspect_pair(db, sid, young, older).kind == "incomparable"
    left = paper(db, sid, 3, sample="40 adults")
    compared = []
    for n, (kwargs, label) in enumerate(
        [
            (dict(sample="80 adults"), "replication"),
            (dict(sample="adults (n=80)"), "replication"),
            (dict(sample="80 adults", finding="Recall declined."), "contradiction"),
            (dict(sample="40 adults", question="Does practice help?"), "incomparable"),
            (dict(sample="40 adults", question=""), "incomparable"),
            (dict(sample="40 adults", finding="Recall did not improve."), "uncertain"),
            (
                dict(sample="40 adults", finding="Recall might have declined."),
                "uncertain",
            ),
            (dict(sample="40 adults", finding="Speed increased."), "incomparable"),
        ],
        4,
    ):
        pair = radar_pairs.inspect_pair(db, sid, left, paper(db, sid, n, **kwargs))
        assert pair.kind == label, kwargs
        compared.append(pair)
    accepted = radar_pairs.judge(db, compared[0], "confirmed")
    monkeypatch.setattr(radar_pairs, "CLASSIFIER_VERSION", "next")
    assert (
        radar_pairs.inspect_pair(db, sid, accepted.first, accepted.second).status
        == "candidate"
    )
    with pytest.raises(ValueError):
        radar_pairs.judge(db, accepted, "dismissed")


async def test_superseded_version_warns_in_read_and_reports(setup, monkeypatch):
    from tldw_chatbook.UI.Watchlists_Modules.radar_details import _read

    db, service, sid, wid, clock = setup
    configure(db, sid, providers=("arxiv",))
    version = 1

    async def fetch(*args):
        raw = dict(shared.PAPER, id=f"2401.00001v{version}", title=f"Version {version}")
        return ProviderPage("arxiv", "agents", "complete", (raw,), 1)

    monkeypatch.setattr(shared.radar, "fetch_page", fetch)
    await shared.check(service, sid)
    report = await generate_briefing(
        db,
        wid,
        chat=Mock(return_value="Conclusion [item 1]"),
        provider="local_llm",
        model="m",
        now=clock[0] + timedelta(hours=1),
    )
    version = 2
    await shared.check(service, sid)
    assert "superseded" in _read(queue(db, clock), sid, 1)[-1]
    assert "superseded" not in _read(queue(db, clock), sid, 2)[-1]
    assert (
        "superseded" in radar_briefing.report_with_warnings(db, report)["body_markdown"]
    )


async def test_budget_block_and_steady_rate_hide_drain(setup):
    db, _, sid, _, clock = setup
    for n in range(1, 5):
        add(db, sid, "Study", n)
    q = queue(db, clock)
    q.enable(sid, "local", "m", tokens=5000, usd=1)
    clock[0] += timedelta(hours=2)
    q.finish(q.claim(), "{}")
    add(db, sid, "Study", 5)
    q.enable(sid, "local", "m", tokens=5000, usd=1)
    assert "arrivals 1" in q.summary(sid) and "drain unknown" in q.summary(sid)
    q.finish(q.claim(), "{}")
    assert "drain 180 min" in q.summary(sid)
    q.enable(sid, "local", "m", tokens=1, usd=1)
    assert not q.claim()
    assert "drain unknown" in q.summary(sid) and "tokens" in q.summary(sid)


async def test_other_provider_receipt_never_overwrites_original_and_replay_is_quiet(
    setup, monkeypatch
):
    db, service, sid, wid, clock = setup
    abstract = "Study"

    async def fetch(profile, provider, window):
        raw = dict(shared.PAPER, abstract=abstract)
        return ProviderPage(provider, "q", "complete", (raw,), 1)

    monkeypatch.setattr(shared.radar, "fetch_page", fetch)
    await shared.check(service, sid)
    abstract = "New study"
    run = await shared.check(service, sid)
    assert run["stats"]["items_ingested"] == 1
    assert (await shared.check(service, sid))["stats"]["items_ingested"] == 0
    rows = db.conn.execute(
        "SELECT DISTINCT change_item FROM radar_evidence WHERE change_item IS NOT NULL"
    ).fetchall()
    assert len(rows) == 1
    assert len(db.get_reader_items_page(watchlist_id=wid).items) == 2


async def test_reopened_merged_passages_resolve_only_at_bound_version(setup):
    db, _, sid, wid, _ = setup
    a, b = paper(db, sid, 1), paper(db, sid, 2, finding="Recall declined.")
    with db.transaction() as conn:
        conn.execute(
            "UPDATE radar_aliases SET work_id=(SELECT min(work_id) FROM radar_aliases)"
        )
        conn.execute("UPDATE radar_observations SET version='3'")
    report = await generate_briefing(
        db,
        wid,
        chat=Mock(return_value=f"Invented result [item {a}]"),
        provider="local_llm",
        model="m",
        now=datetime(2026, 9, 2, tzinfo=UTC),
    )
    stored = report["body_markdown"]
    assert "Unverified model interpretation" in stored and "Invented result" in stored
    assert "Recall improved." not in stored and "Recall declined." not in stored
    with closing(SubscriptionsDB(db.db_path_str)) as live:

        def reopened():
            row = live.get_briefing(report["id"])
            assert row["body_markdown"] == stored
            return radar_briefing.report_with_warnings(live, row)["body_markdown"]

        body = reopened()
        assert (
            "Exact quotations" in body
            and "Invented" not in body.split("Exact quotations")[-1]
        )
        assert "Recall improved." in body and "Recall declined." in body
        assert "v3" in body and "abstract [" in body
        with live.transaction() as conn:
            conn.execute(
                "UPDATE subscription_items SET content='other' WHERE id=?", (a,)
            )
        changed = reopened()
        assert "Recall improved." not in changed and "Recall declined." in changed
        assert f"[item {a}] · Verification unavailable" in changed
        with live.transaction() as conn:
            conn.execute("DELETE FROM watchlist_sources WHERE watchlist_id=?", (wid,))
        assert "Recall declined." not in reopened()
        live.delete_subscription(sid)
        assert f"[item {b}] · Verification unavailable" in reopened()
