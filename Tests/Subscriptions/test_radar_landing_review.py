"""Regressions from the pre-landing review (TASK-48216)."""

import json
from datetime import UTC, date, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import Mock
from xml.etree import ElementTree

import pytest

from Tests.Subscriptions import test_radar_collection as shared
from Tests.Subscriptions.test_radar_insights import add
from Tests.Subscriptions.test_radar_review import correction, paper
from Tests.Subscriptions.test_radar_revisions import queue
from tldw_chatbook.DB.research_radar import RadarStore
from tldw_chatbook.DB.Subscriptions_DB import SubscriptionsDB
from tldw_chatbook.Research_Interop import academic_providers
from tldw_chatbook.Research_Interop.radar import (
    ProviderPage,
    Publication,
    RadarProfile,
    _plain,
    preview_pages,
)
from tldw_chatbook.runtime_policy.enforcement import ServicePolicyEnforcer
from tldw_chatbook.runtime_policy.types import PolicyDeniedError, RuntimeSourceState
from tldw_chatbook.Subscriptions import (
    briefing_cast,
    briefing_keep,
    radar_briefing,
    radar_history,
    radar_pairs,
    radar_ranking,
    radar_trends,
)
from tldw_chatbook.Subscriptions import (
    radar_analysis as analysis,
)
from tldw_chatbook.Subscriptions import (
    radar_collection as collection,
)
from tldw_chatbook.Subscriptions.briefing_service import generate_briefing
from tldw_chatbook.Subscriptions.item_persist import persist_subscription_item
from tldw_chatbook.Subscriptions.radar_cards import unfenced
from tldw_chatbook.Utils.sensitive_llm_logging import llm_retry_count

setup = shared.setup
pytestmark = [pytest.mark.asyncio, pytest.mark.bootstrap_profile]


def configure(db, sid, *, limit=1, **kwargs):
    store = RadarStore(db)
    profile = RadarProfile(query="agents", limit=limit, **kwargs)
    store.edit(sid, store.get(sid).revision, profile, frequency=3600, paused=False)


def worker(db, clock, reply):
    q = queue(db, clock)
    q.pricing = lambda *_: SimpleNamespace(input_per_mtok=1, output_per_mtok=2)
    q.chat = Mock(**{"side_effect" if callable(reply) else "return_value": reply})
    return q


def statuses(db):
    return [
        tuple(row)
        for row in db.conn.execute(
            "SELECT status,attempts FROM radar_jobs ORDER BY item_id"
        )
    ]


async def report(db, wid, reply):
    return await generate_briefing(
        db,
        wid,
        chat=Mock(return_value=reply),
        provider="local_llm",
        model="m",
        now=datetime(2026, 9, 2, tzinfo=UTC),
    )


# --- paid analysis -----------------------------------------------------------


@pytest.mark.parametrize("stopped_at", ["before the claim", "before the charge"])
async def test_the_emergency_stop_holds_paid_analysis(setup, stopped_at):
    from tldw_chatbook import emergency_stop

    db, _, sid, _, clock = setup
    add(db, sid, "Paper", 1)
    q = worker(db, clock, "{}")
    q.enable(sid, "local", "m", tokens=30000, usd=1)
    path = emergency_stop.default_emergency_stop_path()

    def stop():
        emergency_stop.set_emergency_stop(path, reason="spending")

    if stopped_at == "before the claim":
        stop()
    else:
        claim = q.claim

        def claim_then_stop():
            job = claim()
            assert job
            stop()
            return job

        q.claim = claim_then_stop
    await q.step()

    q.chat.assert_not_called()
    assert statuses(db) in ([], [("pending", 0)])
    assert not db.conn.execute("SELECT 1 FROM radar_usage WHERE tokens>0").fetchone()
    assert "blocked by emergency stop" in q.summary(sid)

    emergency_stop.clear_emergency_stop(path)
    q.__dict__.pop("claim", None)
    await q.step()
    q.chat.assert_called_once()


async def test_failed_jobs_survive_disable_and_retry(setup):
    db, _, sid, _, clock = setup
    add(db, sid, "Paper", 1)

    def outage(**_):
        raise RuntimeError("503")

    q = worker(db, clock, outage)
    q.enable(sid, "local", "m", tokens=30000, usd=1)
    for _ in range(3):
        await q.step()
        clock[0] += timedelta(hours=1)
    assert statuses(db) == [("failed", 3)]
    q.disable(sid)
    q.enable(sid, "local", "m", tokens=30000, usd=1)
    q.retry(sid)
    assert statuses(db) == [("pending", 0)]


async def test_fenced_reply_is_kept_and_only_whole_fences_are_removed(setup):
    db, _, sid, _, clock = setup
    add(db, sid, "Paper", 1)
    q = worker(db, clock, '```json\n{"findings": null}\n```')
    q.enable(sid, "local", "m", tokens=30000, usd=1)
    await q.step()
    assert statuses(db) == [("done", 1)]
    for raw in ("{}", "```json\n{}", "Note\n```\n{}\n```"):
        assert unfenced(raw) == raw


async def test_malformed_replies_stop_a_source_until_enabled_again(setup):
    db, _, sid, _, clock = setup
    for number in range(5):
        add(db, sid, f"Paper {number}", number)
    q = worker(db, clock, "")
    q.enable(sid, "local", "m", tokens=1_000_000, usd=1)
    for _ in range(6):
        await q.step()
        clock[0] += timedelta(minutes=1)
    assert q.chat.call_count == analysis.UNUSABLE_LIMIT
    assert "stopped after 3 malformed" in q.summary(sid)
    q.chat.return_value = "{}"
    q.enable(sid, "local", "m", tokens=1_000_000, usd=1)
    for _ in range(2):
        await q.step()
        clock[0] += timedelta(minutes=1)
    assert [s for s, _ in statuses(db)].count("done") == 2
    assert "stopped" not in q.summary(sid)


async def test_always_reasoning_model_gets_and_reserves_a_larger_reply(setup):
    db, _, sid, _, clock = setup
    add(db, sid, "Paper", 1)
    ordinary = worker(db, clock, "{}")
    ordinary.enable(sid, "local", "m", tokens=30000, usd=1)
    small = ordinary.claim()["reservation"][0]
    with db.transaction() as conn:
        conn.execute("DELETE FROM radar_jobs")
    q = worker(db, clock, "{}")
    q.route = lambda: SimpleNamespace(
        ready=True, endpoint="deepseek", model="deepseek-reasoner"
    )
    q.enable(sid, "deepseek", "deepseek-reasoner", tokens=30000, usd=1)
    await q.step()
    assert q.chat.call_args.kwargs["max_tokens"] == analysis.REASONING_OUTPUT
    spent = db.conn.execute("SELECT tokens FROM radar_usage").fetchone()[0]
    assert spent - small == analysis.REASONING_OUTPUT - analysis.OUTPUT


async def test_one_charge_sends_one_request(setup):
    db, _, sid, _, clock = setup
    add(db, sid, "Paper", 1)
    retries = []

    def chat(**_):
        retries.append(llm_retry_count(3))
        return "{}"

    q = worker(db, clock, chat)
    q.enable(sid, "local", "m", tokens=30000, usd=1)
    await q.step()
    assert retries == [0] and llm_retry_count(3) == 3


async def test_exhausted_budget_does_not_rewrite_the_backlog(setup):
    db, _, sid, _, clock = setup
    for number in range(4):
        add(db, sid, f"Paper {number}", number)
    q = worker(db, clock, "{}")
    q.enable(sid, "local", "m", tokens=1, usd=1)
    assert q.claim() is None
    assert {s for s, _ in statuses(db)} == {"tokens"}
    before = db.conn.total_changes
    assert q.claim() is None
    assert db.conn.total_changes == before


async def test_clock_correction_does_not_stall_the_queue(setup):
    db, _, sid, _, clock = setup
    add(db, sid, "Paper", 1)
    q = worker(db, clock, "{}")
    clock[0] += timedelta(days=400)
    q.enable(sid, "local", "m", tokens=30000, usd=1)
    assert q.claim()
    clock[0] -= timedelta(days=400)
    assert q.claim()


async def test_retry_names_an_inactive_watch(setup):
    db, _, sid, _, clock = setup
    with db.transaction() as conn:
        conn.execute("UPDATE subscriptions SET is_paused=1 WHERE id=?", (sid,))
    with pytest.raises(analysis.WatchInactive):
        queue(db, clock).retry(sid)


# --- notices and reports -----------------------------------------------------


async def test_notice_from_one_watch_reaches_the_paper_in_another(setup):
    db, _, sid, wid, _ = setup
    other = collection.save_watch(
        db,
        "Other",
        collection.RadarProfile(query="sleep"),
        watchlist_id=wid,
        frequency=3600,
    )
    first = add(db, sid, "Paper", 1)
    second = add(db, other, "Paper", 1)
    unrelated = add(db, other, "Another paper", 2)
    correction(db, sid, first, 1)
    assert set(radar_history.notices_for(db, [first, second, unrelated])) == {
        first,
        second,
    }
    ranked = {row.item_id: row.reason for row in radar_ranking.rank(db, other)}
    assert ranked[second].startswith("Notice: correction")
    assert "Notice" not in ranked[unrelated]


async def test_only_cited_papers_are_recorded_as_cited(setup):
    db, _, sid, wid, _ = setup
    cited, other = paper(db, sid, 1), paper(db, sid, 2)
    await report(db, wid, f"One matters. [item {cited}]")
    rows = dict(db.conn.execute("SELECT item_id,cited FROM briefing_items").fetchall())
    assert rows == {cited: 1, other: 0}


async def test_feed_report_stays_readable_beside_an_incomplete_watch(setup):
    db, _, _, wid, _ = setup
    with db.transaction() as conn:
        feed = conn.execute(
            "INSERT INTO subscriptions(name,type,source,is_active)"
            " VALUES('Feed','rss','https://f.example/x',1) RETURNING id"
        ).fetchone()[0]
        conn.execute(
            "INSERT INTO watchlist_sources(watchlist_id,subscription_id) VALUES(?,?)",
            (wid, feed),
        )
        item = persist_subscription_item(
            conn,
            feed,
            dict(
                title="News",
                content="Body",
                url="https://f.example/1",
                content_hash="n1",
                content_kind="article",
                content_format="text",
            ),
            None,
            "2026-09-01T12:00:00+00:00",
        )
    body = (await report(db, wid, f"# Head\n\n**bold** [item {item}]"))["body_markdown"]
    assert body.startswith("# Head\n\n**bold**") and "Coverage incomplete" in body


async def test_later_retraction_travels_with_the_report(setup, tmp_path):
    from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
    from tldw_chatbook.Tools.watchlists_tool_service import WatchlistsToolService

    db, _, sid, wid, _ = setup
    item = paper(db, sid, 1)
    row = await report(db, wid, f"Recall improved. [item {item}]")
    raw = db.get_briefing(row["id"])["body_markdown"]
    assert (
        radar_briefing.with_warning(db, db.get_briefing(row["id"]))["body_markdown"]
        == raw
    )
    notes = CharactersRAGDB(str(tmp_path / "notes.db"), client_id="keep")
    try:
        early = briefing_keep.keep_briefing(db, notes, row["id"], origin="manual")
        correction(db, sid, item, 1)
        # Keeping again after the notice matches the earlier copy.
        again = briefing_keep.keep_briefing(db, notes, row["id"], origin="manual")
        assert again["kept_id"] == early["kept_id"]
        kept = notes.get_kept_briefing(early["kept_id"])
        assert kept["body_markdown"] == raw
        cast = briefing_cast._start_cast_from_text(notes, db, early["kept_id"], None)
        assert cast[0].startswith("**Historical report") and "correction" in cast[0]
        notes.delete_kept_briefing(early["kept_id"])
        late = briefing_keep.keep_briefing(db, notes, row["id"], origin="manual")
        body = notes.get_kept_briefing(late["kept_id"])["body_markdown"]
        assert body.startswith("**Historical report") and body.endswith(raw)
        assert radar_briefing.same_report(
            db.get_briefing(row["id"]), dict(body_markdown=body)
        )
    finally:
        notes.close_connection()
    tool = WatchlistsToolService(
        db_resolver=lambda: db, runtime_source_loader=lambda: "local"
    )
    assert (
        "correction"
        in json.dumps(
            tool.get_briefing({"briefing_id": f"local:briefing:{row['id']}"})
        ).lower()
    )


# --- collection --------------------------------------------------------------


def record(number, day="2026-12-09"):
    return dict(
        id=f"https://openalex.org/W{number}",
        title=f"Paper {number}",
        doi=f"10.1234/{number}",
        url=f"https://example.org/{number}",
        abstract="Study",
        published_date=day,
    )


def paged(total, calls, limit=2):
    """Serve distinct records whose total grows by one each day, as an index does."""

    async def fetch(profile, provider, window):
        count = total()
        calls.append((window.page, window.start, window.end))
        start = (window.page - 1) * limit
        rows = tuple(
            record(1000 * window.end.toordinal() + n, window.end.isoformat())
            for n in range(start, min(count, start + limit))
        )
        done = start + len(rows) == count
        return ProviderPage(
            provider, "q", "complete" if done else "truncated", rows, count
        )

    return fetch


async def test_one_check_reads_every_page_of_a_window(setup, monkeypatch):
    db, service, sid, _, _ = setup
    configure(db, sid, providers=("openalex",), limit=2)
    calls = []
    monkeypatch.setattr(collection, "PAGES_PER_CHECK", 10)
    monkeypatch.setattr(collection, "fetch_page", paged(lambda: 7, calls))
    stats = (await shared.check(service, sid))["stats"]
    assert [c[0] for c in calls] == [1, 2, 3, 4]
    lane = stats["radar"]["openalex"]
    assert lane["state"] == "complete" and lane["count"] == 7
    assert stats["items_ingested"] == 7 and not stats["incomplete"]


async def test_moving_totals_cannot_hold_a_window_open_forever(setup, monkeypatch):
    db, service, sid, _, clock = setup
    configure(db, sid, providers=("openalex",), limit=2)
    calls, first = [], clock[0].date()

    def total():
        # Three pages for a week, one for a single day. It moves every check.
        width = (calls[-1][2] - calls[-1][1]).days + 1 if calls else 7
        return 2 if width <= 2 else 5 + (clock[0].date() - first).days

    monkeypatch.setattr(collection, "fetch_page", paged(total, calls))
    for _ in range(12):
        lane = (await shared.check(service, sid))["stats"]["radar"]["openalex"]
        clock[0] += timedelta(days=1)
    assert lane["through"] and date.fromisoformat(lane["through"]) > first - timedelta(
        7
    )


async def test_narrowed_window_still_passes_the_last_complete_date():
    window = collection.Window(
        start=date(2026, 12, 1), end=date(2026, 12, 9), through=date(2026, 12, 8)
    )
    window.narrow()
    assert window.end == date(2026, 12, 9)
    window.through = None
    window.narrow()
    assert window.end == date(2026, 12, 5)


async def test_permanently_invalid_record_is_skipped_after_three_checks(
    setup, monkeypatch
):
    db, service, sid, _, clock = setup
    configure(db, sid, providers=("crossref",), limit=5)
    raw = [
        {
            "DOI": doi,
            "title": ["Study"],
            "deposited": {"date-time": "2026-12-09T00:00:00Z"},
        }
        for doi in ("10.1234/good", "10.1234/a b")
    ]
    payload = {"message": {"total-results": 2, "items": raw}}
    monkeypatch.setattr(academic_providers, "_request_with_retries", Mock())
    monkeypatch.setattr(academic_providers, "_json_or_error", lambda *_: payload)
    states = []
    for _ in range(4):
        result = await shared.check(service, sid)
        states.append(result["stats"]["radar"]["crossref"]["state"])
        clock[0] += timedelta(hours=1)
    assert states == ["invalid_record"] * 3 + ["complete"]
    assert result["stats"]["items_ingested"] == 1 and result["stats"]["incomplete"]
    assert "records skipped: 1" in collection.run_detail(result["stats"])
    assert collection.coverage_by_source(db)[sid].state == "incomplete"


async def test_subdivided_doi_prefix_is_valid():
    assert Publication.normalize_doi("10.1000.10/123") == "10.1000.10/123"


async def test_check_with_nothing_to_request_waits_for_the_next_interval(
    setup, monkeypatch
):
    db, service, sid, _, clock = setup
    configure(db, sid, providers=("arxiv",))
    fetch = Mock()

    async def limited(profile, provider, window):
        fetch()
        return ProviderPage(
            provider, "q", "failed", reason="rate_limited", retry_after="21600"
        )

    monkeypatch.setattr(collection, "fetch_page", limited)
    await shared.check(service, sid)

    def last():
        return db.get_subscription(sid)["last_checked"]

    def set_last(moment):
        with db.transaction() as conn:
            conn.execute(
                "UPDATE subscriptions SET last_checked=? WHERE id=?",
                (moment.isoformat(), sid),
            )

    set_last(clock[0])
    clock[0] += timedelta(minutes=5)
    await shared.check(service, sid)
    assert datetime.fromisoformat(last()) == clock[0] - timedelta(minutes=5)
    clock[0] += timedelta(hours=1)
    await shared.check(service, sid)
    assert datetime.fromisoformat(last()) == clock[0]
    clock[0] += timedelta(hours=1)
    service.radar_policy.require_allowed.side_effect = PermissionError
    clock[0] += timedelta(hours=6)
    await shared.check(service, sid)
    assert datetime.fromisoformat(last()) == clock[0]
    assert fetch.call_count == 1


async def test_unchanged_paper_keeps_first_and_latest_receipt(setup, monkeypatch):
    db, service, sid, _, clock = setup
    configure(db, sid, providers=("openalex",))
    row = record(1)

    async def fetch(profile, provider, window):
        return ProviderPage(provider, "q", "complete", (row,), 1)

    monkeypatch.setattr(collection, "fetch_page", fetch)

    async def times():
        await shared.check(service, sid)
        clock[0] += timedelta(hours=1)
        return [
            r[0]
            for r in db.conn.execute(
                "SELECT retrieved FROM radar_evidence ORDER BY run_id"
            )
        ]

    seen = [await times() for _ in range(4)][-1]
    assert len(seen) == 2 and seen[1] > seen[0]
    row["abstract"] = "Changed study."
    assert len(await times()) == 3
    assert "revised" in str(radar_history.history(db, 1)).lower() or any(
        r["kind"] == "revision" for r in radar_history.history(db, 1)
    )


# --- merge-gate review -------------------------------------------------------


async def test_real_policy_denial_waits_without_pausing_the_watch(setup):
    db, service, sid, _, clock = setup
    state = RuntimeSourceState(active_source="server")
    service.radar_policy = ServicePolicyEnforcer(state_provider=lambda: state)
    with pytest.raises(PolicyDeniedError):
        service.radar_policy.require_allowed(
            action_id="research.search.providers.launch.local"
        )
    for _ in range(12):
        assert (await shared.check(service, sid))["status"] == "failed"
        clock[0] += timedelta(hours=1)
    row = db.get_subscription(sid)
    assert not row["is_paused"] and not row["consecutive_failures"]


def crossref(monkeypatch, *records):
    payload = {"message": {"total-results": len(records), "items": list(records)}}
    monkeypatch.setattr(academic_providers, "_request_with_retries", Mock())
    monkeypatch.setattr(academic_providers, "_json_or_error", lambda *_: payload)


def deposit(doi, **fields):
    when = {"date-time": "2026-12-09T00:00:00Z"}
    return {"DOI": doi, "title": ["Study"], "deposited": when, **fields}


@pytest.mark.parametrize("broken", [{"issued": "2026"}, {"abstract": 7}])
async def test_skipped_record_does_not_block_the_next_window(
    setup, monkeypatch, broken
):
    db, service, sid, _, clock = setup
    configure(db, sid, providers=("crossref",), limit=5, overlap_days=7)
    crossref(monkeypatch, deposit("10.1234/good"), deposit("10.1234/bad", **broken))
    states = []
    for _ in range(6):
        result = await shared.check(service, sid)
        states.append(result["stats"]["radar"]["crossref"]["state"])
        clock[0] += timedelta(days=1)
    assert states == ["invalid_record"] * 3 + ["stale"] + ["complete"] * 2
    # The record left the results, so the next window is strict again.
    crossref(monkeypatch, deposit("10.1234/good"))
    for _ in range(2):
        result = await shared.check(service, sid)
        clock[0] += timedelta(days=1)
    crossref(monkeypatch, deposit("10.1234/a b"), deposit("10.1234/good"))
    result = await shared.check(service, sid)
    assert result["stats"]["radar"]["crossref"]["state"] == "invalid_record"


async def test_new_page_size_keeps_completed_dates(setup, monkeypatch):
    db, service, sid, _, clock = setup
    configure(db, sid, providers=("openalex",), limit=2)
    calls = []
    monkeypatch.setattr(collection, "fetch_page", paged(lambda: 5, calls))
    monkeypatch.setattr(collection, "PAGES_PER_CHECK", 10)
    await shared.check(service, sid)
    done = clock[0].date()
    monkeypatch.setattr(collection, "PAGES_PER_CHECK", 1)
    clock[0] += timedelta(days=30)
    lane = (await shared.check(service, sid))["stats"]["radar"]["openalex"]
    assert lane["state"] == "truncated" and lane["page"] == 2
    configure(db, sid, providers=("openalex",), limit=3)
    monkeypatch.setattr(collection, "fetch_page", paged(lambda: 5, calls, limit=3))
    lane = (await shared.check(service, sid))["stats"]["radar"]["openalex"]
    assert calls[-1][0] == 1 and calls[-1][1] <= done
    assert lane["state"] == "truncated" and lane["through"] == done.isoformat()
    configure(db, sid, providers=("openalex",), limit=3, required=("study",))
    assert not db.conn.execute("SELECT 1 FROM radar_progress").fetchone()


async def test_new_page_size_keeps_the_skipped_record(setup, monkeypatch):
    db, service, sid, _, clock = setup
    scope = dict(providers=("crossref",), overlap_days=7)
    configure(db, sid, limit=5, **scope)
    crossref(monkeypatch, deposit("10.1234/good"), deposit("10.1234/bad", abstract=7))
    for _ in range(4):
        await shared.check(service, sid)
        clock[0] += timedelta(days=1)
    cursor = "SELECT cursor FROM radar_progress WHERE source_id=?"
    finished = db.conn.execute(cursor, (sid,)).fetchone()[0]
    assert collection.Window.model_validate_json(finished).skipped == 1
    configure(db, sid, limit=6, **scope)
    # The finished window still reports the gap, and the next one still skips.
    assert db.conn.execute(cursor, (sid,)).fetchone()[0] == finished
    lane = (await shared.check(service, sid))["stats"]["radar"]["crossref"]
    assert lane["state"] == "complete" and lane["skipped"] == 1
    # An unfinished window starts again without losing its skip.
    with db.transaction() as conn:
        conn.execute(
            "UPDATE radar_progress SET cursor=json_set(cursor,'$.state','truncated',"
            "'$.page',2) WHERE source_id=?",
            (sid,),
        )
    configure(db, sid, limit=7, **scope)
    window = collection.Window.model_validate_json(
        db.conn.execute(cursor, (sid,)).fetchone()[0]
    )
    assert (window.page, window.skipped, window.skip_invalid) == (1, 0, True)


async def test_withheld_report_without_live_sources_is_still_a_radar_report(setup):
    db = setup[0]
    for body in (radar_briefing._WITHHELD, "Ordinary report"):
        row = {"id": 999, "status": "complete", "body_markdown": body + "\n\nRows"}
        (shown,) = radar_briefing.reports_with_warnings(db, [row])
        assert ("_radar_preview_owner" in shown) == (body != "Ordinary report")
        assert shown["body_markdown"] == row["body_markdown"]


async def test_new_page_size_is_not_a_new_trend_scope(setup, monkeypatch):
    db, service, sid, _, _ = setup
    monkeypatch.setattr(collection, "fetch_page", paged(lambda: 1, []))
    for limit in (2, 3):
        configure(db, sid, providers=("openalex",), limit=limit)
        await shared.check(service, sid)
    scopes = db.conn.execute("SELECT scope FROM radar_days").fetchall()
    assert len(scopes) == 1 and scopes[0][0] != "mixed"


async def test_existing_item_lookup_starts_from_the_work(setup):
    db = setup[0]
    plan = [
        row[3]
        for row in db.conn.execute(
            "EXPLAIN QUERY PLAN " + collection._EXISTING_ITEM, (1,) * 7
        )
    ]
    assert "idx_radar_aliases_work (work_id=?)" in plan[0], plan
    assert "source_id=? AND provider=? AND record_id=?" in plan[1], plan


async def test_provider_text_cannot_carry_terminal_escapes(monkeypatch):
    crossref(monkeypatch, deposit("10.1234/x", title=["A\x1b]0;own\x07 study"]))
    (page,) = await preview_pages(
        RadarProfile(query="q", providers=("crossref",)),
        date_window=(date(2026, 12, 9), date(2026, 12, 9)),
    )
    assert page.items[0]["title"] == "A]0;own study"
    assert _plain("Deep\rlearning\x85now\x1b[2J") == "Deep learning now[2J"


async def test_unreadable_journal_doi_is_ignored():
    def entry(text):
        return ElementTree.fromstring(
            f'<e xmlns:a="http://arxiv.org/schemas/atom"><a:doi>{text}</a:doi></e>'
        )

    read = academic_providers._journal_doi
    assert read(entry("10.1016/a 10.1016/b")) is None
    assert read(entry("doi:10.1016/a (to appear)")) is None
    assert read(entry("doi:10.1016/A")) == "10.1016/a"


async def test_reopened_report_keeps_a_comparison_two_watches_share(setup):
    db, _, sid, wid, _ = setup
    other = collection.save_watch(
        db, "Memory", RadarProfile(query="memory"), watchlist_id=wid, frequency=3600
    )
    pairs = []
    for source in (sid, other):
        ids = [
            paper(db, source, n, finding=finding)
            for n, finding in enumerate(("Recall improved.", "Recall declined."), 1)
        ]
        pair = radar_pairs.inspect_pair(db, source, *ids)
        radar_pairs.judge(db, pair, "confirmed")
        pairs.append(ids)
    row = db.get_briefing((await report(db, wid, "Summary"))["id"])
    (reopened,) = radar_briefing.reports_with_warnings(db, [row])
    for first, second in pairs:
        line = f"contradiction · [item {first}] and [item {second}]"
        assert line in row["body_markdown"] and line in reopened["body_markdown"]


async def test_withheld_message_is_not_attributed_to_the_model(setup):
    db, _, sid, wid, _ = setup
    item = paper(db, sid, 1)

    def revise(**_):
        with SubscriptionsDB(db.db_path_str).transaction() as conn:
            conn.execute(
                "UPDATE subscription_items SET content='New' WHERE id=?", (item,)
            )
        return "Invented"

    result = await generate_briefing(
        db,
        wid,
        chat=Mock(side_effect=revise),
        provider="local_llm",
        model="m",
        now=datetime(2026, 9, 2, tzinfo=UTC),
    )
    row = db.get_briefing(result["id"])
    (reopened,) = radar_briefing.reports_with_warnings(db, [row])
    for body in (row["body_markdown"], reopened["body_markdown"]):
        assert "## Generated conclusions withheld" in body
        assert "Model |" not in body and "Invented" not in body


async def test_malformed_stop_uses_finish_order_not_retry_backoff(setup):
    db, _, sid, _, clock = setup
    papers = [add(db, sid, f"Paper {n}", n) for n in range(4)]
    q = worker(db, clock, "x")
    now = q.now()
    with db.transaction() as conn:
        conn.execute(
            "INSERT INTO radar_analysis_settings VALUES(?,'e','m',5000,1,1)", (sid,)
        )
        for n, (status, attempts, finished) in enumerate(
            [("done", 3, now)] + [("unusable", 1, now + n) for n in (1, 2, 3)]
        ):
            conn.execute(
                """INSERT INTO radar_jobs(job_key,source_id,item_id,endpoint,model,
                created,status,attempts,available) VALUES(?,?,?,'e','m',0,?,?,?)""",
                (
                    str(n),
                    sid,
                    papers[n],
                    status,
                    attempts,
                    finished + 60 * 2 ** (attempts - 1),
                ),
            )
        route = dict(source_id=sid, endpoint="e", model="m")
        assert q._malformed_run(conn, route)


async def test_small_counts_carry_no_direction():
    def label(*counts):
        return radar_trends._summary(counts, (5, 5, 5), None, []).split(" · ")[0]

    assert {label(0, 1, 3), label(2, 1, 0), label(1, 0, 1)} == {
        "too few works for a direction"
    }
    assert label(0, 0, 3) == "emerging" and label(5, 4, 1) == "declining"
