"""Recovery, dispatch and snapshot regressions from the Radar closure audit."""

from contextlib import closing
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from Tests.Subscriptions import test_radar_collection as shared
from Tests.Subscriptions.test_radar_final_audit import pages
from Tests.Subscriptions.test_radar_insights import add
from Tests.Subscriptions.test_radar_review import correction, paper
from Tests.Subscriptions.test_radar_revisions import queue
from Tests.Subscriptions.test_radar_windows import configure
from tldw_chatbook.DB.Subscriptions_DB import SubscriptionsDB
from tldw_chatbook.Research_Interop.radar import ProviderPage
from tldw_chatbook.Subscriptions import (
    radar_analysis as analysis,
    radar_briefing as briefing,
    radar_collection as collection,
    radar_history as history,
    radar_review as review,
)
from tldw_chatbook.Subscriptions.local_watchlists_service import LocalWatchlistsService

setup = shared.setup
pytestmark = [pytest.mark.asyncio, pytest.mark.bootstrap_profile]


@pytest.mark.parametrize(
    "damage",
    [
        "{}",
        "private-broken-cursor",
        *[
            collection.Window(
                start=bound,
                end=bound,
                through=bound,
                checked_at="2026-12-10T00:00:00Z",
                seen=["private-continuation"],
            ).model_dump_json()
            for bound in ("0001-01-01", "9999-12-31", "2030-01-01")
        ],
        '{"start":"2026-12-10","end":"2026-12-04","through":"2026-12-10"}',
    ],
)
async def test_damage_isolated_until_bounded_replay_after_restart(
    setup, monkeypatch, damage
):
    db, service, sid, wid, clock = setup
    calls = []
    first = clock[0].date()

    async def fetch(profile, provider, window):
        calls.append((provider, window.page, window.start, window.end))
        records = ()
        if provider == "arxiv":
            records = (dict(shared.PAPER, id="2401.00001v1"),)
        elif window.end > first:
            records = (
                dict(
                    shared.PAPER, id="W2", doi="10.1234/y", url="https://example.org/b"
                ),
            )
        return ProviderPage(provider, "agents", "complete", records, len(records))

    monkeypatch.setattr(collection, "fetch_page", fetch)
    assert (await shared.check(service, sid))["stats"]["items_ingested"] == 1
    with db.transaction() as conn:
        conn.execute(
            "UPDATE radar_progress SET cursor=? WHERE provider='arxiv'", (damage,)
        )
    coverage = collection.coverage_by_source(db)[sid]
    assert coverage.state == "incomplete"
    assert "arxiv incomplete" in coverage.details
    assert "private-" not in coverage.describe(sid)
    calls.clear()
    clock[0] += timedelta(days=1)
    today = clock[0].date()
    run = await shared.check(service, sid)
    assert run["status"] == "completed" and calls == [
        ("openalex", 1, first - timedelta(days=1), today)
    ]
    stats = run["stats"]
    assert stats["incomplete"] and stats["items_ingested"] == 1
    assert stats["radar"]["arxiv"]["through"] is None
    assert stats["radar"]["openalex"]["through"] == today.isoformat()
    detail = collection.run_detail(stats)
    assert "page one" in detail and "unreadable" in detail and damage not in detail
    assert "private-broken-cursor" not in str(stats)
    assert "private-continuation" not in str(stats)
    assert collection.read_coverage(db)[sid] == "incomplete"
    assert "Radar coverage incomplete" in briefing.empty_coverage(db, wid, "auto")
    items = [dict(item_id=1, title="Agent memory", content="Study")]
    briefing.annotate(db, wid, items)
    assert items[0]["coverage_warning"] and "unreadable" in str(
        items[0]["coverage_details"]
    )

    def day(live):
        return tuple(
            live.conn.execute(
                "SELECT complete,backfill FROM radar_days WHERE source_id=? AND day=?",
                (sid, today.isoformat()),
            ).fetchone()
        )

    assert day(db) == (0, 1)
    with closing(SubscriptionsDB(db.db_path_str)) as live:
        policy = Mock()
        reopened = LocalWatchlistsService(db_factory=lambda: live, radar_policy=policy)
        calls.clear()
        policy.require_allowed.return_value = False
        assert (await shared.check(reopened, sid))["status"] == "failed"
        assert not calls and day(live) == (0, 1)
        policy.require_allowed.return_value = True
        retried = await shared.check(reopened, sid)
        assert calls == [("arxiv", 1, today - timedelta(days=6), today)]
        assert retried["stats"]["items_ingested"] == 0
        assert day(live) == (1, 1)
        assert collection.read_coverage(live)[sid] == "complete"
        assert len(live.get_reader_items_page(watchlist_id=wid).items) == 2


def worker(db, clock):
    q = queue(db, clock)
    q.pricing = lambda *_: SimpleNamespace(input_per_mtok=1, output_per_mtok=2)
    q.chat = Mock(return_value='{"inference":"summary"}')
    return q


def usage(db):
    return tuple(
        db.conn.execute(
            "SELECT coalesce(sum(tokens),0),coalesce(sum(usd),0) FROM radar_usage"
        ).fetchone()
    )


@pytest.mark.parametrize("kind", ["retraction", "correction", "superseded"])
async def test_pending_notice_skips_to_healthy_paper(setup, monkeypatch, kind):
    db, service, sid, _, clock = setup
    provider = "arxiv" if kind == "superseded" else "openalex"
    configure(db, sid, providers=(provider,))
    row = dict(
        shared.PAPER,
        id="2401.00001v1" if provider == "arxiv" else "W1",
        title="Blocked paper",
    )
    pages(monkeypatch, {provider: row})
    await shared.check(service, sid)
    q = worker(db, clock)
    q.enable(sid, "local", "m", tokens=30000, usd=1)
    if kind == "superseded":
        row.update(id="2401.00001v2", title="Healthy paper")
        await shared.check(service, sid)
    else:
        if kind == "retraction":
            row.update(retracted=True)
            await shared.check(service, sid)
        else:
            correction(db, sid, 1, "x")
        add(db, sid, "Healthy paper", 2)
    assert kind in str(history.notices_for(db, [1]))
    await q.step()
    assert q.chat.call_count == 1 and "Healthy paper" in str(q.chat.call_args)
    assert "Blocked paper" not in str(q.chat.call_args)
    spent = usage(db)
    assert all(spent) and "pending 0" in q.summary(sid)
    await q.step()
    assert q.chat.call_count == 1 and usage(db) == spent
    assert not analysis.ready_cards(db, [1]) and not q.results(1)


@pytest.mark.parametrize("sent", [False, True])
async def test_notice_during_worker_only_charges_dispatched_requests(setup, sent):
    db, _, sid, _, clock = setup
    item = add(db, sid, "Paper", 1)
    q = worker(db, clock)
    q.enable(sid, "local", "m", tokens=30000, usd=1)

    def notify(**kwargs):
        correction(db, sid, item, 1)
        return '{"inference":"obsolete"}' if sent else True

    if sent:
        q.chat.side_effect = notify
    else:
        q.policy.require_allowed.side_effect = notify
    await q.step()
    assert q.chat.call_count == int(sent)
    assert "correction" in str(history.notices_for(db, [item]))
    assert not analysis.ready_cards(db, [item]) and "completions 0/hour" in q.summary(
        sid
    )
    assert not q.claim()
    row = db.conn.execute(
        "SELECT attempts,lease FROM radar_jobs WHERE item_id=?", (item,)
    ).fetchone()
    assert tuple(row) == (int(sent), None)
    assert all(usage(db)) if sent else usage(db) == (0, 0)


async def test_blocked_rows_do_not_consume_admission_slots(setup, monkeypatch):
    db, _, sid, _, clock = setup
    monkeypatch.setattr(analysis, "ADMISSION_LIMIT", 1)
    q = worker(db, clock)
    q.enable(sid, "local", "m", tokens=30000, usd=1)
    blocked = add(db, sid, "Blocked", 1)
    correction(db, sid, blocked, 1)
    healthy = add(db, sid, "Healthy", 2)
    await q.step()
    assert set(analysis.ready_cards(db, [blocked, healthy])) == {healthy}
    assert db.conn.execute("SELECT count(*) FROM radar_jobs").fetchone()[0] == 1
    with db.transaction() as conn:
        conn.execute(
            "UPDATE subscription_items SET content='Changed' WHERE id=?", (healthy,)
        )
    assert not q.claim() and "stale 1" in q.summary(sid)
    q.enable(sid, "local", "m", tokens=30000, usd=1, approve_changes=True)
    assert q.claim()["item_id"] == healthy


@pytest.mark.parametrize("count", [1, 3])
@pytest.mark.parametrize("view", ["briefing", "library"])
async def test_one_notice_read_per_selection_and_fresh_on_next_read(setup, count, view):
    db, _, sid, wid, _ = setup
    items = [paper(db, sid, n) for n in range(1, count + 1)]

    def resolve():
        queries = []
        db.conn.set_trace_callback(queries.append)
        try:
            if view == "briefing":
                rows = [
                    dict(item_id=i, title="Study", content="Evidence") for i in items
                ]
                with db.artifact_read_snapshot():
                    briefing.annotate(db, wid, rows)
                result = [
                    (bool(row.get("card")), str(row.get("editorial", "")))
                    for row in rows
                ]
            else:
                result = [
                    (bool(p.card), str(p.notices))
                    for p in review.papers_for(db, sid, items)
                ]
        finally:
            db.conn.set_trace_callback(None)
        assert sum("selected(id,original)" in sql for sql in queries) == 1
        return result

    assert all(ready for ready, _ in resolve())
    correction(db, sid, items[0], 1)
    changed = resolve()
    assert not changed[0][0] and "correction" in changed[0][1]
    assert all(ready for ready, _ in changed[1:])
