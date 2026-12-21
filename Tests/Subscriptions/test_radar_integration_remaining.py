"""Coverage, pair and history regressions from the Radar integration audit."""

from contextlib import closing, contextmanager
from datetime import timedelta
from itertools import combinations

import pytest

from Tests.Subscriptions import test_radar_collection as shared
from Tests.Subscriptions.test_radar_insights import add
from Tests.Subscriptions.test_radar_review import correction, paper
from Tests.Subscriptions.test_radar_revisions import queue
from tldw_chatbook.DB.Subscriptions_DB import SubscriptionsDB
from tldw_chatbook.Research_Interop.radar import ProviderPage, RadarProfile
from tldw_chatbook.Subscriptions import radar_collection as collection
from tldw_chatbook.Subscriptions import radar_pairs as pairs
from tldw_chatbook.Subscriptions import radar_review as review
from tldw_chatbook.UI.Watchlists_Modules import radar_details

setup = shared.setup
pytestmark = [pytest.mark.bootstrap_profile, pytest.mark.asyncio]


async def test_clock_rollback_preserves_proven_receipts_until_caught_up(
    setup, monkeypatch
):
    db, service, sid, _, clock = setup
    calls = []

    async def fetch(profile, provider, window):
        calls.append((provider, window.start, window.end))
        return ProviderPage(provider, "agents", "complete", (), 0)

    def receipts():
        return dict(db.conn.execute("SELECT provider,cursor FROM radar_progress"))

    monkeypatch.setattr(collection, "fetch_page", fetch)
    assert (await shared.check(service, sid))["status"] == "completed"
    saved = receipts()
    proven = clock[0].date()
    clock[0] -= timedelta(hours=1)
    calls.clear()
    assert collection.read_coverage(db)[sid] == "incomplete"
    run = await shared.check(service, sid)
    assert not calls and receipts() == saved
    assert run["stats"]["incomplete"]
    clock[0] += timedelta(hours=25)
    await shared.check(service, sid)
    assert sorted(calls) == [
        (name, proven - timedelta(days=1), clock[0].date()) for name in sorted(saved)
    ]


async def test_receipt_cannot_prove_tomorrow_before_the_clock_moves(setup):
    db, _, sid, _, clock = setup
    now = clock[0]
    tomorrow = now.date() + timedelta(days=1)
    forged = collection.Window(
        start=now.date(), end=tomorrow, through=tomorrow, checked_at=now
    )
    with db.transaction() as conn:
        conn.execute(
            "INSERT INTO radar_progress VALUES(?,?,?)",
            (sid, "arxiv", forged.model_dump_json()),
        )
    # Catching up to the bad date must not turn an impossible receipt into proof.
    clock[0] += timedelta(days=1)
    assert "arxiv incomplete" in collection.coverage_by_source(db)[sid].details


@contextmanager
def trace(db):
    statements = []
    db.conn.set_trace_callback(statements.append)
    try:
        yield statements
    finally:
        db.conn.set_trace_callback(None)


def check_queries(statements, batches, count):
    assert sum("selected(id,original)" in sql for sql in statements) == batches
    assert sum("FROM radar_jobs j" in sql for sql in statements) == batches
    assert (
        sum("i.extracted_data,o.provider,o.version" in sql for sql in statements)
        == count
    )


@pytest.mark.parametrize("size", [0, 1, 6])
async def test_pair_reads_scale_with_distinct_papers(setup, size):
    db, _, sid, _, _ = setup
    items = [paper(db, sid, n) for n in range(1, 5)]
    expected = []
    for i, (a, b) in enumerate(list(combinations(items, 2))[:size]):
        pair = pairs.inspect_pair(db, sid, a, b)
        if i % 3:
            pair = pairs.judge(db, pair, "confirmed" if i % 3 == 1 else "dismissed")
        expected.append(pair)
    with trace(db) as sql:
        assert pairs.current_pairs(db, items[::-1]) == expected
    check_queries(sql, int(bool(size)), {0: 0, 1: 2, 6: 4}[size])
    correction(db, sid, items[0], 1)
    assert pairs.current_pairs(db, items) == [
        p for p in expected if p.first != items[0]
    ]


async def test_pair_batches_preserve_source_order_and_skip_only_missing_papers(setup):
    db, _, sid, wid, _ = setup
    other = collection.save_watch(
        db, "Other", RadarProfile(query="agents"), watchlist_id=wid, frequency=3600
    )
    a = paper(db, sid, 1)
    b, c = (paper(db, other, n) for n in (2, 3))
    more = [paper(db, sid, n) for n in range(4, 4 + review.MAX_SELECTED)]
    items = [a, b, c, *more]
    expected = [pairs.inspect_pair(db, sid, a, item) for item in more]
    second = pairs.inspect_pair(db, other, b, c)
    last = pairs.inspect_pair(db, sid, more[0], more[-1])
    with trace(db) as sql:
        assert pairs.current_pairs(db, items) == [*expected, second, last]
    check_queries(sql, 3, len(items))
    with pytest.raises(ValueError):
        review.papers_for(db, sid, [a, *more])
    with db.transaction() as conn:
        conn.execute("DELETE FROM radar_observations WHERE item_id=?", (a,))
    assert pairs.current_pairs(db, items) == [second, last]


async def test_history_looks_up_notices_once_per_item_and_owner(setup):
    db, _, sid, _, clock = setup
    item = paper(db, sid, 1)
    plain = add(db, sid, "No model", 2)
    q = queue(db, clock)
    for selected in (item, plain, item):
        with trace(db) as sql:
            _, earlier, card, _, receipt = radar_details._read(q, sid, selected)
        assert (card is not None) == (selected == item)
        assert not earlier and "Editorial warning" not in receipt
        assert sum("selected(id,original)" in stmt for stmt in sql) == 1
        assert not db.conn.in_transaction
    with closing(SubscriptionsDB(":memory:")) as other:
        db.conn.backup(other.conn)
        correction(other, sid, item, 1)
        assert radar_details._read(queue(other, clock), sid, item)[2] is None
        assert radar_details._read(q, sid, item)[2]


@pytest.mark.parametrize("kind", ["correction", "retraction"])
async def test_history_notice_arriving_mid_read_applies_on_reopen(
    setup, monkeypatch, kind
):
    db, _, sid, _, clock = setup
    item = paper(db, sid, 1)
    q = queue(db, clock)
    history = radar_details.history
    with closing(SubscriptionsDB(db.db_path_str)) as writer:

        def publish(*args):
            records = history(*args)
            with writer.transaction() as conn:
                correction(writer, sid, item, 1)
                conn.execute("UPDATE radar_events SET kind=?", (kind,))
            return records

        with monkeypatch.context() as patch, trace(db) as sql:
            patch.setattr(radar_details, "history", publish)
            records, earlier, card, _, receipt = radar_details._read(q, sid, item)
    assert card and not earlier and "Editorial warning" not in receipt
    assert all(row["kind"] != kind for row in records)
    assert sum("selected(id,original)" in stmt for stmt in sql) == 1
    records, earlier, card, _, receipt = radar_details._read(q, sid, item)
    assert any(row["kind"] == kind for row in records)
    assert not card and kind in receipt and "Earlier findings withheld" in receipt
    assert "Recall improved." in earlier
    assert not db.conn.in_transaction
