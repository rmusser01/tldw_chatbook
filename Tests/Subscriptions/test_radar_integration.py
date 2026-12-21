"""Regression tests for final Radar admission and coherent paper reads."""

import asyncio
from contextlib import closing, contextmanager
from datetime import timedelta
from unittest.mock import AsyncMock

import pytest

from Tests.Subscriptions import test_radar_collection as shared
from Tests.Subscriptions.test_radar_closure_recovery import usage, worker
from Tests.Subscriptions.test_radar_insights import add
from Tests.Subscriptions.test_radar_review import (
    REF,
    correction,
    library as review_library,
    paper,
)
from tldw_chatbook.DB.Subscriptions_DB import SubscriptionsDB
from tldw_chatbook.Scheduling.scheduler import loop
from tldw_chatbook.Subscriptions import radar_analysis as analysis
from tldw_chatbook.Subscriptions import radar_execution as execution
from tldw_chatbook.Subscriptions import radar_review as review

setup = shared.setup
library = review_library
pytestmark = [pytest.mark.bootstrap_profile, pytest.mark.asyncio]


def _job(db):
    return tuple(
        db.conn.execute("SELECT status, attempts, lease FROM radar_jobs").fetchone()
    )


def _enable(q, source, tokens=30_000, usd=1.0):
    q.enable(source, "local", "m", tokens=tokens, usd=usd)


@pytest.mark.parametrize("tokens,usd", [(1, 1.0), (30_000, 0.000001)])
async def test_lower_limit_after_claim_blocks_until_reauthorized(setup, tokens, usd):
    db, _, sid, _, clock = setup
    add(db, sid, "Paper", 1)
    q = worker(db, clock)
    _enable(q, sid)

    def lower(**kwargs):
        _enable(q, sid, tokens, usd)
        return True

    q.policy.require_allowed.side_effect = lower
    await q.step()
    assert q.chat.call_count == 0
    assert _job(db)[1:] == (0, None)
    assert usage(db) == (0, 0)
    q.policy.require_allowed.side_effect = None
    _enable(q, sid)
    await q.step()
    await q.step()
    assert q.chat.call_count == 1
    assert _job(db) == ("done", 1, None)
    assert all(usage(db))


@pytest.mark.parametrize("asynchronous", [False, True])
async def test_final_restore_denial_never_spends_an_attempt(
    setup, monkeypatch, asynchronous
):
    db, _, sid, _, clock = setup
    add(db, sid, "Paper", 1)
    q = worker(db, clock)
    if asynchronous:
        q.chat = AsyncMock(return_value="{}")
    _enable(q, sid)

    @contextmanager
    def denied(*args):
        yield False

    with monkeypatch.context() as patch:
        patch.setattr(loop if asynchronous else execution, "execution_scope", denied)
        await q.step()
    assert q.chat.call_count == 0
    assert usage(db) == (0, 0)
    assert _job(db) == ("pending", 0, None)
    await q.step()
    assert q.chat.call_count == 1
    assert _job(db) == ("done", 1, None)
    assert all(usage(db))


@pytest.mark.parametrize("reenable", [False, True])
async def test_disable_revokes_unsent_lease_even_when_reenabled(setup, reenable):
    db, _, sid, _, clock = setup
    add(db, sid, "Paper", 1)
    q = worker(db, clock)
    _enable(q, sid)

    def revoke(**kwargs):
        q.disable(sid)
        if reenable:
            _enable(q, sid)
        return True

    q.policy.require_allowed.side_effect = revoke
    await q.step()
    assert q.chat.call_count == 0
    assert usage(db) == (0, 0)
    assert _job(db) == ("pending" if reenable else "cancelled", 0, None)
    q.policy.require_allowed.side_effect = None
    await q.step()
    assert q.chat.call_count == int(reenable)


@pytest.mark.parametrize("asynchronous", [False, True])
async def test_limit_change_inside_invocation_or_provider_error_stays_billed(
    setup, asynchronous
):
    db, _, sid, _, clock = setup
    add(db, sid, "Paper", 1)
    q = worker(db, clock)
    _enable(q, sid)
    seen = []

    def sent(**kwargs):
        seen.append(usage(db))
        _enable(q, sid, tokens=1)
        raise PermissionError("provider refused after invocation")

    if asynchronous:
        q.chat = AsyncMock(side_effect=sent)
    else:
        q.chat.side_effect = sent
    await q.step()
    assert len(seen) == 1 and all(seen[0])
    assert usage(db) == seen[0]
    assert _job(db) == ("retry", 1, None)


@pytest.mark.parametrize("asynchronous", [False, True])
async def test_final_gate_counts_prior_spend_and_allows_exact_total(
    setup, monkeypatch, asynchronous
):
    db, _, sid, _, clock = setup
    add(db, sid, "Paper", 1)
    q = worker(db, clock)
    if asynchronous:
        q.chat = AsyncMock(return_value="{}")
    _enable(q, sid)
    await q.step()
    tokens, cost = usage(db)
    assert tokens and cost
    add(db, sid, "Paper", 2)

    @contextmanager
    def lower_during_admission(*args):
        # Each call fits separately. The new daily limit covers only one.
        _enable(q, sid, tokens, cost)
        yield True

    with monkeypatch.context() as patch:
        patch.setattr(
            loop if asynchronous else execution,
            "execution_scope",
            lower_during_admission,
        )
        await q.step()
    assert q.chat.call_count == 1
    assert usage(db) == (tokens, cost)
    _enable(q, sid, 2 * tokens, 2 * cost)
    await q.step()
    assert q.chat.call_count == 2
    assert usage(db) == (2 * tokens, 2 * cost)


async def test_owner_change_during_final_route_check_blocks_send(setup):
    db, _, sid, _, clock = setup
    add(db, sid, "Paper", 1)
    q = worker(db, clock)
    _enable(q, sid)
    route = q.route()

    def change_owner():
        q.owner = lambda: False
        return route

    def approve(**kwargs):
        q.route = change_owner
        return True

    q.policy.require_allowed.side_effect = approve
    await q.step()
    assert q.chat.call_count == 0
    assert usage(db) == (0, 0)
    assert _job(db) == ("pending", 0, None)


async def test_utc_rollover_rechecks_the_new_day_before_spending(setup):
    db, _, sid, _, clock = setup
    clock[0] -= timedelta(seconds=1)
    add(db, sid, "Paper", 1)
    q = worker(db, clock)
    _enable(q, sid)

    def rollover(**kwargs):
        clock[0] += timedelta(seconds=2)
        return True

    q.policy.require_allowed.side_effect = rollover
    await q.step()
    assert q.chat.call_count == 0 and usage(db) == (0, 0)
    assert _job(db) == ("pending", 0, None)
    q.policy.require_allowed.side_effect = None
    await q.step()
    assert q.chat.call_count == 1
    assert db.conn.execute("SELECT day FROM radar_usage WHERE tokens>0").fetchone()[
        0
    ] == int(q.now() // analysis.DAY)


async def test_synchronous_model_keeps_in_memory_accounting_on_owner_thread(setup):
    db, _, sid, _, clock = setup
    add(db, sid, "Paper", 1)
    with closing(SubscriptionsDB(":memory:")) as memory:
        db.conn.backup(memory.conn)
        q = worker(memory, clock)
        _enable(q, sid)
        await q.step()
        assert q.chat.call_count == 1
        assert _job(memory) == ("done", 1, None)
        assert all(usage(memory))


async def test_cancellation_after_dispatch_keeps_paid_attempt(setup):
    db, _, sid, _, clock = setup
    add(db, sid, "Paper", 1)
    q = worker(db, clock)
    _enable(q, sid)
    started = asyncio.Event()

    async def wait_for_response(**kwargs):
        started.set()
        await asyncio.Event().wait()

    q.chat = AsyncMock(side_effect=wait_for_response)
    task = asyncio.create_task(q.step())
    await asyncio.wait_for(started.wait(), 10)
    charged = usage(db)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert all(charged) and usage(db) == charged
    assert _job(db) == ("retry", 1, None)
    assert q.chat.call_count == 1


async def test_replaced_lease_cannot_spend_or_refund_new_workers_charge(setup):
    db, _, sid, _, clock = setup
    add(db, sid, "Paper", 1)
    old, new = worker(db, clock), worker(db, clock)
    _enable(old, sid)

    with closing(SubscriptionsDB(db.db_path_str)) as other:
        new.db = other
        job = old.claim()
        assert job
        clock[0] += timedelta(seconds=analysis.LEASE_SECONDS + 1)
        await new.step()
        assert new.chat.call_count == 1
        charged = usage(db)
        assert all(charged)
        old._release_unsent(db, job, old.now())
        assert usage(db) == charged
        assert _job(db) == ("done", 1, None)


@pytest.mark.parametrize("count", [1, 3])
@pytest.mark.parametrize("change", ["replace", "correct", "delete"])
async def test_papers_use_one_snapshot_then_refresh(setup, monkeypatch, count, change):
    db, _, sid, _, _ = setup
    items = [paper(db, sid, i) for i in range(1, count + 1)]
    target = items[-1]
    original = review.cards_with_notices

    with closing(SubscriptionsDB(db.db_path_str)) as writer:

        def change_after_verification(*args):
            result = original(*args)
            with writer.transaction() as conn:
                if change == "replace":
                    conn.execute(
                        "UPDATE subscription_items SET content=? WHERE id=?",
                        ("Replacement.", target),
                    )
                elif change == "correct":
                    correction(writer, sid, target, count)
                else:
                    conn.execute("DELETE FROM subscription_items WHERE id=?", (target,))
            return result

        with monkeypatch.context() as patch:
            patch.setattr(review, "cards_with_notices", change_after_verification)
            selected = review.papers_for(db, sid, items)

    assert not db.conn.in_transaction
    assert [row.item for row in selected] == items
    for row in selected:
        assert not row.notices
        finding = row.card.passage("findings")
        assert row.abstract[finding.start : finding.end] == "Recall improved."
    if change == "delete":
        with pytest.raises(PermissionError):
            review.papers_for(db, sid, items)
    else:
        fresh = review.papers_for(db, sid, items)
        assert all(row.card for row in fresh[:-1])
        assert fresh[-1].card is None
        if change == "replace":
            assert fresh[-1].abstract == "Replacement."
        else:
            assert fresh[-1].notices[0][0] == "correction"
    assert not db.conn.in_transaction


async def test_library_releases_snapshot_before_retrieval_and_checks_again(
    setup, library, monkeypatch
):
    db, _, sid, _, _ = setup
    app, _, _ = library
    item = paper(db, sid, 1)
    session = review.ReviewSession(app, db, sid, lambda: True)
    sources = await session.catalog(REF)
    active = False
    snapshot = db.artifact_read_snapshot

    @contextmanager
    def track():
        nonlocal active
        with snapshot() as conn:
            active = True
            try:
                yield conn
            finally:
                active = False

    seen = []

    def retrieve(*args):
        seen.append(active)
        with (
            closing(SubscriptionsDB(db.db_path_str)) as writer,
            writer.transaction() as conn,
        ):
            conn.execute(
                "UPDATE subscription_items SET content='Changed' WHERE id=?", (item,)
            )
        return "Stale comparison"

    monkeypatch.setattr(db, "artifact_read_snapshot", track)
    monkeypatch.setattr(review, "retrieve", retrieve)
    with pytest.raises(PermissionError, match="Review evidence changed"):
        await session.compare(REF, [item], sources, consent=True)
    assert seen == [False] and not active
