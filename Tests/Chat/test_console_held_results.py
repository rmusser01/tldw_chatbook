"""The user sends a held agent result to Main, or dismisses it (TASK-48481)."""

import asyncio

import pytest

from Tests.Chat.test_automatic_wake_budget import (
    attempts,
    close_rig,
    queue_result,
    result_for,
)
from Tests.Chat.test_automatic_wake_dispatch import (
    _block_after_acceptance,
    real_gateway,
)
from Tests.Chat.test_automatic_wake_recovery import replacement
from Tests.Chat.test_console_fleet_wake import _controller_rig, _quiet, _settle
from Tests.Chat.test_console_queued_wake import (  # noqa: F401
    ask,
    at_rest,
    back,
    leave,
    settle,
)
from Tests.Chat.test_console_queued_wake import rig as queued  # noqa: F401
from tldw_chatbook.Agents.automatic_work_budget import AutomaticWorkRefused
from tldw_chatbook.Chat import console_fleet_wake, console_held_results
from tldw_chatbook.Chat.console_held_results import (
    MAIN_BUSY,
    NO_SLOT,
    NOT_SENT,
    OTHER_BRANCH,
    dismiss_held,
    held_view,
    send_held,
)
from tldw_chatbook.Chat.console_queued_wake import _without_messages

pytestmark = [pytest.mark.bootstrap_profile, pytest.mark.asyncio]


@pytest.fixture
async def rig(tmp_path):
    parts = _controller_rig(tmp_path)
    yield parts
    await close_rig(parts)


def saved(rig, run_id):
    return rig[2].get_run(run_id)["wake_delivered_at"]


async def idle(wake):
    assert await _settle(lambda: not wake._delivery_tasks and not wake._active)


async def blocked(rig, monkeypatch, *, agent=False):
    """One result whose wake was stopped before Main's reply; the cause is gone."""
    db, session, controller = rig[2], rig[4], rig[7]
    db.automatic_work.recover(current_owner_id=controller.fleet_wake.runtime_owner_id)
    gateway, calls = real_gateway(rig, agent=agent)
    with monkeypatch.context() as patch:
        _block_after_acceptance(controller, patch, "skill")
        child = result_for(
            rig, db.automatic_work.create_chain(session.id, root_submission_id="manual")
        )
        queue_result(rig, child)
        assert await _settle(
            lambda: (
                controller.fleet_wake.pause_reason(session.id) == "reply_not_started"
            )
        )
        await idle(controller.fleet_wake)
    assert calls == []
    return child, controller.fleet_wake, calls, gateway


@pytest.mark.parametrize("agent", [False, True])
async def test_a_blocked_result_is_sent_once_by_one_press(rig, monkeypatch, agent):
    child, wake, calls, gateway = await blocked(rig, monkeypatch, agent=agent)
    cid = rig[4].id
    try:
        view = await held_view(wake, cid)
        assert (view.sendable, view.may_have_reached, view.refusal) == (
            (child,),
            False,
            None,
        )
        assert view.summary == "1 result is held and was not given to Main."
        assert wake.holds_results(cid)
        assert await _quiet(lambda: calls)  # nothing moves without the press

        first, second = await asyncio.gather(
            send_held(wake, cid, view.sendable), send_held(wake, cid, view.sendable)
        )
        assert (first, second) == (None, MAIN_BUSY)
        assert await _settle(lambda: saved(rig, child))
        await idle(wake)
        assert len(calls) == 1
        assert "Compare" in str(calls[0][0]) or child in str(calls[0][0])
        assert wake.pause_reason(cid) is None and not wake.has_pending(cid)
        assert not wake.holds_results(cid)
        assert [row["state"] for row in attempts(rig[2])] == [
            "review_required",
            "completed",
        ]
        await wake.recover()
        await idle(wake)
        assert wake.pause_reason(cid) is None and len(calls) == 1
        assert (await held_view(wake, cid)).run_ids == frozenset()
    finally:
        await gateway.aclose()


@pytest.mark.parametrize("accepted", [False, True])
async def test_a_result_cut_off_by_a_restart_can_be_sent_and_says_the_risk(
    rig, accepted
):
    db, session, gateway = rig[2], rig[4], rig[5]
    chain = db.automatic_work.create_chain(session.id, root_submission_id="manual")
    child = result_for(rig, chain)
    db.automatic_work.claim_wake(
        chain,
        attempt_id="old",
        owner_id="previous-runtime",
        session_id=session.id,
        run_ids=[child],
    )
    if accepted:
        db.automatic_work.accept_wake("old", owner_id="previous-runtime")
    with db.transaction() as conn:  # long ago: the old chain has no time left
        conn.execute(
            "UPDATE automatic_work_chains SET started_at=1, deadline_at=2 "
            "WHERE started_at IS NOT NULL"
        )
    wake = replacement(rig)
    await wake.recover()
    view = await held_view(wake, session.id)
    assert view.may_have_reached is accepted
    assert ("may already have reached Main" in view.summary) is accepted
    assert view.send_label == ("Send again" if accepted else "Send to Main")
    assert gateway.payloads == []
    assert await send_held(wake, session.id, view.sendable) is None
    assert await _settle(lambda: saved(rig, child))
    await idle(wake)
    assert len(gateway.payloads) == 1
    assert wake.pause_reason(session.id) is None


async def test_a_send_that_is_blocked_too_is_held_again(rig, monkeypatch):
    child, wake, calls, gateway = await blocked(rig, monkeypatch)
    cid = rig[4].id
    try:
        with monkeypatch.context() as patch:
            _block_after_acceptance(rig[7], patch, "hook")
            assert await send_held(wake, cid, [child]) is None
            await idle(wake)
        assert calls == [] and saved(rig, child) is None
        assert wake.pause_reason(cid) == "reply_not_started"
        assert set(wake._paused) == {(cid, rig[2].get_run(child)["work_chain_id"])}
        assert (await held_view(wake, cid)).sendable == (child,)
        await wake.recover()
        await idle(wake)
        assert calls == [] and wake.pause_reason(cid) == "reply_not_started"
        assert await send_held(wake, cid, [child]) is None
        assert await _settle(lambda: saved(rig, child))
    finally:
        await gateway.aclose()


async def test_a_send_whose_end_was_not_saved_warns_and_is_not_repeated(
    rig, monkeypatch
):
    db, session, gateway, controller = rig[2], rig[4], rig[5], rig[7]
    wake, chain = (
        controller.fleet_wake,
        db.automatic_work.create_chain(rig[4].id, root_submission_id="manual"),
    )
    child = result_for(rig, chain)
    db.automatic_work.pause(chain, "reply_not_started", review_required=True)
    await wake.recover()
    assert not (await held_view(wake, session.id)).may_have_reached

    def lost(*_args, **_kwargs):
        raise OSError("disk")

    with monkeypatch.context() as patch:
        patch.setattr(type(db.automatic_work), "complete_wake", lost)
        assert await send_held(wake, session.id, [child]) is None
        assert await _settle(
            lambda: wake.pause_reason(session.id) == "completion_unrecorded"
        )
        await idle(wake)
    assert len(gateway.payloads) == 1 and saved(rig, child) is None
    for next_wake in (wake, replacement(rig)):
        # Not only after a restart: the user has a way on at once.
        view = await held_view(next_wake, session.id)
        assert view.sendable == (child,) and view.may_have_reached
        await next_wake.recover()
        await at_rest_of(next_wake)
        assert len(gateway.payloads) == 1
        assert next_wake.pause_reason(session.id) == "completion_unrecorded"
        assert next_wake.holds_results(session.id)


async def at_rest_of(wake):
    await asyncio.sleep(0.4)
    await idle(wake)


async def test_a_turn_refused_before_acceptance_changes_nothing(rig, monkeypatch):
    child, wake, calls, gateway = await blocked(rig, monkeypatch)
    cid, controller = rig[4].id, rig[7]
    before = (await held_view(wake, cid), wake.pause_reason(cid))
    try:
        from tldw_chatbook.Chat import console_automatic_submission

        async def stopped():
            return "Emergency stop is on."

        with monkeypatch.context() as patch:
            patch.setattr(
                console_automatic_submission, "emergency_stop_turn_refusal", stopped
            )
            assert await send_held(wake, cid, [child]) == "Emergency stop is on."
        await idle(wake)
        assert (await held_view(wake, cid), wake.pause_reason(cid)) == before
        wake.retry_soon()
        await at_rest_of(wake)
        await wake.recover()
        await at_rest_of(wake)
        assert calls == [] and controller.in_flight_run_count() == 0
        assert wake.pause_reason(cid) == "reply_not_started"
        assert [row["state"] for row in attempts(rig[2])] == [
            "review_required",
            "aborted",
        ]
    finally:
        await gateway.aclose()


async def test_a_send_works_with_wakes_off_a_draft_and_one_run_slot(rig, monkeypatch):
    child, wake, calls, gateway = await blocked(rig, monkeypatch)
    controller = rig[7]
    monkeypatch.setenv("TLDW_AGENTS_AUTOWAKE_ENABLED", "false")
    monkeypatch.setattr(console_fleet_wake, "autowake_enabled", lambda: False)
    monkeypatch.setattr(
        "tldw_chatbook.Agents.agent_service.coerce_autowake_enabled",
        lambda _value: False,
    )
    monkeypatch.setattr(type(controller), "max_parallel_runs", property(lambda _: 1))
    controller.wake_user_priority_probe = lambda _session_id: True
    try:
        assert await send_held(wake, rig[4].id, [child]) is None
        assert await _settle(lambda: saved(rig, child))
        await idle(wake)
        assert len(calls) == 1
    finally:
        await gateway.aclose()


async def test_a_busy_chat_or_full_console_says_so(rig, monkeypatch):
    child, wake, _calls, gateway = await blocked(rig, monkeypatch)
    cid, controller = rig[4].id, rig[7]
    try:
        with monkeypatch.context() as patch:
            patch.setattr(controller, "send_refusal_copy", lambda _sid: "Main is busy.")
            assert (await held_view(wake, cid)).refusal == "Main is busy."
            assert await send_held(wake, cid, [child]) == "Main is busy."
        with monkeypatch.context() as patch:
            patch.setattr(type(controller), "max_parallel_runs", property(lambda _: 0))
            patch.setattr(controller, "send_refusal_copy", lambda _sid: None)
            assert await send_held(wake, cid, [child]) == NO_SLOT
        assert not wake._active and len(attempts(rig[2])) == 1
    finally:
        await gateway.aclose()


async def test_closing_the_chat_while_a_send_starts_does_not_hang(rig, monkeypatch):
    child, wake, calls, gateway = await blocked(rig, monkeypatch)
    cid, entered = rig[4].id, asyncio.Event()

    async def never(*_args, **_kwargs):
        entered.set()
        await asyncio.Event().wait()

    try:
        monkeypatch.setattr(rig[7], "_apply_skill_substitution", never)
        press = asyncio.create_task(send_held(wake, cid, [child]))
        await asyncio.sleep(0)
        wake.fence_conversation(cid, generation=1)
        # Accepted or not when the chat closed, the press gets its answer.
        await asyncio.wait_for(asyncio.wait([press]), 30)
        assert press.done()
        assert calls == [] and saved(rig, child) is None
    finally:
        await gateway.aclose()


async def test_dismissing_ends_the_notice_for_good(rig, monkeypatch):
    child, wake, calls, gateway = await blocked(rig, monkeypatch)
    cid = rig[4].id
    try:
        await dismiss_held(wake, cid, [child])
        assert wake.pause_reason(cid) is None and not wake.has_pending(cid)
        await wake.recover()
        await at_rest_of(wake)
        assert wake.pause_reason(cid) is None and calls == []
        assert rig[2].get_run(child)["result"]
        assert (await held_view(wake, cid)).run_ids == frozenset()
    finally:
        await gateway.aclose()


async def test_closing_the_list_right_after_dismiss_still_ends_the_notice(
    rig, monkeypatch
):
    child, wake, _calls, gateway = await blocked(rig, monkeypatch)
    cid = rig[4].id
    try:
        press = asyncio.create_task(dismiss_held(wake, cid, [child]))
        await asyncio.sleep(0)  # under way
        press.cancel()
        assert await _settle(lambda: wake.pause_reason(cid) is None)
        assert saved(rig, child) and not wake.holds_results(cid)
    finally:
        await gateway.aclose()


async def test_an_unconfirmed_queued_agent_keeps_its_notice_when_others_are_sent(
    rig, monkeypatch
):
    child, wake, _calls, gateway = await blocked(rig, monkeypatch)
    cid, chain = rig[4].id, rig[2].get_run(child)["work_chain_id"]
    try:
        monkeypatch.setattr(
            console_held_results, "unconfirmed_chains", lambda *_: frozenset({chain})
        )
        await dismiss_held(wake, cid, [child])
        assert wake.pause_reason(cid) == "interrupted_work"
        assert not wake.holds_results(cid)
    finally:
        await gateway.aclose()


async def test_a_send_the_limits_refuse_says_so_in_its_own_words(rig, monkeypatch):
    child, wake, calls, gateway = await blocked(rig, monkeypatch)
    cid = rig[4].id

    def refuse(*_args, **_kwargs):
        raise AutomaticWorkRefused("wall_budget")

    try:
        with monkeypatch.context() as patch:
            patch.setattr(type(rig[2].automatic_work), "accept_wake", refuse)
            copy = await send_held(wake, cid, [child])
        assert copy == "Not sent: the automatic-work limits allow no time."
        await idle(wake)
        assert calls == [] and wake.pause_reason(cid) == "reply_not_started"
        await dismiss_held(wake, cid, [child])  # settled elsewhere since the list
        assert await send_held(wake, cid, [child]) == NOT_SENT
    finally:
        await gateway.aclose()


async def test_dismissing_one_of_two_keeps_the_notice(rig, monkeypatch):
    child, wake, _calls, gateway = await blocked(rig, monkeypatch)
    cid = rig[4].id
    later = result_for(rig, rig[2].get_run(child)["work_chain_id"])
    try:
        queue_result(rig, later)
        await at_rest_of(wake)
        view = await held_view(wake, cid)
        assert view.run_ids == {child, later}
        assert view.summary == "2 results are held and were not given to Main."
        await dismiss_held(wake, cid, [child])
        assert wake.pause_reason(cid) == "reply_not_started"
        assert (await held_view(wake, cid)).run_ids == {later}
    finally:
        await gateway.aclose()


async def test_a_result_of_another_branch_waits_for_it(queued, monkeypatch):  # noqa: F811
    asked = ask(queued)
    wake, cid = queued.wake, queued.session.id
    with monkeypatch.context() as patch:
        _block_after_acceptance(queued.controller, patch, "skill")
        settle(queued, asked)
        assert await _settle(lambda: wake.pause_reason(cid) == "reply_not_started")
        await idle(wake)
    leave(queued)
    view = await held_view(wake, cid)
    assert (view.sendable, view.refusal) == ((), OTHER_BRANCH)
    assert await send_held(wake, cid, [asked.run_id]) is not None
    await idle(wake)
    assert queued.gateway.payloads == []
    back(queued, asked)
    view = await held_view(wake, cid)
    assert view.sendable == (asked.run_id,)
    assert await send_held(wake, cid, view.sendable) is None
    assert await _settle(
        lambda: queued.db.get_run(asked.run_id)["wake_delivered_at"] is not None
    )
    await idle(wake)
    assert len(queued.gateway.payloads) == 1 and wake.pause_reason(cid) is None


async def test_news_of_an_agent_a_send_started_keeps_to_the_branch(
    queued,
    monkeypatch,  # noqa: F811
):
    """The send's chain is new, but its work still belongs to the same request."""
    db, cid = queued.db, queued.session.id
    asked = ask(queued)
    with monkeypatch.context() as patch:
        _block_after_acceptance(queued.controller, patch, "skill")
        settle(queued, asked)
        assert await _settle(
            lambda: queued.wake.pause_reason(cid) == "reply_not_started"
        )
        await idle(queued.wake)
    assert await send_held(queued.wake, cid, [asked.run_id]) is None
    await idle(queued.wake)
    chain = attempts(db)[-1]["chain_id"]
    assert chain != asked.receipt.work_chain_id
    reply = queued.store.messages_for_session(queued.session.id)[-1]
    primary = db.create_run(
        conversation_id=cid,
        agent_kind="primary",
        work_chain_id=chain,
        assistant_message_id=reply.persisted_message_id,
    )
    helper = db.create_run(
        conversation_id=cid, agent_kind="subagent", parent_run_id=primary, task="helper"
    )
    assert db.queued_wake_sources(cid, [helper]) == {
        helper: {asked.receipt.owner_message_id, reply.persisted_message_id}
    }
    with pytest.raises(AutomaticWorkRefused, match="queued_lineage_chat_start"):
        db.automatic_work.require_chat_start_source(chain)
    # A restart finds the request behind the send, so nothing is called lost.
    db.set_status(primary, "done")
    db.set_status(helper, "done", "helper answer")
    owed = db.owed_queued_requests([cid], "next-app-run")
    assert [item.receipt.owner_message_id for item in owed] == [
        asked.receipt.owner_message_id
    ]
    assert _without_messages(queued.parts[0], owed) == set()
