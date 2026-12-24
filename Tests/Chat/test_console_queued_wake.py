"""A queued agent's result wakes only the branch that asked for it (TASK-41283)."""

import asyncio
import json
import sqlite3
from types import SimpleNamespace
from uuid import uuid4

import pytest

from Tests.Chat.test_automatic_provider_budget import response
from Tests.Chat.test_automatic_wake_budget import attempts, close_rig, queue_result
from Tests.Chat.test_automatic_wake_dispatch import real_gateway
from Tests.Chat.test_console_fleet_wake import _controller_rig, _quiet, _settle
from tldw_chatbook.Agents.automatic_work_runtime import (
    AutomaticWorkContext,
    current_automatic_work,
)
from tldw_chatbook.Agents.fleet_messages import MessageIdentity
from tldw_chatbook.Chat.console_agent_bridge import ConsoleAgentBridge
from tldw_chatbook.Chat.console_chat_models import ConsoleMessageRole
from tldw_chatbook.Chat.console_queued_wake import (
    BRANCH_LEFT_COPY,
    REQUEST_MISSING,
    close_unconfirmed_review,
)
from tldw_chatbook.Chat.message_metadata import (
    MESSAGE_ORIGIN_QUEUED_DELEGATION,
    MessageMetadata,
)
from tldw_chatbook.DB.AgentRuns_DB import AgentRunsDB
from tldw_chatbook.DB.ChaChaNotes_DB import InputError

pytestmark = [pytest.mark.bootstrap_profile, pytest.mark.asyncio]


@pytest.fixture
async def rig(tmp_path):
    parts = _controller_rig(tmp_path)
    _, _, db, store, session, gateway, _, controller = parts
    wake = controller.fleet_wake
    db.automatic_work.recover(current_owner_id=wake.runtime_owner_id)
    first = store.append_message(
        session.id, role=ConsoleMessageRole.USER, content="first question",
        persist=True,
    )
    yield SimpleNamespace(
        parts=parts, db=db, store=store, session=session, gateway=gateway,
        controller=controller, wake=wake, first=first,
    )
    await close_rig(parts)


def ask(rig, text="review the parser"):
    """An accepted queued request: its saved row and its running child."""
    run_id = uuid4().hex
    (*_, before) = rig.store.messages_for_session(rig.session.id)
    row = rig.store.append_message(
        rig.session.id, role=ConsoleMessageRole.USER, content=text, persist=True,
        metadata=MessageMetadata(
            origin=MESSAGE_ORIGIN_QUEUED_DELEGATION, delegated_run_id=run_id
        ),
    )
    receipt, _ = rig.db.accept_queued_child(
        entry_id=uuid4().hex, run_id=run_id, conversation_id=rig.session.id,
        runtime_owner_id=rig.wake.runtime_owner_id, definition_id="definition",
        definition_fingerprint="fingerprint",
        owner_message_id=row.persisted_message_id,
        source_parent_message_id=before.persisted_message_id,
        run_fields={"task": text, "budget": {"max_steps": 4}},
    )
    return SimpleNamespace(row=row, receipt=receipt, run_id=run_id)


def settle(rig, asked, *, confirmed=True, status="done", result="queued answer"):
    if confirmed:
        step = {"index": 10_000_010, "kind": "agent_run_completed", "status": status}
        assert rig.db.set_terminal_with_step(
            asked.run_id, status, result, step, queued_receipt=asked.receipt
        )
    else:
        rig.db.set_status(asked.run_id, status, result)
    queue_result(rig.parts, asked.run_id)


def leave(rig):
    """Go to a branch that does not hold anything after the first question."""
    rig.store.set_active_leaf(rig.session.id, rig.first.id)
    return rig.store.append_message(
        rig.session.id, role=ConsoleMessageRole.USER, content="another way",
        persist=True,
    )


def back(rig, asked):
    rig.store.set_active_leaf(rig.session.id, rig.store._leaf_under(asked.row.id))


def delivered(rig, run_id):
    return rig.db.get_run(run_id)["wake_delivered_at"] is not None


def contents(rig):
    return [row.content for row in rig.store.messages_for_session(rig.session.id)]


def charged(rig, asked):
    return rig.db.automatic_work.snapshot(asked.receipt.work_chain_id).used["generation"]


async def at_rest(rig):
    await asyncio.sleep(0.4)  # past the coalescing window, so any attempt began
    assert await _settle(
        lambda: not rig.wake.delivering_session_ids() and rig.wake._retry_timer is None
    )


async def withheld(rig, asked):
    """The result is still there, untouched and not being retried."""
    await at_rest(rig)
    assert not delivered(rig, asked.run_id)
    assert rig.wake.has_pending(rig.session.id)
    assert await _quiet(lambda: bool(rig.wake._active))


# --- AC#1: what wakes ---------------------------------------------------------


@pytest.mark.parametrize("status", ["done", "error", "cancelled"])
async def test_a_confirmed_result_wakes_its_chat_once(rig, status):
    asked = ask(rig)
    settle(rig, asked, status=status)
    assert await _settle(lambda: delivered(rig, asked.run_id))
    [payload] = rig.gateway.payloads
    assert "queued answer" in payload[-1]["content"]
    assert charged(rig, asked) == 1

    queue_result(rig.parts, asked.run_id)
    assert await _quiet(lambda: len(rig.gateway.payloads) > 1)
    assert rig.db.undelivered_wake_runs(rig.session.id) == []


async def test_an_unconfirmed_end_wakes_nothing_and_is_shown_for_review(rig):
    asked = ask(rig)
    settle(rig, asked, confirmed=False)
    assert await _quiet(lambda: rig.gateway.payloads or attempts(rig.db), 0.7)
    assert await _settle(lambda: not rig.wake.has_pending(rig.session.id))
    # As after a restart: its end is said to need a look, not silently lost.
    # The pause is saved a moment after the result leaves the queue.
    read, chain_id = rig.db.automatic_work.snapshot, asked.receipt.work_chain_id
    assert await _settle(lambda: read(chain_id).status == "review_required")
    assert read(chain_id).pause_reason == "interrupted_work"
    assert rig.wake.pause_reason(rig.session.id) == "interrupted_work"


async def test_looking_at_an_end_from_this_app_run_closes_its_notice(rig):
    """The user need not restart, and look again, to be rid of it (TASK-48452)."""
    asked, running = ask(rig, "one"), ask(rig, "two")
    settle(rig, asked, confirmed=False)
    cid = rig.session.id
    assert await _settle(lambda: rig.wake.pause_reason(cid) == "interrupted_work")
    # A pause alone does not close a run that may still be working.
    still = running.receipt.work_chain_id
    rig.wake._paused[(cid, still)] = "interrupted_work"
    listed = {asked.run_id: "done", running.run_id: "running"}
    await close_unconfirmed_review(rig.wake, cid, listed)
    assert [chain for held, chain in rig.wake._paused if held == cid] == [still]
    assert not delivered(rig, running.run_id)
    assert rig.db.unconfirmed_queued_work("the next app run") == ((cid, still),)


@pytest.mark.parametrize("listed", ["not at all", "while it was still running"])
async def test_an_end_the_list_did_not_show_is_still_announced(rig, listed):
    """It ended behind the open list, or is on a page that was not opened."""
    asked, cid = ask(rig), rig.session.id
    shown = {} if listed == "not at all" else {asked.run_id: "running"}
    settle(rig, asked, confirmed=False)
    assert await _settle(lambda: rig.wake.pause_reason(cid) == "interrupted_work")
    await close_unconfirmed_review(rig.wake, cid, shown)
    assert rig.wake.pause_reason(cid) == "interrupted_work"
    assert not delivered(rig, asked.run_id)


async def test_a_review_cut_short_is_finished_by_the_next_look(rig):
    """Its record was saved, but the screen went away before the notice did."""
    asked, cid = ask(rig), rig.session.id
    settle(rig, asked, confirmed=False)
    assert await _settle(lambda: rig.wake.pause_reason(cid) == "interrupted_work")
    await close_unconfirmed_review(rig.wake, cid, {asked.run_id: "done"})
    rig.wake._paused[(cid, asked.receipt.work_chain_id)] = "interrupted_work"
    await close_unconfirmed_review(rig.wake, cid, {})
    assert rig.wake.pause_reason(cid) is None


async def test_a_review_writes_nothing_once_agent_runs_are_retired(rig):
    asked, cid = ask(rig), rig.session.id
    settle(rig, asked, confirmed=False)
    assert await _settle(lambda: rig.wake.pause_reason(cid) == "interrupted_work")
    rig.wake.close_agent_runs()
    await close_unconfirmed_review(rig.wake, cid, {asked.run_id: "done"})
    assert not delivered(rig, asked.run_id)


async def test_stored_results_need_the_same_confirmation(rig):
    """Discovery after a restart reads rows, not settlement callbacks."""
    confirmed, open_end = ask(rig, "one"), ask(rig, "two")
    step = {"index": 10_000_010, "kind": "agent_run_completed", "status": "done"}
    rig.db.set_terminal_with_step(
        confirmed.run_id, "done", "answer", step, queued_receipt=confirmed.receipt
    )
    rig.db.set_status(open_end.run_id, "done", "answer")
    chat = rig.session.id
    assert rig.db.pending_wake_conversation_ids() == (chat,)
    for read in (rig.db.pending_wake_results, rig.db.undelivered_wake_runs):
        assert [row["id"] for row in read(chat)] == [confirmed.run_id]
    with pytest.raises(ValueError, match="terminal survivor"):
        rig.db.automatic_work.claim_wake(
            open_end.receipt.work_chain_id, attempt_id="attempt",
            owner_id=rig.wake.runtime_owner_id, session_id=chat,
            run_ids=(open_end.run_id,),
        )


# --- AC#2: only on its branch -------------------------------------------------


async def test_off_branch_result_waits_and_returning_delivers_it_once(rig):
    asked = ask(rig)
    leave(rig)
    settle(rig, asked)
    await withheld(rig, asked)
    assert attempts(rig.db) == [] and rig.gateway.payloads == []
    assert contents(rig) == ["first question", "another way"]

    back(rig, asked)
    assert await _settle(lambda: delivered(rig, asked.run_id))
    assert len(rig.gateway.payloads) == 1
    assert contents(rig)[:2] == ["first question", "review the parser"]


async def test_older_off_path_queued_result_does_not_block_later_result(rig):
    older = ask(rig, "older")
    leave(rig)
    newer = ask(rig, "newer")
    settle(rig, older, result="older answer")
    settle(rig, newer, result="newer answer")
    assert await _settle(lambda: delivered(rig, newer.run_id))
    await withheld(rig, older)
    [payload] = rig.gateway.payloads
    assert "newer answer" in str(payload) and "older answer" not in str(payload)
    assert charged(rig, older) == 0

    back(rig, older)
    assert await _settle(lambda: delivered(rig, older.run_id))
    assert len(rig.gateway.payloads) == 2


async def test_rewinding_past_the_request_holds_its_result(rig):
    asked = ask(rig)
    rig.store.set_active_path_before(rig.session.id, rig.first.id)
    settle(rig, asked)
    await withheld(rig, asked)
    back(rig, asked)
    assert await _settle(lambda: delivered(rig, asked.run_id))


# --- AC#3: a change while a wake is under way ---------------------------------


async def test_change_before_acceptance_refunds_the_wake(rig, monkeypatch):
    asked = ask(rig)
    claim = rig.db.automatic_work.claim_wake

    def claim_then_leave(*args, **kwargs):
        attempt = claim(*args, **kwargs)
        rig.wake._loop.call_soon_threadsafe(leave, rig)
        return attempt

    monkeypatch.setattr(rig.db.automatic_work, "claim_wake", claim_then_leave)
    resolved = rig.controller.provider_gateway.resolve_for_send

    async def slow_resolve(selection):
        await asyncio.sleep(0.05)
        return await resolved(selection)

    monkeypatch.setattr(rig.gateway, "resolve_for_send", slow_resolve)
    settle(rig, asked)
    assert await _settle(lambda: attempts(rig.db))
    assert await _settle(
        lambda: [row["state"] for row in attempts(rig.db)] == ["aborted"]
    )
    await withheld(rig, asked)
    assert rig.gateway.payloads == [] and charged(rig, asked) == 0
    assert contents(rig) == ["first question", "another way"]
    monkeypatch.undo()

    back(rig, asked)
    assert await _settle(lambda: delivered(rig, asked.run_id))
    assert len(rig.gateway.payloads) == 1


def _review_kept(rig, asked):
    [attempt] = attempts(rig.db)
    assert attempt["state"] == "review_required"
    chain = rig.db.automatic_work.snapshot(asked.receipt.work_chain_id)
    assert (chain.status, chain.pause_reason) == (
        "review_required", "source_branch_changed",
    )
    assert charged(rig, asked) == 1
    assert rig.gateway.payloads == []


@pytest.mark.parametrize("return_first", [False, True])
async def test_accepted_queued_wake_branch_change_remains_undelivered(
    rig, monkeypatch, return_first
):
    """Changed after the charge, before any row: nothing lands on either branch."""
    asked = ask(rig)
    substitute = rig.controller._apply_skill_substitution

    async def leave_first(*args, **kwargs):
        leave(rig)
        if return_first:  # away and back is still a change
            back(rig, asked)
        return await substitute(*args, **kwargs)

    monkeypatch.setattr(rig.controller, "_apply_skill_substitution", leave_first)
    settle(rig, asked)
    assert await _settle(
        lambda: [row["state"] for row in attempts(rig.db)] == ["review_required"]
    )
    monkeypatch.undo()
    await withheld(rig, asked)
    _review_kept(rig, asked)
    here = contents(rig)
    assert here == [
        "first question", "review the parser" if return_first else "another way"
    ]
    if not return_first:
        back(rig, asked)
        await withheld(rig, asked)
        assert contents(rig) == ["first question", "review the parser"]
        _review_kept(rig, asked)

    # The chat itself is not stuck: another request's result still arrives.
    later = ask(rig, "later")
    settle(rig, later, result="later answer")
    assert await _settle(lambda: delivered(rig, later.run_id))


async def test_change_after_the_wakes_rows_makes_no_model_call(rig, monkeypatch):
    asked = ask(rig)
    stream = rig.controller._stream_assistant_response

    async def leave_first(*args, **kwargs):
        leave(rig)
        return await stream(*args, **kwargs)

    monkeypatch.setattr(rig.controller, "_stream_assistant_response", leave_first)
    settle(rig, asked)
    assert await _settle(
        lambda: [row["state"] for row in attempts(rig.db)] == ["review_required"]
    )
    await withheld(rig, asked)
    _review_kept(rig, asked)
    assert contents(rig)[:2] == ["first question", "another way"]
    assert not any("queued answer" in text for text in contents(rig))
    back(rig, asked)
    rows = rig.store.messages_for_session(rig.session.id)
    assert "queued answer" in rows[2].content  # its notice stayed on its branch
    assert all(row.status not in ("pending", "streaming") for row in rows)


@pytest.mark.parametrize("agent", [False, True])
async def test_change_at_the_model_call_stops_it(rig, monkeypatch, agent):
    """The last moment before the request goes out, on the real gateway."""
    gateway, calls = real_gateway(rig.parts, agent=agent)
    asked = ask(rig)
    begin = AutomaticWorkContext.begin_call

    def leave_first(self, *args):
        rig.store.set_active_leaf(rig.session.id, rig.first.id)
        return begin(self, *args)

    monkeypatch.setattr(AutomaticWorkContext, "begin_call", leave_first)
    settle(rig, asked)
    assert await _settle(
        lambda: [row["state"] for row in attempts(rig.db)] == ["review_required"],
    )
    await withheld(rig, asked)
    assert calls == []
    _review_kept(rig, asked)
    assert contents(rig) == ["first question"]
    state = rig.controller.run_state_for(rig.session.id)
    assert state.visible_copy == BRANCH_LEFT_COPY
    back(rig, asked)
    rows = rig.store.messages_for_session(rig.session.id)
    assert rows[-1].role is ConsoleMessageRole.ASSISTANT
    assert rows[-1].status == "failed"
    await gateway.aclose()


@pytest.mark.parametrize("agent", [False, True])
async def test_change_once_the_model_answers_is_still_a_delivery(rig, agent):
    left = []

    def provider(**_kwargs):
        if not left:
            left.append(rig.store.set_active_leaf(rig.session.id, rig.first.id))
        return response()

    gateway, calls = real_gateway(rig.parts, agent=agent, provider=provider)
    asked = ask(rig)
    settle(rig, asked)
    assert await _settle(lambda: delivered(rig, asked.run_id))
    assert len(calls) == 1
    assert contents(rig) == ["first question"]
    back(rig, asked)
    [reply] = [
        row for row in rig.store.messages_for_session(rig.session.id)
        if row.role is ConsoleMessageRole.ASSISTANT
    ]
    assert reply.status == "complete" and reply.content
    await gateway.aclose()


async def test_deleting_the_request_during_a_wake_stops_it(rig, monkeypatch):
    asked = ask(rig)
    substitute = rig.controller._apply_skill_substitution

    async def delete_first(*args, **kwargs):
        rig.store.delete_message(asked.row.id)
        return await substitute(*args, **kwargs)

    monkeypatch.setattr(rig.controller, "_apply_skill_substitution", delete_first)
    settle(rig, asked)
    assert await _settle(
        lambda: [row["state"] for row in attempts(rig.db)] == ["review_required"]
    )
    _review_kept(rig, asked)
    assert contents(rig) == ["first question"]


# --- AC#4: what a wake starts, and what it may read ----------------------------


def wake_spawned(rig, asked):
    """A wake's reply on this branch, with a child that outlives its turn."""
    reply = rig.store.append_message(
        rig.session.id, role=ConsoleMessageRole.ASSISTANT, content="on it",
        persist=True,
    )
    primary = rig.db.create_run(
        conversation_id=rig.session.id, agent_kind="primary",
        work_chain_id=asked.receipt.work_chain_id,
        assistant_message_id=reply.persisted_message_id,
    )
    rig.db.set_status(primary, "done", "on it")
    child = rig.db.create_run(
        conversation_id=rig.session.id, agent_kind="subagent",
        parent_run_id=primary, task="helper",
    )
    return SimpleNamespace(reply=reply, primary=primary, child=child)


def _root_delivered(rig, asked):
    step = {"index": 10_000_010, "kind": "agent_run_completed", "status": "done"}
    rig.db.set_terminal_with_step(
        asked.run_id, "done", "answer", step, queued_receipt=asked.receipt
    )
    rig.db.mark_wake_delivered([asked.run_id])


@pytest.mark.parametrize("cold", [False, True])
async def test_queued_wake_descendant_requires_original_path_in_live_and_cold_intake(
    rig, cold
):
    """A sibling that shares the request but not the wake's reply is not its branch."""
    asked = ask(rig)
    _root_delivered(rig, asked)
    spawned = wake_spawned(rig, asked)
    rig.store.set_active_leaf(rig.session.id, asked.row.id)
    rig.store.append_message(
        rig.session.id, role=ConsoleMessageRole.USER, content="meanwhile",
        persist=True,
    )
    rig.db.set_status(spawned.child, "done", "helper answer")
    if cold:
        rig.wake.capture_loop_if_running()
        assert rig.wake.seed_from_marks() == 1
        rig.wake.retry_soon()
    else:
        queue_result(rig.parts, spawned.child)
    held = SimpleNamespace(run_id=spawned.child)
    assert await _quiet(lambda: rig.gateway.payloads or attempts(rig.db), 0.7)
    await withheld(rig, held)

    rig.store.set_active_leaf(rig.session.id, spawned.reply.id)
    assert await _settle(lambda: delivered(rig, spawned.child))
    assert len(rig.gateway.payloads) == 1


async def test_ordinary_background_result_still_wakes_any_branch(rig):
    primary = rig.db.create_run(
        conversation_id=rig.session.id, agent_kind="primary",
        work_chain_id=rig.db.automatic_work.create_chain(
            rig.session.id, root_submission_id="manual"
        ),
        assistant_message_id=rig.first.persisted_message_id,
    )
    rig.db.set_status(primary, "done", "turn")
    child = rig.db.create_run(
        conversation_id=rig.session.id, agent_kind="subagent", parent_run_id=primary
    )
    rig.db.set_status(child, "done", "ordinary answer")
    rig.store.set_active_path_before(rig.session.id, rig.first.id)
    queue_result(rig.parts, child)
    assert await _settle(lambda: delivered(rig, child))


def reporting(rig, spawned, asked):
    bridge = ConsoleAgentBridge(
        agent_runs_db=rig.db, store=rig.store, provider_gateway=rig.gateway
    )
    rig.controller.update_agent_runtime(bridge=bridge, enabled=False)
    owner = rig.store.progress_owner_id(rig.session.id)
    rig.store.prepare_progress_inbox(
        rig.session.id, message_store=bridge.message_store
    )
    inbox = bridge.message_store.get_inbox(owner) or bridge.message_store.open_inbox(
        owner
    )
    identity = MessageIdentity(
        "handle", spawned.child, spawned.primary, asked.receipt.work_chain_id, "worker"
    )
    rig.wake.capture_loop_if_running()
    return bridge, inbox, inbox.sender(identity)


async def test_saved_queued_descendant_progress_cannot_wake_a_sibling_branch(rig):
    asked = ask(rig)
    _root_delivered(rig, asked)
    spawned = wake_spawned(rig, asked)
    bridge, inbox, sender = reporting(rig, spawned, asked)
    rig.store.set_active_leaf(rig.session.id, asked.row.id)
    message = sender.send("halfway there")
    assert await _quiet(lambda: rig.gateway.payloads or attempts(rig.db), 0.7)
    await at_rest(rig)
    assert [m.message_id for m in inbox.snapshot()] == [message]

    rig.store.set_active_leaf(rig.session.id, spawned.reply.id)
    assert await _settle(lambda: len(rig.gateway.payloads) == 1)
    assert message in rig.gateway.payloads[0][-1]["content"]


async def test_queued_wake_reads_only_the_reports_it_was_accepted_for(rig, monkeypatch):
    """Both reports share the wake's allowance; one arrived after it was claimed."""
    from tldw_chatbook.Agents.automatic_work_runtime import current_automatic_work

    asked = ask(rig)
    _root_delivered(rig, asked)
    spawned = wake_spawned(rig, asked)
    _, inbox, sender = reporting(rig, spawned, asked)
    seen = []

    def on_stream():
        if seen:
            return
        late = sender.send("arrived later")
        work = current_automatic_work()
        reader = inbox.reader(
            "wake-run", chain_id=work.chain_id, automatic=True,
            message_ids=work.queued_source.message_ids,
        )
        try:
            seen.append(
                (late, reader.pending_count(), json.loads(reader.collect().content))
            )
        finally:
            reader.close()

    rig.gateway.on_stream = on_stream
    accepted = sender.send("accepted report")
    assert await _settle(lambda: bool(seen))
    late, pending, collected = seen[0]
    assert pending == 1
    assert [row["message_id"] for row in collected["messages"]] == [accepted]
    assert collected["remaining"] == 0
    assert late in [m.message_id for m in inbox.snapshot()]


async def test_a_completion_only_queued_wake_reads_no_report(rig):
    asked = ask(rig)
    spawned = wake_spawned(rig, asked)
    _, inbox, sender = reporting(rig, spawned, asked)
    sender.send("not claimed")
    reader = inbox.reader(
        "wake-run", chain_id=asked.receipt.work_chain_id, automatic=True,
        message_ids=frozenset(),
    )
    assert reader.pending_count() == 0
    assert reader.collect().collected_count == 0
    reader.close()
    everyone = inbox.reader(
        "other-run", chain_id=asked.receipt.work_chain_id, automatic=True
    )
    assert everyone.pending_count() == 1
    everyone.close()


async def test_sources_are_the_request_and_the_spawning_reply(rig, tmp_path):
    asked = ask(rig)
    spawned = wake_spawned(rig, asked)
    ordinary = rig.db.create_run(
        conversation_id=rig.session.id, agent_kind="subagent",
        work_chain_id=rig.db.automatic_work.create_chain(
            rig.session.id, root_submission_id="manual"
        ),
    )
    request, reply = asked.row.persisted_message_id, spawned.reply.persisted_message_id
    assert rig.db.queued_wake_sources(
        rig.session.id, (asked.run_id, spawned.child, ordinary)
    ) == {
        asked.run_id: frozenset({request}),
        spawned.child: frozenset({request, reply}),
        ordinary: frozenset(),
    }
    with rig.db.transaction() as conn:  # a root that cannot be found is no root
        conn.execute(
            "UPDATE agent_runs SET queued_entry_id='gone' WHERE id=?", (asked.run_id,)
        )
    assert rig.db.queued_wake_sources(rig.session.id, (spawned.child,)) == {
        spawned.child: None
    }
    assert isinstance(rig.db, AgentRunsDB)


# --- one wake's trouble stays its own ------------------------------------------


@pytest.mark.parametrize("trouble", ["no usage", "provider error"])
@pytest.mark.parametrize("agent", [False, True])
async def test_a_wake_left_for_review_does_not_hold_back_the_next_result(
    rig, agent, trouble
):
    replies = []

    def provider(**_kwargs):
        replies.append(1)
        if len(replies) == 1:
            if trouble == "provider error":
                raise RuntimeError("boom")
            return response(False)
        return response()

    gateway, _ = real_gateway(rig.parts, agent=agent, provider=provider)
    first = ask(rig, "first task")
    settle(rig, first)
    assert await _settle(lambda: bool(replies))
    await at_rest(rig)
    assert not delivered(rig, first.run_id)
    assert [row["state"] for row in attempts(rig.db)] == ["review_required"]

    later = ask(rig, "later task")
    settle(rig, later)
    assert await _settle(lambda: delivered(rig, later.run_id))
    assert not delivered(rig, first.run_id)
    await gateway.aclose()


async def test_a_result_whose_request_was_given_up_is_shown_for_review(rig):
    """Clear ended "request not saved": no branch will ever show the request."""
    run_id = uuid4().hex
    receipt, _ = rig.db.accept_queued_child(
        entry_id=uuid4().hex, run_id=run_id, conversation_id=rig.session.id,
        runtime_owner_id=rig.wake.runtime_owner_id, definition_id="definition",
        definition_fingerprint="fingerprint", owner_message_id="never-written",
        source_parent_message_id=rig.first.persisted_message_id,
        run_fields={"task": "t", "budget": {"max_steps": 4}},
    )
    rig.wake.unwritten_requests.add(run_id)
    # Its agent still runs: nothing may stop it before it has answered.
    assert rig.db.automatic_work.snapshot(receipt.work_chain_id).status == "active"
    settle(rig, SimpleNamespace(run_id=run_id, receipt=receipt))
    assert not rig.wake.held_for_queue(rig.session.id)
    assert await _settle(
        lambda: rig.wake.pause_reason(rig.session.id) == "queued_request_missing"
    )
    assert not delivered(rig, run_id) and not rig.gateway.payloads


async def test_a_closed_chat_leaves_no_branch_to_watch(rig):
    rig.wake._off_branch[rig.session.id] = {"run": frozenset({"row"})}
    rig.wake.fence_conversation(rig.session.id, generation=1)
    assert rig.wake._off_branch == {}


async def test_a_busy_chat_only_delays_a_result(rig):
    """Another automatic turn of this chat is a wait, not a reason to stop."""
    ledger = rig.db.automatic_work
    other = ask(rig, "other")
    step = {"index": 10_000_010, "kind": "agent_run_completed", "status": "done"}
    rig.db.set_terminal_with_step(
        other.run_id, "done", "x", step, queued_receipt=other.receipt
    )
    ledger.claim_wake(
        other.receipt.work_chain_id, attempt_id="busy",
        owner_id=rig.wake.runtime_owner_id, session_id=rig.session.id,
        run_ids=(other.run_id,),
    )
    asked = ask(rig)
    settle(rig, asked)
    await asyncio.sleep(0.8)
    assert not delivered(rig, asked.run_id)
    chain = ledger.snapshot(asked.receipt.work_chain_id)
    assert (chain.status, chain.pause_reason) == ("active", None)

    ledger.abort_wake("busy", owner_id=rig.wake.runtime_owner_id)
    assert await _settle(lambda: delivered(rig, asked.run_id))


async def test_results_are_said_to_wait_only_while_the_queue_holds_them(rig):
    registry = rig.controller.prompt_queue_registry
    registry.begin_chain(
        rig.session.id,
        context_epoch=rig.store.conversation_context_epoch(rig.session.id),
        expected_revision=registry.snapshot(rig.session.id).revision,
    )
    registry.admit(
        rig.session.id, text="later",
        expected_revision=registry.snapshot(rig.session.id).revision,
    )
    held = lambda: rig.wake.held_for_queue(rig.session.id)  # noqa: E731
    assert not held()
    asked = ask(rig)
    settle(rig, asked)
    assert await _settle(held)
    assert not delivered(rig, asked.run_id)

    # Older work waiting for a review holds back only itself.
    [chat] = rig.wake.pending_conversation_ids()
    rig.wake._paused[(chat, "old")] = "interrupted_work"
    assert held()

    # Another branch holds this result and its agent's report, not the queue.
    rig.wake._pending_progress[chat] = {
        "message": MessageIdentity(
            "handle", asked.run_id, "parent", asked.receipt.work_chain_id, "worker"
        )
    }
    assert held()
    leave(rig)
    assert not held()


async def test_leaving_during_compaction_does_not_spend_the_result(rig, monkeypatch):
    """The summary is a helper's call; only the reply's call reads the result."""
    gateway, calls = real_gateway(rig.parts)
    real = rig.controller._apply_conversation_memory_preflight
    left = []

    async def preflight(*, session_id, assistant_message_id, provider_messages, **rest):
        if rest.get("assessment_sink") is not None:
            return await real(
                session_id=session_id, assistant_message_id=assistant_message_id,
                provider_messages=provider_messages, **rest,
            )
        current_automatic_work().begin_call(1, 1)  # the summary goes out
        left.append(leave(rig))
        return provider_messages, rig.controller._block_context_preflight(
            session_id=session_id, assistant_message_id=assistant_message_id,
            visible_copy="Conversation changed before compaction could finish.",
        )

    monkeypatch.setattr(
        rig.controller, "_apply_conversation_memory_preflight", preflight
    )
    asked = ask(rig)
    settle(rig, asked)
    assert await _settle(lambda: bool(left))
    await withheld(rig, asked)
    assert calls == []
    _review_kept(rig, asked)
    assert contents(rig) == ["first question", "another way"]
    await gateway.aclose()


async def test_a_refused_rewind_leaves_a_running_wake_alone(rig, monkeypatch):
    substitute = rig.controller._apply_skill_substitution
    refused = []

    def refuse(*_args, **_kwargs):
        raise InputError("refused")

    async def rewind_first(*args, **kwargs):
        with monkeypatch.context() as patch:
            patch.setattr(
                rig.store.persistence.db, "set_conversation_active_cursor", refuse
            )
            before = contents(rig)
            refused.append(
                rig.store.set_active_path_before(rig.session.id, rig.first.id)
            )
            assert contents(rig) == before
        return await substitute(*args, **kwargs)

    monkeypatch.setattr(rig.controller, "_apply_skill_substitution", rewind_first)
    asked = ask(rig)
    settle(rig, asked)
    assert await _settle(lambda: delivered(rig, asked.run_id))
    assert refused == [False]


async def test_an_agent_error_after_leaving_writes_nothing_on_the_other_branch(
    rig, monkeypatch
):
    gateway, _ = real_gateway(rig.parts, agent=True)
    loop = asyncio.get_running_loop()

    def fail(*_args, **_kwargs):
        async def go():
            leave(rig)

        asyncio.run_coroutine_threadsafe(go(), loop).result(10)
        raise RuntimeError("boom")

    monkeypatch.setattr(ConsoleAgentBridge, "run_reply", fail)
    asked = ask(rig)
    settle(rig, asked)
    assert await _settle(
        lambda: [row["state"] for row in attempts(rig.db)] == ["review_required"],
    )
    await withheld(rig, asked)
    assert contents(rig) == ["first question", "another way"]
    state = rig.controller.run_state_for(rig.session.id)
    assert state.visible_copy == BRANCH_LEFT_COPY
    await gateway.aclose()


async def test_a_result_whose_branch_cannot_be_named_is_shown_for_review(rig):
    asked = ask(rig)
    with rig.db.transaction() as conn:
        conn.execute(
            "UPDATE agent_runs SET queued_owner_message_id=NULL WHERE id=?",
            (asked.run_id,),
        )
        conn.execute(
            "UPDATE agent_runs SET status='done', queued_settled_at='now' WHERE id=?",
            (asked.run_id,),
        )
    queue_result(rig.parts, asked.run_id)
    assert await _settle(
        lambda: rig.wake.pause_reason(rig.session.id) == REQUEST_MISSING
    )
    await withheld(rig, asked)
    assert attempts(rig.db) == []


# --- an attempt that never settled --------------------------------------------


@pytest.mark.parametrize("failing", ["accept", "resolve", "claim", "settle"])
async def test_a_wake_that_failed_early_lets_the_next_result_through(
    rig, monkeypatch, failing
):
    """Its open attempt refused every other result of the chat, once a second."""
    ledger, failures, claims = rig.db.automatic_work, [1], []

    def fail_once(owner, name, *, after=False):
        real = getattr(owner, name)

        def call(*args, **kwargs):
            if failures and not after:
                failures.pop()
                raise sqlite3.OperationalError("database is locked")
            result = real(*args, **kwargs)
            if failures:
                failures.pop()
                raise sqlite3.OperationalError("database is locked")
            return result

        monkeypatch.setattr(owner, name, call)

    if failing == "accept":
        fail_once(ledger, "accept_wake")
    elif failing == "claim":  # It is committed; only the answer is lost.
        fail_once(ledger, "claim_wake", after=True)
    elif failing == "settle":
        fail_once(ledger, "read_attempt")
    else:
        resolve = rig.gateway.resolve_for_send

        async def broken(selection):
            if failures:
                failures.pop()
                raise RuntimeError("no provider")
            return await resolve(selection)

        monkeypatch.setattr(rig.gateway, "resolve_for_send", broken)
    real_claim = ledger.claim_wake

    def claim(*args, **kwargs):
        claims.append(args[0])
        return real_claim(*args, **kwargs)

    monkeypatch.setattr(ledger, "claim_wake", claim)
    first = ask(rig)
    settle(rig, first)
    assert await _settle(lambda: not failures and not rig.wake._active)
    second = ask(rig, "another task")
    settle(rig, second, result="second answer")
    assert await _settle(lambda: delivered(rig, second.run_id))
    assert claims.count(second.receipt.work_chain_id) <= 2
    assert {row["state"] for row in attempts(rig.db)} <= {
        "aborted", "completed", "review_required",
    }


async def test_a_newer_pause_is_shown_before_old_interrupted_work(rig):
    chat = rig.session.id
    rig.wake._paused[(chat, "old")] = "interrupted_work"
    assert rig.wake.pause_reason(chat) == "interrupted_work"
    rig.wake._paused[(chat, "new")] = "generation_budget"
    assert rig.wake.pause_reason(chat) == "generation_budget"
