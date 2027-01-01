"""A Temporary Chat keeps its queued agents' work to itself (TASK-41285)."""

# ruff: noqa: F811 - fixtures are imported by name
import asyncio
import sqlite3
from threading import Event

import pytest

from Tests.Agents.test_agent_service import SUBAGENT_PROMPT_PREFIX
from Tests.Chat.console_close_helpers import close_controller_session
from Tests.Chat.test_console_agent_bridge import _fence
from Tests.Chat.test_console_fleet_wake import _quiet, _settle
from Tests.Chat.test_console_queued_agent_entry import _finish, rig  # noqa: F401
from Tests.Chat.test_console_queued_dispatch import (
    _blocked_main_send,
    _contents,
    _idle,
    _queue,
    _resume,
)
from tldw_chatbook.Chat.console_chat_models import ConsoleMessageRole
from tldw_chatbook.Chat.console_queued_delegation import TemporarySaveBlocked
from tldw_chatbook.Chat.console_turn_preparation import ConsoleTurnPreparationState
from tldw_chatbook.Chat.message_metadata import is_delegated_message
from tldw_chatbook.DB.AgentRuns_DB import AgentRunsDB

pytestmark = [
    pytest.mark.bootstrap_profile,
    pytest.mark.asyncio,
    pytest.mark.usefixtures("shut_down_console_controllers"),
    pytest.mark.parametrize("rig", ["temporary"], indirect=True),
]


@pytest.fixture
def chat(rig):
    rig.gateway.release_main.set()
    rig.wake = rig.controller._fleet_wake
    return rig


def _dump(rig):
    """Every row of both saved databases, so any new or changed one shows."""
    found = {}
    for name, db in (("runs", rig.db), ("chats", rig.store.persistence.db)):
        with sqlite3.connect(db.db_path_str) as conn:
            tables = [
                row[0]
                for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                )
            ]
            for table in tables:
                rows = conn.execute(f'SELECT * FROM "{table}"').fetchall()  # noqa: S608
                found[name, table] = sorted(map(repr, rows))
    return found


def _private(rig):
    return rig.bridge.starting_launches.private_scope(rig.session.id).store


async def _run_agent(rig, task="@only task"):
    """Queue one named request, and return its run once it has finished."""
    _queue(rig, task)
    await _resume(rig)
    await _finish()
    await _idle(rig)
    [*_, run_id] = [
        row.metadata.delegated_run_id
        for row in rig.store.messages_for_session(rig.session.id)
        if row.metadata is not None and row.metadata.delegated_run_id
    ]
    return run_id


def _delivered(rig, run_id):
    return _private(rig).get_run(run_id)["wake_delivered_at"] is not None


def _save_allowed(rig):
    try:
        rig.store.temporary_save_fence.require_unheld(rig.session)
    except TemporarySaveBlocked:
        return False
    return True


def _autowake(monkeypatch, on):
    monkeypatch.setattr(
        "tldw_chatbook.Chat.console_fleet_wake.autowake_enabled", lambda: on
    )


def _scripted_main(rig, monkeypatch, *replies, child_gate=None):
    """Main answers with ``replies`` in turn; a gate holds only Main's own agents."""
    real, script = rig.gateway.stream_chat, list(replies)

    async def stream(resolution, messages, tools=None, **kwargs):
        if str(messages[0].get("content", "")).startswith(SUBAGENT_PROMPT_PREFIX):
            if child_gate is not None and rig.gateway.main_requests:
                await asyncio.to_thread(child_gate.wait, 20)
        elif script:
            rig.gateway.main_requests.append([dict(row) for row in messages])
            yield script.pop(0)
            return
        async for chunk in real(resolution, messages, tools=tools, **kwargs):
            yield chunk

    monkeypatch.setattr(rig.gateway, "stream_chat", stream)


# --- AC#1: only in memory -----------------------------------------------------


async def test_result_and_wake_stay_in_memory(chat):
    before = _dump(chat)
    chat.wake.wire()
    run_id = await _run_agent(chat)
    assert await _settle(lambda: _delivered(chat, run_id))
    [request] = chat.gateway.main_requests
    assert "child result" in str(request)
    assert _contents(chat)[-1] == "main answer"
    await _settle(lambda: not chat.wake.delivering_session_ids())
    kinds = [row["agent_kind"] for row in _private(chat).list_runs(chat.session.id)]
    assert sorted(kinds) == ["primary", "subagent"]
    assert _dump(chat) == before


async def test_agents_a_private_wake_starts_stay_in_memory(chat, monkeypatch):
    before, gate = _dump(chat), Event()
    chat.wake.wire()
    _scripted_main(
        chat, monkeypatch, _fence("spawn_subagent", {"task": "check it"}),
        "waiting for it", child_gate=gate,
    )
    run_id = await _run_agent(chat)
    try:
        assert await _settle(lambda: _delivered(chat, run_id))
        assert await _settle(lambda: not chat.wake.delivering_session_ids())
        runs = _private(chat).list_runs(chat.session.id, agent_kind="subagent")
        [started] = [run for run in runs if run["id"] != run_id]
        assert started["status"] == "running"
        assert not _save_allowed(chat)
    finally:
        gate.set()
    await _finish()
    assert await _settle(lambda: _delivered(chat, started["id"]))
    assert await _settle(lambda: _save_allowed(chat))
    assert len(chat.gateway.main_requests) == 3
    [chain] = {
        run["work_chain_id"] for run in _private(chat).list_runs(chat.session.id)
    }
    assert _private(chat).automatic_work.snapshot(chain).used["generation"] == 2
    assert _dump(chat) == before


async def test_ordinary_work_in_the_same_chat_keeps_its_own_store(chat):
    chat.wake.wire()
    run_id = await _run_agent(chat)
    assert await _settle(lambda: _delivered(chat, run_id))
    assert await _settle(lambda: not chat.wake.delivering_session_ids())
    private = len(_private(chat).list_runs(chat.session.id))
    await chat.controller.submit_draft("and a question", session_id=chat.session.id)
    assert len(_private(chat).list_runs(chat.session.id)) == private
    [saved] = chat.db.list_runs(chat.session.id)
    assert saved["agent_kind"] == "primary"


async def test_closing_during_the_wake_marks_nothing(chat, monkeypatch):
    """The unseen mark is a saved row, and this chat was never saved."""
    marked = []
    monkeypatch.setattr(
        "tldw_chatbook.Chat.console_fleet_wake.set_fleet_unseen_completion",
        lambda _app, conversation_id: marked.append(conversation_id),
    )
    before = _dump(chat)
    chat.wake._app = object()
    chat.gateway.release_main.clear()
    chat.wake.wire()
    await _run_agent(chat)
    assert await _settle(chat.gateway.main_entered.is_set)
    close_controller_session(chat.controller, chat.session.id)
    chat.bridge.starting_launches.forget(chat.session.id)
    chat.gateway.release_main.set()
    assert await _settle(lambda: not chat.wake.delivering_session_ids())
    assert marked == []
    assert not chat.wake._paused
    assert _dump(chat) == before


async def test_main_hears_that_a_private_agent_runs_but_not_its_task(
    chat, monkeypatch
):
    """Main's own steps are saved, and so is everything a tool told it."""
    _autowake(monkeypatch, False)
    chat.gateway.child_gate = Event()
    _queue(chat, "@SECRETTASK please")
    await _resume(chat)
    try:
        _scripted_main(chat, monkeypatch, _fence("check_agents", {}), "ok")
        await chat.controller.submit_draft("what runs", session_id=chat.session.id)
        saved = str(_dump(chat))
    finally:
        chat.gateway.child_gate.set()
    await _finish()
    assert "1 other background agent is still running." in saved
    assert "No sub-agents have been started" not in saved
    assert "SECRETTASK" not in saved


async def test_main_cannot_steer_a_running_private_agent(chat, monkeypatch):
    _autowake(monkeypatch, False)
    chat.gateway.child_gate = Event()
    _queue(chat, "@SECRETTASK please")
    await _resume(chat)
    try:
        [run] = _private(chat).list_runs(chat.session.id, agent_kind="subagent")
        _scripted_main(
            chat, monkeypatch,
            _fence("send_to_agent", {"id": run["id"], "message": "hurry"}), "ok",
        )
        await chat.controller.submit_draft("steer it", session_id=chat.session.id)
    finally:
        chat.gateway.child_gate.set()
    await _finish()
    assert "original run scope" in str(chat.gateway.main_requests[-1])
    assert "hurry" not in str(_private(chat).get_run(run["id"])["steps"])


async def test_a_private_wake_cannot_write_into_a_saved_agent(chat, monkeypatch):
    """The saved agent's steering step would hold the private Main's words."""
    _autowake(monkeypatch, False)
    chat.wake.wire()
    gate, real, turns = Event(), chat.gateway.stream_chat, []

    async def stream(resolution, messages, tools=None, **kwargs):
        if str(messages[0].get("content", "")).startswith(SUBAGENT_PROMPT_PREFIX):
            if "ordinary job" in str(messages):
                await asyncio.to_thread(gate.wait, 30)
            async for chunk in real(resolution, messages, tools=tools, **kwargs):
                yield chunk
            return
        turns.append([dict(row) for row in messages])
        if len(turns) == 1:
            yield _fence("spawn_subagent", {"task": "ordinary job"})
        elif len(turns) == 3:
            [saved] = chat.db.list_runs(chat.session.id, agent_kind="subagent")
            yield _fence("send_to_agent", {"id": saved["id"], "message": "PRIVSTEER"})
        else:
            yield "ok"

    monkeypatch.setattr(chat.gateway, "stream_chat", stream)
    await chat.controller.submit_draft("go", session_id=chat.session.id)
    try:
        _queue(chat, "@only task")
        await _resume(chat)
        assert await _settle(
            lambda: _private(chat).pending_wake_results(chat.session.id), 20
        )
        _autowake(monkeypatch, True)
        chat.wake.retry_soon()
        assert await _settle(lambda: len(turns) == 4)
    finally:
        gate.set()
    await _finish()
    assert "original run scope" in str(turns[3])
    assert "PRIVSTEER" not in str(_dump(chat))


async def test_a_private_run_writes_no_log_file(chat, monkeypatch):
    """A run log is a file in the chat's folder, or in the user's project."""
    from tldw_chatbook.Agents.run_log import RunLogWriter

    logged, real = [], RunLogWriter._bind_under_scope
    monkeypatch.setattr(
        RunLogWriter, "_bind_under_scope",
        lambda self, run_id: (logged.append(run_id), real(self, run_id))[1],
    )
    chat.wake.wire()
    run_id = await _run_agent(chat)
    assert await _settle(lambda: _delivered(chat, run_id))
    assert await _settle(lambda: not chat.wake.delivering_session_ids())
    assert logged == []
    await chat.controller.submit_draft("a question", session_id=chat.session.id)
    assert logged == [run["id"] for run in chat.db.list_runs(chat.session.id)]


async def test_a_chat_closed_while_its_results_are_checked_pauses_nothing(
    chat, monkeypatch
):
    marked, checked, real = [], [], AgentRunsDB.queued_wake_sources
    monkeypatch.setattr(
        "tldw_chatbook.Chat.console_fleet_wake.set_fleet_unseen_completion",
        lambda _app, conversation_id: marked.append(conversation_id),
    )
    _autowake(monkeypatch, False)
    chat.wake.wire()
    await _run_agent(chat)
    chat.wake._app = object()

    def lost(self, conversation_id, run_ids):
        found = real(self, conversation_id, run_ids)
        if run_ids and self.is_memory_db:
            chat.wake.private.retire(conversation_id)
            checked.extend(run_ids)
            return dict.fromkeys(found)
        return found

    monkeypatch.setattr(AgentRunsDB, "queued_wake_sources", lost)
    _autowake(monkeypatch, True)
    chat.wake.retry_soon()
    assert await _settle(lambda: checked)
    assert await _settle(lambda: not chat.wake.delivering_session_ids())
    assert marked == []
    assert not chat.wake._paused


# --- AC#2: Save waits ---------------------------------------------------------


async def test_save_waits_for_the_wake(chat):
    chat.gateway.release_main.clear()
    chat.wake.wire()
    run_id = await _run_agent(chat)
    assert await _settle(chat.gateway.main_entered.is_set)
    with pytest.raises(TemporarySaveBlocked, match="background agent activity"):
        chat.store.promote_ephemeral_session(chat.session.id)
    assert chat.session.ephemeral
    chat.gateway.release_main.set()
    assert await _settle(lambda: _delivered(chat, run_id))
    assert await _settle(lambda: _save_allowed(chat))
    assert chat.store.promote_ephemeral_session(chat.session.id)


async def test_an_edit_above_the_request_waits_for_its_agent(chat, monkeypatch):
    """The edit would remove the request, and its agent's result with it."""
    _autowake(monkeypatch, False)
    chat.gateway.child_gate = Event()
    question = chat.store.append_message(
        chat.session.id, role=ConsoleMessageRole.USER, content="old question"
    )
    _queue(chat, "@count the ducks")
    await _resume(chat)
    try:
        before = _contents(chat)
        assert before[-2:] == ["old question", "count the ducks"]
        with pytest.raises(ValueError, match="background agent activity.*editing"):
            chat.store.update_message_content(question.id, "new question")
        assert _contents(chat) == before
    finally:
        chat.gateway.child_gate.set()
    await _finish()
    assert await _settle(lambda: _save_allowed(chat))
    chat.store.update_message_content(question.id, "new question")
    assert _contents(chat)[-1] == "new question"


async def test_an_edit_waits_for_an_agent_its_wake_started(chat, monkeypatch):
    """That agent's result answers the wake's reply, which the edit would remove."""
    _autowake(monkeypatch, False)
    chat.wake.wire()
    run_id, gate = await _run_agent(chat), Event()
    assert (
        await chat.controller.submit_draft("second", session_id=chat.session.id)
    ).accepted
    [second] = [
        row
        for row in chat.store.messages_for_session(chat.session.id)
        if row.content == "second"
    ]
    _scripted_main(
        chat, monkeypatch, _fence("spawn_subagent", {"task": "check it"}),
        "waiting for it", child_gate=gate,
    )
    _autowake(monkeypatch, True)
    chat.wake.retry_soon()
    try:
        assert await _settle(lambda: _delivered(chat, run_id))
        assert await _settle(lambda: not chat.wake.delivering_session_ids())
        before = _contents(chat)
        assert "waiting for it" in before
        with pytest.raises(ValueError, match="background agent activity.*editing"):
            chat.store.update_message_content(second.id, "changed")
        assert _contents(chat) == before
    finally:
        gate.set()
    await _finish()
    assert await _settle(lambda: _save_allowed(chat))


async def test_a_result_behind_a_held_question_does_not_block_save(chat, monkeypatch):
    """Its wake is refused until that send is settled, and each try held Save."""
    _autowake(monkeypatch, False)
    chat.wake.wire()
    run_id = await _run_agent(chat)
    fence, holds = chat.store.temporary_save_fence, []
    hold = fence.hold
    monkeypatch.setattr(fence, "hold", lambda sid: holds.append(sid) or hold(sid))
    monkeypatch.setattr(chat.wake, "RETRY_DELAY_SECONDS", 0.05)
    with _blocked_main_send(chat, None, ConsoleTurnPreparationState.PAUSED):
        _autowake(monkeypatch, True)
        chat.wake.retry_soon()
        await asyncio.sleep(0.5)
        assert holds == []
        assert not _delivered(chat, run_id)
    assert await _settle(lambda: _delivered(chat, run_id))


def _canvas(rig):
    """Offer canvases in this chat, as the app does by default."""
    from tldw_chatbook.Chat.console_canvas_controller import ConsoleCanvasController

    canvas = ConsoleCanvasController()
    canvas.offered, register = [], canvas.register_run

    def register_run(scope, **kwargs):
        run = register(scope, **kwargs)
        canvas.offered.append(scope.run_id)
        return run

    canvas.register_run = register_run
    rig.store.canvas_turn_controller = canvas
    rig.store.canvas_promotion_participant = canvas
    canvas.activate_session(rig.session.id)
    rig.controller._canvas_enabled_reader = lambda: True
    rig.controller._canvas_disabled_reader = lambda: False
    return canvas


def _canvas_states(canvas):
    return {stage.state.value for stage in canvas._runs.values()}


async def test_the_wakes_canvas_turn_does_not_block_save(chat):
    """No dispatch record settles a wake's reply, so nothing confirmed its turn."""
    canvas = _canvas(chat)
    chat.wake.wire()
    run_id = await _run_agent(chat)
    assert await _settle(lambda: _delivered(chat, run_id))
    assert await _settle(lambda: _save_allowed(chat))
    assert _canvas_states(canvas) == {"committed"}  # The wake did offer canvases.
    assert chat.store.promote_ephemeral_session(chat.session.id)


@pytest.mark.parametrize("partial", ["", "half an ans"])
async def test_stopping_the_wake_ends_its_reply_and_frees_save(
    chat, monkeypatch, partial
):
    canvas, streaming, gate = _canvas(chat), Event(), Event()
    real = chat.gateway.stream_chat

    async def stream(resolution, messages, tools=None, **kwargs):
        if str(messages[0].get("content", "")).startswith(SUBAGENT_PROMPT_PREFIX):
            async for chunk in real(resolution, messages, tools=tools, **kwargs):
                yield chunk
            return
        if partial:
            yield partial
        streaming.set()
        await asyncio.to_thread(gate.wait, 20)
        yield " never shown"

    monkeypatch.setattr(chat.gateway, "stream_chat", stream)
    chat.wake.wire()
    await _run_agent(chat)
    assert await _settle(streaming.is_set)
    if partial:
        assert await _settle(
            lambda: partial in _contents(chat)[-1], 20
        )
    chat.store.active_session_id = chat.session.id
    try:
        chat.controller.stop_active_run()
    finally:
        gate.set()
    assert await _settle(lambda: not chat.wake.delivering_session_ids())
    assert not any(
        row.status == "streaming"
        for row in chat.store.messages_for_session(chat.session.id)
    )
    assert await _settle(lambda: _save_allowed(chat))
    assert await _settle(lambda: not _canvas_states(canvas))
    assert canvas.offered
    assert chat.store.promote_ephemeral_session(chat.session.id)


@pytest.mark.parametrize("wake", [False, True], ids=["ordinary", "wake"])
async def test_a_stop_after_the_run_ended_does_not_block_save(chat, monkeypatch, wake):
    """The turn's canvases were ready, and no completed reply will claim them."""
    canvas, loop, stopped = _canvas(chat), asyncio.get_running_loop(), []
    real = type(canvas).finish_assistant_run
    chat.store.active_session_id = chat.session.id

    def finish(self, *args, **kwargs):
        settlement = real(self, *args, **kwargs)
        if not stopped:
            done = Event()

            def stop():
                stopped.append(chat.controller.stop_active_run())
                done.set()

            loop.call_soon_threadsafe(stop)
            done.wait(10)
        return settlement

    monkeypatch.setattr(type(canvas), "finish_assistant_run", finish)
    if wake:
        chat.wake.wire()
        await _run_agent(chat)
        assert await _settle(lambda: stopped)
        assert await _settle(lambda: not chat.wake.delivering_session_ids())
    else:
        await chat.controller.submit_draft("q", session_id=chat.session.id)
    assert stopped == [True]
    assert await _settle(lambda: _save_allowed(chat))
    assert canvas.offered
    assert not _canvas_states(canvas) & {"open", "ready"}
    assert chat.store.promote_ephemeral_session(chat.session.id)


async def test_a_reply_that_never_started_does_not_block_save(chat, monkeypatch):
    canvas = _canvas(chat)

    def refuse(*_args, **_kwargs):
        raise RuntimeError("private run store is no longer live")

    with monkeypatch.context() as patched:
        patched.setattr(
            "tldw_chatbook.Chat.console_queued_private.automatic_run_store", refuse
        )
        await chat.controller.submit_draft("q", session_id=chat.session.id)
    assert canvas.offered and not _canvas_states(canvas)
    assert chat.store.promote_ephemeral_session(chat.session.id)


async def test_save_waits_for_a_wakes_own_agent_to_wind_down(chat, monkeypatch):
    """Its row says done a moment before its worker lets go of the store."""
    from tldw_chatbook.Agents.agent_service import AgentService

    ended, gate, real = Event(), Event(), AgentService._set_terminal_status
    chat.wake.wire()

    def slow(self, run_id, *args, **kwargs):
        settled = real(self, run_id, *args, **kwargs)
        run = self.db.get_run_metadata(run_id)
        if (
            self.db.is_memory_db
            and run["agent_kind"] == "subagent"
            and chat.gateway.main_requests
        ):
            ended.set()
            gate.wait(20)
        return settled

    monkeypatch.setattr(AgentService, "_set_terminal_status", slow)
    _scripted_main(
        chat, monkeypatch, _fence("spawn_subagent", {"task": "check it"}), "waiting"
    )
    await _run_agent(chat)
    try:
        assert await _settle(ended.is_set)
        await _settle(lambda: not chat.wake.delivering_session_ids(), 5)
        assert not _save_allowed(chat)
    finally:
        gate.set()
    await _finish()
    assert await _settle(lambda: _save_allowed(chat))


async def test_a_retirement_error_leaves_no_save_in_progress(chat, monkeypatch):
    _autowake(monkeypatch, False)
    chat.wake.wire()
    await _run_agent(chat)
    launches = chat.bridge.starting_launches

    def fail(_conversation_id):
        raise RuntimeError("close failed")

    with monkeypatch.context() as patched:
        patched.setattr(launches, "forget", fail)
        with pytest.raises(RuntimeError, match="close failed"):
            chat.store.promote_ephemeral_session(chat.session.id)
    assert not chat.store._ephemeral_promotion_reservations
    assert not chat.wake._pending.get(chat.session.id)


# --- AC#3: what Save keeps ----------------------------------------------------


async def test_save_keeps_the_request_and_drops_the_private_result(chat, monkeypatch):
    _autowake(monkeypatch, False)
    chat.wake.wire()
    run_id = await _run_agent(chat)
    assert await _settle(lambda: chat.wake.has_pending(chat.session.id))
    private = _private(chat)
    saved_id = chat.store.promote_ephemeral_session(chat.session.id)
    assert saved_id

    [row] = [
        row
        for row in chat.store.messages_for_session(chat.session.id)
        if is_delegated_message(row)
    ]
    assert (row.content, row.metadata.delegated_run_id) == ("only task", None)
    text = str(_dump(chat))
    assert "only task" in text
    assert run_id not in text and "child result" not in text
    assert not chat.wake.has_pending(chat.session.id)
    with pytest.raises(sqlite3.ProgrammingError):
        private.get_run(run_id)

    _autowake(monkeypatch, True)
    chat.wake.retry_soon()
    assert await _quiet(lambda: chat.gateway.main_requests, 0.7)


async def test_failed_save_loses_nothing(chat, monkeypatch):
    _autowake(monkeypatch, False)
    chat.wake.wire()
    run_id = await _run_agent(chat)

    def fail(*_args, **_kwargs):
        raise sqlite3.OperationalError("disk I/O error")

    with monkeypatch.context() as patch:
        patch.setattr(
            chat.store.persistence, "promote_console_conversation_bundle", fail
        )
        with pytest.raises(sqlite3.OperationalError):
            chat.store.promote_ephemeral_session(chat.session.id)
    assert chat.session.ephemeral
    _autowake(monkeypatch, True)
    chat.wake.retry_soon()
    assert await _settle(lambda: _delivered(chat, run_id))
    assert len(chat.gateway.main_requests) == 1


@pytest.mark.parametrize("ending", ["save", "close"])
async def test_a_result_read_after_the_chat_ended_is_dropped(
    chat, monkeypatch, ending
):
    _autowake(monkeypatch, False)
    run_id = await _run_agent(chat)
    scope = chat.bridge.starting_launches.private_scope(chat.session.id)
    rows = scope.store.pending_wake_results(chat.session.id)
    assert [row["id"] for row in rows] == [run_id]
    if ending == "save":
        assert chat.store.promote_ephemeral_session(chat.session.id)
    else:
        close_controller_session(chat.controller, chat.session.id)
        chat.bridge.starting_launches.forget(chat.session.id)
    chat.wake.private.stage(chat.session.id, scope, rows)
    assert not chat.wake.has_pending(chat.session.id)


async def test_agents_of_a_private_wake_cannot_report_progress(chat, monkeypatch):
    """A report would sit in the inbox that Save copies."""
    from tldw_chatbook.Agents.fleet_coordinator import FleetCoordinator

    bound = []
    real = FleetCoordinator.bind_progress_sender

    def bind(self, *args, **kwargs):
        bound.append(kwargs)
        return real(self, *args, **kwargs)

    monkeypatch.setattr(FleetCoordinator, "bind_progress_sender", bind)
    spawn = _fence("spawn_subagent", {"task": "check it"})
    _scripted_main(chat, monkeypatch, spawn, "started", spawn, "started too")
    chat.wake.wire()
    run_id = await _run_agent(chat)
    assert await _settle(lambda: _delivered(chat, run_id))
    assert await _settle(lambda: len(chat.gateway.child_requests) == 2)
    await _finish()
    assert bound == []

    # An ordinary turn's agent in the same chat still may.
    assert await _settle(lambda: not chat.wake.delivering_session_ids())
    _autowake(monkeypatch, False)
    _scripted_main(chat, monkeypatch, spawn, "started")
    await chat.controller.submit_draft("a question", session_id=chat.session.id)
    await _finish()
    assert bound


# --- AC#4: reading it ---------------------------------------------------------


async def test_result_is_readable_until_save_without_autowake(chat, monkeypatch):
    _autowake(monkeypatch, False)
    chat.wake.wire()
    run_id = await _run_agent(chat)
    other = chat.store.create_session(title="Other", ephemeral=True)
    bridge = chat.bridge
    assert [row["id"] for row in bridge.subagent_history_page(chat.session.id)] == [
        run_id
    ]
    assert [row["id"] for row in bridge.subagent_runs(chat.session.id)] == [run_id]
    record = bridge.subagent_run(run_id)
    assert (record["result"], record["conversation_id"]) == (
        "child result", chat.session.id,
    )
    assert bridge.subagent_history_page(other.id) == []

    saved_id = chat.store.promote_ephemeral_session(chat.session.id)
    assert bridge.subagent_run(run_id) is None
    assert bridge.subagent_history_page(chat.session.id) == []
    assert bridge.subagent_history_page(saved_id) == []


async def test_history_pages_run_across_both_stores(chat, monkeypatch):
    _autowake(monkeypatch, False)
    first = await _run_agent(chat, "@one")
    saved = chat.db.create_run(
        conversation_id=chat.session.id, agent_kind="subagent", task="ordinary",
    )
    second = await _run_agent(chat, "@two")
    page, seen, before = chat.bridge.subagent_history_page, [], None
    while rows := page(chat.session.id, before=before, limit=1):
        seen += [row["id"] for row in rows]
        before = (rows[-1]["created_at"], rows[-1]["id"])
    assert seen == [second, saved, first]


# --- AC#5: a lost signal ------------------------------------------------------


async def test_a_result_with_a_lost_signal_is_delivered_once(chat, monkeypatch):
    monkeypatch.setattr(
        type(chat.bridge), "_notify_fleet_activity", lambda *_args: None
    )
    chat.wake.wire()
    run_id = await _run_agent(chat)
    assert await _settle(lambda: _delivered(chat, run_id))
    chat.wake.retry_soon()
    assert await _quiet(lambda: len(chat.gateway.main_requests) > 1, 0.7)


async def test_an_unread_store_is_read_again_at_the_next_change(chat, monkeypatch):
    chat.wake.wire()
    failures = [sqlite3.OperationalError("locked")] * 2
    real = type(chat.db).pending_wake_results

    def flaky(self, conversation_id):
        if self.is_memory_db and failures:
            raise failures.pop()
        return real(self, conversation_id)

    monkeypatch.setattr(type(chat.db), "pending_wake_results", flaky)
    run_id = await _run_agent(chat)
    assert await _settle(lambda: not failures)
    chat.wake.retry_soon()
    assert await _settle(lambda: _delivered(chat, run_id))


async def test_an_unproven_end_wakes_nothing_and_is_shown_for_review(chat, monkeypatch):
    _autowake(monkeypatch, False)
    chat.wake.wire()
    run_id = await _run_agent(chat)
    assert await _settle(lambda: chat.wake.has_pending(chat.session.id))
    with _private(chat).transaction() as conn:
        conn.execute("UPDATE agent_runs SET queued_settled_at=NULL")
    chat.wake.private.retire(chat.session.id)
    _autowake(monkeypatch, True)
    chat.wake.retry_soon()
    # No restart will ever look at this store, so it is said now, and once.
    chain_id = _private(chat).get_run(run_id)["work_chain_id"]
    read = _private(chat).automatic_work.snapshot
    assert await _settle(lambda: read(chain_id).status == "review_required")
    assert read(chain_id).pause_reason == "interrupted_work"
    assert await _settle(lambda: not chat.wake.has_pending(chat.session.id))
    chat.wake.retry_soon()
    assert await _quiet(lambda: chat.wake.has_pending(chat.session.id), 0.7)
    assert not _delivered(chat, run_id)


async def test_an_unproven_end_being_reviewed_is_not_offered_again(chat, monkeypatch):
    """A read between dropping the result and pausing its chain."""
    _autowake(monkeypatch, False)
    chat.wake.wire()
    run_id = await _run_agent(chat)
    assert await _settle(lambda: chat.wake.has_pending(chat.session.id))
    [row] = _private(chat).pending_wake_results(chat.session.id)
    chat.wake._pending.pop(chat.session.id)
    scope = chat.wake.private._launches().private_scope(chat.session.id)
    chat.wake.private.stage(chat.session.id, scope, [{**row, "unproven": True}])
    assert row["id"] == run_id and not chat.wake.has_pending(chat.session.id)


# --- continuing it ------------------------------------------------------------


async def test_ordinary_main_cannot_continue_a_private_agent(chat, monkeypatch):
    _autowake(monkeypatch, False)
    run_id = await _run_agent(chat)
    agents = len(chat.gateway.child_requests)
    _scripted_main(
        chat, monkeypatch,
        _fence("send_to_agent", {"id": run_id, "message": "go on"}), "ok",
    )
    await chat.controller.submit_draft("continue it", session_id=chat.session.id)
    await _finish()
    [_, told] = chat.gateway.main_requests
    assert "original run scope" in str(told)
    assert len(chat.gateway.child_requests) == agents


async def test_its_own_wake_can_continue_a_private_agent(chat, monkeypatch):
    _autowake(monkeypatch, False)
    chat.wake.wire()
    run_id = await _run_agent(chat)
    _scripted_main(
        chat, monkeypatch,
        _fence("send_to_agent", {"id": run_id, "message": "go on"}), "ok",
    )
    _autowake(monkeypatch, True)
    chat.wake.retry_soon()
    assert await _settle(lambda: len(chat.gateway.child_requests) == 2)
    await _finish()
    runs = _private(chat).list_runs(chat.session.id, agent_kind="subagent")
    [resumed] = [run for run in runs if run["resumed_from_run_id"]]
    assert resumed["resumed_from_run_id"] == run_id
    assert await _settle(lambda: not chat.wake.delivering_session_ids())
