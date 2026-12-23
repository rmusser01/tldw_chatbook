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
from Tests.Chat.test_console_queued_dispatch import _contents, _idle, _queue, _resume
from tldw_chatbook.Chat.console_queued_delegation import TemporarySaveBlocked
from tldw_chatbook.Chat.message_metadata import is_delegated_message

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
    assert await _settle(lambda: _delivered(chat, run_id), 20)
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
        assert await _settle(lambda: _delivered(chat, run_id), 20)
        assert await _settle(lambda: not chat.wake.delivering_session_ids())
        runs = _private(chat).list_runs(chat.session.id, agent_kind="subagent")
        [started] = [run for run in runs if run["id"] != run_id]
        assert started["status"] == "running"
        assert not _save_allowed(chat)
    finally:
        gate.set()
    await _finish()
    assert await _settle(lambda: _delivered(chat, started["id"]), 20)
    assert await _settle(lambda: _save_allowed(chat), 20)
    assert len(chat.gateway.main_requests) == 3
    [chain] = {
        run["work_chain_id"] for run in _private(chat).list_runs(chat.session.id)
    }
    assert _private(chat).automatic_work.snapshot(chain).used["generation"] == 2
    assert _dump(chat) == before


async def test_ordinary_work_in_the_same_chat_keeps_its_own_store(chat):
    chat.wake.wire()
    run_id = await _run_agent(chat)
    assert await _settle(lambda: _delivered(chat, run_id), 20)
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
    assert await _settle(chat.gateway.main_entered.is_set, 20)
    close_controller_session(chat.controller, chat.session.id)
    chat.bridge.starting_launches.forget(chat.session.id)
    chat.gateway.release_main.set()
    assert await _settle(lambda: not chat.wake.delivering_session_ids(), 20)
    assert marked == []
    assert not chat.wake._paused
    assert _dump(chat) == before


# --- AC#2: Save waits ---------------------------------------------------------


async def test_save_waits_for_the_wake(chat):
    chat.gateway.release_main.clear()
    chat.wake.wire()
    run_id = await _run_agent(chat)
    assert await _settle(chat.gateway.main_entered.is_set, 20)
    with pytest.raises(TemporarySaveBlocked, match="background agent activity"):
        chat.store.promote_ephemeral_session(chat.session.id)
    assert chat.session.ephemeral
    chat.gateway.release_main.set()
    assert await _settle(lambda: _delivered(chat, run_id), 20)
    assert await _settle(lambda: _save_allowed(chat), 20)
    assert chat.store.promote_ephemeral_session(chat.session.id)


async def test_the_wakes_canvas_turn_does_not_block_save(chat):
    """No dispatch record settles a wake's reply, so nothing confirmed its turn."""
    from tldw_chatbook.Chat.console_canvas_controller import ConsoleCanvasController

    canvas = ConsoleCanvasController()
    chat.store.canvas_turn_controller = canvas
    chat.store.canvas_promotion_participant = canvas
    canvas.activate_session(chat.session.id)
    chat.controller._canvas_enabled_reader = lambda: True
    chat.controller._canvas_disabled_reader = lambda: False
    chat.wake.wire()
    run_id = await _run_agent(chat)
    assert await _settle(lambda: _delivered(chat, run_id), 20)
    assert await _settle(lambda: _save_allowed(chat), 20)
    assert canvas._runs  # The wake's turn did offer canvases.
    assert {stage.state.value for stage in canvas._runs.values()} == {"committed"}
    assert chat.store.promote_ephemeral_session(chat.session.id)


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
    assert await _settle(lambda: _delivered(chat, run_id), 20)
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
    assert await _settle(lambda: _delivered(chat, run_id), 20)
    assert await _settle(lambda: len(chat.gateway.child_requests) == 2, 20)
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
    assert await _settle(lambda: _delivered(chat, run_id), 20)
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
    assert await _settle(lambda: _delivered(chat, run_id), 20)


async def test_an_unproven_end_wakes_nothing(chat, monkeypatch):
    _autowake(monkeypatch, False)
    chat.wake.wire()
    run_id = await _run_agent(chat)
    assert await _settle(lambda: chat.wake.has_pending(chat.session.id))
    with _private(chat).transaction() as conn:
        conn.execute("UPDATE agent_runs SET queued_settled_at=NULL")
    chat.wake.private.retire(chat.session.id)
    chat.wake.retry_soon()
    assert await _quiet(lambda: chat.wake.has_pending(chat.session.id), 0.7)
    assert not _delivered(chat, run_id)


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
    assert await _settle(lambda: len(chat.gateway.child_requests) == 2, 20)
    await _finish()
    runs = _private(chat).list_runs(chat.session.id, agent_kind="subagent")
    [resumed] = [run for run in runs if run["resumed_from_run_id"]]
    assert resumed["resumed_from_run_id"] == run_id
    assert await _settle(lambda: not chat.wake.delivering_session_ids(), 20)
