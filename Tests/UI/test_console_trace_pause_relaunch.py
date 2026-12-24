"""TASK-34100.3.1 AC#4 and TASK-34100.3.1.3: what a relaunch shows after a trace pause.

The live finding: a saved Kimi chat's third send stopped before the provider
on "Trace capture blocked" (the trace planner refused the request's surface).
Send without capture then answered it. After a relaunch, the blocked attempt's
"Error · failed" row was drawn on turn 1's reply in one run and on turn 2's in
another (``setup-wizard-ux-qa/evidence/g3-verify-k3/24``, ``g3-r2-k3/25``).

These tests mount the real ``ChatScreen`` with its real controller, store,
agent bridge, AgentRunsDB, trace service and a file-backed ChaChaNotes
database. Only the provider HTTP call is replaced (the real Moonshot response
builder runs on it, see ``test_console_moonshot_reasoning_reply``). The third
send is refused by the real planner: from turn 3 on, the replay drops every
saved reasoning checkpoint, a really changed history (the shape
``test_console_trace_retry_refusal`` pins).

The relaunch is rebuilt from the databases with fresh handles through the
production hydration (``_console_messages_from_conversation_tree`` plus
``restore_persisted_session``, then the resume marker overlay), so restored
nodes get fresh native ids as they do after a real restart.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from Tests.agent_runs_owner import owned_agent_runs_db
from Tests.UI.app_factory import _build_test_app
from Tests.UI.test_console_blocked_send_recovery import _until
from Tests.UI.test_console_moonshot_reasoning_reply import (
    TRACE_BLOCKED,
    _mounted_console,
    _send,
    _wait_for_turns,
)
from Tests.UI.test_console_trace_retry_refusal import (
    _drop_replay_from_turn_three,
    _first_replies,
    _replies,
    _screen,
)
from tldw_chatbook.Chat.chat_conversation_service import ChatConversationService
from tldw_chatbook.Chat.chat_persistence_service import ChatPersistenceService
from tldw_chatbook.Chat.console_agent_bridge import ConsoleAgentBridge
from tldw_chatbook.Chat.console_chat_models import ConsoleMessageRole
from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore
from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
from tldw_chatbook.UI.Screens.chat_screen import ChatScreen

pytestmark = pytest.mark.bootstrap_profile

#: The blocked attempt's error step, as ``provider_failures`` words it.
TRACE_FAILURE_ROW = "trace capture could not be saved"


async def _pause_the_third_send(h) -> str:
    """Two answered turns, then a third send the trace planner refuses."""
    saved = h.store.ensure_session()
    for turn, text in enumerate(("Say hello", "And again"), 1):
        await _send(h, text)
        await _until(
            h.pilot,
            lambda turn=turn: _replies(h, saved.id) == _first_replies(turn),
            timeout=30.0,
            what=f"turn {turn} did not reply",
        )
    await _send(h, "Once more")
    await _until(
        h.pilot,
        lambda: TRACE_BLOCKED in _screen(h),
        timeout=30.0,
        what="the changed saved replay did not stop at the trace pause",
    )
    assert len(h.calls) == 2, "the refused send must not reach the provider"
    return saved.id


def _conversation_id(h, session_id: str) -> str:
    session = next(row for row in h.store.sessions() if row.id == session_id)
    assert session.persisted_conversation_id is not None
    return session.persisted_conversation_id


def _relaunch_transcript(
    chat_db_path: Path, runs_db_path: str, conversation_id: str
) -> list:
    """The transcript a restart rebuilds: fresh handles, production hydration."""
    db = CharactersRAGDB(chat_db_path, "task-34100-3-1-relaunch")
    agent_db = owned_agent_runs_db(runs_db_path, client_id="task-34100-3-1-relaunch")
    try:
        tree = ChatConversationService(db).get_conversation_tree(
            conversation_id, depth_cap=10_000, root_limit=10_000
        )
        screen = ChatScreen(_build_test_app())
        screen.app_instance.chachanotes_db = db
        nodes = screen._console_messages_from_conversation_tree(tree)
        store = ConsoleChatStore(persistence=ChatPersistenceService(db))
        leaf = db.get_conversation_by_id(conversation_id).get("active_leaf_message_id")
        session = store.restore_persisted_session(
            title="relaunch",
            workspace_id=None,
            persisted_conversation_id=conversation_id,
            all_nodes=nodes,
            active_leaf_persisted_id=leaf,
        )
        restored = store.messages_for_session(session.id)
        # Production hydration, not the persisted-id-as-native-id shortcut
        # (lessons-testing-evidence: "A restore helper that reuses persisted
        # ids as native ids hides relaunch bugs").
        assert any(
            message.persisted_message_id and message.id != message.persisted_message_id
            for message in restored
        )
        screen._console_agent_bridge = ConsoleAgentBridge(
            agent_runs_db=agent_db, store=store, provider_gateway=None
        )
        markers = screen._agent._inject_resume_agent_markers(restored, conversation_id)
        store.apply_resume_marker_overlay(session.id, markers)
        return list(store.messages_for_session(session.id))
    finally:
        db.close_connection()


def _error_rows_by_reply(transcript: list) -> dict[str, list[str]]:
    """Each assistant reply's content -> the blocked attempt's rows under it.

    The row is the run's error step (drawn live as "Error · failed"); its
    text is the trace-persistence failure copy (``provider_failures``).
    """
    rows: dict[str, list[str]] = {}
    owner = None
    for message in transcript:
        if message.role is ConsoleMessageRole.ASSISTANT:
            owner = message.content
            rows.setdefault(owner, [])
        elif (
            message.role is ConsoleMessageRole.TOOL
            and TRACE_FAILURE_ROW in message.content
        ):
            rows.setdefault(owner, []).append(message.content)
    return rows


@pytest.mark.asyncio
async def test_blocked_attempt_error_row_stays_on_its_turn_after_relaunch(
    tmp_path, monkeypatch
) -> None:
    """AC#4: the blocked attempt's error row is drawn on turn 3's reply.

    On dev it was drawn on turn 1's: the three answering runs show no rows,
    so their empty blocks never claimed their replies, and the blocked run
    (its anchor never recorded) took the oldest unclaimed reply.
    """
    _drop_replay_from_turn_three(monkeypatch)
    async with _mounted_console(
        tmp_path, monkeypatch, provider="moonshot", model="kimi-k3"
    ) as h:
        session_id = await _pause_the_third_send(h)
        await h.pilot.click("#console-trace-send-without")
        await _until(
            h.pilot,
            lambda: _replies(h, session_id) == _first_replies(3),
            timeout=30.0,
            what="Send without capture did not answer the paused send",
        )
        # The reply text lands before its run's anchor is written.
        await _wait_for_turns(h, session_id)
        conversation_id = _conversation_id(h, session_id)
        runs_db = h.controller._agent_bridge._db
        runs_db_path = runs_db.db_path_str
        runs = runs_db.list_runs(conversation_id, include_superseded=False)
        # The mechanism the fix addresses: the blocked attempt is a primary run
        # with no recorded reply, between the runs that answered turns 2 and 3.
        anchors = [run["assistant_message_id"] for run in reversed(runs)]
        assert len(anchors) == 4 and anchors[2] is None and None not in (
            anchors[0],
            anchors[1],
            anchors[3],
        ), anchors

    transcript = _relaunch_transcript(
        tmp_path / "chat.sqlite", runs_db_path, conversation_id
    )

    rows = _error_rows_by_reply(transcript)
    replies = _first_replies(3)
    assert rows.get(replies[2]), f"the blocked attempt's error row is missing: {rows}"
    assert rows.get(replies[0]) == [] and rows.get(replies[1]) == [], rows


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "plain_turns", [(2,), (1, 2)], ids=["turn-2-plain", "turns-1-and-2-plain"]
)
async def test_a_blocked_attempt_after_plain_path_turns_stays_on_its_turn_after_relaunch(
    tmp_path, monkeypatch, plain_turns
) -> None:
    """Code review item 1: turns sent with the ``[console] agent_runtime``
    kill-switch off take the plain path, which records no agent run, so their
    replies are unclaimed after a relaunch. The blocked attempt took the
    oldest of them: reply 2 when only turn 2 was plain, reply 1 when turns 1
    and 2 were. Their replies are saved as finished (``complete``); the
    attempt's own reply never finished on its own. The trace service really
    refuses turn 3's surface, as it does in production (an OpenAI chat, so
    the refusal does not depend on Kimi's replay).
    """
    from Tests.Chat.test_console_trace_action_calls import _refuse_next_reservation

    async with _mounted_console(
        tmp_path, monkeypatch, provider="openai", model="gpt-4.1"
    ) as h:

        def kill_switch(enabled: bool) -> None:
            # ``[console] agent_runtime``, applied to the controller now: left
            # to the next periodic sync, a loaded run sent turn 3 while the
            # controller still had the plain path's setting (re-review).
            h.console._console_config()["agent_runtime"] = enabled
            h.console._sync_console_chat_core_state()
            assert h.controller._agent_runtime_enabled is enabled

        session_id = h.store.ensure_session().id
        for turn, text in enumerate(("Say hello", "And again"), 1):
            kill_switch(turn not in plain_turns)
            await _send(h, text)
            await _until(
                h.pilot,
                lambda turn=turn: _replies(h, session_id) == _first_replies(turn),
                timeout=30.0,
                what=f"turn {turn} did not reply",
            )
        kill_switch(True)
        _refuse_next_reservation(monkeypatch)
        await _send(h, "Once more")
        await _until(
            h.pilot,
            lambda: TRACE_BLOCKED in _screen(h),
            timeout=30.0,
            what="the refused surface did not stop at the trace pause",
        )
        assert len(h.calls) == 2, "the refused send must not reach the provider"
        await h.pilot.click("#console-trace-send-without")
        await _until(
            h.pilot,
            lambda: _replies(h, session_id) == _first_replies(3),
            timeout=30.0,
            what="Send without capture did not answer the paused send",
        )
        await _wait_for_turns(h, session_id)
        conversation_id = _conversation_id(h, session_id)
        runs_db = h.controller._agent_bridge._db
        runs_db_path = runs_db.db_path_str
        anchors = [
            run["assistant_message_id"]
            for run in reversed(runs_db.list_runs(conversation_id, include_superseded=False))
        ]
        # The plain turns recorded no run; the attempt's anchor is NULL.
        agent_turns = 2 - len(plain_turns)
        assert len(anchors) == agent_turns + 2, anchors
        assert anchors[agent_turns] is None and None not in (
            *anchors[:agent_turns],
            anchors[-1],
        ), anchors

    transcript = _relaunch_transcript(
        tmp_path / "chat.sqlite", runs_db_path, conversation_id
    )

    replies = _first_replies(3)
    assert [
        message.assistant_generation_state
        for message in transcript
        if message.role is ConsoleMessageRole.ASSISTANT
    ] == ["complete"] * 3
    rows = _error_rows_by_reply(transcript)
    assert rows.get(replies[2]), f"the blocked attempt's error row is missing: {rows}"
    assert rows.get(replies[0]) == [] and rows.get(replies[1]) == [], rows


@pytest.mark.asyncio
async def test_a_blocked_turn_after_unrecorded_reply_ids_stays_on_its_turn_after_relaunch(
    tmp_path, monkeypatch
) -> None:
    """Re-review item 1 through the real stack: turn 1's run finished but
    its reply id was not recorded (``_record_run_assistant_message`` logs
    and swallows a failed write; a kill before it leaves the same row, live
    ``g04v6-vk/14``), turn 2 paused on the trace card and Send without
    capture answered it, again with its reply id unrecorded, then turn 3
    was answered normally. Turn 1's finished run was read as an attempt, so
    turn 2's error row was drawn under reply 1.
    """
    from Tests.Chat.test_console_trace_action_calls import _refuse_next_reservation
    from tldw_chatbook.Chat.console_agent_bridge import ConsoleAgentBridge

    record = ConsoleAgentBridge.record_run_assistant_message
    writes: list[str] = []

    def refuse_two(self, run_id, persisted_id):
        writes.append(run_id)
        if len(writes) <= 2:  # turn 1's run, then Send without capture's
            raise RuntimeError("fixture: anchor write refused")
        return record(self, run_id, persisted_id)

    monkeypatch.setattr(ConsoleAgentBridge, "record_run_assistant_message", refuse_two)
    async with _mounted_console(
        tmp_path, monkeypatch, provider="openai", model="gpt-4.1"
    ) as h:
        session_id = h.store.ensure_session().id
        await _send(h, "Say hello")
        await _until(
            h.pilot,
            lambda: _replies(h, session_id) == _first_replies(1),
            timeout=30.0,
            what="turn 1 did not reply",
        )
        _refuse_next_reservation(monkeypatch)
        await _send(h, "And again")
        await _until(
            h.pilot,
            lambda: TRACE_BLOCKED in _screen(h),
            timeout=30.0,
            what="the refused surface did not stop at the trace pause",
        )
        await h.pilot.click("#console-trace-send-without")
        await _until(
            h.pilot,
            lambda: _replies(h, session_id) == _first_replies(2),
            timeout=30.0,
            what="Send without capture did not answer the paused send",
        )
        await _wait_for_turns(h, session_id)
        await _send(h, "Once more")
        await _until(
            h.pilot,
            lambda: _replies(h, session_id) == _first_replies(3),
            timeout=30.0,
            what="turn 3 did not reply",
        )
        await _wait_for_turns(h, session_id)
        conversation_id = _conversation_id(h, session_id)
        runs_db = h.controller._agent_bridge._db
        runs_db_path = runs_db.db_path_str
        runs = [
            (run["status"], run["assistant_message_id"])
            for run in reversed(runs_db.list_runs(conversation_id, include_superseded=False))
        ]
        assert [status for status, _anchor in runs] == ["done", "error", "done", "done"], runs
        assert [anchor is None for _status, anchor in runs] == [True, True, True, False], runs

    transcript = _relaunch_transcript(
        tmp_path / "chat.sqlite", runs_db_path, conversation_id
    )

    replies = _first_replies(3)
    rows = _error_rows_by_reply(transcript)
    assert rows.get(replies[1]), f"the blocked attempt's error row is missing: {rows}"
    assert rows.get(replies[0]) == [] and rows.get(replies[2]) == [], rows


class _StillUnknownDelivery(AssertionError):
    """The TASK-34100.3.1.3 defect (ex AC#6), exactly as observed on dev 2df861ec7d."""


@pytest.mark.xfail(
    strict=True,
    raises=_StillUnknownDelivery,
    reason=(
        "TASK-34100.3.1.3 (split from TASK-34100.3.1 AC#6, owner ruling "
        "2026-11-28, option (a)): the agent path writes the durable "
        "dispatch_started checkpoint before its first trace reservation; "
        "moving that transition to the first provider-adapter admission "
        "(ADR-079 amendment first) makes a relaunch read 'not contacted'."
    ),
)
@pytest.mark.asyncio
async def test_relaunch_during_a_pre_provider_trace_pause_is_not_unknown_delivery(
    tmp_path, monkeypatch
) -> None:
    """TASK-34100.3.1.3: a relaunch during the pause says "not contacted".

    The agent path moves the durable dispatch checkpoint to
    ``dispatch_started`` before the first trace reservation, so the pause
    holds a ``dispatch_started`` owner although no call left the app. The
    card's Impact line and a relaunch both read that as unknown delivery.

    Strict xfail, narrowed to that exact observation: if the pause is not
    reached, or anything else differs, the test fails; once the defect is
    fixed it XPASSes and the marker must go.
    """
    from tldw_chatbook.Chat.console_dispatch_repository import (
        ConsoleDispatchRepository,
    )

    _drop_replay_from_turn_three(monkeypatch)
    async with _mounted_console(
        tmp_path, monkeypatch, provider="moonshot", model="kimi-k3"
    ) as h:
        session_id = await _pause_the_third_send(h)
        conversation_id = _conversation_id(h, session_id)
        screen = _screen(h)
        impact = next(
            (line.strip(" │") for line in screen.splitlines() if "Impact:" in line),
            "",
        )
        # A relaunch now: a fresh handle reconciles the durable owner.
        relaunched = CharactersRAGDB(tmp_path / "chat.sqlite", "relaunch-probe")
        try:
            recovery = ConsoleDispatchRepository(relaunched).reconcile_for_session(
                conversation_id
            )
        finally:
            relaunched.close_connection()

    observed = {
        "card impact": impact,
        "relaunch kind": getattr(getattr(recovery, "kind", None), "value", None),
        "relaunch copy": getattr(recovery, "visible_copy", None),
        "relaunch warning": getattr(recovery, "warning", None),
    }
    if (
        "not known whether the provider was contacted" in impact
        and observed["relaunch kind"] == "dispatch_started"
        and "duplicate" in (observed["relaunch warning"] or "")
    ):
        raise _StillUnknownDelivery(observed)
    assert "The provider was not contacted" in impact, observed
    assert recovery is not None, observed
    assert recovery.kind.value == "accepted", observed
    assert recovery.visible_copy != "Response delivery status is unknown.", observed
    assert "duplicate" not in recovery.warning, observed
