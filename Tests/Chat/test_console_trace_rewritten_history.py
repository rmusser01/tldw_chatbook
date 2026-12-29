"""TASK-33621.29 / TASK-33621.7: captured sends after a rewritten history.

Compact now and Edit & resend both change the provider-visible history
without a captured call that records the change. Compact now drops the
compacted turns (the memory travels as a system message). Edit &
resend's own call is dispatched with capture off. The next captured send
therefore carried a rewrite of the recorded surface's tail together with the
new turn. The trace planner admits only an append or a one-item replacement,
so it refused that send with ``unsupported_surface_change``. Every later send
in the chat then stopped at the "Trace capture blocked" card.

These tests drive the real ``ConsoleChatController``, ``ConsoleChatStore``,
SQLite database, ``ConsoleProviderGateway`` request preparation,
``ConsoleCompactionService`` and ``ConsoleTraceBoundaryFactory``. Only the
provider adapter at the bottom of the gateway is a recorder. The agent path
is the Console default; the plain-provider path is what character chats and
``[console] agent_runtime = false`` take.
"""

from __future__ import annotations

import pytest
import pytest_asyncio

from Tests.Chat.conftest import (
    console_test_database_owners,
    open_console_test_agent_runs,
)
from Tests.Chat.test_console_send_diagnostics import sinks  # noqa: F401
from Tests.Chat.test_console_trace_current_turn_transforms import (  # noqa: F401
    make_database,
    make_gateway,
    trace_harness,
)
from tldw_chatbook.Chat import console_trace_rewritten_tail
from tldw_chatbook.Chat.chat_conversation_service import ChatConversationService
from tldw_chatbook.Chat.console_agent_bridge import ConsoleAgentBridge
from tldw_chatbook.Chat.console_chat_models import ConsoleMessageRole, ConsoleRunStatus
from tldw_chatbook.Chat.console_context_compaction import ConsoleCompactionService
from tldw_chatbook.Chat.console_context_policy import (
    ConsoleContextPolicyOverrides,
    ContextBudgetMode,
    ContextCompactionMode,
)
from tldw_chatbook.Chat.console_conversation_hydration import (
    console_messages_from_conversation_tree,
)
from tldw_chatbook.Chat.console_prepared_request import MEMORY_OPEN_TAG
from tldw_chatbook.Chat.console_trace_native_reader import ConsoleTraceNativeReader
from tldw_chatbook.Chat.console_trace_runtime import ConsoleTraceBoundaryFactory

pytestmark = pytest.mark.bootstrap_profile

SESSION = "session-1"
_LONG = "detail " * 200


@pytest_asyncio.fixture(params=["agent", "plain"])
async def harness(trace_harness, tmp_path, request, monkeypatch):  # noqa: F811
    """``trace_harness`` on the agent path (default) or the plain path.

    The shared factory builds the controller around a checkpoint-observing
    gateway double and swaps the real gateway in afterwards. Production
    builds the compaction service from the real gateway, so rebuild it here
    from the gateway the controller now uses. ``rechecks`` records each time
    dispatch binding rechecks a rewritten-tail proof.
    """

    rechecks = []
    validate = console_trace_rewritten_tail.validate_rewritten_tail

    def recheck(*args, **kwargs):
        rechecks.append(kwargs["witness"])
        return validate(*args, **kwargs)

    monkeypatch.setattr(
        console_trace_rewritten_tail, "validate_rewritten_tail", recheck
    )
    trace_harness.rechecks = rechecks
    controller = trace_harness.controller
    async with console_test_database_owners() as own_database:
        if request.param == "agent":
            runs, owner = open_console_test_agent_runs(
                tmp_path / "agent_runs.sqlite", client_id="task33621"
            )
            own_database(runs, controller, execution_owner=owner)
            controller.update_agent_runtime(
                enabled=True,
                bridge=ConsoleAgentBridge(
                    agent_runs_db=runs,
                    store=trace_harness.store,
                    provider_gateway=trace_harness.gateway,
                ),
            )
        controller._compaction_service = ConsoleCompactionService(
            controller._context_repository, trace_harness.gateway
        )
        trace_harness.path = request.param
        yield trace_harness


async def _send(harness, text: str, *, session: str = SESSION):
    sent_before = len(harness.entries)
    reserved_before = len(harness.boundaries)
    result = await harness.controller.submit_draft(text, session_id=session)
    return result, harness.entries[sent_before:], harness.boundaries[reserved_before:]


def _assert_captured(harness, result, sent, reserved, *, session=SESSION) -> None:
    """The send reached the provider once, with its trace call reserved."""

    assert harness.failures == [], "trace reservation was refused"
    assert result.terminal_status is ConsoleRunStatus.COMPLETED, result
    # No decision card: the turn is not held for a trace-capture choice.
    assert harness.controller.run_state_for(session).status is not (
        ConsoleRunStatus.BLOCKED
    )
    assert harness.store.preparation_for_session(session) is None
    assert len(sent) == 1, "the provider must be contacted exactly once"
    assert len(reserved) == 1, "the send must reserve exactly one trace call"
    user = harness.store.get_message(result.user_message_id)
    calls = ConsoleTraceNativeReader(harness.db).read_calls(user.persisted_message_id)
    assert len(calls) == 1
    # Capture stayed on: the trace holds exactly what the provider received.
    assert calls[0].capture.request["messages_payload"] == sent[0]


def _restart_trace_runtime(harness) -> None:
    """Drop every in-memory surface checkpoint, as an app restart does."""

    harness.factory = ConsoleTraceBoundaryFactory(harness.db)


async def _four_long_turns(harness, *, transformed_last=False) -> list:
    results = []
    for index in range(4):
        prefix = "alias " if transformed_last and index == 3 else ""
        result, sent, reserved = await _send(harness, f"{prefix}q{index}: {_LONG}")
        _assert_captured(harness, result, sent, reserved)
        if prefix:
            assert sent[0][-1]["content"].startswith("expanded q3:")
        results.append(result)
    return results


@pytest.mark.asyncio
# The plain Capture-On path dispatches the request frozen at admission, so the
# memory never reaches it and nothing is rewritten there (TASK-37417).
@pytest.mark.parametrize("harness", ["agent"], indirect=True)
@pytest.mark.parametrize(
    ("restart", "transformed_last"),
    [(False, False), (True, False), (False, True)],
    ids=["warm", "restarted", "transformed"],
)
async def test_captured_sends_after_compact_now_keep_trace_capture(
    harness, restart, transformed_last
):
    """AC#1/#2 of TASK-33621.29 through the real store and trace planner."""
    harness.store.set_session_context_policy_overrides(
        SESSION,
        ConsoleContextPolicyOverrides(
            budget_mode=ContextBudgetMode.CUSTOM,
            custom_budget_tokens=1_800,
            compaction_mode=ContextCompactionMode.OFF,
            summary_max_tokens=100,
        ),
    )
    await _four_long_turns(harness, transformed_last=transformed_last)

    succeeded, copy = await harness.controller.compact_context_now(SESSION)
    assert succeeded is True, copy
    if restart:
        _restart_trace_runtime(harness)

    result, sent, reserved = await _send(harness, "after compaction")
    _assert_captured(harness, result, sent, reserved)
    # Dispatch binding rechecked the memory-anchored proof once.
    assert [witness.memory_anchor for witness in harness.rechecks] == [True]
    # The memory replaced the compacted turns in what the provider received.
    contents = [row["content"] for row in sent[0]]
    assert not any(str(content).startswith("q0:") for content in contents)
    assert contents[-1] == "after compaction"
    user = harness.store.get_message(result.user_message_id)
    (call,) = ConsoleTraceNativeReader(harness.db).read_calls(user.persisted_message_id)
    # The trace keeps the memory the provider received in their place.
    assert str(call.capture.request["system_message"]).startswith(MEMORY_OPEN_TAG)

    following, sent, reserved = await _send(harness, "and again")
    _assert_captured(harness, following, sent, reserved)
    assert [row["content"] for row in sent[0]][-1] == "and again"
    assert len(harness.rechecks) == 1, "a plain append needs no rewrite proof"


@pytest.mark.asyncio
@pytest.mark.parametrize("harness", ["agent"], indirect=True)
@pytest.mark.parametrize("action", ["compact", "regenerate", "edit"])
async def test_a_saved_notice_does_not_stop_capture(harness, action):
    """TASK-56408: a cancelled citation repair saves a notice below its reply.

    Without the notice, each of these requests was captured before.
    """
    harness.store.set_session_context_policy_overrides(
        SESSION,
        ConsoleContextPolicyOverrides(
            budget_mode=ContextBudgetMode.CUSTOM,
            custom_budget_tokens=1_800,
            compaction_mode=ContextCompactionMode.OFF,
            summary_max_tokens=100,
        ),
    )
    for index in range(4):
        result, sent, reserved = await _send(harness, f"q{index}: {_LONG}")
        _assert_captured(harness, result, sent, reserved)
        if index == 2:
            harness.store.append_message(
                SESSION,
                role=ConsoleMessageRole.SYSTEM,
                content="Citation repair canceled by user.",
                persist=True,
            )
    controller = harness.controller
    if action == "compact":
        succeeded, copy = await controller.compact_context_now(SESSION)
        assert succeeded is True, copy
    else:
        contacted, reserved = len(harness.entries), len(harness.boundaries)
        if action == "regenerate":
            await controller.regenerate_message(result.assistant_message_id)
        else:
            await controller.edit_and_resend_message(result.user_message_id, "edited")
        assert harness.failures == [], "trace reservation was refused"
        assert len(harness.entries) == contacted + 1
        assert len(harness.boundaries) == reserved + 1

    for text in ("next", "and again"):
        result, sent, reserved = await _send(harness, text)
        _assert_captured(harness, result, sent, reserved)
        assert "Citation repair" not in str(sent)


@pytest.mark.asyncio
async def test_transformed_last_turn_then_edit_and_resend_keeps_capture(harness):
    """An old source pin must not shadow the independently proven edited branch."""
    first, sent, reserved = await _send(harness, "alias first")
    _assert_captured(harness, first, sent, reserved)
    assert sent[0][-1] == {"role": "user", "content": "expanded first"}

    resent = await harness.controller.edit_and_resend_message(
        first.user_message_id, "edited question"
    )
    assert resent.accepted is True

    result, sent, reserved = await _send(harness, "after the edit")
    _assert_captured(harness, result, sent, reserved)
    assert [witness.memory_anchor for witness in harness.rechecks] == [False]
    assert sent[0][-3:] == [
        {"role": "user", "content": "edited question"},
        {"role": "assistant", "content": "answer"},
        {"role": "user", "content": "after the edit"},
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("anchor", "restart"),
    [("last", False), ("middle", False), ("last", True)],
    ids=["last", "middle", "last-restarted"],
)
async def test_captured_sends_after_edit_and_resend_keep_trace_capture(
    harness, anchor, restart
):
    """AC#1/#5 of TASK-33621.7: send, Edit & resend, send again."""

    turns = await _four_long_turns(harness)
    edited = turns[-1] if anchor == "last" else turns[1]

    resent = await harness.controller.edit_and_resend_message(
        edited.user_message_id, "edited question"
    )
    assert resent.accepted is True
    assert harness.entries[-1][-1] == {"role": "user", "content": "edited question"}
    if restart:
        _restart_trace_runtime(harness)

    result, sent, reserved = await _send(harness, "after the edit")
    _assert_captured(harness, result, sent, reserved)
    # Dispatch binding rechecked the branch-anchored proof once.
    assert [witness.memory_anchor for witness in harness.rechecks] == [False]
    assert sent[0][-3:] == [
        {"role": "user", "content": "edited question"},
        {"role": "assistant", "content": "answer"},
        {"role": "user", "content": "after the edit"},
    ]

    following, sent, reserved = await _send(harness, "and again")
    _assert_captured(harness, following, sent, reserved)
    assert len(harness.rechecks) == 1, "a plain append needs no rewrite proof"


async def _long_chat(harness):
    """Open a saved 129-exchange chat and capture one more exchange in it.

    TASK-38298. Sending 130 exchanges one by one takes about 100 s, so the
    first 129 are saved directly and the chat is opened as Console opens any
    saved chat. One real captured send then records all 259 rows in the trace,
    as the 130th send of a long chat would. Returns the session id and the
    result of that send.
    """

    conversation_id = ChatConversationService(harness.db).create_conversation(
        title="Long chat", scope_type="global", state="in-progress"
    )
    parent = None
    with harness.db.transaction():
        for index in range(258):
            role = "user" if index % 2 == 0 else "assistant"
            parent = harness.db.add_message(
                {
                    "conversation_id": conversation_id,
                    "parent_message_id": parent,
                    "sender": role,
                    "role": role,
                    "content": f"{'q' if role == 'user' else 'a'}{index // 2}",
                    "timestamp": f"2026-11-12T00:{index // 60:02d}:"
                    f"{index % 60:02d}.000000+00:00",
                }
            )
    tree = ChatConversationService(harness.db).get_conversation_tree(
        conversation_id, depth_cap=10_000, root_limit=10_000
    )
    session = harness.store.restore_persisted_session(
        title="Long chat",
        workspace_id=None,
        persisted_conversation_id=conversation_id,
        all_nodes=console_messages_from_conversation_tree(tree, db=harness.db),
        active_leaf_persisted_id=parent,
        settings=harness.store.session_settings(SESSION),
    )
    harness.store.set_session_context_policy_overrides(
        session.id,
        ConsoleContextPolicyOverrides(
            budget_mode=ContextBudgetMode.CUSTOM,
            custom_budget_tokens=200_000,
            compaction_mode=ContextCompactionMode.OFF,
            summary_max_tokens=100,
        ),
    )
    result, sent, reserved = await _send(harness, "q129", session=session.id)
    _assert_captured(harness, result, sent, reserved, session=session.id)
    assert len(sent[0]) == 259
    return session.id, result


async def _rewrite_then_send(harness, session: str, *, memory_anchor: bool) -> None:
    """Send after the rewrite: captured as a chain, then a plain append."""

    result, sent, reserved = await _send(harness, "after", session=session)
    _assert_captured(harness, result, sent, reserved, session=session)
    assert [witness.memory_anchor for witness in harness.rechecks] == [memory_anchor]
    assert len(sent[0]) == 3
    assert sent[0][-1] == {"role": "user", "content": "after"}
    with harness.db.transaction() as cursor:
        (links,) = cursor.execute(
            "SELECT count(*) FROM console_trace_surface_nodes "
            "WHERE omission_reason_code = 'replacement_chain_link'"
        ).fetchone()
    assert links == 2, "259 replaced rows need two links of at most 256"

    following, sent, reserved = await _send(harness, "and again", session=session)
    _assert_captured(harness, following, sent, reserved, session=session)
    assert len(harness.rechecks) == 1, "a plain append needs no rewrite proof"


@pytest.mark.asyncio
@pytest.mark.parametrize("harness", ["agent"], indirect=True)
async def test_compact_now_in_a_chat_over_128_exchanges_keeps_trace_capture(harness):
    """TASK-38298 AC#2: 259 recorded rows, Compact now, then a send.

    One replacement may span only 256 stored sequences, so the send is
    recorded as a chained replacement.
    """

    session, _last = await _long_chat(harness)
    succeeded, copy = await harness.controller.compact_context_now(session)
    assert succeeded is True, copy

    await _rewrite_then_send(harness, session, memory_anchor=True)


@pytest.mark.asyncio
async def test_edit_first_message_of_a_chat_over_128_exchanges_keeps_capture(harness):
    """TASK-38298 AC#3: 259 recorded rows, Edit & resend on the first
    message, then a send, recorded as a chained replacement."""

    session, _last = await _long_chat(harness)
    first_user = harness.store.messages_for_session(session)[0]
    assert first_user.content == "q0"
    resent = await harness.controller.edit_and_resend_message(
        first_user.id, "edited question"
    )
    assert resent.accepted is True

    await _rewrite_then_send(harness, session, memory_anchor=False)
