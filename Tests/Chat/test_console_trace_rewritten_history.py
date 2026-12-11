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

import json
import sys
from contextlib import asynccontextmanager, nullcontext
from types import SimpleNamespace

import pytest
import toml

from Tests.Agents.test_hook_permissions import _approve
from Tests.Agents.test_hook_permissions import hook_file as _hook_file
from Tests.Chat.test_console_hook_context_trace_component import (
    CONTEXT_SCRIPT,
    MARKER,
    _context,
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
from tldw_chatbook.Chat.console_chat_models import ConsoleRunStatus
from tldw_chatbook.Chat.console_context_compaction import (
    COMPACTION_INPUT_CLOSE,
    COMPACTION_INPUT_OPEN,
    TRANSCRIPT_LABEL,
    ConsoleCompactionService,
    EffectiveMemoryKind,
)
from tldw_chatbook.Chat.console_context_policy import (
    ConsoleContextPolicyOverrides,
    ContextBudgetMode,
    ContextCompactionMode,
)
from tldw_chatbook.Chat.console_conversation_hydration import (
    console_messages_from_conversation_tree,
)
from tldw_chatbook.Chat.console_prepared_request import MEMORY_OPEN_TAG
from tldw_chatbook.Chat.console_runtime import ConsoleRuntime
from tldw_chatbook.Chat.console_trace_native_reader import ConsoleTraceNativeReader
from tldw_chatbook.Chat.console_trace_runtime import ConsoleTraceBoundaryFactory
from tldw_chatbook.Chat.console_workflow_runs import native_workflow_qualified
from tldw_chatbook.Chat.message_metadata import MESSAGE_ORIGIN_HOOK
from tldw_chatbook.DB.AgentRuns_DB import AgentRunsDB

hook_file = _hook_file

pytestmark = pytest.mark.bootstrap_profile

SESSION = "session-1"
_LONG = "detail " * 200


@pytest.fixture(params=["agent", "plain"])
def harness(trace_harness, tmp_path, request, monkeypatch):  # noqa: F811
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
    if request.param == "agent":
        runs = AgentRunsDB(tmp_path / "agent_runs.sqlite", client_id="task33621")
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
    return trace_harness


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


@asynccontextmanager
async def _context_hook(harness, hook_file):
    """Give the harness's controller a real, approved UserPromptSubmit hook.

    The hook is a ``[[hooks.hook]]`` command run by the run hooks engine, as
    in ``test_console_hook_context_trace_component.py``; it prints a context
    naming the prompt it was given.
    """
    raw = toml.loads(hook_file.read_text())
    raw["hooks"] = {
        "enabled": True,
        "hook": [
            {
                "id": "context",
                "event": "UserPromptSubmit",
                "command": [sys.executable, "-c", CONTEXT_SCRIPT],
                "timeout_s": 20,
            }
        ],
    }
    hook_file.write_text(toml.dumps(raw))
    host = SimpleNamespace(app_config={})
    runtime = ConsoleRuntime(host)
    host.console_runtime = runtime
    runtime.set_chat_store(harness.store)
    _approve(runtime.ensure_hook_permissions())
    harness.controller._ensure_run_hooks = runtime.ensure_run_hooks
    harness.controller._hook_permissions_accessor = runtime.ensure_hook_permissions
    try:
        yield
    finally:
        engine = runtime.ensure_run_hooks()
        if engine is not None:
            engine.close()
            for pool in (
                engine._notify_worker,
                engine._notification_pool,
                engine._pool,
            ):
                pool.shutdown(wait=True, cancel_futures=True)
        await runtime.dispose()


def _summary_transcript(harness) -> list[tuple[str, str]]:
    """Roles and contents of the one Compact now summary request's transcript."""

    (request,) = [
        entry
        for entry in harness.entries
        if entry and str(entry[-1]["content"]).startswith(COMPACTION_INPUT_OPEN)
    ]
    text = request[-1]["content"]
    body = text.split(f"{TRANSCRIPT_LABEL}=\n", 1)[1]
    body = body.rsplit(f"\n{COMPACTION_INPUT_CLOSE}", 1)[0]
    return [
        (row["role"], row["content"])
        for row in (json.loads(line) for line in body.splitlines())
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("harness", ["agent"], indirect=True)
@pytest.mark.parametrize("hooked", [False, True], ids=["no-hook", "context-hook"])
async def test_compact_now_compacts_turns_that_carry_hook_rows(
    harness, request, hooked
):
    """TASK-33620.1.18.1.11: Compact now with a prompt hook that prints context.

    Each turn's hook row is a hook-origin SYSTEM row saved below its reply
    (TASK-33620.1.18.1.8), so the next user hangs off it. On dev 5a51ea5a37
    Compact now grouped each turn from its user to the next user, the hook
    row ended the group, and the first turn already failed the "ends with a
    complete reply" check: "There are not enough older complete turns to
    compact yet." The ``no-hook`` case is the paired control: the hooked chat
    must compact the same turns into the same memory, and the summary call
    must see the same transcript (a hook row is not provider history). The
    next captured message is then sent and traced, with its own context.
    """
    if hooked and not native_workflow_qualified():
        pytest.skip("native POSIX group custody required for a real run hook")
    harness.store.set_session_context_policy_overrides(
        SESSION,
        ConsoleContextPolicyOverrides(
            budget_mode=ContextBudgetMode.CUSTOM,
            custom_budget_tokens=1_800,
            compaction_mode=ContextCompactionMode.OFF,
            summary_max_tokens=100,
        ),
    )
    async with (
        _context_hook(harness, request.getfixturevalue("hook_file"))
        if hooked
        else nullcontext()
    ):
        turns = await _four_long_turns(harness)
        prompts = [f"q{index}: {_LONG}" for index in range(4)]
        hook_rows = [
            message
            for message in harness.store.messages_for_session(SESSION)
            if getattr(message.metadata, "origin", None) == MESSAGE_ORIGIN_HOOK
        ]
        # The hook ran for every turn, and its row sits below that turn's reply.
        assert [row.content for row in hook_rows] == (
            [_context(prompt) for prompt in prompts] if hooked else []
        )
        if hooked:
            for turn, row in zip(turns, hook_rows, strict=True):
                assert row.parent_message_id == turn.assistant_message_id

        succeeded, copy = await harness.controller.compact_context_now(SESSION)

        assert succeeded is True, copy
        assert (
            copy == "Conversation memory updated; transcript messages were unchanged."
        )
        _overrides, _global, effective = harness.controller.context_control_inputs(
            SESSION
        )
        assert effective.kind is EffectiveMemoryKind.GENERATED_PREFIX
        assert effective.memory.summary_text == "answer"
        # The same eligible older turns are replaced as without a hook: the
        # first three, ending at the third reply; the latest turn is kept.
        replies = [
            harness.store.get_message(turn.assistant_message_id).persisted_message_id
            for turn in turns
        ]
        assert effective.memory.boundary_message_id == replies[2]
        assert _summary_transcript(harness) == [
            row
            for prompt in prompts[:3]
            for row in (("user", prompt), ("assistant", "answer"))
        ]

        result, sent, reserved = await _send(harness, "after compaction")
        _assert_captured(harness, result, sent, reserved)
        assert [witness.memory_anchor for witness in harness.rechecks] == [True]
        contents = [row["content"] for row in sent[0]]
        assert not any(
            str(content).startswith(("q0:", "q1:", "q2:")) for content in contents
        )
        assert contents.count(prompts[3]) == 1, "the latest turn is kept"
        assert contents[-2:] == (
            ["after compaction", _context("after compaction")]
            if hooked
            else ["answer", "after compaction"]
        )
        assert not any(MARKER in str(content) for content in contents[:-1]), (
            "an earlier turn's hook context was replayed"
        )
        user = harness.store.get_message(result.user_message_id)
        (call,) = ConsoleTraceNativeReader(harness.db).read_calls(
            user.persisted_message_id
        )
        assert str(call.capture.request["system_message"]).startswith(MEMORY_OPEN_TAG)

        following, sent, reserved = await _send(harness, "and again")
        _assert_captured(harness, following, sent, reserved)
        assert len(harness.rechecks) == 1, "a plain append needs no rewrite proof"


def _without_summary_calls(sent):
    """The provider requests of a send, less its compaction summary call."""

    return [
        entry
        for entry in sent
        if not (entry and str(entry[-1]["content"]).startswith(COMPACTION_INPUT_OPEN))
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("harness", ["agent"], indirect=True)
@pytest.mark.parametrize("hooked", [False, True], ids=["no-hook", "context-hook"])
async def test_automatic_compaction_folds_turns_that_carry_hook_rows(
    harness, request, hooked
):
    """TASK-33620.1.18.1.11 review M1: a send's automatic fold in a hook chat.

    Automatic (and Ask, and micro) compaction count the same complete turns
    as Compact now, so on dev 5a51ea5a37 a chat whose prompt hook prints
    context never folded: every send found no complete turn. The ``no-hook``
    case is the paired control: the hooked chat folds on the same send, into
    a memory that ends at the same reply, and that send and the next ones are
    sent once and captured. (After the fold the hooked chat's next send is
    proved as a rewritten tail and the control's is a plain append; capture
    holds both ways, so only capture is asserted.)
    """
    if hooked and not native_workflow_qualified():
        pytest.skip("native POSIX group custody required for a real run hook")
    harness.store.set_session_context_policy_overrides(
        SESSION,
        ConsoleContextPolicyOverrides(
            budget_mode=ContextBudgetMode.CUSTOM,
            custom_budget_tokens=1_800,
            compaction_mode=ContextCompactionMode.AUTOMATIC,
            summary_max_tokens=100,
        ),
    )
    async with (
        _context_hook(harness, request.getfixturevalue("hook_file"))
        if hooked
        else nullcontext()
    ):
        turns, fold = [], None
        for index in range(10):
            result, sent, reserved = await _send(harness, f"q{index}: {_LONG}")
            _assert_captured(harness, result, _without_summary_calls(sent), reserved)
            turns.append(result)
            if len(_without_summary_calls(sent)) < len(sent):
                fold = index
                break

        assert fold == 7, "the control folds on its eighth send"
        _overrides, _global, effective = harness.controller.context_control_inputs(
            SESSION
        )
        assert effective.kind is EffectiveMemoryKind.GENERATED_PREFIX
        # The memory ends at a reply, the same one as without a hook.
        replies = [
            harness.store.get_message(turn.assistant_message_id).persisted_message_id
            for turn in turns
        ]
        assert effective.memory.boundary_message_id in replies
        folded = replies.index(effective.memory.boundary_message_id) + 1
        assert folded == 7, "the fold replaces every turn before the eighth"
        assert _summary_transcript(harness) == [
            row
            for index in range(folded)
            for row in (("user", f"q{index}: {_LONG}"), ("assistant", "answer"))
        ]
        for prompt in ("after the fold", "and again"):
            result, sent, reserved = await _send(harness, prompt)
            _assert_captured(harness, result, sent, reserved)
            contents = [row["content"] for row in sent[0]]
            assert not any(str(content).startswith("q0:") for content in contents)
            assert contents[-1] == (_context(prompt) if hooked else prompt)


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
