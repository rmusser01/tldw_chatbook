"""Task 16 review ratchets for continuation ownership and terminalization."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from Tests.agent_runs_owner import owned_agent_runs_db
from Tests.Chat.test_console_dispatch_continuation_handoff import (
    _continuation,
    _deepseek_acceptance,
)
from Tests.Chat.test_console_dispatch_recovery import (
    _database,
    _insert,
    _raw_semantic_corruption,
)
from tldw_chatbook.Chat.chat_persistence_service import ChatPersistenceService
from tldw_chatbook.Chat.console_agent_bridge import ConsoleAgentBridge
from tldw_chatbook.Chat.console_chat_controller import ConsoleChatController
from tldw_chatbook.Chat.console_chat_models import (
    ConsoleChatMessage,
    ConsoleDispatchRecoveryKind,
    ConsoleMessageRole,
    ConsoleRunState,
    ConsoleRunStatus,
)
from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore
from tldw_chatbook.Chat.console_dispatch_checkpoint import (
    ConsoleEgressClass,
    ConsoleResolvedDestination,
)
from tldw_chatbook.Chat.console_project_instructions import (
    ProjectInstructionControlState,
)
from tldw_chatbook.Chat.console_prompt_queue_coordinator import _PromptChain
from tldw_chatbook.Chat.console_provider_gateway import (
    ConsoleProviderGateway,
    ConsoleProviderResolution,
    ProviderToolCalls,
    ProviderTurnMetadata,
)
from tldw_chatbook.Chat.provider_continuation import (
    ContinuationRound,
    ProviderContinuationCheckpoint,
    dump_provider_continuation_json,
)


def _install_checkpoint_free_continuation(
    db,
    conversation_id: str,
    *,
    owner_id: str = "assistant-1",
) -> None:
    connection = db.get_connection()
    connection.execute("DELETE FROM console_dispatch_checkpoints")
    _raw_semantic_corruption(
        db,
        "UPDATE messages SET provider_continuation_json = ?, "
        "assistant_generation_state = NULL, version = 7 WHERE id = ?",
        (dump_provider_continuation_json(_continuation()), owner_id),
    )
    connection.execute(
        "UPDATE conversations SET active_leaf_message_id = ? WHERE id = ?",
        (owner_id, conversation_id),
    )
    connection.commit()


def _append_active_path_pair(
    db,
    conversation_id: str,
    *,
    assistant_continuation: bool,
) -> None:
    assert (
        db.add_message(
            {
                "id": "user-2",
                "conversation_id": conversation_id,
                "parent_message_id": "assistant-1",
                "sender": "user",
                "role": "user",
                "content": "follow up",
            }
        )
        == "user-2"
    )
    assistant = {
        "id": "assistant-2",
        "conversation_id": conversation_id,
        "parent_message_id": "user-2",
        "sender": "assistant",
        "role": "assistant",
        "content": "" if assistant_continuation else "later answer",
        "assistant_generation_state": (
            "continuation_active" if assistant_continuation else "complete"
        ),
    }
    if assistant_continuation:
        assistant["provider_continuation_json"] = dump_provider_continuation_json(
            _continuation(revision=2)
        )
    assert db.add_message(assistant) == "assistant-2"
    db.get_connection().execute(
        "UPDATE conversations SET active_leaf_message_id = 'assistant-2' WHERE id = ?",
        (conversation_id,),
    )
    db.get_connection().commit()


def _nodes(db, conversation_id: str) -> list[ConsoleChatMessage]:
    return [
        ConsoleChatMessage(
            id=str(row["id"]),
            role=ConsoleMessageRole(str(row["role"])),
            content=str(row.get("content") or ""),
            persisted_message_id=str(row["id"]),
            parent_message_id=(
                str(row["parent_message_id"])
                if row.get("parent_message_id") is not None
                else None
            ),
            assistant_generation_state=row.get("assistant_generation_state"),
        )
        for row in db.get_messages_for_conversation(conversation_id, limit=100)
    ]


def _restore(db, conversation_id: str, nodes: list[ConsoleChatMessage]):
    store = ConsoleChatStore(persistence=ChatPersistenceService(db))
    session = store.restore_persisted_session(
        title="continuation review",
        workspace_id=None,
        persisted_conversation_id=conversation_id,
        all_nodes=nodes,
        active_leaf_persisted_id=db.get_conversation_active_leaf(conversation_id),
    )
    return store, session.id


def test_checkpoint_free_restore_finds_and_normalizes_sole_earlier_active_owner(
    tmp_path: Path,
) -> None:
    """Kills limiting checkpoint-free continuation lookup to the active leaf."""
    db, conversation_id, repository = _database(tmp_path / "earlier-owner.sqlite")
    _insert(db, repository, _deepseek_acceptance(conversation_id))
    _install_checkpoint_free_continuation(db, conversation_id)
    _append_active_path_pair(
        db,
        conversation_id,
        assistant_continuation=False,
    )

    store, session_id = _restore(db, conversation_id, _nodes(db, conversation_id))

    durable = db.get_message_by_id("assistant-1")
    owner = store.get_message("assistant-1")
    assert durable is not None
    assert (durable["assistant_generation_state"], durable["version"]) == (
        "continuation_active",
        8,
    )
    assert owner.provider_continuation == _continuation()
    assert owner.provider_continuation_message_version == 8
    assert owner.provider_continuation_actions_enabled is True
    assert store.provider_continuation_recovery_message(session_id).id == "assistant-1"
    assert store.dispatch_recovery_for_session(session_id) is None


def test_checkpoint_free_restore_quarantines_multiple_active_path_continuations(
    tmp_path: Path,
) -> None:
    """Kills choosing the leaf when two active-path continuations claim ownership."""
    db, conversation_id, repository = _database(tmp_path / "duplicate-owner.sqlite")
    _insert(db, repository, _deepseek_acceptance(conversation_id))
    _install_checkpoint_free_continuation(db, conversation_id)
    _append_active_path_pair(
        db,
        conversation_id,
        assistant_continuation=True,
    )

    recovery = repository.reconcile_for_session(conversation_id)

    assert recovery is not None
    assert recovery.kind is ConsoleDispatchRecoveryKind.QUARANTINED
    assert recovery.error_code == "duplicate_active_path_owner"
    assert recovery.actions == ()
    assert db.get_message_by_id("assistant-1")["provider_continuation_json"]
    assert db.get_message_by_id("assistant-2")["provider_continuation_json"]


def test_checkpoint_free_restore_quarantines_earlier_orphan_continuation_state(
    tmp_path: Path,
) -> None:
    """Kills inspecting private continuation integrity on the leaf alone."""
    db, conversation_id, repository = _database(tmp_path / "earlier-orphan.sqlite")
    _insert(db, repository, _deepseek_acceptance(conversation_id))
    _install_checkpoint_free_continuation(db, conversation_id)
    _raw_semantic_corruption(
        db,
        "UPDATE messages SET provider_continuation_json = NULL, "
        "assistant_generation_state = 'continuation_active' WHERE id = 'assistant-1'",
    )
    db.get_connection().commit()
    _append_active_path_pair(
        db,
        conversation_id,
        assistant_continuation=False,
    )

    recovery = repository.reconcile_for_session(conversation_id)

    assert recovery is not None
    assert recovery.kind is ConsoleDispatchRecoveryKind.QUARANTINED
    assert recovery.assistant_message_id == "assistant-1"
    assert recovery.error_code == "orphan_continuation"
    assert recovery.actions == ()


def test_continuation_row_read_failure_remains_blocking_until_exact_reread(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Kills deleting the neutral owner when private continuation hydration fails."""
    db, conversation_id, repository = _database(tmp_path / "read-failure.sqlite")
    _insert(db, repository, _deepseek_acceptance(conversation_id))
    _install_checkpoint_free_continuation(db, conversation_id)
    nodes = _nodes(db, conversation_id)
    healthy_reader = db.get_messages_for_conversation

    def fail_read(*_args, **_kwargs):
        raise RuntimeError("injected continuation row read failure")

    monkeypatch.setattr(db, "get_messages_for_conversation", fail_read)
    blocked, blocked_session_id = _restore(db, conversation_id, nodes)

    recovery = blocked.dispatch_recovery_for_session(blocked_session_id)
    assert recovery is not None
    assert recovery.kind is ConsoleDispatchRecoveryKind.QUARANTINED
    assert recovery.assistant_message_id == "assistant-1"
    assert recovery.error_code == "continuation_hydration_error"
    assert recovery.actions == ()
    assert blocked.dispatch_recovery_for_presentation(blocked_session_id) == recovery
    assert blocked.dispatch_recovery_blocks_submission(blocked_session_id) is True
    assert blocked.provider_continuation_recovery_message(blocked_session_id) is None
    assert db.get_message_by_id("assistant-1")["version"] == 7

    monkeypatch.setattr(db, "get_messages_for_conversation", healthy_reader)
    recovered, recovered_session_id = _restore(
        db,
        conversation_id,
        _nodes(db, conversation_id),
    )
    owner = recovered.provider_continuation_recovery_message(recovered_session_id)
    assert owner is not None
    assert owner.id == "assistant-1"
    assert owner.provider_continuation_actions_enabled is True
    assert recovered.dispatch_recovery_for_session(recovered_session_id) is None


def _complete_reasoning_continuation() -> ProviderContinuationCheckpoint:
    return ProviderContinuationCheckpoint(
        schema_version=1,
        checkpoint_revision=1,
        provider="moonshot",
        protocol="chat_completions",
        model="kimi-k3",
        api_base_url="https://api.moonshot.ai/v1",
        state="complete",
        rounds=(
            ContinuationRound(
                assistant_content="answer",
                reasoning_blocks=("private reasoning",),
                calls=(),
            ),
        ),
    )


def test_checkpoint_free_restore_ignores_completed_continuation_history(
    tmp_path: Path,
) -> None:
    """Completed private history is not an active or invalid recovery owner."""
    db, conversation_id, repository = _database(tmp_path / "complete-history.sqlite")
    _insert(db, repository, _deepseek_acceptance(conversation_id))
    connection = db.get_connection()
    connection.execute("DELETE FROM console_dispatch_checkpoints")
    _raw_semantic_corruption(
        db,
        "UPDATE messages SET content = 'answer', provider_continuation_json = ?, "
        "assistant_generation_state = 'complete', version = 3 WHERE id = 'assistant-1'",
        (dump_provider_continuation_json(_complete_reasoning_continuation()),),
    )
    connection.commit()

    assert repository.reconcile_for_session(conversation_id) is None


class _ReasoningOnlyGateway:
    def __init__(self) -> None:
        self.calls = 0

    async def resolve_for_send(self, _selection):
        return ConsoleProviderResolution(
            provider="moonshot",
            base_url="https://api.moonshot.ai/v1",
            model="kimi-k3",
            ready=True,
            readiness_key="moonshot",
            execution_key="moonshot",
            continuation_protocol="chat_completions",
            # resolve_for_send pins the continuation tuple a durable final
            # continuation is bound to; without it the run is not durable.
            resolved_destination=ConsoleResolvedDestination(
                provider="moonshot",
                model="kimi-k3",
                endpoint_identity="https://api.moonshot.ai/v1",
                egress_class=ConsoleEgressClass.PUBLIC_NETWORK,
                continuation_provider="moonshot",
                continuation_protocol="chat_completions",
                continuation_base_url="https://api.moonshot.ai/v1",
            ),
        )

    async def stream_chat(self, _resolution, _messages, **_kwargs):
        self.calls += 1
        yield "answer"
        yield ProviderToolCalls(
            (),
            metadata=ProviderTurnMetadata(
                finish_reason="stop",
                provider_continuation=_complete_reasoning_continuation(),
            ),
        )


def _reasoning_controller(tmp_path: Path, gateway=None):
    from tldw_chatbook.Chat.prompt_history import PromptHistory
    from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB

    db = CharactersRAGDB(tmp_path / "chat.sqlite", client_id="task16-review")
    store = ConsoleChatStore(persistence=ChatPersistenceService(db))
    store.create_session(
        session_id="session-1",
        title="reasoning",
        project_instruction_state=ProjectInstructionControlState.legacy_disabled(),
    )
    gateway = gateway or _ReasoningOnlyGateway()
    bridge = ConsoleAgentBridge(
        agent_runs_db=owned_agent_runs_db(
            tmp_path / "agent-runs.sqlite",
            client_id="task16-review",
        ),
        store=store,
        provider_gateway=gateway,
    )
    controller = ConsoleChatController(
        store=store,
        provider_gateway=gateway,
        provider="moonshot",
        model="kimi-k3",
        base_url="https://api.moonshot.ai/v1",
        agent_bridge=bridge,
        agent_runtime_enabled=True,
    )
    controller.prompt_history = PromptHistory(tmp_path / "history.jsonl")
    return db, store, controller, gateway


def _assert_reasoning_turn_completed_once(db, store, *, expected_calls: int) -> None:
    session = store.sessions()[0]
    assert session.persisted_conversation_id is not None
    rows = db.get_messages_for_conversation(
        session.persisted_conversation_id,
        limit=100,
    )
    assistants = [row for row in rows if row["role"] == "assistant"]
    assert len(assistants) == expected_calls
    assert all(
        (row["content"], row["assistant_generation_state"], row["version"])
        == ("answer", "complete", 3)
        for row in assistants
    )
    assert all(row["provider_continuation_json"] is not None for row in assistants)
    assert (
        db.get_connection()
        .execute("SELECT COUNT(*) FROM console_dispatch_checkpoints")
        .fetchone()[0]
        == 0
    )
    assert store.dispatch_recovery_for_session("session-1") is None


@pytest.mark.asyncio
async def test_manual_reasoning_only_final_event_is_not_terminalized_twice(
    tmp_path: Path,
) -> None:
    """Kills calling mark_message_complete after atomic FinalContinuation settle."""
    db, store, controller, gateway = _reasoning_controller(tmp_path)

    result = await controller.submit_draft("reason about this", session_id="session-1")

    assert result.accepted is True
    assert result.provider_started is True
    assert result.visible_copy == "answer"
    assert controller.run_state_for("session-1").status is ConsoleRunStatus.COMPLETED
    assert gateway.calls == 1
    _assert_reasoning_turn_completed_once(db, store, expected_calls=1)


@pytest.mark.asyncio
async def test_queued_reasoning_only_final_event_settles_once(
    tmp_path: Path,
) -> None:
    """Kills terminal double-write failures that pause an otherwise healthy queue."""
    db, store, controller, gateway = _reasoning_controller(tmp_path)
    coordinator = controller.prompt_queue_coordinator
    registry = coordinator.registry
    begun = registry.begin_chain("session-1", context_epoch=0, expected_revision=0)
    first = await controller.queue_prompt(
        "session-1",
        text="queued one",
        expected_revision=begun.snapshot.revision,
    )
    assert first.entry_id is not None
    coordinator._chains["session-1"] = _PromptChain()
    controller._set_run_state(
        ConsoleRunState(ConsoleRunStatus.COMPLETED),
        session_id="session-1",
    )

    await coordinator._drain_waiting("session-1", ConsoleRunStatus.COMPLETED)

    snapshot = registry.snapshot("session-1")
    assert snapshot.total_count == 0
    assert coordinator.dispatch_recovery_blocks_queue("session-1") is False
    assert controller.run_state_for("session-1").status is ConsoleRunStatus.COMPLETED
    assert gateway.calls == 1
    _assert_reasoning_turn_completed_once(db, store, expected_calls=1)


_CUT_OFF = '```tool_call\n{"name": "calculator", "argu'


class _ScriptedReplyGateway(_ReasoningOnlyGateway):
    """Replies from a script, each settling a kimi final continuation or none."""

    def __init__(self, replies, *, continuation: bool) -> None:
        super().__init__()
        self.replies, self.continuation = list(replies), continuation

    async def stream_chat(self, _resolution, _messages, **_kwargs):
        self.calls += 1
        text = self.replies.pop(0)
        if text:
            yield text
        final = replace(
            _complete_reasoning_continuation(),
            rounds=(ContinuationRound(text, ("private reasoning",), ()),),
        )
        yield ProviderToolCalls(
            (),
            metadata=ProviderTurnMetadata(
                finish_reason="stop",
                provider_continuation=final if self.continuation else None,
            ),
        )


async def _settle(tmp_path: Path, replies, continuation: bool):
    from tldw_chatbook.Widgets.Console.console_transcript import _message_body

    tmp_path.mkdir(exist_ok=True)
    gateway = _ScriptedReplyGateway(replies, continuation=continuation)
    db, store, controller, _ = _reasoning_controller(tmp_path, gateway)
    result = await controller.submit_draft("go", session_id="session-1")
    (owner,) = [
        m
        for m in store.messages_for_session("session-1")
        if m.role is ConsoleMessageRole.ASSISTANT
    ]
    session = store.sessions()[0]
    rows = db.get_messages_for_conversation(
        session.persisted_conversation_id, limit=100
    )
    return (
        result.visible_copy,
        controller.run_state_for("session-1").status,
        gateway.calls,
        (owner.content, owner.status, _message_body(owner)),
        [row["content"] for row in rows if row["role"] == "assistant"],
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("continuation", [True, False], ids=["kimi-final", "plain"])
async def test_a_reply_that_is_only_a_cut_off_call_stops_the_run(
    tmp_path: Path, continuation: bool
) -> None:
    """TASK-48402 review round 11: on a kimi final continuation such a reply
    settled with no text, a blank bubble and a blank row; round 11 asked it
    again. Round 13: it stops the run at once, and nothing is settled."""
    visible, status, calls, owner, rows = await _settle(
        tmp_path, [_CUT_OFF, "second answer"], continuation
    )

    assert (status, calls) == (ConsoleRunStatus.FAILED, 1)
    assert visible == owner[0] and owner[1] == "failed"
    assert "second answer" not in str(rows)


#: TASK-48402 review round 13: the live run's reply (prose, then a write_file
#: call the output limit cut off), from scratch a1live/fake_openai.py.
_LIVE_PROSE = "I'll write the Pacman game now."
_LIVE_REPLY = (
    _LIVE_PROSE
    + '\n```tool_call\n{"name": "write_file", "arguments": {"path": '
    + '"pacman/game.js", "content": "const board = [\\n  [1,1,1,1,1,1,1'
)
#: The runtime's summary (the run log's step) and the Console's reason (the row),
#: which names the provider as the status bar does and adds the advice.
_LIVE_SUMMARY = (
    "The reply from provider 'vllm' model 'fake-model' stopped partway through "
    "a tool call, usually at its output limit, so the call did not run"
)
_LIVE_REASON = (
    "The reply from vLLM · fake-model stopped partway through a tool call, "
    "probably because it hit the reply limit (Max tokens), so the call did not "
    "run. Ask for smaller steps, or raise Max tokens in Chat settings ▸ Model "
    "and generation (Ctrl+O)"
)


class _LiveShapeGateway(ConsoleProviderGateway):
    """The real gateway over a provider that answers with the live reply and
    ``finish_reason: "length"``, streamed in ``size``-character chunks or not."""

    def __init__(self, *, streaming: bool, size: int) -> None:
        super().__init__(chat_api_call_fn=self._chat_api_call)
        self.calls, self.streaming, self.size = 0, streaming, size
        self.sent: list[str] = []

    async def resolve_for_send(self, _selection):
        return ConsoleProviderResolution(
            provider="vllm",
            base_url="http://127.0.0.1:9188/v1",
            model="fake-model",
            ready=True,
            readiness_key="vllm",
            execution_key="vllm",
            streaming=self.streaming,
            resolved_destination=ConsoleResolvedDestination(
                provider="vllm",
                model="fake-model",
                endpoint_identity="http://127.0.0.1:9188/v1",
                egress_class=ConsoleEgressClass.ON_DEVICE,
            ),
        )

    def _chat_api_call(self, **kwargs):
        self.calls += 1
        self.sent.append(str(kwargs))
        if not self.streaming:
            choice = {"message": {"content": _LIVE_REPLY}, "finish_reason": "length"}
            return {"choices": [choice]}
        return self._chunks()

    def _chunks(self):
        for i in range(0, len(_LIVE_REPLY), self.size):
            yield {"choices": [{"delta": {"content": _LIVE_REPLY[i : i + self.size]}}]}
        yield {"choices": [{"delta": {}, "finish_reason": "length"}]}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("streaming", "size"),
    [(True, len(_LIVE_REPLY)), (True, 12), (False, 0)],
    ids=["one-chunk", "chunked", "non-streaming"],
)
async def test_the_live_cut_off_reply_stops_the_run_and_shows_its_prose_once(
    tmp_path: Path, streaming: bool, size: int
) -> None:
    """TASK-48402 review round 13. Live, a reply of prose and a write_file call
    cut off by the output limit ended the run done after one call: the bubble
    read only the prose, no file was written, and nothing said why."""
    from tldw_chatbook.Widgets.Console.console_transcript import _message_body

    gateway = _LiveShapeGateway(streaming=streaming, size=size)
    _db, store, controller, _ = _reasoning_controller(tmp_path, gateway)
    result = await controller.submit_draft("Build a game", session_id="session-1")
    rows = [
        (m.role, m.status, _message_body(m))
        for m in store.messages_for_session("session-1")
        if m.role is not ConsoleMessageRole.USER
    ]

    state = controller.run_state_for("session-1")
    row = f"Agent run stuck: {_LIVE_REASON}."
    assert (gateway.calls, state.status, state.visible_copy) == (
        1,
        ConsoleRunStatus.FAILED,
        row,
    )
    assert result.visible_copy == _LIVE_PROSE
    # Round 14: the System row is the one explanation; no step row repeats it.
    assert rows == [
        (ConsoleMessageRole.ASSISTANT, "failed", _LIVE_PROSE),
        (ConsoleMessageRole.SYSTEM, "complete", row),
    ]
    assert str(rows).count(_LIVE_PROSE) == 1
    # The next send never offers the cut-off turn back as a finished answer.
    await controller.submit_draft("Go on", session_id="session-1")
    assert gateway.calls == 2 and "Go on" in gateway.sent[1]
    assert "Build a game" in gateway.sent[1]  # history is sent
    assert _LIVE_PROSE.replace("'", "\\'") not in gateway.sent[1]
    assert _LIVE_PROSE not in gateway.sent[1]


_LM_STUDIO = {
    "custom_endpoints": {
        "lm-studio": {
            "display_name": "LM Studio",
            "family": "openai_compatible",
            "base_url": "http://localhost:1234/v1",
            "models": ["qwen3"],
            "api_key_env": "LM_STUDIO_KEY",
        }
    }
}


@pytest.mark.parametrize(
    ("settings", "name"),
    [(_LM_STUDIO, "LM Studio"), (None, "custom-ep:lm-studio")],
    ids=["registry-endpoint", "settings-unreadable"],
)
def test_a_cut_off_row_names_an_endpoint_as_the_status_bar_does(
    monkeypatch, settings, name
) -> None:
    """TASK-48402 review round 14: a Settings ▸ Providers endpoint was named by
    its registry id ("custom-ep:lm-studio"), where the status bar shows the
    endpoint's display name. Settings that cannot load leave the id."""
    from types import SimpleNamespace

    import tldw_chatbook.config as config
    from tldw_chatbook.Agents.agent_models import (
        AgentStep,
        RunOutcome,
        RunTerminationReason,
    )
    from tldw_chatbook.Chat.provider_catalog import provider_display_name

    def load_settings(*_args, **_kwargs):
        if settings is None:
            raise RuntimeError("settings unreadable")
        return settings

    monkeypatch.setattr(config, "load_settings", load_settings)
    outcome = RunOutcome(
        "stuck",
        [AgentStep(index=0, kind="error", summary=_LIVE_SUMMARY)],
        termination_reason=RunTerminationReason.REPLY_CUT_OFF,
    )
    resolution = SimpleNamespace(provider="custom-ep:lm-studio", model="qwen3")
    row = ConsoleChatController._agent_failure_visible_copy(outcome, resolution)

    assert row.startswith(f"Agent run stuck: The reply from {name} · qwen3 stopped ")
    if settings is not None:  # the status bar's own call names it the same
        assert provider_display_name("custom-ep:lm-studio", settings) == name


class _Ledger:
    """The one ledger read the advice makes: which policy caps the chain."""

    def __init__(self, kind):
        self.kind = kind
        self.reads = 0

    def policy_kind(self, _chain_id):
        self.reads += 1
        if self.kind is None:
            raise RuntimeError("ledger unavailable")
        return self.kind


_AUTOMATIC_HEAD = (
    "Agent run stuck: The reply from vLLM · fake-model stopped partway through "
    "a tool call, probably because it hit the reply limit, so the call did not "
    "run. In {run} each reply is capped by Max tokens in Chat settings ▸ Model "
    "and generation (Ctrl+O) and by {cap}: ask for smaller steps, or raise the "
    "lower one."
)
_GOAL_CAP = (
    "Maximum output tokens per call in Settings (F4) ▸ Console Behavior ▸ Goal runs"
)


@pytest.mark.parametrize(
    ("policy", "attempt", "run", "cap"),
    [
        ("goal_iteration", "goal_iteration", "a goal run", _GOAL_CAP),
        (
            "workflow_phase",
            "workflow_phase",
            "a workflow run",
            "Maximum output tokens per call in Settings (F4) ▸ Console Behavior ▸ "
            "Workflow runs",
        ),
        (
            "fleet_wake",
            "wake",
            "an automatic run",
            "max_autowake_output_tokens in the [agents] section of config.toml",
        ),
        # A goal's child chat follows the goal's policy (the chain's root).
        ("goal_iteration", "chat_start", "a goal run", _GOAL_CAP),
        (None, "goal_iteration", "a goal run", _GOAL_CAP),
    ],
    ids=["goal", "workflow", "fleet-wake", "goal-child-chat", "ledger-unreadable"],
)
def test_an_automatic_run_s_cut_off_row_names_the_cap_that_applies(
    policy, attempt, run, cap
) -> None:
    """TASK-48402 review round 13 (reviewer). Automatic work caps each reply at
    the lower of Max tokens and its policy's per-call limit (8,192 by default),
    so the Max-tokens advice alone was false there."""
    from types import SimpleNamespace

    from tldw_chatbook.Agents.agent_models import (
        AgentStep,
        RunOutcome,
        RunTerminationReason,
    )
    from tldw_chatbook.Agents.automatic_work_runtime import AutomaticWorkContext

    outcome = RunOutcome(
        "stuck",
        [AgentStep(index=0, kind="error", summary=_LIVE_SUMMARY)],
        termination_reason=RunTerminationReason.REPLY_CUT_OFF,
    )
    resolution = SimpleNamespace(provider="vllm", model="fake-model")
    context = AutomaticWorkContext(
        ledger=_Ledger(policy),
        chain_id="chain",
        owner_id="owner",
        attempt_id="attempt",
        attempt_kind=attempt,
    )
    with context.scope():
        row = ConsoleChatController._agent_failure_visible_copy(outcome, resolution)
    primary = ConsoleChatController._agent_failure_visible_copy(outcome, resolution)

    assert row == _AUTOMATIC_HEAD.format(run=run, cap=cap)
    assert primary == f"Agent run stuck: {_LIVE_REASON}."


def test_the_cut_off_advice_reuses_the_policy_its_run_already_read() -> None:
    """PR #4418 review (nit): the advice read the chain's policy from the ledger
    on the controller loop. The run's first admitted call reads it on its worker
    thread (begin_call, output_cap); the context keeps it, so the advice reads
    no ledger, and a failed read is tried again."""
    from types import SimpleNamespace

    from tldw_chatbook.Agents.agent_models import (
        AgentStep,
        RunOutcome,
        RunTerminationReason,
    )
    from tldw_chatbook.Agents.automatic_work_runtime import AutomaticWorkContext

    outcome = RunOutcome(
        "stuck",
        [AgentStep(index=0, kind="error", summary=_LIVE_SUMMARY)],
        termination_reason=RunTerminationReason.REPLY_CUT_OFF,
    )
    resolution = SimpleNamespace(provider="vllm", model="fake-model")
    ledger = _Ledger(None)
    context = AutomaticWorkContext(ledger, "chain", "owner", "a", "chat_start")
    with pytest.raises(RuntimeError):
        context.policy_kind()
    ledger.kind = "goal_iteration"
    assert context.policy_kind() == "goal_iteration"  # the worker's read
    with context.scope():
        row = ConsoleChatController._agent_failure_visible_copy(outcome, resolution)

    assert row == _AUTOMATIC_HEAD.format(run="a goal run", cap=_GOAL_CAP)
    assert ledger.reads == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("replies", "reason"),
    [
        (
            [_CUT_OFF],
            "The reply from Moonshot AI · kimi-k3 stopped partway through a tool "
            "call, probably because it hit the reply limit (Max tokens), so the "
            "call did not run. Ask for smaller steps, or raise Max tokens in Chat "
            "settings ▸ Model and generation (Ctrl+O)",
        ),
        (
            ["", ""],
            "2 consecutive empty responses from provider 'moonshot' model "
            "'kimi-k3' — stopping rather than retrying a deterministic fault",
        ),
    ],
    ids=["cut-off", "empty"],
)
async def test_the_stuck_row_says_why_the_replies_were_empty(
    tmp_path: Path, replies, reason: str
) -> None:
    """TASK-48402 review round 12: two replies cut off inside a call were
    reported in the Console as empty responses, with no next step. Round 13:
    one such reply is enough."""
    gateway = _ScriptedReplyGateway(replies, continuation=True)
    _db, store, controller, _ = _reasoning_controller(tmp_path, gateway)
    await controller.submit_draft("go", session_id="session-1")

    row = f"Agent run stuck: {reason}."
    assert controller.run_state_for("session-1").visible_copy == row
    system = [
        m.content
        for m in store.messages_for_session("session-1")
        if m.role is ConsoleMessageRole.SYSTEM
    ]
    assert system == [row]
    warnings = [
        m.content
        for m in store.messages_for_session("session-1")
        if m.role is ConsoleMessageRole.TOOL
    ]
    # Round 14: a cut-off is explained once, by the row; other stops keep theirs.
    assert warnings == ([] if replies == [_CUT_OFF] else [f"⚠ {reason}"])
