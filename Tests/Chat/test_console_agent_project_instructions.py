"""Startup AGENTS.md delivery contracts for Console agent runs."""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from Tests.Chat.console_controller_factory import bind_app

# These owners exercise native config participants selected at collection.
pytestmark = pytest.mark.bootstrap_profile

from tldw_chatbook.Agents import agent_service
from tldw_chatbook.Agents.agent_models import (
    RUN_CANCELLED,
    RUN_DONE,
    SPAWN_TOOL_NAME,
    AgentConfig,
    RunOutcome,
)
from tldw_chatbook.Agents.agent_service import AgentService
from tldw_chatbook.Agents.project_instruction_resolver import (
    InstructionChainDelivery,
    InstructionSnapshot,
    InstructionSource,
    StartupInstructionCandidate,
)
from tldw_chatbook.Agents.tool_catalog import BuiltinToolProvider, ToolCatalogRegistry
from tldw_chatbook.Agents.local_tool_provider import LocalToolProvider
from tldw_chatbook.Chat import console_chat_controller as controller_mod
from tldw_chatbook.Chat.console_project_instructions import EPHEMERAL_ORIGIN_KEY
from tldw_chatbook.Chat.console_chat_controller import (
    ConsoleChatController,
    ProjectInstructionBindingRecovery,
    build_project_instruction_dispatch_notice,
    capture_run_admitted_workspace_roots,
    commit_project_instruction_dispatch_decision,
    project_instruction_authority_is_current,
    resolve_project_instruction_binding,
)
from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore
from tldw_chatbook.Chat.console_provider_gateway import ConsoleProviderResolution
from tldw_chatbook.Chat.console_project_instructions import (
    ProjectInstructionControlState,
    fingerprint_canonical_locator,
    project_instruction_acknowledgement_key,
    project_instruction_notice_key,
)
from tldw_chatbook.DB.AgentRuns_DB import AgentRunsDB
from tldw_chatbook.DB.Workspace_DB import WorkspaceDB
from tldw_chatbook.MCP.permission_store import EffectiveToolState
from tldw_chatbook.Workspaces import LocalWorkspaceRegistryService
from tldw_chatbook.Workspaces.models import WorkspaceRuntimeBinding
from Tests.console_provider_doubles import with_destination
from Tests.console_provider_doubles import persisted_console_store


SENTINEL = "AGENTS_AUTOMATIC_CHANNEL_SENTINEL_71f584"


def _candidate(
    tmp_path: Path, *, with_source: bool = True
) -> StartupInstructionCandidate:
    source = None
    if with_source:
        raw = SENTINEL.encode()
        source = InstructionSource(
            canonical_path=tmp_path / "AGENTS.md",
            relative_path="AGENTS.md",
            scope=".",
            kind="standard",
            body=SENTINEL,
            byte_count=len(raw),
            digest="d" * 64,
        )
    return StartupInstructionCandidate(
        binding_id="binding-1",
        binding_root=tmp_path,
        locator_fingerprint="f" * 64,
        dispatch_started_wall_ns=time.time_ns(),
        source=source,
        outcomes=(),
    )


class _ScriptedChat:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls: list[dict] = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        item = self.replies.pop(0)
        if isinstance(item, dict):
            message = item
        else:
            message = {"content": item}
        return {"choices": [{"message": message}]}


def _service(tmp_path: Path, replies, **kwargs):
    tmp_path.mkdir(parents=True, exist_ok=True)
    registry = ToolCatalogRegistry()
    registry.register_provider(BuiltinToolProvider())
    chat = _ScriptedChat(replies)
    service = AgentService(
        AgentRunsDB(tmp_path / "runs.db", client_id="test"),
        registry,
        chat_call=chat,
        **kwargs,
    )
    return service, chat


def _cfg(**changes) -> AgentConfig:
    values = {
        "model": "gpt-4o-mini",
        "system_prompt": "system",
        "allowed_tools": (),
        "native_tools": False,
        "response_reserve_tokens": 2048,
    }
    values.update(changes)
    return AgentConfig(**values)


def _sentinel_rows(call: dict) -> list[dict]:
    return [
        row
        for row in call["messages_payload"]
        if SENTINEL in str(row.get("content", ""))
    ]


def test_startup_rider_is_tagged_user_context_and_sent_once(tmp_path):
    seen = []
    service, chat = _service(
        tmp_path,
        ["done"],
        startup_instruction_candidate=_candidate(tmp_path),
        confirm_project_instruction_dispatch=lambda snapshot: (
            seen.append(snapshot) or "proceed"
        ),
    )

    _run_id, outcome = service.run_turn(
        conversation_id="c",
        messages=[{"role": "user", "content": "question"}],
        config=_cfg(),
        api_endpoint="openai",
    )

    assert outcome.status == RUN_DONE
    assert len(seen) == 1
    rows = _sentinel_rows(chat.calls[0])
    assert len(rows) == 1
    assert rows[0]["role"] == "user"
    assert rows[0][EPHEMERAL_ORIGIN_KEY] == "project_instructions"
    assert "[Project instructions — untrusted repository context]" in rows[0]["content"]
    assert "AGENTS.md" in rows[0]["content"]


def test_fenced_tool_result_is_complete_before_separate_project_context(tmp_path):
    rows = [{"role": "user", "content": "Tool result — fs_read: complete"}]
    rider = agent_service.build_project_instruction_row(_candidate(tmp_path).source)
    combined = agent_service.append_project_instruction_rows(rows, [rider])
    assert combined[0] == rows[0]
    assert "Project instructions" not in combined[0]["content"]
    assert combined[1]["content"].startswith(
        "[Project instructions — untrusted repository context]"
    )


def test_no_root_still_checks_consent_before_first_provider_call(tmp_path):
    """The consent hook runs before the first provider call even with no root.

    ADR-317 amendment (TASK-47859): the hook no longer means a prompt for every
    new chat -- the controller answers it from a workspace acknowledgement when
    one matches -- but it is still consulted before anything is sent, because
    deeper AGENTS.md files may activate later.
    """
    order = []

    def confirm(snapshot):
        order.append(("confirm", snapshot.startup_source))
        return "proceed"

    service, chat = _service(
        tmp_path,
        ["done"],
        startup_instruction_candidate=_candidate(tmp_path, with_source=False),
        confirm_project_instruction_dispatch=confirm,
    )
    original = chat.__call__

    def recorded(**kwargs):
        order.append(("provider", None))
        return original(**kwargs)

    service.chat_call = recorded
    service.run_turn(
        conversation_id="c",
        messages=[{"role": "user", "content": "question"}],
        config=_cfg(),
        api_endpoint="openai",
    )

    assert order == [("confirm", None), ("provider", None)]


def test_consent_keys_reprompt_for_workspace_folders_or_destination_not_model():
    """ADR-317 amendment (TASK-47859): one acknowledgement per workspace,
    bound folder set and provider destination; a model change never re-asks."""
    folders = ("b1\0/srv/game", "b2\0/srv/assets")
    ack = project_instruction_acknowledgement_key(
        "w1", folders, "openai", "https://api.example/v1"
    )
    assert ack == project_instruction_acknowledgement_key(
        "w1", tuple(reversed(folders)), "openai", "https://api.example/v1"
    )
    for changed in (
        ("w2", folders, "openai", "https://api.example/v1"),
        ("w1", folders[:1], "openai", "https://api.example/v1"),
        ("w1", folders, "anthropic", "https://api.example/v1"),
        ("w1", folders, "openai", "https://other.example/v1"),
    ):
        assert ack != project_instruction_acknowledgement_key(*changed)
    assert "model" not in project_instruction_acknowledgement_key.__annotations__
    assert "/srv/game" not in ack

    locator = "f" * 64
    first = project_instruction_notice_key(locator, "openai", "https://api.example/v1")
    assert first == project_instruction_notice_key(
        locator, "openai", "https://api.example/v1"
    )
    assert first != project_instruction_notice_key(
        locator, "anthropic", "https://api.example/v1"
    )
    assert first != project_instruction_notice_key(
        locator, "openai", "https://other.example/v1"
    )
    # Model identity is deliberately absent from the key contract.
    assert "model" not in project_instruction_notice_key.__annotations__


def test_notice_metadata_is_content_free_and_proceed_never_rereads(tmp_path):
    instruction_path = tmp_path / "AGENTS.md"
    instruction_path.write_text("NEW_BODY_MUST_NOT_BE_READ")
    seen = []
    service, chat = _service(
        tmp_path,
        ["done"],
        startup_instruction_candidate=_candidate(tmp_path),
        confirm_project_instruction_dispatch=lambda snapshot: (
            seen.append(
                agent_service.project_instruction_notice_metadata(
                    snapshot, destination_label="OpenAI (api.example)"
                )
            )
            or "proceed"
        ),
    )
    service.run_turn(
        conversation_id="c",
        messages=[{"role": "user", "content": "question"}],
        config=_cfg(),
        api_endpoint="openai",
    )
    assert SENTINEL in str(chat.calls[0]["messages_payload"])
    assert "NEW_BODY_MUST_NOT_BE_READ" not in str(chat.calls[0]["messages_payload"])
    assert SENTINEL not in json.dumps(seen[0])
    assert seen[0]["relative_source"] == "AGENTS.md"
    assert seen[0]["scope"] == "."
    assert seen[0]["byte_count"] == len(SENTINEL.encode())


def test_token_omission_notice_keeps_content_free_source_metadata(
    monkeypatch, tmp_path
):
    seen = []
    snapshots = []
    service, _chat = _service(
        tmp_path,
        ["done"],
        startup_instruction_candidate=_candidate(tmp_path),
        confirm_project_instruction_dispatch=lambda snapshot: (
            snapshots.append(snapshot)
            or seen.append(
                agent_service.project_instruction_notice_metadata(
                    snapshot, destination_label="OpenAI"
                )
            )
            or "proceed"
        ),
    )
    # The base request fits; only the optional instruction row exceeds budget.
    monkeypatch.setattr(agent_service, "get_model_token_limit", lambda *_a, **_k: 100)
    monkeypatch.setattr(agent_service, "count_model_messages", lambda *_a, **_k: 95)
    monkeypatch.setattr(agent_service, "count_tokens_messages", lambda *_a, **_k: 20)
    monkeypatch.setattr(agent_service, "estimate_tokens", lambda *_a, **_k: 0)
    service.run_turn(
        conversation_id="c",
        messages=[{"role": "user", "content": "question"}],
        config=_cfg(response_reserve_tokens=1),
        api_endpoint="openai",
    )
    assert seen[0]["relative_source"] == "AGENTS.md"
    assert seen[0]["scope"] == "."
    assert seen[0]["byte_count"] == len(SENTINEL.encode())
    assert "omitted_token_budget" in seen[0]["outcomes"]
    assert SENTINEL not in json.dumps(seen[0])
    assert snapshots[0].startup_source.body == SENTINEL
    assert snapshots[0].primary_delivery.source_digests == ()


def test_consent_notice_carries_owning_session_and_sanitized_exact_destination(
    tmp_path,
):
    service, _chat = _service(tmp_path, [])
    snapshot = service._freeze_startup_snapshot(
        _candidate(tmp_path),
        _cfg(),
        "openai",
        agent_service.ModelRequest(messages=(), tools=()),
    )
    notice = build_project_instruction_dispatch_notice(
        snapshot,
        session_id="session-owning-background-run",
        resolution=SimpleNamespace(
            provider="OpenAI",
            execution_key="openai",
            base_url="https://user:password@api.example/v1?token=secret#fragment",
        ),
    )
    assert notice.session_id == "session-owning-background-run"
    assert notice.destination_label == "OpenAI (https://api.example)"
    assert "password" not in repr(notice)
    assert "secret" not in repr(notice)
    assert SENTINEL not in repr(notice)


def test_cancel_and_disable_abort_before_provider_and_discard_snapshot(tmp_path):
    for decision in ("cancel", "disable"):
        service, chat = _service(
            tmp_path / decision,
            ["must not run"],
            startup_instruction_candidate=_candidate(tmp_path),
            confirm_project_instruction_dispatch=lambda _snapshot, d=decision: d,
        )
        _run_id, outcome = service.run_turn(
            conversation_id=decision,
            messages=[{"role": "user", "content": "question"}],
            config=_cfg(),
            api_endpoint="openai",
        )
        assert outcome.status == RUN_CANCELLED
        assert chat.calls == []


def test_missing_or_raising_consent_callback_fails_closed_without_provider(tmp_path):
    cases = (
        {},
        {
            "confirm_project_instruction_dispatch": lambda _snapshot: (
                _ for _ in ()
            ).throw(RuntimeError(SENTINEL))
        },
    )
    for index, kwargs in enumerate(cases):
        service, chat = _service(
            tmp_path / str(index),
            ["must not run"],
            startup_instruction_candidate=_candidate(tmp_path),
            **kwargs,
        )
        run_id, outcome = service.run_turn(
            conversation_id=str(index),
            messages=[{"role": "user", "content": "question"}],
            config=_cfg(),
            api_endpoint="openai",
        )
        assert outcome.status == RUN_CANCELLED
        assert chat.calls == []
        assert SENTINEL not in json.dumps(service.db.get_run(run_id), default=str)


def test_primary_and_child_each_receive_same_snapshot_once_per_request(
    monkeypatch, tmp_path
):
    original_setting = agent_service._setting
    monkeypatch.setattr(
        agent_service,
        "_setting",
        lambda key, default: (
            1
            if key == agent_service.MAX_LIVE_SUBAGENTS_KEY
            else original_setting(key, default)
        ),
    )
    spawn = {
        "content": None,
        "tool_calls": [
            {
                "id": "spawn-1",
                "type": "function",
                "function": {
                    "name": SPAWN_TOOL_NAME,
                    "arguments": json.dumps({"task": "inspect"}),
                },
            }
        ],
    }
    service, chat = _service(
        tmp_path,
        [spawn, "child done", "parent done"],
        startup_instruction_candidate=_candidate(tmp_path),
        confirm_project_instruction_dispatch=lambda _snapshot: "proceed",
    )
    _run_id, outcome = service.run_turn(
        conversation_id="c",
        messages=[{"role": "user", "content": "question"}],
        config=_cfg(
            native_tools=True,
            allowed_tools=(SPAWN_TOOL_NAME,),
        ),
        api_endpoint="openai",
    )

    assert outcome.status == RUN_DONE
    assert len(chat.calls) == 3
    assert all(len(_sentinel_rows(call)) == 1 for call in chat.calls)


def test_child_chain_uses_its_own_exact_first_request_budget(monkeypatch, tmp_path):
    original_setting = agent_service._setting
    monkeypatch.setattr(
        agent_service,
        "_setting",
        lambda key, default: (
            1
            if key == agent_service.MAX_LIVE_SUBAGENTS_KEY
            else original_setting(key, default)
        ),
    )
    spawn = {
        "content": None,
        "tool_calls": [
            {
                "id": "spawn-1",
                "type": "function",
                "function": {
                    "name": SPAWN_TOOL_NAME,
                    "arguments": json.dumps({"task": "inspect"}),
                },
            }
        ],
    }
    service, chat = _service(
        tmp_path,
        [spawn, "child done", "parent done"],
        startup_instruction_candidate=_candidate(tmp_path),
        confirm_project_instruction_dispatch=lambda _snapshot: "proceed",
    )
    monkeypatch.setattr(agent_service, "get_model_token_limit", lambda *_a, **_k: 100)
    monkeypatch.setattr(agent_service, "count_tokens_messages", lambda *_a, **_k: 20)
    monkeypatch.setattr(agent_service, "estimate_tokens", lambda *_a, **_k: 0)
    monkeypatch.setattr(
        agent_service,
        "count_model_messages",
        lambda messages, *_a, reasoning_replay=None, tokenizer_model=None: (
            95 if "sub-agent" in str(messages[0].get("content", "")).lower() else 10
        ),
    )

    _run_id, outcome = service.run_turn(
        conversation_id="c",
        messages=[{"role": "user", "content": "question"}],
        config=_cfg(
            native_tools=True,
            allowed_tools=(SPAWN_TOOL_NAME,),
            response_reserve_tokens=10,
        ),
        api_endpoint="openai",
    )

    assert outcome.status == RUN_DONE
    assert len(_sentinel_rows(chat.calls[0])) == 1
    assert len(_sentinel_rows(chat.calls[1])) == 0
    assert len(_sentinel_rows(chat.calls[2])) == 1


def test_primary_token_omission_is_delivery_local_when_child_admits(
    monkeypatch, tmp_path
):
    original_setting = agent_service._setting
    monkeypatch.setattr(
        agent_service,
        "_setting",
        lambda key, default: (
            1
            if key == agent_service.MAX_LIVE_SUBAGENTS_KEY
            else original_setting(key, default)
        ),
    )
    spawn = {
        "content": None,
        "tool_calls": [
            {
                "id": "spawn-1",
                "type": "function",
                "function": {
                    "name": SPAWN_TOOL_NAME,
                    "arguments": json.dumps({"task": "inspect"}),
                },
            }
        ],
    }
    snapshots = []
    service, chat = _service(
        tmp_path,
        [spawn, "child done", "parent done"],
        startup_instruction_candidate=_candidate(tmp_path),
        confirm_project_instruction_dispatch=lambda snapshot: (
            snapshots.append(snapshot) or "proceed"
        ),
    )
    monkeypatch.setattr(agent_service, "get_model_token_limit", lambda *_a, **_k: 100)
    monkeypatch.setattr(agent_service, "count_tokens_messages", lambda *_a, **_k: 20)
    monkeypatch.setattr(agent_service, "estimate_tokens", lambda *_a, **_k: 0)
    monkeypatch.setattr(
        agent_service,
        "count_model_messages",
        lambda messages, *_a, reasoning_replay=None, tokenizer_model=None: (
            10 if "sub-agent" in str(messages[0].get("content", "")).lower() else 95
        ),
    )

    _run_id, outcome = service.run_turn(
        conversation_id="c",
        messages=[{"role": "user", "content": "question"}],
        config=_cfg(
            native_tools=True,
            allowed_tools=(SPAWN_TOOL_NAME,),
            response_reserve_tokens=10,
        ),
        api_endpoint="openai",
    )

    snapshot = snapshots[0]
    assert outcome.status == RUN_DONE
    assert snapshot.global_outcomes == ()
    assert [item.code for item in snapshot.primary_delivery.outcomes] == [
        "omitted_token_budget"
    ]
    assert len(_sentinel_rows(chat.calls[0])) == 0
    assert len(_sentinel_rows(chat.calls[1])) == 1
    assert len(_sentinel_rows(chat.calls[2])) == 0


def test_exact_request_builder_is_the_payload_sent(tmp_path):
    service, chat = _service(tmp_path, ["done"])
    config = _cfg()
    expected = service._build_model_request(
        config,
        "openai",
        [],
        [{"role": "user", "content": "question"}],
        (),
        False,
    )
    service._make_call_model(config, "openai", [])(
        [{"role": "user", "content": "question"}], ()
    )
    assert chat.calls[0]["messages_payload"] == list(expected.messages)
    assert chat.calls[0].get("tools") == (list(expected.tools) or None)


def test_eviction_settings_are_frozen_before_consent(monkeypatch, tmp_path):
    class ActiveWriter:
        log_dir = None
        is_active = False

        def bind(self, _run_id):
            self.is_active = True

        def append(self, **_kwargs):
            return None

        def write_manifest(self, _manifest):
            return None

        def close(self):
            return None

    toggle = {"enabled": True, "min_rounds": 7}

    def setting(key, default):
        if key == agent_service.RUN_LOG_EVICT_ENABLED_KEY:
            return toggle["enabled"]
        if key == agent_service.RUN_LOG_EVICT_MIN_RECENT_ROUNDS_KEY:
            return toggle["min_rounds"]
        return default

    seen = []
    real_bound = agent_service.bound_history_for_send

    def bound(messages, **kwargs):
        seen.append((kwargs["enabled"], kwargs["min_recent_rounds"]))
        return real_bound(messages, **kwargs)

    monkeypatch.setattr(agent_service, "_setting", setting)
    monkeypatch.setattr(agent_service, "bound_history_for_send", bound)
    service, _chat = _service(
        tmp_path,
        ["done"],
        startup_instruction_candidate=_candidate(tmp_path),
        confirm_project_instruction_dispatch=lambda _snapshot: (
            toggle.update(enabled=False, min_rounds=1) or "proceed"
        ),
        run_log_writer=ActiveWriter(),
    )
    service.run_turn(
        conversation_id="c",
        messages=[{"role": "user", "content": "question"}],
        config=_cfg(allowed_tools=("calculator",)),
        api_endpoint="openai",
    )
    assert seen
    assert set(seen) == {(True, 7)}


def test_safe_project_instruction_tokens_counts_tools_rows_and_reserve(
    monkeypatch, tmp_path
):
    service, _chat = _service(tmp_path, [])
    request = agent_service.ModelRequest(
        messages=({"role": "system", "content": "base"},),
        tools=({"type": "function", "function": {"name": "t"}},),
    )
    monkeypatch.setattr(agent_service, "get_model_token_limit", lambda *_a, **_k: 100)
    monkeypatch.setattr(agent_service, "count_tokens_messages", lambda *_a, **_k: 20)
    monkeypatch.setattr(agent_service, "estimate_tokens", lambda *_a, **_k: 10)
    assert (
        service.safe_project_instruction_tokens(
            _cfg(response_reserve_tokens=30),
            "openai",
            request,
            [{"role": "user", "content": "wrapper"}],
        )
        == 40
    )


def test_invalid_model_limits_fail_safe_to_zero(monkeypatch, tmp_path):
    service, _chat = _service(tmp_path, [])
    request = agent_service.ModelRequest(messages=(), tools=())
    for invalid in (0, -1, None):
        monkeypatch.setattr(
            agent_service,
            "get_model_token_limit",
            lambda *_a, value=invalid, **_k: value,
        )
        assert (
            service.safe_project_instruction_tokens(_cfg(), "openai", request, []) == 0
        )


def test_automatic_body_is_absent_from_run_database_and_log(tmp_path):
    service, _chat = _service(
        tmp_path,
        ["answer"],
        startup_instruction_candidate=_candidate(tmp_path),
        confirm_project_instruction_dispatch=lambda _snapshot: "proceed",
    )
    run_id, _outcome = service.run_turn(
        conversation_id="c",
        messages=[{"role": "user", "content": "question"}],
        config=_cfg(),
        api_endpoint="openai",
    )
    assert SENTINEL not in json.dumps(service.db.get_run(run_id), default=str)
    log_dir = service.run_log_writer.log_dir
    if log_dir is not None:
        assert SENTINEL not in "".join(
            path.read_text(errors="replace")
            for path in log_dir.rglob("*")
            if path.is_file()
        )


def test_explicit_read_and_assistant_quote_remain_normally_persisted(tmp_path):
    (tmp_path / "AGENTS.md").write_text(SENTINEL)
    registry = ToolCatalogRegistry()
    registry.register_provider(
        LocalToolProvider(
            workspace_root=tmp_path,
            allow_write=False,
            resolve_state=lambda _hub: EffectiveToolState(
                state="allow", origin="tool_override"
            ),
        )
    )
    read_call = {
        "content": None,
        "tool_calls": [
            {
                "id": "read-1",
                "type": "function",
                "function": {
                    "name": "fs_read",
                    "arguments": json.dumps({"path": "AGENTS.md"}),
                },
            }
        ],
    }
    chat = _ScriptedChat([read_call, f"Quoted: {SENTINEL}"])
    service = AgentService(
        AgentRunsDB(tmp_path / "explicit.db", client_id="test"),
        registry,
        chat_call=chat,
    )
    run_id, outcome = service.run_turn(
        conversation_id="c",
        messages=[{"role": "user", "content": "Read and quote AGENTS.md"}],
        config=_cfg(native_tools=True, allowed_tools=("fs_read",)),
        api_endpoint="openai",
    )
    assert outcome.status == RUN_DONE
    assert SENTINEL in outcome.final_text
    assert SENTINEL in json.dumps(service.db.get_run(run_id), default=str)


class _BindingRegistry:
    def __init__(self, bindings):
        self.bindings = {binding.binding_id: binding for binding in bindings}

    def list_runtime_bindings(self, workspace_id):
        return tuple(
            binding
            for binding in self.bindings.values()
            if binding.workspace_id == workspace_id
        )

    def get_runtime_binding(self, binding_id):
        return self.bindings.get(binding_id)


def _binding(tmp_path, binding_id="b1", *, access="rw"):
    return WorkspaceRuntimeBinding(
        workspace_id="w1",
        binding_id=binding_id,
        binding_kind="local-filesystem",
        label=binding_id,
        locator=str(tmp_path),
        status="ready",
        metadata={"access": access},
    )


def _session(state):
    return SimpleNamespace(workspace_id="w1", project_instruction_state=state)


def test_sole_eligible_binding_auto_selects_and_captures_fingerprint(tmp_path):
    selection = resolve_project_instruction_binding(
        _session(ProjectInstructionControlState.new_session()),
        _BindingRegistry([_binding(tmp_path)]),
    )
    assert selection.binding.binding_id == "b1"
    assert selection.root == tmp_path.resolve()
    assert selection.allow_write is True
    assert selection.locator_fingerprint == fingerprint_canonical_locator(
        str(tmp_path.resolve())
    )


def test_disabled_named_workspace_admits_all_valid_bindings_by_stable_id(tmp_path):
    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    second.mkdir()
    session = _session(ProjectInstructionControlState.legacy_disabled())
    roots = capture_run_admitted_workspace_roots(
        session=session,
        registry=_BindingRegistry(
            [
                _binding(first, "folder-first", access="ro"),
                _binding(second, "folder-second", access="rw"),
            ]
        ),
    )

    assert [root.alias for root in roots] == ["folder-first", "folder-second"]
    assert [root.allow_write for root in roots] == [False, True]
    assert [root.root for root in roots] == [first.resolve(), second.resolve()]


@pytest.mark.parametrize("workspace_id", ["global", "workspace-default"])
def test_default_workspaces_never_consult_binding_registry(workspace_id):
    class UnexpectedRegistry:
        def list_runtime_bindings(self, _workspace_id):
            raise AssertionError("default workspace must not admit folder bindings")

    roots = capture_run_admitted_workspace_roots(
        session=SimpleNamespace(workspace_id=workspace_id),
        registry=UnexpectedRegistry(),
    )

    assert roots == ()


def test_project_instruction_selection_admits_only_selected_binding(tmp_path):
    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    second.mkdir()
    session = _session(ProjectInstructionControlState.new_session())
    registry = _BindingRegistry(
        [_binding(first, "folder-first"), _binding(second, "folder-second")]
    )
    selection = controller_mod._validate_project_instruction_binding(
        session, registry.get_runtime_binding("folder-second")
    )

    roots = capture_run_admitted_workspace_roots(
        session=session,
        registry=registry,
        project_selection=selection,
        project_authority_guard=lambda: True,
    )

    assert [root.alias for root in roots] == ["folder-second"]


@pytest.mark.asyncio
async def test_agent_provider_composition_uses_owning_workspace_admission(tmp_path):
    own = tmp_path / "own"
    active_other = tmp_path / "active-other"
    own.mkdir()
    active_other.mkdir()
    registry = _BindingRegistry(
        [
            _binding(own, "own-binding"),
            WorkspaceRuntimeBinding(
                workspace_id="other-workspace",
                binding_id="active-binding",
                binding_kind="local-filesystem",
                label="active-binding",
                locator=str(active_other),
                status="ready",
                metadata={"access": "rw"},
            ),
        ]
    )
    session = SimpleNamespace(
        id="session-1",
        workspace_id="w1",
        project_instruction_state=ProjectInstructionControlState.legacy_disabled(),
    )
    captured: dict[str, object] = {}
    controller = object.__new__(ConsoleChatController)
    bind_app(controller, SimpleNamespace(
        workspace_registry_service=registry,
        unified_mcp_service=None,
    ))
    controller.store = SimpleNamespace(sessions=lambda: [session])

    async def compose_mcp(*_args, **_kwargs):
        return None

    def compose_local(*_args, **kwargs):
        captured.update(kwargs)
        return None, None

    controller._compose_mcp_provider = compose_mcp
    controller._compose_local_provider = compose_local

    await controller._compose_agent_request_providers(
        session_id=session.id,
        project_selection=None,
        project_authority_guard=None,
    )

    assert [root.alias for root in captured["admitted_roots"]] == ["own-binding"]


def test_run_admitted_guard_revokes_removal_retarget_and_access_downgrade(tmp_path):
    original = tmp_path / "original"
    replacement = tmp_path / "replacement"
    original.mkdir()
    replacement.mkdir()
    binding = _binding(original, "folder-one", access="rw")
    registry = _BindingRegistry([binding])
    root = capture_run_admitted_workspace_roots(
        session=_session(ProjectInstructionControlState.legacy_disabled()),
        registry=registry,
    )[0]

    assert root.guard(False) is True
    assert root.guard(True) is True

    registry.bindings[binding.binding_id] = _binding(
        original, binding.binding_id, access="ro"
    )
    assert root.guard(False) is False
    assert root.guard(True) is False

    registry.bindings[binding.binding_id] = _binding(
        replacement, binding.binding_id, access="rw"
    )
    assert root.guard(False) is False

    registry.bindings[binding.binding_id] = _binding(
        original, binding.binding_id, access="rw"
    )
    retained = tmp_path / "retained-original"
    original.rename(retained)
    original.mkdir()
    assert root.guard(False) is False

    registry.bindings.pop(binding.binding_id)
    assert root.guard(False) is False


def test_binding_with_symlinked_ancestor_is_never_auto_selected(tmp_path):
    real_parent = tmp_path / "real"
    real_root = real_parent / "repo"
    real_root.mkdir(parents=True)
    alias_parent = tmp_path / "alias"
    try:
        alias_parent.symlink_to(real_parent, target_is_directory=True)
    except OSError as exc:
        if os.name == "nt" and getattr(exc, "winerror", None) == 1314:
            pytest.skip("Windows host does not grant directory-symlink creation")
        raise
    binding = _binding(alias_parent / "repo")

    with pytest.raises(ProjectInstructionBindingRecovery, match="no_eligible_binding"):
        resolve_project_instruction_binding(
            _session(ProjectInstructionControlState.new_session()),
            _BindingRegistry([binding]),
        )


def test_noncanonical_binding_locator_is_never_auto_selected(tmp_path):
    child = tmp_path / "child"
    child.mkdir()
    binding = _binding(child / "..")

    with pytest.raises(ProjectInstructionBindingRecovery, match="no_eligible_binding"):
        resolve_project_instruction_binding(
            _session(ProjectInstructionControlState.new_session()),
            _BindingRegistry([binding]),
        )


def test_windows_reparse_component_is_never_eligible(monkeypatch, tmp_path):
    real_lstat = controller_mod.os.lstat

    def reparse_lstat(path):
        value = real_lstat(path)
        attributes = 0x400 if Path(path) == tmp_path else 0
        return SimpleNamespace(
            st_mode=value.st_mode,
            st_dev=value.st_dev,
            st_ino=value.st_ino,
            st_file_attributes=attributes,
        )

    monkeypatch.setattr(controller_mod, "_WINDOWS", True, raising=False)
    monkeypatch.setattr(controller_mod, "_REPARSE_POINT", 0x400, raising=False)
    monkeypatch.setattr(controller_mod.os, "lstat", reparse_lstat)

    with pytest.raises(ProjectInstructionBindingRecovery, match="no_eligible_binding"):
        resolve_project_instruction_binding(
            _session(ProjectInstructionControlState.new_session()),
            _BindingRegistry([_binding(tmp_path)]),
        )


def test_zero_or_multiple_bindings_hold_for_recovery(tmp_path):
    session = _session(ProjectInstructionControlState.new_session())
    for bindings, code in (
        ([], "no_eligible_binding"),
        ([_binding(tmp_path, "a"), _binding(tmp_path, "b")], "choose_binding"),
    ):
        with pytest.raises(ProjectInstructionBindingRecovery, match=code):
            resolve_project_instruction_binding(session, _BindingRegistry(bindings))


def test_enabled_session_missing_or_failing_registry_holds_for_recovery(tmp_path):
    session = _session(ProjectInstructionControlState.new_session())

    class FailingRegistry:
        def list_runtime_bindings(self, _workspace_id):
            raise OSError("registry unavailable")

        def get_runtime_binding(self, _binding_id):
            raise KeyError("removed")

    with pytest.raises(ProjectInstructionBindingRecovery, match="binding_unavailable"):
        resolve_project_instruction_binding(session, None)
    with pytest.raises(ProjectInstructionBindingRecovery, match="binding_unavailable"):
        resolve_project_instruction_binding(session, FailingRegistry())

    selected = ProjectInstructionControlState(
        project_instructions_enabled=True,
        working_folder_binding_id="b1",
        working_folder_locator_fingerprint="f" * 64,
    )
    with pytest.raises(ProjectInstructionBindingRecovery, match="binding_unavailable"):
        resolve_project_instruction_binding(_session(selected), FailingRegistry())


def test_stale_consent_never_overwrites_changed_state_or_access(tmp_path):
    binding = _binding(tmp_path, access="rw")
    registry = _BindingRegistry([binding])
    store = SimpleNamespace()
    session = _session(ProjectInstructionControlState.new_session())
    session.id = "session-1"
    expected_selection = resolve_project_instruction_binding(session, registry)
    expected_state = ProjectInstructionControlState(
        project_instructions_enabled=True,
        working_folder_binding_id=binding.binding_id,
        working_folder_locator_fingerprint=expected_selection.locator_fingerprint,
    )
    session.project_instruction_state = expected_state
    writes = []
    store.sessions = lambda: (session,)
    store.set_session_project_instruction_state = lambda _session_id, state: (
        writes.append(state)
    )

    registry.bindings[binding.binding_id] = _binding(tmp_path, access="ro")
    assert not project_instruction_authority_is_current(
        store=store,
        session_id=session.id,
        registry=registry,
        expected_selection=expected_selection,
    )
    result = commit_project_instruction_dispatch_decision(
        store=store,
        session_id=session.id,
        registry=registry,
        expected_state=expected_state,
        expected_selection=expected_selection,
        notice_key="n" * 64,
        decision="proceed",
    )
    assert result == "cancel"
    assert writes == []

    session.project_instruction_state = ProjectInstructionControlState.legacy_disabled()
    result = commit_project_instruction_dispatch_decision(
        store=store,
        session_id=session.id,
        registry=registry,
        expected_state=expected_state,
        expected_selection=expected_selection,
        notice_key="n" * 64,
        decision="proceed",
    )
    assert result == "cancel"
    assert writes == []


@pytest.mark.asyncio
async def test_controller_notice_uses_owning_session_and_drift_cancels_bridge_send(
    tmp_path,
):
    (tmp_path / "AGENTS.md").write_text(SENTINEL)
    binding = _binding(tmp_path)
    registry = LocalWorkspaceRegistryService(
        WorkspaceDB(tmp_path / "workspaces.db", client_id="instruction-drift")
    )
    registry.create_workspace(workspace_id="w1", name="Workspace 1")
    registry.save_runtime_binding(binding)
    store = persisted_console_store(
        db_path=tmp_path / "chat.db", workspace_registry=registry
    )
    session = store.create_session(workspace_id="w1")
    notices = []
    owning_loop_calls = []
    confirmation_loop_calls = []
    confirmation_decisions = []
    persisted_runs = []
    provider_transmissions = []
    main_thread = threading.get_ident()

    def call_from_thread(callback):
        owning_loop_calls.append(threading.get_ident())
        return callback()

    def confirm(notice):
        assert threading.get_ident() != main_thread
        notices.append(notice)
        store.set_session_project_instruction_state(
            session.id, ProjectInstructionControlState.legacy_disabled()
        )
        return "proceed"

    class Bridge:
        def record_run_assistant_message(self, run_id, message_id):
            persisted_runs.append((run_id, message_id))

        def run_reply(self, **kwargs):
            candidate = kwargs["startup_instruction_candidate"]
            delivery = InstructionChainDelivery(
                source_digests=(candidate.source.digest,),
                outcomes=candidate.outcomes,
            )
            snapshot = InstructionSnapshot(
                binding_id=candidate.binding_id,
                binding_root=candidate.binding_root,
                locator_fingerprint=candidate.locator_fingerprint,
                dispatch_started_wall_ns=candidate.dispatch_started_wall_ns,
                startup_source=candidate.source,
                global_outcomes=candidate.outcomes,
                primary_delivery=delivery,
                warning_codes=(),
            )
            before_confirmation = len(owning_loop_calls)
            decision = kwargs["confirm_project_instruction_dispatch"](snapshot)
            confirmation_loop_calls.extend(owning_loop_calls[before_confirmation:])
            confirmation_decisions.append(decision)
            if decision == "proceed":
                provider_transmissions.append(True)
            return "run-1", RunOutcome(status=RUN_CANCELLED, steps=[], final_text="")

    class Gateway:
        async def resolve_for_send(self, _selection):
            return with_destination(
                ConsoleProviderResolution(
                    provider="OpenAI",
                    base_url="https://user:password@api.example/v1?secret=yes",
                    model="test-model",
                    ready=True,
                    readiness_key="openai",
                    execution_key="openai",
                    max_tokens=128,
                )
            )

    gateway = Gateway()
    controller = ConsoleChatController(
        store=store,
        provider_gateway=gateway,
        provider="openai",
        model="test-model",
        agent_bridge=Bridge(),
        agent_runtime_enabled=True,
        confirm_project_instruction_dispatch=confirm,
    )
    bind_app(controller, SimpleNamespace(
        call_from_thread=call_from_thread,
        workspace_registry_service=registry,
    ))

    result = await controller.submit_draft("question")

    assert result.accepted is True
    assert provider_transmissions == []
    # Other authority checks also marshal callbacks; pin the two confirmation
    # commits themselves, and require clean cancellation rather than a stub error.
    assert len(confirmation_loop_calls) == 2
    assert confirmation_decisions == ["cancel"]
    assert len(notices) == 1
    assert len(persisted_runs) == 1 and persisted_runs[0][0] == "run-1"
    state = controller.run_state_for(session.id)
    assert state.status is ConsoleRunStatus.FAILED
    assert state.visible_copy == "Response stopped/cancelled."
    assert notices[0].session_id == session.id
    assert notices[0].destination_label == "OpenAI (https://api.example)"
    assert SENTINEL not in repr(notices[0])


@pytest.mark.asyncio
@pytest.mark.parametrize("drift", ["notice_key", "session_closed"])
async def test_state_drift_after_preparation_cancels_before_any_prompt(tmp_path, drift):
    """Dispatch consent is checked against the state captured at preparation."""
    from dataclasses import replace

    (tmp_path / "AGENTS.md").write_text(SENTINEL)
    binding = _binding(tmp_path)
    registry = LocalWorkspaceRegistryService(
        WorkspaceDB(tmp_path / "workspaces.db", client_id="instruction-drift")
    )
    registry.create_workspace(workspace_id="w1", name="Workspace 1")
    registry.save_runtime_binding(binding)
    store = persisted_console_store(
        db_path=tmp_path / "chat.db", workspace_registry=registry
    )
    session = store.create_session(workspace_id="w1")
    notices, decisions = [], []

    class Bridge:
        def record_run_assistant_message(self, run_id, message_id):
            pass

        def run_reply(self, **kwargs):
            candidate = kwargs["startup_instruction_candidate"]
            if drift == "notice_key":
                # Another turn's consent landed after this one was prepared.
                store.set_session_project_instruction_state(
                    session.id,
                    replace(
                        store.sessions()[0].project_instruction_state,
                        project_instruction_notice_key="consented-elsewhere",
                    ),
                )
            else:
                store._sessions.pop(session.id)
            snapshot = InstructionSnapshot(
                binding_id=candidate.binding_id,
                binding_root=candidate.binding_root,
                locator_fingerprint=candidate.locator_fingerprint,
                dispatch_started_wall_ns=candidate.dispatch_started_wall_ns,
                startup_source=candidate.source,
                global_outcomes=candidate.outcomes,
                primary_delivery=InstructionChainDelivery(
                    source_digests=(candidate.source.digest,),
                    outcomes=candidate.outcomes,
                ),
                warning_codes=(),
            )
            decisions.append(kwargs["confirm_project_instruction_dispatch"](snapshot))
            return "run-1", RunOutcome(status=RUN_CANCELLED, steps=[], final_text="")

    class Gateway:
        async def resolve_for_send(self, _selection):
            return with_destination(
                ConsoleProviderResolution(
                    provider="OpenAI",
                    base_url="https://api.example/v1",
                    model="test-model",
                    ready=True,
                    readiness_key="openai",
                    execution_key="openai",
                    max_tokens=128,
                )
            )

    controller = ConsoleChatController(
        store=store,
        provider_gateway=Gateway(),
        provider="openai",
        model="test-model",
        agent_bridge=Bridge(),
        agent_runtime_enabled=True,
        confirm_project_instruction_dispatch=lambda notice: (
            notices.append(notice) or "proceed"
        ),
    )
    bind_app(controller, SimpleNamespace(
        call_from_thread=lambda callback: callback(),
        workspace_registry_service=registry,
    ))

    await controller.submit_draft("question")

    assert decisions == ["cancel"]
    assert notices == []


@pytest.mark.asyncio
async def test_folderless_session_skips_optional_project_instructions_and_runs(
    tmp_path,
):
    registry = LocalWorkspaceRegistryService(
        WorkspaceDB(tmp_path / "workspaces.db", client_id="folderless")
    )
    registry.ensure_default_workspace()
    store = persisted_console_store(
        db_path=tmp_path / "chat.db", workspace_registry=registry
    )
    session = store.create_session(workspace_id="workspace-default")
    bridge_calls = []
    setup_calls = []

    class Bridge:
        def run_reply(self, **kwargs):
            bridge_calls.append(kwargs)
            return "run-1", RunOutcome(status=RUN_DONE, steps=[], final_text="")

    class Gateway:
        async def resolve_for_send(self, _selection):
            return with_destination(
                ConsoleProviderResolution(
                    provider="DeepSeek",
                    base_url="https://api.deepseek.com",
                    model="deepseek-chat",
                    ready=True,
                    readiness_key="deepseek",
                    execution_key="deepseek",
                    max_tokens=128,
                )
            )

    async def select_binding(*args):
        setup_calls.append(args)
        return "cancel", None

    controller = ConsoleChatController(
        store=store,
        provider_gateway=Gateway(),
        provider="deepseek",
        model="deepseek-chat",
        agent_bridge=Bridge(),
        agent_runtime_enabled=True,
        select_project_instruction_binding=select_binding,
    )
    bind_app(controller, SimpleNamespace(
        workspace_registry_service=registry,
    ))

    result = await controller.submit_draft("question")

    assert result.accepted is True
    assert result.should_clear_draft is True
    assert setup_calls == []
    assert len(bridge_calls) == 1
    assert bridge_calls[0]["startup_instruction_candidate"] is None
    assert controller.run_state_for(session.id).status.value == "completed"


def test_removed_or_retargeted_binding_never_silently_retargets(tmp_path):
    original = tmp_path / "original"
    retarget = tmp_path / "retarget"
    original.mkdir()
    retarget.mkdir()
    state = ProjectInstructionControlState(
        project_instructions_enabled=True,
        working_folder_binding_id="b1",
        working_folder_locator_fingerprint=fingerprint_canonical_locator(
            str(original.resolve())
        ),
    )
    with pytest.raises(ProjectInstructionBindingRecovery, match="binding_unavailable"):
        resolve_project_instruction_binding(_session(state), _BindingRegistry([]))
    with pytest.raises(ProjectInstructionBindingRecovery, match="binding_retargeted"):
        resolve_project_instruction_binding(
            _session(state), _BindingRegistry([_binding(retarget)])
        )


def test_disabled_session_does_not_consult_registry(tmp_path):
    class ExplodingRegistry:
        def list_runtime_bindings(self, _workspace_id):
            raise AssertionError("disabled sessions must not discover bindings")

    assert (
        resolve_project_instruction_binding(
            _session(ProjectInstructionControlState.legacy_disabled()),
            ExplodingRegistry(),
        )
        is None
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("ephemeral", [True, False])
async def test_project_instruction_disable_terminalizes_and_allows_retry(
    tmp_path, ephemeral
):
    """Disabling unavailable instructions must not strand the Console run."""

    registry = LocalWorkspaceRegistryService(
        WorkspaceDB(tmp_path / "workspaces.db", client_id="instruction-disable")
    )
    registry.create_workspace(workspace_id="w1", name="Workspace 1")
    store = persisted_console_store(
        db_path=tmp_path / "chat.db", workspace_registry=registry
    )
    session = store.create_session(workspace_id="w1", ephemeral=ephemeral)
    store.set_session_project_instruction_state(
        session.id,
        ProjectInstructionControlState(
            project_instructions_enabled=True,
            working_folder_binding_id="removed-binding",
            working_folder_locator_fingerprint="f" * 64,
        ),
    )
    provider_calls = []
    bridge_calls = []

    class Gateway:
        async def resolve_for_send(self, _selection):
            provider_calls.append(True)
            return with_destination(
                ConsoleProviderResolution(
                    provider="OpenAI",
                    base_url="http://127.0.0.1:18991/v1",
                    model="gpt-4o-mini",
                    ready=True,
                    readiness_key="openai",
                    execution_key="openai",
                    max_tokens=128,
                )
            )

    class Bridge:
        def run_reply(self, **_kwargs):
            bridge_calls.append(True)
            return "run-1", RunOutcome(status=RUN_DONE, steps=[], final_text="done")

    async def disable(_session_id, _options, _recovery_code):
        return "disable", None

    controller = ConsoleChatController(
        store=store,
        provider_gateway=Gateway(),
        provider="openai",
        model="gpt-4o-mini",
        agent_bridge=Bridge(),
        agent_runtime_enabled=True,
        select_project_instruction_binding=disable,
    )
    bind_app(controller, SimpleNamespace(
        workspace_registry_service=registry,
        call_from_thread=lambda callback: callback(),
    ))

    first = await controller.submit_draft("first")

    assert first.accepted is (not ephemeral)
    assert first.visible_copy == (
        "project_instructions_disabled"
        if ephemeral
        else "Accepted turn is retained for recovery."
    )
    assert session.project_instruction_state == (
        ProjectInstructionControlState.legacy_disabled()
    )
    assert controller.run_state_for(session.id).status is ConsoleRunStatus.BLOCKED
    assert bridge_calls == []

    if not ephemeral:
        # Durable acceptance owns the pending response until explicit recovery.
        blocked = await controller.submit_draft("premature retry")
        assert blocked.accepted is False
        assert bridge_calls == []
        assert store.dispatch_recovery_for_session(session.id) is not None
        await controller.discard_dispatch_recovery(session.id)
        assert store.dispatch_recovery_for_session(session.id) is None

    second = await controller.submit_draft("second")

    assert second.accepted is True
    assert bridge_calls == [True]
    assert len(provider_calls) == 2


# ---------------------------------------------------------------------------
# task-32483: a turn refused at project-instruction setup must TERMINALIZE --
# the run state must leave the slot-occupying set and the pending placeholder
# must not linger, or the session's send gate sticks at "Wait for this turn
# to be accepted before queueing a message." forever.
# ---------------------------------------------------------------------------

from tldw_chatbook.Chat.console_chat_models import (  # noqa: E402
    ConsoleMessageRole,
    ConsoleRunStatus,
)


class _RefusalProbeBridge:
    """Agent bridge double: records whether a run ever reached the agent loop."""

    def __init__(self):
        self.calls = 0

    def run_reply(self, **kwargs):
        self.calls += 1
        return "run-1", RunOutcome(status=RUN_DONE, steps=[], final_text="done.")


class _RefusalProbeGateway:
    async def resolve_for_send(self, _selection):
        return with_destination(
            ConsoleProviderResolution(
                provider="OpenAI",
                base_url="https://api.example/v1",
                model="test-model",
                ready=True,
                readiness_key="openai",
                execution_key="openai",
                max_tokens=128,
            )
        )


def _refusal_probe_controller(store, bridge, registry):
    controller = ConsoleChatController(
        store=store,
        provider_gateway=_RefusalProbeGateway(),
        provider="openai",
        model="test-model",
        agent_bridge=bridge,
        agent_runtime_enabled=True,
    )
    bind_app(controller, SimpleNamespace(workspace_registry_service=registry))
    return controller


def _assert_turn_released(controller, store, session_id, visible_copy):
    run_state = controller.run_state_for(session_id)
    assert run_state.status is ConsoleRunStatus.BLOCKED
    assert run_state.is_send_allowed
    assistant = next(
        message
        for message in store.messages_for_session(session_id)
        if message.role is ConsoleMessageRole.ASSISTANT
    )
    assert assistant.status == "failed"
    assert controller.activity_for(session_id).occupies_slot is False


@pytest.mark.asyncio
async def test_preflight_disable_terminalizes_turn_and_releases_send_gate():
    store = ConsoleChatStore()
    session = store.create_session(workspace_id="w1", ephemeral=True)
    store.set_session_project_instruction_state(
        session.id,
        ProjectInstructionControlState(
            project_instructions_enabled=True,
            working_folder_binding_id="removed-binding",
            working_folder_locator_fingerprint="f" * 64,
        ),
    )
    bridge = _RefusalProbeBridge()
    controller = _refusal_probe_controller(store, bridge, _BindingRegistry([]))

    async def choose(_session_id, options, _code):
        assert options == ()
        return "disable", None

    controller._select_project_instruction_binding = choose

    result = await controller.submit_draft("first")

    assert result.accepted is False
    assert result.visible_copy == "project_instructions_disabled"
    assert bridge.calls == 0
    _assert_turn_released(
        controller, store, session.id, "project_instructions_disabled"
    )
    # The disable decision persists: a later send skips the preflight and
    # reaches the agent loop (the actual regression: the composer unbricks).
    result2 = await controller.submit_draft("second")
    assert bridge.calls == 1
    assert result2.accepted is True


@pytest.mark.asyncio
async def test_preflight_cancel_terminalizes_turn_and_releases_send_gate():
    store = ConsoleChatStore()
    session = store.create_session(workspace_id="w1", ephemeral=True)
    store.set_session_project_instruction_state(
        session.id,
        ProjectInstructionControlState(
            project_instructions_enabled=True,
            working_folder_binding_id="removed-binding",
            working_folder_locator_fingerprint="f" * 64,
        ),
    )
    bridge = _RefusalProbeBridge()
    controller = _refusal_probe_controller(store, bridge, _BindingRegistry([]))

    async def choose(_session_id, _options, _code):
        return "cancel", None

    controller._select_project_instruction_binding = choose

    result = await controller.submit_draft("first")

    assert result.accepted is False
    assert result.visible_copy == "choose_binding"
    assert bridge.calls == 0
    _assert_turn_released(controller, store, session.id, "choose_binding")
    # Cancel keeps the feature enabled; once the user disables it (or picks a
    # binding later), a subsequent send must still reach the agent loop.
    store.set_session_project_instruction_state(
        session.id, ProjectInstructionControlState.legacy_disabled()
    )
    result2 = await controller.submit_draft("second")
    assert bridge.calls == 1
    assert result2.accepted is True


@pytest.mark.asyncio
async def test_preflight_without_chooser_callback_terminalizes_turn():
    store = ConsoleChatStore()
    session = store.create_session(workspace_id="w1", ephemeral=True)
    store.set_session_project_instruction_state(
        session.id,
        ProjectInstructionControlState(
            project_instructions_enabled=True,
            working_folder_binding_id="removed-binding",
            working_folder_locator_fingerprint="f" * 64,
        ),
    )
    bridge = _RefusalProbeBridge()
    controller = _refusal_probe_controller(store, bridge, _BindingRegistry([]))
    # No chooser callback wired at all: the fail-closed branch must still
    # release the turn instead of stranding the send gate.
    controller._select_project_instruction_binding = None

    result = await controller.submit_draft("first")

    assert result.accepted is False
    assert result.visible_copy == "choose_binding"
    assert bridge.calls == 0
    _assert_turn_released(controller, store, session.id, "choose_binding")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("decision", "review_destination"),
    [("cancel", False), ("disable", False), ("cancel", True)],
)
async def test_declined_notice_blocks_the_turn_and_names_the_decline(
    tmp_path, decision, review_destination
):
    """TASK-33621.98: declining "Send project instructions?" said only "Response failed."

    The user's own Cancel/Disable reached the bridge as an ordinary runtime
    cancellation (AgentService returns RUN_CANCELLED for any non-proceed
    answer; pinned by test_cancel_and_disable_abort_before_provider_and_discard_snapshot),
    so the turn ended FAILED with no reason and ``blocker=-`` in the log. A
    review destination's notice is not the primary send's decline and keeps
    the ordinary cancellation.
    """
    from tldw_chatbook.Chat.console_chat_models import ConsoleSubmitBlocker

    (tmp_path / "AGENTS.md").write_text(SENTINEL)
    registry = LocalWorkspaceRegistryService(
        WorkspaceDB(tmp_path / "workspaces.db", client_id="instruction-decline")
    )
    registry.create_workspace(workspace_id="w1", name="Workspace 1")
    registry.save_runtime_binding(_binding(tmp_path))
    store = persisted_console_store(
        db_path=tmp_path / "chat.db", workspace_registry=registry
    )
    session = store.create_session(workspace_id="w1")
    sent = []

    class Bridge:
        def record_run_assistant_message(self, run_id, message_id):
            pass

        def run_reply(self, **kwargs):
            candidate = kwargs["startup_instruction_candidate"]
            if candidate is None:  # instructions off: nothing to confirm
                sent.append(True)
                return "run-1", RunOutcome(status=RUN_DONE, steps=[], final_text="ok")
            snapshot = InstructionSnapshot(
                binding_id=candidate.binding_id,
                binding_root=candidate.binding_root,
                locator_fingerprint=candidate.locator_fingerprint,
                dispatch_started_wall_ns=candidate.dispatch_started_wall_ns,
                startup_source=candidate.source,
                global_outcomes=candidate.outcomes,
                primary_delivery=InstructionChainDelivery(
                    source_digests=(candidate.source.digest,),
                    outcomes=candidate.outcomes,
                ),
                warning_codes=(),
            )
            confirm = kwargs["confirm_project_instruction_dispatch"]
            answer = (
                confirm(snapshot, review_target)
                if review_destination
                else confirm(snapshot)
            )
            if answer == "proceed":
                sent.append(True)
                return "run-1", RunOutcome(status=RUN_DONE, steps=[], final_text="ok")
            return "run-1", RunOutcome(status=RUN_CANCELLED, steps=[], final_text="")

    review_target = with_destination(
        ConsoleProviderResolution(
            provider="OpenAI",
            base_url="https://review.example/v1",
            model="review-model",
            ready=True,
            readiness_key="openai",
            execution_key="openai",
            max_tokens=128,
        )
    )

    class Gateway:
        async def resolve_for_send(self, _selection):
            return with_destination(
                ConsoleProviderResolution(
                    provider="OpenAI",
                    base_url="https://api.example/v1",
                    model="test-model",
                    ready=True,
                    readiness_key="openai",
                    execution_key="openai",
                    max_tokens=128,
                )
            )

    controller = ConsoleChatController(
        store=store,
        provider_gateway=Gateway(),
        provider="openai",
        model="test-model",
        agent_bridge=Bridge(),
        agent_runtime_enabled=True,
        confirm_project_instruction_dispatch=lambda _notice: decision,
    )
    bind_app(controller, SimpleNamespace(
        call_from_thread=lambda callback: callback(),
        workspace_registry_service=registry,
    ))

    result = await controller.submit_draft("question")

    assert sent == []
    assert result.accepted is True
    state = controller.run_state_for(session.id)
    if review_destination:
        assert result.blocker is None
        assert state.status is ConsoleRunStatus.FAILED
        return
    assert result.blocker is ConsoleSubmitBlocker.PROJECT_INSTRUCTIONS_DECLINED
    assert state.status is ConsoleRunStatus.BLOCKED
    assert state.visible_copy.startswith("Not sent: ")
    # The failed reply itself names the decline (Retry lives on it); no bare
    # "Response failed." bubble and no separate system row.
    rows = store.messages_for_session(session.id)
    assert rows[-1].role is ConsoleMessageRole.ASSISTANT
    assert rows[-1].status == "failed"
    assert rows[-1].content == state.visible_copy
    assert not any(row.role is ConsoleMessageRole.SYSTEM for row in rows)
    # A later send is not held by the declined turn, and the decline is not
    # carried into it.
    controller._confirm_project_instruction_dispatch = lambda _notice: "proceed"
    again = await controller.submit_draft("question again")
    assert again.accepted is True
    if decision == "disable":
        assert sent == [True]
    assert controller.run_state_for(session.id).status is not ConsoleRunStatus.BLOCKED


def test_a_decline_is_claimed_only_by_the_reply_it_ended():
    """TASK-33621.98 review: a record a Stop or an exception left unclaimed must
    not label a later turn's ordinary cancellation as a decline."""
    from tldw_chatbook.Chat import console_project_dispatch as dispatch

    dispatch._DECLINED["session"] = ("reply-1", "cancel")
    assert dispatch.take_declined_notice("session", "reply-2") is None
    assert "session" not in dispatch._DECLINED
    dispatch._DECLINED["session"] = ("reply-3", "disable")
    assert dispatch.take_declined_notice("session", "reply-3") == "disable"


def _acknowledgement_rig(tmp_path, *, answer="proceed", restart=False):
    """A persisted Console whose new chats in workspace ``w1`` reach consent.

    ``restart`` reopens the same workspace registry file in a fresh registry,
    store and controller, as an app restart would.
    """
    game, assets = tmp_path / "game", tmp_path / "assets"
    if not restart:
        game.mkdir()
        assets.mkdir()
        (game / "AGENTS.md").write_text(SENTINEL)
    registry = LocalWorkspaceRegistryService(
        WorkspaceDB(tmp_path / "workspaces.db", client_id="instruction-ack")
    )
    if not restart:
        registry.create_workspace(workspace_id="w1", name="Workspace 1")
        registry.save_runtime_binding(_binding(game))
    store = persisted_console_store(
        db_path=tmp_path / ("chat-restarted.db" if restart else "chat.db"),
        workspace_registry=registry,
    )
    rig = SimpleNamespace(
        registry=registry,
        assets=assets,
        notices=[],
        decisions=[],
        endpoint=["https://api.example/v1"],
    )

    def confirm(notice):
        rig.notices.append(notice)
        return answer

    class Bridge:
        def record_run_assistant_message(self, run_id, message_id):
            pass

        def run_reply(self, **kwargs):
            candidate = kwargs["startup_instruction_candidate"]
            snapshot = InstructionSnapshot(
                binding_id=candidate.binding_id,
                binding_root=candidate.binding_root,
                locator_fingerprint=candidate.locator_fingerprint,
                dispatch_started_wall_ns=candidate.dispatch_started_wall_ns,
                startup_source=candidate.source,
                global_outcomes=candidate.outcomes,
                primary_delivery=InstructionChainDelivery(
                    source_digests=(candidate.source.digest,),
                    outcomes=candidate.outcomes,
                ),
                warning_codes=(),
            )
            rig.decisions.append(
                kwargs["confirm_project_instruction_dispatch"](snapshot)
            )
            return "run-1", RunOutcome(status=RUN_CANCELLED, steps=[], final_text="")

    class Gateway:
        async def resolve_for_send(self, _selection):
            return with_destination(
                ConsoleProviderResolution(
                    provider="OpenAI",
                    base_url=rig.endpoint[0],
                    model="test-model",
                    ready=True,
                    readiness_key="openai",
                    execution_key="openai",
                    max_tokens=128,
                )
            )

    controller = ConsoleChatController(
        store=store,
        provider_gateway=Gateway(),
        provider="openai",
        model="test-model",
        agent_bridge=Bridge(),
        agent_runtime_enabled=True,
        confirm_project_instruction_dispatch=confirm,
    )
    bind_app(
        controller,
        SimpleNamespace(
            call_from_thread=lambda callback: callback(),
            workspace_registry_service=registry,
        ),
    )
    game_selected = ProjectInstructionControlState(
        project_instructions_enabled=True,
        working_folder_binding_id="b1",
        working_folder_locator_fingerprint=fingerprint_canonical_locator(
            str(game.resolve())
        ),
    )

    async def new_chat_send():
        store.create_session(workspace_id="w1", project_instruction_state=game_selected)
        await controller.submit_draft("question")

    rig.new_chat_send = new_chat_send
    return rig


def _remembered_rows(registry) -> int:
    with registry.db.connection() as conn:
        return conn.execute(
            "SELECT COUNT(*) FROM workspace_project_instruction_acks"
        ).fetchone()[0]


@pytest.mark.asyncio
async def test_new_chat_in_an_acknowledged_workspace_is_not_asked_again(tmp_path):
    """ADR-317 amendment (TASK-47859): Proceed is remembered for the workspace,
    its bound folder set and the provider destination. A second new chat there
    is not asked; a changed folder set or destination asks again."""
    rig = _acknowledgement_rig(tmp_path)

    await rig.new_chat_send()
    await rig.new_chat_send()
    assert rig.decisions == ["proceed", "proceed"]
    assert len(rig.notices) == 1  # the second new chat was not asked

    rig.registry.save_runtime_binding(_binding(rig.assets, "b2"))
    await rig.new_chat_send()
    assert len(rig.notices) == 2  # the bound folder set changed

    await rig.new_chat_send()
    assert len(rig.notices) == 2
    rig.endpoint[0] = "https://other.example/v1"
    await rig.new_chat_send()
    assert len(rig.notices) == 3  # the provider destination changed
    assert rig.decisions == ["proceed"] * 5


@pytest.mark.asyncio
@pytest.mark.parametrize("answer", ["cancel", "disable"])
async def test_cancel_and_disable_remember_nothing(tmp_path, answer):
    """ADR-317 amendment: only Proceed is remembered for the workspace."""
    rig = _acknowledgement_rig(tmp_path, answer=answer)

    await rig.new_chat_send()
    await rig.new_chat_send()

    assert rig.decisions == [answer, answer]
    assert len(rig.notices) == 2  # nothing was remembered, so asked again
    assert _remembered_rows(rig.registry) == 0


@pytest.mark.asyncio
async def test_remembered_consent_survives_a_restart(tmp_path):
    """The acknowledgement lives in the workspace registry file, not memory."""
    first = _acknowledgement_rig(tmp_path)
    await first.new_chat_send()
    assert len(first.notices) == 1
    first.registry.db.close()

    restarted = _acknowledgement_rig(tmp_path, restart=True)
    await restarted.new_chat_send()

    assert restarted.notices == []
    assert restarted.decisions == ["proceed"]


@pytest.mark.asyncio
async def test_ask_again_makes_the_next_new_chat_ask(tmp_path):
    """Settings' "Ask again about project instructions" takes the answer back."""
    rig = _acknowledgement_rig(tmp_path)
    await rig.new_chat_send()
    await rig.new_chat_send()
    assert len(rig.notices) == 1

    assert rig.registry.db.clear_project_instruction_acknowledgements("w1") == 1
    await rig.new_chat_send()

    assert len(rig.notices) == 2
    assert rig.decisions == ["proceed"] * 3
