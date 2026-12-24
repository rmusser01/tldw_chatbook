from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from Tests.agent_runs_owner import owned_agent_runs_db
from tldw_chatbook.Agents.agent_models import (
    RUN_DONE,
    AgentConfig,
    FirstRequestSchemaPlan,
    ToolCall,
)
from tldw_chatbook.Agents.agent_service import AgentService
from tldw_chatbook.Agents.raw_shell_tool_provider import RawShellToolProvider
from tldw_chatbook.Agents.run_context import use_run_id, use_tool_call_id
from tldw_chatbook.Agents.tool_catalog import ToolCatalogRegistry
from tldw_chatbook.Chat.console_chat_controller import (
    ConsoleChatController,
    build_raw_shell_review_hook,
)
from tldw_chatbook.MCP.permission_store import EffectiveToolState
from tldw_chatbook.Tools.raw_cli_executor import RawCliRequest, RawCliResult
from Tests.Chat.console_controller_factory import bind_app

ASK = EffectiveToolState(state="ask", origin="global_default")
OFF = EffectiveToolState(state="deny", origin="tool_override")


class _Runtime:
    def __init__(self) -> None:
        self.permitted = True
        self.armed = True
        self.grants: set[str] = set()
        self.execute_calls: list[RawCliRequest] = []
        self.terminal_state = "exited"
        self.exit_code: int | None = 0
        self.stdout = "hello from raw shell"
        self.stderr = ""
        self.truncated = False
        self.cleanup_proven = True
        self.model_authority_revoker = None

    def grant_model_session(self, console_session_id: str) -> None:
        self.grants.add(console_session_id)

    def model_session_granted(self, console_session_id: str) -> bool:
        return console_session_id in self.grants

    def set_model_authority_revoker(self, callback) -> None:
        self.model_authority_revoker = callback

    def execute(self, request: RawCliRequest, on_event, **_kwargs) -> RawCliResult:
        self.execute_calls.append(request)
        return RawCliResult(
            invocation_id=request.invocation_id,
            caller=request.caller,
            resolved_shell="/bin/bash",
            initial_directory=request.initial_directory,
            elapsed_seconds=0.25,
            stdout_preview=self.stdout,
            stderr_preview=self.stderr,
            record_output=self.stdout + self.stderr,
            exit_code=self.exit_code,
            terminal_state=self.terminal_state,
            truncated=self.truncated,
            cleanup_proven=self.cleanup_proven,
        )


def _provider(
    tmp_path: Path,
    *,
    runtime: _Runtime | None = None,
    gates: dict[str, object] | None = None,
) -> tuple[RawShellToolProvider, _Runtime, dict[str, object]]:
    runtime = runtime or _Runtime()
    gates = gates or {"local": True, "blocked": False, "state": ASK}
    provider = RawShellToolProvider(
        runtime=runtime,
        console_session_id="console-session",
        initial_directory=lambda: tmp_path,
        resolve_state=lambda _hub: gates["state"],
        local_tools_enabled=lambda: gates["local"],
        kill_switch=lambda: gates["blocked"],
    )
    return provider, runtime, gates


def _approve_once(provider: RawShellToolProvider, command: str, call_id: str) -> None:
    pending = provider.pending_gate_for(
        ToolCall("shell_exec", {"command": command}, call_id)
    )
    assert pending is not None
    provider.apply_batch_decisions("run-1", {call_id: "approve_once"}, [pending])


@pytest.mark.parametrize(
    "closed_gate", ["permitted", "armed", "local", "blocked", "off"]
)
def test_stale_provider_rechecks_every_gate_before_executor_dispatch(
    tmp_path: Path, closed_gate: str
) -> None:
    provider, runtime, gates = _provider(tmp_path)
    _approve_once(provider, "printf stale", "call-1")

    if closed_gate == "permitted":
        runtime.permitted = False
    elif closed_gate == "armed":
        runtime.armed = False
    elif closed_gate == "local":
        gates["local"] = False
    elif closed_gate == "blocked":
        gates["blocked"] = True
    else:
        gates["state"] = OFF

    with use_run_id("run-1"), use_tool_call_id("call-1"):
        result = provider.invoke("shell_exec", {"command": "printf stale"})

    assert result.ok is False
    assert result.outcome == "blocked"
    assert runtime.execute_calls == []


def test_approved_call_reuses_runtime_and_returns_bounded_success(
    tmp_path: Path,
) -> None:
    provider, runtime, _gates = _provider(tmp_path)
    runtime.stdout = "x" * 10_000
    runtime.truncated = True
    _approve_once(provider, "printf hello", "call-1")

    with use_run_id("run-1"), use_tool_call_id("call-1"):
        result = provider.invoke("shell_exec", {"command": "printf hello"})

    assert result.ok is True
    assert len(runtime.execute_calls) == 1
    request = runtime.execute_calls[0]
    assert request.caller == "model"
    assert request.console_session_id == "console-session"
    assert request.command == "printf hello"
    assert runtime.stdout in result.content
    assert "terminal_state: exited" in result.content
    assert "truncated: true" in result.content
    assert "cleanup_proven: true" in result.content


@pytest.mark.parametrize(
    ("terminal_state", "exit_code", "outcome", "detail"),
    (
        ("exited", 9, "failed", "exit_code: 9"),
        ("timed_out", None, "timeout", "terminal_state: timed_out"),
        ("cancelled", None, "cancelled", "terminal_state: cancelled"),
        ("refused", None, "blocked", "terminal_state: refused"),
        ("spawn_failed", None, "failed", "terminal_state: spawn_failed"),
        (
            "containment_unavailable",
            None,
            "failed",
            "terminal_state: containment_unavailable",
        ),
    ),
)
def test_terminal_results_map_to_stable_tool_outcomes(
    tmp_path: Path,
    terminal_state: str,
    exit_code: int | None,
    outcome: str,
    detail: str,
) -> None:
    provider, runtime, _gates = _provider(tmp_path)
    runtime.terminal_state = terminal_state
    runtime.exit_code = exit_code
    runtime.stderr = "diagnostic"
    _approve_once(provider, "printf result", "call-1")

    with use_run_id("run-1"), use_tool_call_id("call-1"):
        result = provider.invoke("shell_exec", {"command": "printf result"})

    assert result.ok is False
    assert result.outcome == outcome
    assert detail in result.error
    assert "cleanup_proven: true" in result.error


class _PermissionService:
    def __init__(self, gates: dict[str, object]) -> None:
        self.gates = gates

    def get_kill_switch(self) -> bool:
        return bool(self.gates["blocked"])

    def gate_tool_test(self, _hub) -> EffectiveToolState:
        return self.gates["state"]


@pytest.mark.parametrize(
    ("permitted", "armed", "local", "blocked", "expected"),
    (
        (False, True, True, False, False),
        (True, False, True, False, False),
        (True, True, False, False, False),
        (True, True, True, True, False),
        (True, True, True, False, True),
    ),
)
def test_controller_composes_raw_provider_only_while_all_live_gates_are_open(
    tmp_path: Path,
    permitted: bool,
    armed: bool,
    local: bool,
    blocked: bool,
    expected: bool,
) -> None:
    runtime = _Runtime()
    runtime.permitted = permitted
    runtime.armed = armed
    gates: dict[str, object] = {"blocked": blocked, "state": ASK}
    controller = object.__new__(ConsoleChatController)

    def progress_sink(_run_id, _call_id, _event) -> None:
        return None

    controller._agent_bridge = SimpleNamespace(raw_shell_progress_sink=progress_sink)
    bind_app(controller, SimpleNamespace(
        unified_mcp_service=_PermissionService(gates),
        raw_cli_runtime=runtime,
    ))
    turn_context = SimpleNamespace(
        tool_configuration={"local_tools_enabled": local},
        tool_policy_profile_id="default",
        scratch_space=SimpleNamespace(root=tmp_path),
    )

    provider, hook = controller._compose_raw_shell_provider(
        session_id="console-session",
        turn_context=turn_context,
    )

    assert (provider is not None) is expected
    assert (hook is not None) is expected
    if provider is not None:
        assert provider._progress_sink is progress_sink  # noqa: SLF001


class _ScriptedChat:
    def __init__(self, replies: list[str]) -> None:
        self.replies = list(replies)
        self.calls: list[dict[str, object]] = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        reply = self.replies.pop(0)
        message = reply if isinstance(reply, dict) else {"content": reply}
        return {"choices": [{"message": message}]}


def _fence(name: str, arguments: dict[str, object]) -> str:
    payload = json.dumps({"name": name, "arguments": arguments})
    return f"```tool_call\n{payload}\n```"


def _native_call(name: str, arguments: dict[str, object], call_id: str) -> dict:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments)},
    }


@pytest.mark.bootstrap_profile
def test_agent_service_executes_raw_shell_as_an_ordinary_tool_result(
    tmp_path: Path,
) -> None:
    provider, runtime, _gates = _provider(tmp_path)
    registry = ToolCatalogRegistry()
    registry.register_provider(provider)
    approval_rows = []

    def approve_once(rows):
        approval_rows.extend(rows)
        return {(row.call_id or row.llm_name): "approve_once" for row in rows}

    chat = _ScriptedChat(
        [
            _fence("shell_exec", {"command": "printf integration"}),
            "The raw command completed.",
        ]
    )
    db = owned_agent_runs_db(tmp_path / "runs.db", client_id="test")
    service = AgentService(
        db=db,
        registry=registry,
        chat_call=chat,
        review_tool_calls=build_raw_shell_review_hook(provider, approve_once),
        review_state_scope=provider.stamp_scope,
    )

    _run_id, outcome = service.run_turn(
        conversation_id="raw-shell-e2e",
        messages=[{"role": "user", "content": "run the command"}],
        config=AgentConfig(
            model="test-model",
            system_prompt="You are helpful.",
            allowed_tools=("shell_exec",),
            native_tools=False,
        ),
        first_request_schema_plan=FirstRequestSchemaPlan(
            active_schemas=(provider.load_schema("shell_exec"),),
            runtime_schemas=(),
            offer_find_load=False,
            log_active=False,
            system_prompt="You are helpful.",
        ),
        api_endpoint="llama_cpp",
        should_cancel=lambda: False,
    )

    assert outcome.status == RUN_DONE
    assert outcome.final_text == "The raw command completed."
    assert len(runtime.execute_calls) == 1
    assert len(approval_rows) == 1
    tool_calls = [step for step in outcome.steps if step.kind == "tool_call"]
    tool_results = [step for step in outcome.steps if step.kind == "tool_result"]
    assert tool_calls[0].call_id
    assert tool_results[0].call_id == tool_calls[0].call_id
    assert runtime.execute_calls[0].invocation_id == tool_calls[0].call_id
    assert [step.tool_name for step in tool_results] == ["shell_exec"]
    assert "hello from raw shell" in tool_results[0].result
    assert any(
        message["role"] == "user"
        and message["content"].startswith("Tool result for shell_exec: ")
        and "hello from raw shell" in message["content"]
        for message in chat.calls[1]["messages_payload"]
    )
    rows = db.list_runs("raw-shell-e2e", include_superseded=True)
    assert rows
    assert all(row["agent_kind"] != "local_command" for row in rows)


def test_duplicate_native_call_ids_keep_raw_shell_approvals_independent(
    tmp_path: Path,
) -> None:
    provider, runtime, _gates = _provider(tmp_path)
    registry = ToolCatalogRegistry()
    registry.register_provider(provider)
    approval_rows = []

    def approve_only_second(rows):
        approval_rows.extend(rows)
        assert [(row.call_id, row.full_command) for row in rows] == [
            ("shared", "printf denied"),
            ("shared#1", "printf approved"),
        ]
        return {"shared": "deny", "shared#1": "approve_once"}

    chat = _ScriptedChat(
        [
            {
                "content": None,
                "tool_calls": [
                    _native_call("shell_exec", {"command": "printf denied"}, "shared"),
                    _native_call(
                        "shell_exec", {"command": "printf approved"}, "shared"
                    ),
                ],
            },
            "The approved command completed.",
        ]
    )
    db = owned_agent_runs_db(tmp_path / "duplicate-runs.db", client_id="test")
    service = AgentService(
        db=db,
        registry=registry,
        chat_call=chat,
        review_tool_calls=build_raw_shell_review_hook(provider, approve_only_second),
        review_state_scope=provider.stamp_scope,
    )

    _run_id, outcome = service.run_turn(
        conversation_id="raw-shell-duplicate-call-ids",
        messages=[{"role": "user", "content": "run the approved command"}],
        config=AgentConfig(
            model="test-model",
            system_prompt="You are helpful.",
            allowed_tools=("shell_exec",),
            native_tools=True,
            response_reserve_tokens=100,
        ),
        api_endpoint="openai",
        should_cancel=lambda: False,
    )

    assert outcome.status == RUN_DONE
    assert [request.command for request in runtime.execute_calls] == ["printf approved"]
    assert runtime.execute_calls[0].invocation_id == "shared#1"
    assert len(approval_rows) == 2


def test_duplicate_native_ids_cannot_collide_with_model_supplied_suffixes(
    tmp_path: Path,
) -> None:
    provider, runtime, _gates = _provider(tmp_path)
    registry = ToolCatalogRegistry()
    registry.register_provider(provider)

    def approve_only_third(rows):
        assert [(row.call_id, row.full_command) for row in rows] == [
            ("shared", "printf first"),
            ("shared#1", "printf supplied-suffix"),
            ("shared#2", "printf approved"),
        ]
        return {
            "shared": "deny",
            "shared#1": "deny",
            "shared#2": "approve_once",
        }

    chat = _ScriptedChat(
        [
            {
                "content": None,
                "tool_calls": [
                    _native_call("shell_exec", {"command": "printf first"}, "shared"),
                    _native_call(
                        "shell_exec",
                        {"command": "printf supplied-suffix"},
                        "shared#1",
                    ),
                    _native_call(
                        "shell_exec", {"command": "printf approved"}, "shared"
                    ),
                ],
            },
            "The approved command completed.",
        ]
    )
    service = AgentService(
        db=owned_agent_runs_db(tmp_path / "suffix-runs.db", client_id="test"),
        registry=registry,
        chat_call=chat,
        review_tool_calls=build_raw_shell_review_hook(provider, approve_only_third),
        review_state_scope=provider.stamp_scope,
    )

    _run_id, outcome = service.run_turn(
        conversation_id="raw-shell-model-supplied-suffix",
        messages=[{"role": "user", "content": "run only the approved command"}],
        config=AgentConfig(
            model="test-model",
            system_prompt="You are helpful.",
            allowed_tools=("shell_exec",),
            native_tools=True,
            response_reserve_tokens=100,
        ),
        api_endpoint="openai",
        should_cancel=lambda: False,
    )

    assert outcome.status == RUN_DONE
    assert [request.command for request in runtime.execute_calls] == ["printf approved"]
    assert runtime.execute_calls[0].invocation_id == "shared#2"


def test_provider_generated_native_id_cannot_collide_with_model_supplied_id(
    tmp_path: Path,
) -> None:
    provider, runtime, _gates = _provider(tmp_path)
    registry = ToolCatalogRegistry()
    registry.register_provider(provider)

    def approve_only_idless(rows):
        assert [(row.call_id, row.full_command) for row in rows] == [
            ("call_1", "printf denied"),
            ("call_1#1", "printf approved"),
        ]
        return {"call_1": "deny", "call_1#1": "approve_once"}

    chat = _ScriptedChat(
        [
            {
                "content": None,
                "tool_calls": [
                    _native_call("shell_exec", {"command": "printf denied"}, "call_1"),
                    _native_call("shell_exec", {"command": "printf approved"}, ""),
                ],
            },
            "The approved command completed.",
        ]
    )
    service = AgentService(
        db=owned_agent_runs_db(tmp_path / "idless-runs.db", client_id="test"),
        registry=registry,
        chat_call=chat,
        review_tool_calls=build_raw_shell_review_hook(provider, approve_only_idless),
        review_state_scope=provider.stamp_scope,
    )

    _run_id, outcome = service.run_turn(
        conversation_id="raw-shell-idless-call",
        messages=[{"role": "user", "content": "run only the approved command"}],
        config=AgentConfig(
            model="test-model",
            system_prompt="You are helpful.",
            allowed_tools=("shell_exec",),
            native_tools=True,
            response_reserve_tokens=100,
        ),
        api_endpoint="openai",
        should_cancel=lambda: False,
    )

    assert outcome.status == RUN_DONE
    assert [request.command for request in runtime.execute_calls] == ["printf approved"]
    assert runtime.execute_calls[0].invocation_id == "call_1#1"


def test_hardline_floor_survives_an_active_session_grant(tmp_path: Path) -> None:
    """TASK-25905 AC#2: approve_session authorizes ordinary commands for the
    rest of the session -- the hardline floor still refuses, names its rule,
    and is distinguishable from a user denial."""
    provider, runtime, _gates = _provider(tmp_path)
    runtime.grant_model_session("console-session")

    with use_run_id("run-1"), use_tool_call_id("call-hardline"):
        ordinary = provider.invoke("shell_exec", {"command": "printf fine"})
        blocked = provider.invoke("shell_exec", {"command": "rm -rf /"})

    assert ordinary.ok is True
    assert blocked.ok is False
    assert blocked.outcome == "blocked"
    assert "hardline" in (blocked.error or "")
    assert "recursive-root-delete" in (blocked.error or "")
    assert "denial" not in (blocked.error or "").split("not a user")[0]
    assert len(runtime.execute_calls) == 1, "the hardline command reached the runtime"


def test_nonzero_exit_result_carries_one_labeled_hint(tmp_path: Path) -> None:
    """TASK-26006: the hint rides AFTER the untouched output, exactly once."""
    provider, runtime, _gates = _provider(tmp_path)
    runtime.grant_model_session("console-session")
    runtime.exit_code = 127
    runtime.stderr = "bash: pyest: command not found"

    with use_run_id("run-1"), use_tool_call_id("call-hint"):
        result = provider.invoke("shell_exec", {"command": "pyest -q"})

    assert result.ok is False
    assert "bash: pyest: command not found" in (
        result.error or ""
    ), "original output must be intact"
    assert (result.error or "").count("[tool hint]") == 1
    assert (result.error or "").index("command not found") < (result.error or "").index(
        "[tool hint]"
    ), "hint is appended, never interleaved"


def test_zero_exit_and_unknown_failures_get_no_hint(tmp_path: Path) -> None:
    provider, runtime, _gates = _provider(tmp_path)
    runtime.grant_model_session("console-session")

    with use_run_id("run-1"), use_tool_call_id("call-ok"):
        ok = provider.invoke("shell_exec", {"command": "printf fine"})
    runtime.exit_code = 3
    runtime.stderr = "a completely novel failure"
    with use_run_id("run-1"), use_tool_call_id("call-novel"):
        novel = provider.invoke("shell_exec", {"command": "printf hmm"})

    assert "[tool hint]" not in (ok.content or "")
    assert "[tool hint]" not in (novel.error or "")
