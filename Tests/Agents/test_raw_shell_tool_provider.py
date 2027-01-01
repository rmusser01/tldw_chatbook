from __future__ import annotations

import os
from pathlib import Path

import pytest
from pydantic import ValidationError as PydanticValidationError

from tldw_chatbook.Agents.raw_shell_tool_provider import (
    RAW_SHELL_SERVER_KEY,
    RAW_SHELL_TOOL_NAME,
    RawShellToolProvider,
)
from tldw_chatbook.MCP.permission_store import EffectiveToolState
from tldw_chatbook.Tools.raw_cli_executor import MAX_RAW_COMMAND_BYTES
from tldw_chatbook.Utils.input_validation import RawShellExecInput
from Tests.Chat.console_controller_factory import bind_app


class _RuntimeProbe:
    def __init__(self, *, permitted: bool = True, armed: bool = True) -> None:
        self.permitted = permitted
        self.armed = armed
        self.execute_calls: list[object] = []

    def model_session_granted(self, session_id):
        return False

    def execute(self, request, on_event):
        self.execute_calls.append((request, on_event))
        raise AssertionError("Slice 1 must not launch the raw executor")


def _provider(
    tmp_path: Path,
    *,
    runtime: _RuntimeProbe | None = None,
    state: EffectiveToolState | None = None,
    **kwargs,
) -> RawShellToolProvider:
    runtime = runtime or _RuntimeProbe()
    state = state or EffectiveToolState(state="ask", origin="global_default")
    return RawShellToolProvider(
        runtime=runtime,
        console_session_id="console-session",
        initial_directory=lambda: tmp_path,
        resolve_state=lambda _hub: state,
        local_tools_enabled=lambda: True,
        kill_switch=lambda: False,
        **kwargs,
    )


def test_provider_exposes_one_conditional_structured_schema(tmp_path: Path) -> None:
    provider = _provider(tmp_path)

    assert [(row.id, row.name) for row in provider.list_catalog()] == [
        ("raw_shell:shell_exec", RAW_SHELL_TOOL_NAME)
    ]
    schema = provider.load_schema("raw_shell:shell_exec")
    assert schema.name == "shell_exec"
    assert schema.parameters["required"] == ["command"]
    assert schema.parameters["additionalProperties"] is False
    properties = schema.parameters["properties"]
    assert properties["command"]["type"] == "string"
    assert properties["command"]["maxLength"] == MAX_RAW_COMMAND_BYTES
    assert properties["shell"]["enum"] == ["auto", "bash", "powershell", "cmd"]
    assert properties["shell"]["default"] == "auto"
    assert properties["initial_directory"]["type"] == "string"
    assert properties["timeout_seconds"]["maximum"] == 300


def test_shared_raw_shell_input_model_is_strict_and_bounded() -> None:
    validated = RawShellExecInput.model_validate(
        {
            "command": "printf hello",
            "shell": "bash",
            "initial_directory": "/tmp",
            "timeout_seconds": 17,
        }
    )
    assert validated.command == "printf hello"
    assert validated.shell == "bash"
    assert validated.initial_directory == "/tmp"
    assert validated.timeout_seconds == 17.0

    invalid_payloads = (
        {"command": 7},
        {"command": "pwd", "shell": "zsh"},
        {"command": "pwd", "initial_directory": None},
        {"command": "pwd", "timeout_seconds": True},
        {"command": "pwd", "unexpected": "value"},
    )
    for payload in invalid_payloads:
        with pytest.raises(PydanticValidationError):
            RawShellExecInput.model_validate(payload)


@pytest.mark.parametrize(
    ("permitted", "armed", "local_enabled", "blocked"),
    (
        (False, True, True, False),
        (True, False, True, False),
        (True, True, False, False),
        (True, True, True, True),
    ),
)
def test_catalog_is_absent_unless_every_runtime_gate_permits_it(
    tmp_path: Path,
    permitted: bool,
    armed: bool,
    local_enabled: bool,
    blocked: bool,
) -> None:
    provider = RawShellToolProvider(
        runtime=_RuntimeProbe(permitted=permitted, armed=armed),
        console_session_id="console-session",
        initial_directory=lambda: tmp_path,
        resolve_state=lambda _hub: EffectiveToolState(
            state="ask", origin="global_default"
        ),
        local_tools_enabled=lambda: local_enabled,
        kill_switch=lambda: blocked,
    )

    assert bool(provider.list_catalog()) is (
        permitted and armed and local_enabled and not blocked
    )


def test_raw_shell_hub_tool_is_always_projectable_and_process_tagged(
    tmp_path: Path,
) -> None:
    provider = _provider(
        tmp_path,
        runtime=_RuntimeProbe(permitted=False, armed=False),
    )

    hub = provider.hub_tool()

    assert hub.server_key == RAW_SHELL_SERVER_KEY
    assert hub.name == RAW_SHELL_TOOL_NAME
    assert hub.tags == ("process",)
    assert hub.executable is True


@pytest.mark.parametrize(
    "args",
    (
        {},
        {"command": 7},
        {"command": ""},
        {"command": "hello\x00world"},
        {"command": "x" * (MAX_RAW_COMMAND_BYTES + 1)},
        {"command": "pwd", "shell": "zsh"},
        {"command": "pwd", "shell": 1},
        {"command": "pwd", "initial_directory": "relative/path"},
        {"command": "pwd", "timeout_seconds": True},
        {"command": "pwd", "timeout_seconds": 0},
        {"command": "pwd", "timeout_seconds": 301},
        {"command": "pwd", "unexpected": "value"},
    ),
)
def test_invalid_arguments_fail_before_permission_or_launch(
    tmp_path: Path,
    args: dict,
) -> None:
    runtime = _RuntimeProbe()
    permission_reads: list[str] = []
    provider = RawShellToolProvider(
        runtime=runtime,
        console_session_id="console-session",
        initial_directory=lambda: tmp_path,
        resolve_state=lambda hub: (
            permission_reads.append(hub.name)
            or EffectiveToolState(state="allow", origin="tool_override")
        ),
        local_tools_enabled=lambda: True,
        kill_switch=lambda: False,
    )

    result = provider.invoke("raw_shell:shell_exec", args)

    assert result.ok is False
    assert "invalid shell_exec request" in result.error
    assert permission_reads == []
    assert runtime.execute_calls == []


def test_missing_initial_directory_fails_before_permission_or_launch(
    tmp_path: Path,
) -> None:
    runtime = _RuntimeProbe()
    permission_reads: list[str] = []
    provider = RawShellToolProvider(
        runtime=runtime,
        console_session_id="console-session",
        initial_directory=lambda: tmp_path,
        resolve_state=lambda hub: (
            permission_reads.append(hub.name)
            or EffectiveToolState(state="ask", origin="global_default")
        ),
        local_tools_enabled=lambda: True,
        kill_switch=lambda: False,
    )

    result = provider.invoke(
        "raw_shell:shell_exec",
        {"command": "pwd", "initial_directory": str(tmp_path / "missing")},
    )

    assert result.ok is False
    assert "invalid shell_exec request" in result.error
    assert permission_reads == []
    assert runtime.execute_calls == []


def test_schema_load_fails_closed_after_catalog_gate_changes(tmp_path: Path) -> None:
    runtime = _RuntimeProbe()
    provider = _provider(tmp_path, runtime=runtime)
    assert provider.load_schema("raw_shell:shell_exec").name == "shell_exec"

    runtime.armed = False

    with pytest.raises(KeyError):
        provider.load_schema("raw_shell:shell_exec")


def test_console_raw_shell_resolution_captures_the_exact_named_profile(
    tmp_path: Path,
) -> None:
    from types import SimpleNamespace

    from tldw_chatbook.Chat.console_chat_controller import ConsoleChatController

    class RecordingService:
        def __init__(self):
            self.calls = []

        def get_kill_switch(self):
            return False

        def gate_tool_test_for_profile(self, hub, profile_id):
            self.calls.append((hub.server_key, hub.name, profile_id))
            return EffectiveToolState(state="allow", origin="tool_override")

        def gate_tool_test(self, hub):
            self.calls.append((hub.server_key, hub.name, "default"))
            return EffectiveToolState(state="allow", origin="tool_override")

    class Runtime(_RuntimeProbe):
        def set_model_authority_revoker(self, callback):
            self.revoker = callback

    service = RecordingService()
    controller = object.__new__(ConsoleChatController)
    bind_app(controller, SimpleNamespace(
        unified_mcp_service=service,
        raw_cli_runtime=Runtime(),
    ))
    controller._agent_bridge = None
    context = SimpleNamespace(
        tool_configuration={"local_tools_enabled": True},
        tool_policy_profile_id="research",
    )

    provider, _review = controller._compose_raw_shell_provider(
        session_id="session-1", turn_context=context, project_root=tmp_path
    )
    state = provider._resolve_state(provider.hub_tool())

    assert state.state == "allow"
    assert service.calls == [(RAW_SHELL_SERVER_KEY, RAW_SHELL_TOOL_NAME, "research")]


@pytest.mark.parametrize(
    "first,final,disabled,expected",
    [
        ("deny", "ask", False, "denied"),
        ("ask", "deny", False, "denied"),
        ("error", "ask", False, None),
        ("ask", "error", False, None),
        ("deny", "deny", True, None),
    ],
)
def test_raw_actual_off_reads_supply_only_authoritative_denial(
    tmp_path, first, final, disabled, expected
):
    from tldw_chatbook.Agents.agent_models import ToolCall
    from tldw_chatbook.Agents.run_context import use_run_id, use_tool_call_id

    runtime = _RuntimeProbe()
    provider = _provider(tmp_path, runtime=runtime)
    args = {"command": "printf hello"}
    row = provider.pending_gate_for(ToolCall("shell_exec", args, "c1"))
    provider.apply_batch_decisions("run", {"c1": "approve_once"}, [row])
    states = iter([first, final])

    def resolve(_hub):
        state = next(states)
        if state == "error":
            raise RuntimeError("unavailable")
        return EffectiveToolState(state=state, origin="tool_override")

    provider._resolve_state = resolve
    runtime.permitted = not disabled
    with use_run_id("run"), use_tool_call_id("c1"):
        result = provider.invoke("raw_shell:shell_exec", args)
    assert result.ok is False
    assert result.approval_decision == expected
    assert runtime.execute_calls == []


@pytest.mark.parametrize("unanswered,expected", [(False, "denied"), (True, None)])
def test_raw_stamped_answer_survives_scope_and_is_consumed(
    tmp_path, unanswered, expected
):
    from tldw_chatbook.Agents.agent_models import ToolCall
    from tldw_chatbook.Agents.run_context import use_run_id, use_tool_call_id
    from tldw_chatbook.Chat.console_chat_controller import ApprovalDecisions

    provider = _provider(tmp_path)
    args = {"command": "printf hello"}
    row = provider.pending_gate_for(ToolCall("shell_exec", args, "c1"))
    decisions = ApprovalDecisions({"c1": "deny"})
    if unanswered:
        decisions.unresolved_keys = frozenset({"c1"})
    provider.apply_batch_decisions("run", decisions, [row])
    with provider.stamp_scope("run"):
        provider.apply_batch_decisions("run", {"c1": "approve_once"}, [row])
    with use_run_id("run"), use_tool_call_id("c1"):
        result = provider.invoke("raw_shell:shell_exec", args)
        next_result = provider.invoke("raw_shell:shell_exec", args)
    assert result.approval_decision == expected
    assert next_result.approval_decision is None


def test_raw_opaque_runtime_refusal_supplies_no_answer_fact(tmp_path):
    from tldw_chatbook.Agents.agent_models import ToolCall
    from tldw_chatbook.Agents.run_context import use_run_id, use_tool_call_id
    from tldw_chatbook.Tools.raw_cli_executor import RawCliResult

    runtime = _RuntimeProbe()
    provider = _provider(tmp_path, runtime=runtime)
    args = {"command": "printf hello"}
    row = provider.pending_gate_for(ToolCall("shell_exec", args, "c1"))
    provider.apply_batch_decisions("run", {"c1": "approve_once"}, [row])
    runtime.execute = lambda request, on_event: RawCliResult(
        invocation_id="c1",
        caller="model",
        resolved_shell="bash",
        initial_directory=tmp_path,
        elapsed_seconds=0,
        stdout_preview="",
        stderr_preview="admission refused",
        record_output="",
        exit_code=None,
        terminal_state="refused",
        truncated=False,
        cleanup_proven=True,
    )
    with use_run_id("run"), use_tool_call_id("c1"):
        result = provider.invoke("raw_shell:shell_exec", args)
    assert not result.ok and result.outcome == "blocked"
    assert result.approval_decision is None


def test_raw_off_without_pending_review_and_final_disabled_have_distinct_facts(
    tmp_path,
):
    from tldw_chatbook.Agents.agent_models import ToolCall
    from tldw_chatbook.Agents.run_context import use_run_id, use_tool_call_id

    provider = _provider(
        tmp_path, state=EffectiveToolState(state="deny", origin="tool_override")
    )
    args = {"command": "printf hello"}
    assert provider.pending_gate_for(ToolCall("shell_exec", args, "c1")) is None
    result = provider.invoke("raw_shell:shell_exec", args)
    assert not result.ok and result.approval_decision == "denied"
    provider = _provider(tmp_path)
    row = provider.pending_gate_for(ToolCall("shell_exec", args, "c1"))
    provider.apply_batch_decisions("run", {"c1": "approve_once"}, [row])
    enabled = iter([True, False])
    provider._local_tools_enabled = lambda: next(enabled)
    with use_run_id("run"), use_tool_call_id("c1"):
        result = provider.invoke("raw_shell:shell_exec", args)
    assert not result.ok and result.approval_decision is None


def test_raw_pending_captures_chat_owner_without_changing_schema(tmp_path):
    from tldw_chatbook.Agents.agent_models import ToolCall

    provider = _provider(tmp_path)
    schema = provider.load_schema("raw_shell:shell_exec")
    args = {"command": "echo hello"}
    row = provider.pending_gate_for(ToolCall("shell_exec", args, "owned-call"))
    assert row.presentation_authority.profile_id == "console-session"
    assert row.presentation_authority.grant_domain == "console_chat"
    assert row.presentation_authority.revocation_label == "Disarm or exit"
    assert row.requires_individual_review
    assert "Until Chatbook exits" in row.scope_notice
    assert row.options == ("approve_once", "approve_session", "deny")
    assert provider.load_schema("raw_shell:shell_exec") == schema
    assert args == {"command": "echo hello"}


class _WorkspaceGuardRuntime(_RuntimeProbe):
    granted = False

    def model_session_granted(self, session_id):
        return self.granted

    def set_model_authority_revoker(self, callback):
        self.revoker = callback

    def execute(self, request, on_event):
        from tldw_chatbook.Tools.raw_cli_executor import RawCliResult

        self.execute_calls.append((request, on_event))
        return RawCliResult(
            invocation_id=request.invocation_id,
            caller="model",
            resolved_shell=request.shell,
            initial_directory=request.initial_directory,
            elapsed_seconds=0,
            stdout_preview="",
            stderr_preview="",
            record_output="",
            exit_code=0,
            terminal_state="exited",
            truncated=False,
            cleanup_proven=True,
        )


def _delete_directory_args(path: str) -> dict[str, str]:
    if os.name == "nt":
        return {"command": f'rd /s /q "{path}"', "shell": "cmd"}
    return {"command": f'rm -r -- "{path}"', "shell": "bash"}


def test_workspace_wipe_never_reaches_runtime_even_with_session_grant(tmp_path):
    from tldw_chatbook.Agents.agent_models import ToolCall

    root = tmp_path / "project"
    (root / "build").mkdir(parents=True)
    (root / "source.py").touch()
    runtime = _WorkspaceGuardRuntime()
    provider = _provider(root, runtime=runtime, protected_roots=lambda: (root,))
    wipe = (
        {"command": "del /s /q *.*", "shell": "cmd"}
        if os.name == "nt"
        else {"command": "rm -r ./*", "shell": "bash"}
    )
    assert provider.pending_gate_for(ToolCall("shell_exec", wipe, "wipe")) is None

    runtime.granted = True
    result = provider.invoke("shell_exec", wipe)

    assert result.outcome == "blocked"
    assert "workspace-folder-wipe" in result.error
    assert str(root) not in result.error
    assert result.approval_decision is None
    assert runtime.execute_calls == []
    assert (root / "source.py").exists()

    from tldw_chatbook.Agents.run_context import use_run_id, use_tool_call_id

    sub_delete = _delete_directory_args("build")
    gated = provider.invoke("shell_exec", sub_delete)
    assert gated.outcome == "blocked"
    assert "requires command-visible user approval" in gated.error
    assert "workspace-folder-wipe" not in gated.error
    assert runtime.execute_calls == []

    row = provider.pending_gate_for(ToolCall("shell_exec", sub_delete, "sub-del"))
    assert row is not None
    provider.apply_batch_decisions("run", {"sub-del": "approve_once"}, [row])
    with use_run_id("run"), use_tool_call_id("sub-del"):
        allowed = provider.invoke("shell_exec", sub_delete)

    assert allowed.ok is True
    assert len(runtime.execute_calls) == 1
    assert runtime.execute_calls[0][0].protected_roots == (root,)


def test_workspace_guard_refreshes_roots_after_review(tmp_path):
    from tldw_chatbook.Agents.agent_models import ToolCall

    root = tmp_path / "new binding"
    root.mkdir()
    roots = []
    runtime = _WorkspaceGuardRuntime()
    provider = _provider(
        tmp_path, runtime=runtime, protected_roots=lambda: tuple(roots)
    )
    args = _delete_directory_args(root.name)
    assert provider.pending_gate_for(ToolCall("shell_exec", args, "delete")) is not None

    roots.append(root)
    runtime.granted = True
    result = provider.invoke("shell_exec", args)

    assert result.outcome == "blocked"
    assert "workspace-folder-delete" in result.error
    assert runtime.execute_calls == []


def test_workspace_guard_refuses_when_binding_lookup_fails(tmp_path):
    from tldw_chatbook.Agents.agent_models import ToolCall

    def unavailable():
        raise OSError(f"cannot open registry at {tmp_path}")

    runtime = _WorkspaceGuardRuntime()
    provider = _provider(tmp_path, runtime=runtime, protected_roots=unavailable)
    args = {"command": "echo harmless"}
    assert provider.pending_gate_for(ToolCall("shell_exec", args, "probe")) is None

    runtime.granted = True
    result = provider.invoke("shell_exec", args)

    assert result.outcome == "blocked"
    assert "workspace-protection-unavailable" in result.error
    assert str(tmp_path) not in result.error
    assert runtime.execute_calls == []


def test_workspace_guard_discards_one_use_approval_on_refusal(tmp_path):
    from tldw_chatbook.Agents.agent_models import ToolCall
    from tldw_chatbook.Agents.run_context import use_run_id, use_tool_call_id

    root = tmp_path / "new binding"
    root.mkdir()
    roots = []
    runtime = _WorkspaceGuardRuntime()
    provider = _provider(
        tmp_path, runtime=runtime, protected_roots=lambda: tuple(roots)
    )
    args = _delete_directory_args(root.name)
    row = provider.pending_gate_for(ToolCall("shell_exec", args, "delete"))
    assert row is not None
    provider.apply_batch_decisions("run", {"delete": "approve_once"}, [row])
    roots.append(root)

    with use_run_id("run"), use_tool_call_id("delete"):
        refused = provider.invoke("shell_exec", args)
        roots.clear()
        later = provider.invoke("shell_exec", args)

    assert refused.outcome == "blocked"
    assert "workspace-folder-delete" in refused.error
    assert "requires command-visible user approval" in later.error
    assert runtime.execute_calls == []


def test_workspace_guard_projects_late_executor_refusal(tmp_path):
    from tldw_chatbook.Tools.raw_cli_executor import RawCliHardlineViolation

    class RefusingRuntime(_WorkspaceGuardRuntime):
        granted = True

        def execute(self, request, on_event):
            raise RawCliHardlineViolation("workspace-folder-wipe")

    provider = _provider(tmp_path, runtime=RefusingRuntime())
    result = provider.invoke("shell_exec", {"command": "echo harmless"})

    assert result.outcome == "blocked"
    assert "workspace-folder-wipe" in result.error
    assert result.approval_decision is None


@pytest.mark.parametrize("record_evidence", [False, True])
def test_workspace_guard_retires_native_call_after_prelaunch_refusal(
    tmp_path, monkeypatch, record_evidence
):
    from contextvars import Context
    from types import SimpleNamespace

    from tldw_chatbook.Agents.run_context import use_run_id
    from tldw_chatbook.Agents.tool_catalog import ToolCatalogRegistry
    from tldw_chatbook.Chat.console_raw_cli import RawCliRuntime
    from tldw_chatbook.Tools import raw_cli_executor, workspace_shell_guard
    from tldw_chatbook.Utils import platform_files

    runtime = RawCliRuntime(read_permitted=lambda: True)
    assert runtime.arm().armed
    runtime.grant_model_session("workspace-chat")
    provider = RawShellToolProvider(
        runtime=runtime,
        console_session_id="workspace-chat",
        initial_directory=lambda: tmp_path,
        protected_roots=lambda: (tmp_path,),
    )
    registry = ToolCatalogRegistry()
    registry.register_provider(provider)
    # This path exercises native custody without launching a worker.
    monkeypatch.setattr(platform_files, "supports_native_process_groups", lambda: True)
    call = raw_cli_executor.capture_model_raw_cli(registry, "shell_exec")
    assert call is not None

    decisions = iter((None, "workspace-folder-wipe"))
    monkeypatch.setattr(
        workspace_shell_guard,
        "workspace_deletion_violation",
        lambda *a, **k: next(decisions),
    )

    def unexpected_worker_setup(_limit):
        pytest.fail("a refused command reached worker setup")

    def unexpected_stopping():
        pytest.fail("a prelaunch refusal entered the unproven cleanup wait")

    monkeypatch.setattr(raw_cli_executor, "_open_spool", unexpected_worker_setup)
    operation = SimpleNamespace(mark_stopping=unexpected_stopping)

    if record_evidence:
        from tldw_chatbook.Agents import workflow_task_scope
        from tldw_chatbook.Agents.workflow_run_service import _TaskEvidence

        authorization = SimpleNamespace(
            claim=SimpleNamespace(launch_run_id="guard-run"), _binding_state=((None,),)
        )
        evidence = _TaskEvidence(service=None, authorization=authorization, inputs=None)
        authorization._required_evidence = [evidence]
        monkeypatch.setattr(
            workflow_task_scope, "current_task_authorization", lambda: authorization
        )
        monkeypatch.setattr(workflow_task_scope, "check_task_provider", lambda *a: None)

        def begin_shell(_provider, request):
            observation = SimpleNamespace(
                request=request, output=raw_cli_executor.RequiredCliOutput()
            )
            evidence.pending[request.invocation_id] = observation
            return observation

        monkeypatch.setattr(evidence, "begin_shell", begin_shell)

    def invoke():
        with use_run_id("guard-run"), call.activate(operation):
            return provider.invoke("shell_exec", {"command": "echo harmless"})

    # Keep a failure in the custody context from leaking into later tests.
    result = Context().run(invoke)
    assert result.outcome == "blocked", result.error
    assert "workspace-folder-wipe" in result.error
    assert call.operation is None
    if record_evidence:
        assert evidence.pending == {}
        assert evidence.records == []


def _workspace_guard_controller(runtime, store, registry=None):
    from types import SimpleNamespace

    from tldw_chatbook.Chat.console_chat_controller import ConsoleChatController

    controller = object.__new__(ConsoleChatController)
    bind_app(controller, SimpleNamespace(
        unified_mcp_service=SimpleNamespace(
            get_kill_switch=lambda: False,
            gate_tool_test=lambda _: EffectiveToolState(
                state="ask", origin="global_default"
            ),
        ),
        raw_cli_runtime=runtime,
        workspace_registry_service=registry,
    ))
    controller.store = store
    controller._agent_bridge = None
    return controller


@pytest.mark.parametrize("has_captured_owner", [True, False])
def test_console_raw_shell_protects_all_bindings_of_owning_workspace(
    tmp_path, monkeypatch, has_captured_owner
):
    from concurrent.futures import ThreadPoolExecutor
    from types import SimpleNamespace

    from tldw_chatbook.Agents.agent_models import ToolCall
    from tldw_chatbook.DB.Workspace_DB import WorkspaceDB
    from tldw_chatbook.Workspaces.models import WorkspaceRuntimeBinding
    from tldw_chatbook.Workspaces.registry_service import LocalWorkspaceRegistryService

    owner = "owning-workspace"
    other = "visible-workspace"
    db = WorkspaceDB(tmp_path / "workspace.sqlite", client_id="raw-shell-guard")
    registry = LocalWorkspaceRegistryService(db)
    registry.create_workspace(workspace_id=owner, name="Owner")
    registry.create_workspace(workspace_id=other, name="Visible")
    selected = tmp_path / "selected"
    second = tmp_path / "second binding"
    selected.mkdir()
    second.mkdir()
    registry.add_folder_binding(owner, selected, allow_write=True)
    registry.add_folder_binding(owner, second)
    second.rmdir()
    registry.save_runtime_binding(
        WorkspaceRuntimeBinding(
            workspace_id=owner,
            binding_id="remote-folder",
            binding_kind="ssh-filesystem",
            label="Remote",
            locator="ssh://devbox/srv/project",
            status="ready",
            metadata={"access": "ro"},
            created_at="2026-11-11T00:00:00Z",
            updated_at="2026-11-11T00:00:00Z",
        )
    )
    lookup_ids = []
    list_bindings = registry.list_runtime_bindings

    def record_lookup(workspace_id):
        lookup_ids.append(workspace_id)
        return list_bindings(workspace_id)

    monkeypatch.setattr(registry, "list_runtime_bindings", record_lookup)
    runtime = _WorkspaceGuardRuntime()
    store = SimpleNamespace(
        active_workspace_id=other,
        session_workspace_id=lambda _: other if has_captured_owner else owner,
    )
    controller = _workspace_guard_controller(runtime, store, registry)
    context = SimpleNamespace(
        tool_configuration={"local_tools_enabled": True},
        tool_policy_profile_id="default",
        project_authority=SimpleNamespace(workspace_id=owner)
        if has_captured_owner
        else None,
    )
    provider, _ = controller._compose_raw_shell_provider(
        session_id="owning-chat", turn_context=context, project_root=selected
    )
    assert provider is not None
    args = _delete_directory_args(second.as_posix())

    def check_on_worker():
        assert getattr(db._thread_local, "conn", None) is None
        pending = provider.pending_gate_for(ToolCall("shell_exec", args, "delete"))
        assert getattr(db._thread_local, "conn", None) is None
        result = provider.invoke("shell_exec", args)
        assert getattr(db._thread_local, "conn", None) is None
        return pending, result

    try:
        with ThreadPoolExecutor(max_workers=1) as worker:
            pending, result = worker.submit(check_on_worker).result(timeout=15)
    finally:
        db.close()

    assert lookup_ids == [owner, owner]
    assert pending is None
    assert result.outcome == "blocked"
    assert "workspace-folder-delete" in result.error
    assert runtime.execute_calls == []


@pytest.mark.parametrize("default", [True, False])
def test_console_raw_shell_known_unbound_workspace_can_still_request_approval(
    tmp_path, default
):
    from types import SimpleNamespace

    from tldw_chatbook.Agents.agent_models import ToolCall
    from tldw_chatbook.Chat.console_chat_models import CONSOLE_GLOBAL_WORKSPACE_ID
    from tldw_chatbook.Workspaces.models import DEFAULT_WORKSPACE_ID

    workspace_id = DEFAULT_WORKSPACE_ID if default else CONSOLE_GLOBAL_WORKSPACE_ID
    runtime = _WorkspaceGuardRuntime()
    store = SimpleNamespace(session_workspace_id=lambda _: workspace_id)
    controller = _workspace_guard_controller(runtime, store)
    context = SimpleNamespace(
        tool_configuration={"local_tools_enabled": True},
        tool_policy_profile_id="default",
        project_authority=None,
    )
    provider, _ = controller._compose_raw_shell_provider(
        session_id="unbound-chat", turn_context=context, project_root=tmp_path
    )
    assert provider is not None

    row = provider.pending_gate_for(
        ToolCall("shell_exec", {"command": "echo hello"}, "call")
    )

    assert row is not None
    assert row.arguments["command"] == "echo hello"


def test_one_way_door_command_never_bypasses_approval_via_prefix_allowlist(
    tmp_path: Path,
) -> None:
    from tldw_chatbook.Agents.agent_models import ToolCall
    from tldw_chatbook.Agents.run_context import use_run_id, use_tool_call_id
    from tldw_chatbook.MCP.one_way_door import ONE_WAY_DOOR_REASON
    from tldw_chatbook.Tools.raw_shell_host_ergonomics import (
        RawShellHostConfig,
        command_matches_prefix_allowlist,
        normalize_prefix_allowlist,
    )

    # Choose an OWD command that IS matched by prefix_allowlist on its own so the
    # test specifically proves the OWD gate overrides prefix_allowlist.
    cmd = "curl -X DELETE https://api.example.com/v1/item"
    allowlist = normalize_prefix_allowlist(("curl",))
    assert command_matches_prefix_allowlist(cmd, allowlist, posix=True) is True

    provider = _provider(
        tmp_path,
        host_config=RawShellHostConfig(
            prefix_allowlist=("curl",),
            background_processes_enabled=True,
        ),
    )
    row = provider.pending_gate_for(
        ToolCall("shell_exec", {"command": cmd, "shell": "bash"}, "owd-1")
    )
    assert row is not None
    assert row.reason == ONE_WAY_DOOR_REASON
    with use_run_id("run-owd"), use_tool_call_id("owd-1"):
        res = provider.invoke("raw_shell:shell_exec", {"command": cmd, "shell": "bash"})
    assert res.outcome == "blocked"


def test_shell_start_enforces_one_way_door_even_when_session_granted(
    tmp_path: Path,
) -> None:
    from tldw_chatbook.Agents.agent_models import ToolCall
    from tldw_chatbook.Agents.run_context import use_run_id, use_tool_call_id
    from tldw_chatbook.MCP.one_way_door import (
        ONE_WAY_DOOR_REASON,
        classify_invocation_one_way_door,
    )
    from tldw_chatbook.Tools.raw_shell_host_ergonomics import RawShellHostConfig

    cmd = "git push --force origin main"
    assert (
        classify_invocation_one_way_door(RAW_SHELL_SERVER_KEY, "shell_start", {"command": cmd})
        is not None
    )

    class _SessionGrantedRuntime(_RuntimeProbe):
        def __init__(self, granted: bool) -> None:
            super().__init__(permitted=True, armed=True)
            self._granted = granted

        def model_session_granted(self, session_id):
            return self._granted

    class _FakeBgManager:
        def __init__(self) -> None:
            self.started: list[str] = []

        def start(self, argv, *, command: str, cwd, env):
            self.started.append(command)
            return "proc-1"

    # (a) With model_session_granted=True, direct OWD shell_start AND explicitly
    # denied OWD shell_start must BOTH be blocked and never spawn.
    bg_a = _FakeBgManager()
    provider_a = _provider(
        tmp_path,
        runtime=_SessionGrantedRuntime(granted=True),
        host_config=RawShellHostConfig(background_processes_enabled=True),
        background_manager=bg_a,
    )
    row_a = provider_a.pending_gate_for(ToolCall("shell_start", {"command": cmd}, "c-deny"))
    assert row_a is not None
    assert row_a.reason == ONE_WAY_DOOR_REASON
    assert "timeout_seconds" not in row_a.arguments
    with use_run_id("run-a"), use_tool_call_id("c-unstamped"):
        res_unstamped = provider_a.invoke("raw_shell:shell_start", {"command": cmd})
    assert res_unstamped.outcome == "blocked"
    provider_a.apply_batch_decisions("run-a", {"c-deny": "deny"}, [row_a])
    with use_run_id("run-a"), use_tool_call_id("c-deny"):
        res_denied = provider_a.invoke("raw_shell:shell_start", {"command": cmd})
    assert res_denied.outcome == "blocked"
    assert res_denied.approval_decision == "denied"
    assert bg_a.started == []

    # (b) With model_session_granted=False, approve_once on shell_start succeeds,
    # and cannot be cross-replayed onto shell_exec.
    bg_b = _FakeBgManager()
    provider_b = _provider(
        tmp_path,
        runtime=_SessionGrantedRuntime(granted=False),
        host_config=RawShellHostConfig(background_processes_enabled=True),
        background_manager=bg_b,
    )
    row_b = provider_b.pending_gate_for(ToolCall("shell_start", {"command": cmd}, "c-ok"))
    assert row_b is not None
    provider_b.apply_batch_decisions("run-b", {"c-ok": "approve_once"}, [row_b])
    # Cross-replay onto shell_exec must fail (stamp is bound to shell_start):
    with use_run_id("run-b"), use_tool_call_id("c-ok"):
        res_replay = provider_b.invoke("raw_shell:shell_exec", {"command": cmd})
    assert res_replay.outcome == "blocked"
    # Fresh approve_once for shell_start actually starts the process:
    provider_b.apply_batch_decisions("run-b", {"c-ok": "approve_once"}, [row_b])
    with use_run_id("run-b"), use_tool_call_id("c-ok"):
        res_ok = provider_b.invoke("raw_shell:shell_start", {"command": cmd})
    assert res_ok.ok is True, res_ok
    assert bg_b.started == [cmd]


def test_max_timeout_below_300_allows_default_shell_exec_and_shell_start(
    tmp_path: Path,
) -> None:
    from tldw_chatbook.Agents.agent_models import ToolCall
    from tldw_chatbook.Agents.raw_shell_tool_provider import raw_shell_schema
    from tldw_chatbook.Tools.raw_shell_host_ergonomics import RawShellHostConfig

    schema = raw_shell_schema("raw_shell:shell_exec", max_timeout_seconds=60.0)
    timeout_prop = schema.parameters["properties"]["timeout_seconds"]
    assert timeout_prop["maximum"] == 60.0
    assert timeout_prop["default"] == 60.0

    provider = _provider(
        tmp_path,
        host_config=RawShellHostConfig(
            max_timeout_seconds=60.0,
            background_processes_enabled=True,
        ),
    )
    row_exec = provider.pending_gate_for(
        ToolCall("shell_exec", {"command": "echo hi"}, "t1")
    )
    assert row_exec is not None
    assert row_exec.arguments["timeout_seconds"] == 60.0

    row_start = provider.pending_gate_for(
        ToolCall("shell_start", {"command": "echo hi"}, "t2")
    )
    assert row_start is not None
    assert "timeout_seconds" not in row_start.arguments

    # shell_start with forbidden extra field must not produce a bogus approval card:
    assert (
        provider.pending_gate_for(
            ToolCall("shell_start", {"command": "echo hi", "timeout_seconds": 10}, "t3")
        )
        is None
    )


def test_session_disable_raw_shell_hides_background_tools(tmp_path: Path) -> None:
    from tldw_chatbook.Agents.plain_chat_tool_surface import light_surface_allowed_tools
    from tldw_chatbook.Agents.tool_catalog import ToolCatalogRegistry
    from tldw_chatbook.Chat.console_tool_override_enforcement import (
        catalog_entry_is_disabled,
        narrow_catalog_names_by_disabled_tools,
    )
    from tldw_chatbook.Tools.raw_shell_host_ergonomics import RawShellHostConfig

    provider = _provider(
        tmp_path,
        host_config=RawShellHostConfig(background_processes_enabled=True),
    )
    registry = ToolCatalogRegistry()
    registry.register_provider(provider)
    all_names = tuple(row.name for row in provider.list_catalog())
    assert set(all_names) == {"shell_exec", "shell_start", "shell_poll", "shell_stop"}

    filtered, _, _, _, _ = narrow_catalog_names_by_disabled_tools(
        registry,
        all_names,
        (),
        (),
        ("raw_shell:shell_exec",),
    )
    assert filtered == ()
    for name in all_names:
        assert catalog_entry_is_disabled(
            f"raw_shell:{name}",
            name,
            "raw_shell",
            valid_disabled=frozenset({"raw_shell:shell_exec"}),
            disabled_mcp_ids=frozenset(),
            disabled_runtime=frozenset(),
        )

    light = light_surface_allowed_tools(
        all_names,
        builtin_names=(),
        local_names=(),
        user_source_names=all_names,
        disabled_tools=("raw_shell:shell_exec",),
    )
    assert light == ()
