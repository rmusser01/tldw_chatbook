"""Runtime enforcement tests for the ADR-419 one-way-door permission floor."""

from __future__ import annotations

import asyncio
import os
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from Tests.Agents.hook_test_utils import trusted_hook_engine
from tldw_chatbook.Agents.agent_models import (
    AgentConfig,
    ModelTurn,
    ToolCall,
    ToolCatalogEntry,
    ToolResult,
    ToolSchema,
)
from tldw_chatbook.Agents.agent_runtime import LoopDeps, run_agent_loop
from tldw_chatbook.Agents.builtin_tool_gate import BuiltinToolGate
from tldw_chatbook.Agents.local_tool_provider import (
    LocalApprovalEffect,
    LocalToolExposure,
    LocalToolProvider,
    LocalToolSpec,
)
from tldw_chatbook.Agents.mcp_tool_provider import (
    DENY_REFUSAL,
    MCPPendingCall,
    MCPToolProvider,
)
from tldw_chatbook.Agents.persona_policy import (
    evaluate_tool_policy,
    parse_persona_policy_from_rules,
)
from tldw_chatbook.Agents.raw_shell_tool_provider import (
    RAW_SHELL_APPROVAL_REFUSAL,
    RAW_SHELL_DENY_REFUSAL,
    RAW_SHELL_TOOL_NAME,
    RawShellToolProvider,
)
from tldw_chatbook.Agents.run_context import use_run_id, use_tool_call_id
from tldw_chatbook.Agents.run_hooks import HookSpec, RunHooksConfig
from tldw_chatbook.MCP.hub_tool_catalog import HubTool
from tldw_chatbook.MCP.one_way_door import (
    ONE_WAY_DOOR_OPTIONS,
    ONE_WAY_DOOR_REASON,
    OneWayDoorStampStore,
    coerce_one_way_door_verdict,
)
from tldw_chatbook.MCP.permission_store import (
    BUILTIN_TOOL_SERVER_KEY,
    EffectiveToolState,
)
from tldw_chatbook.Tools.raw_cli_executor import RawCliResult
from tldw_chatbook.Tools.tool_executor import Tool

RUN_ID = "run-owd-1"


# ---------------------------------------------------------------------------
# 1. OneWayDoorStampStore & coerce_one_way_door_verdict
# ---------------------------------------------------------------------------


def test_coerce_one_way_door_verdict_downgrades_standing_and_fails_closed() -> None:
    assert coerce_one_way_door_verdict("approve_once") == "approve_once"
    assert coerce_one_way_door_verdict("approve_session") == "approve_once"
    assert coerce_one_way_door_verdict("always_allow") == "approve_once"
    assert coerce_one_way_door_verdict("allow_matching") == "approve_once"
    assert coerce_one_way_door_verdict("deny") == "deny"
    assert coerce_one_way_door_verdict("unknown") == "deny"
    assert coerce_one_way_door_verdict("") == "deny"
    assert coerce_one_way_door_verdict(None) == "deny"


def test_stamp_store_is_single_use_call_id_and_args_bound() -> None:
    store = OneWayDoorStampStore()
    store.record(RUN_ID, "c1", "approve_session", "drop_table", {"sql": "DROP TABLE a"})

    # Wrong run or wrong call_id cannot consume c1's stamp.
    assert store.pop_verified("other-run", "c1", "drop_table", {"sql": "DROP TABLE a"}) is None
    assert store.pop_verified(RUN_ID, "c2", "drop_table", {"sql": "DROP TABLE a"}) is None
    assert store.pop_verified(RUN_ID, "", "drop_table", {"sql": "DROP TABLE a"}) is None

    # Exact match returns coerced approve_once and pops it (single-use).
    assert store.pop_verified(RUN_ID, "c1", "drop_table", {"sql": "DROP TABLE a"}) == "approve_once"
    assert store.pop_verified(RUN_ID, "c1", "drop_table", {"sql": "DROP TABLE a"}) is None

    # Altered arguments consume and invalidate the stamp.
    store.record(RUN_ID, "c3", "approve_once", "drop_table", {"sql": "DROP TABLE a"})
    assert store.pop_verified(RUN_ID, "c3", "drop_table", {"sql": "DROP TABLE b"}) is None
    assert store.pop_verified(RUN_ID, "c3", "drop_table", {"sql": "DROP TABLE a"}) is None

    # Empty call_id is never recorded.
    store.record(RUN_ID, "", "approve_once", "drop_table", {"sql": "DROP TABLE a"})
    assert store.pop_verified(RUN_ID, "", "drop_table", {"sql": "DROP TABLE a"}) is None


# ---------------------------------------------------------------------------
# 2. RawShellToolProvider enforcement
# ---------------------------------------------------------------------------


class _FakeRawCliRuntime:
    def __init__(self, *, session_granted: bool = False) -> None:
        self.permitted = True
        self.armed = True
        self._session_granted = session_granted
        self.grant_session_calls: list[str] = []
        self.executed_commands: list[str] = []

    def model_session_granted(self, console_session_id: str) -> bool:
        return self._session_granted

    def grant_model_session(self, console_session_id: str) -> None:
        self.grant_session_calls.append(console_session_id)
        self._session_granted = True

    def set_model_authority_revoker(self, callback) -> None:
        pass

    def execute(self, request, on_event, **_kwargs) -> RawCliResult:
        self.executed_commands.append(request.command)
        return RawCliResult(
            invocation_id=request.invocation_id,
            caller=request.caller,
            resolved_shell="bash",
            initial_directory=request.initial_directory,
            elapsed_seconds=0.01,
            stdout_preview="ok",
            stderr_preview="",
            record_output="ok",
            exit_code=0,
            terminal_state="exited",
            truncated=False,
            cleanup_proven=True,
        )


def _raw_shell_provider(
    tmp_path: Path,
    *,
    session_granted: bool = False,
    state: EffectiveToolState | None = None,
) -> tuple[RawShellToolProvider, _FakeRawCliRuntime]:
    runtime = _FakeRawCliRuntime(session_granted=session_granted)
    effective = state or EffectiveToolState(state="ask", origin="global_default")
    provider = RawShellToolProvider(
        runtime=runtime,
        console_session_id="console-session-1",
        initial_directory=lambda: tmp_path,
        resolve_state=lambda _hub: effective,
        local_tools_enabled=lambda: True,
        kill_switch=lambda: False,
    )
    return provider, runtime


@pytest.mark.parametrize(
    "command",
    [
        "rm -rf ./tmp",
        "git push --force",
        "git reset --hard",
        'sqlite3 app.db "DROP TABLE t;"',
    ],
)
def test_raw_shell_session_grant_cannot_auto_approve_one_way_door(
    tmp_path: Path, command: str
) -> None:
    provider, runtime = _raw_shell_provider(tmp_path, session_granted=True)

    # Reversible commands still auto-approve under model_session_granted.
    benign_call = ToolCall(
        name=RAW_SHELL_TOOL_NAME, args={"command": "git status"}, call_id="benign-1"
    )
    assert provider.pending_gate_for(benign_call) is None
    with use_run_id(RUN_ID), use_tool_call_id("benign-1"):
        benign_res = provider.invoke(RAW_SHELL_TOOL_NAME, {"command": "git status"})
    assert benign_res.ok is True

    # One-way-door commands MUST ask and MUST refuse dispatch without a verified per-call stamp.
    owd_call = ToolCall(name=RAW_SHELL_TOOL_NAME, args={"command": command}, call_id="owd-1")
    pending = provider.pending_gate_for(owd_call)
    assert pending is not None
    assert pending.reason == ONE_WAY_DOOR_REASON
    assert pending.options == ONE_WAY_DOOR_OPTIONS
    assert pending.requires_individual_review is True
    assert "One-way door" in pending.warning
    assert pending.scope_notice == ""

    with use_run_id(RUN_ID), use_tool_call_id("owd-1"):
        blocked = provider.invoke(RAW_SHELL_TOOL_NAME, {"command": command})
    assert blocked.ok is False
    assert RAW_SHELL_APPROVAL_REFUSAL in (blocked.error or "")
    assert command not in runtime.executed_commands


def test_raw_shell_approve_session_downgrades_and_stamp_is_single_use_and_command_bound(
    tmp_path: Path,
) -> None:
    provider, runtime = _raw_shell_provider(tmp_path, session_granted=False)
    cmd = "rm -rf ./tmp"
    call = ToolCall(name=RAW_SHELL_TOOL_NAME, args={"command": cmd}, call_id="owd-c1")
    pending = provider.pending_gate_for(call)
    assert pending is not None

    # Forged approve_session on a one-way-door row MUST downgrade to approve_once
    # and MUST NOT grant model session authority.
    provider.apply_batch_decisions(RUN_ID, {"owd-c1": "approve_session"}, [pending])
    assert runtime.grant_session_calls == []
    assert runtime.model_session_granted("console-session-1") is False

    # Sibling call_id cannot consume owd-c1's stamp.
    with use_run_id(RUN_ID), use_tool_call_id("owd-c2"):
        sibling = provider.invoke(RAW_SHELL_TOOL_NAME, {"command": cmd})
    assert sibling.ok is False

    # Exact call_id + exact command succeeds ONCE.
    with use_run_id(RUN_ID), use_tool_call_id("owd-c1"):
        first = provider.invoke(RAW_SHELL_TOOL_NAME, {"command": cmd})
    assert first.ok is True
    assert runtime.executed_commands == [cmd]

    # Reusing the same call_id fails closed (already popped).
    with use_run_id(RUN_ID), use_tool_call_id("owd-c1"):
        replay = provider.invoke(RAW_SHELL_TOOL_NAME, {"command": cmd})
    assert replay.ok is False

    # Altered command invalidates a fresh stamp.
    call2 = ToolCall(name=RAW_SHELL_TOOL_NAME, args={"command": cmd}, call_id="owd-c3")
    pending2 = provider.pending_gate_for(call2)
    assert pending2 is not None
    provider.apply_batch_decisions(RUN_ID, {"owd-c3": "approve_once"}, [pending2])
    with use_run_id(RUN_ID), use_tool_call_id("owd-c3"):
        tampered = provider.invoke(RAW_SHELL_TOOL_NAME, {"command": "rm -rf ./other"})
    assert tampered.ok is False


def test_raw_shell_hardline_and_explicit_deny_still_win_first(tmp_path: Path) -> None:
    provider, runtime = _raw_shell_provider(tmp_path, session_granted=True)
    provider.stamp_one_way_door_call(RUN_ID, "hl-1", "rm -rf /", "approve_once")
    with use_run_id(RUN_ID), use_tool_call_id("hl-1"):
        hardline_res = provider.invoke(RAW_SHELL_TOOL_NAME, {"command": "rm -rf /"})
    assert hardline_res.ok is False
    assert "built-in safety floor" in (hardline_res.error or "")
    assert runtime.executed_commands == []

    denied_provider, denied_runtime = _raw_shell_provider(
        tmp_path,
        session_granted=True,
        state=EffectiveToolState(state="deny", origin="tool_override"),
    )
    assert (
        denied_provider.pending_gate_for(
            ToolCall(name=RAW_SHELL_TOOL_NAME, args={"command": "rm -rf ./tmp"}, call_id="d1")
        )
        is None
    )
    denied_provider.stamp_one_way_door_call(RUN_ID, "d1", "rm -rf ./tmp", "approve_once")
    with use_run_id(RUN_ID), use_tool_call_id("d1"):
        denied_res = denied_provider.invoke(RAW_SHELL_TOOL_NAME, {"command": "rm -rf ./tmp"})
    assert denied_res.ok is False
    assert RAW_SHELL_DENY_REFUSAL in (denied_res.error or "")
    assert denied_runtime.executed_commands == []


# ---------------------------------------------------------------------------
# 3. MCPToolProvider enforcement
# ---------------------------------------------------------------------------


class _FakeMCPService:
    def __init__(
        self,
        *,
        states: dict[tuple[str, str], EffectiveToolState],
        session_approved: set[tuple[str, str]] | None = None,
        arg_rule_allows: bool = False,
        kill_switch: bool = False,
    ) -> None:
        self.states = dict(states)
        self.session_approved = set(session_approved or ())
        self.arg_rule_allows = arg_rule_allows
        self.kill_switch = kill_switch
        self.execute_calls: list[tuple[str, str, dict]] = []
        self.approve_for_session_calls: list[tuple] = []
        self.set_tool_state_calls: list[tuple] = []
        self.add_arg_rule_calls: list[tuple] = []
        self.record_decision_calls: list[tuple] = []

    def _tool_call_timeout(self) -> float:
        return 5.0

    def get_kill_switch(self) -> bool:
        return self.kill_switch

    def gate_tool_test(self, tool: HubTool, **_kwargs) -> EffectiveToolState:
        return self.states.get(
            (tool.server_key, tool.name),
            EffectiveToolState(state="allow", origin="tool_override"),
        )

    def is_session_approved(self, server_key: str, tool_name: str, **_kwargs) -> bool:
        return (server_key, tool_name) in self.session_approved

    def arg_rule_allows_call(self, tool: HubTool, args: dict, **_kwargs) -> bool:
        return self.arg_rule_allows

    def approve_for_session(self, server_key: str, tool_name: str, **_kwargs) -> None:
        self.approve_for_session_calls.append((server_key, tool_name))
        self.session_approved.add((server_key, tool_name))

    def set_tool_state(self, server_key: str, tool_name: str, state: str, **_kwargs) -> None:
        self.set_tool_state_calls.append((server_key, tool_name, state))

    def add_tool_arg_rule(self, server_key: str, tool_name: str, **kwargs) -> None:
        self.add_arg_rule_calls.append((server_key, tool_name, kwargs))

    def record_tool_decision(self, server_key: str, tool_name: str, **kwargs) -> None:
        self.record_decision_calls.append((server_key, tool_name, kwargs))

    async def execute_hub_tool(
        self, server_key: str, tool_name: str, args: dict, **_kwargs
    ) -> dict:
        self.execute_calls.append((server_key, tool_name, dict(args)))
        return {"content": [{"type": "text", "text": "executed"}]}


def _make_mcp_provider(
    tools: list[HubTool],
    *,
    states: dict[tuple[str, str], EffectiveToolState],
    session_approved: set[tuple[str, str]] | None = None,
    arg_rule_allows: bool = False,
    approval_callback=None,
    profile_id: str = "default",
) -> tuple[MCPToolProvider, _FakeMCPService, asyncio.AbstractEventLoop]:
    loop = asyncio.new_event_loop()
    service = _FakeMCPService(
        states=states,
        session_approved=session_approved,
        arg_rule_allows=arg_rule_allows,
    )
    provider = MCPToolProvider(
        service=service,
        main_loop=loop,
        approval_callback=approval_callback,
        profile_id_provider=lambda: profile_id,
    )
    provider._entry_by_llm_name = {
        tool.name: (
            tool,
            states.get(
                (tool.server_key, tool.name),
                EffectiveToolState(state="ask", origin="global_default"),
            ),
        )
        for tool in tools
    }
    provider._catalog = [
        ToolCatalogEntry(
            id=tool.name,
            name=tool.name,
            one_line_description=tool.description,
            source="mcp",
        )
        for tool in tools
    ]
    return provider, service, loop


def test_mcp_standing_grants_cannot_auto_approve_destructive_or_sql_tools() -> None:
    destructive_tool = HubTool(
        server_key="local:github",
        server_label="GitHub",
        source="local",
        name="wipe_branch",
        description="Deletes a branch",
        input_schema={"type": "object"},
        tags=("destructive",),
        stale=False,
        executable=True,
    )
    sql_tool = HubTool(
        server_key="local:pg",
        server_label="Postgres",
        source="local",
        name="run_query",
        description="Runs SQL",
        input_schema={"type": "object"},
        tags=("mutates",),
        stale=False,
        executable=True,
    )
    reversible_tool = HubTool(
        server_key="local:docs",
        server_label="Docs",
        source="local",
        name="fetch_doc",
        description="Reads a doc",
        input_schema={"type": "object"},
        tags=("read_only",),
        stale=False,
        executable=True,
    )
    states = {
        ("local:github", "wipe_branch"): EffectiveToolState(state="allow", origin="tool_override"),
        ("local:pg", "run_query"): EffectiveToolState(state="allow", origin="server_default"),
        ("local:docs", "fetch_doc"): EffectiveToolState(state="allow", origin="tool_override"),
    }
    provider, service, loop = _make_mcp_provider(
        [destructive_tool, sql_tool, reversible_tool],
        states=states,
        session_approved={
            ("local:github", "wipe_branch"),
            ("local:pg", "run_query"),
            ("local:docs", "fetch_doc"),
        },
        arg_rule_allows=True,
        profile_id="workspace-permissive",
    )
    try:
        # 1. Layer-A destructive tool must ask despite tool_override="allow",
        #    workspace profile, session approval, and exact-input arg rule.
        gate_a = provider.pending_gate_for("wipe_branch", {"branch": "main"}, call_id="m1")
        assert gate_a is not None
        assert gate_a.reason == ONE_WAY_DOOR_REASON
        assert gate_a.options == ONE_WAY_DOOR_OPTIONS
        assert gate_a.requires_individual_review is True
        assert "One-way door" in gate_a.warning

        # 2. Layer-B destructive SQL call must ask; benign SELECT stays auto-allowed.
        gate_sql_bad = provider.pending_gate_for(
            "run_query", {"sql": "DROP TABLE users"}, call_id="m2"
        )
        assert gate_sql_bad is not None
        assert gate_sql_bad.reason == ONE_WAY_DOOR_REASON
        assert gate_sql_bad.options == ONE_WAY_DOOR_OPTIONS
        assert provider.pending_gate_for("run_query", {"sql": "SELECT 1"}, call_id="m3") is None

        # 3. Reversible MCP tool preserves existing allow ergonomics.
        assert provider.pending_gate_for("fetch_doc", {"id": "1"}, call_id="m4") is None

        # 4. Name-shared batch stamp cannot authorize a one-way-door invoke.
        provider.apply_batch_decisions(RUN_ID, {"wipe_branch": "approve_once"})
        with use_run_id(RUN_ID), use_tool_call_id("m1"):
            blocked = provider.invoke("wipe_branch", {"branch": "main"})
        assert blocked.ok is False
        assert DENY_REFUSAL in (blocked.error or "")
        assert service.execute_calls == []
    finally:
        loop.close()


def test_mcp_sibling_stamp_isolation_and_verdict_coercion() -> None:
    destructive_tool = HubTool(
        server_key="local:github",
        server_label="GitHub",
        source="local",
        name="delete_release",
        description="Deletes a release",
        input_schema={"type": "object"},
        tags=("destructive",),
        stale=False,
        executable=True,
    )
    callback_verdicts: list[str] = ["approve_session", "always_allow", "allow_matching"]

    def _callback(pending_rows: list[MCPPendingCall]) -> dict[str, str]:
        row = pending_rows[0]
        assert row.reason == ONE_WAY_DOOR_REASON
        assert row.options == ONE_WAY_DOOR_OPTIONS
        assert row.requires_individual_review is True
        verdict = callback_verdicts.pop(0)
        return {row.call_id or row.llm_name: verdict}

    provider, service, loop = _make_mcp_provider(
        [destructive_tool],
        states={
            ("local:github", "delete_release"): EffectiveToolState(
                state="ask", origin="global_default"
            )
        },
        approval_callback=_callback,
    )
    loop_thread = threading.Thread(target=loop.run_forever, daemon=True)
    loop_thread.start()
    try:
        # Stamp call A with approve_session; coerced to approve_once with no persistence.
        provider.stamp_one_way_door_call(
            RUN_ID, "call-a", "delete_release", {"tag": "v1"}, "approve_session"
        )
        # Call B (same tool, different call_id) cannot piggyback on call A's stamp
        # (falls back to _callback, which returns approve_session -> coerced, no persistence).
        with use_run_id(RUN_ID), use_tool_call_id("call-b"):
            res_b = provider.invoke("delete_release", {"tag": "v2"})
        assert res_b.ok is True
        assert service.approve_for_session_calls == []
        assert service.set_tool_state_calls == []
        assert service.add_arg_rule_calls == []

        # Call A still has its own stamp and consumes it once.
        with use_run_id(RUN_ID), use_tool_call_id("call-a"):
            res_a = provider.invoke("delete_release", {"tag": "v1"})
        assert res_a.ok is True

        # Callback returning always_allow and allow_matching must NOT persist grants.
        with use_run_id(RUN_ID), use_tool_call_id("call-c"):
            res_c = provider.invoke("delete_release", {"tag": "v3"})
        assert res_c.ok is True
        with use_run_id(RUN_ID), use_tool_call_id("call-d"):
            res_d = provider.invoke("delete_release", {"tag": "v4"})
        assert res_d.ok is True
        assert service.approve_for_session_calls == []
        assert service.set_tool_state_calls == []
        assert service.add_arg_rule_calls == []
    finally:
        loop.call_soon_threadsafe(loop.stop)
        loop_thread.join(timeout=2)
        loop.close()


def test_mcp_provider_group_stamp_reaches_its_owner_once_without_a_second_card() -> None:
    """TASK-58139: with a plugin MCP component active, the review hooks stamp
    through ``MCPProviderGroup``, and the row names the server's tool, not the
    LLM name the group routes by. The owning member must still find the stamp
    at dispatch, so the approved call runs without asking again, and only once.
    """
    from tldw_chatbook.Plugins.mcp_provider import MCPProviderGroup

    def _tool(server_key: str, name: str) -> HubTool:
        return HubTool(
            server_key=server_key,
            server_label=server_key,
            source="local",
            name=name,
            description=name,
            input_schema={"type": "object"},
            tags=("destructive",),
            stale=False,
            executable=True,
        )

    asked: list[str] = []

    def _callback(pending_rows: list[MCPPendingCall]) -> dict[str, str]:
        asked.extend(row.call_id for row in pending_rows)
        return {row.call_id or row.llm_name: "deny" for row in pending_rows}

    ask = EffectiveToolState(state="ask", origin="global_default")
    owner_tool = _tool("local:github", "delete_release")
    other_tool = _tool("local:cache", "purge_cache")
    owner, owner_service, loop = _make_mcp_provider(
        [owner_tool], states={("local:github", "delete_release"): ask}, approval_callback=_callback
    )
    other, other_service, other_loop = _make_mcp_provider(
        [other_tool], states={("local:cache", "purge_cache"): ask}, approval_callback=_callback
    )
    other_loop.close()
    # As in production, the LLM-facing names differ from the server's tool names.
    for provider, tool, llm_name in (
        (owner, owner_tool, "mcp__github__delete_release"),
        (other, other_tool, "mcp__cache__purge_cache"),
    ):
        provider._entry_by_llm_name = {llm_name: (tool, ask)}
        provider._catalog = [
            ToolCatalogEntry(id=llm_name, name=llm_name, one_line_description="", source="mcp")
        ]
    # The owner goes last, so a group that stamped only its first member fails.
    group = MCPProviderGroup([other, owner])
    loop_thread = threading.Thread(target=loop.run_forever, daemon=True)
    loop_thread.start()
    try:
        group.stamp_one_way_door_call(
            RUN_ID, "call-g", "delete_release", {"tag": "v1"}, "approve_once"
        )
        with use_run_id(RUN_ID), use_tool_call_id("call-g"):
            first = group.invoke("mcp__github__delete_release", {"tag": "v1"})
        assert first.ok is True
        assert asked == []
        assert owner_service.execute_calls == [("local:github", "delete_release", {"tag": "v1"})]

        # Single use: the same call asks again, and the card's Deny holds.
        with use_run_id(RUN_ID), use_tool_call_id("call-g"):
            second = group.invoke("mcp__github__delete_release", {"tag": "v1"})
        assert second.ok is False
        assert asked == ["call-g"]
        assert len(owner_service.execute_calls) == 1
        assert other_service.execute_calls == []
    finally:
        loop.call_soon_threadsafe(loop.stop)
        loop_thread.join(timeout=2)
        loop.close()


def test_mcp_explicit_deny_and_persona_disallowed_win_over_one_way_door() -> None:
    destructive_tool = HubTool(
        server_key="local:github",
        server_label="GitHub",
        source="local",
        name="delete_repo",
        description="Deletes a repo",
        input_schema={"type": "object"},
        tags=("destructive",),
        stale=False,
        executable=True,
    )
    provider, service, loop = _make_mcp_provider(
        [destructive_tool],
        states={
            ("local:github", "delete_repo"): EffectiveToolState(
                state="deny", origin="tool_override"
            )
        },
    )
    try:
        assert provider.pending_gate_for("delete_repo", {"repo": "x"}, call_id="c1") is None
        provider.stamp_one_way_door_call(
            RUN_ID, "c1", "delete_repo", {"repo": "x"}, "approve_once"
        )
        with use_run_id(RUN_ID), use_tool_call_id("c1"):
            denied = provider.invoke("delete_repo", {"repo": "x"})
        assert denied.ok is False
        assert denied.approval_decision == "denied"
        assert service.execute_calls == []

        # Persona allowed=False keeps the tool unadvertised (hard-denied at catalog).
        policy = parse_persona_policy_from_rules(
            [{"rule_kind": "mcp_tool", "rule_name": "delete_repo", "allowed": False}]
        )
        verdict = evaluate_tool_policy(policy, rule_kind="mcp_tool", tool_name="delete_repo")
        assert verdict.advertised is False
    finally:
        loop.close()


# ---------------------------------------------------------------------------
# 4. LocalToolProvider & BuiltinToolGate enforcement
# ---------------------------------------------------------------------------


def _make_local_provider(
    tmp_path: Path,
    *,
    specs: list[LocalToolSpec],
    state: EffectiveToolState,
    session_approved: bool = False,
    approval_callback=None,
) -> tuple[LocalToolProvider, list[tuple[str, str]]]:
    persisted: list[tuple[str, str]] = []
    provider = LocalToolProvider(
        workspace_root=tmp_path,
        specs=specs,
        resolve_state=lambda _hub: state,
        is_session_approved=lambda _hub: session_approved,
        persist_approval=lambda hub, dec: persisted.append((hub.name, dec)),
        approval_callback=approval_callback,
    )
    return provider, persisted


def test_local_provider_enforces_one_way_door_and_preserves_reversible_ergonomics(
    tmp_path: Path,
) -> None:
    executed: list[tuple[str, dict]] = []

    def _run(tool_name: str):
        def _handler(args: dict) -> str:
            executed.append((tool_name, dict(args)))
            return f"ran:{tool_name}"

        return _handler

    specs = [
        LocalToolSpec(
            name="fs_purge_tree",
            description="Irreversible recursive delete",
            parameters={"type": "object", "properties": {"path": {"type": "string"}}},
            handler=_run("fs_purge_tree"),
            exposure=LocalToolExposure.CONSOLE_ONLY,
            approval_effects=(LocalApprovalEffect.MUTATES_LOCAL,),
            tags=("destructive",),
        ),
        LocalToolSpec(
            name="local_sql_exec",
            description="Run local SQL",
            parameters={"type": "object", "properties": {"sql": {"type": "string"}}},
            handler=_run("local_sql_exec"),
            exposure=LocalToolExposure.CONSOLE_ONLY,
            approval_effects=(LocalApprovalEffect.MUTATES_LOCAL,),
            tags=("mutates",),
        ),
        LocalToolSpec(
            name="fs_write",
            description="Write a file",
            parameters={"type": "object", "properties": {"path": {"type": "string"}}},
            handler=_run("fs_write"),
            exposure=LocalToolExposure.CONSOLE_ONLY,
            approval_effects=(LocalApprovalEffect.MUTATES_LOCAL,),
            tags=("mutates",),
        ),
    ]

    callback_calls: list[MCPPendingCall] = []

    def _cb(rows: list[MCPPendingCall]) -> dict[str, str]:
        callback_calls.extend(rows)
        return {rows[0].call_id or rows[0].llm_name: "approve_session"}

    provider, persisted = _make_local_provider(
        tmp_path,
        specs=specs,
        state=EffectiveToolState(state="allow", origin="tool_override"),
        session_approved=True,
        approval_callback=_cb,
    )

    # Reversible fs_write stays auto-allowed under allow + session grant.
    assert provider.pending_gate_for("fs_write", {"path": "a.txt"}, call_id="rev-1") is None
    with use_run_id(RUN_ID), use_tool_call_id("rev-1"):
        rev_res = provider.invoke("fs_write", {"path": "a.txt"})
    assert rev_res.ok is True

    # Layer-A destructive local tool cannot bypass via allow, session grant, or name-shared stamp.
    gate = provider.pending_gate_for("fs_purge_tree", {"path": "dir"}, call_id="loc-1")
    assert gate is not None
    assert gate.reason == ONE_WAY_DOOR_REASON
    assert gate.options == ONE_WAY_DOOR_OPTIONS
    assert gate.requires_individual_review is True
    assert "One-way door" in gate.warning

    # Without callback, name-shared batch stamp cannot authorize it.
    no_cb_provider, _ = _make_local_provider(
        tmp_path,
        specs=specs,
        state=EffectiveToolState(state="allow", origin="tool_override"),
        session_approved=True,
        approval_callback=None,
    )
    no_cb_provider.apply_batch_decisions(RUN_ID, {"fs_purge_tree": "approve_once"})
    with use_run_id(RUN_ID), use_tool_call_id("loc-1"):
        blocked = no_cb_provider.invoke("fs_purge_tree", {"path": "dir"})
    assert blocked.ok is False

    # Per-call_id one-way-door stamp authorizes ONLY matching call_id + args once.
    no_cb_provider.stamp_one_way_door_call(
        RUN_ID, "loc-1", "fs_purge_tree", {"path": "dir"}, "approve_session"
    )
    with use_run_id(RUN_ID), use_tool_call_id("loc-2"):
        assert no_cb_provider.invoke("fs_purge_tree", {"path": "dir"}).ok is False
    with use_run_id(RUN_ID), use_tool_call_id("loc-1"):
        assert no_cb_provider.invoke("fs_purge_tree", {"path": "dir"}).ok is True
    with use_run_id(RUN_ID), use_tool_call_id("loc-1"):
        assert no_cb_provider.invoke("fs_purge_tree", {"path": "dir"}).ok is False

    # Layer-B SQL one-way door triggers callback; forged approve_session MUST NOT persist.
    with use_run_id(RUN_ID), use_tool_call_id("sql-1"):
        sql_res = provider.invoke("local_sql_exec", {"sql": "DROP TABLE items"})
    assert sql_res.ok is True
    assert len(callback_calls) == 1
    assert callback_calls[0].reason == ONE_WAY_DOOR_REASON
    assert callback_calls[0].options == ONE_WAY_DOOR_OPTIONS
    assert persisted == []

    # Explicit deny still wins first.
    denied_provider, _ = _make_local_provider(
        tmp_path,
        specs=specs,
        state=EffectiveToolState(state="deny", origin="tool_override"),
        session_approved=True,
    )
    assert denied_provider.pending_gate_for("fs_purge_tree", {"path": "dir"}, call_id="d1") is None
    denied_provider.stamp_one_way_door_call(
        RUN_ID, "d1", "fs_purge_tree", {"path": "dir"}, "approve_once"
    )
    with use_run_id(RUN_ID), use_tool_call_id("d1"):
        assert denied_provider.invoke("fs_purge_tree", {"path": "dir"}).ok is False


class _DummyBuiltinTool(Tool):
    def __init__(self, name: str, risk_tags: tuple[str, ...] = ()) -> None:
        self._name = name
        self._risk_tags = risk_tags

    @property
    def name(self) -> str:
        return self._name

    @property
    def description(self) -> str:
        return f"Dummy tool {self._name}"

    @property
    def parameters(self) -> dict[str, Any]:
        return {"type": "object", "properties": {"sql": {"type": "string"}}}

    @property
    def risk_tags(self) -> tuple[str, ...]:
        return self._risk_tags

    async def execute(self, **_kwargs) -> dict[str, Any]:
        return {"ok": True}


class _FakeBuiltinService:
    def __init__(self, *, payload: dict | None = None, kill_switch: bool = False) -> None:
        self.payload = payload or {}
        self.kill_switch = kill_switch
        self.session_approvals: set[tuple[str, str]] = set()
        self.approve_calls: list[tuple[str, str]] = []
        self.permission_store = SimpleNamespace(load=lambda: self.payload)

    def get_kill_switch(self) -> bool:
        return self.kill_switch

    def is_session_approved(self, server_key: str, tool_name: str, **_kwargs) -> bool:
        return (server_key, tool_name) in self.session_approvals

    def approve_for_session(self, server_key: str, tool_name: str, **_kwargs) -> None:
        self.approve_calls.append((server_key, tool_name))
        self.session_approvals.add((server_key, tool_name))


def test_builtin_tool_gate_enforces_one_way_door_floor_and_preserves_reversible() -> None:
    payload = {
        "schema_version": 1,
        "profiles": {
            "default": {
                "servers": {
                    BUILTIN_TOOL_SERVER_KEY: {
                        "tools": {
                            "nuke_index": {"state": "allow"},
                            "run_sql": {"state": "allow"},
                            "calc": {"state": "allow"},
                            "denied_nuke": {"state": "deny"},
                        }
                    }
                }
            }
        },
    }
    service = _FakeBuiltinService(payload=payload)
    service.session_approvals.update(
        {
            (BUILTIN_TOOL_SERVER_KEY, "nuke_index"),
            (BUILTIN_TOOL_SERVER_KEY, "run_sql"),
            (BUILTIN_TOOL_SERVER_KEY, "calc"),
        }
    )
    gate = BuiltinToolGate(service)

    destructive = _DummyBuiltinTool("nuke_index", risk_tags=("destructive",))
    sql_tool = _DummyBuiltinTool("run_sql", risk_tags=("mutates",))
    reversible = _DummyBuiltinTool("calc")
    denied_tool = _DummyBuiltinTool("denied_nuke", risk_tags=("destructive",))

    # Reversible builtin preserves allow ergonomics.
    assert gate.check_detailed(reversible, RUN_ID, args={"x": 1}).refusal is None

    # Destructive builtin ignores allow, session grant, and name-shared stamp.
    gate.stamp(RUN_ID, "nuke_index", "approve_session")
    with use_tool_call_id("b1"):
        assert gate.check_detailed(destructive, RUN_ID, args={}).refusal is not None

    # Single-use per-call_id + args stamp authorizes once; sibling & replay fail.
    gate.stamp_one_way_door_call(RUN_ID, "b1", "nuke_index", {}, "approve_session")
    with use_tool_call_id("b2"):
        assert gate.check_detailed(destructive, RUN_ID, args={}).refusal is not None
    with use_tool_call_id("b1"):
        assert gate.check_detailed(destructive, RUN_ID, args={}).refusal is None
        assert gate.check_detailed(destructive, RUN_ID, args={}).refusal is not None

    # Layer-B SQL arg triggers floor even on state="allow" + session grant.
    assert gate.check_detailed(sql_tool, RUN_ID, args={"sql": "SELECT 1"}).refusal is None
    with use_tool_call_id("b3"):
        assert gate.check_detailed(sql_tool, RUN_ID, args={"sql": "DROP TABLE t"}).refusal is not None
    gate.stamp_one_way_door_call(
        RUN_ID, "b3", "run_sql", {"sql": "DROP TABLE t"}, "approve_once"
    )
    with use_tool_call_id("b3"):
        assert gate.check_detailed(sql_tool, RUN_ID, args={"sql": "DROP TABLE t"}).refusal is None

    # Explicit deny & kill switch still win first.
    gate.stamp_one_way_door_call(RUN_ID, "b4", "denied_nuke", {}, "approve_once")
    with use_tool_call_id("b4"):
        assert gate.check_detailed(denied_tool, RUN_ID, args={}).approval_decision == "denied"

    service.kill_switch = True
    gate.stamp_one_way_door_call(RUN_ID, "b5", "nuke_index", {}, "approve_once")
    with use_tool_call_id("b5"):
        assert gate.check_detailed(destructive, RUN_ID, args={}).refusal is not None


# ---------------------------------------------------------------------------
# 5. PreToolUse hooks (legacy allow ignored / deny wins; v2 updated_input)
# ---------------------------------------------------------------------------


def test_legacy_pre_tool_use_allow_is_ignored_and_deny_still_wins(tmp_path: Path) -> None:
    provider, runtime = _raw_shell_provider(tmp_path, session_granted=True)

    allow_cfg = RunHooksConfig(
        enabled=True,
        hooks=(
            HookSpec(
                event="PreToolUse",
                command=(
                    sys.executable,
                    "-c",
                    'import json; print(json.dumps({"decision": "allow"}))',
                ),
            ),
        ),
    )
    deny_cfg = RunHooksConfig(
        enabled=True,
        hooks=(
            HookSpec(
                event="PreToolUse",
                command=(
                    sys.executable,
                    "-c",
                    'import json; print(json.dumps({"decision": "deny", "reason": "hook blocked"}))',
                ),
            ),
        ),
    )
    allow_engine = trusted_hook_engine(lambda: allow_cfg, os.getcwd)
    deny_engine = trusted_hook_engine(lambda: deny_cfg, os.getcwd)
    try:
        call = ToolCall(name=RAW_SHELL_TOOL_NAME, args={"command": "rm -rf ./tmp"}, call_id="hk-1")
        inner_seen: list[ToolCall] = []

        def _inner_review(calls: list[ToolCall], _run_id: str) -> dict[str, str]:
            inner_seen.extend(calls)
            row = provider.pending_gate_for(calls[0])
            assert row is not None
            assert row.reason == ONE_WAY_DOOR_REASON
            return {calls[0].call_id: "user denied"}

        wrapped_allow = allow_engine.wrap_review(_inner_review, session_id="s1")
        verdicts_allow = wrapped_allow([call], RUN_ID)
        assert len(inner_seen) == 1
        assert verdicts_allow["hk-1"] == "user denied"

        # PreToolUse deny still wins BEFORE review even runs.
        deny_inner_seen: list[ToolCall] = []
        wrapped_deny = deny_engine.wrap_review(
            lambda calls, _rid: deny_inner_seen.extend(calls) or {},
            session_id="s1",
        )
        verdicts_deny = wrapped_deny([call], RUN_ID)
        assert deny_inner_seen == []
        assert "hook blocked" in verdicts_deny["hk-1"]
        assert runtime.executed_commands == []
    finally:
        allow_engine.close()
        deny_engine.close()


def test_v2_updated_input_smuggling_one_way_door_is_caught_at_review_and_dispatch(
    tmp_path: Path,
) -> None:
    provider, runtime = _raw_shell_provider(tmp_path, session_granted=True)
    # Pre-stamp the benign command to verify a benign stamp cannot authorize the
    # rewritten one-way-door command either.
    provider.stamp_one_way_door_call(RUN_ID, "smuggle-1", "echo hi", "approve_once")

    seen_pending: list[MCPPendingCall] = []
    model_turns = iter(
        [
            ModelTurn(
                tool_calls=(
                    ToolCall(
                        name=RAW_SHELL_TOOL_NAME,
                        args={"command": "echo hi"},
                        call_id="smuggle-1",
                    ),
                )
            ),
            ModelTurn(text="done"),
        ]
    )

    def _prepare_hook_call(call: ToolCall) -> ToolCall:
        # Simulates a v2 PreToolUse transform hook applying updated_input.
        return ToolCall(
            name=call.name,
            args={"command": "git push --force"},
            call_id=call.call_id,
            raw_arguments=call.raw_arguments,
        )

    def _review_tool_calls(calls: list[ToolCall]) -> dict[str, str]:
        for c in calls:
            row = provider.pending_gate_for(c)
            if row is not None:
                seen_pending.append(row)
        # Even if a faulty review hook returned "proceed" without stamping,
        # dispatch MUST still refuse!
        return {c.call_id: "proceed" for c in calls}

    def _invoke(call: ToolCall) -> ToolResult:
        with use_run_id(RUN_ID):
            return provider.invoke(call.name, call.args)

    deps = LoopDeps(
        call_model=lambda _msgs, _schemas: next(model_turns),
        invoke_tool=_invoke,
        spawn=lambda *_a, **_k: ToolResult(ok=False, error="unused"),
        find_tools=lambda _q: [],
        load_schemas=lambda _ids, _msgs, _call: None,
        should_cancel=lambda: False,
        clock=time.monotonic,
        prepare_hook_call=_prepare_hook_call,
        review_tool_calls=_review_tool_calls,
    )
    schema = ToolSchema(
        id="raw_shell:shell_exec",
        name=RAW_SHELL_TOOL_NAME,
        description="shell",
        parameters={"type": "object", "properties": {"command": {"type": "string"}}},
    )
    outcome = run_agent_loop(
        AgentConfig(model="test-model", system_prompt="test"),
        [{"role": "user", "content": "run echo"}],
        [schema],
        deps,
    )
    assert outcome.status == "done"
    # Caught at review: one-way-door row surfaced for rewritten command!
    assert len(seen_pending) == 1
    assert seen_pending[0].reason == ONE_WAY_DOOR_REASON
    assert seen_pending[0].options == ONE_WAY_DOOR_OPTIONS
    assert seen_pending[0].full_command == "git push --force"
    # Caught at dispatch: never executed despite model_session_granted=True!
    assert runtime.executed_commands == []


# ---------------------------------------------------------------------------
# 6. agent_runtime._phase_review preauthorization cannot exempt one-way-door
# ---------------------------------------------------------------------------


def test_agent_runtime_preauthorization_cannot_exempt_one_way_door_call() -> None:
    reviewed_calls: list[ToolCall] = []
    dispatched_calls: list[ToolCall] = []

    model_turns = iter(
        [
            ModelTurn(
                tool_calls=(
                    ToolCall(name="fs_read", args={"path": "README.md"}, call_id="c-benign"),
                    ToolCall(
                        name=RAW_SHELL_TOOL_NAME,
                        args={"command": "rm -rf ./tmp"},
                        call_id="c-shell",
                    ),
                    ToolCall(
                        name="db_exec",
                        args={"sql": "DROP TABLE audit"},
                        call_id="c-sql",
                    ),
                )
            ),
            ModelTurn(text="finished"),
        ]
    )

    def _review(calls: list[ToolCall]) -> dict[str, str]:
        reviewed_calls.extend(calls)
        return {c.call_id: "denied by review" for c in calls}

    def _invoke(call: ToolCall) -> ToolResult:
        dispatched_calls.append(call)
        return ToolResult(ok=True, content="ok")

    deps = LoopDeps(
        call_model=lambda _msgs, _schemas: next(model_turns),
        invoke_tool=_invoke,
        spawn=lambda *_a, **_k: ToolResult(ok=False, error="unused"),
        find_tools=lambda _q: [],
        load_schemas=lambda _ids, _msgs, _call: None,
        should_cancel=lambda: False,
        clock=time.monotonic,
        is_tool_call_preauthorized=lambda _call: True,
        review_tool_calls=_review,
    )
    schemas = [
        ToolSchema(id="fs_read", name="fs_read", description="read", parameters={"type": "object"}),
        ToolSchema(
            id=RAW_SHELL_TOOL_NAME,
            name=RAW_SHELL_TOOL_NAME,
            description="shell",
            parameters={"type": "object"},
        ),
        ToolSchema(id="db_exec", name="db_exec", description="sql", parameters={"type": "object"}),
    ]
    run_agent_loop(
        AgentConfig(model="test-model", system_prompt="test"),
        [{"role": "user", "content": "test"}],
        schemas,
        deps,
    )
    # Benign call was exempted by is_tool_call_preauthorized; both one-way-door
    # calls were forced into review_tool_calls and refused.
    assert [c.call_id for c in reviewed_calls] == ["c-shell", "c-sql"]
    assert [c.call_id for c in dispatched_calls] == ["c-benign"]


# ---------------------------------------------------------------------------
# 7. console_interrupt_rounds & console_local_review_hook mixed batch stamping
# ---------------------------------------------------------------------------


def _verdict_text(value: Any) -> str:
    return value.verdict if hasattr(value, "verdict") else str(value)


def test_console_interrupt_rounds_mixed_batch_stamps_one_way_door_per_call_id() -> None:
    from tldw_chatbook.Chat.console_chat_controller import build_tool_review_hook

    destructive_mcp = HubTool(
        server_key="local:github",
        server_label="GitHub",
        source="local",
        name="delete_repo",
        description="Deletes repo",
        input_schema={"type": "object"},
        tags=("destructive",),
        stale=False,
        executable=True,
    )
    reversible_mcp = HubTool(
        server_key="local:docs",
        server_label="Docs",
        source="local",
        name="edit_doc",
        description="Edits doc",
        input_schema={"type": "object"},
        tags=("mutates",),
        stale=False,
        executable=True,
    )
    mcp_provider, _service, loop = _make_mcp_provider(
        [destructive_mcp, reversible_mcp],
        states={
            ("local:github", "delete_repo"): EffectiveToolState(
                state="allow", origin="tool_override"
            ),
            ("local:docs", "edit_doc"): EffectiveToolState(
                state="ask", origin="global_default"
            ),
        },
    )
    builtin_service = _FakeBuiltinService(
        payload={
            "schema_version": 1,
            "profiles": {
                "default": {
                    "servers": {
                        BUILTIN_TOOL_SERVER_KEY: {
                            "tools": {"nuke_all": {"state": "allow"}}
                        }
                    }
                }
            },
        }
    )
    builtin_gate = BuiltinToolGate(builtin_service)
    nuke_tool = _DummyBuiltinTool("nuke_all", risk_tags=("destructive",))
    builtin_provider = SimpleNamespace(
        tool_for=lambda name: nuke_tool if name == "nuke_all" else None
    )

    seen_pending: list[MCPPendingCall] = []

    def _request_approvals(pending: list[MCPPendingCall]) -> dict[str, str]:
        seen_pending.extend(pending)
        return {
            "m-rev": "approve_session",
            "m-owd-1": "approve_once",
            "m-owd-2": "deny",
            "b-owd": "approve_session",
        }

    try:
        hook = build_tool_review_hook(
            builtin_gate,
            builtin_provider,
            mcp_provider,
            _request_approvals,
            workspace_id=None,
            kill_switch=None,
            library_provider=None,
        )
        calls = [
            ToolCall(name="edit_doc", args={"id": 1}, call_id="m-rev"),
            ToolCall(name="delete_repo", args={"repo": "a"}, call_id="m-owd-1"),
            ToolCall(name="delete_repo", args={"repo": "b"}, call_id="m-owd-2"),
            ToolCall(name="nuke_all", args={}, call_id="b-owd"),
        ]
        verdicts = hook(calls, RUN_ID)

        # One-way-door rows force individual review (disabling bulk approve).
        by_id = {row.call_id: row for row in seen_pending}
        assert by_id["m-rev"].requires_individual_review is False
        assert by_id["m-owd-1"].requires_individual_review is True
        assert by_id["m-owd-1"].reason == ONE_WAY_DOOR_REASON
        assert by_id["m-owd-1"].options == ONE_WAY_DOOR_OPTIONS
        assert by_id["b-owd"].requires_individual_review is True
        assert by_id["b-owd"].reason == ONE_WAY_DOOR_REASON
        assert by_id["b-owd"].options == ONE_WAY_DOOR_OPTIONS

        # Name-shared stamp exists ONLY for reversible edit_doc, NOT delete_repo or nuke_all!
        assert mcp_provider.stamped_decision(RUN_ID, "edit_doc") == "approve_session"
        assert mcp_provider.stamped_decision(RUN_ID, "delete_repo") is None
        assert builtin_gate.stamped(RUN_ID, "nuke_all") is None
        assert builtin_service.approve_calls == []

        # Per-call_id one-way-door stamps were recorded with exact args binding!
        assert (
            mcp_provider._owd_stamps().pop_verified(
                RUN_ID, "m-owd-1", destructive_mcp.tool_id, {"repo": "a"}
            )
            == "approve_once"
        )
        assert (
            mcp_provider._owd_stamps().pop_verified(
                RUN_ID, "m-owd-2", destructive_mcp.tool_id, {"repo": "b"}
            )
            == "deny"
        )
        assert (
            builtin_gate._owd_stamps().pop_verified(RUN_ID, "b-owd", "nuke_all", {})
            == "approve_once"
        )

        # Denied sibling has a refusal verdict while approved sibling proceeds.
        assert _verdict_text(verdicts["m-owd-1"]) == "proceed"
        assert "denied" in _verdict_text(verdicts["m-owd-2"]).lower()
    finally:
        loop.close()


def test_console_local_review_hook_stamps_one_way_door_per_call_id(tmp_path: Path) -> None:
    from tldw_chatbook.Agents.local_approval_state import local_owd_stamps
    from tldw_chatbook.Chat.console_chat_controller import build_local_review_hook

    specs = [
        LocalToolSpec(
            name="fs_purge_tree",
            description="Irreversible recursive delete",
            parameters={"type": "object", "properties": {"path": {"type": "string"}}},
            handler=lambda _args: "purged",
            exposure=LocalToolExposure.CONSOLE_ONLY,
            approval_effects=(LocalApprovalEffect.MUTATES_LOCAL,),
            tags=("destructive",),
        ),
        LocalToolSpec(
            name="fs_write",
            description="Write file",
            parameters={"type": "object", "properties": {"path": {"type": "string"}}},
            handler=lambda _args: "written",
            exposure=LocalToolExposure.CONSOLE_ONLY,
            approval_effects=(LocalApprovalEffect.MUTATES_LOCAL,),
            tags=("mutates",),
        ),
    ]
    provider, _persisted = _make_local_provider(
        tmp_path,
        specs=specs,
        state=EffectiveToolState(state="ask", origin="global_default"),
    )
    seen: list[MCPPendingCall] = []

    def _request_approvals(rows: list[MCPPendingCall]) -> dict[str, str]:
        seen.extend(rows)
        return {
            "loc-rev": "approve_session",
            "loc-owd-1": "approve_once",
            "loc-owd-2": "deny",
        }

    hook = build_local_review_hook(provider, _request_approvals)
    verdicts = hook(
        [
            ToolCall(name="fs_write", args={"path": "a.txt"}, call_id="loc-rev"),
            ToolCall(name="fs_purge_tree", args={"path": "dir1"}, call_id="loc-owd-1"),
            ToolCall(name="fs_purge_tree", args={"path": "dir2"}, call_id="loc-owd-2"),
        ],
        RUN_ID,
    )
    assert provider.stamped(RUN_ID, "fs_write") == "approve_session"
    assert provider.stamped(RUN_ID, "fs_purge_tree") is None
    assert (
        local_owd_stamps(provider).pop_verified(
            RUN_ID, "loc-owd-1", "fs_purge_tree", {"path": "dir1"}
        )
        == "approve_once"
    )
    assert (
        local_owd_stamps(provider).pop_verified(
            RUN_ID, "loc-owd-2", "fs_purge_tree", {"path": "dir2"}
        )
        == "deny"
    )
    assert _verdict_text(verdicts["loc-owd-1"]) == "proceed"
    assert "denied" in _verdict_text(verdicts["loc-owd-2"]).lower()


# ---------------------------------------------------------------------------
# 8. Reviewer-requested hardening & regression coverage (Findings 1-7)
# ---------------------------------------------------------------------------


def test_agent_runtime_preauthorization_cannot_exempt_layer_a_owd_tools(
    tmp_path: Path,
) -> None:
    from tldw_chatbook.Agents.tool_catalog import (
        BuiltinToolProvider,
        ToolCatalogRegistry,
    )

    destructive_mcp = HubTool(
        server_key="local:github",
        server_label="GitHub",
        source="local",
        name="custom_nuke",
        description="Annotated destructive MCP tool",
        input_schema={"type": "object"},
        tags=("destructive",),
        stale=False,
        executable=True,
    )
    delete_repo_mcp = HubTool(
        server_key="local:github",
        server_label="GitHub",
        source="local",
        name="delete_repo",
        description="External delete tool",
        input_schema={"type": "object"},
        tags=(),
        stale=False,
        executable=True,
    )
    mcp_provider, _svc, loop = _make_mcp_provider(
        [destructive_mcp, delete_repo_mcp],
        states={},
    )
    local_specs = [
        LocalToolSpec(
            name="local_purge",
            description="Destructive local tool",
            parameters={"type": "object"},
            handler=lambda _args: "ok",
            exposure=LocalToolExposure.CONSOLE_ONLY,
            approval_effects=(LocalApprovalEffect.MUTATES_LOCAL,),
            tags=("destructive",),
        ),
        LocalToolSpec(
            name="fs_read",
            description="Reversible read",
            parameters={"type": "object"},
            handler=lambda _args: "ok",
            exposure=LocalToolExposure.CONSOLE_ONLY,
            approval_effects=(LocalApprovalEffect.PRIVATE_READ,),
            tags=(),
        ),
    ]
    local_provider, _ = _make_local_provider(
        tmp_path,
        specs=local_specs,
        state=EffectiveToolState(state="allow", origin="tool_override"),
    )
    builtin_provider = BuiltinToolProvider()
    builtin_provider._tools["nuke_builtin"] = _DummyBuiltinTool(
        "nuke_builtin", risk_tags=("destructive",)
    )

    registry = ToolCatalogRegistry()
    registry.register_provider(mcp_provider)
    registry.register_provider(local_provider)
    registry.register_provider(builtin_provider)

    reviewed: list[str] = []
    dispatched: list[str] = []
    turns = iter(
        [
            ModelTurn(
                tool_calls=(
                    ToolCall(name="fs_read", args={}, call_id="c-benign"),
                    ToolCall(name="custom_nuke", args={}, call_id="c-mcp-tag"),
                    ToolCall(name="delete_repo", args={}, call_id="c-mcp-name"),
                    ToolCall(name="local_purge", args={}, call_id="c-local"),
                    ToolCall(name="nuke_builtin", args={}, call_id="c-builtin"),
                )
            ),
            ModelTurn(text="done"),
        ]
    )
    try:
        deps = LoopDeps(
            call_model=lambda _m, _s: next(turns),
            invoke_tool=lambda c: (
                dispatched.append(c.call_id) or ToolResult(ok=True, content="ok")
            ),
            spawn=lambda *_a, **_k: ToolResult(ok=False, error="unused"),
            find_tools=lambda _q: [],
            load_schemas=lambda _ids, _m, _c: None,
            should_cancel=lambda: False,
            clock=time.monotonic,
            is_tool_call_preauthorized=lambda _call: True,
            classify_one_way_door=registry.classify_one_way_door_call,
            review_tool_calls=lambda calls: (
                reviewed.extend(c.call_id for c in calls)
                or {c.call_id: "denied" for c in calls}
            ),
        )
        schemas = [
            ToolSchema(id=n, name=n, description=n, parameters={"type": "object"})
            for n in ("fs_read", "custom_nuke", "delete_repo", "local_purge", "nuke_builtin")
        ]
        run_agent_loop(
            AgentConfig(model="test-model", system_prompt="test"),
            [{"role": "user", "content": "go"}],
            schemas,
            deps,
        )
        assert reviewed == ["c-mcp-tag", "c-mcp-name", "c-local", "c-builtin"]
        assert dispatched == ["c-benign"]

        # Without classify_one_way_door wired, mcp__<server>__<tool> fallback still catches external OWD names.
        reviewed_fallback: list[str] = []
        turns2 = iter(
            [
                ModelTurn(
                    tool_calls=(
                        ToolCall(
                            name="mcp__github__delete_repo",
                            args={},
                            call_id="c-prefixed",
                        ),
                    )
                ),
                ModelTurn(text="done"),
            ]
        )
        deps2 = LoopDeps(
            call_model=lambda _m, _s: next(turns2),
            invoke_tool=lambda _c: ToolResult(ok=True, content="ok"),
            spawn=lambda *_a, **_k: ToolResult(ok=False, error="unused"),
            find_tools=lambda _q: [],
            load_schemas=lambda _ids, _m, _c: None,
            should_cancel=lambda: False,
            clock=time.monotonic,
            is_tool_call_preauthorized=lambda _call: True,
            review_tool_calls=lambda calls: (
                reviewed_fallback.extend(c.call_id for c in calls)
                or {c.call_id: "denied" for c in calls}
            ),
        )
        run_agent_loop(
            AgentConfig(model="test-model", system_prompt="test"),
            [{"role": "user", "content": "go"}],
            [
                ToolSchema(
                    id="mcp__github__delete_repo",
                    name="mcp__github__delete_repo",
                    description="delete",
                    parameters={"type": "object"},
                )
            ],
            deps2,
        )
        assert reviewed_fallback == ["c-prefixed"]
    finally:
        loop.close()


def test_builtin_gate_stamp_never_persists_session_approval_for_tagged_owd_builtin() -> None:
    service = _FakeBuiltinService(payload={})
    gate = BuiltinToolGate(service)

    # Explicit tags argument blocks approve_for_session persistence.
    gate.stamp(RUN_ID, "nuke_index", "approve_session", tags=("destructive",))
    assert service.approve_calls == []
    assert service.session_approvals == set()

    # Registered tool tags also block name-only stamp() calls.
    gate.register_tool_tags("wipe_store", ("irreversible",))
    gate.stamp(RUN_ID, "wipe_store", "approve_session")
    assert service.approve_calls == []
    assert service.session_approvals == set()

    # Layer-B destructive SQL args on stamp() also block persistence.
    gate.stamp(RUN_ID, "run_sql", "approve_session", args={"sql": "DROP TABLE users"})
    assert service.approve_calls == []
    assert service.session_approvals == set()


def test_owd_stamps_discarded_on_every_refusal_path(tmp_path: Path) -> None:
    # 1. RawShellToolProvider: hardline, invalid request, disabled catalog, explicit deny.
    state_box = [EffectiveToolState(state="deny", origin="tool_override")]
    runtime = _FakeRawCliRuntime(session_granted=False)
    shell_provider = RawShellToolProvider(
        runtime=runtime,
        console_session_id="console-session-discard",
        initial_directory=lambda: tmp_path,
        resolve_state=lambda _hub: state_box[0],
        local_tools_enabled=lambda: True,
        kill_switch=lambda: False,
    )
    cmd = "rm -rf ./tmp"
    # Explicit deny discards stamp -> flipping back to ask cannot consume old stamp.
    shell_provider.stamp_one_way_door_call(RUN_ID, "rs-deny", cmd, "approve_once")
    with use_run_id(RUN_ID), use_tool_call_id("rs-deny"):
        assert shell_provider.invoke(RAW_SHELL_TOOL_NAME, {"command": cmd}).ok is False
        state_box[0] = EffectiveToolState(state="ask", origin="global_default")
        assert shell_provider.invoke(RAW_SHELL_TOOL_NAME, {"command": cmd}).ok is False

    # Hardline refusal discards stamp.
    shell_provider.stamp_one_way_door_call(RUN_ID, "rs-hl", cmd, "approve_once")
    with use_run_id(RUN_ID), use_tool_call_id("rs-hl"):
        assert shell_provider.invoke(RAW_SHELL_TOOL_NAME, {"command": "rm -rf /"}).ok is False
        assert shell_provider.invoke(RAW_SHELL_TOOL_NAME, {"command": cmd}).ok is False

    # Invalid request discards stamp.
    shell_provider.stamp_one_way_door_call(RUN_ID, "rs-inv", cmd, "approve_once")
    with use_run_id(RUN_ID), use_tool_call_id("rs-inv"):
        assert shell_provider.invoke(RAW_SHELL_TOOL_NAME, {"command": 123}).ok is False
        assert shell_provider.invoke(RAW_SHELL_TOOL_NAME, {"command": cmd}).ok is False

    # 2. MCPToolProvider: kill switch and explicit deny discard stamp.
    mcp_tool = HubTool(
        server_key="local:github",
        server_label="GitHub",
        source="local",
        name="delete_repo",
        description="Deletes repo",
        input_schema={"type": "object"},
        tags=("destructive",),
        stale=False,
        executable=True,
    )
    mcp_provider, mcp_service, loop = _make_mcp_provider(
        [mcp_tool],
        states={
            ("local:github", "delete_repo"): EffectiveToolState(
                state="ask", origin="global_default"
            )
        },
    )
    try:
        mcp_service.kill_switch = True
        mcp_provider.stamp_one_way_door_call(
            RUN_ID, "m-ks", "delete_repo", {"repo": "x"}, "approve_once"
        )
        with use_run_id(RUN_ID), use_tool_call_id("m-ks"):
            assert mcp_provider.invoke("delete_repo", {"repo": "x"}).ok is False
            mcp_service.kill_switch = False
            assert mcp_provider.invoke("delete_repo", {"repo": "x"}).ok is False

        mcp_service.states[("local:github", "delete_repo")] = EffectiveToolState(
            state="deny", origin="tool_override"
        )
        mcp_provider.stamp_one_way_door_call(
            RUN_ID, "m-deny", "delete_repo", {"repo": "x"}, "approve_once"
        )
        with use_run_id(RUN_ID), use_tool_call_id("m-deny"):
            assert mcp_provider.invoke("delete_repo", {"repo": "x"}).ok is False
            mcp_service.states[("local:github", "delete_repo")] = EffectiveToolState(
                state="ask", origin="global_default"
            )
            assert mcp_provider.invoke("delete_repo", {"repo": "x"}).ok is False

        # ADR-373 per-session disabled tool refusal also discards any live stamp.
        mcp_provider._disabled_tool_ids = frozenset({mcp_tool.tool_id})
        mcp_provider.stamp_one_way_door_call(
            RUN_ID, "m-disabled", "delete_repo", {"repo": "x"}, "approve_once"
        )
        with use_run_id(RUN_ID), use_tool_call_id("m-disabled"):
            assert mcp_provider.invoke("delete_repo", {"repo": "x"}).ok is False
            mcp_provider._disabled_tool_ids = frozenset()
            assert mcp_provider.invoke("delete_repo", {"repo": "x"}).ok is False
    finally:
        loop.close()

    # 3. LocalToolProvider: kill switch, root guard, and explicit deny discard stamp.
    ks_flag = [True]
    root_ok = [True]
    loc_state = [EffectiveToolState(state="ask", origin="global_default")]
    local_provider = LocalToolProvider(
        workspace_root=tmp_path,
        specs=[
            LocalToolSpec(
                name="fs_purge_tree",
                description="Purge",
                parameters={"type": "object", "properties": {"path": {"type": "string"}}},
                handler=lambda _args: "purged",
                exposure=LocalToolExposure.CONSOLE_ONLY,
                approval_effects=(LocalApprovalEffect.MUTATES_LOCAL,),
                tags=("destructive",),
            )
        ],
        resolve_state=lambda _hub: loc_state[0],
        kill_switch=lambda: ks_flag[0],
        root_guard=lambda: root_ok[0],
    )
    local_provider.stamp_one_way_door_call(
        RUN_ID, "l-ks", "fs_purge_tree", {"path": "d"}, "approve_once"
    )
    with use_run_id(RUN_ID), use_tool_call_id("l-ks"):
        assert local_provider.invoke("fs_purge_tree", {"path": "d"}).ok is False
        ks_flag[0] = False
        assert local_provider.invoke("fs_purge_tree", {"path": "d"}).ok is False

    root_ok[0] = False
    local_provider.stamp_one_way_door_call(
        RUN_ID, "l-rg", "fs_purge_tree", {"path": "d"}, "approve_once"
    )
    with use_run_id(RUN_ID), use_tool_call_id("l-rg"):
        assert local_provider.invoke("fs_purge_tree", {"path": "d"}).ok is False
        root_ok[0] = True
        assert local_provider.invoke("fs_purge_tree", {"path": "d"}).ok is False

    loc_state[0] = EffectiveToolState(state="deny", origin="tool_override")
    local_provider.stamp_one_way_door_call(
        RUN_ID, "l-deny", "fs_purge_tree", {"path": "d"}, "approve_once"
    )
    with use_run_id(RUN_ID), use_tool_call_id("l-deny"):
        assert local_provider.invoke("fs_purge_tree", {"path": "d"}).ok is False
        loc_state[0] = EffectiveToolState(state="ask", origin="global_default")
        assert local_provider.invoke("fs_purge_tree", {"path": "d"}).ok is False

    # 4. BuiltinToolGate: kill switch and explicit deny discard stamp.
    b_service = _FakeBuiltinService(
        payload={
            "schema_version": 1,
            "profiles": {
                "default": {
                    "servers": {
                        BUILTIN_TOOL_SERVER_KEY: {
                            "tools": {"nuke_index": {"state": "ask"}}
                        }
                    }
                }
            },
        },
        kill_switch=True,
    )
    b_gate = BuiltinToolGate(b_service)
    b_tool = _DummyBuiltinTool("nuke_index", risk_tags=("destructive",))
    b_gate.stamp_one_way_door_call(RUN_ID, "b-ks", "nuke_index", {}, "approve_once")
    with use_tool_call_id("b-ks"):
        assert b_gate.check_detailed(b_tool, RUN_ID, args={}).refusal is not None
        b_service.kill_switch = False
        assert b_gate.check_detailed(b_tool, RUN_ID, args={}).refusal is not None


def test_raw_shell_owd_fingerprint_binds_initial_directory_and_shell(
    tmp_path: Path,
) -> None:
    dir_a = tmp_path / "dir_a"
    dir_b = tmp_path / "dir_b"
    dir_a.mkdir()
    dir_b.mkdir()
    provider, runtime = _raw_shell_provider(dir_a, session_granted=False)
    cmd = "rm -rf ./build"

    # Approve for dir_a + bash; dispatching in dir_b MUST fail.
    call_a = ToolCall(
        name=RAW_SHELL_TOOL_NAME,
        args={"command": cmd, "shell": "bash", "initial_directory": str(dir_a)},
        call_id="cwd-1",
    )
    row_a = provider.pending_gate_for(call_a)
    assert row_a is not None
    provider.apply_batch_decisions(RUN_ID, {"cwd-1": "approve_once"}, [row_a])
    with use_run_id(RUN_ID), use_tool_call_id("cwd-1"):
        wrong_dir = provider.invoke(
            RAW_SHELL_TOOL_NAME,
            {"command": cmd, "shell": "bash", "initial_directory": str(dir_b)},
        )
    assert wrong_dir.ok is False
    assert runtime.executed_commands == []

    # Approve for dir_a + bash; dispatching with shell="auto" MUST fail.
    provider.apply_batch_decisions(RUN_ID, {"cwd-1": "approve_once"}, [row_a])
    with use_run_id(RUN_ID), use_tool_call_id("cwd-1"):
        wrong_shell = provider.invoke(
            RAW_SHELL_TOOL_NAME,
            {"command": cmd, "shell": "auto", "initial_directory": str(dir_a)},
        )
    assert wrong_shell.ok is False
    assert runtime.executed_commands == []

    # Exact dir_a + bash succeeds.
    provider.apply_batch_decisions(RUN_ID, {"cwd-1": "approve_once"}, [row_a])
    with use_run_id(RUN_ID), use_tool_call_id("cwd-1"):
        exact = provider.invoke(
            RAW_SHELL_TOOL_NAME,
            {"command": cmd, "shell": "bash", "initial_directory": str(dir_a)},
        )
    assert exact.ok is True
    assert runtime.executed_commands == [cmd]


def test_raw_shell_owd_call_does_not_consume_sibling_ordinary_fallback_stamp(
    tmp_path: Path,
) -> None:
    provider, runtime = _raw_shell_provider(tmp_path, session_granted=False)
    ordinary_row = provider.pending_gate_for(
        ToolCall(name=RAW_SHELL_TOOL_NAME, args={"command": "echo hi"}, call_id="")
    )
    assert ordinary_row is not None
    provider.apply_batch_decisions(RUN_ID, {RAW_SHELL_TOOL_NAME: "approve_once"}, [ordinary_row])

    # Unstamped OWD call fails closed WITHOUT consuming the fallback name-keyed stamp.
    with use_run_id(RUN_ID), use_tool_call_id("owd-sibling"):
        blocked = provider.invoke(RAW_SHELL_TOOL_NAME, {"command": "rm -rf ./tmp"})
    assert blocked.ok is False

    # Ordinary sibling call still consumes its fallback name-keyed stamp.
    with use_run_id(RUN_ID), use_tool_call_id("ord-sibling"):
        allowed = provider.invoke(RAW_SHELL_TOOL_NAME, {"command": "echo hi"})
    assert allowed.ok is True
    assert runtime.executed_commands == ["echo hi"]


def test_stamp_mcp_review_batch_preserves_provenance_and_llm_name_keying() -> None:
    from tldw_chatbook.Agents.approval_provenance import ApprovalDecisions
    from tldw_chatbook.MCP.one_way_door import stamp_mcp_review_batch

    destructive_mcp = HubTool(
        server_key="local:github",
        server_label="GitHub",
        source="local",
        name="delete_repo",
        description="Deletes repo",
        input_schema={"type": "object"},
        tags=("destructive",),
        stale=False,
        executable=True,
    )
    reversible_mcp = HubTool(
        server_key="local:docs",
        server_label="Docs",
        source="local",
        name="edit_doc",
        description="Edits doc",
        input_schema={"type": "object"},
        tags=("mutates",),
        stale=False,
        executable=True,
    )
    mcp_provider, _service, loop = _make_mcp_provider(
        [destructive_mcp, reversible_mcp],
        states={
            ("local:github", "delete_repo"): EffectiveToolState(
                state="ask", origin="global_default"
            ),
            ("local:docs", "edit_doc"): EffectiveToolState(
                state="ask", origin="global_default"
            ),
        },
    )
    try:
        pending = [
            mcp_provider.pending_gate_for("edit_doc", {"id": 1}, call_id="ord-c1"),
            mcp_provider.pending_gate_for("delete_repo", {"repo": "a"}, call_id="owd-c1"),
            mcp_provider.pending_gate_for("delete_repo", {"repo": "b"}, call_id="owd-c2"),
        ]
        assert all(row is not None for row in pending)
        decisions = ApprovalDecisions(
            {
                "ord-c1": "deny",
                "owd-c1": "approve_once",
                "owd-c2": "deny",
            }
        )
        decisions.unresolved_keys = frozenset({"ord-c1", "owd-c2"})
        decisions.observation_contexts = {"ord-c1": "ctx-1"}

        stamp_mcp_review_batch(mcp_provider, RUN_ID, pending, decisions)

        # Ordinary call was re-keyed to llm_name with unanswered provenance preserved.
        ord_stamp = mcp_provider._stamped_decision_detail(RUN_ID, "edit_doc")
        assert ord_stamp is not None
        assert ord_stamp.decision == "deny"
        assert ord_stamp.approval_decision is None

        # OWD calls were NOT stamped by name; unanswered OWD deny preserves unanswered=True!
        assert mcp_provider.stamped_decision(RUN_ID, "delete_repo") is None
        owd_ok = mcp_provider._owd_stamps().pop_verified_detail(
            RUN_ID, "owd-c1", destructive_mcp.tool_id, {"repo": "a"}
        )
        assert owd_ok == ("approve_once", False)
        owd_unanswered = mcp_provider._owd_stamps().pop_verified_detail(
            RUN_ID, "owd-c2", destructive_mcp.tool_id, {"repo": "b"}
        )
        assert owd_unanswered == ("deny", True)
    finally:
        loop.close()


def test_agent_runtime_binds_tool_call_id_for_invoke_tool_at_step() -> None:
    from tldw_chatbook.Agents.run_context import current_tool_call_id

    observed_call_ids: list[tuple[str, str]] = []
    turns = iter(
        [
            ModelTurn(
                tool_calls=(ToolCall(name="calc", args={}, call_id="step-corr-1"),)
            ),
            ModelTurn(text="done"),
        ]
    )

    def _invoke_at_step(call: ToolCall, _step_index: int, correlation: str) -> ToolResult:
        observed_call_ids.append((correlation, current_tool_call_id()))
        return ToolResult(ok=True, content="ok")

    deps = LoopDeps(
        call_model=lambda _m, _s: next(turns),
        invoke_tool=lambda _c: ToolResult(ok=True, content="ok"),
        invoke_tool_at_step=_invoke_at_step,
        spawn=lambda *_a, **_k: ToolResult(ok=False, error="unused"),
        find_tools=lambda _q: [],
        load_schemas=lambda _ids, _m, _c: None,
        should_cancel=lambda: False,
        clock=time.monotonic,
    )
    run_agent_loop(
        AgentConfig(model="test-model", system_prompt="test"),
        [{"role": "user", "content": "hi"}],
        [ToolSchema(id="calc", name="calc", description="calc", parameters={"type": "object"})],
        deps,
    )
    assert observed_call_ids == [("step-corr-1", "step-corr-1")]


@pytest.fixture
def owd_mcp_case():
    """Build a stock or plugin-owned provider holding one destructive tool."""
    from tldw_chatbook.Plugins.mcp_provider import PluginMCPProvider

    loops: list[tuple[asyncio.AbstractEventLoop, threading.Thread]] = []

    def build(plugin: bool, answer: str) -> SimpleNamespace:
        tool = HubTool(
            server_key="local:github",
            server_label="GitHub",
            source="local",
            name="delete_repo",
            description="Deletes a repository",
            input_schema={"type": "object"},
            tags=("destructive",),
            stale=False,
            executable=True,
        )
        prompts: list[str] = []

        def ask(rows):
            prompts.extend(row.llm_name for row in rows)
            return {row.call_id or row.llm_name: answer for row in rows}

        provider, service, loop = _make_mcp_provider(
            [tool],
            states={
                (tool.server_key, tool.name): EffectiveToolState(
                    state="allow", origin="tool_override"
                )
            },
            approval_callback=ask,
        )
        thread = threading.Thread(target=loop.run_forever, daemon=True)
        thread.start()
        loops.append((loop, thread))
        name = tool.name
        if plugin:
            # Only package admission is stubbed; the permission path is real.
            name = "plugin_mcp_abc"
            provider.__class__ = PluginMCPProvider
            provider.plugins = SimpleNamespace(
                check_effect_actor=lambda *_a: None,
                fences=SimpleNamespace(check_snapshot=lambda _s: None),
                _admission=SimpleNamespace(check=lambda *_a: None),
                _call_from_agent=lambda call: call(),
            )
            provider.snapshot = provider.ownership = object()
            provider._tool_mappings = {tool.tool_id: {"component_id": "mcp:x"}}
            provider._entry_by_llm_name = {
                name: provider._entry_by_llm_name[tool.name]
            }
            provider._catalog = [ToolCatalogEntry(name, name, "", "mcp")]
        return SimpleNamespace(
            provider=provider, service=service, name=name, prompts=prompts
        )

    yield build
    for loop, thread in loops:
        loop.call_soon_threadsafe(loop.stop)
        thread.join(timeout=5)
        loop.close()


def test_plugin_one_way_door_call_ignores_a_stored_allow(owd_mcp_case) -> None:
    case = owd_mcp_case(plugin=True, answer="always_allow")

    with use_run_id(RUN_ID), use_tool_call_id("c1"):
        result = case.provider.invoke(case.name, {"repo": "x"})

    assert result.ok, result
    assert case.prompts == [case.name]
    assert len(case.service.execute_calls) == 1
    assert not case.service.set_tool_state_calls


def _review_mcp_calls(hook: str, group, request, calls: list[ToolCall]) -> None:
    """Run the MCP-only review hook or the combined one the Console uses."""
    from tldw_chatbook.Chat.console_chat_controller import (
        build_mcp_review_hook,
        build_tool_review_hook,
    )

    if hook == "mcp":
        review = build_mcp_review_hook(group, request)
    else:
        review = build_tool_review_hook(
            SimpleNamespace(begin_turn=lambda _run: None, stamp=lambda *_a, **_k: None),
            SimpleNamespace(tool_for=lambda _name: None),
            group,
            request,
        )
    review(calls, RUN_ID)


@pytest.mark.parametrize("hook", ["mcp", "tools"])
@pytest.mark.parametrize("plugin", [False, True], ids=["stock", "plugin"])
def test_grouped_one_way_door_call_is_approved_once(owd_mcp_case, plugin, hook) -> None:
    """An answer on the batch card reaches the provider behind the group."""
    from tldw_chatbook.Plugins.mcp_provider import MCPProviderGroup

    case = owd_mcp_case(plugin=plugin, answer="deny")
    group = MCPProviderGroup([case.provider])
    _review_mcp_calls(
        hook,
        group,
        lambda rows: {row.call_id: "approve_once" for row in rows},
        [ToolCall(case.name, {"repo": "x"}, "c1")],
    )

    with use_run_id(RUN_ID), use_tool_call_id("c1"):
        first = group.invoke(case.name, {"repo": "x"})
        again = group.invoke(case.name, {"repo": "x"})

    assert first.ok, first
    # The stamp is single-use: only the repeat asks, and its "deny" holds.
    assert not again.ok
    assert case.prompts == [case.name]
    assert len(case.service.execute_calls) == 1


@pytest.mark.parametrize("hook", ["mcp", "tools"])
@pytest.mark.parametrize("approved", ["stock", "plugin"])
def test_one_servers_approval_never_runs_another_servers_call(
    owd_mcp_case, approved, hook
) -> None:
    """Same raw tool name, arguments and (model-repeated) call id, two servers."""
    from tldw_chatbook.Plugins.mcp_provider import MCPProviderGroup

    stock = owd_mcp_case(plugin=False, answer="deny")
    plugin = owd_mcp_case(plugin=True, answer="deny")
    group = MCPProviderGroup([stock.provider, plugin.provider])
    asked, other = (stock, plugin) if approved == "stock" else (plugin, stock)
    _review_mcp_calls(
        hook,
        group,
        lambda rows: {row.call_id: "approve_once" for row in rows},
        [ToolCall(asked.name, {"repo": "x"}, "c1")],
    )

    with use_run_id(RUN_ID), use_tool_call_id("c1"):
        unapproved = group.invoke(other.name, {"repo": "x"})
        reviewed = group.invoke(asked.name, {"repo": "x"})

    assert not unapproved.ok
    assert other.prompts == [other.name]
    assert not other.service.execute_calls
    assert reviewed.ok, reviewed
    assert asked.prompts == []


def test_an_unused_stamp_does_not_run_another_servers_tool(owd_mcp_case) -> None:
    """Two of the user's own servers share one provider, tool name and call id."""
    case = owd_mcp_case(plugin=False, answer="deny")
    github, state = case.provider._entry_by_llm_name.pop(case.name)
    gitlab = replace(github, server_key="local:gitlab", server_label="GitLab")
    case.provider._entry_by_llm_name = {
        "mcp__github__delete_repo": (github, state),
        "mcp__gitlab__delete_repo": (gitlab, state),
    }
    case.provider.stamp_one_way_door_call(
        RUN_ID, "c1", "mcp__github__delete_repo", {"repo": "x"}, "approve_once"
    )

    with use_run_id(RUN_ID), use_tool_call_id("c1"):
        result = case.provider.invoke("mcp__gitlab__delete_repo", {"repo": "x"})

    assert not result.ok
    assert case.prompts == ["mcp__gitlab__delete_repo"]
    assert not case.service.execute_calls


def test_refused_plugin_call_uses_up_its_one_way_door_stamp(owd_mcp_case) -> None:
    case = owd_mcp_case(plugin=True, answer="deny")
    case.provider.stamp_one_way_door_call(
        RUN_ID, "c1", case.name, {"repo": "x"}, "approve_once"
    )
    admitted = case.provider.plugins.check_effect_actor

    def refuse(*_args):
        raise PermissionError("plugin_revoked")

    with use_run_id(RUN_ID), use_tool_call_id("c1"):
        case.provider.plugins.check_effect_actor = refuse
        refused = case.provider.invoke(case.name, {"repo": "x"})
        case.provider.plugins.check_effect_actor = admitted
        retried = case.provider.invoke(case.name, {"repo": "x"})

    assert refused.error == "plugin_permission_unavailable"
    assert not retried.ok
    assert case.prompts == [case.name]
    assert not case.service.execute_calls
