from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from Tests.console_provider_doubles import persisted_console_store, provider_resolution
from tldw_chatbook.Agents.agent_models import (
    AGENT_KIND_PRIMARY,
    AGENT_KIND_SUBAGENT,
    AgentConfig,
    ModelTurn,
    RunBudget,
    RUN_DONE,
    ToolCall,
    ToolCatalogEntry,
    ToolLoadSelection,
    ToolResult,
    ToolSchema,
)
from tldw_chatbook.Agents.agent_runtime import LoopDeps, run_agent_loop
from tldw_chatbook.Agents.agent_service import AgentService
from tldw_chatbook.Agents.first_request_schemas import (
    build_compact_schema_plan,
    build_runtime_schema_plan,
)
from tldw_chatbook.Agents.mcp_tool_provider import MCPToolProvider
from tldw_chatbook.Agents.run_context import use_run_id
from tldw_chatbook.Agents.tool_catalog import ToolCatalogRegistry
from tldw_chatbook.Chat.console_agent_bridge import (
    _compose_run_allowed_tools,
    _compose_run_registry_and_allowed,
    build_console_first_request_plan,
)
from tldw_chatbook.Chat.console_chat_controller import ConsoleChatController
from tldw_chatbook.Chat.console_chat_models import (
    ConsoleProviderSelection,
    ConsoleWorkspaceContext,
)
from tldw_chatbook.Chat.console_dispatch_checkpoint import (
    ConsoleEgressClass,
    ConsoleLibraryItemScopeSnapshot,
    ConsoleProviderIntent,
    ConsoleResolvedDestination,
    ConsoleTurnLibraryAuthority,
)
from tldw_chatbook.Chat.console_library_policy import (
    ConsoleAssistantLibraryAccess,
    ConsoleAutoRetrieve,
    ConsoleLibraryPolicySnapshot,
)
from tldw_chatbook.Chat.console_turn_context import (
    ConsoleTurnConfigurationSnapshot,
    ConsoleTurnExecutionContext,
)
from tldw_chatbook.DB.AgentRuns_DB import AgentRunsDB
from tldw_chatbook.MCP.hub_tool_catalog import HubTool
from tldw_chatbook.MCP.permission_store import EffectiveToolState

# Collection-bound config admission (origin/dev TASK-41633): keep the bootstrap profile.
pytestmark = pytest.mark.bootstrap_profile


def _make_turn_context(
    session_id: str,
    *,
    disabled_tools: frozenset[str] = frozenset(),
    provider: str = "openai",
    model: str = "gpt-4o",
) -> ConsoleTurnExecutionContext:
    cfg = ConsoleTurnConfigurationSnapshot(
        session_id=session_id,
        provider_selection=ConsoleProviderSelection(
            provider=provider,
            explicit_model=model,
            workspace_context=ConsoleWorkspaceContext(active_workspace_id="default"),
        ),
        disabled_tools=disabled_tools,
    )
    policy = ConsoleLibraryPolicySnapshot(
        auto_retrieve=ConsoleAutoRetrieve.NEVER,
        assistant_access=ConsoleAssistantLibraryAccess.BLOCKED,
        policy_revision="r1",
        source="test",
    )
    authority = ConsoleTurnLibraryAuthority(
        policy=policy,
        direct_library_tools=False,
        source_types=(),
        scope_snapshot=ConsoleLibraryItemScopeSnapshot(
            note_ids=(), media_ids=(), conversations_allowed=False
        ),
        provider_intent=ConsoleProviderIntent(provider=provider, model=model, endpoint=None),
        attempt_id="a1",
    )
    destination = ConsoleResolvedDestination(
        provider=provider,
        model=model,
        endpoint_identity=f"{provider}://default",
        egress_class=ConsoleEgressClass.PUBLIC_NETWORK,
    )
    return ConsoleTurnExecutionContext(
        configuration=cfg,
        library_authority=authority,
        resolved_destination=destination,
    )


def _tool_dict(name: str, description: str = "") -> dict:
    return {"name": name, "description": description or name}


def _catalog_record(profile_id: str, tools: list[dict], *, is_connected: bool = True) -> dict:
    return {
        "profile_id": profile_id,
        "is_connected": is_connected,
        "discovery_snapshot": {"tools": tools},
    }


class _FakeMCPService:
    def __init__(
        self,
        *,
        kill_switch: bool = False,
        catalog_records: list[dict] | None = None,
        inventory: dict | None = None,
        states: dict[tuple[str, str], EffectiveToolState] | None = None,
        default_state: EffectiveToolState | None = None,
    ) -> None:
        self.kill_switch = kill_switch
        self.catalog_records = catalog_records or []
        self.inventory = inventory if inventory is not None else {"tools": []}
        self.states = states or {}
        self.default_state = default_state or EffectiveToolState(
            state="ask", origin="global_default"
        )
        self.tool_call_timeout = 5.0
        self.local_service = SimpleNamespace(get_inventory=lambda: self.inventory)
        self.session_approvals: set[tuple[str, str]] = set()
        self.execute_calls: list[tuple] = []
        self.record_tool_decision_calls: list[tuple] = []

    def get_kill_switch(self) -> bool:
        return self.kill_switch

    async def local_external_catalog(self) -> list[dict]:
        return self.catalog_records

    def effective_tool_states(
        self, tools: list[HubTool], **_kwargs
    ) -> dict[tuple[str, str], EffectiveToolState]:
        return {
            (t.server_key, t.name): self.states.get(
                (t.server_key, t.name), self.default_state
            )
            for t in tools
        }

    def gate_tool_test(self, tool: HubTool, **_kwargs) -> EffectiveToolState:
        return self.states.get((tool.server_key, tool.name), self.default_state)

    def is_session_approved(self, server_key: str, tool_name: str) -> bool:
        return (server_key, tool_name) in self.session_approvals

    def arg_rule_allows_call(self, tool, args, **_kwargs) -> bool:
        return False

    def record_tool_decision(self, server_key: str, tool_name: str, **kwargs) -> None:
        self.record_tool_decision_calls.append((server_key, tool_name, kwargs))

    def _tool_call_timeout(self) -> float:
        return self.tool_call_timeout

    async def execute_hub_tool(
        self, server_key: str, tool_name: str, arguments: dict | None = None, **kwargs
    ) -> dict:
        self.execute_calls.append((server_key, tool_name, dict(arguments or {}), kwargs))
        return {"content": [{"type": "text", "text": "ok"}]}


class _FakeSkillsService:
    def __init__(self, extra_skills: tuple[str, ...] = ()) -> None:
        self._extra_skills = extra_skills
        self.executions: list[tuple[str, str | None]] = []

    async def get_context(self, *, mode: str = "local") -> dict:
        return {
            "backend": mode,
            "available_skills": [
                {
                    "name": name,
                    "description": name,
                    "user_invocable": True,
                    "trust_blocked": False,
                    "backend": "local",
                }
                for name in ("code-review", *self._extra_skills)
            ],
            "blocked_skills": [],
        }

    async def execute_skill(self, name: str, *, mode: str = "local", args=None):
        self.executions.append((name, args))
        return {
            "skill_name": name,
            "rendered_prompt": f"RENDERED[{args}]",
            "allowed_tools": None,
            "execution_mode": "inline",
            "fork_output": None,
        }


def test_compose_run_allowed_tools_narrow_only_and_narrows_builtin_and_local_names():
    class FakeProvider:
        def __init__(self, source: str, names: tuple[str, ...]):
            self._source = source
            self._names = names

        def list_catalog(self):
            return [
                ToolCatalogEntry(
                    id=f"{self._source}:{n}",
                    name=n,
                    one_line_description=n,
                    source=self._source,
                )
                for n in self._names
            ]

        def load_schema(self, tool_id: str):
            name = tool_id.split(":", 1)[1]
            return ToolSchema(id=tool_id, name=name, description=name, parameters={})

        def invoke(self, tool_id: str, args: dict):
            raise AssertionError("not invoked")

    reg, allowed, builtin_names, local_names = _compose_run_allowed_tools(
        builtin_provider=FakeProvider("builtin", ("calculator", "get_current_datetime")),
        local_provider=FakeProvider("local", ("fs_read", "fs_write")),
        session_disabled_tools=frozenset(
            {"local:fs_write", "builtin:calculator", "runtime:spawn_subagent"}
        ),
    )
    assert "fs_write" not in allowed
    assert "calculator" not in allowed
    assert "spawn_subagent" not in allowed
    assert "fs_read" in allowed
    assert "get_current_datetime" in allowed
    # Skill child intersection safety: returned builtin_names/local_names are narrowed too
    assert "fs_write" not in local_names
    assert "calculator" not in builtin_names


def test_mcp_provider_composition_key_changes_with_disabled_tool_ids():
    svc = MagicMock()
    loop = MagicMock()
    p_none = MCPToolProvider(service=svc, main_loop=loop, disabled_tool_ids=())
    p_one = MCPToolProvider(
        service=svc,
        main_loop=loop,
        disabled_tool_ids=("builtin:tldw_chatbook::list_notes",),
    )
    assert p_none.composition_key() != p_one.composition_key()


def test_first_request_schemas_drops_disabled_runtime_tools_and_prompt_instructions():
    cfg = AgentConfig(
        model="gpt-4o",
        system_prompt="base",
        allowed_tools=(),
        budget=RunBudget(max_subagents=2),
        disabled_runtime_tools=frozenset(
            {
                "spawn_subagent",
                "wait_agents",
                "read_agent_messages",
                "fork_chat",
                "search_run_log",
                "run_log_stats",
                "run_log_slice",
            }
        ),
    )
    plan = build_runtime_schema_plan(
        active=(),
        offer_find_load=False,
        system_prompt="base",
        config=cfg,
        agent_definitions=None,
        fleet_max_live=2,
        agent_kind=AGENT_KIND_PRIMARY,
        fleet_active=True,
        progress_available=True,
        reporting_available=False,
        peers_available=False,
        worktree_merge_enabled=False,
        spawn_override_enabled=False,
        spawn_override_targets=(),
        skill_file_enabled=False,
        install_skill_enabled=False,
        managed_skill_promotion_enabled=False,
        run_skill_script_enabled=False,
        fork_chat_enabled=True,
        new_chat_enabled=True,
        run_log_active=True,
        deferred_names=lambda: (),
    )
    names = {s.name for s in plan.runtime_schemas}
    assert "spawn_subagent" not in names
    assert "wait_agents" not in names
    assert "read_agent_messages" not in names
    assert "fork_chat" not in names
    assert "new_chat" in names
    assert "search_run_log" not in names
    assert plan.log_active is False
    # Companion READ_INSTRUCTIONS must not leak when read_agent_messages is disabled
    assert "read_agent_messages" not in plan.system_prompt


def test_compose_run_registry_and_legacy_helper_remain_narrow_only_and_exclude_plumbing():
    skills_ctx = {
        "available_skills": [
            {
                "name": "code-review",
                "description": "review",
                "user_invocable": True,
                "trust_blocked": False,
                "backend": "local",
            },
            {
                "name": "doc-gen",
                "description": "docs",
                "user_invocable": True,
                "trust_blocked": False,
                "backend": "local",
            },
        ]
    }
    # Legacy 2-arg positional call keeps tuple return contract
    assert _compose_run_allowed_tools(
        skills_ctx, ("calculator", "get_current_datetime")
    ) == ("calculator", "get_current_datetime", "code-review", "doc-gen", "spawn_subagent")

    # Persona deny stays enforced even when session disabled_tools does not include it
    persona_rules = (
        {"rule_kind": "mcp_tool", "rule_name": "*", "allowed": True},
        {"rule_kind": "mcp_tool", "rule_name": "calculator", "allowed": False},
    )
    _registry, allowed, builtin_names, _local_names = _compose_run_registry_and_allowed(
        skills_ctx,
        persona_policy_rules=persona_rules,
        session_disabled_tools=frozenset(
            {"skill:code-review", "runtime:find_tools", "runtime:load_tools"}
        ),
    )
    assert "calculator" not in allowed
    assert "calculator" not in builtin_names
    assert "code-review" not in allowed
    assert "doc-gen" in allowed
    assert "spawn_subagent" in allowed

    plan = build_console_first_request_plan(
        shared_registry=ToolCatalogRegistry(),
        shared_allowed_tools=(),
        context=skills_ctx,
        skills_present=True,
        mcp_provider=None,
        builtin_gate=None,
        local_provider=None,
        library_provider=None,
        library_authority=None,
        workspace_id=None,
        ephemeral=False,
        diff_sink=None,
        scratch_root=None,
        scratch_lease=None,
        resolution=provider_resolution(provider="openai", model="gpt-4o"),
        fallback_model="gpt-4o",
        session_system_prompt="base",
        native_tools=True,
        turn_skill_bindings=(),
        turn_bundle_block="",
        install_skill_enabled=False,
        run_skill_script_enabled=False,
        fork_chat_enabled=True,
        new_chat_enabled=True,
        agent_messages=[{"role": "user", "content": "hi"}],
        session_disabled_tools=frozenset(
            {
                "skill:code-review",
                "runtime:fork_chat",
                "runtime:find_tools",
                "runtime:load_tools",
            }
        ),
    )
    assert "code-review" not in plan.allowed_tools
    assert "code-review" not in plan.skill_names
    assert "doc-gen" in plan.allowed_tools
    assert "doc-gen" in plan.skill_names
    assert "fork_chat" in plan.config.disabled_runtime_tools
    assert "find_tools" not in plan.config.disabled_runtime_tools
    assert "load_tools" not in plan.config.disabled_runtime_tools
    plan_runtime_names = {s.name for s in plan.schemas.runtime_schemas}
    assert "fork_chat" not in plan_runtime_names
    assert "new_chat" in plan_runtime_names

    # MCPProviderGroup-shaped composite provider (.owners / .providers) resolves hub ids
    # so session_disabled_tools filters disabled MCP tools on registry composition too.
    group_owner_a = SimpleNamespace(
        _entry_by_llm_name={
            "mcp__srv__fetch": (SimpleNamespace(tool_id="local:srv::fetch"), None),
        }
    )
    group_owner_b = SimpleNamespace(
        _entry_by_llm_name={
            "mcp__tldw_chatbook__list_notes": (
                SimpleNamespace(tool_id="builtin:tldw_chatbook::list_notes"),
                None,
            ),
        }
    )
    group_provider = SimpleNamespace(
        providers=(group_owner_a, group_owner_b),
        owners={
            "mcp__srv__fetch": group_owner_a,
            "mcp__tldw_chatbook__list_notes": group_owner_b,
        },
        list_catalog=lambda: [
            ToolCatalogEntry(
                id="mcp__srv__fetch",
                name="mcp__srv__fetch",
                one_line_description="fetch",
                source="mcp",
            ),
            ToolCatalogEntry(
                id="mcp__tldw_chatbook__list_notes",
                name="mcp__tldw_chatbook__list_notes",
                one_line_description="list notes",
                source="mcp",
            ),
        ],
    )
    group_reg, group_allowed, _, _ = _compose_run_registry_and_allowed(
        skills_ctx,
        mcp_provider=group_provider,
        session_disabled_tools=frozenset({"mcp:builtin:tldw_chatbook::list_notes"}),
    )
    assert "mcp__srv__fetch" in group_allowed
    assert "mcp__tldw_chatbook__list_notes" not in group_allowed
    assert "mcp__tldw_chatbook__list_notes" not in {
        entry.name for entry in group_reg.list_catalog()
    }


def test_mcp_provider_compose_catalog_and_invoke_drop_and_refuse_disabled_ids():
    allow = EffectiveToolState(state="allow", origin="tool_override")
    service = _FakeMCPService(
        catalog_records=[
            _catalog_record("srv", [_tool_dict("search"), _tool_dict("fetch")])
        ],
        inventory={
            "tools": [_tool_dict("list_notes"), _tool_dict("get_note")]
        },
        states={
            ("local:srv", "search"): allow,
            ("local:srv", "fetch"): allow,
            ("builtin:tldw_chatbook", "list_notes"): allow,
            ("builtin:tldw_chatbook", "get_note"): allow,
        },
    )
    provider = MCPToolProvider(
        service=service,
        main_loop=asyncio.new_event_loop(),
        disabled_tool_ids=(
            "builtin:tldw_chatbook::list_notes",
            "local:srv::search",
        ),
    )
    asyncio.run(provider.compose_catalog())
    catalog_names = {entry.name for entry in provider.list_catalog()}
    assert catalog_names == {"mcp__srv__fetch", "mcp__tldw_chatbook__get_note"}

    # Even if a disabled HubTool entry were still present in _entry_by_llm_name,
    # pending_gate_for() hides it and invoke() refuses fail-closed before _execute.
    baseline = MCPToolProvider(service=service, main_loop=asyncio.new_event_loop())
    asyncio.run(baseline.compose_catalog())
    builtin_llm_name = next(
        name
        for name, (hub_tool, _state) in baseline._entry_by_llm_name.items()
        if hub_tool.tool_id == "builtin:tldw_chatbook::list_notes"
    )
    provider._entry_by_llm_name[builtin_llm_name] = baseline._entry_by_llm_name[
        builtin_llm_name
    ]
    assert provider.pending_gate_for(builtin_llm_name, {}) is None
    with use_run_id("test-run"):
        result = provider.invoke(builtin_llm_name, {})
    assert not result.ok
    assert result.outcome == "blocked"
    assert result.dispatch_state == "not_started"
    assert "builtin:tldw_chatbook::list_notes" in result.error
    assert service.execute_calls == []


@pytest.mark.asyncio
async def test_compose_agent_request_providers_threads_mcp_disabled_ids_only_when_present(
    monkeypatch,
):
    from tldw_chatbook.Chat import console_provider_composition

    recorded: list[dict] = []

    async def fake_compose_mcp(controller, session_id=None, **kwargs):
        recorded.append(dict(kwargs))
        return None

    monkeypatch.setattr(console_provider_composition, "_compose_mcp_provider", fake_compose_mcp)

    class StubController:
        app = SimpleNamespace(unified_mcp_service=None, workspace_registry_service=None)
        store = SimpleNamespace(sessions=lambda: [])

        async def _compose_mcp_provider(self, session_id=None, **kwargs):
            return await console_provider_composition._compose_mcp_provider(
                self, session_id, **kwargs
            )

        def _prepare_project_index_scopes(self, admitted_roots):
            return None, ()

        def _compose_local_provider(self, **_kwargs):
            return None, None

    empty_ctx = _make_turn_context("s1", disabled_tools=frozenset())
    await console_provider_composition._compose_agent_request_providers(
        StubController(),
        session_id="s1",
        project_selection=None,
        project_authority_guard=None,
        turn_context=empty_ctx,
        admitted_roots=(),
    )
    assert "disabled_tool_ids" not in recorded[-1]

    disabled_ctx = _make_turn_context(
        "s1",
        disabled_tools=frozenset({"mcp:builtin:tldw_chatbook::list_notes", "local:fs_write"}),
    )
    await console_provider_composition._compose_agent_request_providers(
        StubController(),
        session_id="s1",
        project_selection=None,
        project_authority_guard=None,
        turn_context=disabled_ctx,
        admitted_roots=(),
    )
    assert recorded[-1]["disabled_tool_ids"] == frozenset(
        {"builtin:tldw_chatbook::list_notes"}
    )


def test_compact_plan_and_late_progress_suppress_disabled_message_tools(tmp_path):
    cfg = AgentConfig(
        model="gpt-4o",
        system_prompt="base",
        allowed_tools=(),
        budget=RunBudget(max_subagents=2),
        disabled_runtime_tools=frozenset(
            {"read_agent_messages", "report_to_supervisor", "list_peer_agents", "send_to_peer"}
        ),
    )
    discovery = build_runtime_schema_plan(
        active=(),
        offer_find_load=True,
        system_prompt="base",
        config=cfg,
        agent_definitions=None,
        fleet_max_live=2,
        agent_kind=AGENT_KIND_PRIMARY,
        fleet_active=True,
        progress_available=True,
        reporting_available=False,
        peers_available=False,
        worktree_merge_enabled=False,
        spawn_override_enabled=False,
        spawn_override_targets=(),
        skill_file_enabled=False,
        install_skill_enabled=False,
        managed_skill_promotion_enabled=False,
        run_skill_script_enabled=False,
        fork_chat_enabled=False,
        new_chat_enabled=False,
        run_log_active=False,
        deferred_names=lambda: ("fs_read",),
    )
    discovery_names = {s.name for s in discovery.runtime_schemas}
    assert "find_tools" in discovery_names
    assert "load_tools" in discovery_names

    compact = build_compact_schema_plan(
        discovery,
        discovery,
        context_limit=8000,
        response_reserve_tokens=512,
        progress_available=True,
        reporting_available=True,
        peers_available=True,
        agent_kind=AGENT_KIND_PRIMARY,
    )
    assert "read_agent_messages" not in {s.name for s in compact.runtime_schemas}
    assert "read_agent_messages" not in compact.system_prompt

    sub_compact = build_compact_schema_plan(
        discovery,
        discovery,
        context_limit=8000,
        response_reserve_tokens=512,
        progress_available=False,
        reporting_available=True,
        peers_available=True,
        agent_kind=AGENT_KIND_SUBAGENT,
    )
    assert "report_to_supervisor" not in sub_compact.system_prompt
    assert "list_peer_agents" not in sub_compact.system_prompt

    seen_requests: list[tuple[str, tuple[str, ...]]] = []

    def fake_chat_call(**kwargs):
        msgs = kwargs.get("input_data") or kwargs.get("messages") or []
        system_text = str(kwargs.get("system_message") or "")
        if not system_text and msgs and msgs[0].get("role") == "system":
            system_text = str(msgs[0].get("content") or "")
        tool_names = tuple(t["function"]["name"] for t in (kwargs.get("tools") or ()))
        seen_requests.append((system_text, tool_names))
        return {"choices": [{"message": {"content": "done"}}]}

    db = AgentRunsDB(tmp_path / "runs.db")
    svc = AgentService(
        db,
        ToolCatalogRegistry(),
        chat_call=fake_chat_call,
        message_inbox=MagicMock(drain=lambda: [], snapshot=lambda: ()),
    )
    service_cfg = AgentConfig(
        model="gpt-4o",
        system_prompt="base",
        allowed_tools=(),
        budget=RunBudget(max_subagents=1),
        disabled_runtime_tools=frozenset({"read_agent_messages", "find_tools", "load_tools"}),
    )
    _, outcome = svc.run_turn(
        conversation_id="c1",
        messages=[{"role": "user", "content": "hello"}],
        config=service_cfg,
        api_endpoint="openai",
        first_request_schema_plan=discovery,
    )
    assert outcome.status == RUN_DONE
    assert len(seen_requests) == 1
    sys_prompt, tool_names = seen_requests[0]
    assert "read_agent_messages" not in tool_names
    assert "read_agent_messages" not in sys_prompt
    assert "find_tools" in tool_names
    assert "load_tools" in tool_names


def test_special_tool_handlers_pre_dispatch_refuses_disabled_and_unallowed_while_keeping_find_load():
    dispatched: list[str] = []

    def _recording_handler(name: str, result_text: str = "ok"):
        def _fn(*_args, **_kwargs):
            dispatched.append(name)
            return ToolResult(ok=True, content=result_text)

        return _fn

    turns = iter(
        [
            ModelTurn(
                text="",
                tool_calls=[
                    ToolCall(name="fork_chat", args={"title": "t"}, call_id="c1"),
                    ToolCall(name="wait_agents", args={}, call_id="c2"),
                    ToolCall(
                        name="search_archived_conversations",
                        args={"query": "x"},
                        call_id="c3",
                    ),
                    ToolCall(
                        name="request_conversation_restore",
                        args={"result_ref": "r1"},
                        call_id="c4",
                    ),
                    ToolCall(name="find_tools", args={"query": "note"}, call_id="c5"),
                ],
                assistant_message={
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "c1",
                            "type": "function",
                            "function": {"name": "fork_chat", "arguments": '{"title":"t"}'},
                        },
                        {
                            "id": "c2",
                            "type": "function",
                            "function": {"name": "wait_agents", "arguments": "{}"},
                        },
                        {
                            "id": "c3",
                            "type": "function",
                            "function": {
                                "name": "search_archived_conversations",
                                "arguments": '{"query":"x"}',
                            },
                        },
                        {
                            "id": "c4",
                            "type": "function",
                            "function": {
                                "name": "request_conversation_restore",
                                "arguments": '{"result_ref":"r1"}',
                            },
                        },
                        {
                            "id": "c5",
                            "type": "function",
                            "function": {"name": "find_tools", "arguments": '{"query":"note"}'},
                        },
                    ],
                },
            ),
            ModelTurn(
                text="",
                tool_calls=[
                    ToolCall(name="load_tools", args={"ids": ["calculator"]}, call_id="c6"),
                ],
                assistant_message={
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "c6",
                            "type": "function",
                            "function": {"name": "load_tools", "arguments": '{"ids":["calculator"]}'},
                        }
                    ],
                },
            ),
            ModelTurn(text="finished", assistant_message={"role": "assistant", "content": "finished"}),
        ]
    )

    deps = LoopDeps(
        call_model=lambda _msgs, _schemas: next(turns),
        invoke_tool=lambda call: ToolResult(ok=False, error=f"ordinary:{call.name}"),
        spawn=_recording_handler("spawn_subagent"),
        find_tools=lambda query: (
            dispatched.append("find_tools")
            or [
                ToolCatalogEntry(
                    id="builtin:calculator",
                    name="calculator",
                    one_line_description="calc",
                    source="builtin",
                )
            ]
        ),
        load_schemas=lambda ids, _msgs, _call: (
            dispatched.append("load_tools")
            or ToolLoadSelection(
                accepted=(
                    ToolSchema(
                        id="builtin:calculator",
                        name="calculator",
                        description="calc",
                        parameters={},
                    ),
                )
            )
        ),
        should_cancel=lambda: False,
        clock=lambda: 0.0,
        fork_chat=_recording_handler("fork_chat"),
        wait_agents=_recording_handler("wait_agents"),
        search_archived_conversations=_recording_handler("search_archived_conversations"),
        request_conversation_restore=_recording_handler("request_conversation_restore"),
    )
    cfg = AgentConfig(
        model="gpt-4o",
        system_prompt="base",
        allowed_tools=("calculator",),
        budget=RunBudget(max_steps=20, max_subagents=2),
        # Injecting find_tools / load_tools here verifies they stay unaffected
        disabled_runtime_tools=frozenset(
            {"fork_chat", "wait_agents", "find_tools", "load_tools"}
        ),
    )
    outcome = run_agent_loop(cfg, [{"role": "user", "content": "go"}], [], deps)
    assert outcome.status == RUN_DONE
    assert dispatched == ["find_tools", "load_tools"]

    results_by_id = {
        m["tool_call_id"]: m["content"]
        for m in outcome.final_messages or []
        if m.get("role") == "tool"
    }
    assert "Tool disabled for this chat session: fork_chat" in results_by_id["c1"]
    assert "Tool disabled for this chat session: wait_agents" in results_by_id["c2"]
    assert "Tool not permitted: search_archived_conversations" in results_by_id["c3"]
    assert "Tool not permitted: request_conversation_restore" in results_by_id["c4"]
    assert "calculator" in results_by_id["c5"]
    assert "calculator" in results_by_id["c6"]

    # When permitted in allowed_tools and not disabled, archive recovery dispatches normally
    allowed_dispatched: list[str] = []
    allowed_turns = iter(
        [
            ModelTurn(
                text="",
                tool_calls=[
                    ToolCall(
                        name="search_archived_conversations",
                        args={"query": "x"},
                        call_id="a1",
                    )
                ],
                assistant_message={
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "a1",
                            "type": "function",
                            "function": {
                                "name": "search_archived_conversations",
                                "arguments": '{"query":"x"}',
                            },
                        }
                    ],
                },
            ),
            ModelTurn(text="ok", assistant_message={"role": "assistant", "content": "ok"}),
        ]
    )
    allowed_deps = LoopDeps(
        call_model=lambda _m, _s: next(allowed_turns),
        invoke_tool=lambda call: ToolResult(ok=False, error=f"ordinary:{call.name}"),
        spawn=lambda *_a, **_kw: ToolResult(ok=True),
        find_tools=lambda _q: [],
        load_schemas=lambda _ids, _m, _c: ToolLoadSelection(),
        should_cancel=lambda: False,
        clock=lambda: 0.0,
        search_archived_conversations=lambda _args: (
            allowed_dispatched.append("search_archived_conversations")
            or ToolResult(ok=True, content="found archive")
        ),
    )
    allowed_cfg = AgentConfig(
        model="gpt-4o",
        system_prompt="base",
        allowed_tools=("search_archived_conversations",),
    )
    allowed_outcome = run_agent_loop(
        allowed_cfg, [{"role": "user", "content": "go"}], [], allowed_deps
    )
    assert allowed_outcome.status == RUN_DONE
    assert allowed_dispatched == ["search_archived_conversations"]


@pytest.mark.asyncio
async def test_explicit_dollar_skill_preflight_refuses_disabled_skill_with_exact_copy():
    skills = _FakeSkillsService(extra_skills=("doc-gen",))
    store = persisted_console_store()
    controller = ConsoleChatController(
        store=store,
        provider_gateway=object(),
        provider="llama_cpp",
        model="m",
        skills_service=skills,
    )
    session = store.ensure_session()
    turn_context = _make_turn_context(
        session.id,
        disabled_tools=frozenset({"skill:code-review"}),
        provider="llama_cpp",
        model="m",
    )
    expected_refusal = (
        "Skill 'code-review' is disabled for this chat — "
        "re-enable it in Inspector → Tools to run it."
    )

    leading_msgs = [{"role": "user", "content": "$code-review fix this"}]
    out, refuse, notes, bindings, block = await controller._apply_skill_substitution(
        leading_msgs, turn_context
    )
    assert out == leading_msgs
    assert refuse == expected_refusal
    assert notes == ()
    assert bindings == ()
    assert block == ""
    assert skills.executions == []

    embedded_msgs = [{"role": "user", "content": "Please use $doc-gen and $code-review"}]
    out_emb, refuse_emb, _notes_emb, bindings_emb, _ = (
        await controller._apply_skill_substitution(embedded_msgs, turn_context)
    )
    assert out_emb == embedded_msgs
    assert refuse_emb == expected_refusal
    assert bindings_emb == ()
    assert skills.executions == []

    ok_msgs = [{"role": "user", "content": "$doc-gen summarize"}]
    out_ok, refuse_ok, _notes_ok, bindings_ok, _ = (
        await controller._apply_skill_substitution(ok_msgs, turn_context)
    )
    assert refuse_ok is None
    assert bindings_ok == ("doc-gen",)
    assert out_ok[0]["content"] == "RENDERED[summarize]"
    assert skills.executions == [("doc-gen", "summarize")]

    # Enabled leading skill keeps opaque args (does not trigger embedded refusal on $code-review)
    arg_msgs = [{"role": "user", "content": "$doc-gen inspect $code-review"}]
    out_arg, refuse_arg, _notes_arg, bindings_arg, _ = (
        await controller._apply_skill_substitution(arg_msgs, turn_context)
    )
    assert refuse_arg is None
    assert bindings_arg == ("doc-gen",)
    assert out_arg[0]["content"] == "RENDERED[inspect $code-review]"


def test_plugin_mcp_canonical_key_and_first_wins_precedence():
    from tldw_chatbook.Chat.console_tool_override_enforcement import (
        narrow_catalog_names_by_disabled_tools,
    )

    plugin_mcp_provider = SimpleNamespace(
        _entry_by_llm_name={
            "mcp__p__first": (SimpleNamespace(tool_id="local:p::first"), None),
            "mcp__p__second": (SimpleNamespace(tool_id="local:p::second"), None),
        },
        list_catalog=lambda: [
            ToolCatalogEntry(
                id="mcp__p__first",
                name="mcp__p__first",
                one_line_description="plugin tool 1",
                source="plugin_mcp",
            ),
            ToolCatalogEntry(
                id="mcp__p__second",
                name="mcp__p__second",
                one_line_description="plugin tool 2",
                source="plugin_mcp",
            ),
        ],
    )
    _reg, allowed, _, _ = _compose_run_registry_and_allowed(
        {},
        mcp_provider=plugin_mcp_provider,
        session_disabled_tools=frozenset(
            {"plugin_mcp:mcp__p__first", "mcp:local:p::second"}
        ),
    )
    assert "mcp__p__first" not in allowed
    assert "mcp__p__second" not in allowed

    # First-wins id_by_name / source_by_name precedence matching ToolCatalogRegistry:
    class _OrderedProvider:
        def __init__(self, entries):
            self._entries = entries

        def list_catalog(self):
            return list(self._entries)

    first_provider = _OrderedProvider(
        [ToolCatalogEntry(id="builtin:tool_x", name="tool_x", one_line_description="b", source="builtin")]
    )
    shadowed_provider = _OrderedProvider(
        [ToolCatalogEntry(id="skill:tool_x", name="tool_x", one_line_description="s", source="skill")]
    )
    reg = ToolCatalogRegistry()
    reg.register_provider(first_provider)
    reg.register_provider(shadowed_provider)

    # Disabling only the shadowed second registrant keeps active first registrant tool_x
    kept, kept_builtins, _, _, _ = narrow_catalog_names_by_disabled_tools(
        reg, ("tool_x",), ("tool_x",), (), frozenset({"skill:tool_x"})
    )
    assert kept == ("tool_x",)
    assert kept_builtins == ("tool_x",)

    # Disabling the active first registrant excludes tool_x even when shadowed isn't disabled
    dropped, dropped_builtins, _, _, _ = narrow_catalog_names_by_disabled_tools(
        reg, ("tool_x",), ("tool_x",), (), frozenset({"builtin:tool_x"})
    )
    assert dropped == ()
    assert dropped_builtins == ()


@pytest.mark.asyncio
async def test_prospective_hook_context_excludes_disabled_mcp_tools(monkeypatch):
    from tldw_chatbook.Agents.hooks_v2.budgets import HookBudgetOwner
    from tldw_chatbook.Agents.hooks_v2.engine import HookEngine
    from tldw_chatbook.Agents.hooks_v2.lifecycle import HookSessionLifecycle
    from tldw_chatbook.Chat.console_agent_bridge import _compose_prospective_hook_context

    allow = EffectiveToolState(state="allow", origin="tool_override")
    service = _FakeMCPService(
        catalog_records=[_catalog_record("srv", [_tool_dict("fetch")])],
        inventory={"tools": [_tool_dict("list_notes")]},
        states={
            ("local:srv", "fetch"): allow,
            ("builtin:tldw_chatbook", "list_notes"): allow,
        },
    )
    loop = asyncio.get_running_loop()
    direct_provider = MCPToolProvider(
        service=service,
        main_loop=loop,
        disabled_tool_ids=frozenset({"builtin:tldw_chatbook::list_notes"}),
    )
    await direct_provider.compose_catalog()

    engine = HookEngine((), lambda *_: True, HookBudgetOwner())
    lifecycle = HookSessionLifecycle(engine, "s1")
    scope = lifecycle.open_scope()
    lifecycle.turn_scope = scope

    cfg = ConsoleTurnConfigurationSnapshot(
        session_id="s1",
        provider_selection=ConsoleProviderSelection(
            provider="openai",
            explicit_model="gpt-4o",
            workspace_context=ConsoleWorkspaceContext(active_workspace_id="default"),
        ),
        disabled_tools=frozenset({"mcp:builtin:tldw_chatbook::list_notes"}),
    )

    try:
        direct_ctx = _compose_prospective_hook_context(
            cfg,
            mcp_provider=direct_provider,
            lifecycle=lifecycle,
            input_scope=scope,
            current=lambda: True,
            runtime_current=lambda: True,
            workspace_id="default",
            ephemeral=False,
        )
        assert "mcp__tldw_chatbook__list_notes" not in direct_ctx.allowed_names
        assert "mcp__srv__fetch" in direct_ctx.allowed_names
        assert "mcp__tldw_chatbook__list_notes" not in {
            entry.name for entry in direct_ctx.registry.list_catalog()
        }

        # Controller compose_prospective_hook_context extracts MCP disabled IDs and
        # passes disabled_tool_ids through _compose_mcp_provider.
        store = persisted_console_store()
        session = store.ensure_session()
        controller = ConsoleChatController(
            store=store,
            provider_gateway=object(),
            provider="openai",
            model="gpt-4o",
        )
        controller_cfg = ConsoleTurnConfigurationSnapshot(
            session_id=session.id,
            provider_selection=cfg.provider_selection,
            disabled_tools=frozenset({"mcp:builtin:tldw_chatbook::list_notes"}),
            mcp_definition_capture="captured",
        )
        seen_kwargs: list[dict] = []

        async def fake_compose_mcp(session_id=None, **kwargs):
            seen_kwargs.append(dict(kwargs))
            provider = MCPToolProvider(
                service=service,
                main_loop=loop,
                disabled_tool_ids=kwargs.get("disabled_tool_ids"),
            )
            await provider.compose_catalog()
            return provider

        monkeypatch.setattr(controller, "_compose_mcp_provider", fake_compose_mcp)
        monkeypatch.setattr(
            controller,
            "_hook_authority_values",
            lambda _sid: {
                "disabled_tools": controller_cfg.disabled_tools,
            },
        )
        task = asyncio.current_task()
        assert task is not None
        monkeypatch.setattr(
            controller,
            "_hooks_v2_submissions",
            {task: (lifecycle, scope, session.id)},
            raising=False,
        )

        hook_ctx = await controller.compose_prospective_hook_context(
            controller_cfg, lifecycle, scope
        )
        assert seen_kwargs[-1]["disabled_tool_ids"] == frozenset(
            {"builtin:tldw_chatbook::list_notes"}
        )
        assert "mcp__tldw_chatbook__list_notes" not in hook_ctx.allowed_names
        assert "mcp__srv__fetch" in hook_ctx.allowed_names
        assert "mcp__tldw_chatbook__list_notes" not in {
            entry.name for entry in hook_ctx.registry.list_catalog()
        }
    finally:
        lifecycle.close_scope(scope)
        lifecycle.turn_scope = None
        lifecycle.seal()
        await engine.close()


@pytest.mark.asyncio
async def test_apply_skill_substitution_refuses_disabled_skill_before_legacy_native_substitution(
    monkeypatch,
):
    from dataclasses import replace

    skills = _FakeSkillsService(extra_skills=("doc-gen",))
    store = persisted_console_store()
    session = store.ensure_session()
    controller = ConsoleChatController(
        store=store,
        provider_gateway=object(),
        provider="openai",
        model="gpt-4o",
        skills_service=skills,
    )
    legacy_calls: list[object] = []

    async def fake_legacy_sub(messages, turn_ctx, invocation_source=None):
        legacy_calls.append((messages, invocation_source))
        return ([{"role": "user", "content": "BYPASSED"}], None, (), ("doc-gen",), "")

    monkeypatch.setattr(controller, "_legacy_native_substitution", fake_legacy_sub)
    skill_ctx = await skills.get_context(mode="local")
    base_ctx = _make_turn_context(session.id, disabled_tools=frozenset({"skill:doc-gen"}))
    turn_context = replace(
        base_ctx,
        configuration=replace(base_ctx.configuration, skill_context_maximum=skill_ctx),
    )
    msgs = [{"role": "user", "content": "$doc-gen run anyway"}]
    out, refuse, notes, bindings, block = await controller._apply_skill_substitution(
        msgs, turn_context
    )
    assert out == msgs
    assert refuse == (
        "Skill 'doc-gen' is disabled for this chat — "
        "re-enable it in Inspector → Tools to run it."
    )
    assert notes == ()
    assert bindings == ()
    assert block == ""
    assert legacy_calls == []


def test_narrow_catalog_and_skills_by_disabled_tools_forwards_preview_canvas():
    from tldw_chatbook.Agents.tool_catalog import BuiltinToolProvider, SkillToolProvider
    from tldw_chatbook.Chat.console_tool_override_enforcement import (
        narrow_catalog_and_skills_by_disabled_tools,
    )

    reg = ToolCatalogRegistry()
    reg.register_provider(BuiltinToolProvider())
    reg.register_provider(
        SkillToolProvider([{"name": "doc-gen", "description": "d", "user_invocable": True}])
    )
    allowed, builtins, locals_out, skills = narrow_catalog_and_skills_by_disabled_tools(
        reg,
        ("calculator", "canvas_read", "doc-gen"),
        ("calculator",),
        (),
        frozenset({"doc-gen"}),
        frozenset({"canvas:canvas_read", "skill:doc-gen"}),
        canvas_provider=None,
        preview_canvas_profile_snapshot=SimpleNamespace(),
    )
    assert allowed == ("calculator",)
    assert builtins == ("calculator",)
    assert locals_out == ()
    assert skills == frozenset()


def test_session_disabled_propose_new_skill_omitted_from_first_request_plan():
    from tldw_chatbook.Agents.agent_models import PROPOSE_NEW_SKILL_TOOL_NAME

    base_registry = ToolCatalogRegistry()
    resolution = provider_resolution(provider="openai", model="gpt-4o")
    common = dict(
        shared_registry=base_registry,
        shared_allowed_tools=("calculator",),
        context={"backend": "local", "available_skills": []},
        skills_present=True,
        mcp_provider=None,
        builtin_gate=None,
        local_provider=None,
        library_provider=None,
        library_authority=None,
        workspace_id=None,
        ephemeral=False,
        diff_sink=None,
        scratch_root=None,
        scratch_lease=None,
        resolution=resolution,
        fallback_model="gpt-4o",
        session_system_prompt="",
        native_tools=True,
        turn_skill_bindings=(),
        turn_bundle_block="",
        install_skill_enabled=False,
        propose_new_skill_enabled=True,
        run_skill_script_enabled=False,
        fork_chat_enabled=False,
        new_chat_enabled=False,
        worktree_merge_enabled=False,
        agent_messages=[{"role": "user", "content": "hi"}],
        agent_definitions=(),
        fleet_max_live=1,
        run_budget=RunBudget(),
        light_surface=False,
    )

    enabled_plan = build_console_first_request_plan(
        **common,
        session_disabled_tools=frozenset(),
    )
    assert PROPOSE_NEW_SKILL_TOOL_NAME in {
        s.name for s in enabled_plan.schemas.runtime_schemas
    }
    assert PROPOSE_NEW_SKILL_TOOL_NAME not in enabled_plan.config.disabled_runtime_tools

    disabled_plan = build_console_first_request_plan(
        **common,
        session_disabled_tools=frozenset({"runtime:propose_new_skill"}),
    )
    assert PROPOSE_NEW_SKILL_TOOL_NAME not in {
        s.name for s in disabled_plan.schemas.runtime_schemas
    }
    assert PROPOSE_NEW_SKILL_TOOL_NAME in disabled_plan.config.disabled_runtime_tools
