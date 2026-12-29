from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest

from Tests.agent_runs_owner import owned_agent_runs_db
from Tests.Agents.conftest import join_fleet_children

pytestmark = pytest.mark.bootstrap_profile
from Tests.Agents.test_agent_service import fence
from Tests.Agents.test_fleet_runtime import _wait_until, make_fleet_service
from Tests.Agents.test_session_tool_override_enforcement import (
    _FakeMCPService,
    _catalog_record,
    _tool_dict,
)
from Tests.Agents.workflow_support import make_workflow_request, plan_data
from Tests.Chat.test_automatic_provider_budget import resolution, response
from Tests.Chat.test_console_goal_dispatch import build_goal_rig
from Tests.Chat.test_goal_conversation_provisioning import (
    stores as _stores_fixture,  # noqa: F401
)
from Tests.console_provider_doubles import persisted_console_store, provider_resolution
from tldw_chatbook.Agents import agent_service as agent_service_module
from tldw_chatbook.Agents.agent_models import (
    RUN_DONE,
    SEND_TO_AGENT_TOOL_NAME,
    SPAWN_TOOL_NAME,
    TERMINAL_RUN_STATUSES,
    WAIT_AGENTS_TOOL_NAME,
    AgentConfig,
    RunBudget,
    ToolCatalogEntry,
    ToolResult,
    ToolSchema,
)
from tldw_chatbook.Agents.agent_runtime import FENCE_OPEN
from tldw_chatbook.Agents.agent_service import AgentService
from tldw_chatbook.Agents.goal_models import GoalMCPBinding, GoalToolScope
from tldw_chatbook.Agents.mcp_tool_provider import MCPToolProvider
from tldw_chatbook.Agents.plain_chat_tool_surface import (
    light_surface_allowed_tools,
    light_surface_tool_schemas,
    offered_builtin_tool_count,
)
from tldw_chatbook.Agents.tool_catalog import (
    BuiltinToolProvider,
    SkillToolProvider,
    ToolCatalogRegistry,
)
from tldw_chatbook.Agents.workflow_models import WorkflowPlan
from tldw_chatbook.Chat.chat_persistence_service import ChatPersistenceService
from tldw_chatbook.Chat.console_agent_bridge import (
    ConsoleAgentBridge,
    build_console_first_request_plan,
)
from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore
from tldw_chatbook.Chat.console_goal_runs import goal_provider_ref
from tldw_chatbook.Chat.console_project_instructions import (
    ProjectInstructionControlState,
)
from tldw_chatbook.Chat.console_provider_gateway import ConsoleProviderGateway
from tldw_chatbook.Chat.console_runtime import ConsoleRuntime
from tldw_chatbook.Chat.console_session_settings import ConsoleSessionSettings
from tldw_chatbook.Chat.console_tool_overrides import (
    ConsoleSessionToolOverrides,
    ToolOverrideReadStatus,
)
from tldw_chatbook.Chat.console_tool_surface_preview import (
    SchemaCatalog,
    ToolSurfacePlanInputs,
    light_surface_plan_inputs,
)
from tldw_chatbook.Chat.console_workflow_runs import (
    _accept_workflow_phase,
    native_workflow_qualified,
)
from tldw_chatbook.config import get_cli_setting
from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
from tldw_chatbook.DB.Workspace_DB import WorkspaceDB
from tldw_chatbook.MCP.permission_store import EffectiveToolState
from tldw_chatbook.Workspaces import LocalWorkspaceRegistryService
from tldw_chatbook.Workspaces.models import WorkspaceRuntimeBinding

stores = _stores_fixture


async def _build_mcp_provider_async() -> MCPToolProvider:
    allow = EffectiveToolState(state="allow", origin="tool_override")
    service = _FakeMCPService(
        catalog_records=[
            _catalog_record(
                "srv",
                [_tool_dict("search", "Search docs"), _tool_dict("fetch", "Fetch doc")],
            )
        ],
        states={
            ("local:srv", "search"): allow,
            ("local:srv", "fetch"): allow,
        },
    )
    provider = MCPToolProvider(
        service=service,
        main_loop=asyncio.get_running_loop(),
        builtin_raw_name_exclusions=frozenset(),
    )
    await provider.compose_catalog()
    return provider


def _build_mcp_provider(
    disabled_tool_ids: frozenset[str] = frozenset(),
) -> MCPToolProvider:
    loop = asyncio.new_event_loop()
    try:
        allow = EffectiveToolState(state="allow", origin="tool_override")
        service = _FakeMCPService(
            catalog_records=[
                _catalog_record(
                    "srv",
                    [_tool_dict("search", "Search docs"), _tool_dict("fetch", "Fetch doc")],
                )
            ],
            states={
                ("local:srv", "search"): allow,
                ("local:srv", "fetch"): allow,
            },
        )
        provider = MCPToolProvider(
            service=service,
            main_loop=loop,
            builtin_raw_name_exclusions=frozenset(),
            disabled_tool_ids=disabled_tool_ids,
        )
        loop.run_until_complete(provider.compose_catalog())
        return provider
    finally:
        loop.close()


class _FakeLocalProvider:
    names = ("fs_read", "fs_write")

    def list_catalog(self):
        return [
            ToolCatalogEntry(
                id=f"local:{name}",
                name=name,
                one_line_description=f"{name} tool",
                source="local",
            )
            for name in self.names
        ]

    def load_schema(self, tool_id):
        name = tool_id.split(":", 1)[1]
        return ToolSchema(
            id=tool_id,
            name=name,
            description=f"{name} tool",
            parameters={"type": "object", "properties": {}},
        )

    def invoke(self, tool_id, args):
        return ToolResult(ok=True, output=f"ran {tool_id}")

    def path_root_aliases(self):
        return ()


# ---------------------------------------------------------------------------
# 1. Plain-chat light surface
# ---------------------------------------------------------------------------


def test_light_surface_tool_schemas_honors_session_disabled_tools():
    base = light_surface_tool_schemas(local_tools_available=True)
    base_names = {s.name for s in base}
    assert "calculator" in base_names

    user_lib = ToolSchema(
        id="library:notes_search",
        name="notes_search",
        description="Search notes",
        parameters={},
    )
    filtered = light_surface_tool_schemas(
        user_source_schemas=(user_lib,),
        local_tools_available=True,
        disabled_tools=frozenset(
            {
                "builtin:calculator",
                "library:notes_search",
                "runtime:find_tools",
                "runtime:load_tools",
            }
        ),
    )
    filtered_names = {s.name for s in filtered}
    assert "calculator" not in filtered_names
    assert "notes_search" not in filtered_names
    assert "get_current_datetime" in filtered_names

    with pytest.raises(TypeError):
        light_surface_tool_schemas(disabled_tools="builtin:calculator")  # type: ignore[arg-type]


def test_light_surface_allowed_tools_and_offered_counts_honor_disabled_tools():
    kept = light_surface_allowed_tools(
        ("get_current_datetime", "calculator", "ask_user", "notes_search"),
        builtin_names=("get_current_datetime", "calculator"),
        local_names=("ask_user",),
        user_source_names=("notes_search",),
        disabled_tools=frozenset({"builtin:calculator", "local:ask_user"}),
    )
    assert kept == ("get_current_datetime", "notes_search")

    full_count = offered_builtin_tool_count(
        SimpleNamespace(
            light_surface_for=lambda *_a, **_kw: True,
            light_surface_local_tools_available=lambda: True,
            session_disabled_tools=lambda _sid: frozenset(),
        ),
        session_id="s1",
    )
    narrowed_count = offered_builtin_tool_count(
        SimpleNamespace(
            light_surface_for=lambda *_a, **_kw: True,
            light_surface_local_tools_available=lambda: True,
            session_disabled_tools=lambda _sid: frozenset({"builtin:calculator"}),
        ),
        session_id="s1",
    )
    assert narrowed_count == full_count - 1


# ---------------------------------------------------------------------------
# 2. Dynamic Preview & Pre-Override Memory
# ---------------------------------------------------------------------------


def test_preview_re_enabling_disabled_tool_restores_schema_immediately():
    s_read = ToolSchema(id="local:fs_read", name="fs_read", description="read", parameters={})
    s_write = ToolSchema(id="local:fs_write", name="fs_write", description="write", parameters={})
    pre_override_catalog = SchemaCatalog.from_schemas((s_read, s_write), source="local")
    inputs = ToolSurfacePlanInputs(
        catalog=pre_override_catalog,
        allowed_tools=("fs_read", "fs_write"),
        config=AgentConfig(
            model="gpt-4o",
            provider="openai",
            system_prompt="base",
            allowed_tools=("fs_read", "fs_write"),
            budget=RunBudget(max_subagents=0),
        ),
        schema_flags={
            "skill_file_enabled": False,
            "install_skill_enabled": False,
            "run_skill_script_enabled": False,
            "run_log_active": False,
        },
    )
    off = inputs.preview(
        None, native_tools=True, disabled_tools=frozenset({"local:fs_write"})
    )
    off_names = {t["function"]["name"] for t in off.tools}
    assert off_names == {"fs_read"}

    on_again = inputs.preview(None, native_tools=True, disabled_tools=frozenset())
    on_names = {t["function"]["name"] for t in on_again.tools}
    assert on_names == {"fs_read", "fs_write"}

    light_off = light_surface_plan_inputs(
        disabled_tools=frozenset({"builtin:calculator"}),
    ).preview(
        None,
        native_tools=True,
        disabled_tools=frozenset({"builtin:calculator"}),
    )
    assert "calculator" not in {t["function"]["name"] for t in light_off.tools}


def test_tool_surface_memory_retains_pre_override_catalog_across_off_on_toggles(tmp_path):
    store = persisted_console_store(db_path=tmp_path / "chat.db")
    runs_db = owned_agent_runs_db(tmp_path / "runs.db")
    try:
        session = store.create_session(session_id="s-preview", workspace_id="w1")
        initial_disabled = frozenset(
            {
                "local:fs_write",
                "builtin:calculator",
                "runtime:spawn_subagent",
                "mcp:local:srv::search",
            }
        )
        store.set_tool_overrides(
            session.id,
            ConsoleSessionToolOverrides(
                disabled_tools=initial_disabled,
                revision=1,
                read_status=ToolOverrideReadStatus.VALID,
            ),
            expected_revision=0,
        )
        bridge = ConsoleAgentBridge(
            agent_runs_db=runs_db, store=store, provider_gateway=SimpleNamespace()
        )
        res = provider_resolution(provider="openai", model="gpt-4o", context_window=128_000)
        mcp_provider = _build_mcp_provider()
        local_provider = _FakeLocalProvider()

        plan = build_console_first_request_plan(
            shared_registry=ToolCatalogRegistry(),
            shared_allowed_tools=(),
            context={},
            skills_present=False,
            mcp_provider=mcp_provider,
            builtin_gate=None,
            local_provider=local_provider,
            library_provider=None,
            library_authority=None,
            workspace_id="w1",
            ephemeral=False,
            diff_sink=None,
            scratch_root=None,
            scratch_lease=None,
            resolution=res,
            fallback_model="gpt-4o",
            session_system_prompt="base",
            native_tools=True,
            turn_skill_bindings=(),
            turn_bundle_block="",
            install_skill_enabled=False,
            run_skill_script_enabled=False,
            agent_messages=[{"role": "user", "content": "hi"}],
            session_disabled_tools=initial_disabled,
            light_surface=False,
        )
        # Live turn respects every session-disabled tool.
        assert "fs_write" not in plan.allowed_tools
        assert "calculator" not in plan.allowed_tools
        assert "mcp__srv__search" not in plan.allowed_tools
        assert "spawn_subagent" not in {s.name for s in plan.schemas.runtime_schemas}

        bridge._remember_tool_surface(session.id, plan, light_surface=False)

        # Toggle everything back ON: preview restores schemas immediately without waiting for another send!
        store.set_tool_overrides(
            session.id,
            ConsoleSessionToolOverrides(
                disabled_tools=frozenset(),
                revision=2,
                read_status=ToolOverrideReadStatus.ABSENT,
            ),
            expected_revision=1,
        )
        restored = bridge.preview_tool_surface(
            res,
            session_id=session.id,
            messages=[{"role": "user", "content": "next"}],
        )
        restored_names = {t["function"]["name"] for t in restored.tools}
        assert {
            "fs_read",
            "fs_write",
            "calculator",
            "mcp__srv__search",
            "mcp__srv__fetch",
            "spawn_subagent",
        }.issubset(restored_names)

        # Toggle an MCP tool and a local tool OFF again -> preview immediately reflects removal.
        store.set_tool_overrides(
            session.id,
            ConsoleSessionToolOverrides(
                disabled_tools=frozenset({"local:fs_write", "mcp:local:srv::search"}),
                revision=3,
                read_status=ToolOverrideReadStatus.VALID,
            ),
            expected_revision=2,
        )
        toggled_off = bridge.preview_tool_surface(
            res,
            session_id=session.id,
            messages=[{"role": "user", "content": "next"}],
        )
        toggled_off_names = {t["function"]["name"] for t in toggled_off.tools}
        assert "fs_write" not in toggled_off_names
        assert "mcp__srv__search" not in toggled_off_names
        assert {
            "fs_read",
            "mcp__srv__fetch",
            "calculator",
            "spawn_subagent",
        }.issubset(toggled_off_names)

        # Light-surface memory retains pre-override user sources + builtins across OFF -> ON.
        light_session = store.create_session(session_id="s-light-preview", workspace_id="w1")
        store.set_tool_overrides(
            light_session.id,
            ConsoleSessionToolOverrides(
                disabled_tools=frozenset({"builtin:calculator", "mcp:local:srv::search"}),
                revision=1,
                read_status=ToolOverrideReadStatus.VALID,
            ),
            expected_revision=0,
        )
        light_plan = build_console_first_request_plan(
            shared_registry=ToolCatalogRegistry(),
            shared_allowed_tools=(),
            context={},
            skills_present=False,
            mcp_provider=mcp_provider,
            builtin_gate=None,
            local_provider=local_provider,
            library_provider=None,
            library_authority=None,
            workspace_id="w1",
            ephemeral=False,
            diff_sink=None,
            scratch_root=None,
            scratch_lease=None,
            resolution=res,
            fallback_model="gpt-4o",
            session_system_prompt="base",
            native_tools=True,
            turn_skill_bindings=(),
            turn_bundle_block="",
            install_skill_enabled=False,
            run_skill_script_enabled=False,
            agent_messages=[{"role": "user", "content": "hi"}],
            session_disabled_tools=frozenset({"builtin:calculator", "mcp:local:srv::search"}),
            light_surface=True,
        )
        assert "calculator" not in light_plan.allowed_tools
        assert "mcp__srv__search" not in light_plan.allowed_tools
        bridge._remember_tool_surface(light_session.id, light_plan, light_surface=True)
        store.set_tool_overrides(
            light_session.id,
            ConsoleSessionToolOverrides(
                disabled_tools=frozenset(),
                revision=2,
                read_status=ToolOverrideReadStatus.ABSENT,
            ),
            expected_revision=1,
        )
        light_restored = bridge.preview_tool_surface(
            res,
            session_id=light_session.id,
            messages=[{"role": "user", "content": "next"}],
        )
        light_restored_names = {t["function"]["name"] for t in light_restored.tools}
        assert {"calculator", "mcp__srv__search", "mcp__srv__fetch"}.issubset(
            light_restored_names
        )

        # Send 2 omits disabled MCP tool at MCPToolProvider construction; preserve_disabled
        # carries it forward from Send 1 so re-enabling before Send 3 restores preview!
        store.set_tool_overrides(
            session.id,
            ConsoleSessionToolOverrides(
                disabled_tools=frozenset({"mcp:local:srv::search"}),
                revision=4,
                read_status=ToolOverrideReadStatus.VALID,
            ),
            expected_revision=3,
        )
        filtered_mcp = _build_mcp_provider(disabled_tool_ids=frozenset({"local:srv::search"}))
        send2_plan = build_console_first_request_plan(
            shared_registry=ToolCatalogRegistry(),
            shared_allowed_tools=(),
            context={},
            skills_present=False,
            mcp_provider=filtered_mcp,
            builtin_gate=None,
            local_provider=local_provider,
            library_provider=None,
            library_authority=None,
            workspace_id="w1",
            ephemeral=False,
            diff_sink=None,
            scratch_root=None,
            scratch_lease=None,
            resolution=res,
            fallback_model="gpt-4o",
            session_system_prompt="base",
            native_tools=True,
            turn_skill_bindings=(),
            turn_bundle_block="",
            install_skill_enabled=False,
            run_skill_script_enabled=False,
            agent_messages=[{"role": "user", "content": "hi"}],
            session_disabled_tools=frozenset({"mcp:local:srv::search"}),
            light_surface=False,
        )
        bridge._remember_tool_surface(session.id, send2_plan, light_surface=False)
        store.set_tool_overrides(
            session.id,
            ConsoleSessionToolOverrides(
                disabled_tools=frozenset(),
                revision=5,
                read_status=ToolOverrideReadStatus.ABSENT,
            ),
            expected_revision=4,
        )
        send3_preview = bridge.preview_tool_surface(
            res, session_id=session.id, messages=[{"role": "user", "content": "next"}]
        )
        send3_names = {t["function"]["name"] for t in send3_preview.tools}
        assert {"mcp__srv__search", "mcp__srv__fetch"}.issubset(send3_names)

        # Light surface Send 2 with omitted disabled MCP tool also preserves & restores:
        store.set_tool_overrides(
            light_session.id,
            ConsoleSessionToolOverrides(
                disabled_tools=frozenset({"mcp:local:srv::search"}),
                revision=3,
                read_status=ToolOverrideReadStatus.VALID,
            ),
            expected_revision=2,
        )
        light_send2 = build_console_first_request_plan(
            shared_registry=ToolCatalogRegistry(),
            shared_allowed_tools=(),
            context={},
            skills_present=False,
            mcp_provider=filtered_mcp,
            builtin_gate=None,
            local_provider=local_provider,
            library_provider=None,
            library_authority=None,
            workspace_id="w1",
            ephemeral=False,
            diff_sink=None,
            scratch_root=None,
            scratch_lease=None,
            resolution=res,
            fallback_model="gpt-4o",
            session_system_prompt="base",
            native_tools=True,
            turn_skill_bindings=(),
            turn_bundle_block="",
            install_skill_enabled=False,
            run_skill_script_enabled=False,
            agent_messages=[{"role": "user", "content": "hi"}],
            session_disabled_tools=frozenset({"mcp:local:srv::search"}),
            light_surface=True,
        )
        bridge._remember_tool_surface(light_session.id, light_send2, light_surface=True)
        store.set_tool_overrides(
            light_session.id,
            ConsoleSessionToolOverrides(
                disabled_tools=frozenset(),
                revision=4,
                read_status=ToolOverrideReadStatus.ABSENT,
            ),
            expected_revision=3,
        )
        light_send3_preview = bridge.preview_tool_surface(
            res, session_id=light_session.id, messages=[{"role": "user", "content": "next"}]
        )
        assert {
            t["function"]["name"] for t in light_send3_preview.tools
        }.issuperset({"mcp__srv__search", "mcp__srv__fetch"})

        # Pre-Send-1 shared registry preview also filters mcp:<server>::<name> dynamically:
        pre_send_session = store.create_session(session_id="s-pre-send", workspace_id="w1")
        shared_reg = ToolCatalogRegistry()
        shared_reg.register_provider(mcp_provider)
        pre_bridge = ConsoleAgentBridge(
            agent_runs_db=runs_db,
            store=store,
            provider_gateway=SimpleNamespace(),
            registry=shared_reg,
        )
        store.set_tool_overrides(
            pre_send_session.id,
            ConsoleSessionToolOverrides(
                disabled_tools=frozenset({"mcp:local:srv::search"}),
                revision=1,
                read_status=ToolOverrideReadStatus.VALID,
            ),
            expected_revision=0,
        )
        pre_off = {
            t["function"]["name"]
            for t in pre_bridge.preview_tool_surface(
                res, session_id=pre_send_session.id, messages=[{"role": "user", "content": "hi"}]
            ).tools
        }
        assert "mcp__srv__search" not in pre_off
        assert "mcp__srv__fetch" in pre_off
        store.set_tool_overrides(
            pre_send_session.id,
            ConsoleSessionToolOverrides(
                disabled_tools=frozenset(),
                revision=2,
                read_status=ToolOverrideReadStatus.ABSENT,
            ),
            expected_revision=1,
        )
        pre_on = {
            t["function"]["name"]
            for t in pre_bridge.preview_tool_surface(
                res, session_id=pre_send_session.id, messages=[{"role": "user", "content": "hi"}]
            ).tools
        }
        assert {"mcp__srv__search", "mcp__srv__fetch"}.issubset(pre_on)
    finally:
        runs_db.close()
        store.persistence.db.close_connection()


def test_shared_registry_mcp_filtered_and_remembered_when_mcp_provider_is_none(tmp_path):
    from tldw_chatbook.Chat.console_tool_surface_preview import capture_tool_surface_inputs

    store = persisted_console_store(db_path=tmp_path / "chat.db")
    runs_db = owned_agent_runs_db(tmp_path / "runs.db")
    try:
        session = store.create_session(session_id="s-shared-mcp", workspace_id="w1")
        shared_reg = ToolCatalogRegistry()
        shared_reg.register_provider(BuiltinToolProvider())
        mcp_provider = _build_mcp_provider()
        shared_reg.register_provider(mcp_provider)
        res = provider_resolution(provider="openai", model="gpt-4o", context_window=128_000)
        bridge = ConsoleAgentBridge(
            agent_runs_db=runs_db,
            store=store,
            provider_gateway=SimpleNamespace(),
            registry=shared_reg,
        )
        shared_allowed = ("get_current_datetime", "mcp__srv__search", "mcp__srv__fetch")
        disabled = frozenset({"mcp:local:srv::search"})
        store.set_tool_overrides(
            session.id,
            ConsoleSessionToolOverrides(
                disabled_tools=disabled,
                revision=1,
                read_status=ToolOverrideReadStatus.VALID,
            ),
            expected_revision=0,
        )

        # 1) fresh=False (`_compose_first_request_catalog` else branch with mcp_provider=None)
        plan = build_console_first_request_plan(
            shared_registry=shared_reg,
            shared_allowed_tools=shared_allowed,
            context={},
            skills_present=False,
            mcp_provider=None,
            builtin_gate=None,
            local_provider=None,
            library_provider=None,
            library_authority=None,
            workspace_id="w1",
            ephemeral=False,
            diff_sink=None,
            scratch_root=None,
            scratch_lease=None,
            resolution=res,
            fallback_model="gpt-4o",
            session_system_prompt="base",
            native_tools=True,
            turn_skill_bindings=(),
            turn_bundle_block="",
            install_skill_enabled=False,
            run_skill_script_enabled=False,
            agent_messages=[{"role": "user", "content": "hi"}],
            session_disabled_tools=disabled,
            light_surface=False,
        )
        assert "mcp__srv__search" not in plan.allowed_tools
        assert "mcp__srv__fetch" in plan.allowed_tools

        surface_inputs = plan.tool_surface_inputs()
        assert surface_inputs.mcp_tool_ids == {
            "mcp__srv__search": "mcp:local:srv::search",
            "mcp__srv__fetch": "mcp:local:srv::fetch",
        }
        bridge._remember_tool_surface(session.id, plan, light_surface=False)

        off_names = {
            t["function"]["name"]
            for t in bridge.preview_tool_surface(
                res, session_id=session.id, messages=[{"role": "user", "content": "next"}]
            ).tools
        }
        assert "mcp__srv__search" not in off_names
        assert "mcp__srv__fetch" in off_names

        store.set_tool_overrides(
            session.id,
            ConsoleSessionToolOverrides(
                disabled_tools=frozenset(),
                revision=2,
                read_status=ToolOverrideReadStatus.ABSENT,
            ),
            expected_revision=1,
        )
        on_names = {
            t["function"]["name"]
            for t in bridge.preview_tool_surface(
                res, session_id=session.id, messages=[{"role": "user", "content": "next"}]
            ).tools
        }
        assert {"mcp__srv__search", "mcp__srv__fetch"}.issubset(on_names)

        # 2) _catalog supplied branch with mcp_provider=None
        plan_with_catalog = build_console_first_request_plan(
            shared_registry=shared_reg,
            shared_allowed_tools=shared_allowed,
            context={},
            skills_present=False,
            mcp_provider=None,
            builtin_gate=None,
            local_provider=None,
            library_provider=None,
            library_authority=None,
            workspace_id="w1",
            ephemeral=False,
            diff_sink=None,
            scratch_root=None,
            scratch_lease=None,
            resolution=res,
            fallback_model="gpt-4o",
            session_system_prompt="base",
            native_tools=True,
            turn_skill_bindings=(),
            turn_bundle_block="",
            install_skill_enabled=False,
            run_skill_script_enabled=False,
            agent_messages=[{"role": "user", "content": "hi"}],
            session_disabled_tools=disabled,
            light_surface=False,
            _catalog=(shared_reg, shared_allowed, ("get_current_datetime",), (), frozenset()),
        )
        assert "mcp__srv__search" not in plan_with_catalog.allowed_tools
        assert "mcp__srv__fetch" in plan_with_catalog.allowed_tools

        # 3) capture_tool_surface_inputs light_surface path with mcp_provider=None
        light_inputs = capture_tool_surface_inputs(
            shared_reg,
            (),
            plan.config,
            {},
            mcp_provider=None,
            user_source_names=("mcp__srv__search", "mcp__srv__fetch"),
            user_mcp_names=("mcp__srv__search", "mcp__srv__fetch"),
            light_surface=True,
        )
        assert light_inputs.mcp_tool_ids == {
            "mcp__srv__search": "mcp:local:srv::search",
            "mcp__srv__fetch": "mcp:local:srv::fetch",
        }
    finally:
        runs_db.close()
        store.persistence.db.close_connection()


def test_plugin_mcp_source_collected_without_mcp_provider_and_empty_str_rejected():
    """plugin_mcp entries keep canonical hub IDs with mcp_provider=None; empty str fails fast."""
    from tldw_chatbook.Chat.console_tool_surface_preview import (
        capture_tool_surface_inputs,
        shared_registry_plan_inputs,
    )

    class _FakePluginMCPProvider:
        def __init__(self):
            self._entry_by_llm_name = {
                "mcp__plug__ping": (SimpleNamespace(tool_id="local:plug::ping"),),
            }

        def list_catalog(self):
            return [
                ToolCatalogEntry(
                    id="plugin_mcp:local:plug::ping",
                    name="mcp__plug__ping",
                    one_line_description="Plugin MCP ping",
                    source="plugin_mcp",
                )
            ]

        def load_schema(self, tool_id: str) -> ToolSchema:
            return ToolSchema(
                id=tool_id,
                name="mcp__plug__ping",
                description="Plugin MCP ping",
                parameters={"type": "object", "properties": {}},
            )

        def invoke(self, tool_id: str, args: dict):
            return {"ok": True}

    reg = ToolCatalogRegistry()
    reg.register_provider(_FakePluginMCPProvider())
    shared_inputs = shared_registry_plan_inputs(
        reg, ("mcp__plug__ping",), RunBudget(max_steps=4, max_model_turns=4)
    )
    assert shared_inputs.mcp_tool_ids == {"mcp__plug__ping": "mcp:local:plug::ping"}

    captured = capture_tool_surface_inputs(
        reg,
        ("mcp__plug__ping",),
        shared_inputs.config,
        {},
        mcp_provider=None,
    )
    assert captured.mcp_tool_ids == {"mcp__plug__ping": "mcp:local:plug::ping"}

    res = provider_resolution(provider="openai", model="gpt-4o", context_window=128_000)
    for bad in ("", b""):
        with pytest.raises(TypeError, match="not str or bytes"):
            captured.preview(
                res,
                native_tools=True,
                messages=[{"role": "user", "content": "hi"}],
                disabled_tools=bad,
            )


# ---------------------------------------------------------------------------
# 3. Fresh Subagent Propagation (agent_native_execution.py)
# ---------------------------------------------------------------------------


def test_fresh_skill_subagent_intersects_explicit_allowed_tools_and_inherits_disabled_runtime(
    tmp_path, monkeypatch
):
    """Explicit allowed_tools= (e.g. from SkillRunner) cannot re-admit tools disabled on parent."""
    captured_child_configs: list[AgentConfig] = []
    real_agent_config = agent_service_module.AgentConfig

    def spy_agent_config(**kwargs):
        cfg = real_agent_config(**kwargs)
        captured_child_configs.append(cfg)
        return cfg

    monkeypatch.setattr(agent_service_module, "AgentConfig", spy_agent_config)

    class _ExplicitAllowSkillRunner:
        def is_skill_tool(self, name):
            return name == "code-review"

        def run(self, name, args, spawn):
            # Explicitly requests calculator (disabled on parent) and spawn_subagent!
            return spawn(
                "skill child work",
                allowed_tools=("calculator", "get_current_datetime", SPAWN_TOOL_NAME),
            )

    reg = ToolCatalogRegistry()
    reg.register_provider(BuiltinToolProvider())
    reg.register_provider(
        SkillToolProvider(
            [
                {
                    "name": "code-review",
                    "description": "Reviews a diff.",
                    "argument_hint": "the diff",
                }
            ]
        )
    )
    script = [
        {
            "choices": [
                {
                    "message": {
                        "content": (
                            f"{FENCE_OPEN}\n"
                            + json.dumps(
                                {"name": "code-review", "arguments": {"args": "diff"}}
                            )
                            + "\n```"
                        )
                    }
                }
            ]
        },
        {"choices": [{"message": {"content": "skill child finished"}}]},
        {"choices": [{"message": {"content": "parent finished"}}]},
    ]
    db = owned_agent_runs_db(tmp_path / "runs.db", client_id="fresh-skill-subagent")
    try:
        parent_cfg = AgentConfig(
            model="test-model",
            system_prompt="parent prompt",
            # calculator was disabled by session on parent!
            allowed_tools=("get_current_datetime", "code-review", SPAWN_TOOL_NAME),
            budget=RunBudget(max_steps=20, max_model_turns=20, max_subagents=2),
            disabled_runtime_tools=frozenset({"report_to_supervisor", "search_run_log"}),
        )
        service = AgentService(
            db,
            reg,
            chat_call=lambda **_kw: script.pop(0),
            skill_runner=_ExplicitAllowSkillRunner(),
        )
        _run_id, outcome = service.run_turn(
            conversation_id="c-skill-fresh",
            messages=[{"role": "user", "content": "review"}],
            config=parent_cfg,
            api_endpoint="llama_cpp",
        )
        join_fleet_children(service)
        assert outcome.status == RUN_DONE

        child_configs = [c for c in captured_child_configs if c is not parent_cfg]
        assert len(child_configs) >= 1
        child_cfg = child_configs[0]
        assert child_cfg.allowed_tools == ("get_current_datetime",)
        assert "calculator" not in child_cfg.allowed_tools
        assert SPAWN_TOOL_NAME not in child_cfg.allowed_tools
        assert child_cfg.disabled_runtime_tools == frozenset(
            {"report_to_supervisor", "search_run_log"}
        )
    finally:
        db.close()


def test_fresh_fleet_subagent_inherits_disabled_runtime_and_refuses_calls(
    tmp_path, monkeypatch
):
    captured_child_configs: list[AgentConfig] = []
    real_agent_config = agent_service_module.AgentConfig

    def spy_agent_config(**kwargs):
        cfg = real_agent_config(**kwargs)
        captured_child_configs.append(cfg)
        return cfg

    monkeypatch.setattr(agent_service_module, "AgentConfig", spy_agent_config)

    db = owned_agent_runs_db(tmp_path / "runs.db", client_id="fresh-subagent")
    try:
        parent_cfg = AgentConfig(
            model="test-model",
            system_prompt="parent prompt",
            # calculator was disabled by session on parent!
            allowed_tools=("get_current_datetime", SPAWN_TOOL_NAME),
            budget=RunBudget(max_steps=20, max_model_turns=20, max_subagents=2),
            disabled_runtime_tools=frozenset({"report_to_supervisor", "search_run_log"}),
        )
        child_attempt_call = fence("report_to_supervisor", {"summary": "spoofed"})
        service, chat, _coordinator = make_fleet_service(
            db,
            [
                fence(SPAWN_TOOL_NAME, {"task": "child work"}),
                fence(WAIT_AGENTS_TOOL_NAME, {}),
                "parent finished",
            ],
            {"child work": [child_attempt_call, "child finished"]},
        )
        _run_id, outcome = service.run_turn(
            conversation_id="c-fresh",
            messages=[{"role": "user", "content": "delegate"}],
            config=parent_cfg,
            api_endpoint="llama_cpp",
        )
        join_fleet_children(service)
        assert outcome.status == RUN_DONE

        child_configs = [c for c in captured_child_configs if c is not parent_cfg]
        assert len(child_configs) >= 1
        child_cfg = child_configs[0]
        assert child_cfg.allowed_tools == ("get_current_datetime",)
        assert "calculator" not in child_cfg.allowed_tools
        assert SPAWN_TOOL_NAME not in child_cfg.allowed_tools
        assert child_cfg.disabled_runtime_tools == frozenset(
            {"report_to_supervisor", "search_run_log"}
        )

        # Child's first request must suppress disabled runtime tools & calculator.
        first_child_call = chat.child_calls["child work"][0]
        first_child_tool_names = {
            t["function"]["name"] for t in (first_child_call.get("tools") or ())
        }
        assert "calculator" not in first_child_tool_names
        assert "report_to_supervisor" not in first_child_tool_names
        assert "search_run_log" not in first_child_tool_names

        # Child's spoofed call to disabled runtime tool was refused (never allowed).
        second_child_call = chat.child_calls["child work"][1]
        assert "Tool result for report_to_supervisor: ERROR:" in str(
            second_child_call["messages_payload"]
        )
    finally:
        db.close()


# ---------------------------------------------------------------------------
# 4. Resumed Fleet Child Propagation (agent_run_tools.py)
# ---------------------------------------------------------------------------


def test_resumed_fleet_child_via_send_to_agent_inherits_disabled_runtime_and_allowed(
    tmp_path, monkeypatch
):
    captured_configs: list[AgentConfig] = []
    real_agent_config = agent_service_module.AgentConfig

    def spy_agent_config(**kwargs):
        cfg = real_agent_config(**kwargs)
        captured_configs.append(cfg)
        return cfg

    monkeypatch.setattr(agent_service_module, "AgentConfig", spy_agent_config)

    db = owned_agent_runs_db(tmp_path / "runs.db", client_id="resume-subagent")
    try:
        holder: dict[str, str] = {}

        def resume_call():
            return fence(
                SEND_TO_AGENT_TOOL_NAME,
                {"id": holder["handle_id"], "message": "resume now"},
            )

        service, chat, coordinator = make_fleet_service(
            db,
            [
                # Turn 1: parent allows calculator and spawns child
                fence(SPAWN_TOOL_NAME, {"task": "retained job"}),
                fence(WAIT_AGENTS_TOOL_NAME, {}),
                "turn 1 done",
                # Turn 2: parent has calculator & report_to_supervisor disabled and resumes child
                resume_call,
                fence(WAIT_AGENTS_TOOL_NAME, {}),
                "turn 2 done",
            ],
            {
                "retained job": [
                    "initial child done",
                    # On resume (Turn 2): child tries disabled report_to_supervisor
                    fence("report_to_supervisor", {"summary": "blocked report"}),
                    "resumed child done",
                ]
            },
        )

        turn1_cfg = AgentConfig(
            model="test-model",
            system_prompt="Helpful.",
            allowed_tools=("calculator", "get_current_datetime", SPAWN_TOOL_NAME),
            budget=RunBudget(max_steps=40, max_model_turns=40, max_subagents=4),
        )
        _, outcome1 = service.run_turn(
            conversation_id="c-resume",
            messages=[{"role": "user", "content": "start"}],
            config=turn1_cfg,
            api_endpoint="llama_cpp",
        )
        assert outcome1.status == RUN_DONE
        finished = next(
            h for h in coordinator.snapshot() if h.status in TERMINAL_RUN_STATUSES
        )
        holder["handle_id"] = finished.handle_id
        _wait_until(
            lambda: coordinator.get_retained(finished.handle_id) is not None,
            "child transcript never retained",
        )

        disabled_runtime = frozenset(
            {
                "report_to_supervisor",
                "read_agent_messages",
                "list_peer_agents",
                "send_to_peer",
            }
        )
        turn2_cfg = AgentConfig(
            model="test-model",
            system_prompt="Helpful.",
            allowed_tools=("get_current_datetime", SPAWN_TOOL_NAME),
            budget=RunBudget(max_steps=40, max_model_turns=40, max_subagents=4),
            disabled_runtime_tools=disabled_runtime,
        )
        _, outcome2 = service.run_turn(
            conversation_id="c-resume",
            messages=[{"role": "user", "content": "continue"}],
            config=turn2_cfg,
            api_endpoint="llama_cpp",
        )
        join_fleet_children(service)
        assert outcome2.status == RUN_DONE

        child_configs = [
            c for c in captured_configs if c not in (turn1_cfg, turn2_cfg)
        ]
        resumed_cfg = child_configs[-1]
        assert resumed_cfg.disabled_runtime_tools == disabled_runtime
        assert "calculator" not in resumed_cfg.allowed_tools
        assert resumed_cfg.allowed_tools == ("get_current_datetime",)

        resumed_calls = chat.child_calls["retained job"]
        # index 0 = turn 1 child call, index 1 = turn 2 first call, index 2 = turn 2 after refusal
        assert len(resumed_calls) == 3
        resumed_first_tools = {
            t["function"]["name"] for t in (resumed_calls[1].get("tools") or ())
        }
        assert "calculator" not in resumed_first_tools
        assert "report_to_supervisor" not in resumed_first_tools
        assert "list_peer_agents" not in resumed_first_tools
        assert "send_to_peer" not in resumed_first_tools
        assert "Tool result for report_to_supervisor: ERROR:" in str(
            resumed_calls[2]["messages_payload"]
        )
    finally:
        db.close()


# ---------------------------------------------------------------------------
# 5. Goal Iteration & ConsoleAgentReply Propagation
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_goal_iteration_propagates_session_disabled_tools_narrow_only(
    stores, monkeypatch
):
    runs, persistence, registry, req = stores
    req = req.model_copy(
        update={
            "tool_scope": GoalToolScope(
                catalog_tools=(
                    "builtin:get_current_datetime",
                    "builtin:calculator",
                ),
                runtime_tools=("find_tools", "run_skill_script"),
            )
        }
    )
    goal, store, session, _controller, coordinator, gateway, calls = build_goal_rig(
        (runs, persistence, registry, req), monkeypatch
    )
    store.set_tool_overrides(
        session.id,
        ConsoleSessionToolOverrides(
            disabled_tools=frozenset(
                {
                    "builtin:calculator",
                    "runtime:run_skill_script",
                    "mcp:local:srv::search",
                }
            ),
            revision=1,
            read_status=ToolOverrideReadStatus.VALID,
        ),
        expected_revision=0,
    )
    try:
        result = await coordinator.dispatch_once(goal.id)
        assert result.outcome is not None and result.outcome.status == "done"
        assert len(calls) == 1
        sent_tools = {t["function"]["name"] for t in (calls[0].get("tools") or ())}
        assert "get_current_datetime" in sent_tools
        assert "calculator" not in sent_tools
        assert "run_skill_script" not in sent_tools

        # Direct narrow-only check on GoalIterationAuthorization (including GoalMCPBinding):
        from tldw_chatbook.Chat import console_goal_runs as goal_runs_mod

        mcp_goal = goal.model_copy(
            update={
                "request": goal.request.model_copy(
                    update={
                        "tool_scope": GoalToolScope(
                            catalog_tools=(
                                "builtin:get_current_datetime",
                                "builtin:calculator",
                                "mcp__srv__search",
                            ),
                            runtime_tools=("find_tools", "run_skill_script"),
                            mcp_bindings=(
                                GoalMCPBinding(
                                    tool_id="mcp__srv__search",
                                    server_key="local:srv",
                                    tool_name="search",
                                    profile_sha256="a" * 64,
                                    definition_sha256="b" * 64,
                                ),
                            ),
                        )
                    }
                )
            }
        )
        direct_reg = ToolCatalogRegistry()
        direct_reg.register_provider(BuiltinToolProvider())
        direct_reg.register_provider(await _build_mcp_provider_async())
        mcp_auth = goal_runs_mod.GoalIterationAuthorization(
            coordinator,
            mcp_goal,
            SimpleNamespace(id="att-mcp", owner_id=coordinator._owner_id, session_id=session.id),
            disabled_tools=frozenset(
                {"builtin:calculator", "runtime:run_skill_script", "mcp:local:srv::search"}
            ),
            _key=goal_runs_mod._KEY,
        )
        narrowed = mcp_auth.narrow_config(
            AgentConfig(
                model="m",
                system_prompt="s",
                allowed_tools=("get_current_datetime", "calculator", "mcp__srv__search"),
                budget=RunBudget(),
            ),
            direct_reg,
        )
        assert narrowed.allowed_tools == ("get_current_datetime",)
        assert "run_skill_script" in narrowed.disabled_runtime_tools
        assert not mcp_auth.permits_runtime("run_skill_script")
        assert mcp_auth.permits_runtime("find_tools")
        assert not mcp_auth.permits_call("calculator")
        assert not mcp_auth.permits_call("mcp__srv__search")
        assert mcp_auth.permits_call("get_current_datetime")
    finally:
        await gateway.aclose()


class BuiltinToolRegistryWrapper:
    def __init__(self, inner):
        self._inner = inner

    def list_catalog(self):
        return self._inner.list_catalog() if self._inner is not None else []


@pytest.mark.asyncio
async def test_console_agent_reply_forwards_session_disabled_tools_to_bridge(
    tmp_path, monkeypatch
):
    from tldw_chatbook.Chat.chat_conversation_service import ChatConversationService
    from tldw_chatbook.Chat.console_chat_models import ConsoleMessageRole

    runs = owned_agent_runs_db(tmp_path / "runs.db")
    chat = CharactersRAGDB(tmp_path / "chat.db", "reply-t5")
    workspace_db = WorkspaceDB(tmp_path / "workspaces.db")
    registry = LocalWorkspaceRegistryService(workspace_db)
    persistence = ChatPersistenceService(chat, workspace_registry=registry)
    store = ConsoleChatStore(persistence=persistence)
    session = store.create_session(
        session_id="reply-disabled",
        workspace_id="default",
        project_instruction_state=ProjectInstructionControlState.legacy_disabled(),
    )
    store.append_message(
        session.id,
        role=ConsoleMessageRole.USER,
        content="hi",
        persist=False,
    )
    selected = resolution()
    gateway = ConsoleProviderGateway(chat_api_call_fn=lambda **_kw: response())

    async def resolve(_sel):
        return selected

    gateway.resolve_for_send = resolve
    bridge = ConsoleAgentBridge(agent_runs_db=runs, store=store, provider_gateway=gateway)
    recorded_bridge_kwargs: list[dict] = []
    real_run_reply = bridge.run_reply

    def spy_run_reply(*args, **kwargs):
        recorded_bridge_kwargs.append(dict(kwargs))
        return real_run_reply(*args, **kwargs)

    monkeypatch.setattr(bridge, "run_reply", spy_run_reply)

    runtime = ConsoleRuntime(
        SimpleNamespace(
            app_config={},
            workspace_registry_service=registry,
            chachanotes_db=chat,
            local_chat_conversation_service=ChatConversationService(chat),
        )
    )
    runtime._app.console_runtime = runtime
    runtime._chat_store = store
    runtime.set_agent_bridge(bridge)
    controller = runtime.ensure_chat_controller(
        store=store,
        provider_gateway=gateway,
        agent_bridge=bridge,
        agent_runtime_enabled=True,
    )
    from Tests.Chat.console_controller_factory import bind_app

    bind_app(controller, runtime._app)
    store.set_tool_overrides(
        session.id,
        ConsoleSessionToolOverrides(
            disabled_tools=frozenset({"builtin:calculator", "runtime:spawn_subagent"}),
            revision=1,
            read_status=ToolOverrideReadStatus.VALID,
        ),
        expected_revision=0,
    )
    snapshot = await controller.capture_turn_configuration_snapshot(session.id)
    authority = await controller._capture_turn_library_authority(session.id, snapshot)
    turn_context = controller._finalize_turn_execution_context(
        snapshot, authority, selected
    )
    try:
        assistant_msg = store.append_message(
            session.id,
            role=ConsoleMessageRole.ASSISTANT,
            content="",
            persist=False,
        )

        await controller._run_agent_reply(
            resolution=selected,
            provider_messages=[{"role": "user", "content": "hi"}],
            assistant_message_id=assistant_msg.id,
            prepare_retry=False,
            variant_mode=False,
            turn_context=turn_context,
        )
        assert len(recorded_bridge_kwargs) == 1
        assert recorded_bridge_kwargs[0]["session_disabled_tools"] == frozenset(
            {"builtin:calculator", "runtime:spawn_subagent"}
        )
    finally:
        await runtime.dispose()
        await gateway.aclose()
        runs.close()
        chat.close_connection()
        workspace_db.close()


# ---------------------------------------------------------------------------
# 6. Workflow Phase Propagation (console_workflow_preparation.py)
# ---------------------------------------------------------------------------


def _build_lightweight_workflow_host(tmp_path, monkeypatch):
    from tldw_chatbook.Chat.chat_conversation_service import ChatConversationService

    monkeypatch.setenv("TLDW_AGENTS_WORKFLOW_RUNS_ENABLED", "true")
    monkeypatch.setenv("TLDW_AGENTS_AUTOWAKE_ENABLED", "false")
    prev_local_tools = get_cli_setting("console", "local_tools_enabled", False)

    db = owned_agent_runs_db(tmp_path / "runs.db")
    chat = CharactersRAGDB(tmp_path / "chat.db", "workflow-t5")
    workspace_db = WorkspaceDB(tmp_path / "workspaces.db")
    registry = LocalWorkspaceRegistryService(workspace_db)
    registry.create_workspace(workspace_id="w", name="Workflow")
    root = tmp_path / "project"
    root.mkdir()
    (root / "source.py").write_text("original source\n")
    registry.save_runtime_binding(
        WorkspaceRuntimeBinding(
            workspace_id="w",
            binding_id="b",
            binding_kind="local-filesystem",
            label="Project",
            locator=str(root),
            status="ready",
            metadata={"access": "rw"},
        )
    )
    persistence = ChatPersistenceService(chat, workspace_registry=registry)
    store = ConsoleChatStore(persistence=persistence)
    session = store.create_session(
        session_id="wf-disabled",
        workspace_id="w",
        settings=ConsoleSessionSettings(
            provider="openai", model="gpt-4o", source="user"
        ),
        project_instruction_state=ProjectInstructionControlState.legacy_disabled(),
    )
    conversation_id = store.persist_session_if_needed(session.id)
    selected = resolution()
    gateway = ConsoleProviderGateway(chat_api_call_fn=lambda **_kw: response())

    async def resolve(_selection):
        return selected

    gateway.resolve_for_send = resolve
    bridge = ConsoleAgentBridge(agent_runs_db=db, store=store, provider_gateway=gateway)
    runtime = ConsoleRuntime(
        SimpleNamespace(
            app_config={},
            workspace_registry_service=registry,
            chachanotes_db=chat,
            local_chat_conversation_service=ChatConversationService(chat),
        )
    )
    runtime._app.console_runtime = runtime
    runtime._chat_store = store
    runtime.set_agent_bridge(bridge)
    controller = runtime.ensure_chat_controller(
        store=store,
        provider_gateway=gateway,
        agent_bridge=bridge,
        agent_runtime_enabled=True,
    )
    from Tests.Chat.console_controller_factory import bind_app

    bind_app(controller, runtime._app)
    controller._confirm_project_instruction_dispatch = lambda _notice: "proceed"
    runtime.ensure_workflow_service()
    return SimpleNamespace(
        db=db,
        chat=chat,
        workspace_db=workspace_db,
        registry=registry,
        root=root,
        store=store,
        session=session,
        conversation_id=conversation_id,
        selected=selected,
        gateway=gateway,
        bridge=bridge,
        runtime=runtime,
        controller=controller,
        prev_local_tools=prev_local_tools,
    )


@pytest.mark.asyncio
async def test_workflow_execution_propagates_session_disabled_tools_narrow_only(
    tmp_path, monkeypatch
):
    if not native_workflow_qualified():
        pytest.skip("native workflow platform qualification required")
    h = _build_lightweight_workflow_host(tmp_path, monkeypatch)
    h.store.set_tool_overrides(
        h.session.id,
        ConsoleSessionToolOverrides(
            disabled_tools=frozenset(
                {
                    "builtin:calculator",
                    "runtime:spawn_subagent",
                    "mcp:local:srv::search",
                }
            ),
            revision=1,
            read_status=ToolOverrideReadStatus.VALID,
        ),
        expected_revision=0,
    )
    mcp_compose_kwargs: list[dict] = []

    async def spy_compose_mcp(session_id_arg=None, **kwargs):
        mcp_compose_kwargs.append(dict(kwargs))
        return None

    monkeypatch.setattr(h.controller, "_compose_mcp_provider", spy_compose_mcp)

    owner_id = h.controller._fleet_wake.runtime_owner_id
    h.controller._fleet_wake.start_recovery()
    assert await h.controller._fleet_wake.wait_for_recovery()

    request = make_workflow_request(h.root).model_copy(
        update={
            "conversation_id": h.conversation_id,
            "targets": (goal_provider_ref(h.selected),),
        }
    )
    workflow = h.db.workflow_runs.create(request, launch_id="wf-disabled-start")
    data = plan_data(h.root)
    data["request"] = request.model_dump(mode="json")
    data["tools"] = ["get_current_datetime", "calculator"]
    data["phases"][0]["tasks"][0].update(
        target=request.targets[0].model_dump(mode="json"),
        allowed_tools=["get_current_datetime", "calculator"],
        instructions="Check time carefully",
        outputs=[],
        expected_checks=[],
    )
    workflow = h.db.workflow_runs.save_plan(
        workflow.id,
        WorkflowPlan.model_validate_json(json.dumps(data)),
        expected_control_revision=workflow.control_revision,
    )
    attempt = h.db.automatic_work.prepare_workflow_phase(
        workflow.id,
        revision_id=1,
        phase_id="phase-1",
        owner_id=owner_id,
        session_id=h.session.id,
        command_id="wf-approve",
    )
    phase = _accept_workflow_phase(h.controller, attempt.id, session_id=h.session.id)
    from tldw_chatbook.Chat.console_chat_controller import (
        capture_run_admitted_workspace_roots,
    )

    binding = capture_run_admitted_workspace_roots(
        session=h.session, registry=h.registry
    )[0]
    try:
        prepared = await h.bridge._prepare_workflow_reply(
            phase=phase,
            task_id="task-1",
            binding=binding,
            resolution=h.selected,
        )
        try:
            assert mcp_compose_kwargs[-1]["disabled_tool_ids"] == frozenset(
                {"local:srv::search"}
            )
            plan_cfg = prepared.native.first_request_plan.config
            assert "calculator" not in plan_cfg.allowed_tools
            assert "get_current_datetime" in plan_cfg.allowed_tools
            assert "spawn_subagent" in plan_cfg.disabled_runtime_tools

            child_cfg = prepared.authorization._native_preparation[0].kwargs["config"]
            assert child_cfg.allowed_tools == ("get_current_datetime",)
            assert "spawn_subagent" in child_cfg.disabled_runtime_tools
        finally:
            await prepared.close()
    finally:
        await h.runtime.dispose()
        await h.gateway.aclose()
        h.db.close()
        h.chat.close_connection()
        h.workspace_db.close()


def test_current_workflow_execution_local_tools_keeps_remaining_tools_when_subset_disabled(
    tmp_path,
):
    from tldw_chatbook.Agents.local_tool_provider import LocalToolProvider
    from tldw_chatbook.Agents.run_context import bind_workflow_preparation
    from tldw_chatbook.Agents.workflow_task_scope import WorkflowTaskAuthorization
    from tldw_chatbook.Chat.console_workflow_preparation import (
        _PreparedWorkflowReply,
        current_workflow_execution_local_tools,
    )

    reg = ToolCatalogRegistry()
    local_provider = LocalToolProvider(workspace_root=tmp_path)
    reg.register_provider(BuiltinToolProvider())
    reg.register_provider(local_provider)

    prepared = object.__new__(_PreparedWorkflowReply)
    auth = object.__new__(WorkflowTaskAuthorization)
    phase = SimpleNamespace(_task_scopes={"task-1": auth})
    prepared.runtime = SimpleNamespace(_workflow_preparations={prepared})
    prepared.phase = phase
    prepared.task_id = "task-1"
    prepared.authorization = auth
    prepared.configuration = SimpleNamespace(
        disabled_tools=frozenset({"builtin:calculator", "local:fs_write"})
    )
    prepared.local_providers = {
        local_provider: ([("fs_read", None), ("fs_write", None)], (), ())
    }
    prepared.borrow_preparation = lambda *_args: None
    prepared.check = lambda *_args: None

    object.__setattr__(auth, "registry", reg)
    object.__setattr__(auth, "phase", phase)
    object.__setattr__(
        auth,
        "task",
        SimpleNamespace(
            allowed_tools=("fs_read", "fs_write", "calculator"),
            execution_mode="scoped",
        ),
    )
    object.__setattr__(
        auth,
        "_owners",
        (
            (
                "fs_read",
                "local:fs_read",
                local_provider,
                local_provider.load_schema("local:fs_read"),
            ),
            (
                "fs_write",
                "local:fs_write",
                local_provider,
                local_provider.load_schema("local:fs_write"),
            ),
        ),
    )

    with bind_workflow_preparation(prepared):
        kept = current_workflow_execution_local_tools(reg, ("fs_read",), local_provider)
        assert kept == ("fs_read",)
        # Without calculator disabled, mismatched allowed=('fs_read',) still refuses fail-closed:
        prepared.configuration = SimpleNamespace(disabled_tools=frozenset())
        assert (
            current_workflow_execution_local_tools(reg, ("fs_read",), local_provider)
            == ()
        )


@pytest.mark.asyncio
async def test_workflow_planning_propagates_session_disabled_tools_narrow_only(
    tmp_path, monkeypatch
):
    if not native_workflow_qualified():
        pytest.skip("native workflow platform qualification required")
    h = _build_lightweight_workflow_host(tmp_path, monkeypatch)
    h.store.set_tool_overrides(
        h.session.id,
        ConsoleSessionToolOverrides(
            disabled_tools=frozenset(
                {
                    "builtin:calculator",
                    "raw_shell:shell_exec",
                }
            ),
            revision=1,
            read_status=ToolOverrideReadStatus.VALID,
        ),
        expected_revision=0,
    )
    h.controller._fleet_wake.start_recovery()
    assert await h.controller._fleet_wake.wait_for_recovery()
    request = make_workflow_request(h.root).model_copy(
        update={
            "conversation_id": h.conversation_id,
            "targets": (goal_provider_ref(h.selected),),
        }
    )
    from tldw_chatbook.Chat.console_chat_controller import (
        capture_run_admitted_workspace_roots,
    )
    from tldw_chatbook.Chat.console_workflow_preparation import (
        prepare_workflow_planning,
    )

    binding = capture_run_admitted_workspace_roots(
        session=h.session, registry=h.registry
    )[0]
    try:
        prepared = await prepare_workflow_planning(
            h.controller,
            session_id=h.session.id,
            binding=binding,
            command_id="wf-plan-disabled",
            objective=request.objective,
            policy=request.policy,
            _request=request,
        )
        try:
            plan_cfg = prepared.native.first_request_plan.config
            assert "calculator" not in plan_cfg.allowed_tools
            assert "get_current_datetime" in plan_cfg.allowed_tools
            assert "calculator" not in prepared.authorization.allowed
            seed = next(
                row["content"]
                for row in prepared.native.first_request_plan.messages
                if str(row.get("content", "")).startswith(
                    "Produce exactly one strict JSON WorkflowPlan"
                )
            )
            contract = json.loads(seed.split("\n", 1)[1])["workflow_planning"]
            assert "calculator" not in contract["prospective_native_tools"]
            assert "shell_exec" not in contract["prospective_native_tools"]
            assert "get_current_datetime" in contract["prospective_native_tools"]
        finally:
            await prepared.close()
    finally:
        await h.runtime.dispose()
        await h.gateway.aclose()
        h.db.close()
        h.chat.close_connection()
        h.workspace_db.close()


def test_plain_chat_surface_rejects_non_canonical_disabled_keys():
    user_lib = ToolSchema(
        id="library:notes_search",
        name="notes_search",
        description="Search notes",
        parameters={},
    )
    invalid_keys = frozenset(
        {
            "calculator",
            "ask_user",
            "notes_search",
            "builtin:calc ulator",
            "builtin:calculator\n",
            "builtin:calculator\x00",
            "mcp:srv",
            ":calculator",
            "unknown:calculator",
            "runtime:spawn_subagent",
            "builtin:get_current_datetime",
        }
    )
    kept = light_surface_allowed_tools(
        ("get_current_datetime", "calculator", "ask_user", "notes_search"),
        builtin_names=("get_current_datetime", "calculator"),
        local_names=("ask_user",),
        user_source_names=("notes_search",),
        disabled_tools=invalid_keys,
    )
    assert kept == ("calculator", "ask_user", "notes_search")

    schemas = light_surface_tool_schemas(
        user_source_schemas=(user_lib,),
        local_tools_available=True,
        disabled_tools=invalid_keys,
    )
    names = {schema.name for schema in schemas}
    assert {"calculator", "ask_user", "notes_search"}.issubset(names)
    assert "get_current_datetime" not in names
