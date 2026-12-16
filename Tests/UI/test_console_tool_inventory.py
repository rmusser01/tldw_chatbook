from __future__ import annotations

import asyncio
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
import threading

import pytest

from tldw_chatbook.Backup_Recovery.bootstrap import RecoveryRequired
from tldw_chatbook.Chat.console_tool_inventory import (
    CORRUPT_OVERRIDES_WARNING,
    ConsoleToolGroup,
    ConsoleToolInventorySnapshot,
    ConsoleToolItem,
    ToolLockReason,
    apply_overrides_to_snapshot,
    build_console_tool_inventory,
    estimate_tool_schema_tokens,
    format_mcp_server_group_title,
    gather_console_tool_inventory,
)
from tldw_chatbook.Chat.console_tool_overrides import (
    ConsoleSessionToolOverrides,
    ToolOverrideReadStatus,
    is_valid_canonical_tool_id,
)
from tldw_chatbook.MCP.permission_store import (
    BUILTIN_TOOL_SERVER_KEY,
    resolve_effective_state,
)
from tldw_chatbook.MCP.readiness import BUILTIN_SERVER_KEY
from tldw_chatbook.UI.Console_Modules.tools_inspector import (
    ConsoleToolsInspectorController,
)

# Collection-bound config admission (origin/dev TASK-41633): keep the bootstrap profile.
pytestmark = pytest.mark.bootstrap_profile


def _item(
    canonical_id: str,
    *,
    lock_reason: ToolLockReason | None = None,
    session_disabled: bool = False,
    is_plumbing: bool = False,
) -> ConsoleToolItem:
    return ConsoleToolItem(
        canonical_id=canonical_id,
        display_name=canonical_id.split(":")[-1],
        group_id="local",
        source_label="Local",
        session_disabled=session_disabled,
        lock_reason=lock_reason,
        lock_detail="Read-only binding" if lock_reason else None,
        settings_editable=False,
        is_plumbing=is_plumbing,
        permission_verdict="ask",
        permission_origin="default",
        risk_tags=("mutates",),
        admitted_roots=("repo",),
        description="Write a file",
        input_schema={"type": "object", "properties": {"path": {"type": "string"}}},
    )


def test_orthogonal_lock_and_session_disabled_plus_optimistic_apply():
    snap = ConsoleToolInventorySnapshot(
        status="ready",
        surface_banner="Local: repo (ro) · Full",
        groups=(
            ConsoleToolGroup(
                group_id="local",
                title="Workspace / Local",
                items=(
                    _item("local:fs_read"),
                    _item("local:fs_write", lock_reason=ToolLockReason.READ_ONLY_BINDING),
                    _item("runtime:find_tools", is_plumbing=True),
                ),
            ),
        ),
        active_count=1,
        toggleable_count=1,
        override_count=0,
        stale_override_count=0,
        override_read_status=ToolOverrideReadStatus.ABSENT,
    )
    overrides = ConsoleSessionToolOverrides(
        disabled_tools=frozenset({"local:fs_read", "local:fs_write", "mcp:gone::tool"}),
        revision=1,
        read_status=ToolOverrideReadStatus.VALID,
    )
    updated = apply_overrides_to_snapshot(snap, overrides)
    items = {i.canonical_id: i for i in updated.groups[0].items}
    assert items["local:fs_read"].availability == "disabled_by_session"
    assert items["local:fs_write"].availability == "locked"
    assert items["local:fs_write"].session_disabled is True  # orthogonal, not hidden!
    assert items["runtime:find_tools"].availability == "plumbing"
    assert updated.active_count == 0
    assert updated.toggleable_count == 1
    assert updated.override_count == 3
    assert updated.stale_override_count == 1


def test_builtin_mcp_server_label_and_on_demand_token_estimate():
    assert format_mcp_server_group_title(BUILTIN_SERVER_KEY) == "MCP — Built-in Server"
    assert format_mcp_server_group_title("local:image-mcp") == "MCP — image-mcp"
    tokens, estimated = estimate_tool_schema_tokens(_item("local:fs_write"))
    assert tokens > 0
    assert estimated is True

    exact, exact_estimated = estimate_tool_schema_tokens(
        _item("local:fs_write"),
        tokenizer_fn=lambda text: len(text),
    )
    assert exact > 0
    assert exact_estimated is False

    def _boom(_text: str) -> int:
        raise RuntimeError("tokenizer offline")

    fallback, fallback_estimated = estimate_tool_schema_tokens(
        _item("local:fs_write"),
        tokenizer_fn=_boom,
    )
    assert fallback == tokens
    assert fallback_estimated is True


def test_controller_does_no_io_while_collapsed_and_drops_stale_landings():
    dispatched: list[int] = []
    landed: list[ConsoleToolInventorySnapshot] = []
    open_flag = [False]

    ctrl = ConsoleToolsInspectorController(
        is_visible=lambda: open_flag[0],
        dispatch_gather=lambda token: dispatched.append(token),
        on_snapshot=lambda snap: landed.append(snap),
    )
    ctrl.request_refresh(reason="session_changed")
    assert dispatched == []  # lazy while collapsed

    open_flag[0] = True
    ctrl.request_refresh(reason="section_opened")
    ctrl.request_refresh(reason="workspace_changed")
    assert len(dispatched) == 2

    stale_snap = ConsoleToolInventorySnapshot(status="ready", surface_banner="stale")
    fresh_snap = ConsoleToolInventorySnapshot(status="ready", surface_banner="fresh")
    ctrl.land_gather(dispatched[0], stale_snap)
    assert landed == []  # stale dropped
    ctrl.land_gather(dispatched[1], fresh_snap)
    assert [s.surface_banner for s in landed] == ["fresh"]


@dataclass
class _FakeLifetime:
    entered: int = 0
    closed: bool = False

    @contextmanager
    def operation(self):
        if self.closed:
            raise RecoveryRequired("runtime_producer_paused")
        self.entered += 1
        yield


@dataclass
class _FakeLocalService:
    external_servers: list[dict] = field(default_factory=list)
    builtin_inventory: dict | None = None
    raise_on_external: Exception | None = None
    raise_on_inventory: Exception | None = None

    def get_external_servers(self) -> list[dict]:
        if self.raise_on_external is not None:
            raise self.raise_on_external
        return list(self.external_servers)

    def get_inventory(self) -> dict:
        if self.raise_on_inventory is not None:
            raise self.raise_on_inventory
        if self.builtin_inventory is None:
            return {"tools": []}
        return dict(self.builtin_inventory)


class _FakePermissionStore:
    def __init__(self, payload: dict | None = None) -> None:
        self._payload = dict(payload or {})

    def load(self) -> dict:
        return dict(self._payload)


class _FakeMCPService:
    def __init__(
        self,
        *,
        kill_switch: bool = False,
        permission_payload: dict | None = None,
        external_servers: list[dict] | None = None,
        builtin_inventory: dict | None = None,
        closed_lifetime: bool = False,
        raise_on_external: Exception | None = None,
    ) -> None:
        self._kill_switch = kill_switch
        self._producer_lifetime = _FakeLifetime(closed=closed_lifetime)
        self._permission_store = _FakePermissionStore(permission_payload)
        self.catalog_thread_ids: list[int] = []
        self.local_service = _FakeLocalService(
            external_servers=list(external_servers or []),
            builtin_inventory=builtin_inventory,
            raise_on_external=raise_on_external,
        )

    @property
    def permission_store(self) -> _FakePermissionStore:
        return self._permission_store

    def get_kill_switch(self) -> bool:
        return self._kill_switch

    def effective_tool_states(self, tools, *, profile_id: str = "default"):
        payload = self._permission_store.load()
        return {
            (tool.server_key, tool.name): resolve_effective_state(
                payload, tool, profile_id=profile_id
            )
            for tool in tools
        }

    async def local_external_catalog(self) -> list[dict]:
        self.catalog_thread_ids.append(threading.get_ident())
        with self._producer_lifetime.operation():
            return self.local_service.get_external_servers()


def _base_tools_cfg(**overrides: object) -> dict[str, object]:
    cfg: dict[str, object] = {
        "full_agent_tools_enabled": True,
        "read_file_enabled": True,
        "list_directory_enabled": True,
        "write_file_enabled": True,
        "create_note_enabled": True,
        "update_note_enabled": True,
        "glob_files_enabled": True,
        "grep_files_enabled": True,
        "expand_document_enabled": True,
        "web_deep_search_enabled": True,
        "ask_user_enabled": True,
        "character_tools_enabled": True,
        "code_review_enabled": True,
    }
    cfg.update(overrides)
    return cfg


def _items_by_id(snapshot: ConsoleToolInventorySnapshot) -> dict[str, ConsoleToolItem]:
    return {
        item.canonical_id: item
        for group in snapshot.groups
        for item in group.items
    }


def test_build_inventory_groups_order_mcp_disconnected_shadowed_and_lifetime():
    service = _FakeMCPService(
        external_servers=[
            {
                "profile_id": "docs",
                "is_connected": False,
                "discovery_snapshot": None,
            },
            {
                "profile_id": "image-mcp",
                "is_connected": False,
                "discovery_snapshot": {
                    "tools": [
                        {
                            "name": "gen_img",
                            "description": "Generate an image",
                            "inputSchema": {"type": "object", "properties": {}},
                        }
                    ]
                },
            },
        ],
        builtin_inventory={
            "tools": [
                {
                    "name": "search_notes",  # in CONSOLE_MCP_BUILTIN_RAW_NAME_EXCLUSIONS
                    "description": "Shadowed built-in",
                    "inputSchema": {"type": "object", "properties": {}},
                },
                {
                    "name": "ping_hub",
                    "description": "Ping the hub",
                    "inputSchema": {"type": "object", "properties": {}},
                },
            ]
        },
    )

    snap = build_console_tool_inventory(
        unified_mcp_service=service,
        tools_config=_base_tools_cfg(),
        console_config={"local_tools_enabled": True, "direct_library_tools": True},
        admitted_roots=("repo",),
        any_write_binding=True,
        skills_context={
            "available_skills": [{"name": "my-skill", "description": "Does a thing"}],
            "blocked_skills": [],
        },
        overrides=ConsoleSessionToolOverrides(
            disabled_tools=frozenset({"skill:my-skill"}),
            revision=2,
            read_status=ToolOverrideReadStatus.VALID,
        ),
    )

    assert service._producer_lifetime.entered >= 1
    assert snap.status == "ready"
    titles = [group.title for group in snap.groups]
    assert titles[:4] == [
        "Workspace / Local",
        "Builtin & App",
        "Agent / Runtime",
        "Skills",
    ]
    assert "MCP — Built-in Server" in titles
    assert "MCP — docs" in titles
    assert "MCP — image-mcp" in titles

    by_group_title = {group.title: group for group in snap.groups}
    assert (
        by_group_title["MCP — docs"].empty_notice
        == "Not connected — connect in Settings → Tools & MCP"
    )
    assert by_group_title["MCP — docs"].items == ()

    items = _items_by_id(snap)
    assert items["skill:my-skill"].availability == "disabled_by_session"
    assert items["runtime:find_tools"].availability == "plumbing"
    assert items["runtime:load_tools"].availability == "plumbing"
    assert (
        items[f"mcp:{BUILTIN_SERVER_KEY}::search_notes"].lock_reason
        is ToolLockReason.SHADOWED_BY_PROVIDER
    )
    assert items[f"mcp:{BUILTIN_SERVER_KEY}::ping_hub"].availability == "enabled"
    assert (
        items["mcp:local:image-mcp::gen_img"].lock_reason
        is ToolLockReason.MCP_DISCONNECTED
    )


def test_build_inventory_omits_empty_skills_and_degrades_on_partial_failure():
    closed_service = _FakeMCPService(closed_lifetime=True)
    snap = build_console_tool_inventory(
        unified_mcp_service=closed_service,
        tools_config=_base_tools_cfg(),
        console_config={"local_tools_enabled": True},
        admitted_roots=("repo",),
        any_write_binding=True,
        skills_context={"available_skills": [], "blocked_skills": []},
    )
    assert snap.status == "partial"
    titles = [group.title for group in snap.groups]
    assert "Skills" not in titles
    mcp_groups = [group for group in snap.groups if group.group_id.startswith("mcp")]
    assert mcp_groups
    assert all(group.degraded_notice == "Unavailable — retry" for group in mcp_groups)
    # Local and builtin tools still project cleanly
    items = _items_by_id(snap)
    assert items["local:fs_read"].availability == "enabled"
    assert items["builtin:calculator"].availability == "enabled"


def test_lock_reasons_agent_off_ephemeral_kill_switch_roots_ro_shell_and_light():
    # 1. AGENT_TOOLS_DISABLED locks every non-plumbing tool; plumbing stays plumbing.
    off_snap = build_console_tool_inventory(
        agent_tools_enabled=False,
        tools_config=_base_tools_cfg(),
        admitted_roots=("repo",),
        any_write_binding=True,
    )
    assert "Agent tools off" in off_snap.surface_banner
    off_items = _items_by_id(off_snap)
    assert off_items["runtime:find_tools"].availability == "plumbing"
    assert off_items["runtime:load_tools"].availability == "plumbing"
    assert off_items["builtin:calculator"].lock_reason is ToolLockReason.AGENT_TOOLS_DISABLED
    assert off_items["local:fs_read"].lock_reason is ToolLockReason.AGENT_TOOLS_DISABLED
    assert off_items["runtime:spawn_subagent"].lock_reason is ToolLockReason.AGENT_TOOLS_DISABLED

    # 2. EPHEMERAL_SESSION locks write_file/create_note/update_note, local, raw_shell, virtual_cli, code_review, skills, profile, archive_recovery.
    eph_snap = build_console_tool_inventory(
        ephemeral=True,
        tools_config=_base_tools_cfg(),
        admitted_roots=("repo",),
        any_write_binding=True,
        raw_shell_permitted=True,
        raw_shell_armed=True,
        skills_context={"available_skills": [{"name": "helper", "description": "x"}]},
    )
    eph_items = _items_by_id(eph_snap)
    assert eph_items["builtin:write_file"].lock_reason is ToolLockReason.EPHEMERAL_SESSION
    assert eph_items["builtin:create_note"].lock_reason is ToolLockReason.EPHEMERAL_SESSION
    assert eph_items["builtin:read_file"].availability == "enabled"
    assert eph_items["local:fs_read"].lock_reason is ToolLockReason.EPHEMERAL_SESSION
    assert eph_items["local:ask_user"].lock_reason is ToolLockReason.EPHEMERAL_SESSION
    assert eph_items["raw_shell:shell_exec"].lock_reason is ToolLockReason.EPHEMERAL_SESSION
    assert eph_items["virtual_cli:virtual_cli"].lock_reason is ToolLockReason.EPHEMERAL_SESSION
    assert eph_items["code_review:code_review_guide"].lock_reason is ToolLockReason.EPHEMERAL_SESSION
    assert eph_items["code_review:code_review_prepare"].lock_reason is ToolLockReason.EPHEMERAL_SESSION
    assert eph_items["code_review:code_review_read"].lock_reason is ToolLockReason.EPHEMERAL_SESSION
    assert eph_items["code_review:code_review_submit"].lock_reason is ToolLockReason.EPHEMERAL_SESSION
    assert eph_items["code_review:code_review_release"].lock_reason is ToolLockReason.EPHEMERAL_SESSION
    assert eph_items["skill:helper"].lock_reason is ToolLockReason.EPHEMERAL_SESSION
    assert eph_items["personal-context:profile_search"].lock_reason is ToolLockReason.EPHEMERAL_SESSION
    assert eph_items["archive_recovery:search_archived_conversations"].lock_reason is ToolLockReason.EPHEMERAL_SESSION
    assert eph_items["library:library_search_notes"].availability == "enabled"
    assert eph_items["canvas:canvas_list"].availability == "enabled"

    # 3. KILL_SWITCH locks local, raw_shell, virtual_cli, personal-context, mcp.
    ks_service = _FakeMCPService(
        kill_switch=True,
        external_servers=[
            {
                "profile_id": "srv",
                "is_connected": True,
                "discovery_snapshot": {"tools": [{"name": "ping", "description": "p"}]},
            }
        ],
    )
    ks_snap = build_console_tool_inventory(
        unified_mcp_service=ks_service,
        tools_config=_base_tools_cfg(),
        admitted_roots=("repo",),
        any_write_binding=True,
        raw_shell_permitted=True,
        raw_shell_armed=True,
    )
    ks_items = _items_by_id(ks_snap)
    assert ks_items["local:fs_read"].lock_reason is ToolLockReason.KILL_SWITCH
    assert ks_items["raw_shell:shell_exec"].lock_reason is ToolLockReason.KILL_SWITCH
    assert ks_items["virtual_cli:virtual_cli"].lock_reason is ToolLockReason.KILL_SWITCH
    assert ks_items["mcp:local:srv::ping"].lock_reason is ToolLockReason.KILL_SWITCH
    assert ks_items["builtin:calculator"].availability == "enabled"

    # 4. NO_ADMITTED_ROOTS and READ_ONLY_BINDING and SHELL_NOT_ARMED.
    no_roots = build_console_tool_inventory(
        tools_config=_base_tools_cfg(),
        admitted_roots=(),
        raw_shell_permitted=True,
        raw_shell_armed=False,
    )
    no_roots_items = _items_by_id(no_roots)
    assert no_roots_items["local:fs_read"].lock_reason is ToolLockReason.NO_ADMITTED_ROOTS
    assert no_roots_items["local:fs_write"].lock_reason is ToolLockReason.NO_ADMITTED_ROOTS
    assert no_roots_items["virtual_cli:virtual_cli"].lock_reason is ToolLockReason.NO_ADMITTED_ROOTS
    assert no_roots_items["raw_shell:shell_exec"].lock_reason is ToolLockReason.SHELL_NOT_ARMED
    assert no_roots_items["local:web_search"].availability == "enabled"

    ro_snap = build_console_tool_inventory(
        tools_config=_base_tools_cfg(),
        admitted_roots=("repo",),
        any_write_binding=False,
    )
    ro_items = _items_by_id(ro_snap)
    assert ro_items["local:fs_read"].availability == "enabled"
    assert ro_items["local:fs_write"].lock_reason is ToolLockReason.READ_ONLY_BINDING
    assert "Local: repo (ro) · Full" == ro_snap.surface_banner

    # 5. LIGHT_SURFACE locks workspace/virtual_cli/skills/runtime/builtin-mcp but keeps light set & armed shell & user MCP.
    user_mcp = _FakeMCPService(
        external_servers=[
            {
                "profile_id": "srv",
                "is_connected": True,
                "discovery_snapshot": {"tools": [{"name": "ping", "description": "p"}]},
            }
        ],
        builtin_inventory={
            "tools": [{"name": "ping_hub", "description": "Ping"}]
        },
    )
    light_snap = build_console_tool_inventory(
        unified_mcp_service=user_mcp,
        tools_config=_base_tools_cfg(full_agent_tools_enabled=False),
        admitted_roots=("repo",),
        any_write_binding=True,
        raw_shell_permitted=True,
        raw_shell_armed=True,
        skills_context={"available_skills": [{"name": "helper", "description": "x"}]},
    )
    light_items = _items_by_id(light_snap)
    assert light_items["builtin:calculator"].availability == "enabled"
    assert light_items["local:ask_user"].availability == "enabled"
    assert light_items["local:web_deep_search"].availability == "enabled"
    assert light_items["raw_shell:shell_exec"].availability == "enabled"
    assert light_items["mcp:local:srv::ping"].availability == "enabled"
    assert light_items[f"mcp:{BUILTIN_SERVER_KEY}::ping_hub"].lock_reason is ToolLockReason.LIGHT_SURFACE
    assert light_items["local:fs_read"].lock_reason is ToolLockReason.LIGHT_SURFACE
    assert light_items["runtime:spawn_subagent"].lock_reason is ToolLockReason.LIGHT_SURFACE
    assert light_items["skill:helper"].lock_reason is ToolLockReason.LIGHT_SURFACE


def test_lock_reasons_config_gate_permission_deny_and_persona_policy():
    service = _FakeMCPService(
        permission_payload={
            "profiles": {
                "default": {
                    "servers": {
                        BUILTIN_TOOL_SERVER_KEY: {
                            "tools": {"read_file": {"state": "deny"}},
                        },
                        "local:__local__": {
                            "tools": {
                                "fs_write": {"state": "deny"},
                                "shell_exec": {"state": "allow"},  # clamped to ask for raw shell
                            },
                        },
                    }
                }
            }
        }
    )
    snap = build_console_tool_inventory(
        unified_mcp_service=service,
        tools_config=_base_tools_cfg(write_file_enabled=False),
        admitted_roots=("repo",),
        any_write_binding=True,
        raw_shell_permitted=True,
        raw_shell_armed=True,
        persona_policy_rules=(
            {"rule_kind": "mcp_tool", "rule_name": "fs_edit", "allowed": False},
            {"rule_kind": "mcp_tool", "rule_name": "calculator", "allowed": True, "require_confirmation": True},
            {"rule_kind": "skill", "rule_name": "blocked-skill", "allowed": False},
        ),
        skills_context={
            "available_skills": [{"name": "blocked-skill", "description": "Blocked"}]
        },
    )
    items = _items_by_id(snap)
    assert items["builtin:write_file"].lock_reason is ToolLockReason.CONFIG_GATE_OFF
    assert items["builtin:read_file"].lock_reason is ToolLockReason.PERMISSION_DENY
    assert items["local:fs_write"].lock_reason is ToolLockReason.PERMISSION_DENY
    assert items["raw_shell:shell_exec"].permission_verdict == "ask"
    assert items["local:fs_edit"].lock_reason is ToolLockReason.PERSONA_POLICY_DENY
    assert items["skill:blocked-skill"].lock_reason is ToolLockReason.PERSONA_POLICY_DENY
    assert items["builtin:calculator"].permission_verdict == "ask"
    assert items["builtin:calculator"].permission_origin == "persona_policy"


def test_gather_console_tool_inventory_runs_off_loop_with_preparation_reads(
    monkeypatch,
):
    from tldw_chatbook.MCP import console_snapshot

    class _FakeSkillsScope:
        def __init__(self) -> None:
            self.called = 0
            self.thread_ids: list[int] = []

        async def get_context(self, *, mode: str = "local"):
            assert mode == "local"
            self.called += 1
            self.thread_ids.append(threading.get_ident())
            return {"available_skills": [{"name": "s1", "description": "Skill one"}]}

    async def _run() -> None:
        caller_tid = threading.get_ident()
        reads: set = set()
        service = _FakeMCPService(
            external_servers=[
                {
                    "profile_id": "srv",
                    "is_connected": True,
                    "discovery_snapshot": {
                        "tools": [{"name": "ping", "description": "Ping"}]
                    },
                }
            ]
        )
        skills_scope = _FakeSkillsScope()
        snap = await gather_console_tool_inventory(
            unified_mcp_service=service,
            skills_scope_service=skills_scope,
            preparation_reads=reads,
            creator=object(),
            session_id="sess-1",
            tools_config=_base_tools_cfg(),
            admitted_roots=("repo",),
            any_write_binding=True,
        )
        assert reads == set()
        assert skills_scope.called == 1
        assert len(skills_scope.thread_ids) == 1
        assert skills_scope.thread_ids[0] != caller_tid
        assert len(service.catalog_thread_ids) == 1
        assert service.catalog_thread_ids[0] != caller_tid
        assert service._producer_lifetime.entered >= 1
        items = _items_by_id(snap)
        assert items["skill:s1"].availability == "enabled"
        assert items["mcp:local:srv::ping"].availability == "enabled"

    asyncio.run(_run())

    # Stock MCP source-capture guard (_CapturedSources + require_current):
    # (a) Healthy stock path uses captured permission/inventory/catalog readers off-loop.
    # (b) Swap detected by require_current degrades only MCP cleanly.
    fail_on_call: list[int] = [999_999]

    class _FakeCaptured:
        def __init__(self, svc, *, capture_catalog: bool = False) -> None:
            self.service = svc
            self.capture_catalog = capture_catalog
            self.catalog_callback = svc.local_external_catalog
            self.log_owner = lambda: None
            self.require_calls = 0
            self.thread_ids: list[int] = []
            self.used_reads: list[str] = []

        def require_current(self) -> None:
            self.require_calls += 1
            if self.require_calls >= fail_on_call[0]:
                raise RecoveryRequired("mcp_source_selection_changed")

        def read_permission_payload(self):
            self.thread_ids.append(threading.get_ident())
            self.used_reads.append("permission")
            return self.service.permission_store.load()

        def inventory_reader(self):
            self.thread_ids.append(threading.get_ident())
            self.used_reads.append("inventory")
            return self.service.local_service.get_inventory()

        def permission_call(self, fn):
            self.thread_ids.append(threading.get_ident())
            self.used_reads.append("permission_call")
            return fn(self.service.permission_store)

        def effective_reader(
            self,
            tools,
            *,
            profile_id: str = "default",
            _captured_permission_store=None,
            _captured_execution_log=None,
        ):
            del _captured_permission_store, _captured_execution_log
            return self.service.effective_tool_states(tools, profile_id=profile_id)

    captured_instances: list[_FakeCaptured] = []

    def _capture_factory(svc, *, capture_catalog: bool = False):
        inst = _FakeCaptured(svc, capture_catalog=capture_catalog)
        captured_instances.append(inst)
        return inst

    monkeypatch.setattr(
        console_snapshot, "standard_console_catalog_sources", lambda _svc: True
    )
    monkeypatch.setattr(console_snapshot, "_CapturedSources", _capture_factory)

    async def _run_captured_ok() -> None:
        caller_tid = threading.get_ident()
        reads: set = set()
        service = _FakeMCPService(
            external_servers=[
                {
                    "profile_id": "srv",
                    "is_connected": True,
                    "discovery_snapshot": {
                        "tools": [{"name": "ping", "description": "Ping"}]
                    },
                }
            ]
        )
        skills_scope = _FakeSkillsScope()
        snap = await gather_console_tool_inventory(
            unified_mcp_service=service,
            skills_scope_service=skills_scope,
            preparation_reads=reads,
            creator=object(),
            session_id="sess-captured-ok",
            tools_config=_base_tools_cfg(),
            admitted_roots=("repo",),
            any_write_binding=True,
        )
        assert snap.status == "ready"
        assert len(captured_instances) == 1
        cap = captured_instances[0]
        assert cap.require_calls >= 4
        assert set(cap.used_reads) == {"permission", "inventory", "permission_call"}
        assert all(tid != caller_tid for tid in cap.thread_ids)
        assert skills_scope.thread_ids[0] != caller_tid
        assert service.catalog_thread_ids[0] != caller_tid

    asyncio.run(_run_captured_ok())

    fail_on_call[0] = 2

    async def _run_guard_degrade() -> None:
        reads: set = set()
        service = _FakeMCPService()
        skills_scope = _FakeSkillsScope()
        snap = await gather_console_tool_inventory(
            unified_mcp_service=service,
            skills_scope_service=skills_scope,
            preparation_reads=reads,
            creator=object(),
            session_id="sess-guard",
            tools_config=_base_tools_cfg(),
            admitted_roots=("repo",),
            any_write_binding=True,
        )
        assert reads == set()
        assert snap.status == "partial"
        mcp_groups = [g for g in snap.groups if g.group_id.startswith("mcp")]
        assert mcp_groups and all(
            g.degraded_notice == "Unavailable — retry" for g in mcp_groups
        )
        assert _items_by_id(snap)["skill:s1"].availability == "enabled"

    asyncio.run(_run_guard_degrade())


def test_controller_save_coalescing_retry_and_collapsed_header_summaries():
    saves_started: list[tuple[ConsoleSessionToolOverrides, int]] = []
    errors: list[str] = []
    snapshots: list[ConsoleToolInventorySnapshot] = []
    visible = [True]

    ctrl = ConsoleToolsInspectorController(
        is_visible=lambda: visible[0],
        dispatch_gather=lambda _token: None,
        on_snapshot=snapshots.append,
        dispatch_save=lambda ovr, token: saves_started.append((ovr, token)),
        on_save_error=errors.append,
    )

    empty_ovr = ConsoleSessionToolOverrides()
    two_ovr = ConsoleSessionToolOverrides(
        disabled_tools=frozenset({"local:fs_read", "local:fs_write"}),
        revision=1,
        read_status=ToolOverrideReadStatus.VALID,
    )
    corrupt_ovr = ConsoleSessionToolOverrides(
        read_status=ToolOverrideReadStatus.CORRUPT,
        error_detail="bad json",
    )
    assert ctrl.collapsed_header_summary(empty_ovr) == ""
    assert ctrl.collapsed_header_summary(two_ovr) == "2 disabled"
    assert ctrl.collapsed_header_summary(corrupt_ovr) == "Recovery required"

    token = ctrl.request_refresh(reason="section_opened")
    assert token is not None
    loaded = ConsoleToolInventorySnapshot(
        status="ready",
        surface_banner="Local: repo (rw) · Full",
        groups=(
            ConsoleToolGroup(
                group_id="local",
                title="Workspace / Local",
                items=(_item("local:fs_read"), _item("local:fs_write")),
            ),
        ),
        active_count=2,
        toggleable_count=2,
        override_count=0,
        stale_override_count=0,
        override_read_status=ToolOverrideReadStatus.ABSENT,
    )
    ctrl.land_gather(token, loaded)
    assert ctrl.collapsed_header_summary(empty_ovr) == "2/2 active"

    # Trigger 3 rapid overrides; only #1 dispatches immediately, #2 is coalesced into #3.
    ovr1 = ConsoleSessionToolOverrides(
        disabled_tools=frozenset({"local:fs_read"}),
        revision=1,
        read_status=ToolOverrideReadStatus.VALID,
    )
    ovr2 = ConsoleSessionToolOverrides(
        disabled_tools=frozenset({"local:fs_read", "local:fs_write"}),
        revision=1,
        read_status=ToolOverrideReadStatus.VALID,
    )
    ovr3 = ConsoleSessionToolOverrides(
        disabled_tools=frozenset({"local:fs_write"}),
        revision=1,
        read_status=ToolOverrideReadStatus.VALID,
    )
    ctrl.apply_local_override(ovr1)
    ctrl.apply_local_override(ovr2)
    ctrl.apply_local_override(ovr3)
    assert len(saves_started) == 1
    assert saves_started[0][0] == ovr1
    assert ctrl.snapshot.active_count == 1
    assert ctrl.collapsed_header_summary(ovr3) == "1/2 active · 1 off"

    # Settle save #1 -> dispatches latest queued (#3), skipping coalesced #2.
    ctrl.land_save(saves_started[0][1], saved_overrides=ovr1)
    assert len(saves_started) == 2
    assert saves_started[1][0] == ovr3

    # Fail save #2 -> preserves stricter in-memory override, surfaces save_error, retries on request.
    ctrl.land_save(saves_started[1][1], error="database locked")
    assert ctrl.snapshot.save_error == "database locked"
    assert errors == ["database locked"]
    assert ctrl.snapshot.active_count == 1

    ctrl.retry_save()
    assert len(saves_started) == 3
    ctrl.land_save(saves_started[2][1], saved_overrides=ovr3)
    assert ctrl.snapshot.save_error is None

    # Gather dispatched before a fast toggle+save still preserves the newer toggle when landing.
    slow_token = ctrl.request_refresh(reason="workspace_changed")
    assert slow_token is not None
    ovr_fast = ConsoleSessionToolOverrides(
        disabled_tools=frozenset({"local:fs_read", "local:fs_write"}),
        revision=2,
        read_status=ToolOverrideReadStatus.VALID,
    )
    ctrl.apply_local_override(ovr_fast)
    ctrl.land_save(saves_started[3][1], saved_overrides=ovr_fast)
    # Slow gather arrives carrying older pre-toggle state (0 disabled)
    ctrl.land_gather(slow_token, loaded)
    assert ctrl.snapshot.active_count == 0
    assert ctrl.snapshot.override_count == 2

    # Subsequent refresh after toggle sees newer gather directly (e.g. external reset)
    after_token = ctrl.request_refresh(reason="manual", force=True)
    assert after_token is not None
    ctrl.land_gather(after_token, loaded)
    assert ctrl.snapshot.active_count == 2
    assert ctrl.snapshot.override_count == 0

    ctrl.reset_scope()
    assert ctrl.has_landed is False
    assert ctrl.collapsed_header_summary(empty_ovr) == ""


def test_controller_has_zero_textual_imports_and_inventory_stays_in_domain():
    import ast

    root = Path(__file__).resolve().parents[2] / "tldw_chatbook"
    inv_src = (root / "Chat" / "console_tool_inventory.py").read_text(encoding="utf-8")
    ctrl_src = (root / "UI" / "Console_Modules" / "tools_inspector.py").read_text(
        encoding="utf-8"
    )
    ctrl_tree = ast.parse(ctrl_src)
    for node in ast.walk(ctrl_tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("textual")
        elif isinstance(node, ast.ImportFrom):
            assert not (node.module or "").startswith("textual")

    inv_tree = ast.parse(inv_src)
    for node in ast.walk(inv_tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("tldw_chatbook.UI")
                assert not alias.name.startswith("tldw_chatbook.Widgets")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert not mod.startswith("tldw_chatbook.UI")
            assert not mod.startswith("tldw_chatbook.Widgets")
            assert not (node.level >= 2 and mod.startswith("UI"))


def test_default_admitted_roots_and_distinct_code_review_descriptions():
    from tldw_chatbook.Agents.code_review_tool_provider import CODE_REVIEW_RUNTIME_GUIDANCE

    for kwargs in (
        {"tools_config": _base_tools_cfg()},
        {"tools_config": _base_tools_cfg(), "admitted_roots": None},
    ):
        snap = build_console_tool_inventory(**kwargs)
        assert snap.surface_banner == "Private scratch · Full"
        items = _items_by_id(snap)
        assert items["local:fs_read"].lock_reason is ToolLockReason.NO_ADMITTED_ROOTS
        assert items["local:fs_write"].lock_reason is ToolLockReason.NO_ADMITTED_ROOTS
        assert items["virtual_cli:virtual_cli"].lock_reason is ToolLockReason.NO_ADMITTED_ROOTS

    cr_descs = [
        item.description
        for item in _items_by_id(
            build_console_tool_inventory(tools_config=_base_tools_cfg())
        ).values()
        if item.canonical_id.startswith("code_review:")
    ]
    assert len(cr_descs) == 5
    assert len(set(cr_descs)) == 5
    assert all(desc and desc != CODE_REVIEW_RUNTIME_GUIDANCE for desc in cr_descs)


def test_plugin_skills_tool_name_canonical_id_collision_and_disable_model_invocation():
    snap = build_console_tool_inventory(
        tools_config=_base_tools_cfg(),
        admitted_roots=("repo",),
        any_write_binding=True,
        skills_context={
            "available_skills": [
                {
                    "name": "acme:deploy",
                    "tool_name": "plugin_deadbeef1234",
                    "plugin_owned": True,
                    "description": "Deploy helper",
                },
                {
                    "name": "manual-only",
                    "description": "User invoked only",
                    "disable_model_invocation": True,
                },
                {
                    "name": "acme:calc-shadow",
                    "tool_name": "calculator",
                    "plugin_owned": True,
                    "description": "Collides with builtin calculator via tool_name",
                },
            ],
            "blocked_skills": [],
        },
    )
    items = _items_by_id(snap)

    plugin_item = items["skill:plugin_deadbeef1234"]
    assert plugin_item.display_name == "acme:deploy"
    assert plugin_item.source_label == "Plugin Skill"
    assert plugin_item.availability == "enabled"
    assert is_valid_canonical_tool_id(plugin_item.canonical_id)

    manual_item = items["skill:manual-only"]
    assert manual_item.lock_reason is ToolLockReason.CONFIG_GATE_OFF
    assert manual_item.lock_detail == "Skill has disable_model_invocation enabled"

    shadow_item = items["skill:calculator"]
    assert shadow_item.display_name == "acme:calc-shadow"
    assert shadow_item.lock_reason is ToolLockReason.SHADOWED_BY_PROVIDER


def test_controller_unavailable_summary_and_post_reset_corrupt_gather_overlay():
    snapshots: list[ConsoleToolInventorySnapshot] = []
    ctrl = ConsoleToolsInspectorController(
        is_visible=lambda: True,
        dispatch_gather=lambda _token: None,
        on_snapshot=snapshots.append,
    )

    unavailable_with_overrides = ConsoleToolInventorySnapshot(
        status="unavailable",
        surface_banner="",
        override_count=2,
        override_read_status=ToolOverrideReadStatus.VALID,
    )
    tok = ctrl.request_refresh(reason="section_opened")
    assert tok is not None
    ctrl.land_gather(tok, unavailable_with_overrides)
    assert ctrl.collapsed_header_summary(None) == "2 disabled"

    unavailable_no_overrides = ConsoleToolInventorySnapshot(
        status="unavailable",
        surface_banner="",
        override_count=0,
        override_read_status=ToolOverrideReadStatus.ABSENT,
    )
    tok2 = ctrl.request_refresh(reason="manual")
    assert tok2 is not None
    ctrl.land_gather(tok2, unavailable_no_overrides)
    assert ctrl.collapsed_header_summary(None) == "Unavailable"

    # Pre-reset gather dispatched while overrides were CORRUPT; user resets/clears before it lands.
    pre_reset_token = ctrl.request_refresh(reason="session_changed")
    assert pre_reset_token is not None
    clean_ovr = ConsoleSessionToolOverrides(
        disabled_tools=frozenset(),
        revision=3,
        read_status=ToolOverrideReadStatus.VALID,
    )
    ctrl.apply_local_override(clean_ovr)

    corrupt_gather = ConsoleToolInventorySnapshot(
        status="ready",
        surface_banner="Local: repo (rw) · Full",
        groups=(
            ConsoleToolGroup(
                group_id="local",
                title="Workspace / Local",
                items=(_item("local:fs_read"), _item("local:fs_write")),
            ),
        ),
        active_count=2,
        toggleable_count=2,
        override_read_status=ToolOverrideReadStatus.CORRUPT,
        warnings=(CORRUPT_OVERRIDES_WARNING,),
    )
    ctrl.land_gather(pre_reset_token, corrupt_gather)
    assert ctrl.snapshot.override_read_status is ToolOverrideReadStatus.VALID
    assert ctrl.snapshot.warnings == ()
    assert ctrl.collapsed_header_summary(None) == "2/2 active"


def test_degraded_mcp_via_app_does_not_fallback_to_unguarded_effective_tool_states(
    monkeypatch,
):
    from types import SimpleNamespace

    from tldw_chatbook.MCP import console_snapshot

    class _CountingMCPService(_FakeMCPService):
        def __init__(self) -> None:
            super().__init__()
            self.effective_calls = 0

        def effective_tool_states(self, tools, *, profile_id: str = "default"):
            self.effective_calls += 1
            return super().effective_tool_states(tools, profile_id=profile_id)

    class _AbortingCaptured:
        def __init__(self, svc, *, capture_catalog: bool = False) -> None:
            self.service = svc
            self.capture_catalog = capture_catalog
            self.catalog_callback = svc.local_external_catalog
            self.calls = 0

        def require_current(self) -> None:
            self.calls += 1
            if self.calls >= 2:
                raise RecoveryRequired("mcp_source_selection_changed")

    monkeypatch.setattr(
        console_snapshot, "standard_console_catalog_sources", lambda _svc: True
    )
    monkeypatch.setattr(console_snapshot, "_CapturedSources", _AbortingCaptured)

    svc = _CountingMCPService()
    app = SimpleNamespace(unified_mcp_service=svc)

    async def _run() -> ConsoleToolInventorySnapshot:
        reads: set = set()
        snap = await gather_console_tool_inventory(
            app=app,
            preparation_reads=reads,
            creator=object(),
            session_id="sess-app-degrade",
            tools_config=_base_tools_cfg(),
            admitted_roots=("repo",),
            any_write_binding=True,
        )
        assert reads == set()
        return snap

    snap = asyncio.run(_run())
    assert svc.effective_calls == 0
    assert snap.status == "partial"
    assert "Permission store could not be read; verdicts shown as unknown." in snap.warnings
    items = _items_by_id(snap)
    assert items["local:fs_read"].permission_verdict == "unknown"
    assert items["local:fs_read"].permission_origin == "unavailable"
    assert items["builtin:read_file"].permission_verdict == "unknown"

    # Direct build_console_tool_inventory with app + mcp_error also must not fall back to app.unified_mcp_service.
    svc2 = _CountingMCPService()
    snap2 = build_console_tool_inventory(
        app=SimpleNamespace(unified_mcp_service=svc2),
        mcp_error="Unavailable — retry",
        tools_config=_base_tools_cfg(),
        admitted_roots=("repo",),
        any_write_binding=True,
    )
    assert svc2.effective_calls == 0
    assert snap2.status == "partial"
    assert _items_by_id(snap2)["local:fs_read"].permission_verdict == "unknown"
    assert _items_by_id(snap2)["local:fs_read"].permission_origin == "unavailable"


def test_runtime_group_includes_propose_new_skill_with_mutates_tag_and_locks():
    snap_on = build_console_tool_inventory(
        tools_config=_base_tools_cfg(),
        agent_tools_enabled=True,
        full_agent_tools=True,
        runtime_flags={"propose_new_skill": True},
    )
    items_on = _items_by_id(snap_on)
    item_on = items_on["runtime:propose_new_skill"]
    assert item_on.group_id == "runtime"
    assert item_on.display_name == "propose_new_skill"
    assert item_on.risk_tags == ("mutates",)
    assert item_on.lock_reason is None
    assert item_on.availability == "enabled"

    snap_gate_off = build_console_tool_inventory(
        tools_config=_base_tools_cfg(),
        agent_tools_enabled=True,
        full_agent_tools=True,
        runtime_flags={"propose_new_skill": False},
    )
    assert (
        _items_by_id(snap_gate_off)["runtime:propose_new_skill"].lock_reason
        is ToolLockReason.CONFIG_GATE_OFF
    )

    snap_light = build_console_tool_inventory(
        tools_config=_base_tools_cfg(),
        agent_tools_enabled=True,
        full_agent_tools=False,
        runtime_flags={"propose_new_skill": True},
    )
    assert (
        _items_by_id(snap_light)["runtime:propose_new_skill"].lock_reason
        is ToolLockReason.LIGHT_SURFACE
    )
