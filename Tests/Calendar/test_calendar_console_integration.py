"""Integration tests for Calendar Console composition, bridge wiring, and import hygiene."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from tldw_chatbook.Agents.agent_models import ToolCall
from tldw_chatbook.Agents.calendar_tool_provider import CalendarToolProvider
from tldw_chatbook.Agents.tool_catalog import (
    CALENDAR_RESERVED_TOOL_NAMES,
    ToolCatalogEntry,
    ToolSchema,
)
from tldw_chatbook.Calendar_Interop.calendar_tool_service import CALENDAR_TOOL_NAMES
from tldw_chatbook.Chat import (
    console_agent_bridge,
    console_ordinary_tree,
    console_provider_composition,
)
from tldw_chatbook.Chat.console_run_start_tools import LocalKillSwitchRead
from tldw_chatbook.MCP.hub_tool_catalog import HubTool
from tldw_chatbook.MCP.permission_store import EffectiveToolState


class _FakeMcpService:
    """Minimal permission service double for _compose_calendar_provider tests."""

    def __init__(
        self,
        *,
        default_state: str = "allow",
        profile_state: str = "ask",
        kill_switch: bool | Exception = False,
    ) -> None:
        self.default_state = default_state
        self.profile_state = profile_state
        self.kill_switch = kill_switch
        self.default_calls: list[str] = []
        self.profile_calls: list[tuple[str, str]] = []

    def get_kill_switch(self) -> bool:
        if isinstance(self.kill_switch, Exception):
            raise self.kill_switch
        return bool(self.kill_switch)

    def gate_tool_test(self, hub: HubTool) -> EffectiveToolState:
        self.default_calls.append(hub.name)
        return EffectiveToolState(state=self.default_state, origin="default")

    def gate_tool_test_for_profile(
        self, hub: HubTool, profile_id: str
    ) -> EffectiveToolState:
        self.profile_calls.append((hub.name, profile_id))
        return EffectiveToolState(state=self.profile_state, origin=f"profile:{profile_id}")


class _FakeMcpProvider:
    """Minimal MCP provider double exposing benign and colliding tool names."""

    def __init__(self, names: tuple[str, ...]) -> None:
        self._names = names

    def list_catalog(self) -> list[ToolCatalogEntry]:
        return [
            ToolCatalogEntry(
                id=f"mcp:srv:{name}",
                name=name,
                one_line_description=f"MCP tool {name}",
                source="mcp",
            )
            for name in self._names
        ]

    def load_schema(self, tool_id: str) -> ToolSchema:
        name = tool_id.rsplit(":", 1)[-1]
        return ToolSchema(
            id=tool_id,
            name=name,
            description=f"MCP tool {name}",
            parameters={"type": "object", "properties": {}},
        )


def _skill_context(*names: str) -> dict[str, object]:
    return {
        "available_skills": [
            {
                "name": name,
                "description": f"Skill {name}",
                "body": f"Body for {name}",
                "enabled": True,
                "trust_blocked": False,
                "disable_model_invocation": False,
            }
            for name in names
        ]
    }


def _allow_all_calendar_provider() -> CalendarToolProvider:
    return CalendarToolProvider(
        scope_service_provider=lambda: MagicMock(),
        resolve_state=lambda _hub: EffectiveToolState(state="allow", origin="test"),
    )


def _turn_context(
    *,
    profile_id: str = "default",
    persona_policy_rules: tuple[dict[str, object], ...] | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        tool_policy_profile_id=profile_id,
        persona_policy_rules=persona_policy_rules,
    )


def _fake_controller(
    *,
    app: object,
    approvals: dict[str, str] | None = None,
    runtime_source: str = "local",
) -> SimpleNamespace:
    recorded_approvals: list[list[object]] = []
    recorded_sources: list[str] = []

    def request_mcp_approvals(pending, session_id=None):  # noqa: ARG001
        recorded_approvals.append(list(pending))
        return dict(approvals or {})

    def _session_runtime_source(session_id: str) -> str:
        recorded_sources.append(session_id)
        return runtime_source

    controller = SimpleNamespace(
        app=app,
        request_mcp_approvals=request_mcp_approvals,
        _session_runtime_source=_session_runtime_source,
        recorded_approvals=recorded_approvals,
        recorded_sources=recorded_sources,
    )
    return controller


def test_calendar_reserved_tool_names_matches_service_exactly() -> None:
    """tool_catalog literal must stay in lockstep with CalendarToolService."""
    assert CALENDAR_RESERVED_TOOL_NAMES == frozenset(CALENDAR_TOOL_NAMES)
    assert len(CALENDAR_RESERVED_TOOL_NAMES) == 9


def test_bridge_registers_calendar_provider_and_suppresses_ephemeral() -> None:
    """Non-ephemeral runs advertise calendar_*; ephemeral runs omit them."""
    provider = _allow_all_calendar_provider()

    registry, allowed, _builtins, _locals = (
        console_agent_bridge._compose_run_registry_and_allowed(
            {},
            ephemeral=False,
            calendar_provider=provider,
        )
    )
    for name in CALENDAR_TOOL_NAMES:
        assert name in allowed
        resolved = registry.resolve_owner_for_name(name)
        assert resolved is not None
        assert resolved[1] is provider

    eph_registry, eph_allowed, _eph_builtins, _eph_locals = (
        console_agent_bridge._compose_run_registry_and_allowed(
            {},
            ephemeral=True,
            calendar_provider=provider,
        )
    )
    for name in CALENDAR_TOOL_NAMES:
        assert name not in eph_allowed
        assert eph_registry.resolve_owner_for_name(name) is None


def test_bridge_blocks_skill_and_mcp_shadowing_of_calendar_reserved_names() -> None:
    """Skills and MCP tools can never shadow CALENDAR_RESERVED_TOOL_NAMES."""
    context = _skill_context("calendar_get_agenda", "benign_skill")
    mcp_provider = _FakeMcpProvider(("calendar_create_item", "benign_mcp"))

    non_colliding = console_agent_bridge._non_colliding_skill_entries(context, ())
    assert [row["name"] for row in non_colliding] == ["benign_skill"]

    registry_no_cal, allowed_no_cal, _b, _l = (
        console_agent_bridge._compose_run_registry_and_allowed(
            context,
            mcp_provider=mcp_provider,
            ephemeral=False,
            calendar_provider=None,
        )
    )
    assert "benign_skill" in allowed_no_cal
    assert "benign_mcp" in allowed_no_cal
    for name in CALENDAR_TOOL_NAMES:
        assert name not in allowed_no_cal
        assert registry_no_cal.resolve_owner_for_name(name) is None

    cal_provider = _allow_all_calendar_provider()
    registry_with_cal, allowed_with_cal, _b2, _l2 = (
        console_agent_bridge._compose_run_registry_and_allowed(
            context,
            mcp_provider=mcp_provider,
            ephemeral=False,
            calendar_provider=cal_provider,
        )
    )
    assert "benign_skill" in allowed_with_cal
    assert "benign_mcp" in allowed_with_cal
    for name in ("calendar_get_agenda", "calendar_create_item"):
        assert name in allowed_with_cal
        resolved = registry_with_cal.resolve_owner_for_name(name)
        assert resolved is not None
        assert resolved[1] is cal_provider


def test_compose_first_request_catalog_treats_calendar_provider_as_fresh() -> None:
    """Passing only calendar_provider triggers fresh per-run catalog composition."""
    shared_registry = console_agent_bridge.ToolCatalogRegistry()
    cal_provider = _allow_all_calendar_provider()

    registry, allowed, _builtins, _locals, _skills = (
        console_agent_bridge._compose_first_request_catalog(
            shared_registry=shared_registry,
            shared_allowed_tools=(),
            context={},
            skills_present=False,
            mcp_provider=None,
            builtin_gate=None,
            local_provider=None,
            virtual_cli_provider=None,
            raw_shell_provider=None,
            recovery_provider=None,
            library_provider=None,
            library_authority=None,
            profile_provider=None,
            calendar_provider=cal_provider,
            workspace_id=None,
            workspace_read_binding_ids=None,
            workspace_write_binding_ids=None,
            workspace_binding_authority=None,
            ephemeral=False,
            diff_sink=None,
            scratch_root=None,
            scratch_lease=None,
            code_review_provider=None,
            persona_policy_rules=None,
            canvas_provider=None,
            canvas_authority=None,
            preview_canvas_profile_snapshot=None,
            storage_provider=None,
        )
    )
    assert registry is not shared_registry
    for name in CALENDAR_TOOL_NAMES:
        assert name in allowed
        resolved = registry.resolve_owner_for_name(name)
        assert resolved is not None
        assert resolved[1] is cal_provider


def test_ordinary_tree_registers_calendar_maximum_only_when_non_ephemeral() -> None:
    """Ordinary tree adds other_maximum['calendar'] iff non-ephemeral."""

    def _make_tree(*, ephemeral: bool, permitted: set[str] | None = None):
        return SimpleNamespace(
            archive_recovery=None,
            store=SimpleNamespace(),
            personal_getter=None,
            session=SimpleNamespace(ephemeral=ephemeral),
            configuration=SimpleNamespace(
                tool_configuration={},
                mcp_capture_pending=False,
                project_authority=None,
            ),
            local_source_values=(),
            other_maximum={},
            light_surface=False,
            catalog_permits=lambda source, name: (
                source == "calendar" and (permitted is None or name in permitted)
            ),
        )

    normal_tree = _make_tree(ephemeral=False)
    console_ordinary_tree._capture_other_providers(normal_tree)
    assert normal_tree.other_maximum["calendar"] == CALENDAR_RESERVED_TOOL_NAMES

    narrowed_tree = _make_tree(
        ephemeral=False, permitted={"calendar_list_calendars", "calendar_get_week"}
    )
    console_ordinary_tree._capture_other_providers(narrowed_tree)
    assert narrowed_tree.other_maximum["calendar"] == frozenset(
        {"calendar_list_calendars", "calendar_get_week"}
    )

    ephemeral_tree = _make_tree(ephemeral=True)
    console_ordinary_tree._capture_other_providers(ephemeral_tree)
    assert "calendar" not in ephemeral_tree.other_maximum


def test_compose_calendar_provider_returns_none_when_disabled_or_gated_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Disabled config, ephemeral session, missing service, and kill switch return (None, None)."""
    from tldw_chatbook import config as cfg

    monkeypatch.delenv("TLDW_TOOLS_CALENDAR_TOOLS_ENABLED", raising=False)
    monkeypatch.setattr(cfg, "get_cli_setting", lambda _s, _k, default=None: default)
    service = _FakeMcpService()
    controller = _fake_controller(app=SimpleNamespace(unified_mcp_service=service))

    assert console_provider_composition._compose_calendar_provider(
        controller, "sess-1", _turn_context(), ephemeral=True
    ) == (None, None)

    monkeypatch.setattr(
        cfg,
        "get_cli_setting",
        lambda s, k, default=None: False if (s, k) == ("tools", "calendar_tools_enabled") else default,
    )
    assert console_provider_composition._compose_calendar_provider(
        controller, "sess-1", _turn_context(), ephemeral=False
    ) == (None, None)

    monkeypatch.setattr(cfg, "get_cli_setting", lambda _s, _k, default=None: default)
    monkeypatch.setenv("TLDW_TOOLS_CALENDAR_TOOLS_ENABLED", "false")
    assert console_provider_composition._compose_calendar_provider(
        controller, "sess-1", _turn_context(), ephemeral=False
    ) == (None, None)

    monkeypatch.setenv("TLDW_TOOLS_CALENDAR_TOOLS_ENABLED", "true")
    no_service_controller = _fake_controller(app=SimpleNamespace())
    assert console_provider_composition._compose_calendar_provider(
        no_service_controller, "sess-1", _turn_context(), ephemeral=False
    ) == (None, None)

    ks_on_service = _FakeMcpService(kill_switch=True)
    ks_on_controller = _fake_controller(
        app=SimpleNamespace(unified_mcp_service=ks_on_service)
    )
    assert console_provider_composition._compose_calendar_provider(
        ks_on_controller, "sess-1", _turn_context(), ephemeral=False
    ) == (None, None)

    ks_err_service = _FakeMcpService(kill_switch=RuntimeError("boom"))
    ks_err_controller = _fake_controller(
        app=SimpleNamespace(unified_mcp_service=ks_err_service)
    )
    assert console_provider_composition._compose_calendar_provider(
        ks_err_controller, "sess-1", _turn_context(), ephemeral=False
    ) == (None, None)

    cached_ks = LocalKillSwitchRead(read=True, value=True, error=None)
    assert console_provider_composition._compose_calendar_provider(
        controller,
        "sess-1",
        _turn_context(),
        ephemeral=False,
        local_kill_switch=cached_ks,
    ) == (None, None)


def test_compose_calendar_provider_applies_profile_persona_and_review_hook(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Enabled composition wires profile_id, persona narrowing/flooring, and review hook."""
    from tldw_chatbook import config as cfg

    monkeypatch.delenv("TLDW_TOOLS_CALENDAR_TOOLS_ENABLED", raising=False)
    monkeypatch.setattr(cfg, "get_cli_setting", lambda _s, _k, default=None: default)

    default_service = _FakeMcpService(default_state="allow")
    default_controller = _fake_controller(
        app=SimpleNamespace(unified_mcp_service=default_service)
    )
    provider, review_hook = console_provider_composition._compose_calendar_provider(
        default_controller, "sess-1", _turn_context(profile_id="default"), ephemeral=False
    )
    assert isinstance(provider, CalendarToolProvider)
    assert callable(review_hook)
    assert len(default_service.default_calls) == 9
    assert default_service.profile_calls == []

    # Named profile routes to gate_tool_test_for_profile.
    profile_service = _FakeMcpService(profile_state="ask")
    profile_controller = _fake_controller(
        app=SimpleNamespace(unified_mcp_service=profile_service),
        approvals={"call-1": "approve_once"},
    )
    p_provider, p_hook = console_provider_composition._compose_calendar_provider(
        profile_controller, "sess-2", _turn_context(profile_id="work"), ephemeral=False
    )
    assert isinstance(p_provider, CalendarToolProvider)
    assert callable(p_hook)
    assert profile_service.default_calls == []
    assert all(pid == "work" for _, pid in profile_service.profile_calls)
    verdicts = p_hook(
        [ToolCall(name="calendar_list_calendars", args={}, call_id="call-1")],
        "run-1",
    )
    assert verdicts["calendar_list_calendars"] == "proceed"
    assert len(profile_controller.recorded_approvals) == 1

    # Persona allowlist with require_confirmation floors allowed read tool to ask
    # and denies unlisted tools under deny-by-default.
    persona_service = _FakeMcpService(default_state="allow")
    persona_controller = _fake_controller(
        app=SimpleNamespace(unified_mcp_service=persona_service)
    )
    persona_rules = (
        {
            "rule_kind": "mcp_tool",
            "rule_name": "calendar_list_calendars",
            "allowed": True,
            "require_confirmation": True,
        },
    )
    n_provider, _n_hook = console_provider_composition._compose_calendar_provider(
        persona_controller,
        "sess-3",
        _turn_context(persona_policy_rules=persona_rules),
        ephemeral=False,
    )
    assert isinstance(n_provider, CalendarToolProvider)
    assert [e.name for e in n_provider.list_catalog()] == ["calendar_list_calendars"]
    pending = n_provider.pending_gate_for("calendar_list_calendars", {}, "c1")
    assert pending is not None
    assert pending.tool_name == "calendar_list_calendars"
    denied_result = n_provider.invoke("calendar_create_item", {"title": "Nope"}, "c2")
    assert denied_result.ok is False

    # Persona policy blocking every calendar_* tool yields (None, None).
    block_all_rules = (
        {
            "rule_kind": "mcp_tool",
            "rule_name": "fs_*",
            "allowed": True,
        },
    )
    assert console_provider_composition._compose_calendar_provider(
        persona_controller,
        "sess-4",
        _turn_context(persona_policy_rules=block_all_rules),
        ephemeral=False,
    ) == (None, None)

    # Invoke-time kill-switch read failure fails closed.
    default_service.kill_switch = RuntimeError("store unreadable")
    ks_res = provider.invoke("calendar_list_calendars", {}, "c3")
    assert ks_res.ok is False


def test_compose_calendar_provider_is_lazy_on_scope_service_and_db(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Composing and listing catalog never accesses app.calendar_scope_service or creates DB."""
    from tldw_chatbook import config as cfg

    monkeypatch.delenv("TLDW_TOOLS_CALENDAR_TOOLS_ENABLED", raising=False)
    monkeypatch.setattr(cfg, "get_cli_setting", lambda _s, _k, default=None: default)
    db_path = tmp_path / "tldw_chatbook_calendar.db"
    accessed = {"scope": 0}

    class _GuardedApp:
        unified_mcp_service = _FakeMcpService(default_state="allow")

        @property
        def calendar_scope_service(self):
            accessed["scope"] += 1
            raise AssertionError("calendar_scope_service must not be accessed eagerly")

    controller = _fake_controller(app=_GuardedApp())
    provider, _hook = console_provider_composition._compose_calendar_provider(
        controller, "sess-lazy", _turn_context(), ephemeral=False
    )
    assert isinstance(provider, CalendarToolProvider)
    assert len(provider.list_catalog()) == 9
    assert provider.pending_gate_for("calendar_list_calendars", {}, "c0") is None
    assert accessed["scope"] == 0
    assert controller.recorded_sources == []
    assert not db_path.exists()


def test_calendar_provider_import_hygiene_subprocess() -> None:
    """Importing tool_catalog, ordinary_tree, and bridge must not import Calendar tool modules."""
    script = (
        "import sys\n"
        "import tldw_chatbook.Agents.tool_catalog\n"
        "import tldw_chatbook.Chat.console_ordinary_tree\n"
        "import tldw_chatbook.Chat.console_agent_bridge\n"
        "forbidden = [\n"
        "    m for m in (\n"
        "        'tldw_chatbook.Agents.calendar_tool_provider',\n"
        "        'tldw_chatbook.Calendar_Interop.calendar_tool_service',\n"
        "    ) if m in sys.modules\n"
        "]\n"
        "assert not forbidden, f'Eagerly imported: {forbidden}'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env={**os.environ},
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
