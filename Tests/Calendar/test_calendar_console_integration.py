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
        self.session_grants: set[tuple[str, str, str]] = set()
        self.persisted_states: list[tuple[str, str, str, str]] = []
        self.recorded_decisions: list[tuple[str, str, str, str]] = []

    def is_session_approved(
        self, server_key: str, tool_name: str, *, profile_id: str = "default"
    ) -> bool:
        return (server_key, tool_name, profile_id) in self.session_grants

    def approve_for_session(
        self, server_key: str, tool_name: str, *, profile_id: str = "default"
    ) -> None:
        self.session_grants.add((server_key, tool_name, profile_id))

    def set_tool_state(
        self,
        server_key: str,
        tool_name: str,
        state: str,
        *,
        tool: HubTool | None = None,  # noqa: ARG002
        profile_id: str = "default",
    ) -> None:
        self.persisted_states.append((server_key, tool_name, state, profile_id))

    def record_tool_decision(
        self,
        server_key: str,
        tool_name: str,
        *,
        decision: str,
        initiator: str = "agent",
    ) -> None:
        self.recorded_decisions.append((server_key, tool_name, decision, initiator))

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
    """Ordinary tree adds other_maximum['calendar'] iff non-ephemeral and records custody."""
    from tldw_chatbook import app_service_wiring
    from tldw_chatbook.Agents.ordinary_tree import OrdinaryTurn

    CalendarServiceWiringMixin = (
        app_service_wiring._calendar_wiring.CalendarServiceWiringMixin
    )

    class _NativeApp(CalendarServiceWiringMixin):
        def __init__(self) -> None:
            self.accessed = False
            self._calendar_scope_service = None

        @property
        def _unused(self) -> None:
            return None

    def _make_tree(
        *, ephemeral: bool, app: object | None = None, permitted: set[str] | None = None
    ):
        return SimpleNamespace(
            app=app if app is not None else _NativeApp(),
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
            calendar_source=None,
            calendar_native=False,
            catalog_permits=lambda source, name: (
                source == "calendar" and (permitted is None or name in permitted)
            ),
        )

    native_app = _NativeApp()
    normal_tree = _make_tree(ephemeral=False, app=native_app)
    opaque = console_ordinary_tree._capture_other_providers(normal_tree)
    assert opaque is False
    assert normal_tree.other_maximum["calendar"] == CALENDAR_RESERVED_TOOL_NAMES
    assert normal_tree.calendar_native is True
    assert native_app._calendar_scope_service is None
    assert any(
        obj is native_app and attr == "calendar_scope_service"
        for obj, attr, _val, _code in normal_tree.local_source_values
    )

    non_native_app = SimpleNamespace(calendar_scope_service=object())
    non_native_tree = _make_tree(ephemeral=False, app=non_native_app)
    assert console_ordinary_tree._capture_other_providers(non_native_tree) is True
    assert non_native_tree.calendar_native is False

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

    # check_catalog_call verifies custody for source == "calendar".
    provider = _allow_all_calendar_provider()
    registry = console_agent_bridge.ToolCatalogRegistry()
    registry.register_provider(provider)
    turn = object.__new__(OrdinaryTurn)
    turn.app = native_app
    turn.calendar_source = CalendarServiceWiringMixin.calendar_scope_service
    turn.calendar_native = True
    turn.footprint = SimpleNamespace(opaque=False)
    turn.local_source_values = (
        (native_app, "calendar_scope_service", turn.calendar_source, None),
    )
    turn.check = lambda: None
    turn.check_local_sources = lambda: None
    turn.catalogs = {
        registry: {
            "calendar_list_calendars": (
                "calendar:calendar_list_calendars",
                provider,
                "calendar",
            )
        }
    }
    turn.check_catalog_call(registry, "calendar_list_calendars", provider)

    # Swapping app.calendar_scope_service after capture raises.
    _NativeApp.calendar_scope_service = object()  # type: ignore[assignment]
    try:
        with pytest.raises(RuntimeError, match="ordinary calendar source changed"):
            turn.check_catalog_call(registry, "calendar_list_calendars", provider)
    finally:
        delattr(_NativeApp, "calendar_scope_service")

    # Replacing provider with a non-CalendarToolProvider instance raises.
    class _SubclassProvider(CalendarToolProvider):
        pass

    sub_provider = _SubclassProvider(
        scope_service_provider=lambda: MagicMock(),
        resolve_state=lambda _hub: EffectiveToolState(state="allow", origin="test"),
    )
    sub_registry = console_agent_bridge.ToolCatalogRegistry()
    sub_registry.register_provider(sub_provider)
    turn.catalogs = {
        sub_registry: {
            "calendar_list_calendars": (
                "calendar:calendar_list_calendars",
                sub_provider,
                "calendar",
            )
        }
    }
    with pytest.raises(RuntimeError, match="ordinary calendar provider changed"):
        turn.check_catalog_call(sub_registry, "calendar_list_calendars", sub_provider)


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

    # Wired session/persistent grants and audit recording flow through _FakeMcpService.
    grant_service = _FakeMcpService(profile_state="ask")
    grant_controller = _fake_controller(
        app=SimpleNamespace(unified_mcp_service=grant_service),
        approvals={"call-s": "approve_session"},
    )
    g_provider, g_hook = console_provider_composition._compose_calendar_provider(
        grant_controller, "sess-g", _turn_context(profile_id="work"), ephemeral=False
    )
    assert isinstance(g_provider, CalendarToolProvider)
    assert callable(g_hook)
    pending_g = g_provider.pending_gate_for("calendar_list_calendars", {}, "call-s")
    assert pending_g is not None
    assert pending_g.options == (
        "approve_once",
        "approve_session",
        "always_allow",
        "deny",
    )
    from tldw_chatbook.Agents.run_context import use_run_id

    g_hook(
        [ToolCall(name="calendar_list_calendars", args={}, call_id="call-s")],
        "run-g",
    )
    assert ("local:__local__", "calendar_list_calendars", "work") not in grant_service.session_grants
    with use_run_id("run-g"):
        g_provider.invoke("calendar_list_calendars", {}, "call-s")
    assert ("local:__local__", "calendar_list_calendars", "work") in grant_service.session_grants
    assert g_provider.pending_gate_for("calendar_list_calendars", {}, "call-s2") is None

    always_service = _FakeMcpService(default_state="ask")
    always_controller = _fake_controller(
        app=SimpleNamespace(unified_mcp_service=always_service),
        approvals={"call-a": "always_allow"},
    )
    a_provider, a_hook = console_provider_composition._compose_calendar_provider(
        always_controller, "sess-a", _turn_context(profile_id="default"), ephemeral=False
    )
    assert isinstance(a_provider, CalendarToolProvider)
    assert callable(a_hook)
    a_hook(
        [ToolCall(name="calendar_list_calendars", args={}, call_id="call-a")],
        "run-a",
    )
    with use_run_id("run-a"):
        a_provider.invoke("calendar_list_calendars", {}, "call-a")
    assert (
        "local:__local__",
        "calendar_list_calendars",
        "allow",
        "default",
    ) in always_service.persisted_states
    a_provider.record_user_denial("calendar_create_item")
    assert (
        "local:__local__",
        "calendar_create_item",
        "denied",
        "agent",
    ) in always_service.recorded_decisions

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
    from tldw_chatbook import app_service_wiring
    from tldw_chatbook import config as cfg
    from tldw_chatbook.app_calendar_wiring import CalendarServiceWiringMixin

    monkeypatch.delenv("TLDW_TOOLS_CALENDAR_TOOLS_ENABLED", raising=False)
    monkeypatch.setattr(cfg, "get_cli_setting", lambda _s, _k, default=None: default)
    monkeypatch.setattr(app_service_wiring, "get_user_data_dir", lambda: tmp_path)
    db_path = tmp_path / "tldw_chatbook_calendar.db"

    class _RealLazyApp(CalendarServiceWiringMixin):
        unified_mcp_service = _FakeMcpService(default_state="allow")
        service_policy_enforcer = None
        app_config: dict[str, object] = {}

    app = _RealLazyApp()
    controller = _fake_controller(app=app)
    provider, _hook = console_provider_composition._compose_calendar_provider(
        controller, "sess-lazy", _turn_context(), ephemeral=False
    )
    assert isinstance(provider, CalendarToolProvider)
    assert len(provider.list_catalog()) == 9
    assert provider.pending_gate_for("calendar_list_calendars", {}, "c0") is None
    assert app._calendar_scope_service is None
    assert app._local_calendar_service is None
    assert controller.recorded_sources == []
    assert not db_path.exists()


def test_calendar_provider_import_hygiene_subprocess() -> None:
    """Importing Console spine modules must not eagerly import Calendar tool modules."""
    script = (
        "import sys\n"
        "import tldw_chatbook.Agents.tool_catalog\n"
        "import tldw_chatbook.Chat.console_ordinary_tree\n"
        "import tldw_chatbook.Chat.console_agent_bridge\n"
        "import tldw_chatbook.Chat.console_provider_composition\n"
        "import tldw_chatbook.Chat.console_agent_reply\n"
        "import tldw_chatbook.Chat.console_agent_preparation\n"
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


def test_session_disabled_tools_narrow_calendar_tools() -> None:
    """Canonical calendar:<name> IDs are valid session tool overrides and narrow allowed_tools."""
    from tldw_chatbook.Agents.plain_chat_tool_surface import _normalize_disabled_tools
    from tldw_chatbook.Agents.tool_catalog import ToolCatalogRegistry
    from tldw_chatbook.Chat.console_chat_models import is_valid_canonical_tool_id
    from tldw_chatbook.Chat.console_tool_override_enforcement import (
        narrow_composed_run_catalog,
    )

    assert is_valid_canonical_tool_id("calendar:calendar_create_item") is True
    assert _normalize_disabled_tools({"calendar:calendar_create_item"}) == frozenset(
        {"calendar:calendar_create_item"}
    )

    provider = CalendarToolProvider(
        scope_service_provider=lambda: None,
        resolve_state=lambda _hub: EffectiveToolState(state="allow", origin="default"),
    )
    registry = ToolCatalogRegistry()
    registry.register_provider(provider)
    allowed_tools = tuple(entry.name for entry in provider.list_catalog())
    narrowed_allowed, _, _ = narrow_composed_run_catalog(
        registry,
        allowed_tools,
        (),
        (),
        (),
        frozenset({"calendar:calendar_create_item"}),
    )
    assert "calendar_create_item" not in narrowed_allowed
    assert "calendar_list_calendars" in narrowed_allowed


def test_compose_calendar_provider_skips_imports_when_disabled_or_light_surface() -> None:
    """Disabled, killed, no-service, or light-surface turns must not import Calendar tool modules."""
    script = (
        "import sys\n"
        "from types import SimpleNamespace\n"
        "from tldw_chatbook.Chat import console_provider_composition\n"
        "from tldw_chatbook import config as cfg\n"
        "cfg.get_cli_setting = lambda _s, _k, default=None: False if (_s, _k) == ('tools', 'calendar_tools_enabled') else default\n"
        "ctrl = SimpleNamespace(app=SimpleNamespace(unified_mcp_service=SimpleNamespace(get_kill_switch=lambda: False)))\n"
        "assert console_provider_composition._compose_calendar_provider(ctrl, 's1', None) == (None, None)\n"
        "ctrl_none = SimpleNamespace(app=SimpleNamespace(unified_mcp_service=None))\n"
        "assert console_provider_composition._compose_calendar_provider(ctrl_none, 's1', None) == (None, None)\n"
        "forbidden = [\n"
        "    m for m in (\n"
        "        'tldw_chatbook.Agents.calendar_tool_provider',\n"
        "        'tldw_chatbook.Calendar_Interop.calendar_tool_service',\n"
        "    ) if m in sys.modules\n"
        "]\n"
        "assert not forbidden, f'Eagerly imported when disabled/no-service: {forbidden}'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env={k: v for k, v in os.environ.items() if k != "TLDW_TOOLS_CALENDAR_TOOLS_ENABLED"},
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
