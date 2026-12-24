"""TASK-32956: character_* tools in the MCP hub per-tool Permissions catalog.

End to end over real objects: the hub's own catalog method
(``UnifiedMCPControlPlaneService.local_hub_tools``), the hub's own write path
(``set_tool_state``) into a real ``MCPPermissionStore``, and the Console's own
provider composition (``ConsoleChatController._compose_local_provider``) over a
real in-memory character database. Only config reads are pinned (never the
real config loader -- ADR-126 / test isolation).
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

import tldw_chatbook.Agents.local_tool_provider as ltp
import tldw_chatbook.Chat.console_chat_controller as controller_mod
import tldw_chatbook.MCP.unified_control_plane_service as control_plane_module
from Tests.agent_runs_owner import owned_agent_runs_db
from Tests.Chat.test_console_local_review_hook import (
    _bare_controller,
    _compose_local_provider,
)
from Tests.console_provider_doubles import persisted_console_store
from tldw_chatbook.Character_Chat.local_character_persona_service import (
    LocalCharacterPersonaService,
)
from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
from tldw_chatbook.MCP import local_server_tools
from tldw_chatbook.MCP.permission_store import MCPPermissionStore
from tldw_chatbook.MCP.unified_control_plane_service import (
    UnifiedMCPControlPlaneService,
)

CHARACTER_TOOLS = {"character_search", "character_get", "character_save"}


@pytest.fixture(autouse=True)
def _own_tool_sandbox(tmp_path_factory, monkeypatch):
    """Keep agent run logs out of the shared bootstrap profile.

    TASK-45911: Tests/MCP keeps the worker's bootstrap profile, and the Console
    runs here write their logs under the tool sandbox's ``.agent-runs``
    directory, which defaults to the profile's data directory.
    """
    from tldw_chatbook.Tools import file_operation_tools

    sandbox = tmp_path_factory.mktemp("tool_sandbox")
    monkeypatch.setattr(
        file_operation_tools, "_resolve_sandbox_config", lambda: str(sandbox)
    )


@pytest.fixture
def hub(monkeypatch, tmp_path):
    """A real control-plane service over a real permission store."""
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    monkeypatch.chdir(workspace)
    gate = {"on": True}

    def tool_setting(section, key, default=None):
        if (section, key) == ("tools", ltp.CHARACTER_TOOLS_GATE_KEY):
            return gate["on"]
        return default

    monkeypatch.setattr(ltp, "get_cli_setting", tool_setting)
    monkeypatch.setattr(
        control_plane_module, "get_cli_setting", lambda s, k, d=None: d
    )
    monkeypatch.setattr(
        local_server_tools, "resolve_server_workspace_root", lambda: workspace
    )
    service = UnifiedMCPControlPlaneService(
        target_store=None, context_store=None, local_service=None, server_service=None
    )
    service._permission_store = MCPPermissionStore(tmp_path / "mcp_permissions.json")
    return SimpleNamespace(service=service, gate=gate, workspace=workspace)


def _rows(service):
    return {tool.name: tool for tool in service.local_hub_tools()}


def test_rows_listed_when_gate_on(hub):
    rows = _rows(hub.service)
    assert CHARACTER_TOOLS <= set(rows)
    for name in CHARACTER_TOOLS:
        assert rows[name].server_key == "local:__local__"
        # Console-only: listed for permissions, never executable from the hub.
        assert rows[name].executable is False
    assert rows["character_save"].tags == ("mutates",)


def test_rows_absent_when_gate_off(hub):
    hub.gate["on"] = False
    assert CHARACTER_TOOLS.isdisjoint(_rows(hub.service))


def _console(monkeypatch, hub, answer=None):
    """The Console's real local-provider composition over a real card DB.

    ``answer`` is what the approval card returns for every pending row;
    ``None`` means nobody answers (the call times out).
    """
    monkeypatch.setattr(
        controller_mod,
        "get_cli_setting",
        lambda s, k=None, d=None: True if (s, k) == ("console", "local_tools_enabled") else d,
    )
    db = CharactersRAGDB(":memory:", client_id="test")
    local = LocalCharacterPersonaService(db=db)
    card_id = local.create_character({"name": "Aria", "description": "A pilot"})["id"]
    controller = _bare_controller(
        SimpleNamespace(
            unified_mcp_service=hub.service,
            local_character_persona_service=local,
            post_message=lambda _message: True,
        )
    )
    controller.store = persisted_console_store()
    controller._character_read_guards = {}
    session = controller.store.create_session(runtime_backend="local")
    approvals: list = []

    def request_mcp_approvals(pending, *, session_id=None):
        approvals.extend(pending)
        return {} if answer is None else {p.llm_name: answer for p in pending}

    controller.request_mcp_approvals = request_mcp_approvals
    provider, _hook = _compose_local_provider(controller, session.id)
    assert provider is not None
    return provider, approvals, card_id


def _allow_in_hub(service, name):
    """Set Allow exactly the way the hub's Permissions row does."""
    row = _rows(service)[name]
    service.set_tool_state(row.server_key, row.name, "allow", tool=row)


@pytest.mark.parametrize("name", ["character_search", "character_get"])
def test_hub_allow_lets_the_read_run_in_the_console_without_a_card(
    monkeypatch, hub, name
):
    provider, approvals, card_id = _console(monkeypatch, hub)
    args = {"id": card_id} if name == "character_get" else {}

    # Default posture: the read asks.
    assert provider.pending_gate_for(name, args) is not None

    _allow_in_hub(hub.service, name)

    assert provider.pending_gate_for(name, args) is None
    result = provider.invoke(f"local:{name}", args)
    assert approvals == []
    assert result.ok is True
    assert json.loads(result.content)["status"] == "ok"


def test_character_save_still_asks_every_call_when_set_to_allow(monkeypatch, hub):
    provider, approvals, _card_id = _console(monkeypatch, hub)
    _allow_in_hub(hub.service, "character_save")

    # The hub shows the save floored to Ask, not a plain Allow.
    row = _rows(hub.service)["character_save"]
    state = hub.service.gate_tool_test(row)
    assert state.state == "ask" and state.risk_floored is True

    for attempt in range(2):
        gate = provider.pending_gate_for("character_save", {"name": f"Nova{attempt}"})
        assert gate is not None and gate.reason == "risk_floored"
        result = provider.invoke("local:character_save", {"name": f"Nova{attempt}"})
        assert result.ok is False  # unanswered card: nothing saved
    assert [p.tool_name for p in approvals] == ["character_save", "character_save"]


def test_hub_inspector_notice_names_the_every_call_floor():
    # An explicit Allow floored to Ask must not claim the default was inherited.
    from tldw_chatbook.MCP.permission_store import EffectiveToolState
    from tldw_chatbook.UI.MCP_Modules.mcp_inspector import _risk_floored_notice

    explicit = EffectiveToolState("ask", "tool_override", risk_floored=True)
    inherited = EffectiveToolState("ask", "global_default", risk_floored=True)
    assert _risk_floored_notice(explicit) == "Asks on every call, even when set to Allow."
    assert "inherited default" in _risk_floored_notice(inherited)


# -- Fix round: the save card offers only Approve once / Deny ---------------

_SAVE = ("local:__local__", "character_save")


def _no_standing_save_grant(service):
    assert service.is_session_approved(*_SAVE) is False
    assert service.permission_store.get_tool_entry(*_SAVE) is None


def test_save_card_offers_only_approve_once_or_deny(monkeypatch, hub):
    provider, _approvals, card_id = _console(monkeypatch, hub)
    save = provider.pending_gate_for("character_save", {"name": "Nova"})
    assert save.options == ("approve_once", "deny")
    # The reads keep the ordinary whole-tool choices.
    read = provider.pending_gate_for("character_get", {"id": card_id})
    assert "approve_session" in read.options and "always_allow" in read.options
    # A session grant from any other path is not honoured for the save.
    hub.service.approve_for_session(*_SAVE)
    assert provider.pending_gate_for("character_save", {"name": "Nova"}) is not None


@pytest.mark.parametrize("answer", ["approve_once", "approve_session", "always_allow"])
def test_the_next_save_still_asks_after_one_is_approved(monkeypatch, hub, answer):
    # approve_session / always_allow cannot be picked on the narrowed card;
    # a stale or forged one must still count as this call only.
    provider, approvals, _card_id = _console(monkeypatch, hub, answer=answer)
    for attempt in range(2):
        result = provider.invoke("local:character_save", {"name": f"Nova{attempt}"})
        assert result.ok is True
        assert json.loads(result.content)["status"] == "saved"
    assert [p.tool_name for p in approvals] == ["character_save", "character_save"]
    _no_standing_save_grant(hub.service)


@pytest.mark.parametrize("forged", ["approve_session", "always_allow"])
def test_forged_stamp_writes_no_grant_and_the_next_turn_asks(monkeypatch, hub, forged):
    # The Console's batch-review path: a stamped verdict applied at invoke.
    from tldw_chatbook.Agents.run_context import use_run_id

    provider, approvals, _card_id = _console(monkeypatch, hub)
    provider.apply_batch_decisions("run-forged", {"character_save": forged})
    with use_run_id("run-forged"):
        first = provider.invoke("local:character_save", {"name": "Nova"})
    assert first.ok is True
    _no_standing_save_grant(hub.service)

    # Next turn: the review hook clears the run's stamps on entry.
    provider.apply_batch_decisions("run-forged", {})
    with use_run_id("run-forged"):
        second = provider.invoke("local:character_save", {"name": "Vega"})
    assert second.ok is False  # asked again; nobody answered
    assert [p.tool_name for p in approvals] == ["character_save"]


# -- Fix round: Tool Pack export carries the character rules ----------------


class _NoServers:
    """The v1 registry's two local-control reads, with nothing registered."""

    def get_inventory(self):
        return {"tools": []}

    def get_external_servers(self):
        return []


def test_tool_pack_export_carries_a_stored_character_rule(hub):
    from tldw_chatbook.Tool_Packs.catalog_snapshot import PermissionInventoryRegistry
    from tldw_chatbook.Tool_Packs.export import ToolPackExportService

    _allow_in_hub(hub.service, "character_get")
    registry = PermissionInventoryRegistry.v1(_NoServers(), fallback_root=hub.workspace)
    review = ToolPackExportService(hub.service.permission_store, registry).capture(
        profile_id="default", display_name="Characters", suggested_id="characters"
    )
    rules = {
        (rule.server_key, rule.tool_name): rule.state for rule in review.payload.tools
    }
    assert ("local:__local__", "character_get") not in review.omitted_allow_ask
    assert rules[("local:__local__", "character_get")] == "allow"
    assert rules[("local:__local__", "character_save")] == "ask"


# -- Reachability: can a second character_save run on another call's answer? --


def _native_save(call_id, name):
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": "character_save", "arguments": json.dumps({"name": name})},
    }


class _ScriptedChat:
    def __init__(self, replies):
        self.replies = list(replies)

    def __call__(self, **_kwargs):
        item = self.replies.pop(0)
        message = item if isinstance(item, dict) else {"content": item}
        return {"choices": [{"message": message}]}


def _run_saves(monkeypatch, hub, tmp_path, answers):
    """One real AgentService turn over the Console's provider + review hook.

    The model saves twice in ONE batch (native calls a, b), then once more
    in a LATER step of the same run (call c). ``answers`` maps call_id to
    what the card returns for that row -- the real card keys every row by
    its call_id, and the runtime gives every reviewed call one.
    """
    from tldw_chatbook.Agents.agent_models import AgentConfig
    from tldw_chatbook.Agents.agent_service import AgentService
    from tldw_chatbook.Agents.tool_catalog import (
        BuiltinToolProvider,
        ToolCatalogRegistry,
    )
    from tldw_chatbook.Chat.console_chat_controller import build_local_review_hook

    provider, approvals, _card_id = _console(monkeypatch, hub)
    rounds: list[list[str]] = []
    controller_request = provider._approval_callback  # the bound card bridge

    def card(pending):
        rounds.append([row.call_id for row in pending])
        controller_request(pending)  # keeps the approvals record honest
        return {row.call_id: answers.get(row.call_id, "deny") for row in pending}

    registry = ToolCatalogRegistry()
    registry.register_provider(BuiltinToolProvider())
    registry.register_provider(provider)
    chat = _ScriptedChat(
        [
            {"content": None, "tool_calls": [_native_save("a", "Ada"), _native_save("b", "Bea")]},
            {"content": None, "tool_calls": [_native_save("c", "Cy")]},
            "done",
        ]
    )
    service = AgentService(
        db=owned_agent_runs_db(tmp_path / "runs.db", client_id="test"),
        registry=registry,
        chat_call=chat,
        review_tool_calls=build_local_review_hook(provider, card),
        review_state_scope=provider.stamp_scope,
    )
    _run_id, outcome = service.run_turn(
        conversation_id="c",
        messages=[{"role": "user", "content": "save three characters"}],
        config=AgentConfig(
            model="test-model",
            system_prompt="You are helpful.",
            allowed_tools=("character_save",),
        ),
        api_endpoint="openai",
        should_cancel=lambda: False,
    )
    results = [s.result for s in outcome.steps if s.kind == "tool_result"]
    return rounds, results, approvals


def test_every_runtime_save_call_is_answered_by_its_own_card_row(monkeypatch, hub, tmp_path):
    rounds, results, approvals = _run_saves(
        monkeypatch, hub, tmp_path, {"a": "approve_once", "b": "approve_once", "c": "approve_once"}
    )
    # One card per step; one row per call; no fallback card was needed.
    assert rounds == [["a", "b"], ["c"]]
    assert len(approvals) == 3
    assert [json.loads(r)["status"] for r in results] == ["saved", "saved", "saved"]


def test_a_denied_row_is_not_carried_by_its_approved_sibling(monkeypatch, hub, tmp_path):
    rounds, results, _approvals = _run_saves(
        monkeypatch, hub, tmp_path, {"a": "approve_once", "b": "deny", "c": "deny"}
    )
    assert rounds == [["a", "b"], ["c"]]
    assert json.loads(results[0])["status"] == "saved"
    assert "saved" not in results[1] and "saved" not in results[2]
