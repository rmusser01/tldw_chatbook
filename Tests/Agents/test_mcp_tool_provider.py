"""Tests for `tldw_chatbook.Agents.mcp_tool_provider.MCPToolProvider` (task-201).

Uses a small fake service whose method signatures mirror
`UnifiedMCPControlPlaneService`'s real ones exactly (no `**kwargs` masking)
so a signature drift in the provider under test would fail loudly here
rather than being hidden by a permissive fake.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import threading
import time
from types import SimpleNamespace

import pytest

import tldw_chatbook.Agents.mcp_tool_provider as mcp_tool_provider_module
from tldw_chatbook.Agents.mcp_tool_provider import (
    DENY_REFUSAL,
    KILL_SWITCH_REFUSAL,
    MCPPendingCall,
    MCPToolProvider,
    NON_TEXT_PLACEHOLDER,
    TIMEOUT_REFUSAL,
    USER_DENY_REFUSAL,
    UNRESOLVED_REFUSAL,
)
from tldw_chatbook.Agents.run_context import use_run_id
from tldw_chatbook.MCP.execution_log import POLICY_DENIED_DECISION
from tldw_chatbook.MCP.hub_tool_catalog import HubTool
from tldw_chatbook.MCP.permission_store import EffectiveToolState, definition_hash
from Tests.Chat.console_controller_factory import bind_app


def _catalog_record(
    profile_id: str, tools: list[dict], *, is_connected: bool = True
) -> dict:
    return {
        "profile_id": profile_id,
        "is_connected": is_connected,
        "discovery_snapshot": {"tools": tools},
    }


def _tool_dict(
    name: str, description: str = "", input_schema: dict | None = None
) -> dict:
    raw = {"name": name, "description": description}
    if input_schema is not None:
        raw["inputSchema"] = input_schema
    return raw


class FakeMCPService:
    """Mirrors the real `UnifiedMCPControlPlaneService` seams `MCPToolProvider` consumes."""

    def __init__(
        self,
        *,
        kill_switch: bool = False,
        catalog_records: list[dict] | None = None,
        inventory: dict | None = None,
        states: dict[tuple[str, str], EffectiveToolState] | None = None,
        default_state: EffectiveToolState | None = None,
        tool_call_timeout: float = 5.0,
        execute_result: dict | None = None,
        execute_raises: Exception | None = None,
        execute_delay: float = 0.0,
    ) -> None:
        self.kill_switch = kill_switch
        self.catalog_records = catalog_records or []
        self.inventory = inventory if inventory is not None else {"tools": []}
        self.states = states or {}
        self.default_state = default_state or EffectiveToolState(
            state="ask", origin="global_default"
        )
        self.tool_call_timeout = tool_call_timeout
        self.execute_result = (
            execute_result
            if execute_result is not None
            else {"content": [{"type": "text", "text": "ok"}]}
        )
        self.execute_raises = execute_raises
        self.execute_delay = execute_delay

        self.local_service = SimpleNamespace(get_inventory=lambda: self.inventory)
        self.session_approvals: set[tuple[str, str]] = set()
        self.set_tool_state_calls: list[tuple] = []
        self.add_arg_rule_calls: list = []
        self.arg_rule_matches: list = []
        self.approve_for_session_calls: list[tuple] = []
        self.record_tool_decision_calls: list[tuple] = []
        self.execute_calls: list[tuple] = []
        # Task 4 (PR-T3): `registered_argument_names` recorded separately
        # from `execute_calls` -- that 5-tuple's shape is pinned by many
        # pre-existing exact-equality assertions (mirrors `decision_calls`'
        # own precedent above in the sibling `ToolTestHubService` fake).
        self.execute_registered_argument_names_calls: list[set[str] | None] = []

    def get_kill_switch(self) -> bool:
        return self.kill_switch

    async def local_external_catalog(self) -> list[dict]:
        return self.catalog_records

    def effective_tool_states(
        self, tools: list[HubTool]
    ) -> dict[tuple[str, str], EffectiveToolState]:
        return {
            (t.server_key, t.name): self.states.get(
                (t.server_key, t.name), self.default_state
            )
            for t in tools
        }

    def gate_tool_test(self, tool: HubTool) -> EffectiveToolState:
        return self.states.get((tool.server_key, tool.name), self.default_state)

    def approve_for_session(self, server_key: str, tool_name: str) -> None:
        self.approve_for_session_calls.append((server_key, tool_name))
        self.session_approvals.add((server_key, tool_name))

    def is_session_approved(self, server_key: str, tool_name: str) -> bool:
        return (server_key, tool_name) in self.session_approvals

    # TASK-26012: exact-args allow rules
    def arg_rule_allows_call(self, tool, args, *, profile_id="default") -> bool:
        return dict(args) in getattr(self, "arg_rule_matches", [])

    def add_tool_arg_rule(
        self, server_key, tool_name, *, args, tool=None, profile_id="default"
    ) -> None:
        self.add_arg_rule_calls.append((server_key, tool_name, dict(args), tool))

    def set_tool_state(
        self, server_key: str, tool_name: str, ui_state, *, tool=None
    ) -> None:
        self.set_tool_state_calls.append((server_key, tool_name, ui_state, tool))

    def record_tool_decision(
        self,
        server_key: str,
        tool_name: str,
        *,
        decision: str,
        initiator: str = "agent",
        error: str | None = None,
    ) -> None:
        self.record_tool_decision_calls.append(
            (server_key, tool_name, decision, initiator, error)
        )

    def _tool_call_timeout(self) -> float:
        return self.tool_call_timeout

    async def execute_hub_tool(
        self,
        server_key: str,
        tool_name: str,
        arguments: dict | None = None,
        *,
        initiator: str = "test",
        decision: str = "allowed",
        timeout_seconds: float | None = None,
        registered_argument_names: set[str] | None = None,
        approval_definition_hash: str | None = None,
    ) -> dict:
        self.execute_calls.append(
            (server_key, tool_name, dict(arguments or {}), initiator, decision)
        )
        self.execute_registered_argument_names_calls.append(registered_argument_names)
        self.last_approval_definition_hash = approval_definition_hash
        if self.execute_delay:
            await asyncio.sleep(self.execute_delay)
        if self.execute_raises is not None:
            raise self.execute_raises
        return self.execute_result


#: PR2a Task 5: verdict stamps are keyed by RUN. Every test in this file
#: exercises a single run, so it stamps and reads under this one id.
RUN = "run-1"


@pytest.fixture(autouse=True)
def _dispatching_run():
    """Bind ``RUN`` as the dispatching run for every test in this module.

    ``invoke()`` reads the run whose call it is executing from
    ``run_context`` (bound in production by ``AgentService`` around each
    invocation), so a test that stamps a verdict for ``RUN`` and then calls
    ``invoke()`` must be running as ``RUN`` -- exactly as production does.
    Assertions are unchanged: a stamp this run made is a stamp this run
    consumes.
    """
    with use_run_id(RUN):
        yield


@pytest.fixture
def running_loop():
    """A real event loop running forever in a background thread (the "main loop" stand-in)."""
    loop = asyncio.new_event_loop()
    ready = threading.Event()

    def _run():
        asyncio.set_event_loop(loop)
        loop.call_soon(ready.set)
        loop.run_forever()

    thread = threading.Thread(target=_run, daemon=True)
    thread.start()
    assert ready.wait(timeout=2), "background loop failed to start"
    yield loop
    loop.call_soon_threadsafe(loop.stop)
    thread.join(timeout=2)
    loop.close()


def _compose(provider: MCPToolProvider) -> None:
    asyncio.run(provider.compose_catalog())


# ---------------------------------------------------------------------------
# compose_catalog
# ---------------------------------------------------------------------------


def test_compose_catalog_kill_switch_on_yields_empty_catalog():
    service = FakeMCPService(
        kill_switch=True,
        catalog_records=[_catalog_record("srv", [_tool_dict("run")])],
    )
    provider = MCPToolProvider(service=service, main_loop=asyncio.new_event_loop())
    _compose(provider)
    assert provider.list_catalog() == []
    assert provider.not_connected_count == 0


def test_compose_catalog_filters_deny_state():
    service = FakeMCPService(
        catalog_records=[
            _catalog_record("srv", [_tool_dict("keep"), _tool_dict("drop")])
        ],
        states={
            ("local:srv", "keep"): EffectiveToolState(
                state="allow", origin="tool_override"
            ),
            ("local:srv", "drop"): EffectiveToolState(
                state="deny", origin="tool_override"
            ),
        },
    )
    provider = MCPToolProvider(service=service, main_loop=asyncio.new_event_loop())
    _compose(provider)
    names = {e.name for e in provider.list_catalog()}
    assert any("keep" in n for n in names)
    assert not any("drop" in n for n in names)


def test_compose_catalog_rejects_same_id_with_changed_definition():
    original_schema = {
        "type": "object",
        "properties": {"path": {"type": "string"}},
    }
    changed_schema = {
        "type": "object",
        "properties": {"path": {"type": "string"}, "write": {"type": "boolean"}},
    }
    tool_id = "local:srv::run"
    maximum = {
        tool_id: definition_hash("original", original_schema),
    }
    service = FakeMCPService(
        catalog_records=[
            _catalog_record("srv", [_tool_dict("run", "changed", changed_schema)])
        ],
        default_state=EffectiveToolState(state="allow", origin="tool_override"),
    )
    provider = MCPToolProvider(
        service=service,
        main_loop=asyncio.new_event_loop(),
        maximum_tool_ids=frozenset(maximum),
        maximum_definition_hashes=maximum,
    )

    _compose(provider)

    assert provider.list_catalog() == []

    service.catalog_records = [
        _catalog_record("srv", [_tool_dict("run", "original", original_schema)])
    ]
    exact_provider = MCPToolProvider(
        service=service,
        main_loop=asyncio.new_event_loop(),
        maximum_tool_ids=frozenset(maximum),
        maximum_definition_hashes=maximum,
    )
    _compose(exact_provider)

    assert [entry.name for entry in exact_provider.list_catalog()] == [
        "mcp__srv__run"
    ]


def test_compose_catalog_includes_builtin_inventory():
    service = FakeMCPService(
        inventory={"tools": [{"name": "calc", "description": "adds"}]}
    )
    provider = MCPToolProvider(service=service, main_loop=asyncio.new_event_loop())
    _compose(provider)
    names = {e.name for e in provider.list_catalog()}
    assert any("calc" in n for n in names)


def test_compose_catalog_dedupes_colliding_llm_names():
    # "server.1" and "server_1" both sanitize to "server_1" -- a genuine
    # post-sanitization collision, exercising the T1 handoff requirement:
    # names are computed for ALL tools first, then ONE dedupe_names() pass
    # runs over the whole list.
    service = FakeMCPService(
        catalog_records=[
            _catalog_record("server.1", [_tool_dict("run")]),
            _catalog_record("server_1", [_tool_dict("run")]),
        ]
    )
    provider = MCPToolProvider(service=service, main_loop=asyncio.new_event_loop())
    _compose(provider)
    names = [e.name for e in provider.list_catalog()]
    assert len(names) == 2
    assert len(set(names)) == 2
    assert names[0] == "mcp__server_1__run"
    assert names[1] == "mcp__server_1__run_2"


def test_not_connected_count_counts_distinct_eligible_stale_servers():
    service = FakeMCPService(
        catalog_records=[
            _catalog_record("a", [_tool_dict("t1")], is_connected=False),
            _catalog_record("b", [_tool_dict("t2")], is_connected=False),
            _catalog_record("c", [_tool_dict("t3")], is_connected=True),
        ],
        states={
            ("local:b", "t2"): EffectiveToolState(state="deny", origin="tool_override")
        },
    )
    provider = MCPToolProvider(service=service, main_loop=asyncio.new_event_loop())
    _compose(provider)
    # Server "b" is stale but its only tool is denied (ineligible) -> must
    # not count. Only server "a" (stale + eligible) counts.
    assert provider.not_connected_count == 1


# ---------------------------------------------------------------------------
# list_catalog / load_schema
# ---------------------------------------------------------------------------


def test_load_schema_defaults_missing_input_schema_to_empty_object():
    service = FakeMCPService(
        catalog_records=[_catalog_record("srv", [_tool_dict("run")])]
    )
    provider = MCPToolProvider(service=service, main_loop=asyncio.new_event_loop())
    _compose(provider)
    tool_id = provider.list_catalog()[0].id
    schema = provider.load_schema(tool_id)
    assert schema.parameters == {"type": "object", "properties": {}}
    assert schema.id == tool_id
    assert schema.name == tool_id


def test_load_schema_passes_through_existing_input_schema():
    raw_schema = {
        "type": "object",
        "properties": {"q": {"type": "string"}},
        "required": ["q"],
    }
    service = FakeMCPService(
        catalog_records=[
            _catalog_record("srv", [_tool_dict("run", input_schema=raw_schema)])
        ]
    )
    provider = MCPToolProvider(service=service, main_loop=asyncio.new_event_loop())
    _compose(provider)
    tool_id = provider.list_catalog()[0].id
    schema = provider.load_schema(tool_id)
    assert schema.parameters == raw_schema


def test_load_schema_unknown_id_raises_key_error():
    provider = MCPToolProvider(
        service=FakeMCPService(), main_loop=asyncio.new_event_loop()
    )
    with pytest.raises(KeyError):
        provider.load_schema("mcp__nope__run")


# ---------------------------------------------------------------------------
# apply_batch_decisions / stamped_decision
# ---------------------------------------------------------------------------


def test_apply_batch_decisions_then_stamped_decision_is_a_peek_not_a_pop():
    # Finding F1: stamped_decision() must NOT consume the stamp -- every
    # call sharing an llm_name within the same turn has to see the same
    # verdict, so reading it twice must return the same value both times.
    provider = MCPToolProvider(
        service=FakeMCPService(), main_loop=asyncio.new_event_loop()
    )
    provider.apply_batch_decisions(RUN, {"mcp__srv__run": "deny"})
    assert provider.stamped_decision(RUN, "mcp__srv__run") == "deny"
    assert provider.stamped_decision(RUN, "mcp__srv__run") == "deny"


def test_apply_batch_decisions_replaces_rather_than_merges_prior_stamps():
    # Finding F1: apply_batch_decisions is called once per turn (even with
    # `{}` when nothing needed gating) specifically so a stamp from an
    # earlier turn can never survive into a later one via a stale merge.
    provider = MCPToolProvider(
        service=FakeMCPService(), main_loop=asyncio.new_event_loop()
    )
    provider.apply_batch_decisions(RUN, {"mcp__srv__run": "approve_once"})
    assert provider.stamped_decision(RUN, "mcp__srv__run") == "approve_once"

    provider.apply_batch_decisions(RUN, {})  # next turn: nothing needed gating
    assert provider.stamped_decision(RUN, "mcp__srv__run") is None


def test_compose_catalog_clears_stale_stamped_decisions():
    # Finding 3: stale stamps for tools not in the new catalog should be
    # cleared on recompose to prevent auto-approval of old tool names.
    service = FakeMCPService(
        catalog_records=[_catalog_record("srv", [_tool_dict("run")])],
    )
    provider = MCPToolProvider(service=service, main_loop=asyncio.new_event_loop())
    _compose(provider)

    # Stamp a bogus tool name not in the catalog.
    bogus_name = "mcp__srv__nonexistent"
    provider.apply_batch_decisions(RUN, {bogus_name: "approve_once"})
    assert provider.stamped_decision(RUN, bogus_name) == "approve_once"

    # Recompose: stale decision should be cleared.
    _compose(provider)
    assert provider.stamped_decision(RUN, bogus_name) is None


# ---------------------------------------------------------------------------
# pending_gate_for
# ---------------------------------------------------------------------------


def test_pending_gate_for_returns_none_for_allow_and_deny():
    # Both tools start "ask" (the default) so BOTH survive compose_catalog's
    # own deny-filter and land in the catalog. pending_gate_for() re-resolves
    # the gate FRESH per call (never trusts the compose-time cache) --
    # mutating state after compose is exactly what this observes, and
    # mirrors invoke()'s own fresh-gate design.
    service = FakeMCPService(
        catalog_records=[
            _catalog_record(
                "srv", [_tool_dict("allowed_tool"), _tool_dict("denied_tool")]
            )
        ],
    )
    provider = MCPToolProvider(service=service, main_loop=asyncio.new_event_loop())
    _compose(provider)
    by_name = {e.name: e.id for e in provider.list_catalog()}
    allow_id = next(v for k, v in by_name.items() if "allowed_tool" in k)
    deny_id = next(v for k, v in by_name.items() if "denied_tool" in k)

    service.states[("local:srv", "allowed_tool")] = EffectiveToolState(
        state="allow", origin="tool_override"
    )
    service.states[("local:srv", "denied_tool")] = EffectiveToolState(
        state="deny", origin="tool_override"
    )

    assert provider.pending_gate_for(allow_id, {}) is None
    assert provider.pending_gate_for(deny_id, {}) is None


def test_pending_gate_for_ask_reports_config_changed_and_risk_floored_reasons():
    service = FakeMCPService(
        catalog_records=[
            _catalog_record("srv", [_tool_dict("cfg"), _tool_dict("risky")])
        ],
        states={
            ("local:srv", "cfg"): EffectiveToolState(
                state="ask", origin="tool_override", config_changed=True
            ),
            ("local:srv", "risky"): EffectiveToolState(
                state="ask", origin="server_default", risk_floored=True
            ),
        },
    )
    provider = MCPToolProvider(service=service, main_loop=asyncio.new_event_loop())
    _compose(provider)
    by_name = {e.name: e.id for e in provider.list_catalog()}
    cfg_id = next(v for k, v in by_name.items() if "cfg" in k)
    risky_id = next(v for k, v in by_name.items() if "risky" in k)

    pending_cfg = provider.pending_gate_for(cfg_id, {"a": 1})
    pending_risky = provider.pending_gate_for(risky_id, {})

    assert isinstance(pending_cfg, MCPPendingCall)
    assert pending_cfg.reason == "config_changed"
    assert pending_cfg.arguments == {"a": 1}
    assert pending_risky.reason == "risk_floored"


def test_pending_gate_for_plain_ask_reason():
    service = FakeMCPService(
        catalog_records=[_catalog_record("srv", [_tool_dict("run")])]
    )
    provider = MCPToolProvider(service=service, main_loop=asyncio.new_event_loop())
    _compose(provider)
    tool_id = provider.list_catalog()[0].id
    pending = provider.pending_gate_for(tool_id, {})
    assert pending.reason == "ask"


def test_unapplied_input_rules_only_add_a_display_hint(monkeypatch):
    service = FakeMCPService(
        catalog_records=[_catalog_record("srv", [_tool_dict("run")])]
    )
    with asyncio.Runner() as runner:
        provider = MCPToolProvider(service=service, main_loop=runner.get_loop())
        _compose(provider)
        tool_id = provider.list_catalog()[0].id
        calls = []

        def lookup(server_key, tool_name, *, profile_id):
            calls.append((tool_name, profile_id))
            return [{"args_json": "private rule body"}]

        monkeypatch.setattr(service, "list_tool_arg_rules", lookup, raising=False)
        pending = provider.pending_gate_for(tool_id, {})
        assert calls == [("run", "default")]
        assert pending.reason == "ask"
        assert pending.presentation_authority.has_saved_inputs
        assert "private rule body" not in repr(pending.presentation_authority)

        def unavailable(*args, **kwargs):
            raise OSError

        monkeypatch.setattr(service, "list_tool_arg_rules", unavailable)
        pending = provider.pending_gate_for(tool_id, {})
        assert pending.reason == "ask"
        assert not pending.presentation_authority.has_saved_inputs


def test_pending_gate_for_builtin_writer_carries_the_mutation_effect(monkeypatch):
    """Qodo #1 (task-32278): a mutating BUILT-IN reaching this provider path
    rendered no blast radius at all.

    `hub_tool_catalog.builtin_tools_from_inventory` hard-codes `tags=()` --
    a load-bearing invariant for `permission_store.
    BY_KEY_HASH_FREE_SERVER_KEYS`, not an oversight -- and the local MCP
    manifest carries no risk metadata, so `approval_effects_for_tool` saw
    nothing to derive from and `create_note`/`library_save_note` rows shipped
    without the "Effects: may modify local data" line their write deserves.
    Reads must stay unaffected.
    """
    from tldw_chatbook.Agents import builtin_tool_gate
    from tldw_chatbook.Widgets.Chat_Widgets.chat_approval_card import (
        format_approval_effects,
    )

    # TASK-34100.13: the built-in create_note is offered only while its
    # native gate ([tools] create_note_enabled) is on.
    monkeypatch.setattr(
        builtin_tool_gate,
        "_gate_config_snapshot",
        lambda: ({"create_note_enabled": True}, {}),
    )
    service = FakeMCPService(
        inventory={
            "tools": [
                _tool_dict("library_save_note"),
                _tool_dict("create_note"),
                _tool_dict("library_list_notes"),
            ]
        }
    )
    provider = MCPToolProvider(service=service, main_loop=asyncio.new_event_loop())
    _compose(provider)
    pending = {
        entry.name.rsplit("__", 1)[-1]: provider.pending_gate_for(entry.id, {})
        for entry in provider.list_catalog()
    }

    assert pending["library_save_note"].effects == ("mutates_local",)
    assert pending["create_note"].effects == ("mutates_local",)
    assert pending["library_list_notes"].effects == ()
    # The card's own rendering, not just the tuple: this is the sentence the
    # user reads before deciding.
    assert format_approval_effects(
        {"effects": pending["create_note"].effects}
    ) == "Effects: may modify local data"
    assert format_approval_effects({"effects": pending["library_list_notes"].effects}) == ""


def test_builtin_writer_effect_never_changes_the_permission_layer():
    """The effect recovery above is card copy ONLY.

    Carrying real risk tags on a built-in `HubTool` instead would newly floor
    it to `ask` on one resolver while `resolve_effective_state_by_key()`'s
    `BY_KEY_HASH_FREE_SERVER_KEYS` exemption kept returning an un-floored
    `allow` -- the divergence `Tests/MCP/test_hub_tool_catalog.py`'s tripwire
    exists to catch. Pin that the shipped fix leaves `tags` empty.
    """
    service = FakeMCPService(inventory={"tools": [_tool_dict("library_save_note")]})
    provider = MCPToolProvider(service=service, main_loop=asyncio.new_event_loop())
    _compose(provider)

    tool, _state = provider._entry_by_llm_name[provider.list_catalog()[0].name]
    assert tool.server_key == "builtin:tldw_chatbook"
    assert tool.tags == ()


def _character_tools_provider(running_loop, runtime_source_provider):
    """A composed provider over ADR-183's built-in create/list character tools."""
    allow = EffectiveToolState(state="allow", origin="tool_override")
    service = FakeMCPService(
        inventory={
            "tools": [_tool_dict("create_character"), _tool_dict("list_characters")]
        },
        states={
            ("builtin:tldw_chatbook", "create_character"): allow,
            ("builtin:tldw_chatbook", "list_characters"): allow,
        },
        execute_result={"content": [{"type": "text", "text": "ok"}]},
    )
    provider = MCPToolProvider(
        service=service,
        main_loop=running_loop,
        runtime_source_provider=runtime_source_provider,
    )
    _compose(provider)
    ids = [entry.id for entry in provider.list_catalog()]
    write_id = next(tool_id for tool_id in ids if tool_id.endswith("create_character"))
    read_id = next(tool_id for tool_id in ids if tool_id.endswith("list_characters"))
    return service, provider, write_id, read_id


def test_server_session_refuses_builtin_character_write(running_loop):
    """TASK-33106: a server-backed session cannot write local cards via MCP.

    The refusal matches the Console's own character tools, the write never
    reaches the in-process runtime, and the audit row is a policy refusal
    with the reason as its error. Reads still run.

    Args:
        running_loop: The provider's main loop.
    """
    from tldw_chatbook.Tools.character_tool_service import SERVER_REFUSAL

    service, provider, write_id, read_id = _character_tools_provider(
        running_loop, lambda: "server"
    )

    write = provider.invoke(write_id, {"name": "Ada"})
    read = provider.invoke(read_id, {})

    assert write.ok is False
    assert write.error == SERVER_REFUSAL
    assert read.ok is True
    assert [call[1] for call in service.execute_calls] == ["list_characters"]
    assert service.record_tool_decision_calls == [
        ("builtin:tldw_chatbook", "create_character", "denied-policy", "agent", SERVER_REFUSAL)
    ]


def test_server_session_character_write_is_never_asked_and_persists_no_grant(
    running_loop,
):
    """TASK-33106 (Qodo #2909): no card, and no grant outlives the refusal.

    An `ask`-state character write in a server session gets no approval row,
    so the user is never asked about a call that cannot run. A stamped
    "always_allow" (or session approval) is not applied either: `invoke()`
    refuses before `_apply_verdict` could persist it.

    Args:
        running_loop: The provider's main loop.
    """
    from tldw_chatbook.Tools.character_tool_service import SERVER_REFUSAL

    service = FakeMCPService(
        inventory={"tools": [_tool_dict("create_character")]},
        default_state=EffectiveToolState(state="ask", origin="global_default"),
    )
    provider = MCPToolProvider(
        service=service, main_loop=running_loop, runtime_source_provider=lambda: "server"
    )
    _compose(provider)
    write_id = provider.list_catalog()[0].id

    assert provider.pending_gate_for(write_id, {"name": "Ada"}) is None

    for verdict in ("always_allow", "approve_session"):
        provider.apply_batch_decisions("run-1", {write_id: verdict})
        with use_run_id("run-1"):
            result = provider.invoke(write_id, {"name": "Ada"})
        assert result.ok is False and result.error == SERVER_REFUSAL
    assert service.set_tool_state_calls == []
    assert service.session_approvals == set()
    assert service.execute_calls == []


def test_backend_switched_before_execution_still_refuses(running_loop):
    """TASK-33106: `_execute` re-checks, for a session switched mid-call.

    Args:
        running_loop: The provider's main loop.
    """
    from tldw_chatbook.Tools.character_tool_service import SERVER_REFUSAL

    sources = iter(["local", "server"])
    service, provider, write_id, _read_id = _character_tools_provider(
        running_loop, lambda: next(sources)
    )

    result = provider.invoke(write_id, {"name": "Ada"})

    assert result.ok is False and result.error == SERVER_REFUSAL
    assert service.execute_calls == []
    assert service.record_tool_decision_calls == [
        ("builtin:tldw_chatbook", "create_character", "allowed", "agent", SERVER_REFUSAL)
    ]


@pytest.mark.parametrize("source", [None, "local"])
def test_local_or_unbound_session_keeps_builtin_character_write(running_loop, source):
    """TASK-33106: a local session, or a provider built without a session, writes.

    Args:
        running_loop: The provider's main loop.
        source: The session's runtime source; ``None`` wires no provider.
    """
    service, provider, write_id, _read_id = _character_tools_provider(
        running_loop, None if source is None else (lambda: source)
    )

    assert provider.invoke(write_id, {"name": "Ada"}).ok is True
    assert [call[1] for call in service.execute_calls] == ["create_character"]


def test_unreadable_session_source_refuses_builtin_character_write(running_loop):
    """TASK-33106: a session lookup that raises fails closed, never raises.

    Args:
        running_loop: The provider's main loop.
    """

    def _raise() -> str:
        raise RuntimeError("session store unavailable")

    service, provider, write_id, _read_id = _character_tools_provider(running_loop, _raise)

    assert provider.invoke(write_id, {"name": "Ada"}).ok is False
    assert service.execute_calls == []


def test_pending_gate_for_unknown_name_returns_none():
    provider = MCPToolProvider(
        service=FakeMCPService(), main_loop=asyncio.new_event_loop()
    )
    assert provider.pending_gate_for("mcp__nope__run", {}) is None


def test_pending_gate_for_returns_none_when_session_approved():
    # Finding I1: "Approve for session" must suppress the approval card on
    # the NEXT turn's `pending_gate_for` call -- the real service's
    # `gate_tool_test` resolves from the permission store only (mirrored
    # here: it never consults `session_approvals`), so `pending_gate_for`
    # itself must consult `is_session_approved` -- without this, the tool
    # re-prompts on every turn even after a session approval.
    service = FakeMCPService(
        catalog_records=[_catalog_record("srv", [_tool_dict("run")])]
    )
    provider = MCPToolProvider(service=service, main_loop=asyncio.new_event_loop())
    _compose(provider)
    tool_id = provider.list_catalog()[0].id
    service.session_approvals.add(("local:srv", "run"))

    assert provider.pending_gate_for(tool_id, {}) is None


# ---------------------------------------------------------------------------
# invoke() -- unknown tool
# ---------------------------------------------------------------------------


def test_invoke_unknown_tool_id_returns_error():
    provider = MCPToolProvider(
        service=FakeMCPService(), main_loop=asyncio.new_event_loop()
    )
    result = provider.invoke("mcp__nope__run", {})
    assert result.ok is False


# ---------------------------------------------------------------------------
# invoke() -- allow path
# ---------------------------------------------------------------------------


def test_invoke_allow_executes_and_returns_content(running_loop):
    service = FakeMCPService(
        catalog_records=[_catalog_record("srv", [_tool_dict("run")])],
        states={
            ("local:srv", "run"): EffectiveToolState(
                state="allow", origin="tool_override"
            )
        },
        execute_result={"content": [{"type": "text", "text": "42"}]},
    )
    provider = MCPToolProvider(service=service, main_loop=running_loop)
    _compose(provider)
    tool_id = provider.list_catalog()[0].id

    result = provider.invoke(tool_id, {"x": 1})

    assert result.ok is True
    assert "42" in result.content
    assert service.execute_calls == [("local:srv", "run", {"x": 1}, "agent", "allowed")]


def test_invoke_passes_registered_argument_names_from_tool_schema(running_loop):
    """Task 4 (PR-T3): `_execute()` derives `registered_argument_names`
    from the resolved `HubTool.input_schema` -- the same schema source the
    Hub workbench's Test Tool form renders from -- and forwards it to
    `execute_hub_tool()` so an agent-initiated call is audited with real
    argument names instead of the pre-Task-4 always-empty `[]`."""
    service = FakeMCPService(
        catalog_records=[
            _catalog_record(
                "srv",
                [
                    _tool_dict(
                        "run",
                        input_schema={
                            "type": "object",
                            "properties": {
                                "x": {"type": "integer"},
                                "y": {"type": "string"},
                            },
                        },
                    )
                ],
            )
        ],
        states={
            ("local:srv", "run"): EffectiveToolState(
                state="allow", origin="tool_override"
            )
        },
    )
    provider = MCPToolProvider(service=service, main_loop=running_loop)
    _compose(provider)
    tool_id = provider.list_catalog()[0].id

    result = provider.invoke(tool_id, {"x": 1})

    assert result.ok is True
    assert service.execute_registered_argument_names_calls == [{"x", "y"}]


def test_invoke_no_input_schema_passes_empty_registered_argument_names(running_loop):
    """A tool with no advertised schema (`_tool_dict()`'s default) still
    reaches `execute_hub_tool()` with a real (empty) set, not `None` --
    `schema_argument_names(None) == set()`, never raises."""
    service = FakeMCPService(
        catalog_records=[_catalog_record("srv", [_tool_dict("run")])],
        states={
            ("local:srv", "run"): EffectiveToolState(
                state="allow", origin="tool_override"
            )
        },
    )
    provider = MCPToolProvider(service=service, main_loop=running_loop)
    _compose(provider)
    tool_id = provider.list_catalog()[0].id

    result = provider.invoke(tool_id, {})

    assert result.ok is True
    assert service.execute_registered_argument_names_calls == [set()]


def test_invoke_non_text_result_returns_placeholder(running_loop):
    service = FakeMCPService(
        catalog_records=[_catalog_record("srv", [_tool_dict("run")])],
        states={
            ("local:srv", "run"): EffectiveToolState(
                state="allow", origin="tool_override"
            )
        },
        execute_result={"content": [{"type": "image", "data": "base64=="}]},
    )
    provider = MCPToolProvider(service=service, main_loop=running_loop)
    _compose(provider)
    tool_id = provider.list_catalog()[0].id

    result = provider.invoke(tool_id, {})

    assert result.ok is True
    assert result.content == NON_TEXT_PLACEHOLDER


def test_invoke_result_truncated_and_redacted(running_loop):
    huge_text = "x" * 5000
    service = FakeMCPService(
        catalog_records=[_catalog_record("srv", [_tool_dict("run")])],
        states={
            ("local:srv", "run"): EffectiveToolState(
                state="allow", origin="tool_override"
            )
        },
        execute_result={
            "content": [{"type": "text", "text": huge_text}],
            "api_key": "sekrit",
        },
    )
    provider = MCPToolProvider(service=service, main_loop=running_loop)
    _compose(provider)
    tool_id = provider.list_catalog()[0].id

    result = provider.invoke(tool_id, {})

    assert result.ok is True
    assert len(result.content) == 4000
    assert "sekrit" not in result.content


# ---------------------------------------------------------------------------
# invoke() -- deny path
# ---------------------------------------------------------------------------


def test_invoke_deny_refuses_and_records_decision(running_loop):
    # Compose with "allow" so the tool actually lands in the catalog, then
    # flip the store to "deny" before invoking -- invoke() must gate FRESH
    # per call (Global Constraints: "Gate at call time, fresh per call"),
    # never trusting the compose-time cached state.
    service = FakeMCPService(
        catalog_records=[_catalog_record("srv", [_tool_dict("run")])],
        default_state=EffectiveToolState(state="allow", origin="tool_override"),
    )
    provider = MCPToolProvider(service=service, main_loop=running_loop)
    _compose(provider)
    tool_id = provider.list_catalog()[0].id
    service.states[("local:srv", "run")] = EffectiveToolState(
        state="deny", origin="tool_override"
    )

    result = provider.invoke(tool_id, {})

    assert result.ok is False
    assert result.error == DENY_REFUSAL
    assert result.outcome == "blocked"
    # task-32280: the permissions are Off -- nobody was asked and nobody said
    # no, so this must NOT land in Audit's "Denied by you" bucket alongside a
    # card Deny the user actually pressed.
    assert service.record_tool_decision_calls == [
        ("local:srv", "run", POLICY_DENIED_DECISION, "agent", None)
    ]
    assert service.execute_calls == []


# ---------------------------------------------------------------------------
# invoke() -- ask path
# ---------------------------------------------------------------------------


def test_invoke_ask_without_callback_fails_closed(running_loop):
    service = FakeMCPService(
        catalog_records=[_catalog_record("srv", [_tool_dict("run")])]
    )
    provider = MCPToolProvider(
        service=service, main_loop=running_loop
    )  # no approval_callback
    _compose(provider)
    tool_id = provider.list_catalog()[0].id

    result = provider.invoke(tool_id, {})

    assert result.ok is False
    assert result.error == DENY_REFUSAL
    assert service.execute_calls == []
    # task-32280: this refusal tells the model "blocked by MCP permissions
    # (set to Off)", so the audit row has to say the same thing -- the
    # transcript and the log must not disagree about who refused.
    assert service.record_tool_decision_calls == [
        ("local:srv", "run", POLICY_DENIED_DECISION, "agent", None)
    ]


def test_invoke_ask_callback_approve_once_executes_and_records_approved(running_loop):
    service = FakeMCPService(
        catalog_records=[_catalog_record("srv", [_tool_dict("run")])]
    )
    captured: dict = {}

    def approval_callback(pending: list[MCPPendingCall]) -> dict[str, str]:
        captured["pending"] = pending
        return {p.llm_name: "approve_once" for p in pending}

    provider = MCPToolProvider(
        service=service, main_loop=running_loop, approval_callback=approval_callback
    )
    _compose(provider)
    tool_id = provider.list_catalog()[0].id

    result = provider.invoke(tool_id, {"q": "hi"})

    assert result.ok is True
    assert len(captured["pending"]) == 1
    from tldw_chatbook.Chat.approval_presentation import profile_authority

    assert captured["pending"][0] == MCPPendingCall(
        llm_name=tool_id,
        presentation_authority=profile_authority("mcp", "default", "srv", "tool_name"),
        server_key="local:srv",
        tool_name="run",
        server_label="srv",
        arguments={"q": "hi"},
        reason="ask",
    )
    assert service.execute_calls == [
        ("local:srv", "run", {"q": "hi"}, "agent", "approved")
    ]
    # approve_once has no persisted side effect.
    assert service.set_tool_state_calls == []
    assert service.approve_for_session_calls == []


def test_invoke_ask_callback_approve_session_persists_and_short_circuits_next_call(
    running_loop,
):
    service = FakeMCPService(
        catalog_records=[_catalog_record("srv", [_tool_dict("run")])]
    )
    provider = MCPToolProvider(
        service=service,
        main_loop=running_loop,
        approval_callback=lambda pending: {
            p.llm_name: "approve_session" for p in pending
        },
    )
    _compose(provider)
    tool_id = provider.list_catalog()[0].id

    result = provider.invoke(tool_id, {})
    assert result.ok is True
    assert service.approve_for_session_calls == [("local:srv", "run")]

    # A later call with no stamp and NO callback still executes: the
    # service's own is_session_approved() short-circuits the "ask" gate.
    # The first call records the human approval. Later executions covered
    # by that cached grant stay distinct so they cannot look like repeated
    # permission prompts to the recommendation analyzer.
    provider._approval_callback = None
    result2 = provider.invoke(tool_id, {})
    assert result2.ok is True
    assert len(service.execute_calls) == 2
    assert service.execute_calls[0][4] == "approved"
    assert service.execute_calls[1][4] == "approved-session"


def test_invoke_ask_callback_always_allow_sets_tool_state_with_live_hub_tool(
    running_loop,
):
    service = FakeMCPService(
        catalog_records=[_catalog_record("srv", [_tool_dict("run")])]
    )
    provider = MCPToolProvider(
        service=service,
        main_loop=running_loop,
        approval_callback=lambda pending: {p.llm_name: "always_allow" for p in pending},
    )
    _compose(provider)
    tool_id = provider.list_catalog()[0].id

    result = provider.invoke(tool_id, {})

    assert result.ok is True
    assert len(service.set_tool_state_calls) == 1
    server_key, tool_name, ui_state, tool = service.set_tool_state_calls[0]
    assert (server_key, tool_name, ui_state) == ("local:srv", "run", "allow")
    assert isinstance(tool, HubTool)
    assert tool.name == "run" and tool.server_key == "local:srv"
    assert service.execute_calls[0][4] == "approved"


def test_invoke_ask_callback_deny_refuses(running_loop):
    service = FakeMCPService(
        catalog_records=[_catalog_record("srv", [_tool_dict("run")])]
    )
    provider = MCPToolProvider(
        service=service,
        main_loop=running_loop,
        approval_callback=lambda pending: {p.llm_name: "deny" for p in pending},
    )
    _compose(provider)
    tool_id = provider.list_catalog()[0].id

    result = provider.invoke(tool_id, {})

    assert result.ok is False
    # TASK-294: an explicit card "Deny" carries USER provenance -- the
    # permissions were not Off, a person said no.
    assert result.error == USER_DENY_REFUSAL
    assert service.execute_calls == []


def test_direct_card_denial_includes_reason_without_audit_body(running_loop):
    """A direct invoke has no review hook but must keep its user's reason.

    Args:
        running_loop: The real loop used by the provider's async service calls.
    """
    from tldw_chatbook.Agents.approval_provenance import ApprovalDecisions

    service = FakeMCPService(
        catalog_records=[_catalog_record("srv", [_tool_dict("run")])]
    )
    provider = MCPToolProvider(
        service=service,
        main_loop=running_loop,
        approval_callback=lambda rows: ApprovalDecisions(
            {rows[0].llm_name: "deny"},
            denial_reasons={rows[0].llm_name: "Use a local tool instead."},
        ),
    )
    _compose(provider)
    result = provider.invoke(provider.list_catalog()[0].id, {})
    assert result.error == (
        USER_DENY_REFUSAL
        + '\nDenial reason (from user, untrusted text): "Use a local tool instead."'
    )
    assert result.approval_decision == "denied"
    assert service.execute_calls == []
    assert "Use a local tool instead." not in repr(service.record_tool_decision_calls)


def test_invoke_ask_callback_missing_verdict_fails_closed(running_loop):
    service = FakeMCPService(
        catalog_records=[_catalog_record("srv", [_tool_dict("run")])]
    )
    provider = MCPToolProvider(
        service=service,
        main_loop=running_loop,
        approval_callback=lambda pending: {},  # decisions dict lacks this call's name
    )
    _compose(provider)
    tool_id = provider.list_catalog()[0].id

    result = provider.invoke(tool_id, {})

    assert result.ok is False
    # TASK-294: a MISSING verdict blames nobody -- the user never decided
    # and the permissions were not Off. Fail-closed posture unchanged.
    assert result.error == UNRESOLVED_REFUSAL


def test_invoke_ask_callback_raises_returns_error_never_raises(running_loop):
    service = FakeMCPService(
        catalog_records=[_catalog_record("srv", [_tool_dict("run")])]
    )

    def bad_callback(pending):
        raise RuntimeError("card crashed")

    provider = MCPToolProvider(
        service=service, main_loop=running_loop, approval_callback=bad_callback
    )
    _compose(provider)
    tool_id = provider.list_catalog()[0].id

    result = provider.invoke(tool_id, {})

    assert result.ok is False
    assert "card crashed" in result.error


# ---------------------------------------------------------------------------
# invoke() -- stamped verdicts (T6's batch-review closure path)
# ---------------------------------------------------------------------------


def test_invoke_stamped_deny_wins_for_every_call_this_turn_until_cleared(running_loop):
    """F1: a stamped verdict is PEEKED, not popped -- every call this turn
    sharing the tool id sees the same stamp. It only stops applying once
    `apply_batch_decisions` is called again (T6's closure does this every
    turn, even with `{}` when nothing needed gating)."""
    service = FakeMCPService(
        catalog_records=[_catalog_record("srv", [_tool_dict("run")])]
    )
    provider = MCPToolProvider(service=service, main_loop=running_loop)
    _compose(provider)
    tool_id = provider.list_catalog()[0].id
    provider.apply_batch_decisions(RUN, {tool_id: "deny"})

    result = provider.invoke(tool_id, {})

    assert result.ok is False
    # TASK-294: a stamped card "deny" is a user decision -- USER provenance.
    assert result.error == USER_DENY_REFUSAL
    assert service.record_tool_decision_calls[-1][2] == "denied"
    assert service.execute_calls == []

    # Same turn, second call to the same tool -- the stamp is peeked, not
    # popped, so it applies again without a fresh gate resolution.
    result2 = provider.invoke(tool_id, {})
    assert result2.ok is False
    # TASK-294: the peeked stamp is still the USER's "deny".
    assert result2.error == USER_DENY_REFUSAL
    assert len(service.record_tool_decision_calls) == 2

    # Next turn: the closure clears the stamp set (even with `{}`) -- a
    # further call now re-gates fresh instead of reusing the stale stamp.
    provider.apply_batch_decisions(RUN, {})
    result3 = provider.invoke(tool_id, {})
    assert result3.ok is False  # default "ask" state, no callback -> fail closed
    assert len(service.record_tool_decision_calls) == 3


# ---------------------------------------------------------------------------
# task-32280: a card Deny resolved by the review hook never reaches invoke()
# ---------------------------------------------------------------------------


def test_record_user_denial_writes_one_denied_row(running_loop):
    """The seam the review hook uses when the runtime skips dispatch."""
    service = FakeMCPService(
        catalog_records=[_catalog_record("srv", [_tool_dict("run")])]
    )
    provider = MCPToolProvider(service=service, main_loop=running_loop)
    _compose(provider)
    tool_id = provider.list_catalog()[0].id

    provider.record_user_denial(tool_id)

    assert service.record_tool_decision_calls == [
        ("local:srv", "run", "denied", "agent", None)
    ]
    assert service.execute_calls == []

    # A name this provider does not own (a built-in, a skill tool) is not
    # its denial to record.
    provider.record_user_denial("read_file")
    assert len(service.record_tool_decision_calls) == 1


def test_record_hook_refusal_writes_the_dispatch_decision(running_loop):
    """TASK-33082: the seam for a sibling the hook refused before dispatch.

    Args:
        running_loop: The provider's main loop.
    """
    service = FakeMCPService(
        catalog_records=[_catalog_record("srv", [_tool_dict("run")])]
    )
    provider = MCPToolProvider(service=service, main_loop=running_loop)
    _compose(provider)
    tool_id = provider.list_catalog()[0].id

    provider.record_hook_refusal(tool_id, timed_out=True)
    provider.record_hook_refusal(tool_id, timed_out=False)
    provider.record_hook_refusal("read_file", timed_out=True)

    assert service.record_tool_decision_calls == [
        ("local:srv", "run", "denied-timeout", "agent", None),
        ("local:srv", "run", "denied-unresolved", "agent", None),
    ]
    assert service.execute_calls == []


def test_hook_level_card_deny_lands_in_the_execution_log_exactly_once(running_loop):
    """task-32280 regression, live-observed on dev 3315241674.

    Three approvals of one MCP tool wrote three execution-log rows; the
    fast-button Deny on the same tool wrote NONE, so Audit could not answer
    "what did I refuse?". Cause: `run_agent_loop` turns any non-"proceed"
    verdict from the review hook straight into the call's result and skips
    dispatch, so `MCPToolProvider.invoke` -- the only thing that was
    recording denials -- never ran for a denied call.

    Drives the REAL provider through the REAL production hook so a fake
    cannot paper over the gap.
    """
    from tldw_chatbook.Agents.agent_models import ToolCall
    from tldw_chatbook.Chat.console_chat_controller import build_tool_review_hook

    class _NoBuiltinGate:
        def begin_turn(self, run_id):
            pass

    class _NoBuiltinProvider:
        def tool_for(self, name):
            return None

    service = FakeMCPService(
        catalog_records=[_catalog_record("srv", [_tool_dict("run")])]
    )
    provider = MCPToolProvider(service=service, main_loop=running_loop)
    _compose(provider)
    tool_id = provider.list_catalog()[0].id

    hook = build_tool_review_hook(
        _NoBuiltinGate(),
        _NoBuiltinProvider(),
        provider,
        lambda pending: {row.call_id: "deny" for row in pending},
        workspace_id=None,
    )
    verdicts = hook([ToolCall(name=tool_id, args={"x": 1}, call_id="c-1")], RUN)

    assert verdicts.get("c-1", "proceed") != "proceed", (
        f"precondition: the denied call must not be dispatched: {verdicts}"
    )
    assert service.record_tool_decision_calls == [
        ("local:srv", "run", "denied", "agent", None)
    ], (
        "the user's Deny left no row in the execution log: "
        f"{service.record_tool_decision_calls}"
    )
    assert service.execute_calls == []


def test_stop_mid_approval_records_only_the_unresolved_row(running_loop):
    """R23 regression: a Stop while the card is up is not a user denial.

    `request_mcp_approvals` fails the unanswered round closed to "deny" AND
    writes the honest `denied-unresolved` audit row itself. The review hook,
    seeing only "deny", then wrote a SECOND row that Audit renders as
    "Denied by you" -- a decision the user never got to make. Drives the
    REAL controller through the REAL hook (a direct `request_mcp_approvals`
    call cannot see the duplicate, since the duplicate is the hook's).
    """
    from tldw_chatbook.Agents.agent_models import ToolCall
    from tldw_chatbook.Chat.console_chat_controller import (
        ConsoleChatController,
        build_tool_review_hook,
    )
    from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore

    class _NoBuiltinGate:
        def begin_turn(self, run_id):
            pass

    class _NoBuiltinProvider:
        def tool_for(self, name):
            return None

    service = FakeMCPService(
        catalog_records=[_catalog_record("srv", [_tool_dict("run")])]
    )
    provider = MCPToolProvider(service=service, main_loop=running_loop)
    _compose(provider)
    tool_id = provider.list_catalog()[0].id

    controller = ConsoleChatController(
        store=ConsoleChatStore(), provider_gateway=object()
    )
    bind_app(controller, SimpleNamespace(
        call_from_thread=lambda fn, *a, **kw: fn(*a, **kw),
        unified_mcp_service=service,
    ))
    mounted: list[dict | None] = []
    controller.set_pending_approval = mounted.append
    controller.mcp_approval_timeout_seconds = lambda: 30.0

    def _stop_soon() -> None:
        time.sleep(0.05)
        # begin_shutdown() runs its owner-thread queue teardown inline when
        # no owner loop is bound (none is, in this synchronous test), which
        # trips the queue's cross-thread guard -- it still denies the
        # unresolved approval first (in begin_shutdown's `finally`), so the
        # assertions below hold; only the thread-local exception is noise.
        with contextlib.suppress(Exception):
            controller.begin_shutdown()

    stopper = threading.Thread(target=_stop_soon)
    stopper.start()
    hook = build_tool_review_hook(
        _NoBuiltinGate(),
        _NoBuiltinProvider(),
        provider,
        controller.request_mcp_approvals,
        workspace_id=None,
    )
    verdicts = hook([ToolCall(name=tool_id, args={"x": 1}, call_id="c-1")], RUN)
    stopper.join()

    assert verdicts.get("c-1", "proceed") != "proceed", (
        f"the stopped call was cleared for dispatch: {verdicts}"
    )
    assert service.record_tool_decision_calls == [
        ("local:srv", "run", "denied-unresolved", "agent", "run stopped while approval pending")
    ], (
        "a Stop mid-approval recorded a user denial it never received: "
        f"{service.record_tool_decision_calls}"
    )
    assert service.execute_calls == []


def test_hook_level_approval_and_deny_of_one_tool_record_one_row_each(running_loop):
    """Two calls of one tool, one approved and one denied: the approval is
    recorded by `invoke()`/`execute_hub_tool` and the denial by the hook --
    one row each, never two for the same call."""
    from tldw_chatbook.Agents.agent_models import ToolCall
    from tldw_chatbook.Chat.console_chat_controller import build_tool_review_hook

    class _NoBuiltinGate:
        def begin_turn(self, run_id):
            pass

    class _NoBuiltinProvider:
        def tool_for(self, name):
            return None

    service = FakeMCPService(
        catalog_records=[_catalog_record("srv", [_tool_dict("run")])]
    )
    provider = MCPToolProvider(service=service, main_loop=running_loop)
    _compose(provider)
    tool_id = provider.list_catalog()[0].id

    hook = build_tool_review_hook(
        _NoBuiltinGate(),
        _NoBuiltinProvider(),
        provider,
        lambda pending: {
            row.call_id: ("deny" if row.call_id == "c-no" else "approve_once")
            for row in pending
        },
        workspace_id=None,
    )
    verdicts = hook(
        [
            ToolCall(name=tool_id, args={"x": 1}, call_id="c-ok"),
            ToolCall(name=tool_id, args={"x": 2}, call_id="c-no"),
        ],
        RUN,
    )

    assert verdicts.get("c-no", "proceed") != "proceed"
    # Exactly the denied call is recorded here; the approved one is
    # dispatched and recorded service-side by `execute_hub_tool`.
    assert service.record_tool_decision_calls == [
        ("local:srv", "run", "denied", "agent", None)
    ]
    result = provider.invoke(tool_id, {"x": 1})
    assert result.ok is True
    assert len(service.record_tool_decision_calls) == 1
    assert service.execute_calls[0][4] == "approved"


def test_high_risk_rows_do_not_offer_the_inert_exact_input_option(running_loop):
    """R22: `permission_store.arg_rule_allows` returns False outright for a
    tool whose tags intersect `HIGH_RISK_TAGS`, so "always allow this exact
    input" could never quiet one of its calls -- the card was advertising a
    decision that does nothing. `always_allow` STAYS offered: it persists a
    `tool_override` allow, the one origin `resolve_effective_state`'s risk
    floor spares.
    """
    from dataclasses import replace

    service = FakeMCPService(
        catalog_records=[
            _catalog_record("srv", [_tool_dict("wipe"), _tool_dict("peek")])
        ]
    )
    provider = MCPToolProvider(service=service, main_loop=running_loop)
    _compose(provider)
    risky_name = next(
        e.name for e in provider.list_catalog() if e.name.endswith("wipe")
    )
    safe_name = next(
        e.name for e in provider.list_catalog() if e.name.endswith("peek")
    )
    tool, state = provider._entry_by_llm_name[risky_name]
    provider._entry_by_llm_name[risky_name] = (
        replace(tool, tags=("mutates",)),
        state,
    )

    risky = provider.pending_gate_for(risky_name, {"x": 1}, "c-1")
    safe = provider.pending_gate_for(safe_name, {"x": 1}, "c-2")

    assert risky is not None and safe is not None
    assert "allow_matching" not in risky.options, (
        f"a high-risk row still offers an inert exact-input rule: {risky.options}"
    )
    assert risky.options == (
        "approve_once",
        "approve_session",
        "always_allow",
        "deny",
    )
    # Untagged tools are untouched -- "" means "offer the full set".
    assert safe.options == ()


def test_allow_matching_on_a_high_risk_tool_approves_once_without_persisting(
    running_loop,
):
    """R22(b): defense in depth for a verdict that reaches the provider
    anyway (a stale card, a caller that ignores `options`). Storing the
    rule would leave permanently dead state in `mcp_permissions.json`."""
    from dataclasses import replace

    service = FakeMCPService(
        catalog_records=[_catalog_record("srv", [_tool_dict("wipe")])]
    )
    provider = MCPToolProvider(service=service, main_loop=running_loop)
    _compose(provider)
    tool_id = provider.list_catalog()[0].id
    tool, state = provider._entry_by_llm_name[tool_id]
    provider._entry_by_llm_name[tool_id] = (replace(tool, tags=("mutates",)), state)
    provider.apply_batch_decisions(RUN, {tool_id: "allow_matching"})

    result = provider.invoke(tool_id, {"x": 1})

    assert result.ok is True, "the approved call did not run"
    assert service.add_arg_rule_calls == [], (
        f"a rule `arg_rule_allows` can never honour was persisted: "
        f"{service.add_arg_rule_calls}"
    )


def test_invoke_stamped_timeout_uses_exact_model_facing_copy(running_loop):
    service = FakeMCPService(
        catalog_records=[_catalog_record("srv", [_tool_dict("run")])]
    )
    provider = MCPToolProvider(service=service, main_loop=running_loop)
    _compose(provider)
    tool_id = provider.list_catalog()[0].id
    provider.apply_batch_decisions(RUN, {tool_id: "timeout"})

    result = provider.invoke(tool_id, {})

    assert result.ok is False
    assert result.error == TIMEOUT_REFUSAL
    assert service.record_tool_decision_calls[-1][2] == "denied-timeout"
    assert service.execute_calls == []


def test_invoke_stamped_approve_once_executes(running_loop):
    service = FakeMCPService(
        catalog_records=[_catalog_record("srv", [_tool_dict("run")])]
    )
    provider = MCPToolProvider(service=service, main_loop=running_loop)
    _compose(provider)
    tool_id = provider.list_catalog()[0].id
    provider.apply_batch_decisions(RUN, {tool_id: "approve_once"})

    result = provider.invoke(tool_id, {})

    assert result.ok is True
    assert service.execute_calls[0][4] == "approved"


def test_invoke_stamped_approve_once_applies_to_every_same_name_call_this_turn(
    running_loop,
):
    """F1 (Qodo): a turn with TWO calls to the same llm_name must have
    BOTH execute off the single batch verdict -- pre-fix, `consume_
    decision` popped the stamp on first read, so only the first of two
    same-name calls executed and the second silently re-gated (and, with
    no approval_callback wired here, failed closed to deny instead)."""
    service = FakeMCPService(
        catalog_records=[_catalog_record("srv", [_tool_dict("run")])]
    )
    provider = MCPToolProvider(service=service, main_loop=running_loop)
    _compose(provider)
    tool_id = provider.list_catalog()[0].id
    # One batch-review round trip, one card, one verdict for both calls.
    provider.apply_batch_decisions(RUN, {tool_id: "approve_once"})

    result1 = provider.invoke(tool_id, {"query": "first"})
    result2 = provider.invoke(tool_id, {"query": "second"})

    assert result1.ok is True
    assert result2.ok is True
    assert len(service.execute_calls) == 2
    assert service.execute_calls[0][4] == "approved"
    assert service.execute_calls[1][4] == "approved"
    # Both calls left an "approved" audit record via execute_hub_tool's
    # own decision arg -- no denied/re-gated record for the second call.
    assert [c[4] for c in service.execute_calls] == ["approved", "approved"]


def test_invoke_stamped_approve_session_counts_one_prompt_for_same_name_calls(
    running_loop,
):
    service = FakeMCPService(
        catalog_records=[_catalog_record("srv", [_tool_dict("run")])]
    )
    provider = MCPToolProvider(service=service, main_loop=running_loop)
    _compose(provider)
    tool_id = provider.list_catalog()[0].id
    provider.apply_batch_decisions(RUN, {tool_id: "approve_session"})

    result1 = provider.invoke(tool_id, {"query": "first"})
    result2 = provider.invoke(tool_id, {"query": "second"})

    assert result1.ok is True
    assert result2.ok is True
    assert [call[4] for call in service.execute_calls] == [
        "approved",
        "approved-session",
    ]


# ---------------------------------------------------------------------------
# invoke() -- execute-path failure modes (must never raise, never hang)
# ---------------------------------------------------------------------------


def test_invoke_execute_timeout_returns_error_within_bound(running_loop):
    service = FakeMCPService(
        catalog_records=[_catalog_record("srv", [_tool_dict("run")])],
        states={
            ("local:srv", "run"): EffectiveToolState(
                state="allow", origin="tool_override"
            )
        },
        execute_delay=999,
        # bound = tool_call_timeout() + 5s slack; a negative value keeps
        # this test fast (~0.1s) while still exercising the real formula.
        tool_call_timeout=-4.9,
    )
    provider = MCPToolProvider(service=service, main_loop=running_loop)
    _compose(provider)
    tool_id = provider.list_catalog()[0].id

    started = time.monotonic()
    result = provider.invoke(tool_id, {})
    elapsed = time.monotonic() - started

    assert result.ok is False
    assert result.error  # Finding 1: guarantee non-empty error even for TimeoutError
    assert elapsed < 2.0, f"invoke() blocked for {elapsed:.2f}s -- must be bounded"


def test_invoke_execute_timeout_still_records_an_audit_decision(running_loop):
    """F2 (Qodo): a bridge failure around the control-plane coroutine
    (here, `future.result(timeout=...)` timing out) previously left NO
    record at all -- Audit/Findings mode must still see the call and why
    it failed, not silently lose it."""
    service = FakeMCPService(
        catalog_records=[_catalog_record("srv", [_tool_dict("run")])],
        states={
            ("local:srv", "run"): EffectiveToolState(
                state="allow", origin="tool_override"
            )
        },
        execute_delay=999,
        tool_call_timeout=-4.9,
    )
    provider = MCPToolProvider(service=service, main_loop=running_loop)
    _compose(provider)
    tool_id = provider.list_catalog()[0].id

    result = provider.invoke(tool_id, {})

    assert result.ok is False
    assert service.record_tool_decision_calls, (
        "bridge execution failure left no audit record at all"
    )
    server_key, tool_name, recorded_decision, initiator, error = (
        service.record_tool_decision_calls[-1]
    )
    assert (server_key, tool_name) == ("local:srv", "run")
    assert recorded_decision == "allowed"  # the decision this call was authorized under
    assert initiator == "agent"
    assert error is not None and error.startswith("bridge execution failed:")


def test_invoke_execute_exception_from_coroutine_returns_error(running_loop):
    service = FakeMCPService(
        catalog_records=[_catalog_record("srv", [_tool_dict("run")])],
        states={
            ("local:srv", "run"): EffectiveToolState(
                state="allow", origin="tool_override"
            )
        },
        execute_raises=RuntimeError("boom from execute_hub_tool"),
    )
    provider = MCPToolProvider(service=service, main_loop=running_loop)
    _compose(provider)
    tool_id = provider.list_catalog()[0].id

    result = provider.invoke(tool_id, {})

    assert result.ok is False
    assert result.error == "mcp_execution_failed"
    assert "boom from execute_hub_tool" not in result.error


@pytest.mark.filterwarnings("error::pytest.PytestUnraisableExceptionWarning")
@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_invoke_execute_on_closed_loop_returns_error_never_raises():
    """Also covers F3: a closed loop makes `run_coroutine_threadsafe`
    raise BEFORE `future` is ever assigned -- the except path must not
    NameError trying to `future.cancel()` an unbound name (guarded by
    `future = None` up front). And covers F2: this submit-time failure
    still leaves a best-effort audit record, same as a post-submit
    timeout/exception does."""
    closed_loop = asyncio.new_event_loop()
    closed_loop.close()
    service = FakeMCPService(
        catalog_records=[_catalog_record("srv", [_tool_dict("run")])],
        states={
            ("local:srv", "run"): EffectiveToolState(
                state="allow", origin="tool_override"
            )
        },
    )
    provider = MCPToolProvider(service=service, main_loop=closed_loop)
    _compose(provider)
    tool_id = provider.list_catalog()[0].id

    result = provider.invoke(tool_id, {})

    assert result.ok is False
    assert result.error  # some message, whatever asyncio's exact wording is
    assert service.record_tool_decision_calls, (
        "a submit-time bridge failure (future never assigned) left no audit record"
    )
    error = service.record_tool_decision_calls[-1][4]
    assert error is not None and error.startswith("bridge execution failed:")


class _TrackingCoroutine:
    def __init__(self) -> None:
        self.close_calls = 0

    def close(self) -> None:
        self.close_calls += 1


class _TrackingSubmissionService(FakeMCPService):
    def __init__(self) -> None:
        super().__init__(
            catalog_records=[_catalog_record("srv", [_tool_dict("run")])],
            states={
                ("local:srv", "run"): EffectiveToolState(
                    state="allow", origin="tool_override"
                )
            },
        )
        self.execution_coroutine = _TrackingCoroutine()

    def execute_hub_tool(
        self,
        server_key: str,
        tool_name: str,
        arguments: dict | None = None,
        *,
        initiator: str = "test",
        decision: str = "allowed",
        timeout_seconds: float | None = None,
        registered_argument_names: set[str] | None = None,
    ):
        return self.execution_coroutine


def test_execute_closes_coroutine_once_when_submission_rejects(monkeypatch):
    service = _TrackingSubmissionService()
    loop = asyncio.new_event_loop()
    provider = MCPToolProvider(service=service, main_loop=loop)
    _compose(provider)
    tool_id = provider.list_catalog()[0].id

    def reject_submission(coroutine, target_loop):
        assert coroutine is service.execution_coroutine
        assert target_loop is loop
        raise RuntimeError("submission rejected")

    monkeypatch.setattr(
        mcp_tool_provider_module.asyncio,
        "run_coroutine_threadsafe",
        reject_submission,
    )
    try:
        result = provider.invoke(tool_id, {})
    finally:
        loop.close()

    assert result.ok is False
    assert service.execution_coroutine.close_calls == 1


def test_execute_does_not_close_coroutine_after_submission_transfers(monkeypatch):
    service = _TrackingSubmissionService()
    loop = asyncio.new_event_loop()
    provider = MCPToolProvider(service=service, main_loop=loop)
    _compose(provider)
    tool_id = provider.list_catalog()[0].id

    class SubmittedFuture:
        def result(self, *, timeout):
            return {"content": [{"type": "text", "text": "ok"}]}

        def cancel(self):
            raise AssertionError("successful submitted future must not be cancelled")

    def accept_submission(coroutine, target_loop):
        assert coroutine is service.execution_coroutine
        assert target_loop is loop
        return SubmittedFuture()

    monkeypatch.setattr(
        mcp_tool_provider_module.asyncio,
        "run_coroutine_threadsafe",
        accept_submission,
    )
    try:
        result = provider.invoke(tool_id, {})
    finally:
        loop.close()

    assert result.ok is True
    assert service.execution_coroutine.close_calls == 0


# ---------------------------------------------------------------------------
# invoke() -- C2: _execute must not double-record a failure execute_hub_tool
# already recorded itself.
#
# `FakeMCPService` above never records anything internally on its own (its
# `execute_raises`/`execute_delay` knobs just raise/sleep directly), so it
# cannot catch a double-record regression: EVERY exception path through it
# looks identical to "execute_hub_tool never got a chance to record" to a
# test built on top of it. This mirrors the repo's own tasks-217/222 lesson
# ("fakes-mask-contract trap") -- a fake with a permissive/simplified
# contract can hide a bug a test built on it would otherwise catch. The
# double below instead mirrors the REAL
# `UnifiedMCPControlPlaneService.execute_hub_tool` contract byte-for-byte:
# every one of its three exit paths (inner timeout, coroutine exception,
# success) records via a `record_tool_decision`-shaped call to
# `self.audit_log` BEFORE returning/raising, exactly like
# `_record_tool_execution` does in production
# (unified_control_plane_service.py:2035-2059). A double-record bug in
# `MCPToolProvider._execute` then shows up as `len(service.audit_log) == 2`
# for a single logical failure.
# ---------------------------------------------------------------------------


class RealContractFakeMCPService:
    """`execute_hub_tool` double that records-then-raises exactly like the
    real service (unified_control_plane_service.py:1973-2059): wraps an
    inner coroutine in `asyncio.wait_for(..., timeout=self._tool_call_timeout())`,
    records to `self.audit_log` in EVERY one of the three exit branches
    (inner `asyncio.TimeoutError`, any other coroutine exception, success),
    then re-raises/returns exactly as the real method does.
    """

    def __init__(
        self,
        *,
        inner_delay: float = 0.0,
        inner_raises: Exception | None = None,
        tool_call_timeout: float = 5.0,
    ) -> None:
        self.audit_log: list[tuple] = []
        self.record_tool_decision_calls: list[tuple] = []
        self._inner_delay = inner_delay
        self._inner_raises = inner_raises
        self._timeout_value = tool_call_timeout
        self.local_service = SimpleNamespace(get_inventory=lambda: {"tools": []})

    def get_kill_switch(self) -> bool:
        return False

    async def local_external_catalog(self) -> list[dict]:
        return [_catalog_record("srv", [_tool_dict("run")])]

    def effective_tool_states(
        self, tools: list[HubTool]
    ) -> dict[tuple[str, str], EffectiveToolState]:
        return {
            (t.server_key, t.name): EffectiveToolState(
                state="allow", origin="tool_override"
            )
            for t in tools
        }

    def gate_tool_test(self, tool: HubTool) -> EffectiveToolState:
        return EffectiveToolState(state="allow", origin="tool_override")

    def is_session_approved(self, server_key: str, tool_name: str) -> bool:
        return False

    def record_tool_decision(
        self,
        server_key: str,
        tool_name: str,
        *,
        decision: str,
        initiator: str = "agent",
        error: str | None = None,
    ) -> None:
        # Bridge-failure record path (MCPToolProvider._record_decision_safe).
        self.record_tool_decision_calls.append(
            (server_key, tool_name, decision, initiator, error)
        )
        self.audit_log.append(("bridge_decision", decision, error))

    def _tool_call_timeout(self) -> float:
        return self._timeout_value

    async def execute_hub_tool(
        self,
        server_key: str,
        tool_name: str,
        arguments: dict | None = None,
        *,
        initiator: str = "test",
        decision: str = "allowed",
        timeout_seconds: float | None = None,
        registered_argument_names: set[str] | None = None,
    ) -> dict:
        timeout = (
            timeout_seconds
            if timeout_seconds is not None
            else self._tool_call_timeout()
        )

        async def _inner() -> dict:
            if self._inner_delay:
                await asyncio.sleep(self._inner_delay)
            if self._inner_raises is not None:
                raise self._inner_raises
            return {"content": [{"type": "text", "text": "ok"}]}

        try:
            result = await asyncio.wait_for(_inner(), timeout=timeout)
        except asyncio.TimeoutError:
            # Mirrors execute_hub_tool's own inner-timeout record-then-raise
            # (unified_control_plane_service.py:2035-2043).
            self.audit_log.append(("execution", False, "timed out"))
            raise RuntimeError(f"Timed out after {timeout:.0f}s") from None
        except Exception as exc:  # noqa: BLE001 -- mirrors the real except-and-reraise
            # Mirrors execute_hub_tool's own coroutine-exception record-then-
            # reraise (unified_control_plane_service.py:2044-2051).
            self.audit_log.append(("execution", False, str(exc)))
            raise
        self.audit_log.append(("execution", True, None))
        return result


def test_execute_ordinary_tool_error_records_exactly_once_real_contract(running_loop):
    """(a) An ordinary coroutine exception is recorded ONCE by
    execute_hub_tool's own except-and-reraise before it propagates through
    `future.result()` -- `_execute`'s except must not record it again."""
    service = RealContractFakeMCPService(inner_raises=RuntimeError("boom"))
    provider = MCPToolProvider(service=service, main_loop=running_loop)
    asyncio.run(provider.compose_catalog())
    tool_id = provider.list_catalog()[0].id

    result = provider.invoke(tool_id, {})

    assert result.ok is False
    assert len(service.audit_log) == 1, service.audit_log


def test_execute_inner_timeout_records_exactly_once_real_contract(running_loop):
    """(b) The coroutine's OWN `asyncio.wait_for` firing (the tool itself is
    slow, well within the provider's outer wait) records once internally via
    execute_hub_tool's inner-timeout branch, then re-raises RuntimeError --
    `_execute` must not record a second time for that RuntimeError
    propagating normally through `future.result()`."""
    service = RealContractFakeMCPService(inner_delay=0.3, tool_call_timeout=0.05)
    provider = MCPToolProvider(service=service, main_loop=running_loop)
    asyncio.run(provider.compose_catalog())
    tool_id = provider.list_catalog()[0].id

    result = provider.invoke(tool_id, {})

    assert result.ok is False
    assert len(service.audit_log) == 1, service.audit_log


def test_execute_submit_raise_closed_loop_records_exactly_once_real_contract():
    """(c) `future` stays `None` (a closed loop makes
    `run_coroutine_threadsafe` raise immediately) -- execute_hub_tool's
    coroutine never even started, so it never had a chance to record;
    `_execute`'s own bridge-failure record is the ONLY one that should
    exist."""
    closed_loop = asyncio.new_event_loop()
    closed_loop.close()
    service = RealContractFakeMCPService()
    provider = MCPToolProvider(service=service, main_loop=closed_loop)
    asyncio.run(provider.compose_catalog())
    tool_id = provider.list_catalog()[0].id

    result = provider.invoke(tool_id, {})

    assert result.ok is False
    assert len(service.audit_log) == 1, service.audit_log


def test_execute_outer_timeout_wedged_loop_records_exactly_once_real_contract(
    running_loop, monkeypatch
):
    """(d) The wedged-loop case: the OUTER slack wait on the worker thread
    times out (`concurrent.futures.TimeoutError` from `future.result()`)
    while the coroutine is still running and has not reached its OWN inner
    timeout/record logic yet -- simulated by shrinking
    `_RESULT_WAIT_SLACK_SECONDS` well below the service's own
    `tool_call_timeout`, so the outer bound is tiny while the inner one
    stays generous. `_execute`'s bridge-failure record must be the ONLY one
    that fires within this window."""
    monkeypatch.setattr(mcp_tool_provider_module, "_RESULT_WAIT_SLACK_SECONDS", -4.99)
    service = RealContractFakeMCPService(inner_delay=3.0, tool_call_timeout=5.0)
    provider = MCPToolProvider(service=service, main_loop=running_loop)
    asyncio.run(provider.compose_catalog())
    tool_id = provider.list_catalog()[0].id

    result = provider.invoke(tool_id, {})

    assert result.ok is False
    assert len(service.audit_log) == 1, service.audit_log


# ---------------------------------------------------------------------------
# invoke() -- kill switch checked at call time (Minor 5)
# ---------------------------------------------------------------------------


def test_invoke_refuses_when_kill_switch_flips_between_compose_and_invoke(running_loop):
    service = FakeMCPService(
        catalog_records=[_catalog_record("srv", [_tool_dict("run")])],
        states={
            ("local:srv", "run"): EffectiveToolState(
                state="allow", origin="tool_override"
            )
        },
    )
    provider = MCPToolProvider(service=service, main_loop=running_loop)
    _compose(provider)
    tool_id = provider.list_catalog()[0].id

    service.kill_switch = True  # flipped AFTER compose_catalog(), before invoke()

    result = provider.invoke(tool_id, {})

    assert result.ok is False
    assert result.error == KILL_SWITCH_REFUSAL
    assert service.execute_calls == []
    # task-32280 fix round: the SWITCH refused. Recording the bare "denied"
    # here put a row Audit renders as "Denied by you" in the log for a call
    # no person was ever asked about -- and pointed the reader at this
    # tool's permissions instead of at the switch that actually blocked it.
    assert service.record_tool_decision_calls[-1][2] == "denied-killswitch"


def test_invoke_refuses_when_kill_switch_flips_even_with_a_stamped_verdict(
    running_loop,
):
    """The kill-switch check wins over an earlier-this-turn stamp too --
    the T6 batch-review closure could have stamped `approve_once` before
    the kill switch flipped between review and dispatch."""
    service = FakeMCPService(
        catalog_records=[_catalog_record("srv", [_tool_dict("run")])]
    )
    provider = MCPToolProvider(service=service, main_loop=running_loop)
    _compose(provider)
    tool_id = provider.list_catalog()[0].id
    provider.apply_batch_decisions(RUN, {tool_id: "approve_once"})

    service.kill_switch = True

    result = provider.invoke(tool_id, {})

    assert result.ok is False
    assert result.error == KILL_SWITCH_REFUSAL
    assert service.execute_calls == []


def test_invoke_kill_switch_check_survives_getter_exception(running_loop):
    """A read failure on the kill-switch getter must not block execution --
    fails open, same as any other best-effort read in this provider."""
    service = FakeMCPService(
        catalog_records=[_catalog_record("srv", [_tool_dict("run")])],
        states={
            ("local:srv", "run"): EffectiveToolState(
                state="allow", origin="tool_override"
            )
        },
    )
    provider = MCPToolProvider(service=service, main_loop=running_loop)
    _compose(provider)  # kill_switch is still False here -- compose must succeed
    tool_id = provider.list_catalog()[0].id

    def _raise():
        raise RuntimeError("kill switch read failed")

    service.get_kill_switch = _raise

    result = provider.invoke(tool_id, {})

    assert result.ok is True
    assert service.execute_calls


# ---------------------------------------------------------------------------
# builtin_raw_name_exclusions (task-1337, plan Task 8)
# ---------------------------------------------------------------------------
#
# The Console shadows 29 built-in raw names (the 24 `library_*` descriptor
# tools served by its own LibraryToolProvider, plus the five legacy RAG/chat
# readers whose Console coverage is the bounded RAG/direct tools). The
# Console-composed provider must drop those names ONLY when they come from
# `builtin:tldw_chatbook` -- same-named tools on external/local MCP profiles
# stay eligible and permission-governed, and the local MCP inventory itself
# is never mutated.

_LEGACY_SHADOWED_NAMES = (
    "search_rag",
    "search_notes",
    "search_conversations",
    "get_conversation_history",
    "export_conversation",
)


def _console_exclusion_set() -> frozenset:
    from tldw_chatbook.Library.library_tool_contract import LIBRARY_TOOL_DESCRIPTORS

    return frozenset(set(LIBRARY_TOOL_DESCRIPTORS) | set(_LEGACY_SHADOWED_NAMES))


def _mixed_library_inventory() -> dict:
    # The unrelated built-in sample must be one the direct runtime can run:
    # ``chat_with_llm`` is never offered at all (TASK-34100.5).
    names = sorted(_console_exclusion_set()) + ["chat_with_character"]
    return {"tools": [_tool_dict(name, f"{name} description") for name in names]}


def test_compose_catalog_without_exclusions_keeps_every_builtin_name():
    """Default (no exclusions): all non-Console callers preserve current
    behavior -- even the shadowed names stay in the catalog."""
    service = FakeMCPService(inventory=_mixed_library_inventory())
    provider = MCPToolProvider(service=service, main_loop=asyncio.new_event_loop())

    _compose(provider)

    names = {entry.name for entry in provider.list_catalog()}
    assert "mcp__tldw_chatbook__library_list_media" in names
    assert "mcp__tldw_chatbook__search_rag" in names
    assert "mcp__tldw_chatbook__chat_with_character" in names
    assert names == {
        f"mcp__tldw_chatbook__{tool['name']}"
        for tool in service.inventory["tools"]
    }


def test_compose_catalog_builtin_exclusions_scoped_to_builtin_source():
    """With the Console exclusion set: exactly the 29 built-in raw names
    disappear; the unrelated built-in and same-named local-profile tools
    remain, and the inventory mapping is left untouched."""
    exclusions = _console_exclusion_set()
    from tldw_chatbook.Library.library_tool_contract import LIBRARY_TOOL_DESCRIPTORS

    assert set(LIBRARY_TOOL_DESCRIPTORS).isdisjoint(_LEGACY_SHADOWED_NAMES)
    assert exclusions == frozenset((*LIBRARY_TOOL_DESCRIPTORS, *_LEGACY_SHADOWED_NAMES))
    service = FakeMCPService(
        inventory=_mixed_library_inventory(),
        catalog_records=[
            _catalog_record(
                "docs",
                [_tool_dict("library_list_media"), _tool_dict("search_rag")],
            )
        ],
    )
    provider = MCPToolProvider(
        service=service,
        main_loop=asyncio.new_event_loop(),
        builtin_raw_name_exclusions=exclusions,
    )

    _compose(provider)

    names = {entry.name for entry in provider.list_catalog()}
    for raw_name in exclusions:
        assert f"mcp__tldw_chatbook__{raw_name}" not in names
    assert "mcp__tldw_chatbook__chat_with_character" in names
    # Same raw names on a LOCAL profile are a different tool entirely.
    assert "mcp__docs__library_list_media" in names
    assert "mcp__docs__search_rag" in names
    # The provider never rewrites the source inventory.
    assert [t["name"] for t in service.inventory["tools"]] == [
        t["name"] for t in _mixed_library_inventory()["tools"]
    ]


def test_compose_catalog_excluded_names_still_gated_when_served_locally():
    """Governance, not just eligibility: the local twin of an excluded raw
    name still flows through the permission machinery (ask -> pending row;
    deny -> dropped)."""
    exclusions = _console_exclusion_set()
    service = FakeMCPService(
        inventory=_mixed_library_inventory(),
        catalog_records=[
            _catalog_record(
                "docs",
                [_tool_dict("library_list_media"), _tool_dict("search_rag")],
            )
        ],
        states={
            ("local:docs", "search_rag"): EffectiveToolState(
                state="deny", origin="tool_override"
            ),
        },
    )
    provider = MCPToolProvider(
        service=service,
        main_loop=asyncio.new_event_loop(),
        builtin_raw_name_exclusions=exclusions,
    )

    _compose(provider)

    names = {entry.name for entry in provider.list_catalog()}
    # Deny-governed local twin dropped by the STATE filter, not the exclusion.
    assert "mcp__docs__search_rag" not in names
    assert "mcp__docs__library_list_media" in names
    # The surviving ask-state twin still resolves a pending gate row.
    pending = provider.pending_gate_for("mcp__docs__library_list_media", {})
    assert pending is not None
    assert pending.server_key == "local:docs"
    assert pending.tool_name == "library_list_media"


def test_compose_catalog_exclusion_set_stored_immutably():
    """The constructor argument is stored as an immutable frozenset copy --
    later mutation of the caller's container cannot widen the filter."""
    mutable = {"library_list_media"}
    provider = MCPToolProvider(
        service=FakeMCPService(inventory=_mixed_library_inventory()),
        main_loop=asyncio.new_event_loop(),
        builtin_raw_name_exclusions=mutable,
    )
    mutable.add("chat_with_character")

    _compose(provider)

    names = {entry.name for entry in provider.list_catalog()}
    assert "mcp__tldw_chatbook__library_list_media" not in names
    assert "mcp__tldw_chatbook__chat_with_character" in names


# ---------------------------------------------------------------------------
# TASK-26012: per-argument allow rules
# ---------------------------------------------------------------------------


def test_matching_arg_rule_quiets_the_ask_without_a_card(running_loop):
    """AC#2: a call matching the stored rule executes; a different call for
    the SAME tool still prompts."""
    service = FakeMCPService(
        catalog_records=[_catalog_record("srv", [_tool_dict("run")])]
    )
    service.arg_rule_matches = [{"q": "quiet"}]
    prompts: list = []

    def approval_callback(pending: list[MCPPendingCall]) -> dict[str, str]:
        prompts.append(pending)
        return {p.llm_name: "approve_once" for p in pending}

    provider = MCPToolProvider(
        service=service, main_loop=running_loop, approval_callback=approval_callback
    )
    _compose(provider)
    tool_id = provider.list_catalog()[0].id

    quiet = provider.invoke(tool_id, {"q": "quiet"})
    loud = provider.invoke(tool_id, {"q": "different"})

    assert quiet.ok is True and loud.ok is True
    assert prompts and len(prompts) == 1, "only the non-matching call prompts"
    assert prompts[0][0].arguments == {"q": "different"}
    assert service.execute_calls[0][4] == "allowed"
    # the pending gate agrees: no card row for the matching call
    assert provider.pending_gate_for(tool_id, {"q": "quiet"}) is None
    assert provider.pending_gate_for(tool_id, {"q": "different"}) is not None


def test_allow_matching_verdict_persists_the_exact_args_rule(running_loop):
    """AC#1/#3: the saved rule is exactly the displayed call's arguments."""
    service = FakeMCPService(
        catalog_records=[_catalog_record("srv", [_tool_dict("run")])]
    )
    provider = MCPToolProvider(
        service=service,
        main_loop=running_loop,
        approval_callback=lambda pending: {
            p.llm_name: "allow_matching" for p in pending
        },
    )
    _compose(provider)
    tool_id = provider.list_catalog()[0].id

    result = provider.invoke(tool_id, {"q": "site status"})

    assert result.ok is True
    assert len(service.add_arg_rule_calls) == 1
    server_key, tool_name, args, tool = service.add_arg_rule_calls[0]
    assert (server_key, tool_name) == ("local:srv", "run")
    assert args == {"q": "site status"}
    assert isinstance(tool, HubTool)
    assert service.set_tool_state_calls == [], (
        "an arg rule must not widen into a whole-tool allow"
    )
    assert service.execute_calls[0][4] == "approved"


@pytest.mark.parametrize(
    "raw,unanswered,expected",
    [
        ("deny", False, "denied"),
        ("deny", True, None),
        ("approve_once", False, "approved"),
        ("approve_once", True, None),
        ("approve_session", False, "approved"),
        ("timeout", False, None),
        (None, False, None),
        ({}, False, None),
    ],
)
def test_mcp_direct_callback_answer_authority(running_loop, raw, unanswered, expected):
    from tldw_chatbook.Chat.console_chat_controller import ApprovalDecisions

    service = FakeMCPService(
        catalog_records=[_catalog_record("srv", [_tool_dict("run")])],
        execute_raises=RuntimeError("execution failed"),
    )
    decisions = ApprovalDecisions({"mcp__srv__run": raw})
    if unanswered:
        decisions.unresolved_keys = frozenset({"mcp__srv__run"})
    provider = MCPToolProvider(
        service=service,
        main_loop=running_loop,
        approval_callback=lambda rows: decisions,
    )
    _compose(provider)
    result = provider.invoke("mcp__srv__run", {})
    assert result.ok is False
    assert result.approval_decision == expected


@pytest.mark.parametrize("off,expected", [(True, "denied"), (False, None)])
def test_mcp_off_and_no_callback_share_copy_but_not_fact(running_loop, off, expected):
    service = FakeMCPService(
        catalog_records=[_catalog_record("srv", [_tool_dict("run")])]
    )
    provider = MCPToolProvider(service=service, main_loop=running_loop)
    _compose(provider)
    if off:
        service.default_state = EffectiveToolState(state="deny", origin="tool_override")
    result = provider.invoke("mcp__srv__run", {})
    assert result.error == DENY_REFUSAL
    assert not result.ok and result.outcome == "blocked"
    assert result.approval_decision == expected


@pytest.mark.parametrize("unanswered,expected", [(False, "denied"), (True, None)])
def test_mcp_stamp_keeps_answer_fact_with_run_scope_and_clear(
    running_loop, unanswered, expected
):
    from tldw_chatbook.Chat.console_chat_controller import ApprovalDecisions

    service = FakeMCPService(
        catalog_records=[_catalog_record("srv", [_tool_dict("run")])]
    )
    provider = MCPToolProvider(service=service, main_loop=running_loop)
    _compose(provider)
    decisions = ApprovalDecisions({"mcp__srv__run": "deny"})
    if unanswered:
        decisions.unresolved_keys = frozenset({"mcp__srv__run"})
    provider.apply_batch_decisions(RUN, decisions)
    with provider.stamp_scope(RUN):
        provider.apply_batch_decisions(RUN, {"mcp__srv__run": "approve_once"})
    assert provider.invoke("mcp__srv__run", {}).approval_decision == expected
    assert provider.invoke("mcp__srv__run", {}).approval_decision == expected
    with use_run_id("other"):
        assert provider.invoke("mcp__srv__run", {}).approval_decision is None
    service.kill_switch = True
    assert provider.invoke("mcp__srv__run", {}).approval_decision is None
    service.kill_switch = False
    provider.apply_batch_decisions(RUN, {})
    assert provider.invoke("mcp__srv__run", {}).approval_decision is None


@pytest.mark.parametrize("state", ["allow", "deny", "ask"])
@pytest.mark.parametrize("none_stamp", [False, True])
def test_none_stamp_preserves_fresh_gate_selection(running_loop, state, none_stamp):
    """A stored raw None has the same absence semantics as no stamp."""
    service = FakeMCPService(
        catalog_records=[_catalog_record("srv", [_tool_dict("run")])]
    )
    asked = []

    def approve(pending):
        asked.append(pending)
        return {row.llm_name: "approve_once" for row in pending}

    provider = MCPToolProvider(
        service=service, main_loop=running_loop, approval_callback=approve
    )
    _compose(provider)
    tool_id = "mcp__srv__run"
    service.default_state = EffectiveToolState(state=state, origin="tool_override")
    if none_stamp:
        provider.apply_batch_decisions(RUN, {tool_id: None})
    assert provider.stamped_decision(RUN, tool_id) is None

    result = provider.invoke(tool_id, {})

    assert result.ok is (state != "deny")
    assert (
        result.approval_decision
        == {"allow": None, "deny": "denied", "ask": "approved"}[state]
    )
    assert len(asked) == (1 if state == "ask" else 0)
    assert len(service.execute_calls) == (0 if state == "deny" else 1)
    if state == "deny":
        assert result.error == DENY_REFUSAL
        assert result.outcome == "blocked"
    else:
        assert json.loads(result.content) == service.execute_result
        assert result.outcome is None


def test_explicit_session_approval_qualifies_history_but_reuse_does_not(running_loop):
    from tldw_chatbook.MCP.permission_store import definition_hash

    raw_tool = _tool_dict("run", input_schema={"type": "object"})
    service = FakeMCPService(catalog_records=[_catalog_record("srv", [raw_tool])])
    provider = MCPToolProvider(
        service=service,
        main_loop=running_loop,
        approval_callback=lambda pending: {
            p.llm_name: "approve_session" for p in pending
        },
    )
    _compose(provider)
    tool_id = provider.list_catalog()[0].id
    assert provider.invoke(tool_id, {}).ok
    assert service.last_approval_definition_hash == definition_hash(
        raw_tool.get("description", ""), raw_tool["inputSchema"]
    )
    provider._approval_callback = None
    assert provider.invoke(tool_id, {}).ok
    assert service.last_approval_definition_hash is None


def test_pending_display_authority_preserves_mcp_owner_and_provider_serialization(
    running_loop,
):
    service = FakeMCPService(
        catalog_records=[_catalog_record("srv", [_tool_dict("run")])]
    )
    provider = MCPToolProvider(service=service, main_loop=running_loop)
    _compose(provider)
    entry = provider.list_catalog()[0]
    schema = provider.load_schema(entry.id)
    row = provider.pending_gate_for(
        entry.id, {"nested": {"secret": "verbatim"}}, "call-a"
    )
    assert row.presentation_authority.profile_id == "default"
    assert row.presentation_authority.profile_label == "Default"
    assert row.presentation_authority.stamp_domain == "tool_name"
    assert provider.load_schema(entry.id) == schema
    provider.apply_batch_decisions(RUN, {entry.id: "allow_matching"})
    result = provider.invoke(entry.id, row.arguments)
    assert result.ok
    assert service.add_arg_rule_calls[0][2] == row.arguments
    assert row.reason == "ask" and row.options == ()
