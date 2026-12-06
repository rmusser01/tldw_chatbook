import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from tldw_chatbook.Agents.builtin_tool_gate import BuiltinToolGate, build_builtin_gate
from tldw_chatbook.MCP.permission_store import (
    MCPPermissionStore,
    PermissionStoreSnapshotError,
)
from tldw_chatbook.Tools.tool_executor import CalculatorTool, Tool

#: PR2a Task 5: the gate keys every per-turn verdict by ``(run_id,
#: tool_name)``, so each of these single-run tests names the one run whose
#: turn it is exercising. The assertions are unchanged -- what a run stamps
#: is what that same run's ``check()`` sees; cross-run isolation is what
#: ``Tests/Agents/test_gate_run_scoping.py`` pins.
RUN = "run-1"


class _Mutating(Tool):
    @property
    def name(self) -> str:
        return "write_thing"

    @property
    def description(self) -> str:
        return "d"

    @property
    def parameters(self) -> dict:
        return {"type": "object", "properties": {}}

    @property
    def risk_tags(self) -> tuple[str, ...]:
        return ("mutates",)

    async def execute(self, **kwargs):
        return {}


class _Networked(Tool):
    @property
    def name(self) -> str:
        return "fetch_thing"

    @property
    def description(self) -> str:
        return "d"

    @property
    def parameters(self) -> dict:
        return {"type": "object", "properties": {}}

    @property
    def risk_tags(self) -> tuple[str, ...]:
        return ("network",)

    async def execute(self, **kwargs):
        return {}


class _FakePermissionStore:
    """Stands in for ``MCPPermissionStore`` -- just enough to count loads."""

    def __init__(self, payload):
        self._payload = payload
        self.loads = 0

    def load(self):
        self.loads += 1
        return self._payload


class _FakeService:
    """Stands in for UnifiedMCPControlPlaneService.

    Real accessor confirmed in ``unified_control_plane_service.py``:
    the service exposes a ``permission_store`` property (``MCPPermissionStore
    | None``) whose ``.load()`` returns the payload dict -- there is no
    ``_load_payload`` method on the service itself.
    """

    def __init__(self, payload=None, kill=False, session=()):
        self.permission_store = _FakePermissionStore(payload or {})
        self._kill = kill
        self._session = set(session)
        self.session_approved = []
        self.session_reads = []

    @property
    def loads(self):
        return self.permission_store.loads

    def get_kill_switch(self):
        return self._kill

    def is_session_approved(self, server_key, tool_name, *, profile_id="default"):
        self.session_reads.append((server_key, tool_name, profile_id))
        return tool_name in self._session

    def approve_for_session(self, server_key, tool_name, *, profile_id="default"):
        self.session_approved.append((tool_name, profile_id))
        self._session.add(tool_name)


class _ServiceWithoutStore:
    """A present, live service whose ``permission_store`` is ``None``.

    Mirrors ``UnifiedMCPControlPlaneService.permission_store``
    (``unified_control_plane_service.py:2423-2428``), which returns
    ``None`` whenever ``local_service.store`` is unset -- a real runtime
    state distinct from "no service at all" (every other method still
    answers; only the store accessor is absent).
    """

    def __init__(self):
        self.permission_store = None

    def get_kill_switch(self):
        return False

    def is_session_approved(self, server_key, tool_name, *, profile_id="default"):
        return False

    def approve_for_session(self, server_key, tool_name, *, profile_id="default"):
        pass


def test_untagged_tool_is_permitted():
    gate = BuiltinToolGate(_FakeService())
    assert gate.check(CalculatorTool(), RUN) is None


def test_mutating_tool_without_approval_fails_closed():
    gate = BuiltinToolGate(_FakeService())
    reason = gate.check(_Mutating(), RUN)
    assert reason is not None and "approval" in reason.lower()


def test_kill_switch_blocks_even_untagged_tools():
    gate = BuiltinToolGate(_FakeService(kill=True))
    reason = gate.check(CalculatorTool(), RUN)
    assert reason is not None and "kill switch" in reason.lower()


def test_stamped_approval_permits_a_mutating_tool():
    gate = BuiltinToolGate(_FakeService())
    gate.begin_turn(RUN)
    gate.stamp(RUN, "write_thing", "approve_once")
    assert gate.check(_Mutating(), RUN) is None


def test_begin_turn_clears_prior_stamps():
    gate = BuiltinToolGate(_FakeService())
    gate.begin_turn(RUN)
    gate.stamp(RUN, "write_thing", "approve_once")
    gate.begin_turn(RUN)
    assert gate.check(_Mutating(), RUN) is not None


def test_session_approval_permits_without_a_stamp():
    gate = BuiltinToolGate(_FakeService(session={"write_thing"}))
    assert gate.check(_Mutating(), RUN) is None


def test_approve_session_records_a_session_approval():
    svc = _FakeService()
    gate = BuiltinToolGate(svc)
    gate.begin_turn(RUN)
    gate.stamp(RUN, "write_thing", "approve_session")
    assert gate.check(_Mutating(), RUN) is None
    assert svc.session_approved == [("write_thing", "default")]


def test_named_profile_is_used_for_resolution_and_session_approval():
    payload = {
        "profiles": {
            "default": {
                "servers": {"agent:builtin": {"default": "allow"}},
            },
            "research": {
                "servers": {"agent:builtin": {"default": "ask"}},
            },
        }
    }
    svc = _FakeService(payload=payload)
    gate = BuiltinToolGate(svc, profile_id="research")

    state = gate.resolve(CalculatorTool())
    gate.stamp(RUN, "calculator", "approve_session")
    approved = gate.is_session_approved("calculator")

    assert state.state == "ask"
    assert svc.session_approved == [("calculator", "research")]
    assert svc.session_reads == [("agent:builtin", "calculator", "research")]
    assert approved is True


def test_no_service_still_gates_mutating_tools():
    # Constraint 7: a missing service is never allow-everything.
    gate = BuiltinToolGate(None)
    assert gate.check(CalculatorTool(), RUN) is None
    assert gate.check(_Mutating(), RUN) is not None


def test_payload_is_loaded_once_per_turn():
    # Constraint 8: one store load per turn, not per call.
    svc = _FakeService()
    gate = BuiltinToolGate(svc)
    gate.begin_turn(RUN)
    for _ in range(5):
        gate.check(CalculatorTool(), RUN)
    assert svc.loads == 1


def test_no_persistent_state_is_ever_written_for_builtins():
    """Constraint 3: P1 is session-scoped only. `always_allow` must not
    reach `set_tool_state` -- the card does not offer it for built-in
    rows, and the gate must not honor it as a persistent write either."""
    svc = _FakeService()
    svc.set_tool_state = lambda *a, **k: pytest.fail("persistent write")
    gate = BuiltinToolGate(svc)
    gate.begin_turn(RUN)
    gate.stamp(RUN, "write_thing", "always_allow")
    gate.check(_Mutating(), RUN)  # must not raise via set_tool_state


def test_deny_state_blocks():
    payload = {
        "profiles": {
            "default": {
                "servers": {"agent:builtin": {"default": "deny"}},
            }
        }
    }
    gate = BuiltinToolGate(_FakeService(payload=payload))
    assert gate.check(CalculatorTool(), RUN) is not None


def test_service_present_but_permission_store_is_none_still_gates():
    """Finding 1: a service can be present yet have no store to load

    (``permission_store`` returns ``None``) -- this must degrade to the
    same allow-floor behavior as no service at all, never crash and never
    become allow-everything for tagged tools."""
    gate = BuiltinToolGate(_ServiceWithoutStore())
    assert gate.check(CalculatorTool(), RUN) is None
    assert gate.check(_Mutating(), RUN) is not None


def test_build_builtin_gate_with_no_service_still_gates():
    """Finding 2: ``build_builtin_gate()`` with no argument must return a
    gate that still gates -- ``None`` is never "ungated" (Constraint 7)."""
    gate = build_builtin_gate()
    assert isinstance(gate, BuiltinToolGate)
    assert gate.check(CalculatorTool(), RUN) is None
    assert gate.check(_Mutating(), RUN) is not None


def test_build_builtin_gate_uses_the_passed_service():
    """Finding 2: ``build_builtin_gate(service)`` must actually wire the
    given service in -- proven by its kill switch taking effect."""
    svc = _FakeService(kill=True)
    gate = build_builtin_gate(svc)
    reason = gate.check(CalculatorTool(), RUN)
    assert reason is not None and "kill switch" in reason.lower()


def test_effective_deny_wins_over_stamped_approve_once():
    """Finding 1: an effective ``deny`` (Off) must be absolute -- a
    stamped ``approve_once`` for this turn must NOT override it. Before
    the fix, ``check()`` consulted the stamp before the resolved state,
    so a permitting stamp on a tool the user set to Off would still let
    it execute."""
    payload = {
        "profiles": {
            "default": {
                "servers": {"agent:builtin": {"default": "deny"}},
            }
        }
    }
    gate = BuiltinToolGate(_FakeService(payload=payload))
    gate.begin_turn(RUN)
    gate.stamp(RUN, "calculator", "approve_once")
    reason = gate.check(CalculatorTool(), RUN)
    assert reason is not None and "off" in reason.lower()


def test_effective_deny_wins_over_live_session_approval():
    """Finding 1: an effective ``deny`` (Off) must be absolute -- a live
    session approval for this turn must NOT override it either. Before
    the fix, a session-approved tool short-circuited before the resolved
    ``deny`` branch was ever reached."""
    payload = {
        "profiles": {
            "default": {
                "servers": {"agent:builtin": {"default": "deny"}},
            }
        }
    }
    gate = BuiltinToolGate(_FakeService(payload=payload, session={"calculator"}))
    reason = gate.check(CalculatorTool(), RUN)
    assert reason is not None and "off" in reason.lower()


# --- task-628: nested sub-agent stamp scoping -------------------------------


def test_stamp_scope_restores_stamps_after_a_nested_run():
    """A child run's begin_turn() must not clobber the parent's stamps.

    `spawn_subagent` runs the child's whole loop INLINE on the parent's
    call stack, and the child invokes the SAME shared review hook, whose
    first act is `begin_turn()`. Without a scope the parent's verdicts for
    this turn are wiped before its own remaining same-batch tool calls are
    dispatched. Mirrors `MCPToolProvider.stamp_scope`.

    PR2a Task 5: the nested `begin_turn` here deliberately uses the SAME
    run id as the parent. A real child now has its OWN run id and cannot
    reach this slice at all (that is the new, load-bearing protection --
    see `test_gate_run_scoping.py`); reusing the id is what still
    exercises the scope's own guarantee, which is unchanged: whatever
    happens to this run's slice inside the scope is undone on exit.
    """
    gate = BuiltinToolGate(_FakeService())
    gate.begin_turn(RUN)
    gate.stamp(RUN, "write_thing", "approve_once")

    with gate.stamp_scope(RUN):
        # Stand in for the child's own turn against the shared gate.
        gate.begin_turn(RUN)
        gate.stamp(RUN, "other_tool", "deny")
        assert gate.check(_Mutating(), RUN) is not None  # child wiped it in-scope

    # Parent's verdict is back, and the child's is gone (restore, not merge).
    assert gate.check(_Mutating(), RUN) is None
    assert {key: value.decision for key, value in gate._stamps.items()} == {
        (RUN, "write_thing"): "approve_once"
    }


def test_stamp_scope_restores_even_when_the_nested_run_raises():
    gate = BuiltinToolGate(_FakeService())
    gate.begin_turn(RUN)
    gate.stamp(RUN, "write_thing", "approve_once")

    try:
        with gate.stamp_scope(RUN):
            gate.begin_turn(RUN)
            raise RuntimeError("child blew up")
    except RuntimeError:
        pass

    assert gate.check(_Mutating(), RUN) is None


def test_stamp_scope_is_reentrant_for_nested_scopes():
    gate = BuiltinToolGate(_FakeService())
    gate.begin_turn(RUN)
    gate.stamp(RUN, "write_thing", "approve_once")
    with gate.stamp_scope(RUN):
        gate.begin_turn(RUN)
        gate.stamp(RUN, "write_thing", "deny")
        with gate.stamp_scope(RUN):
            gate.begin_turn(RUN)
        assert {key: value.decision for key, value in gate._stamps.items()} == {
            (RUN, "write_thing"): "deny"
        }
    assert {key: value.decision for key, value in gate._stamps.items()} == {
        (RUN, "write_thing"): "approve_once"
    }


# --- task-627 (P2 Task 2): settings-time enumeration -------------------------


def test_builtin_permission_rows_lists_live_tools_with_resolved_state():
    from tldw_chatbook.Agents.builtin_tool_gate import builtin_permission_rows

    rows = builtin_permission_rows({})  # empty payload -> the allow floor
    by_name = {r.name: r for r in rows}
    assert "calculator" in by_name and "get_current_datetime" in by_name
    # Untagged tools resolve to the built-in floor, not the MCP "ask" default.
    assert by_name["calculator"].effective.state == "allow"
    assert by_name["calculator"].effective.origin == "builtin_default"
    assert by_name["calculator"].orphaned is False
    assert by_name["calculator"].description  # carried for display


def test_builtin_permission_rows_reflects_a_stored_override():
    from tldw_chatbook.Agents.builtin_tool_gate import builtin_permission_rows
    from tldw_chatbook.MCP.permission_store import BUILTIN_TOOL_SERVER_KEY

    payload = {
        "profiles": {
            "default": {
                "servers": {
                    BUILTIN_TOOL_SERVER_KEY: {
                        "tools": {"calculator": {"state": "deny"}}
                    }
                }
            }
        }
    }
    row = {r.name: r for r in builtin_permission_rows(payload)}["calculator"]
    assert row.effective.state == "deny"
    assert row.effective.origin == "tool_override"


def test_builtin_permission_rows_surfaces_orphaned_stored_entries():
    """A decision stored for a tool a later release removed must still be
    listed, or the user cannot clear it."""
    from tldw_chatbook.Agents.builtin_tool_gate import builtin_permission_rows
    from tldw_chatbook.MCP.permission_store import BUILTIN_TOOL_SERVER_KEY

    payload = {
        "profiles": {
            "default": {
                "servers": {
                    BUILTIN_TOOL_SERVER_KEY: {
                        "tools": {"tool_that_no_longer_exists": {"state": "allow"}}
                    }
                }
            }
        }
    }
    rows = {r.name: r for r in builtin_permission_rows(payload)}
    assert rows["tool_that_no_longer_exists"].orphaned is True
    assert rows["calculator"].orphaned is False


def test_builtin_permission_rows_needs_no_agent_run():
    """Enumeration must not start a run or build a gate."""
    import tldw_chatbook.Agents.tool_catalog as tc
    from tldw_chatbook.Agents.builtin_tool_gate import builtin_permission_rows

    calls = []
    original = tc.build_builtin_gate
    tc.build_builtin_gate = lambda *a, **k: calls.append(1) or original(*a, **k)
    try:
        builtin_permission_rows({})
    finally:
        tc.build_builtin_gate = original
    assert calls == []  # the lazy gate was never built


def test_network_tag_floors_inherited_allow_to_ask():
    """Egress is the exfiltration leg of a prompt-injection chain.

    An untagged read-only fetch would resolve to the built-in allow floor
    and execute silently, so `network` joins `BUILTIN_HIGH_RISK_TAGS` (not
    the shared `HIGH_RISK_TAGS` -- widening that would make remote MCP
    tools start prompting too, which is not this change's call to make).
    """
    from tldw_chatbook.Agents.builtin_tool_gate import tool_ref
    from tldw_chatbook.MCP.permission_store import resolve_builtin_state

    state = resolve_builtin_state({}, tool_ref(_Networked()))

    assert state.state == "ask"
    assert state.risk_floored is True


# --- task-3240: unified [tools]/[console] gate enumerator -------------------
#
# Seam namespace note (task-32804.7): `all_tool_gates()` /
# `_off_tool_gate_status()` now read the whole config ONCE via
# `_gate_config_snapshot()` ->
# `tldw_chatbook.config.load_cli_config_and_ensure_existence` (a FUNCTION-LOCAL
# import), instead of a `get_cli_setting` per gate key. These tests patch that
# loader with a controlled config, so gate states stay deterministic and
# environment-independent (an empty config = every gate at its own default).


def _patch_gate_config(monkeypatch, *, tools=None, console=None):
    """Patch the single config load the gate enumerators now make."""
    import tldw_chatbook.config as config_module

    config = {"tools": dict(tools or {}), "console": dict(console or {})}
    monkeypatch.setattr(
        config_module,
        "load_cli_config_and_ensure_existence",
        lambda *a, **k: config,
    )
    return config


def _tools_all_on():
    """Every `[tools]` gate key set to True (for the 'all gates on' baselines)."""
    from tldw_chatbook.Agents.builtin_tool_gate import _gate_key_pairs

    return {k: True for section, k in _gate_key_pairs() if section == "tools"}


def test_all_tool_gates_enumerates_every_gate_with_sections_and_groups(monkeypatch):
    import tldw_chatbook.config as config_module
    from tldw_chatbook.Agents.builtin_tool_gate import ToolGate, all_tool_gates
    from tldw_chatbook.Agents.code_review_models import CODE_REVIEW_GATE_KEY
    from tldw_chatbook.Agents.local_tool_provider import WEB_DEEP_SEARCH_GATE_KEY
    from tldw_chatbook.Agents.tool_catalog import _GATEABLE_BUILTINS

    _patch_gate_config(monkeypatch)

    gates = all_tool_gates()
    # Every table builtin, the hand-listed code-review gate, five local
    # gates, and the Full agent tools gate retain their own contract.
    assert len(gates) == len(_GATEABLE_BUILTINS) + 7
    assert all(isinstance(gate, ToolGate) for gate in gates)

    # The _GATEABLE_BUILTINS rows come first, in registration order,
    # constants-not-literals (a re-typed key here would drift silently the
    # moment _GATEABLE_BUILTINS gains or reorders an entry).
    builtin_gates = gates[: len(_GATEABLE_BUILTINS)]
    assert [g.key for g in builtin_gates] == [e.gate_key for e in _GATEABLE_BUILTINS]
    assert [g.tool_name for g in builtin_gates] == [
        e.tool_name for e in _GATEABLE_BUILTINS
    ]
    assert all(g.section == "tools" and g.group == "builtin" for g in builtin_gates)
    assert all(
        g.description for g in builtin_gates
    )  # real tool descriptions, never blank
    assert all(g.enabled is False for g in builtin_gates)  # no override -> all off

    # Native multi-model review is not a Tool subclass: hand-listed right
    # after the table rows, in the same Agent built-ins group, default ON.
    review = gates[len(_GATEABLE_BUILTINS)]
    assert (review.section, review.key) == ("tools", CODE_REVIEW_GATE_KEY)
    assert review.tool_name == "code_review_guide"
    assert review.group == "builtin"
    assert review.enabled is True  # missing key -> ON by default
    assert review.title.strip() and review.description.strip()

    # The local group: master switch FIRST, then web_deep_search, then
    # ask_user, then character_tools (PRD A12 / TASK-32954: both default ON),
    # then kanban_tools (TASK-43781: opt-in, so default OFF).
    local_gates = gates[len(_GATEABLE_BUILTINS) + 1 : len(_GATEABLE_BUILTINS) + 6]
    assert len(local_gates) == 5
    assert local_gates[0].section == "console"
    assert local_gates[0].key == "local_tools_enabled"
    assert local_gates[0].group == "local"
    assert local_gates[0].enabled is True  # missing key -> available by default
    assert "workspace, web, and Watchlists" in local_gates[0].description
    assert "standard web research" not in local_gates[0].description
    assert local_gates[1].section == "tools"
    assert local_gates[1].key == WEB_DEEP_SEARCH_GATE_KEY
    assert local_gates[1].group == "local"
    assert local_gates[2].section == "tools"
    assert local_gates[2].key == "ask_user_enabled"
    assert local_gates[2].tool_name == "ask_user"
    assert local_gates[2].group == "local"
    assert local_gates[2].enabled is True  # missing key -> ON by default
    assert local_gates[3].section == "tools"
    assert local_gates[3].key == "character_tools_enabled"
    assert local_gates[3].tool_name == "character_save"
    assert local_gates[3].group == "local"
    assert local_gates[3].enabled is True  # missing key -> ON by default
    assert local_gates[4].section == "tools"
    assert local_gates[4].key == "kanban_tools_enabled"
    assert local_gates[4].tool_name == "kanban_move_card"
    assert local_gates[4].group == "local"
    assert local_gates[4].enabled is False  # opt-in: missing key -> OFF
    assert all(g.description for g in local_gates)

    # TASK-34100.5.3: the agent group's one gate comes last and is off by
    # default -- plain chat keeps the light surface until it is turned on.
    agent_gate = gates[-1]
    assert (agent_gate.section, agent_gate.key) == ("tools", "full_agent_tools_enabled")
    assert agent_gate.group == "agent"
    assert agent_gate.enabled is False
    assert agent_gate.title == "Full agent tools"


def test_all_tool_gates_carry_display_titles_from_the_shared_table(monkeypatch):
    """task-32284: every gate renders a human name, and the builtin rows take
    theirs from `_GATEABLE_BUILTINS` -- the same rows the first-run wizard
    reads, so the two surfaces cannot name the same tool differently."""
    import tldw_chatbook.config as config_module
    from tldw_chatbook.Agents.builtin_tool_gate import all_tool_gates
    from tldw_chatbook.Agents.tool_catalog import _GATEABLE_BUILTINS

    _patch_gate_config(monkeypatch)

    gates = all_tool_gates()
    assert all(gate.title.strip() for gate in gates)
    builtin_gates = gates[: len(_GATEABLE_BUILTINS)]
    assert [g.title for g in builtin_gates] == [e.title for e in _GATEABLE_BUILTINS]
    assert [g.description for g in builtin_gates] == [
        e.blurb for e in _GATEABLE_BUILTINS
    ]


def test_only_externally_published_gates_are_flagged_restart_required(monkeypatch):
    """task-32284 AC#3: the pane's note must be honest per gate.

    Every provider in this pane is rebuilt per Console agent run
    (`Chat/console_agent_bridge.py`'s `_compose_run_registry_and_allowed`
    constructs `BuiltinToolProvider` and `console_chat_controller.py`'s
    `_compose_local_provider` constructs `LocalToolProvider` for each run),
    so no gate here needs an app restart for the agent path. The single
    exception is a gate that ALSO decides what the built-in MCP *server*
    publishes to external clients (only reached when `[mcp]
    expose_local_tools` is on): that list is built once when the server
    starts.
    """
    import tldw_chatbook.config as config_module
    from tldw_chatbook.Agents.builtin_tool_gate import all_tool_gates
    from tldw_chatbook.Agents.local_tool_provider import WEB_DEEP_SEARCH_GATE_KEY

    _patch_gate_config(monkeypatch)

    gates = all_tool_gates()
    assert [g.key for g in gates if g.restart_required] == [WEB_DEEP_SEARCH_GATE_KEY]


def test_all_tool_gates_rows_carry_an_effect_scope_from_one_table(monkeypatch):
    """task-35153: every gate row names WHEN flipping it takes effect.

    The scope is the truth the hub pane, the Settings Tools & MCP category
    and the first-run Tools step all render; it lives HERE, on the row,
    not in per-surface copy. From code: every provider is rebuilt per
    Console agent run (next chat); the single restart gate is
    ``web_deep_search_enabled`` -- the one `[tools]` key also read by
    ``MCP/local_server_tools.py::build_server_local_provider()``, which
    runs once when the external MCP server starts (``MCP/server.py``).
    """
    import tldw_chatbook.config as config_module
    from tldw_chatbook.Agents.builtin_tool_gate import (
        EFFECT_SCOPE_NEXT_CHAT,
        EFFECT_SCOPE_RESTART,
        LOCAL_TOOLS_MASTER_KEY,
        all_tool_gates,
    )
    from tldw_chatbook.Agents.local_tool_provider import (
        ASK_USER_GATE_KEY,
        WEB_DEEP_SEARCH_GATE_KEY,
    )
    from tldw_chatbook.Agents.tool_catalog import _GATEABLE_BUILTINS

    _patch_gate_config(monkeypatch)

    gates = all_tool_gates()
    valid = {EFFECT_SCOPE_NEXT_CHAT, EFFECT_SCOPE_RESTART}
    assert all(gate.effect_scope in valid for gate in gates), [
        (gate.key, gate.effect_scope) for gate in gates
    ]

    # Pin the one restart gate, by name.
    assert [
        gate.key for gate in gates if gate.effect_scope == EFFECT_SCOPE_RESTART
    ] == [WEB_DEEP_SEARCH_GATE_KEY]

    # Representative next-chat gates, one per kind: a builtin row, the local
    # group's master switch, and a default-ON local gate.
    by_key = {gate.key: gate for gate in gates}
    assert by_key[_GATEABLE_BUILTINS[0].gate_key].effect_scope == EFFECT_SCOPE_NEXT_CHAT
    assert by_key[LOCAL_TOOLS_MASTER_KEY].effect_scope == EFFECT_SCOPE_NEXT_CHAT
    assert by_key[ASK_USER_GATE_KEY].effect_scope == EFFECT_SCOPE_NEXT_CHAT

    # The pre-task boolean is DERIVED from the field, never independent.
    assert [gate.key for gate in gates if gate.restart_required] == [
        WEB_DEEP_SEARCH_GATE_KEY
    ]


def test_tool_gate_effect_suffix_renders_one_short_label_per_scope():
    """task-35153: one short human string per scope (TASK-35018/35019 copy
    rules), rendered as the ONE suffix every surface appends."""
    from tldw_chatbook.Agents.builtin_tool_gate import (
        EFFECT_SCOPE_LABELS,
        EFFECT_SCOPE_NEXT_CHAT,
        EFFECT_SCOPE_RESTART,
        tool_gate_effect_suffix,
    )

    assert set(EFFECT_SCOPE_LABELS) == {EFFECT_SCOPE_NEXT_CHAT, EFFECT_SCOPE_RESTART}
    assert all(label and not label.isupper() for label in EFFECT_SCOPE_LABELS.values())
    assert tool_gate_effect_suffix(EFFECT_SCOPE_NEXT_CHAT) == " (next chat)"
    assert tool_gate_effect_suffix(EFFECT_SCOPE_RESTART) == " (restart to apply)"
    # An unknown scope renders nothing rather than a wrong promise.
    assert tool_gate_effect_suffix("nonsense") == ""


def test_gate_effect_scopes_is_config_free_and_covers_every_gate(monkeypatch):
    """task-35153: the scope table is ONE assignment the rows read from.

    Config-free on purpose: the first-run wizard renders scope suffixes
    from it without a disk read, and the assignment can never drift from
    ``all_tool_gates()`` because the rows take their scope from this map.
    """
    import tldw_chatbook.config as config_module
    from tldw_chatbook.Agents.builtin_tool_gate import (
        EFFECT_SCOPE_RESTART,
        _gate_key_pairs,
        all_tool_gates,
        gate_effect_scopes,
    )
    from tldw_chatbook.Agents.local_tool_provider import WEB_DEEP_SEARCH_GATE_KEY

    def _boom(*_args, **_kwargs):
        raise AssertionError("the scope table must not read config")

    monkeypatch.setattr(config_module, "load_cli_config_and_ensure_existence", _boom)

    scopes = gate_effect_scopes()
    assert set(scopes) == set(_gate_key_pairs())
    assert scopes[("tools", WEB_DEEP_SEARCH_GATE_KEY)] == EFFECT_SCOPE_RESTART

    _patch_gate_config(monkeypatch)
    assert {
        (gate.section, gate.key): gate.effect_scope for gate in all_tool_gates()
    } == scopes


def test_tool_gate_breadcrumb_names_the_tool_gates_pane(monkeypatch):
    """task-32284 AC#4: the Permissions legend's gate-off count says WHERE
    the gates live -- "the built-in server detail" never named the pane."""
    import tldw_chatbook.config as config_module
    from tldw_chatbook.Agents.builtin_tool_gate import (
        LOCAL_TOOLS_MASTER_KEY,
        TOOL_GATES_PANE_PATH,
        tool_gate_breadcrumb,
    )

    # TASK-36387, rewritten on purpose: MCP is a Settings category now.
    assert TOOL_GATES_PANE_PATH == (
        "Settings ▸ Tools & MCP ▸ Servers ▸ built-in row ▸ Tool gates"
    )

    _patch_gate_config(monkeypatch)
    everything_but_the_master_off = tool_gate_breadcrumb()
    assert everything_but_the_master_off is not None
    assert TOOL_GATES_PANE_PATH in everything_but_the_master_off

    _patch_gate_config(
        monkeypatch, tools=_tools_all_on(), console={LOCAL_TOOLS_MASTER_KEY: False}
    )
    master_off = tool_gate_breadcrumb()
    assert master_off is not None
    assert TOOL_GATES_PANE_PATH in master_off


def test_all_tool_gates_enabled_is_coerced_not_raw_truthy(monkeypatch):
    """A quoted "false" must read as OFF -- the same class of bug
    task-3240's tool_catalog.py fix closed at the registration layer;
    this pins it at the enumerator layer too."""
    import tldw_chatbook.config as config_module
    from tldw_chatbook.Agents.builtin_tool_gate import all_tool_gates
    from tldw_chatbook.Agents.tool_catalog import _GATEABLE_BUILTINS

    target_key = _GATEABLE_BUILTINS[0].gate_key

    _patch_gate_config(monkeypatch, tools={target_key: "false"})
    gates = {gate.key: gate for gate in all_tool_gates()}
    assert gates[target_key].enabled is False


def test_all_tool_gates_enabled_coerces_quoted_true(monkeypatch):
    import tldw_chatbook.config as config_module
    from tldw_chatbook.Agents.builtin_tool_gate import all_tool_gates
    from tldw_chatbook.Agents.tool_catalog import _GATEABLE_BUILTINS

    target_key = _GATEABLE_BUILTINS[0].gate_key

    _patch_gate_config(monkeypatch, tools={target_key: "true"})
    gates = {gate.key: gate for gate in all_tool_gates()}
    assert gates[target_key].enabled is True


def test_all_tool_gates_enabled_passes_through_real_bools(monkeypatch):
    import tldw_chatbook.config as config_module
    from tldw_chatbook.Agents.builtin_tool_gate import all_tool_gates
    from tldw_chatbook.Agents.local_tool_provider import WEB_DEEP_SEARCH_GATE_KEY

    _patch_gate_config(
        monkeypatch,
        console={"local_tools_enabled": True},
        tools={WEB_DEEP_SEARCH_GATE_KEY: False},
    )
    gates = {gate.key: gate for gate in all_tool_gates()}
    assert gates["local_tools_enabled"].enabled is True
    assert gates[WEB_DEEP_SEARCH_GATE_KEY].enabled is False


def test_web_deep_search_gate_key_is_the_relocated_constant_not_a_literal(monkeypatch):
    """Spec: 'the two hand-listed entries don't drift from their source
    constants (assert WEB_DEEP_SEARCH_GATE_KEY equality rather than a
    re-typed literal)'."""
    import tldw_chatbook.config as config_module
    from tldw_chatbook.Agents.builtin_tool_gate import all_tool_gates
    from tldw_chatbook.Agents.local_tool_provider import WEB_DEEP_SEARCH_GATE_KEY

    _patch_gate_config(monkeypatch)
    gate = next(g for g in all_tool_gates() if g.tool_name == "web_deep_search")
    assert gate.key == WEB_DEEP_SEARCH_GATE_KEY


def test_tool_gate_breadcrumb_absent_when_all_gates_are_on(monkeypatch):
    import tldw_chatbook.config as config_module
    from tldw_chatbook.Agents.builtin_tool_gate import tool_gate_breadcrumb

    _patch_gate_config(
        monkeypatch, tools=_tools_all_on(), console={"local_tools_enabled": True}
    )
    assert tool_gate_breadcrumb() is None


def test_tool_gate_breadcrumb_names_the_off_count(monkeypatch):
    import tldw_chatbook.config as config_module
    from tldw_chatbook.Agents.builtin_tool_gate import (
        all_tool_gates,
        tool_gate_breadcrumb,
    )

    from tldw_chatbook.Agents.tool_catalog import _GATEABLE_BUILTINS

    _patch_gate_config(monkeypatch)
    gates = all_tool_gates()  # master defaults on; every other gate defaults off
    # + web_deep_search + kanban_tools (TASK-43781) + Full agent tools
    # (TASK-34100.5.3), - the master
    off_count = len(_GATEABLE_BUILTINS) + 3
    text = tool_gate_breadcrumb(gates)
    assert text is not None
    assert str(off_count) in text
    assert "Tools mode" in text
    assert "web_search, web_fetch, web_crawl" not in text


def test_tool_gate_breadcrumb_names_expanded_principal_when_master_is_off(
    monkeypatch,
):
    import tldw_chatbook.config as config_module
    from tldw_chatbook.Agents.builtin_tool_gate import (
        LOCAL_TOOLS_MASTER_KEY,
        tool_gate_breadcrumb,
    )

    _patch_gate_config(
        monkeypatch, tools=_tools_all_on(), console={LOCAL_TOOLS_MASTER_KEY: False}
    )

    text = tool_gate_breadcrumb()
    assert text is not None
    assert "Enable 'Local workspace, web, and Watchlists tools'" in text
    assert "local/web" not in text


def test_code_review_gate_switch_reads_and_counts_the_tools_key(monkeypatch):
    """The `[tools] code_review_enabled` gate has a hub switch like the rest."""
    from tldw_chatbook.Agents.builtin_tool_gate import (
        EFFECT_SCOPE_NEXT_CHAT,
        all_tool_gates,
        count_off_tool_gates,
    )
    from tldw_chatbook.Agents.code_review_models import CODE_REVIEW_GATE_KEY

    _patch_gate_config(
        monkeypatch,
        tools=_tools_all_on() | {CODE_REVIEW_GATE_KEY: "false"},
        console={"local_tools_enabled": True},
    )
    gate = next(g for g in all_tool_gates() if g.key == CODE_REVIEW_GATE_KEY)
    assert gate.enabled is False
    assert gate.effect_scope == EFFECT_SCOPE_NEXT_CHAT
    assert count_off_tool_gates() == 1


def test_gate_key_pairs_and_all_tool_gates_can_never_drift(monkeypatch):
    """Qodo PR #1453: the count path (`_gate_key_pairs`) and the full
    enumerator (`all_tool_gates`) hand-build the same key set in two
    places — this pin makes silent divergence impossible."""
    from tldw_chatbook.Agents.builtin_tool_gate import _gate_key_pairs, all_tool_gates

    _patch_gate_config(monkeypatch)
    assert [(g.section, g.key) for g in all_tool_gates()] == _gate_key_pairs()


def test_count_off_tool_gates_constructs_no_tools(monkeypatch):
    """The breadcrumb's count-only path must never instantiate a Tool
    (it runs on every Permissions-mode resync; construction also spams
    warnings for optional tools missing on this system)."""
    from tldw_chatbook.Agents import builtin_tool_gate, tool_catalog
    from tldw_chatbook.Agents.builtin_tool_gate import TOOL_GATES_PANE_PATH
    from tldw_chatbook.Agents.tool_catalog import _GATEABLE_BUILTINS

    def explode(entry):
        raise AssertionError(f"count path constructed a tool: {entry}")

    monkeypatch.setattr(tool_catalog, "build_gateable_tool", explode)
    _patch_gate_config(monkeypatch)
    # + web_deep_search + kanban_tools (TASK-43781) + Full agent tools
    # (TASK-34100.5.3), - the master
    off_count = len(_GATEABLE_BUILTINS) + 3
    assert builtin_tool_gate.count_off_tool_gates() == off_count
    breadcrumb = builtin_tool_gate.tool_gate_breadcrumb()
    assert breadcrumb is not None
    assert f"{off_count} tool gate(s)" in breadcrumb
    assert "workspace, web, and Watchlists master switch in Tools mode" in breadcrumb
    assert "local/web" not in breadcrumb
    assert TOOL_GATES_PANE_PATH in breadcrumb


def test_tool_gate_breadcrumb_loads_config_once_not_per_gate(monkeypatch):
    """task-32804.7: the breadcrumb's gate-state read is ONE config load, not
    one storage-admission-scoped `get_cli_setting` per gate key (~4.8 ms each;
    the finding measured ~56 ms per Permissions-matrix Space press). Count and
    master-state messaging share one coherent config snapshot."""
    import tldw_chatbook.config as config_module
    from tldw_chatbook.Agents import builtin_tool_gate

    loads = {"n": 0}
    empty = {"tools": {}, "console": {}}

    def counting_load(*args, **kwargs):
        loads["n"] += 1
        return empty

    monkeypatch.setattr(
        config_module, "load_cli_config_and_ensure_existence", counting_load
    )

    # And the per-key reader must not be consulted at all any more.
    def _no_per_key(*args, **kwargs):
        raise AssertionError("gate enumeration must not read keys one at a time")

    monkeypatch.setattr(config_module, "get_cli_setting", _no_per_key)

    breadcrumb = builtin_tool_gate.tool_gate_breadcrumb()

    # Empty config -> most gates at their default-off -> a breadcrumb exists.
    assert breadcrumb is not None
    assert loads["n"] == 1


# -- task-32291: session approvals are reviewable and revocable --------------


def _real_service():
    """A REAL `UnifiedMCPControlPlaneService` -- the gate's list/revoke pair
    delegates to it, so a fake would only pin the delegation shape, not the
    round trip. No local store is wired: an approval captured without a
    policy digest never touches the permission store (see
    `approve_for_session()`'s compatibility branch), which is exactly the
    shape `BuiltinToolGate.stamp()` uses.
    """
    from types import SimpleNamespace

    from tldw_chatbook.MCP.unified_control_plane_service import (
        UnifiedMCPControlPlaneService,
    )

    return UnifiedMCPControlPlaneService(
        local_service=SimpleNamespace(),
        server_service=None,
        target_store=None,
        context_store=None,
    )


def test_gate_lists_and_revokes_its_own_session_approval():
    """AC#1/#2 for the built-in side: a session grant is enumerable through
    the gate, and revoking it makes the next run's `check()` refuse again
    (the gate's own "asks again" -- `BuiltinToolProvider.invoke` turns that
    string into a failed result and the review hook re-prompts)."""
    service = _real_service()
    gate = BuiltinToolGate(service)
    gate.stamp(RUN, "write_thing", "approve_session")

    assert gate.list_session_approvals() == [("agent:builtin", "write_thing")]
    # A DIFFERENT run has no stamp of its own -- only the session grant can
    # permit it.
    assert gate.check(_Mutating(), "run-2") is None

    assert gate.revoke_session_approval("agent:builtin", "write_thing") is True

    assert gate.list_session_approvals() == []
    assert gate.is_session_approved("write_thing") is False
    assert gate.check(_Mutating(), "run-2") is not None


def test_gate_lists_only_builtin_approvals_from_its_own_profile():
    """The gate is the BUILT-IN facade over a store shared with MCP tools:
    an MCP server's grant, and a grant under another profile, are not the
    gate's to list or revoke."""
    service = _real_service()
    service.approve_for_session("local:docs", "search", profile_id="research")
    service.approve_for_session("agent:builtin", "calculator", profile_id="other")
    gate = BuiltinToolGate(service, profile_id="research")
    gate.stamp(RUN, "write_thing", "approve_session")

    assert gate.list_session_approvals() == [("agent:builtin", "write_thing")]
    assert gate.revoke_session_approval("local:docs", "search") is False
    assert service.is_session_approved("local:docs", "search", profile_id="research")


def test_service_less_gate_has_nothing_to_list_or_revoke():
    """Constraint 7's fail-soft shape: no service means no grants, never a
    crash -- same contract as `is_session_approved()` above."""
    gate = BuiltinToolGate(None)

    assert gate.list_session_approvals() == []
    assert gate.revoke_session_approval("agent:builtin", "write_thing") is False


@pytest.mark.parametrize(
    "raw,unanswered,expected",
    [
        ("deny", False, "denied"),
        ("deny", True, None),
        ("approve_once", False, "approved"),
        ("timeout", False, None),
        (None, False, None),
    ],
)
def test_builtin_detailed_gate_preserves_answer_authority(raw, unanswered, expected):
    gate = BuiltinToolGate(service=None)
    tool = _Mutating()
    if raw is not None:
        gate.stamp(RUN, tool.name, raw, unanswered=unanswered)
    detailed = gate.check_detailed(tool, RUN)
    assert detailed.approval_decision == expected
    assert detailed.refusal == gate.check(tool, RUN)
    with gate.stamp_scope(RUN):
        gate.stamp(RUN, tool.name, "approve_once")
    assert gate.check_detailed(tool, RUN) == detailed
    gate.begin_turn(RUN)
    assert gate.check_detailed(tool, RUN).approval_decision is None


@pytest.mark.parametrize(
    "state,kill,expected",
    [("deny", False, "denied"), ("ask", True, None), ("ask", False, None)],
)
def test_builtin_invocation_off_vs_kill_or_unstamped(state, kill, expected):
    from tldw_chatbook.Agents.tool_catalog import BuiltinToolProvider
    from tldw_chatbook.MCP.permission_store import EffectiveToolState

    gate = BuiltinToolGate(service=None)
    reads = []
    gate._kill_switch = lambda: kill
    gate.resolve = lambda tool: (
        reads.append(tool.name)
        or EffectiveToolState(state=state, origin="tool_override")
    )
    provider = BuiltinToolProvider(gate=gate)
    provider._tools["write_thing"] = _Mutating()
    result = provider.invoke("builtin:write_thing", {})
    assert not result.ok and result.outcome == "blocked"
    assert result.approval_decision == expected
    assert len(reads) == (0 if kill else 1)


def test_builtin_approved_execution_failure_retains_fact():
    from tldw_chatbook.Agents.run_context import use_run_id
    from tldw_chatbook.Agents.tool_catalog import BuiltinToolProvider

    class Failing(_Mutating):
        async def execute(self, **kwargs):
            raise RuntimeError("ordinary failure")

    gate = BuiltinToolGate(service=None)
    provider = BuiltinToolProvider(gate=gate)
    provider._tools["write_thing"] = Failing()
    gate.stamp(RUN, "write_thing", "approve_once")
    with use_run_id(RUN):
        result = provider.invoke("builtin:write_thing", {})
    assert not result.ok and result.outcome is None
    assert result.approval_decision == "approved"


def test_builtin_ephemeral_refusal_is_not_an_approval_fact():
    from tldw_chatbook.Agents.run_context import use_run_id
    from tldw_chatbook.Agents.tool_catalog import BuiltinToolProvider
    from tldw_chatbook.Tools.file_operation_tools import WriteFileTool

    gate = BuiltinToolGate(service=None)
    provider = BuiltinToolProvider(gate=gate, ephemeral=True)
    provider._tools["write_file"] = WriteFileTool()
    gate.stamp(RUN, "write_file", "approve_once")
    with use_run_id(RUN):
        result = provider.invoke(
            "builtin:write_file", {"file_path": "unused", "content": "unused"}
        )
    assert not result.ok and result.outcome == "blocked"
    assert result.approval_decision is None


@pytest.fixture
def strict_authority(tmp_path, monkeypatch):
    """A real store whose legacy recovery paths must never be entered."""
    authority_dir = tmp_path / "authority"
    authority_dir.mkdir()
    store = MCPPermissionStore(authority_dir / "permissions.json")
    store.path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "kill_switch": False,
                "profiles": {"default": {"global_default": "ask", "servers": {}}},
            }
        )
    )

    def forbidden(*args, **kwargs):
        pytest.fail("Strict checks entered a legacy recovery or service read")

    monkeypatch.setattr(store, "load", forbidden)
    monkeypatch.setattr(store, "save", forbidden)
    service = SimpleNamespace(
        permission_store=store,
        get_kill_switch=forbidden,
        is_session_approved=forbidden,
    )
    return store, service


@pytest.mark.parametrize("service", [None, SimpleNamespace(), _ServiceWithoutStore()])
def test_strict_missing_service_or_store_is_unavailable(service):
    gate = BuiltinToolGate(service)
    with pytest.raises(PermissionStoreSnapshotError):
        gate.resolve(CalculatorTool(), strict=True)
    result = gate.check_detailed(CalculatorTool(), RUN, strict=True)
    assert result.refusal is not None
    assert result.refusal_code == "unavailable"
    assert result.approval_decision is None


@pytest.mark.parametrize("failure", ["missing", "corrupt", "schema", "unreadable"])
def test_strict_authority_failure_never_repairs_or_grants(
    strict_authority, monkeypatch, failure
):
    store, service = strict_authority
    original = store.path.read_bytes()
    if failure == "missing":
        store.path.unlink()
    elif failure == "corrupt":
        store.path.write_bytes(b"{private-broken-payload")
    elif failure == "schema":
        store.path.write_text('{"schema_version":99}')
    else:
        real_read = Path.read_bytes

        def unreadable(path):
            if path == store.path:
                raise PermissionError("private-path")
            return real_read(path)

        monkeypatch.setattr(Path, "read_bytes", unreadable)
    before = store.path.read_text() if store.path.exists() else None
    gate = BuiltinToolGate(service)
    gate.stamp(RUN, "calculator", "approve_once")
    result = gate.check_detailed(CalculatorTool(), RUN, strict=True)
    assert result.refusal_code == "unavailable"
    assert result.refusal is not None
    assert result.approval_decision is None
    assert "private" not in result.refusal
    with pytest.raises(PermissionStoreSnapshotError):
        gate.resolve(CalculatorTool(), strict=True)
    assert (store.path.read_text() if store.path.exists() else None) == before
    assert sorted(p.name for p in store.path.parent.iterdir()) == (
        [] if failure == "missing" else ["permissions.json"]
    )
    if failure == "unreadable":
        assert store.path.read_text() == original.decode()


@pytest.mark.parametrize("profile_id", ["missing", "", None, []])
def test_strict_requires_the_exact_captured_profile(strict_authority, profile_id):
    _, service = strict_authority
    gate = BuiltinToolGate(service, profile_id=profile_id)
    result = gate.check_detailed(CalculatorTool(), RUN, strict=True)
    assert result.refusal_code == "unavailable"
    with pytest.raises(PermissionStoreSnapshotError):
        gate.resolve(CalculatorTool(), strict=True)


def test_strict_named_profile_inherits_then_refuses_deleted_profile(strict_authority):
    store, service = strict_authority
    payload = json.loads(store.path.read_text())
    payload["profiles"]["research"] = {"servers": {}}
    payload["profiles"]["default"]["servers"] = {
        "agent:builtin": {"tools": {"write_thing": {"state": "allow"}}}
    }
    store.path.write_text(json.dumps(payload))
    gate = BuiltinToolGate(service, profile_id="research")
    assert gate.resolve(_Mutating(), strict=True).state == "allow"
    assert gate.check_detailed(_Mutating(), RUN, strict=True).refusal is None
    del payload["profiles"]["research"]
    store.path.write_text(json.dumps(payload))
    assert (
        gate.check_detailed(_Mutating(), RUN, strict=True).refusal_code == "unavailable"
    )


def test_strict_verdict_uses_one_snapshot_for_kill_and_policy(
    strict_authority, monkeypatch
):
    store, service = strict_authority
    original_read = store.read_snapshot_strict
    reads = []

    def read_then_revoke():
        snapshot = original_read()
        reads.append(snapshot)
        payload = json.loads(store.path.read_text())
        payload["kill_switch"] = True
        payload["profiles"]["default"]["servers"] = {
            "agent:builtin": {"default": "deny"}
        }
        store.path.write_text(json.dumps(payload))
        return snapshot

    monkeypatch.setattr(store, "read_snapshot_strict", read_then_revoke)
    gate = BuiltinToolGate(service)
    assert gate.check_detailed(CalculatorTool(), RUN, strict=True).refusal is None
    assert len(reads) == 1
    assert (
        gate.check_detailed(CalculatorTool(), RUN, strict=True).refusal_code
        == "kill_switch"
    )
    assert len(reads) == 2


def test_strict_bypasses_stale_turn_cache_without_replacing_it(tmp_path):
    store = MCPPermissionStore(tmp_path / "permissions.json")
    store.set_tool_state("agent:builtin", "calculator", "allow")
    gate = BuiltinToolGate(SimpleNamespace(permission_store=store))
    assert gate.resolve(CalculatorTool()).state == "allow"
    store.set_tool_state("agent:builtin", "calculator", "deny")
    assert gate.resolve(CalculatorTool(), strict=True).state == "deny"
    assert (
        gate.check_detailed(CalculatorTool(), RUN, strict=True).refusal_code == "denied"
    )
    assert gate.resolve(CalculatorTool()).state == "allow"
    gate.begin_turn(RUN)
    assert gate.resolve(CalculatorTool()).state == "deny"


@pytest.mark.parametrize(
    "state,kill,stamp,code,fact",
    [
        ("ask", False, None, "approval_required", None),
        ("ask", False, "approve_once", None, "approved"),
        ("ask", False, "deny", "denied", "denied"),
        ("deny", False, "approve_once", "denied", "denied"),
        ("allow", True, "approve_once", "kill_switch", None),
        ("allow", False, None, None, None),
    ],
)
def test_strict_codes_preserve_approval_facts(
    strict_authority, state, kill, stamp, code, fact
):
    store, service = strict_authority
    payload = json.loads(store.path.read_text())
    payload["kill_switch"] = kill
    payload["profiles"]["default"]["servers"] = {
        "agent:builtin": {"tools": {"write_thing": {"state": state}}}
    }
    store.path.write_text(json.dumps(payload))
    gate = BuiltinToolGate(service)
    if stamp:
        gate.stamp(RUN, "write_thing", stamp)
    result = gate.check_detailed(
        _Mutating(), RUN, strict=True, allow_session_approvals=False
    )
    assert result.refusal_code == code
    assert result.approval_decision == fact
    assert (result.refusal is None) == (code is None)


def test_session_approval_opt_out_leaves_ordinary_behavior_unchanged(strict_authority):
    _, service = strict_authority
    service.is_session_approved = lambda *args, **kwargs: True
    gate = BuiltinToolGate(service)
    assert gate.check_detailed(_Mutating(), RUN, strict=True).refusal is None
    result = gate.check_detailed(
        _Mutating(), RUN, strict=True, allow_session_approvals=False
    )
    assert result.refusal_code == "approval_required"
    ordinary = BuiltinToolGate(_FakeService(session={"write_thing"}))
    assert ordinary.check_detailed(_Mutating(), RUN).refusal is None
    assert ordinary.check_detailed(_Mutating(), RUN).refusal_code is None
    assert (
        ordinary.check_detailed(_Mutating(), RUN, allow_session_approvals=False).refusal
        is not None
    )


def test_review_row_captures_builtin_gate_profile_and_preserves_session_owner():
    from tldw_chatbook.Agents.agent_models import ToolCall
    from tldw_chatbook.Chat.console_chat_controller import build_tool_review_hook

    service = _FakeService(
        payload={
            "profiles": {
                "default": {"global_default": "allow", "servers": {}},
                "research": {"servers": {"agent:builtin": {"default": "ask"}}},
            }
        }
    )
    gate = BuiltinToolGate(service, profile_id="research")
    rows = []

    def request(pending):
        rows.extend(pending)
        return {"call-a": "approve_session"}

    hook = build_tool_review_hook(
        gate, SimpleNamespace(tool_for=lambda name: CalculatorTool()), None, request
    )
    hook([ToolCall("calculator", {}, "call-a")], RUN)
    assert rows[0].presentation_authority.profile_id == "research"
    assert rows[0].presentation_authority.profile_label == "research"
    assert rows[0].presentation_authority.grant_domain == "profile"
    assert service.session_approved == [("calculator", "research")]
    assert rows[0].options == ("approve_once", "approve_session", "deny")
