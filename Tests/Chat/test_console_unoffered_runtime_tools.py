"""TASK-34100.5.3.3: a runtime tool the turn did not offer is refused before it runs.

With Full agent tools off, a plain Console send offers only the light set
(ask_user, calculator, get_current_datetime). Small models still call the
runtime's own tools for a plain "hi": live, a 0.5B model called find_tools
5 times and load_tools 6 times (TASK-34100.5.3.2). Since 704454a45e
(TASK-44532), a reviewed Console run sends every call outside the turn's
offered runtime schemas to the availability check, which answers
"Tool not permitted: <name>" before approval and before the runtime's own
handler, so the call records no ``tool_call`` step and returns no catalog.

Every Console send has a review hook (``console_agent_reply`` builds one with
``build_tool_review_hook``, which always returns a callable), so these tests
drive the production bridge's ``run_reply`` with one. Without a hook the test
would measure the harness, not the product: an unhooked run still dispatches.

The turns that DO offer these tools keep them, so the refusal never blocks
real agent work:

* Full agent tools on with a discovery plan (the tools do not all fit
  directly): find_tools answers from the catalog and load_tools loads;
* a ``$skill`` turn on a light profile, which keeps the agent surface;
* a goal iteration, whose reviewed launch selected its own tools;
* search_run_log on a Full-agent-tools send with the run log active.

Each case names its tools explicitly rather than parametrizing over
``RUNTIME_TOOL_NAMES``, so a new runtime tool is a deliberate addition here.
"""

from __future__ import annotations

import pytest

from Tests.Chat.test_console_agent_bridge import (
    _FakeBuiltinGateForRegistry,
    _FakeMCPProvider,
    _fence,
    _test_resolution,
)
from Tests.Chat.test_console_light_tool_surface import (  # noqa: F401 -- autouse fixture
    _fresh_tool_gates,
    _production_bridge,
    _send,
)
from Tests.Chat.test_goal_conversation_provisioning import stores as _stores_fixture
from tldw_chatbook.config import save_setting_to_cli_config

pytestmark = pytest.mark.bootstrap_profile

stores = _stores_fixture


def _review_nothing(calls, *_rest):
    """The shape of the Console's review hook, approving nothing extra."""
    return {}


def _tool_trace(outcome, tool):
    return [
        (step.kind, step.tool_outcome, step.result)
        for step in outcome.steps
        if step.tool_name == tool and step.kind in {"tool_call", "tool_result"}
    ]


def _fed_back(gateway, call):
    """Everything the model was sent on request ``call``, as one string."""
    return "\n".join(str(message.get("content")) for message in gateway.messages_seen[call])


@pytest.mark.parametrize(
    ("tool", "args"),
    [
        ("find_tools", {"query": "web"}),
        ("load_tools", {"ids": ["local:web_search"]}),
        ("search_run_log", {"contains": "hi"}),
        ("run_log_stats", {}),
        ("run_log_slice", {"from_record": 1}),
    ],
    ids=["find-tools", "load-tools", "search-run-log", "run-log-stats", "run-log-slice"],
)
def test_the_light_surface_refuses_a_runtime_tool_it_did_not_offer(
    tmp_path, tool, args
):
    bridge, gateway, session, assistant_id = _production_bridge(
        tmp_path, [[_fence(tool, args)], ["hi"]]
    )

    outcome = _send(
        bridge,
        session,
        assistant_id,
        _test_resolution(),
        review_tool_calls=_review_nothing,
    )

    system = _fed_back(gateway, 0)
    assert tool not in system, system[:400]  # the turn never offered it
    assert _tool_trace(outcome, tool) == [
        ("tool_result", "blocked", f"ERROR: Tool not permitted: {tool}")
    ]
    # Nothing ran: the model's next request carries the refusal as the call's
    # whole result -- no catalog line, no loaded schema, no log record.
    marker = f"Tool result for {tool}:"
    follow_up = _fed_back(gateway, 1)
    assert marker in follow_up, follow_up[-600:]
    result = follow_up.split(marker, 1)[1].strip()
    assert result == f"ERROR: Tool not permitted: {tool}", result
    assert outcome.status == "done"


def test_a_light_tool_still_runs_beside_the_refusal(tmp_path):
    """Control: the hook refuses only what the turn did not offer."""
    bridge, gateway, session, assistant_id = _production_bridge(
        tmp_path, [[_fence("calculator", {"expression": "6*7"})], ["42"]]
    )

    outcome = _send(
        bridge,
        session,
        assistant_id,
        _test_resolution(),
        review_tool_calls=_review_nothing,
        builtin_gate=_FakeBuiltinGateForRegistry(refuse=False),
    )

    trace = _tool_trace(outcome, "calculator")
    assert [kind for kind, _outcome, _result in trace] == ["tool_call", "tool_result"]
    assert trace[1][1] == "success" and "42" in trace[1][2], trace


class _WideMCPProvider(_FakeMCPProvider):
    """A server the user added, with more tools than fit a request directly.

    ``test-model`` plans on a 32,000-token window, so direct disclosure gets
    3,200 tokens; these 120 schemas do not fit and the send plans discovery,
    which offers find_tools and load_tools (TASK-45541: a plan whose tools all
    fit directly does not offer them)."""

    def __init__(self, count=120):
        super().__init__(
            (f"mcp__wide__tool_{index:03d}", "Look up one record. " * 12)
            for index in range(count)
        )

    def load_schema(self, tool_id):
        from tldw_chatbook.Agents.agent_models import ToolSchema

        return ToolSchema(
            id=tool_id,
            name=tool_id,
            description="Look up one record in the wide server. " * 20,
            parameters={
                "type": "object",
                "properties": {
                    f"field_{n}": {"type": "string", "description": "A field. " * 10}
                    for n in range(8)
                },
            },
        )

    def server_key_for(self, name):
        return "local:wide"


def _discovery_send(tmp_path, **over):
    bridge, gateway, session, assistant_id = _production_bridge(
        tmp_path,
        [
            [_fence("find_tools", {"query": "record"})],
            [_fence("load_tools", {"ids": ["mcp__wide__tool_001"]})],
            ["done"],
        ],
    )
    outcome = _send(
        bridge,
        session,
        assistant_id,
        _test_resolution(),
        mcp_provider=_WideMCPProvider(),
        review_tool_calls=_review_nothing,
        **over,
    )
    return gateway, outcome


def _assert_discovery_dispatched(gateway, outcome):
    assert "find_tools" in _fed_back(gateway, 0)  # offered on this turn
    found = _tool_trace(outcome, "find_tools")
    assert [(kind, result_outcome) for kind, result_outcome, _ in found] == [
        ("tool_call", None),
        ("tool_result", "success"),
    ], found
    assert "mcp__wide__tool_000" in found[1][2], found[1][2][:300]  # the catalog
    loaded = _tool_trace(outcome, "load_tools")
    assert loaded == [
        ("tool_call", None, ""),
        ("tool_result", "success", "loaded: mcp__wide__tool_001"),
    ], loaded
    # The loaded tool is disclosed on the next request.
    assert "mcp__wide__tool_001" in _fed_back(gateway, 2)
    assert outcome.status == "done"


def test_full_agent_tools_in_discovery_mode_dispatches_find_and_load(tmp_path):
    """AC#2: with Full agent tools on and more tools than fit, the turn offers
    find_tools/load_tools, and both run exactly as before 704454a45e."""
    assert save_setting_to_cli_config("tools", "full_agent_tools_enabled", True)

    gateway, outcome = _discovery_send(tmp_path)

    _assert_discovery_dispatched(gateway, outcome)


def test_full_agent_tools_with_a_direct_plan_refuses_unoffered_find_tools(tmp_path):
    """Current behaviour, pending owner question 1 (g11 brief, option A).

    With Full agent tools on and every tool fitting directly, the plan does
    not offer find_tools/load_tools (TASK-45541), so since 704454a45e a call
    to them is refused exactly as on the light surface; before it, the call
    dispatched. TASK-45541 kept the refusal on purpose. If the owner picks
    option B (the full surface dispatches unoffered find/load again), this
    pin is meant to flip with that change, not silently.
    """
    assert save_setting_to_cli_config("tools", "full_agent_tools_enabled", True)
    bridge, gateway, session, assistant_id = _production_bridge(
        tmp_path, [[_fence("find_tools", {"query": "web"})], ["hi"]]
    )

    outcome = _send(
        bridge,
        session,
        assistant_id,
        _test_resolution(),
        review_tool_calls=_review_nothing,
    )

    assert "find_tools" not in _fed_back(gateway, 0)  # direct plan: not offered
    assert _tool_trace(outcome, "find_tools") == [
        ("tool_result", "blocked", "ERROR: Tool not permitted: find_tools")
    ]
    assert outcome.status == "done"


def test_a_skill_turn_on_a_light_profile_keeps_find_and_load(tmp_path):
    """AC#2: a ``$skill`` turn keeps the agent surface on a light profile
    (``light_surface_for`` answers False for bound skills), so its discovery
    plan offers find/load and they run."""
    gateway, outcome = _discovery_send(tmp_path, turn_skill_bindings=("summarize",))

    _assert_discovery_dispatched(gateway, outcome)


def test_search_run_log_runs_on_a_full_agent_tools_send(tmp_path):
    """AC#2: with Full agent tools on the run log is active, its tools are
    offered, and search_run_log reads the run's own log."""
    assert save_setting_to_cli_config("tools", "full_agent_tools_enabled", True)
    bridge, gateway, session, assistant_id = _production_bridge(
        tmp_path, [[_fence("search_run_log", {"contains": "hi"})], ["done"]]
    )

    outcome = _send(
        bridge,
        session,
        assistant_id,
        _test_resolution(),
        review_tool_calls=_review_nothing,
    )

    assert "search_run_log" in _fed_back(gateway, 0)
    trace = _tool_trace(outcome, "search_run_log")
    assert [(kind, result_outcome) for kind, result_outcome, _ in trace] == [
        ("tool_call", None),
        ("tool_result", "success"),
    ], trace
    assert "Tool not permitted" not in trace[1][2]


#: Enough catalog tools that a goal on gpt-4's 8,192-token window cannot
#: disclose them directly (819 tokens), so its plan offers find/load.
_GOAL_GATES = (
    "read_file_enabled",
    "list_directory_enabled",
    "glob_files_enabled",
    "grep_files_enabled",
    "write_file_enabled",
    "create_note_enabled",
    "update_note_enabled",
    "expand_document_enabled",
)
_GOAL_CATALOG = (
    "builtin:get_current_datetime",
    "builtin:read_file",
    "builtin:list_directory",
    "builtin:glob_files",
    "builtin:grep_files",
    "builtin:write_file",
    "builtin:create_note",
    "builtin:update_note",
    "builtin:expand_document",
    "builtin:calculator",
)


def _native_call(index, name, args):
    import json

    return {
        "choices": [
            {
                "message": {
                    "content": None,
                    "tool_calls": [
                        {
                            "id": f"goal-{index}",
                            "type": "function",
                            "function": {"name": name, "arguments": json.dumps(args)},
                        }
                    ],
                }
            }
        ],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1},
    }


@pytest.mark.asyncio
async def test_a_goal_iteration_whose_plan_offers_find_and_load_runs_them(
    stores, monkeypatch
):
    """AC#2: a goal iteration is not plain chat; its reviewed scope selects
    find/load, and when its plan offers them they run through the Console's
    own goal path (which carries the review hook)."""
    from Tests.Chat.test_automatic_provider_budget import resolution
    from Tests.Chat.test_console_goal_dispatch import build_goal_rig
    from tldw_chatbook.Agents.goal_models import GoalToolScope

    for key in _GOAL_GATES:
        assert save_setting_to_cli_config("tools", key, True)
    runs, persistence, registry, req = stores
    req = req.model_copy(
        update={
            "tool_scope": GoalToolScope(
                catalog_tools=_GOAL_CATALOG, runtime_tools=("find_tools", "load_tools")
            )
        }
    )
    script = [
        ("find_tools", {"query": "calculator"}),
        ("load_tools", {"ids": ["builtin:calculator"]}),
    ]

    def provider(**_kwargs):
        if script:
            return _native_call(len(script), *script.pop(0))
        return {
            "choices": [{"message": {"content": "done"}}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1},
        }

    goal, _store, _session, _controller, coordinator, gateway, requests = build_goal_rig(
        (runs, persistence, registry, req),
        monkeypatch,
        provider,
        resolved=resolution(model="gpt-4", max_tokens=1000),
    )
    try:
        result = await coordinator.dispatch_once(goal.id)
    finally:
        await gateway.aclose()

    def offered(request):
        return {tool["function"]["name"] for tool in request.get("tools", ())}

    assert {"find_tools", "load_tools"} <= offered(requests[0])
    assert "calculator" not in offered(requests[0])
    steps = [
        (step.kind, step.tool_name, step.tool_outcome)
        for step in result.outcome.steps
        if step.kind in {"tool_call", "tool_result"}
    ]
    assert steps == [
        ("tool_call", "find_tools", None),
        ("tool_result", "find_tools", "success"),
        ("tool_call", "load_tools", None),
        ("tool_result", "load_tools", "success"),
    ], steps
    found = next(
        step.result
        for step in result.outcome.steps
        if step.kind == "tool_result" and step.tool_name == "find_tools"
    )
    assert "builtin:calculator" in found, found
    assert "calculator" in offered(requests[2])
