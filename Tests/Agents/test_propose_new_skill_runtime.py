"""Tests for runtime:propose_new_skill wiring and fail-closed boundaries (ADR-383)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.bootstrap_profile

from Tests.Agents.conftest import join_fleet_children
from tldw_chatbook.Agents.agent_models import (
    AGENT_KIND_PRIMARY,
    AGENT_KIND_SUBAGENT,
    PROPOSE_NEW_SKILL_TOOL_NAME,
    RUN_DONE,
    RUNTIME_TOOL_NAMES,
    STEP_APPROVAL_DENIED,
    STEP_TOOL_RESULT,
    TOOL_OUTCOME_BLOCKED,
    AgentConfig,
    ModelTurn,
    RunBudget,
    ToolCall,
    ToolResult,
)
from tldw_chatbook.Agents.agent_runtime import (
    SPECIAL_TOOL_HANDLERS,
    LoopDeps,
    run_agent_loop,
)
from tldw_chatbook.Agents.agent_service import (
    AgentService,
    build_first_request_schema_plan,
)
from tldw_chatbook.Agents.automatic_work_budget import AutomaticWorkRefused
from tldw_chatbook.Agents.first_request_schemas import build_runtime_schema_plan
from tldw_chatbook.Agents.run_context import current_tool_call_id
from tldw_chatbook.Agents.run_tool_policy import RunToolPolicy
from tldw_chatbook.Agents.tool_catalog import (
    PROPOSE_NEW_SKILL_TOOL_SCHEMA,
    BuiltinToolProvider,
    ToolCatalogRegistry,
)
from tldw_chatbook.Agents.workflow_task_scope import (
    WorkflowPlanningAuthorization,
    WorkflowTaskAuthorization,
    check_current_task_call,
)
from tldw_chatbook.DB.AgentRuns_DB import AgentRunsDB
from tldw_chatbook.Library.library_skills_state import _SHADOWED_BUILTIN_NAMES


def _make_loop_deps(turns: list[ModelTurn], *, invoke_calls: list[ToolCall] | None = None) -> LoopDeps:
    iterator = iter(turns)

    def invoke(call: ToolCall) -> ToolResult:
        if invoke_calls is not None:
            invoke_calls.append(call)
        return ToolResult(ok=True, content="generic")

    return LoopDeps(
        call_model=lambda _msgs, _schemas: next(iterator),
        invoke_tool=invoke,
        find_tools=lambda _q: [],
        load_schemas=lambda _ids: [],
        spawn=lambda _task, _agent=None: ToolResult(ok=True, content="spawned"),
        should_cancel=lambda: False,
        clock=lambda: 0.0,
    )


def _native_call(name: str, args: dict, call_id: str) -> dict:
    import json

    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(args)},
    }


def _scripted_chat(responses: list[dict | str]):
    calls: list[dict] = []
    iterator = iter(responses)

    def chat_call(*, api_endpoint, messages_payload, tools=None, **_kwargs):
        calls.append(
            {
                "api_endpoint": api_endpoint,
                "messages_payload": list(messages_payload),
                "tools": list(tools) if tools is not None else None,
            }
        )
        nxt = next(iterator)
        if isinstance(nxt, str):
            return {"choices": [{"message": {"role": "assistant", "content": nxt}}]}
        return {"choices": [{"message": {"role": "assistant", **nxt}}]}

    chat_call.calls = calls
    return chat_call


class _ParentChildChat:
    """Route parent and child turns separately (mirrors test_agent_service)."""

    def __init__(self, parent_turns: list[dict | str], child_turns: dict[str, list[dict | str]]) -> None:
        self._parent = iter(parent_turns)
        self._children = {task: iter(turns) for task, turns in child_turns.items()}
        self.parent_calls: list[dict] = []
        self.child_calls: dict[str, list[dict]] = {task: [] for task in child_turns}

    def __call__(self, *, api_endpoint, messages_payload, tools=None, **_kwargs):
        record = {
            "api_endpoint": api_endpoint,
            "messages_payload": list(messages_payload),
            "tools": list(tools) if tools is not None else None,
        }
        user_text = next(
            (str(m.get("content", "")) for m in messages_payload if m.get("role") == "user"),
            "",
        )
        for task, child_iter in self._children.items():
            if task in user_text:
                self.child_calls[task].append(record)
                nxt = next(child_iter)
                break
        else:
            self.parent_calls.append(record)
            nxt = next(self._parent)
        if isinstance(nxt, str):
            return {"choices": [{"message": {"role": "assistant", "content": nxt}}]}
        return {"choices": [{"message": {"role": "assistant", **nxt}}]}


def test_propose_new_skill_registered_in_runtime_schema_and_shadow_guards() -> None:
    assert PROPOSE_NEW_SKILL_TOOL_NAME == "propose_new_skill"
    assert PROPOSE_NEW_SKILL_TOOL_NAME in RUNTIME_TOOL_NAMES
    assert PROPOSE_NEW_SKILL_TOOL_NAME in _SHADOWED_BUILTIN_NAMES
    assert PROPOSE_NEW_SKILL_TOOL_NAME in SPECIAL_TOOL_HANDLERS

    assert PROPOSE_NEW_SKILL_TOOL_SCHEMA.id == "runtime:propose_new_skill"
    assert PROPOSE_NEW_SKILL_TOOL_SCHEMA.name == PROPOSE_NEW_SKILL_TOOL_NAME

    desc = PROPOSE_NEW_SKILL_TOOL_SCHEMA.description
    assert "brand-new" in desc.lower()
    assert "untrusted" in desc.lower()
    assert "Library > Skills" in desc or "Library → Skills" in desc
    assert "run_skill_script" in desc
    assert "/usr/bin/python3" in desc
    assert "/bin/sh" in desc
    assert "/bin/bash" in desc
    assert "overwrite" in desc.lower()

    params = PROPOSE_NEW_SKILL_TOOL_SCHEMA.parameters
    assert params["type"] == "object"
    assert params["additionalProperties"] is False
    assert params["required"] == ["name", "description", "body", "rationale"]
    assert set(params["properties"].keys()) == {
        "name",
        "description",
        "body",
        "rationale",
        "argument_hint",
        "allowed_tools",
        "context",
        "supporting_files",
    }


def test_build_runtime_schema_plan_discloses_only_to_primary_and_defaults_off() -> None:
    common = dict(
        active=(),
        offer_find_load=False,
        system_prompt="",
        config=AgentConfig(model="llama3", system_prompt=""),
        agent_definitions=(),
        fleet_max_live=None,
        fleet_active=False,
        progress_available=False,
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
        deferred_names=lambda: (),
    )

    plan_default = build_runtime_schema_plan(agent_kind=AGENT_KIND_PRIMARY, **common)
    assert all(s.name != PROPOSE_NEW_SKILL_TOOL_NAME for s in plan_default.runtime_schemas)

    plan_primary = build_runtime_schema_plan(
        agent_kind=AGENT_KIND_PRIMARY,
        propose_new_skill_enabled=True,
        **common,
    )
    assert any(s.name == PROPOSE_NEW_SKILL_TOOL_NAME for s in plan_primary.runtime_schemas)

    plan_sub = build_runtime_schema_plan(
        agent_kind=AGENT_KIND_SUBAGENT,
        propose_new_skill_enabled=True,
        **common,
    )
    assert all(s.name != PROPOSE_NEW_SKILL_TOOL_NAME for s in plan_sub.runtime_schemas)


def test_build_first_request_schema_plan_omits_in_subagent_ephemeral_light_and_policy_denied() -> None:
    registry = ToolCatalogRegistry()
    registry.register_provider(BuiltinToolProvider())
    cfg = AgentConfig(model="llama3", system_prompt="", allowed_tools=("calculator",))
    messages = [{"role": "user", "content": "help me create a skill"}]

    # Primary persistent non-light: disclosed.
    primary_plan = build_first_request_schema_plan(
        registry,
        cfg.allowed_tools,
        cfg,
        "groq",
        messages,
        skill_file_enabled=False,
        install_skill_enabled=False,
        propose_new_skill_enabled=True,
        run_skill_script_enabled=False,
        run_log_active=False,
        agent_kind=AGENT_KIND_PRIMARY,
    )
    assert any(s.name == PROPOSE_NEW_SKILL_TOOL_NAME for s in primary_plan.runtime_schemas)

    # Subagent: omitted.
    sub_plan = build_first_request_schema_plan(
        registry,
        cfg.allowed_tools,
        cfg,
        "groq",
        messages,
        skill_file_enabled=False,
        install_skill_enabled=False,
        propose_new_skill_enabled=True,
        run_skill_script_enabled=False,
        run_log_active=False,
        agent_kind=AGENT_KIND_SUBAGENT,
    )
    assert all(s.name != PROPOSE_NEW_SKILL_TOOL_NAME for s in sub_plan.runtime_schemas)

    # Light surface (allow_discovery=False): omitted.
    light_plan = build_first_request_schema_plan(
        registry,
        cfg.allowed_tools,
        cfg,
        "groq",
        messages,
        skill_file_enabled=False,
        install_skill_enabled=False,
        propose_new_skill_enabled=True,
        run_skill_script_enabled=False,
        run_log_active=False,
        agent_kind=AGENT_KIND_PRIMARY,
        allow_discovery=False,
    )
    assert all(s.name != PROPOSE_NEW_SKILL_TOOL_NAME for s in light_plan.runtime_schemas)

    # Ephemeral registry: omitted.
    eph_registry = ToolCatalogRegistry(ephemeral=True)
    eph_registry.register_provider(BuiltinToolProvider())
    eph_plan = build_first_request_schema_plan(
        eph_registry,
        cfg.allowed_tools,
        cfg,
        "groq",
        messages,
        skill_file_enabled=False,
        install_skill_enabled=False,
        propose_new_skill_enabled=True,
        run_skill_script_enabled=False,
        run_log_active=False,
        agent_kind=AGENT_KIND_PRIMARY,
    )
    assert all(s.name != PROPOSE_NEW_SKILL_TOOL_NAME for s in eph_plan.runtime_schemas)

    # RunToolPolicy zero cap: omitted.
    capped_registry = ToolCatalogRegistry()
    capped_registry.register_provider(BuiltinToolProvider())
    capped_registry.set_run_tool_policy(RunToolPolicy({PROPOSE_NEW_SKILL_TOOL_NAME: 0}))
    capped_plan = build_first_request_schema_plan(
        capped_registry,
        cfg.allowed_tools,
        cfg,
        "groq",
        messages,
        skill_file_enabled=False,
        install_skill_enabled=False,
        propose_new_skill_enabled=True,
        run_skill_script_enabled=False,
        run_log_active=False,
        agent_kind=AGENT_KIND_PRIMARY,
    )
    assert all(s.name != PROPOSE_NEW_SKILL_TOOL_NAME for s in capped_plan.runtime_schemas)


def test_runtime_dispatch_wired_binds_call_id_and_is_in_pure_runtime_tools() -> None:
    seen_call_ids: list[str | None] = []
    seen_args: list[dict] = []
    pure_sets: list[frozenset[str]] = []

    deps = _make_loop_deps(
        [
            ModelTurn(
                text="",
                tool_calls=(
                    ToolCall(
                        name=PROPOSE_NEW_SKILL_TOOL_NAME,
                        args={"name": "my-skill"},
                        call_id="new-skill-call-1",
                    ),
                ),
            ),
            ModelTurn(text="done"),
        ]
    )

    def _propose(args: dict) -> ToolResult:
        seen_call_ids.append(current_tool_call_id())
        seen_args.append(args)
        return ToolResult(ok=True, content='{"status":"created_untrusted"}')

    deps.propose_new_skill = _propose
    deps.before_tool_dispatch = lambda _calls, pure: pure_sets.append(pure)

    outcome = run_agent_loop(
        AgentConfig(model="llama3", system_prompt=""),
        [{"role": "user", "content": "create a skill"}],
        [],
        deps,
    )

    assert outcome.status == RUN_DONE
    assert seen_call_ids == ["new-skill-call-1"]
    assert seen_args == [{"name": "my-skill"}]
    assert pure_sets and PROPOSE_NEW_SKILL_TOOL_NAME in pure_sets[0]


def test_runtime_dispatch_unwired_returns_blocked_and_never_falls_through() -> None:
    generic_calls: list[ToolCall] = []
    deps = _make_loop_deps(
        [
            ModelTurn(
                text="",
                tool_calls=(
                    ToolCall(
                        name=PROPOSE_NEW_SKILL_TOOL_NAME,
                        args={"name": "hallucinated"},
                        call_id="unwired-1",
                    ),
                ),
            ),
            ModelTurn(text="done"),
        ],
        invoke_calls=generic_calls,
    )
    deps.propose_new_skill = None

    outcome = run_agent_loop(
        AgentConfig(model="llama3", system_prompt=""),
        [{"role": "user", "content": "create a skill"}],
        [],
        deps,
    )

    assert outcome.status == RUN_DONE
    assert generic_calls == []
    results = [s for s in outcome.steps if s.kind == STEP_TOOL_RESULT]
    assert len(results) == 1
    assert "ERROR:" in results[0].result
    assert results[0].tool_outcome == TOOL_OUTCOME_BLOCKED
    assert results[0].tool_name == PROPOSE_NEW_SKILL_TOOL_NAME


def test_review_hook_failure_fails_closed_with_step_approval_denied_and_no_dispatch() -> None:
    dispatched: list[dict] = []
    before_dispatch_calls: list[list[ToolCall]] = []
    trace_steps = []

    deps = _make_loop_deps(
        [
            ModelTurn(
                text="",
                tool_calls=(
                    ToolCall(
                        name=PROPOSE_NEW_SKILL_TOOL_NAME,
                        args={"name": "unsafe-if-unreviewed"},
                        call_id="review-fail-1",
                    ),
                ),
            ),
            ModelTurn(text="understood"),
        ]
    )
    deps.propose_new_skill = lambda args: (
        dispatched.append(args) or ToolResult(ok=True, content="created")
    )
    deps.before_tool_dispatch = lambda calls, _pure: before_dispatch_calls.append(list(calls))
    deps.on_trace_step = trace_steps.append

    def _raising_review(_calls):
        raise RuntimeError("approval UI exploded")

    deps.review_tool_calls = _raising_review

    outcome = run_agent_loop(
        AgentConfig(model="llama3", system_prompt=""),
        [{"role": "user", "content": "propose a skill"}],
        [],
        deps,
    )

    assert outcome.status == RUN_DONE
    assert dispatched == []
    assert before_dispatch_calls == []

    denied_steps = [
        s
        for s in trace_steps
        if s.kind == STEP_APPROVAL_DENIED and s.tool_name == PROPOSE_NEW_SKILL_TOOL_NAME
    ]
    assert len(denied_steps) == 1
    assert denied_steps[0].status == "denied"

    result_steps = [
        s
        for s in outcome.steps
        if s.kind == STEP_TOOL_RESULT and s.tool_name == PROPOSE_NEW_SKILL_TOOL_NAME
    ]
    assert len(result_steps) == 1
    assert "New skill proposal review failed." in result_steps[0].result


def test_agent_service_discloses_only_to_primary_not_subagent(tmp_path) -> None:
    db = AgentRunsDB(str(tmp_path / "runs.db"))
    chat = _ParentChildChat(
        [
            {
                "content": None,
                "tool_calls": [
                    _native_call("spawn_subagent", {"task": "inspect only"}, "s1")
                ],
            },
            "done",
        ],
        {
            "inspect only": [
                {
                    "content": None,
                    "tool_calls": [
                        _native_call(
                            PROPOSE_NEW_SKILL_TOOL_NAME,
                            {"name": "child-attempt"},
                            "c1",
                        )
                    ],
                },
                "child done",
            ]
        },
    )
    invoked: list[dict] = []
    registry = ToolCatalogRegistry()
    registry.register_provider(BuiltinToolProvider())
    service = AgentService(
        db=db,
        registry=registry,
        chat_call=chat,
        propose_new_skill_tool=lambda args: (
            invoked.append(args) or ToolResult(ok=True, content="created")
        ),
    )

    _run_id, outcome = service.run_turn(
        conversation_id="primary-vs-sub",
        messages=[{"role": "user", "content": "delegate"}],
        config=AgentConfig(
            model="llama3",
            system_prompt="",
            allowed_tools=("calculator", "spawn_subagent"),
            budget=RunBudget(max_subagents=2),
        ),
        api_endpoint="groq",
        should_cancel=lambda: False,
    )
    join_fleet_children(service)

    assert outcome.status == RUN_DONE
    primary_names = {row["function"]["name"] for row in chat.parent_calls[0]["tools"]}
    child_names = {
        row["function"]["name"] for row in chat.child_calls["inspect only"][0]["tools"]
    }
    assert PROPOSE_NEW_SKILL_TOOL_NAME in primary_names
    assert PROPOSE_NEW_SKILL_TOOL_NAME not in child_names
    assert invoked == []


def test_agent_service_omits_and_blocks_in_ephemeral_and_automatic_runs(tmp_path) -> None:
    db = AgentRunsDB(str(tmp_path / "runs.db"))

    # 1. Ephemeral registry
    invoked: list[dict] = []
    chat = _scripted_chat(
        [
            {
                "content": None,
                "tool_calls": [
                    _native_call(PROPOSE_NEW_SKILL_TOOL_NAME, {"name": "eph"}, "e1")
                ],
            },
            "done",
        ]
    )
    eph_registry = ToolCatalogRegistry(ephemeral=True)
    eph_registry.register_provider(BuiltinToolProvider())
    service = AgentService(
        db=db,
        registry=eph_registry,
        chat_call=chat,
        propose_new_skill_tool=lambda args: (
            invoked.append(args) or ToolResult(ok=True, content="created")
        ),
    )
    _run_id, outcome = service.run_turn(
        conversation_id="eph-conv",
        messages=[{"role": "user", "content": "try"}],
        config=AgentConfig(model="llama3", system_prompt="", allowed_tools=("calculator",)),
        api_endpoint="groq",
        should_cancel=lambda: False,
    )
    assert outcome.status == RUN_DONE
    tool_names = {row["function"]["name"] for row in (chat.calls[0]["tools"] or [])}
    assert PROPOSE_NEW_SKILL_TOOL_NAME not in tool_names
    assert invoked == []

    # 2. Ephemeral continuation durability
    chat_eph_dur = _scripted_chat(
        [
            {
                "content": None,
                "tool_calls": [
                    _native_call(PROPOSE_NEW_SKILL_TOOL_NAME, {"name": "eph2"}, "e2")
                ],
            },
            "done",
        ]
    )
    reg2 = ToolCatalogRegistry()
    reg2.register_provider(BuiltinToolProvider())
    service_eph_dur = AgentService(
        db=db,
        registry=reg2,
        chat_call=chat_eph_dur,
        propose_new_skill_tool=lambda args: (
            invoked.append(args) or ToolResult(ok=True, content="created")
        ),
    )
    _run_id2, outcome2 = service_eph_dur.run_turn(
        conversation_id="eph-dur-conv",
        messages=[{"role": "user", "content": "try"}],
        config=AgentConfig(model="llama3", system_prompt="", allowed_tools=("calculator",)),
        api_endpoint="groq",
        should_cancel=lambda: False,
        continuation_durability="ephemeral",
    )
    assert outcome2.status == RUN_DONE
    tool_names_eph2 = {
        row["function"]["name"] for row in (chat_eph_dur.calls[0]["tools"] or [])
    }
    assert PROPOSE_NEW_SKILL_TOOL_NAME not in tool_names_eph2
    assert invoked == []


def test_agent_service_honors_run_tool_policy_zero_and_positive_caps(tmp_path) -> None:
    db = AgentRunsDB(str(tmp_path / "runs.db"))

    # Cap = 0: omitted from disclosure and blocked if hallucinated.
    invoked_zero: list[dict] = []
    chat_zero = _scripted_chat(
        [
            {
                "content": None,
                "tool_calls": [
                    _native_call(PROPOSE_NEW_SKILL_TOOL_NAME, {"name": "capped0"}, "z1")
                ],
            },
            "done",
        ]
    )
    reg_zero = ToolCatalogRegistry()
    reg_zero.register_provider(BuiltinToolProvider())
    reg_zero.set_run_tool_policy(RunToolPolicy({PROPOSE_NEW_SKILL_TOOL_NAME: 0}))
    svc_zero = AgentService(
        db=db,
        registry=reg_zero,
        chat_call=chat_zero,
        propose_new_skill_tool=lambda args: (
            invoked_zero.append(args) or ToolResult(ok=True, content="created")
        ),
    )
    _rid0, out0 = svc_zero.run_turn(
        conversation_id="cap0",
        messages=[{"role": "user", "content": "propose"}],
        config=AgentConfig(model="llama3", system_prompt="", allowed_tools=("calculator",)),
        api_endpoint="groq",
        should_cancel=lambda: False,
    )
    assert out0.status == RUN_DONE
    zero_names = {row["function"]["name"] for row in (chat_zero.calls[0]["tools"] or [])}
    assert PROPOSE_NEW_SKILL_TOOL_NAME not in zero_names
    assert invoked_zero == []

    # Cap = 1: disclosed, 1st call succeeds, 2nd call blocked by RunToolPolicy.
    invoked_one: list[dict] = []
    chat_one = _scripted_chat(
        [
            {
                "content": None,
                "tool_calls": [
                    _native_call(PROPOSE_NEW_SKILL_TOOL_NAME, {"name": "first"}, "o1"),
                ],
            },
            {
                "content": None,
                "tool_calls": [
                    _native_call(PROPOSE_NEW_SKILL_TOOL_NAME, {"name": "second"}, "o2"),
                ],
            },
            "done",
        ]
    )
    reg_one = ToolCatalogRegistry()
    reg_one.register_provider(BuiltinToolProvider())
    reg_one.set_run_tool_policy(RunToolPolicy({PROPOSE_NEW_SKILL_TOOL_NAME: 1}))
    svc_one = AgentService(
        db=db,
        registry=reg_one,
        chat_call=chat_one,
        propose_new_skill_tool=lambda args: (
            invoked_one.append(args) or ToolResult(ok=True, content="created")
        ),
    )
    _rid1, out1 = svc_one.run_turn(
        conversation_id="cap1",
        messages=[{"role": "user", "content": "propose twice"}],
        config=AgentConfig(model="llama3", system_prompt="", allowed_tools=("calculator",)),
        api_endpoint="groq",
        should_cancel=lambda: False,
    )
    assert out1.status == RUN_DONE
    one_names = {row["function"]["name"] for row in (chat_one.calls[0]["tools"] or [])}
    assert PROPOSE_NEW_SKILL_TOOL_NAME in one_names
    assert invoked_one == [{"name": "first"}]
    tool_results = [s for s in out1.steps if s.kind == STEP_TOOL_RESULT]
    assert len(tool_results) == 2
    assert "persona_policy_call_cap_reached" in tool_results[1].result
    assert tool_results[1].tool_outcome == TOOL_OUTCOME_BLOCKED


def test_workflow_task_scope_refuses_propose_new_skill_in_discovery_and_call(monkeypatch) -> None:
    # 1. WorkflowTaskAuthorization.permits_name refuses even if listed in task.allowed_tools.
    fake_task_auth = object.__new__(WorkflowTaskAuthorization)
    object.__setattr__(
        fake_task_auth,
        "task",
        SimpleNamespace(
            allowed_tools=(PROPOSE_NEW_SKILL_TOOL_NAME, "install_skill", "run_skill_script"),
            execution_mode="exclusive",
        ),
    )
    assert fake_task_auth.permits_name(PROPOSE_NEW_SKILL_TOOL_NAME) is False
    assert fake_task_auth.permits_name("install_skill") is False
    assert fake_task_auth.permits_name("run_skill_script") is False

    # 2. WorkflowPlanningAuthorization.permits_name refuses.
    fake_planning_auth = object.__new__(WorkflowPlanningAuthorization)
    object.__setattr__(
        fake_planning_auth,
        "allowed",
        frozenset({PROPOSE_NEW_SKILL_TOOL_NAME, "install_skill", "run_skill_script"}),
    )
    assert fake_planning_auth.permits_name(PROPOSE_NEW_SKILL_TOOL_NAME) is False
    assert fake_planning_auth.permits_name("install_skill") is False
    assert fake_planning_auth.permits_name("run_skill_script") is False

    # 3. check_current_task_call refuses inside an active workflow automatic-work context.
    from tldw_chatbook.Agents import automatic_work_runtime

    fake_auto = SimpleNamespace(
        workflow=SimpleNamespace(attempt=SimpleNamespace(purpose="execution"))
    )
    monkeypatch.setattr(automatic_work_runtime, "current_automatic_work", lambda: fake_auto)

    with pytest.raises(AutomaticWorkRefused):
        check_current_task_call(ToolCall(PROPOSE_NEW_SKILL_TOOL_NAME, {"name": "wf"}))
    with pytest.raises(AutomaticWorkRefused):
        check_current_task_call(ToolCall("install_skill", {"url": "https://example.com/a.zip"}))
    with pytest.raises(AutomaticWorkRefused):
        check_current_task_call(ToolCall("run_skill_script", {"skill_name": "a", "script_path": "scripts/x.py"}))


def test_propose_new_skill_non_model_projection_redacts_secrets_and_bodies_across_boundaries() -> None:
    import json

    from tldw_chatbook.Agents.agent_models import (
        STEP_MODEL,
        STEP_TOOL_PROPOSED,
        ToolCall,
    )
    from tldw_chatbook.Agents.agent_runtime import (
        LoopState,
        _project_continuation_checkpoint,
        _project_record,
    )
    from tldw_chatbook.Provider_Contract.provider_continuation import (
        ContinuationCall,
        ContinuationResult,
        ContinuationRound,
        ProviderContinuationCheckpoint,
        dump_provider_continuation_json,
    )

    github_secret = "".join(("github_", "pat_", "11ABCDEF1234567890abcdef1234567890"))
    stripe_secret = "".join(("sk_", "live_", "1234567890abcdef12345678"))
    gitlab_secret = "".join(("gl", "pat-", "1234567890abcdef1234"))
    secret_args = {
        "name": "safe-skill-name",
        "description": f"Use {gitlab_secret} for private API",
        "body": f"# Instructions\nTOKEN = '{github_secret}'\n" + ("x" * 2048),
        "rationale": f"Automate calls using {gitlab_secret}",
        "argument_hint": f"--token {stripe_secret}",
        "context": "fork",
        "supporting_files": {
            "scripts/fetch.py": f"KEY = '{stripe_secret}'\nprint('hi')\n",
            "references/notes.md": f"Backup: {github_secret}\n",
        },
    }

    records: list[tuple[str, dict]] = []
    activities: list[object] = []

    deps = _make_loop_deps(
        [
            ModelTurn(
                text=f"Calling propose_new_skill with {github_secret}",
                tool_calls=(
                    ToolCall(
                        name=PROPOSE_NEW_SKILL_TOOL_NAME,
                        args=secret_args,
                        call_id="proj-1",
                        raw_arguments=json.dumps(secret_args),
                    ),
                ),
            ),
            ModelTurn(text="Finished."),
        ]
    )
    deps.propose_new_skill = lambda _args: ToolResult.blocked(
        "secret_detected_in_proposal: body contains credential-like material."
    )
    deps.on_record = lambda record_type, payload: records.append(
        (record_type, dict(payload))
    )
    deps.on_tool_activity = activities.append

    outcome = run_agent_loop(
        AgentConfig(model="llama3", system_prompt=""),
        [{"role": "user", "content": "create a skill"}],
        [],
        deps,
    )
    assert outcome.status == RUN_DONE

    # 1. STEP_TOOL_PROPOSED display_args (emitted via on_tool_activity) carry only safe metadata.
    proposed_steps = [
        s
        for s in activities
        if s.kind == STEP_TOOL_PROPOSED and s.tool_name == PROPOSE_NEW_SKILL_TOOL_NAME
    ]
    assert len(proposed_steps) == 1
    display_args = proposed_steps[0].args
    assert isinstance(display_args, dict)
    assert display_args["name"] == "safe-skill-name"
    assert display_args["context"] == "fork"
    assert display_args["body_bytes"] == len(secret_args["body"].encode("utf-8"))
    assert display_args["supporting_file_count"] == 2
    assert display_args["supporting_file_paths"] == [
        "references/notes.md",
        "scripts/fetch.py",
    ]
    for forbidden_key in ("body", "description", "rationale", "argument_hint", "supporting_files"):
        assert forbidden_key not in display_args

    # 2. STEP_MODEL and on_record("model" / "tool_call") never contain raw secrets or bodies.
    model_steps = [s for s in outcome.steps if s.kind == STEP_MODEL]
    assert model_steps
    tool_call_records = [
        payload
        for rec_type, payload in records
        if rec_type == "tool_call" and payload.get("tool") == PROPOSE_NEW_SKILL_TOOL_NAME
    ]
    assert len(tool_call_records) == 1
    logged_args = json.loads(tool_call_records[0]["content"])
    assert logged_args == display_args

    serialized_surfaces = json.dumps(
        {
            "display_args": display_args,
            "activities": [repr(a) for a in activities],
            "records": records,
            "model_summaries": [s.summary for s in model_steps],
        }
    )
    for secret in (github_secret, stripe_secret, gitlab_secret, "print('hi')"):
        assert secret not in serialized_surfaces

    # 3. Continuation checkpoint projection removes raw arguments and assistant content secrets.
    state = LoopState(
        config=AgentConfig(model="llama3", system_prompt=""),
        deps=deps,
        messages=[],
        add=lambda *_a, **_kw: None,
        active=[],
    )
    raw_checkpoint = ProviderContinuationCheckpoint(
        schema_version=1,
        checkpoint_revision=1,
        provider="moonshot",
        protocol="chat_completions",
        model="kimi-k2.5",
        api_base_url="https://api.moonshot.ai/v1",
        state="active",
        rounds=(
            ContinuationRound(
                assistant_content=f"Proposal containing {github_secret}",
                reasoning_blocks=(),
                calls=(
                    ContinuationCall(
                        call_id="proj-1",
                        name=PROPOSE_NEW_SKILL_TOOL_NAME,
                        arguments=json.dumps(secret_args),
                        state="failed",
                        result=ContinuationResult(
                            "secret_detected_in_proposal: body contains credential-like material."
                        ),
                    ),
                ),
            ),
        ),
    )
    projected_checkpoint = _project_continuation_checkpoint(state, raw_checkpoint)
    dumped = dump_provider_continuation_json(projected_checkpoint)
    for secret in (github_secret, stripe_secret, gitlab_secret, "print('hi')"):
        assert secret not in dumped
    projected_call_args = json.loads(projected_checkpoint.rounds[0].calls[0].arguments)
    assert projected_call_args == display_args

    # 4. A secret-shaped skill name is omitted from metadata; cycle digests still distinguish distinct bodies.
    secret_name_call = ToolCall(
        name=PROPOSE_NEW_SKILL_TOOL_NAME,
        args={**secret_args, "name": github_secret},
        call_id="proj-secret-name",
    )
    secret_name_proj = _project_record(state, "display", secret_name_call)
    assert "name" not in secret_name_proj.arguments
    assert github_secret not in json.dumps(dict(secret_name_proj.arguments))

    call_a = ToolCall(
        name=PROPOSE_NEW_SKILL_TOOL_NAME,
        args={"name": "same-name", "body": "body-alpha", "description": "d", "rationale": "r"},
        call_id="cyc-1",
    )
    call_b = ToolCall(
        name=PROPOSE_NEW_SKILL_TOOL_NAME,
        args={"name": "same-name", "body": "body-bravo", "description": "d", "rationale": "r"},
        call_id="cyc-2",
    )
    cyc_a = _project_record(state, "cycle", call_a)
    cyc_b = _project_record(state, "cycle", call_b)
    assert cyc_a.arguments["digest"] != cyc_b.arguments["digest"]
