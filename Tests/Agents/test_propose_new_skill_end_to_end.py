"""End-to-end tests for Console `propose_new_skill` bridge wiring & Library handoff."""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

pytestmark = pytest.mark.bootstrap_profile

from tldw_chatbook.Agents.agent_models import (
    PROPOSE_NEW_SKILL_TOOL_NAME,
    RUN_DONE,
    RUN_STUCK,
    STEP_TOOL_RESULT,
    RunBudget,
    WorkOrigin,
)
from tldw_chatbook.Agents.skill_proposal_gate import NewSkillProposalGate
from tldw_chatbook.Chat.console_agent_bridge import ConsoleAgentBridge
from tldw_chatbook.Chat.console_chat_controller import (
    ConsoleChatController,
    build_new_skill_proposal_review_hook,
)
from tldw_chatbook.Chat.console_chat_models import (
    ConsoleMessageRole,
    ConsoleProviderSelection,
)
from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore
from tldw_chatbook.Chat.console_dispatch_checkpoint import (
    ConsoleEgressClass,
    ConsoleLibraryItemScopeSnapshot,
    ConsoleProviderIntent,
    ConsoleResolvedDestination,
    ConsoleTurnLibraryAuthority,
)
from tldw_chatbook.Chat.console_library_policy import (
    AUTOMATIC_LIBRARY_SOURCE_TYPES,
    ConsoleAssistantLibraryAccess,
    ConsoleAutoRetrieve,
    ConsoleLibraryPolicySnapshot,
)
from tldw_chatbook.Chat.console_provider_gateway import ProviderToolCalls
from tldw_chatbook.Chat.console_turn_context import (
    ConsoleTurnConfigurationSnapshot,
    ConsoleTurnExecutionContext,
)
from tldw_chatbook.Constants import TAB_LIBRARY
from tldw_chatbook.DB.AgentRuns_DB import AgentRunsDB
from tldw_chatbook.Skills_Interop.local_skills_service import LocalSkillsService
from tldw_chatbook.Skills_Interop.skill_trust_service import SkillTrustService
from tldw_chatbook.Skills_Interop.skill_trust_store import (
    FileSkillTrustGenerationMarkerStore,
    SkillTrustStore,
)
from tldw_chatbook.Skills_Interop.skills_scope_service import SkillsScopeService
from tldw_chatbook.UI.Navigation.main_navigation import NavigateToScreen
from tldw_chatbook.UI.Screens.chat_screen import ChatScreen
from tldw_chatbook.runtime_policy.engine import PolicyEngine
from tldw_chatbook.runtime_policy.enforcement import ServicePolicyEnforcer
from tldw_chatbook.runtime_policy.registry import CAPABILITY_REGISTRY
from tldw_chatbook.runtime_policy.types import RuntimeSourceState


def _native_resolution() -> SimpleNamespace:
    return SimpleNamespace(
        provider="openai",
        selected_provider="openai",
        execution_key="openai",
        model="gpt-4o",
        base_url=None,
        max_tokens=None,
        context_window=None,
        reasoning_replay=None,
        continuation_protocol=None,
        api_mode=None,
        endpoint_provenance=None,
    )


class _ScriptedGateway:
    """Minimal provider gateway replaying native tool call / text turns."""

    def __init__(self, scripts: list[list[Any]]) -> None:
        self._scripts = list(scripts)
        self.calls = 0
        self.tools_seen: list[list[dict[str, Any]] | None] = []
        self.messages_seen: list[list[dict[str, Any]]] = []

    async def stream_chat(self, resolution, messages, tools=None, **_kwargs):
        self.tools_seen.append(tools)
        self.messages_seen.append([dict(m) for m in messages])
        chunks = self._scripts[self.calls]
        self.calls += 1
        for chunk in chunks:
            yield chunk


def _native_call(
    name: str, args: dict[str, Any], call_id: str
) -> ProviderToolCalls:
    return ProviderToolCalls(
        (
            {
                "id": call_id,
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": json.dumps(args),
                },
            },
        )
    )


def _advertised_tool_names(tools: list[dict[str, Any]] | None) -> set[str]:
    names: set[str] = set()
    for item in tools or ():
        fn = item.get("function") if isinstance(item, dict) else None
        if isinstance(fn, dict) and fn.get("name"):
            names.add(str(fn["name"]))
        elif isinstance(item, dict) and item.get("name"):
            names.add(str(item["name"]))
    return names


def _build_local_skills_stack(
    root: Path,
    *,
    create_policy_enabled: bool = True,
    plugin_service: Any | None = None,
) -> tuple[SkillTrustService, LocalSkillsService, SkillsScopeService]:
    marker_path = root / "trust_marker.json"
    trust_service = SkillTrustService(
        skills_dir=root / "skills",
        trust_store=SkillTrustStore(
            store_dir=root / "trust",
            marker_store=FileSkillTrustGenerationMarkerStore(
                marker_path, store_dir=marker_path.parent
            ),
        ),
    )
    trust_service.unlock_with_passphrase("test-passphrase", salt=b"9" * 32)
    trust_service.bootstrap_trust()

    registry = CAPABILITY_REGISTRY
    if not create_policy_enabled:
        registry = dict(CAPABILITY_REGISTRY)
        registry["skills.create.local"] = dataclasses.replace(
            registry["skills.create.local"], enabled=False
        )
    policy_enforcer = ServicePolicyEnforcer(
        state_provider=lambda: RuntimeSourceState(active_source="local"),
        engine=PolicyEngine(registry),
    )
    local_service = LocalSkillsService(
        store_dir=root,
        trust_service=trust_service,
        policy_enforcer=policy_enforcer,
        plugin_service=plugin_service,
    )
    scope_service = SkillsScopeService(
        local_service=local_service,
        server_service=None,
        policy_enforcer=policy_enforcer,
    )
    return trust_service, local_service, scope_service


def _proposal_args(
    name: str = "my-new-tool",
    *,
    with_script: bool = True,
) -> dict[str, Any]:
    args: dict[str, Any] = {
        "name": name,
        "description": "Helper skill proposed from Console.",
        "body": "# My New Tool\n\nFollow these steps carefully.\n",
        "rationale": "Automates a repeated workflow.",
    }
    if with_script:
        args["supporting_files"] = {
            "scripts/tool.py": "print('SHOULD_NOT_RUN_SAME_TURN')\n"
        }
    return args


def _run_bridge_turn(
    tmp_path: Path,
    *,
    skills_service: Any,
    scripts: list[list[Any]],
    decide: Any,
    light_tool_surface: Any = None,
    workspace_ephemeral: bool = False,
    work_origin: WorkOrigin = WorkOrigin.MANUAL,
    skills_context: dict[str, Any] | None = None,
    run_budget: RunBudget | None = None,
    with_script_confirm: bool = False,
    persona_policy_rules: tuple[dict[str, Any], ...] | None = None,
    session_disabled_tools: frozenset[str] = frozenset(),
) -> tuple[
    Any,
    _ScriptedGateway,
    NewSkillProposalGate,
    list[Any],
    list[str],
]:
    db = AgentRunsDB(tmp_path / "runs.db", client_id="t")
    store = ConsoleChatStore()
    session = store.ensure_session()
    if workspace_ephemeral:
        session.ephemeral = True
    if session_disabled_tools:
        from tldw_chatbook.Chat.console_tool_overrides import (
            ConsoleSessionToolOverrides,
            ToolOverrideReadStatus,
        )

        store.set_tool_overrides(
            session.id,
            ConsoleSessionToolOverrides(
                disabled_tools=session_disabled_tools,
                revision=1,
                read_status=ToolOverrideReadStatus.VALID,
            ),
        )
    store.append_message(session.id, role=ConsoleMessageRole.USER, content="Make a skill.")
    assistant = store.append_message(
        session.id, role=ConsoleMessageRole.ASSISTANT, content=""
    )
    gateway = _ScriptedGateway(scripts)
    bridge = ConsoleAgentBridge(
        agent_runs_db=db,
        store=store,
        provider_gateway=gateway,
        skills_service=skills_service,
        light_tool_surface=light_tool_surface,
    )
    gate = NewSkillProposalGate()
    approval_batches: list[Any] = []
    created_handoffs: list[str] = []

    def request_approvals(pending):
        approval_batches.append(list(pending))
        return decide(pending)

    review_hook = build_new_skill_proposal_review_hook(gate, request_approvals)
    scratch_root = tmp_path / "scratch"
    scratch_root.mkdir(exist_ok=True)
    try:
        _run_id, outcome = bridge.run_reply(
            conversation_id="conv-propose-e2e",
            session_id=session.id,
            resolution=_native_resolution(),
            assistant_message_id=assistant.id,
            model="gpt-4o",
            session_system_prompt="",
            agent_messages=[{"role": "user", "content": "Make a skill."}],
            should_cancel=lambda: False,
            work_origin=work_origin,
            review_tool_calls=review_hook,
            new_skill_proposal_gate=gate,
            on_new_skill_created=created_handoffs.append,
            workspace_ephemeral=workspace_ephemeral,
            skills_context=skills_context,
            run_budget=run_budget,
            request_skill_script_confirm=(
                (lambda _payload: {"allow": True, "remember": False})
                if with_script_confirm
                else None
            ),
            scratch_root=scratch_root,
            scratch_lease=lambda: contextlib.nullcontext(scratch_root),
            persona_policy_rules=persona_policy_rules,
            session_disabled_tools=session_disabled_tools,
        )
    finally:
        db.close()
    return outcome, gateway, gate, approval_batches, created_handoffs


@pytest.mark.unit
def test_approve_once_creates_untrusted_skill_blocks_same_turn_script_and_emits_handoff(
    tmp_path: Path,
) -> None:
    store_root = tmp_path / "skills_store"
    trust_service, local_service, scope_service = _build_local_skills_stack(store_root)
    proposal = _proposal_args("my-new-tool", with_script=True)
    scripts = [
        [_native_call(PROPOSE_NEW_SKILL_TOOL_NAME, proposal, "call-propose-1")],
        [
            _native_call(
                "run_skill_script",
                {
                    "skill": "my-new-tool",
                    "script": "scripts/tool.py",
                    "args": [],
                },
                "call-run-script-1",
            )
        ],
        ["Created my-new-tool; please review and approve it in Library > Skills."],
    ]

    outcome, gateway, gate, approval_batches, created_handoffs = _run_bridge_turn(
        tmp_path,
        skills_service=scope_service,
        scripts=scripts,
        decide=lambda pending: {row.call_id: "approve_once" for row in pending},
        with_script_confirm=True,
    )

    assert outcome.status == RUN_DONE
    assert PROPOSE_NEW_SKILL_TOOL_NAME in _advertised_tool_names(gateway.tools_seen[0])
    assert len(approval_batches) == 1
    assert approval_batches[0][0].arguments["skill_name"] == "my-new-tool"
    assert created_handoffs == ["my-new-tool"]
    assert gate.available is False

    skill_dir = store_root / "skills" / "my-new-tool"
    assert (skill_dir / "SKILL.md").is_file()
    assert (skill_dir / "scripts" / "tool.py").read_text(encoding="utf-8") == (
        "print('SHOULD_NOT_RUN_SAME_TURN')\n"
    )
    trust_state = trust_service.status_for_skill("my-new-tool")
    assert trust_state.trust_blocked is True
    assert trust_state.trust_status == "quarantined_added"

    tool_steps = [s for s in outcome.steps if s.kind == STEP_TOOL_RESULT]
    propose_step = next(
        s for s in tool_steps if s.tool_name == PROPOSE_NEW_SKILL_TOOL_NAME
    )
    receipt = json.loads(propose_step.result or "{}")
    assert receipt["status"] == "created_untrusted"
    assert receipt["skill_name"] == "my-new-tool"
    assert receipt["files_written"] == ["SKILL.md", "scripts/tool.py"]
    assert receipt["trust_status"] == "quarantined_added"
    assert "Library > Skills" in receipt["next_step"]

    script_step = next(s for s in tool_steps if s.tool_name == "run_skill_script")
    assert script_step.tool_outcome in {"blocked", "error", "failed"}
    assert "SHOULD_NOT_RUN_SAME_TURN" not in (script_step.result or "")


@pytest.mark.unit
def test_deny_writes_nothing_emits_no_handoff_and_counts_toward_denial_streak(
    tmp_path: Path,
) -> None:
    store_root = tmp_path / "skills_store"
    _trust, _local, scope_service = _build_local_skills_stack(store_root)
    scripts = [
        [
            _native_call(
                PROPOSE_NEW_SKILL_TOOL_NAME,
                _proposal_args("denied-one", with_script=False),
                "call-deny-1",
            )
        ],
        [
            _native_call(
                PROPOSE_NEW_SKILL_TOOL_NAME,
                _proposal_args("denied-two", with_script=False),
                "call-deny-2",
            )
        ],
        ["Should not be reached after denial circuit breaker."],
    ]

    outcome, _gateway, gate, approval_batches, created_handoffs = _run_bridge_turn(
        tmp_path,
        skills_service=scope_service,
        scripts=scripts,
        decide=lambda pending: {row.call_id: "deny" for row in pending},
        run_budget=RunBudget(denial_circuit_breaker_limit=2),
    )

    assert len(approval_batches) == 2
    assert created_handoffs == []
    assert not (store_root / "skills" / "denied-one").exists()
    assert not (store_root / "skills" / "denied-two").exists()
    assert outcome.status == RUN_STUCK
    assert gate.available is False


@pytest.mark.unit
def test_console_controller_wires_propose_new_skill_without_library_provider(
    tmp_path: Path,
) -> None:
    store_root = tmp_path / "skills_store"
    _trust, _local, scope_service = _build_local_skills_stack(store_root)
    db = AgentRunsDB(tmp_path / "runs.db", client_id="t")
    store = ConsoleChatStore()
    session = store.ensure_session()
    store.append_message(session.id, role=ConsoleMessageRole.USER, content="Create it.")
    assistant = store.append_message(
        session.id, role=ConsoleMessageRole.ASSISTANT, content=""
    )
    gateway = _ScriptedGateway(
        [
            [
                _native_call(
                    PROPOSE_NEW_SKILL_TOOL_NAME,
                    _proposal_args("no-library-skill", with_script=False),
                    "call-no-lib",
                )
            ],
            ["Done."],
        ]
    )
    bridge = ConsoleAgentBridge(
        agent_runs_db=db,
        store=store,
        provider_gateway=gateway,
        skills_service=scope_service,
    )
    controller = ConsoleChatController(
        store=store,
        provider_gateway=gateway,
        agent_bridge=bridge,
        skills_service=scope_service,
        library_provider_factory=None,
    )

    class _FakeApp:
        def call_from_thread(self, fn, *args, **kwargs):
            return fn(*args, **kwargs)

    controller.app = _FakeApp()
    controller.set_pending_approval = lambda _payload: True
    handoff_events: list[str] = []
    controller.on_new_skill_created = handoff_events.append

    approval_calls: list[Any] = []

    def _approve(pending, *, session_id=None):
        approval_calls.append(list(pending))
        return {row.call_id: "approve_once" for row in pending}

    controller.request_mcp_approvals = _approve

    scratch_snapshot = controller._scratch_spaces.snapshot(session.id)
    resolution = _native_resolution()
    authority = ConsoleTurnLibraryAuthority(
        policy=ConsoleLibraryPolicySnapshot(
            auto_retrieve=ConsoleAutoRetrieve.AUTOMATIC,
            assistant_access=ConsoleAssistantLibraryAccess.BLOCKED,
            policy_revision=1,
            source="durable",
        ),
        direct_library_tools=False,
        source_types=AUTOMATIC_LIBRARY_SOURCE_TYPES,
        scope_snapshot=ConsoleLibraryItemScopeSnapshot((), (), True),
        provider_intent=ConsoleProviderIntent("openai", "gpt-4o", None),
        attempt_id="attempt-no-lib",
    )
    turn_context = ConsoleTurnExecutionContext(
        configuration=ConsoleTurnConfigurationSnapshot(
            session_id=session.id,
            provider_selection=ConsoleProviderSelection(
                provider="openai",
                explicit_model="gpt-4o",
            ),
            scratch_space=scratch_snapshot,
            tool_configuration={
                "native_tool_calls_enabled": True,
                "session_ephemeral": False,
            },
            skill_context_maximum={"backend": "local", "available_skills": []},
        ),
        library_authority=authority,
        resolved_destination=ConsoleResolvedDestination(
            provider="openai",
            model="gpt-4o",
            endpoint_identity="https://api.openai.com",
            egress_class=ConsoleEgressClass.PUBLIC_NETWORK,
        ),
    )

    async def _run():
        return await controller._run_agent_reply(
            resolution=resolution,
            provider_messages=[{"role": "user", "content": "Create it."}],
            assistant_message_id=assistant.id,
            prepare_retry=False,
            variant_mode=False,
            turn_context=turn_context,
            work_origin=WorkOrigin.MANUAL,
        )

    try:
        result = asyncio.run(_run())
    finally:
        controller._scratch_spaces.dispose()
        db.close()

    assert result.accepted is True
    assert PROPOSE_NEW_SKILL_TOOL_NAME in _advertised_tool_names(gateway.tools_seen[0])
    assert len(approval_calls) == 1
    assert (store_root / "skills" / "no-library-skill" / "SKILL.md").is_file()
    assert handoff_events == ["no-library-skill"]
    assert controller.last_created_skill_handoff == {
        "destination": "skills",
        "skill_name": "no-library-skill",
    }


@pytest.mark.unit
def test_console_controller_does_not_wire_propose_new_skill_without_approval_ui(
    tmp_path: Path,
) -> None:
    store_root = tmp_path / "skills_store"
    _trust, _local, scope_service = _build_local_skills_stack(store_root)
    db = AgentRunsDB(tmp_path / "runs.db", client_id="t")
    store = ConsoleChatStore()
    session = store.ensure_session()
    store.append_message(session.id, role=ConsoleMessageRole.USER, content="Create it.")
    assistant = store.append_message(
        session.id, role=ConsoleMessageRole.ASSISTANT, content=""
    )
    gateway = _ScriptedGateway(
        [
            [
                _native_call(
                    PROPOSE_NEW_SKILL_TOOL_NAME,
                    _proposal_args("headless-skill", with_script=False),
                    "call-headless",
                )
            ],
            ["Done."],
        ]
    )
    bridge = ConsoleAgentBridge(
        agent_runs_db=db,
        store=store,
        provider_gateway=gateway,
        skills_service=scope_service,
    )
    controller = ConsoleChatController(
        store=store,
        provider_gateway=gateway,
        agent_bridge=bridge,
        skills_service=scope_service,
        library_provider_factory=None,
    )
    # No app and no set_pending_approval -> headless, no foreground approval UI.
    assert controller.app is None
    assert controller.set_pending_approval is None

    scratch_snapshot = controller._scratch_spaces.snapshot(session.id)
    resolution = _native_resolution()
    authority = ConsoleTurnLibraryAuthority(
        policy=ConsoleLibraryPolicySnapshot(
            auto_retrieve=ConsoleAutoRetrieve.AUTOMATIC,
            assistant_access=ConsoleAssistantLibraryAccess.BLOCKED,
            policy_revision=1,
            source="durable",
        ),
        direct_library_tools=False,
        source_types=AUTOMATIC_LIBRARY_SOURCE_TYPES,
        scope_snapshot=ConsoleLibraryItemScopeSnapshot((), (), True),
        provider_intent=ConsoleProviderIntent("openai", "gpt-4o", None),
        attempt_id="attempt-headless",
    )
    turn_context = ConsoleTurnExecutionContext(
        configuration=ConsoleTurnConfigurationSnapshot(
            session_id=session.id,
            provider_selection=ConsoleProviderSelection(
                provider="openai",
                explicit_model="gpt-4o",
            ),
            scratch_space=scratch_snapshot,
            tool_configuration={
                "native_tool_calls_enabled": True,
                "session_ephemeral": False,
            },
            skill_context_maximum={"backend": "local", "available_skills": []},
        ),
        library_authority=authority,
        resolved_destination=ConsoleResolvedDestination(
            provider="openai",
            model="gpt-4o",
            endpoint_identity="https://api.openai.com",
            egress_class=ConsoleEgressClass.PUBLIC_NETWORK,
        ),
    )

    try:
        asyncio.run(
            controller._run_agent_reply(
                resolution=resolution,
                provider_messages=[{"role": "user", "content": "Create it."}],
                assistant_message_id=assistant.id,
                prepare_retry=False,
                variant_mode=False,
                turn_context=turn_context,
                work_origin=WorkOrigin.MANUAL,
            )
        )
    finally:
        controller._scratch_spaces.dispose()
        db.close()

    assert PROPOSE_NEW_SKILL_TOOL_NAME not in _advertised_tool_names(
        gateway.tools_seen[0]
    )
    assert not (store_root / "skills" / "headless-skill").exists()
    assert controller.last_created_skill_handoff is None


@pytest.mark.unit
@pytest.mark.parametrize(
    "mode",
    ["server_only", "ephemeral", "light_surface"],
)
def test_excluded_surfaces_do_not_advertise_and_block_guessed_propose_new_skill(
    tmp_path: Path,
    mode: str,
) -> None:
    store_root = tmp_path / "skills_store"
    _trust, _local, local_scope = _build_local_skills_stack(store_root)
    server_only_scope = SkillsScopeService(local_service=None, server_service=object())

    skills_service = server_only_scope if mode == "server_only" else local_scope
    skills_context = {"backend": "server"} if mode == "server_only" else None
    scripts = [
        [
            _native_call(
                PROPOSE_NEW_SKILL_TOOL_NAME,
                _proposal_args("blocked-skill", with_script=False),
                "call-blocked",
            )
        ],
        ["Acknowledged refusal."],
    ]

    outcome, gateway, _gate, approval_batches, created_handoffs = _run_bridge_turn(
        tmp_path,
        skills_service=skills_service,
        scripts=scripts,
        decide=lambda pending: {row.call_id: "approve_once" for row in pending},
        light_tool_surface=(lambda: True) if mode == "light_surface" else None,
        workspace_ephemeral=(mode == "ephemeral"),
        skills_context=skills_context,
    )

    assert PROPOSE_NEW_SKILL_TOOL_NAME not in _advertised_tool_names(
        gateway.tools_seen[0]
    )
    assert approval_batches == []
    assert created_handoffs == []
    assert not (store_root / "skills" / "blocked-skill").exists()
    tool_steps = [
        s
        for s in outcome.steps
        if s.kind == STEP_TOOL_RESULT and s.tool_name == PROPOSE_NEW_SKILL_TOOL_NAME
    ]
    assert tool_steps
    assert tool_steps[0].tool_outcome == "blocked"


@pytest.mark.unit
def test_automatic_work_origin_does_not_bind_or_advertise_propose_new_skill(
    tmp_path: Path,
) -> None:
    store_root = tmp_path / "skills_store"
    _trust, _local, local_scope = _build_local_skills_stack(store_root)
    db = AgentRunsDB(tmp_path / "runs.db", client_id="t")
    store = ConsoleChatStore()
    session = store.ensure_session()
    store.append_message(session.id, role=ConsoleMessageRole.USER, content="Auto.")
    assistant = store.append_message(
        session.id, role=ConsoleMessageRole.ASSISTANT, content=""
    )
    bridge = ConsoleAgentBridge(
        agent_runs_db=db,
        store=store,
        provider_gateway=_ScriptedGateway([["ok"]]),
        skills_service=local_scope,
    )
    gate = NewSkillProposalGate()
    scratch_root = tmp_path / "scratch"
    scratch_root.mkdir()
    from tldw_chatbook.Agents.automatic_work_budget import AutomaticWorkRefused

    try:
        with pytest.raises(AutomaticWorkRefused):
            with bridge._prepare_native_reply(
                conversation_id="conv-auto",
                session_id=session.id,
                resolution=_native_resolution(),
                assistant_message_id=assistant.id,
                model="gpt-4o",
                session_system_prompt="",
                agent_messages=[{"role": "user", "content": "Auto."}],
                should_cancel=lambda: False,
                work_origin=WorkOrigin.AUTOMATIC,
                new_skill_proposal_gate=gate,
                scratch_root=scratch_root,
                scratch_lease=lambda: contextlib.nullcontext(scratch_root),
            ) as prepared:
                runtime_names = {
                    s.name for s in prepared.first_request_plan.schemas.runtime_schemas
                }
                assert PROPOSE_NEW_SKILL_TOOL_NAME not in runtime_names
                assert prepared.service._propose_new_skill_tool is None
                assert gate.available is False
                prepared.run_primary()
    finally:
        db.close()


@pytest.mark.unit
@pytest.mark.parametrize(
    ("case", "skill_name", "expected_code"),
    [
        ("existing", "already-here", "skill_already_exists"),
        ("builtin", "character-creator", "builtin_skill_exists"),
        ("plugin_owned", "owned-by-plugin", "plugin_owned_skill"),
        ("governance_denied", "fresh-skill", "governance_denied"),
    ],
)
def test_preflight_refuses_without_prompting_user(
    tmp_path: Path,
    case: str,
    skill_name: str,
    expected_code: str,
) -> None:
    store_root = tmp_path / "skills_store"

    class _FakePluginService:
        def owns(self, name: str) -> bool:
            return name == "owned-by-plugin"

        async def admit(self, context, _run_id):
            return context

    _trust, local_service, scope_service = _build_local_skills_stack(
        store_root,
        create_policy_enabled=(case != "governance_denied"),
        plugin_service=_FakePluginService() if case == "plugin_owned" else None,
    )
    if case == "existing":
        asyncio.run(
            local_service.create_skill(
                name="already-here",
                content="---\nname: already-here\ndescription: existing\n---\nExisting body.\n",
                trust_approved=False,
            )
        )

    scripts = [
        [
            _native_call(
                PROPOSE_NEW_SKILL_TOOL_NAME,
                _proposal_args(skill_name, with_script=False),
                f"call-{case}",
            )
        ],
        ["Understood."],
    ]

    outcome, _gateway, _gate, approval_batches, created_handoffs = _run_bridge_turn(
        tmp_path,
        skills_service=scope_service,
        scripts=scripts,
        decide=lambda pending: {row.call_id: "approve_once" for row in pending},
    )

    assert approval_batches == []
    assert created_handoffs == []
    tool_steps = [
        s
        for s in outcome.steps
        if s.kind == STEP_TOOL_RESULT and s.tool_name == PROPOSE_NEW_SKILL_TOOL_NAME
    ]
    assert tool_steps
    assert expected_code in (tool_steps[0].result or "")


@pytest.mark.unit
def test_chat_screen_open_library_skill_handoff_and_non_authorizing_notification() -> None:
    screen = ChatScreen.__new__(ChatScreen)
    posted: list[Any] = []
    notifications: list[str] = []
    screen.post_message = posted.append
    screen.app_instance = SimpleNamespace(
        notify=lambda message, **_kwargs: notifications.append(str(message))
    )

    # Notification cue must NOT auto-navigate mid-run.
    screen._on_console_new_skill_created("my-new-tool")
    assert posted == []
    assert len(notifications) == 1
    assert "my-new-tool" in notifications[0]
    assert "Library > Skills" in notifications[0]
    assert screen._last_created_skill_handoff == {
        "destination": "skills",
        "skill_name": "my-new-tool",
    }

    # Explicit user-triggered handoff posts the exact Library deep-link message.
    screen.open_library_skill_handoff("my-new-tool")
    assert len(posted) == 1
    nav = posted[0]
    assert isinstance(nav, NavigateToScreen)
    assert nav.screen_name == TAB_LIBRARY
    assert nav.screen_context == {
        "destination": "skills",
        "skill_name": "my-new-tool",
    }


@pytest.mark.unit
def test_new_skill_handoff_defensive_ui_boundaries(tmp_path: Path) -> None:
    # 1. _on_console_new_skill_created falls back to `self.app` when `app_instance` is absent
    #    and survives unmounted screens where Textual's `.app` property raises NoActiveAppError.
    screen_unmounted = ChatScreen.__new__(ChatScreen)
    screen_unmounted.app_instance = None
    screen_unmounted._on_console_new_skill_created("unmounted-skill")
    assert screen_unmounted._last_created_skill_handoff == {
        "destination": "skills",
        "skill_name": "unmounted-skill",
    }

    app_notifications: list[str] = []

    class _ScreenWithApp(ChatScreen):
        @property
        def app(self):  # type: ignore[override]
            return SimpleNamespace(
                notify=lambda message, **_kwargs: app_notifications.append(str(message))
            )

    screen = _ScreenWithApp.__new__(_ScreenWithApp)
    screen.app_instance = None
    screen._on_console_new_skill_created("fallback-skill")
    assert len(app_notifications) == 1
    assert "fallback-skill" in app_notifications[0]

    # 2. _handle_new_skill_created isolates UI callback failures from committed skill state.
    store_root = tmp_path / "skills_store"
    _trust, _local, scope_service = _build_local_skills_stack(store_root)
    db = AgentRunsDB(tmp_path / "runs.db", client_id="t")
    store = ConsoleChatStore()
    gateway = _ScriptedGateway([])
    bridge = ConsoleAgentBridge(
        agent_runs_db=db,
        store=store,
        provider_gateway=gateway,
        skills_service=scope_service,
    )
    controller = ConsoleChatController(
        store=store,
        provider_gateway=gateway,
        agent_bridge=bridge,
        skills_service=scope_service,
        library_provider_factory=None,
    )
    try:
        def _boom(_name: str) -> None:
            raise RuntimeError("UI closed")

        controller.on_new_skill_created = _boom
        controller._handle_new_skill_created("resilient-skill")
        assert controller.last_created_skill_handoff == {
            "destination": "skills",
            "skill_name": "resilient-skill",
        }

        # 3. `controller.app` alone without `set_pending_approval` or retained decision target
        #    does not count as foreground approval UI.
        gateway_with_app = _ScriptedGateway([["Done."]])
        bridge_with_app = ConsoleAgentBridge(
            agent_runs_db=db,
            store=store,
            provider_gateway=gateway_with_app,
            skills_service=scope_service,
        )
        ctrl_with_app = ConsoleChatController(
            store=store,
            provider_gateway=gateway_with_app,
            agent_bridge=bridge_with_app,
            skills_service=scope_service,
            library_provider_factory=None,
        )
        ctrl_with_app.app = SimpleNamespace(
            call_from_thread=lambda fn, *args, **kwargs: fn(*args, **kwargs)
        )
        ctrl_with_app.set_pending_approval = None
        session = store.ensure_session()
        store.append_message(session.id, role=ConsoleMessageRole.USER, content="Create.")
        assistant_msg = store.append_message(
            session.id, role=ConsoleMessageRole.ASSISTANT, content=""
        )
        turn_ctx = ConsoleTurnExecutionContext(
            configuration=ConsoleTurnConfigurationSnapshot(
                session_id=session.id,
                provider_selection=ConsoleProviderSelection(
                    provider="openai", explicit_model="gpt-4o"
                ),
                scratch_space=ctrl_with_app._scratch_spaces.snapshot(session.id),
                tool_configuration={
                    "native_tool_calls_enabled": True,
                    "session_ephemeral": False,
                },
                skill_context_maximum={"backend": "local", "available_skills": []},
            ),
            library_authority=ConsoleTurnLibraryAuthority(
                policy=ConsoleLibraryPolicySnapshot(
                    auto_retrieve=ConsoleAutoRetrieve.AUTOMATIC,
                    assistant_access=ConsoleAssistantLibraryAccess.BLOCKED,
                    policy_revision=1,
                    source="durable",
                ),
                direct_library_tools=False,
                source_types=AUTOMATIC_LIBRARY_SOURCE_TYPES,
                scope_snapshot=ConsoleLibraryItemScopeSnapshot((), (), True),
                provider_intent=ConsoleProviderIntent("openai", "gpt-4o", None),
                attempt_id="attempt-app-only",
            ),
            resolved_destination=ConsoleResolvedDestination(
                provider="openai",
                model="gpt-4o",
                endpoint_identity="https://api.openai.com",
                egress_class=ConsoleEgressClass.PUBLIC_NETWORK,
            ),
        )
        try:
            asyncio.run(
                ctrl_with_app._run_agent_reply(
                    resolution=_native_resolution(),
                    provider_messages=[{"role": "user", "content": "Create."}],
                    assistant_message_id=assistant_msg.id,
                    prepare_retry=False,
                    variant_mode=False,
                    turn_context=turn_ctx,
                    work_origin=WorkOrigin.MANUAL,
                )
            )
        finally:
            ctrl_with_app._scratch_spaces.dispose()
        assert PROPOSE_NEW_SKILL_TOOL_NAME not in _advertised_tool_names(
            gateway_with_app.tools_seen[0]
        )
    finally:
        controller._scratch_spaces.dispose()
        db.close()


@pytest.mark.unit
@pytest.mark.parametrize(
    "policy_rules",
    [
        (
            {
                "rule_kind": "mcp_tool",
                "rule_name": PROPOSE_NEW_SKILL_TOOL_NAME,
                "allowed": False,
            },
        ),
        (
            {
                "rule_kind": "mcp_tool",
                "rule_name": "calculator",
                "allowed": True,
            },
        ),
    ],
    ids=["explicit_deny", "allowlist_omits_propose"],
)
def test_workspace_persona_policy_denying_propose_new_skill_hides_and_blocks_in_live_bridge(
    tmp_path: Path,
    policy_rules: tuple[dict[str, Any], ...],
) -> None:
    store_root = tmp_path / "skills_store"
    _trust, _local, scope_service = _build_local_skills_stack(store_root)
    scripts = [
        [
            _native_call(
                PROPOSE_NEW_SKILL_TOOL_NAME,
                _proposal_args("policy-blocked-skill", with_script=False),
                "call-policy-blocked",
            )
        ],
        ["Acknowledged policy refusal."],
    ]

    outcome, gateway, _gate, approval_batches, created_handoffs = _run_bridge_turn(
        tmp_path,
        skills_service=scope_service,
        scripts=scripts,
        decide=lambda pending: {row.call_id: "approve_once" for row in pending},
        persona_policy_rules=policy_rules,
    )

    assert PROPOSE_NEW_SKILL_TOOL_NAME not in _advertised_tool_names(
        gateway.tools_seen[0]
    )
    assert approval_batches == []
    assert created_handoffs == []
    assert not (store_root / "skills" / "policy-blocked-skill").exists()
    tool_steps = [
        s
        for s in outcome.steps
        if s.kind == STEP_TOOL_RESULT and s.tool_name == PROPOSE_NEW_SKILL_TOOL_NAME
    ]
    assert tool_steps
    assert tool_steps[0].tool_outcome == "blocked"


@pytest.mark.asyncio
async def test_console_command_palette_triggers_library_skill_handoff() -> None:
    from tldw_chatbook.UI.console_command_provider import ConsoleCommandProvider

    screen = ChatScreen.__new__(ChatScreen)
    posted: list[Any] = []
    notifications: list[str] = []
    screen.post_message = posted.append
    screen.app_instance = SimpleNamespace(
        notify=lambda message, **_kwargs: notifications.append(str(message))
    )
    screen._last_created_skill_handoff = None

    provider = ConsoleCommandProvider(screen=screen, match_style=None)
    # Before any proposal is created, the handoff palette action is absent.
    initial_hits = [hit async for hit in provider.discover()]
    assert not any(
        "Review last proposed skill" in str(hit.text) for hit in initial_hits
    )

    # Recording a newly created untrusted skill exposes the non-authorizing palette action.
    screen._on_console_new_skill_created("palette-handoff-skill")
    assert posted == []

    discovered = [hit async for hit in provider.discover()]
    handoff_hits = [
        hit
        for hit in discovered
        if "Console: Review last proposed skill in Library" in str(hit.text)
    ]
    assert len(handoff_hits) == 1
    assert "palette-handoff-skill" in str(handoff_hits[0].help)

    searched = [hit async for hit in provider.search("proposed skill")]
    assert any(
        "Console: Review last proposed skill in Library" in str(hit.text)
        for hit in searched
    )

    # Invoking the palette hit triggers open_library_skill_handoff -> NavigateToScreen.
    handoff_hits[0].command()
    assert len(posted) == 1
    nav = posted[0]
    assert isinstance(nav, NavigateToScreen)
    assert nav.screen_name == TAB_LIBRARY
    assert nav.screen_context == {
        "destination": "skills",
        "skill_name": "palette-handoff-skill",
    }


@pytest.mark.asyncio
async def test_console_command_palette_falls_back_to_controller_handoff_when_detached_or_remounted() -> None:
    from tldw_chatbook.UI.console_command_provider import ConsoleCommandProvider

    screen = ChatScreen.__new__(ChatScreen)
    posted: list[Any] = []
    screen.post_message = posted.append
    screen._last_created_skill_handoff = None
    fake_controller = SimpleNamespace(
        last_created_skill_handoff={
            "destination": "skills",
            "skill_name": "detached-handoff-skill",
        }
    )
    screen._console_runtime_ref = SimpleNamespace(chat_controller=fake_controller)

    provider = ConsoleCommandProvider(screen=screen, match_style=None)
    discovered = [hit async for hit in provider.discover()]
    handoff_hits = [
        hit
        for hit in discovered
        if "Console: Review last proposed skill in Library" in str(hit.text)
    ]
    assert len(handoff_hits) == 1
    assert "detached-handoff-skill" in str(handoff_hits[0].help)

    handoff_hits[0].command()
    assert len(posted) == 1
    nav = posted[0]
    assert isinstance(nav, NavigateToScreen)
    assert nav.screen_name == TAB_LIBRARY
    assert nav.screen_context == {
        "destination": "skills",
        "skill_name": "detached-handoff-skill",
    }


@pytest.mark.unit
def test_session_disabled_propose_new_skill_does_not_bind_gate_or_prompt(
    tmp_path: Path,
) -> None:
    store_root = tmp_path / "skills_store"
    _trust, _local, scope_service = _build_local_skills_stack(store_root)
    scripts = [
        [
            _native_call(
                PROPOSE_NEW_SKILL_TOOL_NAME,
                _proposal_args("session-disabled-skill", with_script=False),
                "call-session-disabled",
            )
        ],
        ["Acknowledged session override refusal."],
    ]

    outcome, gateway, gate, approval_batches, created_handoffs = _run_bridge_turn(
        tmp_path,
        skills_service=scope_service,
        scripts=scripts,
        decide=lambda pending: {row.call_id: "approve_once" for row in pending},
        session_disabled_tools=frozenset({"runtime:propose_new_skill"}),
    )

    assert outcome.status == RUN_DONE
    assert PROPOSE_NEW_SKILL_TOOL_NAME not in _advertised_tool_names(
        gateway.tools_seen[0]
    )
    assert approval_batches == []
    assert created_handoffs == []
    assert gate.available is False
    assert not (store_root / "skills" / "session-disabled-skill").exists()
    tool_steps = [
        s
        for s in outcome.steps
        if s.kind == STEP_TOOL_RESULT and s.tool_name == PROPOSE_NEW_SKILL_TOOL_NAME
    ]
    assert tool_steps
    assert tool_steps[0].tool_outcome == "blocked"


@pytest.mark.unit
def test_preview_builders_thread_propose_new_skill_consistently_with_local_non_ephemeral(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import inspect

    from Tests.Chat.test_console_agent_project_instructions import _candidate

    monkeypatch.setenv("TLDW_AGENTS_RUN_LOG_ENABLED", "false")

    for method in (
        ConsoleAgentBridge.build_project_instruction_preview_request,
        ConsoleAgentBridge.build_personal_context_preview_snapshot,
    ):
        assert "propose_new_skill_enabled" in inspect.signature(method).parameters

    store_root = tmp_path / "skills_store"
    _trust, _local, scope_service = _build_local_skills_stack(store_root)
    db = AgentRunsDB(tmp_path / "runs.db", client_id="t")
    store = ConsoleChatStore()
    persistent_session = store.ensure_session()
    ephemeral_session = store.create_session(ephemeral=True)
    gateway = _ScriptedGateway([])
    bridge = ConsoleAgentBridge(
        agent_runs_db=db,
        store=store,
        provider_gateway=gateway,
        skills_service=scope_service,
        light_tool_surface=lambda *_a, **_kw: False,
    )
    candidate = _candidate(tmp_path)
    try:
        persistent_preview = bridge.build_project_instruction_preview_request(
            candidate=candidate,
            session_id=persistent_session.id,
            resolution=_native_resolution(),
            fallback_model="gpt-4o",
            session_system_prompt="",
            agent_messages=[{"role": "user", "content": "hi"}],
        )
        assert persistent_preview is not None
        persistent_payload, _ = persistent_preview
        assert PROPOSE_NEW_SKILL_TOOL_NAME in _advertised_tool_names(
            persistent_payload.get("tools")
        )

        ephemeral_preview = bridge.build_project_instruction_preview_request(
            candidate=candidate,
            session_id=ephemeral_session.id,
            resolution=_native_resolution(),
            fallback_model="gpt-4o",
            session_system_prompt="",
            agent_messages=[{"role": "user", "content": "hi"}],
        )
        assert ephemeral_preview is not None
        ephemeral_payload, _ = ephemeral_preview
        assert PROPOSE_NEW_SKILL_TOOL_NAME not in _advertised_tool_names(
            ephemeral_payload.get("tools")
        )
    finally:
        db.close()
