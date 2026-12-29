"""Held-turn custody reads the app from ConsoleRuntime, never controller.app (TASK-36947.4.2)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from Tests.Chat.console_controller_factory import bind_app
from Tests.Chat.test_console_ordinary_tree import (
    ordinary_host as _ordinary_host,
)
from Tests.Chat.test_console_reference_custody import (
    reference_host as _reference_host,
    until,
)
from Tests.MCP.test_typed_tool_results import (
    controlled_service,
    controlled_stdio_client,
)
from tldw_chatbook.MCP.hub_tool_catalog import HubTool

reference_host = _reference_host
ordinary_host = _ordinary_host

pytestmark = [
    pytest.mark.asyncio,
    pytest.mark.bootstrap_profile,
    pytest.mark.requires_cleanup,
]


@pytest.fixture
async def custody_host(ordinary_host, tmp_path):
    """An ordinary Console host whose runtime app holds a real MCP service."""
    h = ordinary_host
    async with controlled_stdio_client(tmp_path) as client:
        service = await controlled_service(tmp_path, client)
        tool = HubTool(
            server_key="local:fixture",
            server_label="fixture",
            source="local",
            name="fixture",
            description="",
            input_schema={"type": "object"},
            tags=(),
            stale=False,
            executable=True,
        )
        service.set_tool_state("local:fixture", "fixture", "allow", tool=tool)
        h.runtime._app.unified_mcp_service = service
        h.service = service
        yield h


@pytest.mark.parametrize(
    "swap",
    [
        "runtime_app",
        "mcp_service",
        "workspace_registry",
    ],
)
async def test_held_turn_refuses_mid_turn_runtime_app_or_service_swap(
    custody_host, monkeypatch, swap
):
    """TASK-36947.4.2 AC #2: replacing runtime._app or its services mid-turn refuses."""
    from Tests.Agents.test_agent_service import fence
    from Tests.Chat.test_console_skill_substitution import _RecordingGateway
    from tldw_chatbook.Agents.agent_models import SPAWN_TOOL_NAME
    from tldw_chatbook.Chat.console_ordinary_tree import current_ordinary_tree

    h = custody_host
    monkeypatch.setenv("TLDW_AGENTS_MAX_LIVE_SUBAGENTS", "1")
    monkeypatch.setenv("TLDW_AGENTS_AUTOWAKE_ENABLED", "false")
    h.controller._confirm_project_instruction_dispatch = lambda notice: "proceed"

    runtime_app = h.runtime._app
    seen_trees = []

    class Gateway(_RecordingGateway):
        async def stream_chat(self, resolution, messages, **kwargs):
            self.payloads.append(messages)
            if len(self.payloads) == 1:
                tree = current_ordinary_tree()
                assert tree is not None
                assert tree.app is runtime_app
                assert tree.source is not None and tree.source.app is runtime_app
                seen_trees.append(tree)
                if swap == "runtime_app":
                    replacement_app = SimpleNamespace(
                        unified_mcp_service=runtime_app.unified_mcp_service,
                        workspace_registry_service=runtime_app.workspace_registry_service,
                        app_config=runtime_app.app_config,
                        chachanotes_db=runtime_app.chachanotes_db,
                        local_chat_conversation_service=runtime_app.local_chat_conversation_service,
                        console_runtime=h.runtime,
                    )
                    monkeypatch.setattr(h.runtime, "_app", replacement_app)
                elif swap == "mcp_service":
                    monkeypatch.setattr(
                        runtime_app, "unified_mcp_service", SimpleNamespace()
                    )
                elif swap == "workspace_registry":
                    monkeypatch.setattr(
                        runtime_app, "workspace_registry_service", SimpleNamespace()
                    )
                yield fence(
                    SPAWN_TOOL_NAME, {"task": "Spawn after mid-turn runtime swap"}
                )
            elif len(self.payloads) == 2:
                yield "child completed"
            else:
                yield "parent completed"

    gateway = Gateway()
    h.controller.provider_gateway = gateway
    h.bridge._gateway = gateway

    result = await h.controller.submit_draft(
        "spawn a child", session_id=h.session.id
    )
    assert result.accepted, result
    await until(lambda: not h.runtime.execution_capacity.snapshot().executions)
    assert len(seen_trees) == 1
    conversation = h.session.persisted_conversation_id
    rows = [h.database.get_run(row["id"]) for row in h.database.list_runs(conversation)]
    assert not any(
        row["agent_kind"] == "subagent" and row["status"] == "done" for row in rows
    ), f"swap={swap} should have refused child completion: {rows}"
    assert len(gateway.payloads) < 3, (
        f"swap={swap} allowed child turn to reach model: payloads={len(gateway.payloads)}"
    )


async def test_held_turn_ignores_controller_app_when_runtime_app_is_unchanged(
    custody_host, monkeypatch
):
    """TASK-36947.4.2 AC #1: with a runtime, custody reads runtime._app, not controller.app."""
    from Tests.Agents.test_agent_service import fence
    from Tests.Chat.test_console_skill_substitution import _RecordingGateway
    from tldw_chatbook.Agents.agent_models import SPAWN_TOOL_NAME
    from tldw_chatbook.Chat.console_ordinary_tree import current_ordinary_tree

    h = custody_host
    monkeypatch.setenv("TLDW_AGENTS_MAX_LIVE_SUBAGENTS", "1")
    monkeypatch.setenv("TLDW_AGENTS_AUTOWAKE_ENABLED", "false")
    h.controller._confirm_project_instruction_dispatch = lambda notice: "proceed"

    runtime_app = h.runtime._app

    class Gateway(_RecordingGateway):
        async def stream_chat(self, resolution, messages, **kwargs):
            self.payloads.append(messages)
            if len(self.payloads) == 1:
                tree = current_ordinary_tree()
                assert tree is not None
                assert tree.app is runtime_app
                assert tree.source is not None and tree.source.app is runtime_app
                # Replace controller.app alone while runtime._app stays unchanged.
                bind_app(h.controller, SimpleNamespace())
                yield fence(
                    SPAWN_TOOL_NAME, {"task": "Spawn while controller.app differs"}
                )
            elif len(self.payloads) == 2:
                yield "child completed"
            else:
                yield "parent completed"

    gateway = Gateway()
    h.controller.provider_gateway = gateway
    h.bridge._gateway = gateway
    try:
        result = await h.controller.submit_draft(
            "spawn a child", session_id=h.session.id
        )
        assert result.accepted, result
        await until(lambda: not h.runtime.execution_capacity.snapshot().executions)
        conversation = h.session.persisted_conversation_id
        rows = [
            h.database.get_run(row["id"]) for row in h.database.list_runs(conversation)
        ]
        assert len(gateway.payloads) == 3, rows
        assert any(
            row["agent_kind"] == "subagent" and row["status"] == "done" for row in rows
        ), rows
    finally:
        bind_app(h.controller, runtime_app)


async def test_preparation_custody_refuses_mid_operation_app_config_swap(
    custody_host, monkeypatch
):
    """TASK-36947.4.2 AC #2: replacing runtime._app.app_config mid-preparation refuses."""
    from tldw_chatbook.Backup_Recovery.bootstrap import RecoveryRequired
    from tldw_chatbook.Chat.console_received_dispatch import preparation_native_runner

    h = custody_host
    runtime_app = h.runtime._app
    sentinel_config = SimpleNamespace(marker="original")
    monkeypatch.setattr(runtime_app, "app_config", sentinel_config, raising=False)

    runner = preparation_native_runner(h.controller, h.session.id)

    def swap_app_config_mid_read():
        monkeypatch.setattr(
            runtime_app, "app_config", SimpleNamespace(marker="replaced"), raising=False
        )
        return "should_be_refused"

    with pytest.raises(RecoveryRequired, match="console_snapshot_owner_changed"):
        await runner(swap_app_config_mid_read)


async def test_workflow_custody_refuses_app_detachment_and_replacement(monkeypatch):
    """Workflow custody refuses runtime._app=None, replacement app, and app.console_runtime=None."""
    from tldw_chatbook.Agents.automatic_work_budget import AutomaticWorkRefused
    from tldw_chatbook.Agents.workflow_task_scope import (
        require_workflow_runtime,
        require_workflow_runtime_for_controller,
    )
    from tldw_chatbook.Chat.console_workflow_runs import _attached_workflow_runtime

    app = SimpleNamespace()
    bridge = SimpleNamespace()
    runtime = SimpleNamespace(_app=app, agent_bridge=bridge)
    controller = SimpleNamespace(_hooks_v2_runtime=runtime, _agent_bridge=bridge)
    runtime.chat_controller = controller
    app.console_runtime = runtime
    phase = SimpleNamespace(_controller=controller, _initial_app=app)

    assert require_workflow_runtime(phase) is runtime
    assert _attached_workflow_runtime(controller, expected_app=app) is runtime

    # 1. Clearing app.console_runtime must be refused (even though attached is None).
    monkeypatch.setattr(app, "console_runtime", None)
    with pytest.raises(AutomaticWorkRefused):
        require_workflow_runtime_for_controller(controller)
    assert _attached_workflow_runtime(controller, expected_app=app) is None
    monkeypatch.setattr(app, "console_runtime", runtime)

    # 2. Replacing runtime._app with another app pointing back to runtime must be refused.
    replacement_app = SimpleNamespace(console_runtime=runtime)
    monkeypatch.setattr(runtime, "_app", replacement_app)
    with pytest.raises(AutomaticWorkRefused):
        require_workflow_runtime(phase)
    assert _attached_workflow_runtime(controller, expected_app=app) is None

    # 3. Clearing runtime._app to None mid-workflow must be refused.
    monkeypatch.setattr(runtime, "_app", None)
    with pytest.raises(AutomaticWorkRefused):
        require_workflow_runtime(phase)
    assert _attached_workflow_runtime(controller, expected_app=app) is None


async def test_original_mcp_capture_matches_refuses_runtime_detachment_and_replacement(
    monkeypatch,
):
    """original_mcp_capture_matches refuses detached or replaced runtime over the same _app."""
    from tldw_chatbook.Chat import console_configuration_preparation as prep

    app = SimpleNamespace()
    runtime_1 = SimpleNamespace(_app=app)
    runtime_2 = SimpleNamespace(_app=app)
    session = SimpleNamespace(
        id="s1",
        workspace_id=None,
        persisted_conversation_id=None,
        ephemeral=False,
        incarnation_id="inc-1",
        conversation_binding_revision=0,
        project_instruction_state=None,
        assistant_kind="default",
        assistant_id=None,
        identity_revision=0,
        settings_revision=0,
        context_policy_revision=0,
        generation_settings_revision=0,
        settings=None,
        prompt_mixin_preferences=SimpleNamespace(preferences=None),
    )
    store = SimpleNamespace(sessions=lambda: (session,))
    controller = SimpleNamespace(
        _hooks_v2_runtime=runtime_1,
        store=store,
        _scratch_spaces=None,
        _provider_config=None,
    )
    configuration = SimpleNamespace(
        mcp_capture_pending=True,
        change_review_capture_pending=False,
        skill_capture_pending=False,
        mcp_definition_maximum={},
        mcp_definition_sources=(),
        tool_policy_profile_id="default",
        persona_policy_rules=(),
        mcp_definition_complete=False,
        workspace_roots=(),
        change_review_root_aliases=(),
        change_review_skipped_roots=(),
    )

    prep.remember_pending_mcp_capture(controller, session, configuration)
    assert prep.original_mcp_capture_matches(
        controller, session, configuration, pending=True, require_complete=False
    )

    # Detaching controller._hooks_v2_runtime must fail verification.
    monkeypatch.setattr(controller, "_hooks_v2_runtime", None)
    assert not prep.original_mcp_capture_matches(
        controller, session, configuration, pending=True, require_complete=False
    )

    # Replacing runtime_1 with runtime_2 over the SAME app must fail verification.
    monkeypatch.setattr(controller, "_hooks_v2_runtime", runtime_2)
    assert not prep.original_mcp_capture_matches(
        controller, session, configuration, pending=True, require_complete=False
    )

    # Restoring runtime_1 restores match.
    monkeypatch.setattr(controller, "_hooks_v2_runtime", runtime_1)
    assert prep.original_mcp_capture_matches(
        controller, session, configuration, pending=True, require_complete=False
    )
