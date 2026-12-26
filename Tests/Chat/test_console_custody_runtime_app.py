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
        "app_config",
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
                elif swap == "app_config":
                    monkeypatch.setattr(
                        runtime_app, "app_config", {"replaced": True}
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
