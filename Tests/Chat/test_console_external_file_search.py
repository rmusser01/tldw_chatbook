"""Exercise search and match reading through the originating Console turn."""

import asyncio
import re
from types import SimpleNamespace

import pytest

from Tests.Agents.test_agent_service import fence
from Tests.Chat.test_console_ordinary_tree import (
    catalog_store as catalog_store,  # noqa: PLC0414 - expose fixture
    local_root as local_root,  # noqa: PLC0414 - expose fixture
    mcp_sources as mcp_sources,  # noqa: PLC0414 - expose fixture
    native_ordinary_host as native_ordinary_host,  # noqa: PLC0414 - expose fixture
    snapshot_case as snapshot_case,  # noqa: PLC0414 - expose fixture
)
from Tests.Chat.test_console_skill_substitution import _RecordingGateway
from tldw_chatbook.Chat.console_external_file_access import FolderAccessDecision
from tldw_chatbook.Chat.console_project_instructions import (
    ProjectInstructionControlState,
)
from tldw_chatbook.Tools.external_file_scan import external_file_worker_available

pytestmark = [
    pytest.mark.asyncio,
    pytest.mark.bootstrap_profile,
    pytest.mark.skipif(
        not external_file_worker_available(), reason="requires native file handles"
    ),
]


@pytest.mark.parametrize("read_off", [False, True])
async def test_search_then_read_reuses_the_same_console_approval(
    native_ordinary_host, read_off
):
    host = native_ordinary_host
    home = host.root / "approved-incoming"
    other = host.root / "approved-outgoing"
    home.mkdir()
    other.mkdir()
    (home / "supplier-notes.txt").write_text(
        "day 1\nsupplier renewal\nfollow-up Thursday\n", encoding="utf-8"
    )
    (other / "sport.txt").write_text("nothing related", encoding="utf-8")
    workspace = host.registry.create_workspace(
        workspace_id="no-pinned-folders", name="Search workspace"
    )
    session = host.store.create_session(
        workspace_id=workspace.workspace_id,
        project_instruction_state=ProjectInstructionControlState.legacy_disabled(),
    )
    host.store.switch_session(session.id)
    approvals = []
    host.app.call_from_thread = lambda callback, *args: callback(*args)
    interrupt = host.controller._interrupt_host

    def show(approval):
        if approval is None or not approval.get("folder_access"):
            return
        request_id = approval["round_id"]
        token, review = interrupt.claim_folder_access_presentation(request_id)
        review = interrupt.stage_folder_selection(
            request_id, token, (home, other), expected_revision=review.revision
        )
        approvals.append(review)
        assert interrupt.resolve_folder_access(
            FolderAccessDecision(
                request_id, review.attempt_id, review.revision, "allow_search"
            ),
            presentation_token=token,
        )

    def show_decision(projection):
        show(dict(projection.payload) if projection is not None else None)
        return projection is not None

    host.controller.set_pending_decision = show_decision
    interrupt.set_view_visible(True)
    host.controller.mcp_approval_timeout_seconds = lambda: 5.0

    class Gateway(_RecordingGateway):
        async def stream_chat(self, resolution, messages, **kwargs):
            self.payloads.append(messages)
            if len(self.payloads) == 1:
                yield fence(
                    "load_tools",
                    {
                        "ids": [
                            "local:search_external_files",
                            "local:read_external_match",
                        ]
                    },
                )
            elif len(self.payloads) == 2:
                yield fence("search_external_files", {"query": "supplier renewal"})
            elif len(self.payloads) == 3:
                yield fence("search_external_files", {"query": "follow-up"})
            elif len(self.payloads) == 4:
                text = str(messages)
                found = re.search(r'"match_id"\s*:\s*"([0-9a-f]+)"', text)
                if found:
                    if read_off:
                        host.app.unified_mcp_service.set_tool_state(
                            "local:__local__", "fs_read", "deny"
                        )
                    yield fence("read_external_match", {"match_id": found[1]})
                else:
                    yield "Missing match"
            else:
                yield "Reviewed supplier notes"

    gateway = Gateway()
    host.controller.provider_gateway = gateway
    host.bridge._gateway = gateway
    task = asyncio.create_task(
        host.controller.submit_draft(
            "Find and read the supplier notes", session_id=session.id
        )
    )
    host.tasks.append(task)
    assert (await asyncio.wait_for(task, 30)).accepted
    assert len(approvals) == 1, [
        str(row.get("content"))[:512]
        for messages in gateway.payloads
        for row in messages
        if row.get("role") not in {"system", "assistant"}
    ][-12:]
    assert approvals[0].paths == (home.resolve(), other.resolve())
    assert host.registry.list_folder_bindings(workspace.workspace_id) == ()
    assert "supplier-notes.txt" in str(gateway.payloads[2])
    assert "follow-up Thursday" in str(gateway.payloads[-1])
    if read_off:
        assert "fs_read is Off" in str(gateway.payloads[-1])
        assert "day 1" not in str(gateway.payloads[-1])
    else:
        assert "day 1" in str(gateway.payloads[-1])


async def test_scoped_evidence_stays_with_the_approved_route():
    from tldw_chatbook.Chat.console_agent_bridge import _StreamingModelAdapter
    from tldw_chatbook.Chat.console_chat_models import ConsoleMessageRole
    from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore
    from tldw_chatbook.Chat.console_external_file_search import (
        ExternalDeliveryRefused,
        ScopedProviderRoute,
    )
    from tldw_chatbook.Chat.console_provider_gateway import ConsoleProviderResolution

    approved = ConsoleProviderResolution(
        provider="llama_cpp",
        base_url="https://provider.example/api/v1",
        model="fixture-model",
        ready=True,
        execution_key="llama_cpp",
    )
    store = ConsoleChatStore()
    session = store.ensure_session()
    assistant = store.append_message(
        session.id, role=ConsoleMessageRole.ASSISTANT, content=""
    )
    gateway = _RecordingGateway()
    adapter = _StreamingModelAdapter(
        store=store,
        provider_gateway=gateway,
        resolution=approved,
        assistant_message_id=assistant.id,
        should_cancel=lambda: False,
        loop=asyncio.get_running_loop(),
        native_tools=False,
    )
    route = ScopedProviderRoute()
    adapter._external_files = SimpleNamespace(route=route)
    await asyncio.to_thread(
        adapter.chat_call, messages_payload=[{"role": "user", "content": "search"}]
    )
    route.mark_evidence()
    evidence = [{"role": "user", "content": "approved fixture evidence"}]
    with pytest.raises(ExternalDeliveryRefused, match="destination changed"):
        await asyncio.to_thread(
            adapter.chat_call,
            messages_payload=evidence,
            api_base_url="https://provider.example/other/v1",
        )
    assert len(gateway.payloads) == 1
    await asyncio.to_thread(adapter.chat_call, messages_payload=evidence)
    assert len(gateway.payloads) == 2
    assert "approved fixture evidence" in str(gateway.payloads[1])


async def test_external_evidence_is_omitted_from_hook_arguments_and_results():
    from Tests.Agents.test_agent_runtime import make_deps
    from tldw_chatbook.Agents.agent_models import (
        AgentConfig,
        ModelTurn,
        ToolCall,
        ToolResult,
        ToolSchema,
    )
    from tldw_chatbook.Agents.agent_runtime import run_agent_loop

    name = "search_external_files"
    query = "supplier-search-private-fixture"
    evidence = "supplier-excerpt-private-fixture"
    call = ToolCall(name=name, args={"query": query}, call_id="fixture-call")
    schema = ToolSchema(
        id=f"local:{name}", name=name, description="Fixture search", parameters={}
    )
    hook = []
    deps = make_deps(
        [ModelTurn(text="", tool_calls=[call]), ModelTurn(text="done")],
        invoke=lambda _call: ToolResult(ok=True, content=evidence),
    )
    deps.post_tool_call = lambda *payload: hook.append(payload)
    run_agent_loop(
        AgentConfig(model="m", system_prompt="s", allowed_tools=(name,)),
        [{"role": "user", "content": "Search the supplier folder"}],
        [schema],
        deps,
    )
    assert hook == [
        (name, "fixture-call", {}, "External folder operation completed", True)
    ]
