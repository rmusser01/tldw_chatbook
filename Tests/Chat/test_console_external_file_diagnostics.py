"""Reviewed external file evidence stays out of ordinary agent diagnostics."""

import asyncio
import json
import re

import httpx
import pytest

from Tests.Agents.test_agent_service import fence
from Tests.Chat.test_console_ordinary_tree import (
    catalog_store as catalog_store,  # noqa: PLC0414 - expose fixture
    local_root as local_root,  # noqa: PLC0414 - expose fixture
    mcp_sources as mcp_sources,  # noqa: PLC0414 - expose fixture
    native_ordinary_host as native_ordinary_host,  # noqa: PLC0414 - expose fixture
    snapshot_case as snapshot_case,  # noqa: PLC0414 - expose fixture
)
from tldw_chatbook.Chat.console_chat_models import ConsoleMessageRole
from tldw_chatbook.Chat.console_external_file_access import FolderAccessDecision
from tldw_chatbook.Chat.console_library_destination import (
    ConsoleEgressClass,
    ConsoleResolvedDestination,
)
from tldw_chatbook.Chat.console_project_instructions import (
    ProjectInstructionControlState,
)
from tldw_chatbook.Chat.console_provider_gateway import (
    ConsoleProviderGateway,
    ConsoleProviderResolution,
)
from tldw_chatbook.Chat.console_trace_native_reader import ConsoleTraceNativeReader
from tldw_chatbook.Chat.console_trace_runtime import ConsoleTraceBoundaryFactory
from tldw_chatbook.Tools.external_file_scan import external_file_worker_available

pytestmark = [
    pytest.mark.asyncio,
    pytest.mark.bootstrap_profile,
    pytest.mark.skipif(
        not external_file_worker_available(), reason="requires native file handles"
    ),
]


@pytest.mark.parametrize(
    ("capture_enabled", "live_subagents"),
    [(False, 1), (True, 2)],
    ids=["capture-off-inline", "capture-on-fleet"],
)
async def test_external_file_evidence_stays_out_of_run_diagnostics(
    native_ordinary_host, capture_enabled, live_subagents, monkeypatch
):
    host = native_ordinary_host
    monkeypatch.setenv("TLDW_AGENTS_MAX_LIVE_SUBAGENTS", str(live_subagents))
    monkeypatch.setenv("TLDW_AGENTS_AUTOWAKE_ENABLED", "false")
    folder = host.root / "external"
    folder.mkdir()
    filename = "supplier-zinnia.txt"
    excerpt = "The zinnia agreement expires on Thursday."
    answer = "The agreement has four days left."
    child_task = f"Verify the expiration: {excerpt}"
    (folder / filename).write_text(excerpt, encoding="utf-8")
    workspace = host.registry.create_workspace(
        workspace_id="external-diagnostics", name="External diagnostics"
    )
    session = host.store.create_session(
        workspace_id=workspace.workspace_id,
        project_instruction_state=ProjectInstructionControlState.legacy_disabled(),
    )
    host.store.switch_session(session.id)
    controller = host.controller
    controller.set_next_trace_privacy(
        session.id,
        capture_enabled=capture_enabled,
        pii_redaction_enabled=False,
        expected_policy_revision=controller.capture_policy_snapshot(
            session.id
        ).policy_revision,
    )
    host.app.call_from_thread = lambda callback, *args: callback(*args)
    interrupts = controller._interrupt_host

    def present_decision(projection):
        if projection is None:
            return False
        payload = projection.payload
        if payload.get("folder_access"):
            request_id = payload["round_id"]
            token, review = interrupts.claim_folder_access_presentation(request_id)
            review = interrupts.stage_folder_selection(
                request_id, token, (folder,), expected_revision=review.revision
            )
            assert interrupts.resolve_folder_access(
                FolderAccessDecision(
                    request_id, review.attempt_id, review.revision, "allow_search"
                ),
                presentation_token=token,
            )
        return True

    controller.set_pending_decision = present_decision
    interrupts.set_view_visible(True)
    controller.mcp_approval_timeout_seconds = lambda: 5.0
    incremental = []
    terminal_step_records = []
    provider_requests = []
    child_requests = []
    chat_db = host.store.persistence.db
    insert_steps = host.database.insert_steps_at_indices

    def observe_step_writes(run_id, records):
        if len(records) > 1:
            terminal_step_records.extend(record for _, record in records)
        insert_steps(run_id, records)

    monkeypatch.setattr(host.database, "insert_steps_at_indices", observe_step_writes)

    def respond(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/chat/completions"
        messages = json.loads(request.content)["messages"]
        if messages[-1].get("content") == child_task:
            child_requests.append(messages)
            return httpx.Response(
                200, json={"choices": [{"message": {"content": "Verified."}}]}
            )
        provider_requests.append(messages)
        match len(provider_requests):
            case 1:
                content = fence(
                    "load_tools",
                    {
                        "ids": [
                            "local:search_external_files",
                            "local:read_external_match",
                        ]
                    },
                )
            case 2:
                content = fence("search_external_files", {"query": "zinnia"})
            case 3:
                match_id = re.search(r'"match_id"\s*:\s*"([0-9a-f]+)"', str(messages))
                assert match_id is not None
                content = fence("read_external_match", {"match_id": match_id[1]})
            case 4:
                incremental.append(
                    host.database.latest_primary_run(session.persisted_conversation_id)[
                        "steps"
                    ]
                )
                content = fence("spawn_subagent", {"task": child_task})
            case 5 if live_subagents > 1:
                content = fence("wait_agents", {})
            case 5 | 6:
                content = answer
            case _:
                raise AssertionError("Unexpected provider request")
        return httpx.Response(
            200, json={"choices": [{"message": {"content": content}}]}
        )

    endpoint = "http://127.0.0.1:8080"

    async def resolve(_selection):
        return ConsoleProviderResolution(
            provider="llama_cpp",
            execution_key="llama_cpp",
            ready=True,
            model="m",
            base_url=endpoint,
            streaming=False,
            resolved_destination=ConsoleResolvedDestination(
                "llama_cpp", "m", endpoint, ConsoleEgressClass.ON_DEVICE
            ),
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        gateway = ConsoleProviderGateway(
            http_client=client,
            trace_call_boundary_factory=ConsoleTraceBoundaryFactory(chat_db),
        )
        gateway.resolve_for_send = resolve
        controller.provider_gateway = gateway
        host.bridge._gateway = gateway
        task = asyncio.create_task(
            controller.submit_draft("Review the agreement", session_id=session.id)
        )
        host.tasks.append(task)
        assert (await asyncio.wait_for(task, 30)).accepted
    assert filename in str(provider_requests[2])
    assert excerpt in str(provider_requests[3])
    run = host.database.latest_primary_run(session.persisted_conversation_id)
    assert run["status"] == "done"
    assert chat_db.get_message_by_id(run["assistant_message_id"])["content"] == answer
    transcript = host.store.messages_for_session(session.id)
    assert any(
        excerpt in (message.tool_output_full or message.content)
        for message in transcript
        if message.role == ConsoleMessageRole.TOOL
    )
    user = next(
        message for message in transcript if message.role == ConsoleMessageRole.USER
    )
    trace_calls = ConsoleTraceNativeReader(chat_db).read_calls(
        user.persisted_message_id
    )
    assert bool(trace_calls) is capture_enabled
    if capture_enabled:
        assert excerpt in str(trace_calls[-1].capture.request["messages_payload"])
        assert trace_calls[-1].capture.response["content"] == answer

    run_log = host.bridge.load_run_log_text(run["id"])
    assert "search_external_files" in run_log
    assert "read_external_match" in run_log
    assert len(incremental) == 1
    assert len(child_requests) == 1
    (child,) = host.database.list_runs(
        session.persisted_conversation_id, agent_kind="subagent"
    )
    assert child["status"] == "done"
    for steps in (incremental[0], terminal_step_records, run["steps"]):
        assert {"search_external_files", "read_external_match"}.issubset(
            step["tool_name"]
            for step in steps
            if step["kind"] == "tool_result" and step["tool_outcome"] == "success"
        )
    sinks = {
        "incremental steps": str(incremental[0]),
        "terminal step writes": str(terminal_step_records),
        "terminal steps": str(run["steps"]),
        "terminal result": str(run["result"]),
        "child task": str(child["task"]),
        "run log": run_log,
    }
    assert {
        name: [text for text in (filename, excerpt, answer) if text in payload]
        for name, payload in sinks.items()
        if any(text in payload for text in (filename, excerpt, answer))
    } == {}
