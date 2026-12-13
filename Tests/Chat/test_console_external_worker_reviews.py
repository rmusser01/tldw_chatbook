"""External reads coordinate their exact scope and physical worker lifetime."""

import asyncio
import threading
import weakref
from contextlib import contextmanager
from dataclasses import replace
from types import SimpleNamespace

import pytest

from Tests.Agents.test_agent_service import fence
from Tests.Chat.test_console_external_read_claim import (
    _live_turn,
    external_read_case as external_read_case,
)
from Tests.Chat.test_console_ordinary_tree import (
    catalog_store as catalog_store,
    local_root as local_root,
    mcp_sources as mcp_sources,
    native_ordinary_host as native_ordinary_host,
    ordinary_host as ordinary_host,
    snapshot_case as snapshot_case,
)
from Tests.Chat.test_console_reference_custody import reference_host as reference_host
from Tests.Chat.test_console_reference_custody import until
from Tests.Chat.test_console_skill_substitution import _RecordingGateway
from tldw_chatbook.Agents.persona_policy import ToolPolicyVerdict
from tldw_chatbook.Agents.run_context import CurrentRunActor, use_run_actor
from tldw_chatbook.Chat import console_external_file_search as external
from tldw_chatbook.Chat.console_external_file_access import (
    ExternalFolderGrant,
    FolderAccessDecision,
    ProviderRoute,
)
from tldw_chatbook.Chat.console_project_instructions import (
    ProjectInstructionControlState,
)
from tldw_chatbook.Tools import workspace_tool_executor
from tldw_chatbook.Tools.external_file_scan import (
    READ_EXTERNAL_MATCH,
    ExternalReadBudget,
    external_file_worker_available,
    scan_external_files,
)
from tldw_chatbook.Utils.filesystem_identity import capture_directory_chain
from tldw_chatbook.Workspaces.worktree_activity import (
    WorktreeFootprint,
    WorktreeScope,
)

pytestmark = [
    pytest.mark.asyncio,
    pytest.mark.bootstrap_profile,
    pytest.mark.skipif(
        not external_file_worker_available(), reason="requires native file handles"
    ),
]


class _SearchGateway(_RecordingGateway):
    async def stream_chat(self, resolution, messages, **kwargs):
        self.payloads.append(messages)
        call = len(self.payloads)
        if call == 1:
            yield fence(
                "load_tools",
                {"ids": ["local:search_external_files", "local:read_external_match"]},
            )
        elif call == 2:
            yield fence("search_external_files", {"query": "supplier"})
        else:
            yield "Folder review finished"


def _submit_search(host, gateway, folders):
    workspace = host.registry.create_workspace(
        workspace_id="external-claim", name="External claim"
    )
    session = host.store.create_session(
        workspace_id=workspace.workspace_id,
        project_instruction_state=ProjectInstructionControlState.legacy_disabled(),
    )
    host.store.switch_session(session.id)
    host.app.call_from_thread = lambda callback, *args: callback(*args)
    interrupt = host.controller._interrupt_host

    def approve(projection):
        if projection is None or not projection.payload.get("folder_access"):
            return projection is not None
        request_id = projection.payload["round_id"]
        token, review = interrupt.claim_folder_access_presentation(request_id)
        review = interrupt.stage_folder_selection(
            request_id, token, folders, expected_revision=review.revision
        )
        assert interrupt.resolve_folder_access(
            FolderAccessDecision(
                request_id, review.attempt_id, review.revision, "allow_search"
            ),
            presentation_token=token,
        )
        return True

    host.controller.set_pending_decision = approve
    interrupt.set_view_visible(True)
    host.controller.mcp_approval_timeout_seconds = lambda: 5.0
    host.controller.provider_gateway = gateway
    host.bridge._gateway = gateway
    task = asyncio.create_task(
        host.controller.submit_draft("Review supplier records", session_id=session.id)
    )
    host.tasks.append(task)
    return task


def _write_footprint(folder, file):
    chain = capture_directory_chain(folder)
    return WorktreeFootprint(writes=(WorktreeScope(file.resolve(), False, chain),))


@pytest.mark.parametrize("writer", ["notes.txt", "sidecar.txt"])
async def test_match_read_only_conflicts_with_writes_to_its_file(
    external_read_case, writer
):
    case = external_read_case
    folder = case.candidate.parent
    (folder / "sidecar.txt").write_text("other fixture")
    chain = capture_directory_chain(folder)
    (match,) = scan_external_files(chain, query="notes", mode="name").matches
    route = ProviderRoute.capture("llama_cpp", "m", "https://provider.example/v1")
    policy = SimpleNamespace(get_kill_switch=lambda: False)
    provider = SimpleNamespace(
        hub_tool_for=lambda name: SimpleNamespace(name=name, server_key="fixture"),
        external_read_policy_tool=lambda: SimpleNamespace(
            name="fs_read", server_key="fixture"
        ),
        _resolve_state=lambda _hub: SimpleNamespace(state="allow"),
    )
    async with _live_turn(case) as turn:
        attachment = external.ConsoleExternalFiles(
            turn,
            case.host.registry,
            policy,
            lambda _tool: ToolPolicyVerdict(True, False, None),
        )
        attachment.route.current = route
        attachment.access = SimpleNamespace(
            grant=ExternalFolderGrant("fixture", turn.workspace, route, (chain,))
        )
        attachment.matches["observed-match"] = (chain, match)

        def invoke():
            operation = turn.owner.reserve_tool()
            try:
                with (
                    turn.owner.activate(),
                    use_run_actor(CurrentRunActor("primary", turn.owner.run_id, None)),
                ):
                    return attachment.invoke(
                        provider,
                        READ_EXTERNAL_MATCH,
                        {"match_id": "observed-match"},
                    )
            finally:
                operation.finish()

        with case.host.runtime.worktree_activity.prelaunch(
            footprint=_write_footprint(folder, folder / writer)
        ) as claim:
            assert claim is not None
            result = await asyncio.to_thread(invoke)
    if writer == "notes.txt":
        assert result.error == "Workspace activity is busy; retry after it finishes."
    else:
        assert result.ok and "SPRING REVIEW" in result.content


@pytest.mark.parametrize("reason", ["match_limit", "time_limit"])
async def test_multiroot_search_stops_at_the_actual_limit_after_a_warning(
    native_ordinary_host, monkeypatch, reason
):
    host = native_ordinary_host
    first, second, third = (host.root / name for name in ("first", "second", "third"))
    for root in (first, second, third):
        root.mkdir()
    (first / "warning.bin").write_bytes(b"\x00unsupported formats")
    (second / "second.txt").write_text("supplier matches here")
    (third / "third.txt").write_text("supplier matches here too")
    monkeypatch.setattr(
        external, "DEFAULT_EXTERNAL_READ_BUDGET", ExternalReadBudget(matches=1)
    )
    scanned = []
    native_scan = external.scan_external_files

    def record_scan(chain, **kwargs):
        scanned.append(chain.canonical_root)
        if reason == "time_limit" and chain.canonical_root == second.resolve():
            raise workspace_tool_executor.WorkspaceToolExecutionError(
                "worker_timed_out"
            )
        return native_scan(chain, **kwargs)

    monkeypatch.setattr(external, "scan_external_files", record_scan)
    gateway = _SearchGateway()
    task = _submit_search(host, gateway, (first, second, third))
    assert (await asyncio.wait_for(task, 30)).accepted
    last_request = str(gateway.payloads[-1])
    assert f'"partial_reason": "{reason}"' in last_request
    assert ("second.txt" in last_request) is (reason == "match_limit")
    assert scanned == [first.resolve(), second.resolve()]


async def test_unproven_native_search_retains_the_worker_and_finite_read_claim(
    native_ordinary_host, monkeypatch
):
    from tldw_chatbook.Agents import agent_request_execution
    from tldw_chatbook.Agents.execution_capacity import holds_unproven_custody

    host = native_ordinary_host
    folder = host.root / "retained"
    folder.mkdir()
    source = folder / "supplier.txt"
    source.write_text("supplier result withheld until cleanup proof")
    native_invoke = agent_request_execution.make_invoke_tool

    def invoke_without_timeout(service, config, *args, **kwargs):
        # Console settings translate 0 into a deadline. Exercise the runtime
        # dispatch with an actual zero timeout.
        budget = replace(config.budget, max_tool_call_seconds=0)
        return native_invoke(service, replace(config, budget=budget), *args, **kwargs)

    monkeypatch.setattr(
        agent_request_execution, "make_invoke_tool", invoke_without_timeout
    )
    activity = host.runtime.worktree_activity
    reserve_read_scope = activity.reserve_read_scope
    read_scopes, retired_scopes = [], []

    @contextmanager
    def observe_read_scope(**kwargs):
        with reserve_read_scope(**kwargs) as admitted:
            if admitted:
                read_scopes.extend(kwargs["reads"])
            try:
                yield admitted
            finally:
                if admitted:
                    retired_scopes.extend(kwargs["reads"])

    monkeypatch.setattr(activity, "reserve_read_scope", observe_read_scope)

    def custody_threads():
        return [
            thread for thread in threading.enumerate() if holds_unproven_custody(thread)
        ]

    native_settle = workspace_tool_executor._settle_process_blocking
    reaped = []

    def lose_proof_after_reaping(tree, process, deadline):
        assert native_settle(tree, process, deadline)
        if process.args[-1] == "tldw_chatbook.Tools.external_file_scan":
            assert process.returncode == 0
            reaped.append(weakref.ref(process))
            return False
        return True

    monkeypatch.setattr(
        workspace_tool_executor, "_settle_process_blocking", lose_proof_after_reaping
    )
    gateway = _SearchGateway()
    capacity = host.runtime.execution_capacity
    try:
        task = _submit_search(host, gateway, (folder,))
        assert (await asyncio.wait_for(task, 15)).accepted
        assert len(reaped) == 1
        assert "supplier result withheld" not in str(gateway.payloads[-1])
        (retention,) = capacity.retained()
        assert retention.label == "search_external_files"
        assert capacity.snapshot().tool_workers == 1
        assert capacity.snapshot().stopping_tool_workers == 1
        await until(custody_threads)
        (worker,) = custody_threads()
        assert worker.daemon
        assert retention.abandon()
        assert capacity.snapshot().tool_workers == 0
        assert capacity.retained() == (retention,)
        assert worker.is_alive() and reaped[0]() is not None
        assert [(scope.path, scope.subtree) for scope in read_scopes] == [
            (folder.resolve(), True)
        ]
        assert not retired_scopes
        with activity.prelaunch(footprint=_write_footprint(folder, source)) as claim:
            assert claim is None
    finally:
        workers = custody_threads()
        for retention in capacity.retained():
            # The injected refusal followed a real reap. Release the test hold.
            retention.prove()
        for thread in workers:
            await asyncio.to_thread(thread.join, 5)
