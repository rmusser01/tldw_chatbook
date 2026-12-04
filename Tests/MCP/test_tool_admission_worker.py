"""Native admission, governance and audit in an actual tool call (TASK-33274)."""

import asyncio
import inspect
import sys
import threading
from contextlib import contextmanager
from contextvars import copy_context

import pytest

from Tests.MCP.test_typed_tool_results import (
    controlled_service,
    controlled_stdio_client,
)
from tldw_chatbook.MCP import activation, recovery_activation
from tldw_chatbook.MCP.execution_log import MCPExecutionLog
from tldw_chatbook.MCP.local_control_service import MCPGovernanceDenied
from tldw_chatbook.MCP.local_store import LocalMCPStore
from tldw_chatbook.MCP.tool_results import MCPDispatchObservation, observe_dispatch

pytestmark = [
    pytest.mark.asyncio,
    pytest.mark.bootstrap_profile,
    pytest.mark.requires_cleanup,
]


@contextmanager
def record_threads(*functions):
    calls = {inspect.unwrap(fn).__code__: [] for fn in functions}

    def trace(frame, event, arg):
        if event == "call" and frame.f_code in calls:
            calls[frame.f_code].append(threading.get_ident())

    previous, new_threads = sys.getprofile(), threading.getprofile()
    try:
        threading.setprofile_all_threads(trace)
        yield calls
    finally:
        threading.setprofile_all_threads(new_threads)
        sys.setprofile(previous)


async def test_native_stdio_admission_and_audit_leave_transport_loop_responsive(
    tmp_path, monkeypatch
):
    async with controlled_stdio_client(tmp_path) as client:
        service = await controlled_service(tmp_path, client)
        session = client.sessions["fixture"]
        loop = asyncio.get_running_loop()
        loop_thread = threading.get_ident()
        review = recovery_activation.allowed
        responsive = []
        admission_threads = []

        def observed_review(*args, **kwargs):
            if not admission_threads:
                heartbeat = threading.Event()
                loop.call_soon_threadsafe(heartbeat.set)
                responsive.append(heartbeat.wait(0.5))
            admission_threads.append(threading.get_ident())
            return review(*args, **kwargs)

        monkeypatch.setattr(recovery_activation, "allowed", observed_review)
        native_calls = (LocalMCPStore.get_profile, MCPExecutionLog.append)
        wire = session.request
        with record_threads(*native_calls, wire) as calls:
            result = await service.execute_hub_tool_result(
                "local:fixture", "fixture", {"counter": True}
            )
        assert result.content[0]["text"] == "1"
        assert service.execution_log.read_recent()[0]["status"] == "success"
        assert responsive == [True]
        assert admission_threads and loop_thread not in admission_threads
        for fn in native_calls:
            observed = calls[inspect.unwrap(fn).__code__]
            assert observed and loop_thread not in observed
        assert set(calls[inspect.unwrap(wire).__code__]) == {loop_thread}


@pytest.mark.parametrize("decision", ["ask", "deny"])
async def test_native_governance_refusal_is_off_loop_and_audited_once(
    tmp_path, decision
):
    async with controlled_stdio_client(tmp_path) as client:
        service = await controlled_service(tmp_path, client)
        local = service.local_service
        local.save_governance_rule(
            {
                "rule_id": "tool-gate",
                "capability_id": "mcp.runtime.trigger.local",
                "decision": decision,
            }
        )
        observation = MCPDispatchObservation()
        checks = [
            LocalMCPStore.list_governance_rules,
            LocalMCPStore.record_runtime_activity,
            MCPExecutionLog.append,
        ]
        if decision == "ask":
            checks.append(LocalMCPStore.save_approval_request)
        with observe_dispatch(observation), record_threads(*checks) as calls:
            with pytest.raises(MCPGovernanceDenied):
                await service.execute_hub_tool("builtin:local", "fixture", {})
        assert observation.state == "not_started"
        assert len(local.store.list_approval_requests()) == int(decision == "ask")
        assert [row["status"] for row in service.execution_log.read_recent()] == [
            "blocked"
        ]
        assert all(
            threads and threading.get_ident() not in threads
            for threads in calls.values()
        )


async def test_cancel_during_native_admission_drains_before_return(
    tmp_path, monkeypatch
):
    async with controlled_stdio_client(tmp_path) as client:
        service = await controlled_service(tmp_path, client)
        started, release = threading.Event(), threading.Event()
        entered, exited, leases = [], [], []
        review = recovery_activation.allowed
        loop = asyncio.get_running_loop()

        def held_review(*args, **kwargs):
            entered.append(threading.get_ident())
            leases.extend(kwargs["retained"].values())
            started.set()
            if not release.wait(2):
                raise RuntimeError("loop did not deliver cancellation during admission")
            try:
                return review(*args, **kwargs)
            finally:
                exited.append(threading.get_ident())

        monkeypatch.setattr(recovery_activation, "allowed", held_review)
        task = loop.create_task(
            service.execute_hub_tool_result(
                "local:fixture", "fixture", {"counter": True}
            )
        )
        try:
            assert await asyncio.to_thread(started.wait, 1)
            task.cancel()
            await asyncio.sleep(0)
            task.cancel()
            await asyncio.sleep(0)
            assert not task.done()
        finally:
            release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert entered == exited and threading.get_ident() not in entered
        from tldw_chatbook.Backup_Recovery.storage_admission import _live_leases

        assert leases and all(lease not in _live_leases for lease in leases)
        assert service.execution_log.read_recent() == []
        monkeypatch.setattr(recovery_activation, "allowed", review)
        next_result = await service.execute_hub_tool_result(
            "local:fixture", "fixture", {"counter": True}
        )
        assert next_result.content[0]["text"] == "1"


async def test_task_scopes_refuse_copies_and_reuse_only_the_idle_thread(tmp_path):

    async with controlled_stdio_client(tmp_path) as client:
        service = await controlled_service(tmp_path, client)
        native_threads = []
        states = []

        @activation.tool_guarded
        async def observe(service):
            def record():
                native_threads.append(threading.current_thread())
                states.append(activation._guard.context.get())

            await activation.tool_io(record)
            return copy_context()

        @activation.tool_guarded
        async def parent(service):
            inherited = asyncio.create_task(observe(service))
            with pytest.raises(activation.MCPActivationRequired):
                await inherited
            with activation.tool_worker_isolation():
                await asyncio.create_task(observe(service))
            return await observe(service)

        saved = await parent(service)
        with pytest.raises(activation.MCPActivationRequired):
            await asyncio.create_task(observe(service), context=saved)
        await observe(service)
        assert len(native_threads) == 3
        assert native_threads[0] is not native_threads[1]
        assert native_threads[1] is native_threads[2]
        assert all(not state.live for state in states)


async def test_hook_source_observations_belong_to_the_issuing_task(tmp_path):
    from tldw_chatbook.Agents import activation as agents

    source = ("db.agent_runs", tmp_path / "original.sqlite")

    def admit():
        return agents.execution(sources=(source,))

    with agents._guard.worker_isolation():
        async with activation.tool_io_scope(admit, bindings=(agents._guard.context,)):
            observed = await activation.tool_io(agents.captured_sources, None)
            assert source in observed
            assert source not in agents.captured_sources(None)
            assert not agents.sources_changed(observed)
            assert agents.sources_changed(tuple(item for item in observed if item != source))

            async def compare_on_child():
                return agents.sources_changed(observed)

            assert await asyncio.create_task(compare_on_child())
            retained = copy_context()
        assert agents.sources_changed(observed)
        assert retained.run(agents.sources_changed, observed)


async def test_concurrent_ask_calls_share_one_pending_approval(tmp_path):
    async with controlled_stdio_client(tmp_path) as client:
        service = await controlled_service(tmp_path, client)
        service.local_service.save_governance_rule(
            {
                "rule_id": "ask-once",
                "capability_id": "mcp.runtime.trigger.local",
                "decision": "ask",
            }
        )
        calls = [
            service.execute_hub_tool("builtin:local", "fixture", {}) for _ in range(3)
        ]
        outcomes = await asyncio.gather(*calls, return_exceptions=True)
        assert all(isinstance(error, MCPGovernanceDenied) for error in outcomes)
        assert len(service.local_service.store.list_approval_requests()) == 1
        assert [row["status"] for row in service.execution_log.read_recent()] == [
            "blocked"
        ] * 3


async def test_injected_governance_callback_keeps_transport_loop_affinity(
    tmp_path, monkeypatch
):
    async with controlled_stdio_client(tmp_path) as client:
        service = await controlled_service(tmp_path, client)
        local = service.local_service
        called = []
        loop = asyncio.get_running_loop()

        def deny(action_name, payload):
            called.append(asyncio.get_running_loop())
            raise MCPGovernanceDenied("injected policy")

        monkeypatch.setattr(local, "_require_runtime_governance_allowed", deny)
        with pytest.raises(MCPGovernanceDenied, match="injected policy"):
            await service.execute_hub_tool("builtin:local", "fixture")
        assert called == [loop]
        assert service.execution_log.read_recent()[0]["status"] == "blocked"



async def test_enqueue_then_raise_never_enters_abandoned_scope(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import contextmanager

    from tldw_chatbook.MCP.activation import tool_io, tool_io_scope

    events = []

    @contextmanager
    def native_scope():
        events.append("entry")
        try:
            yield
        finally:
            events.append("exit")

    submit = ThreadPoolExecutor.submit
    abandon_first = True

    def fail_after_enqueue(pool, *args, **kwargs):
        nonlocal abandon_first
        future = submit(pool, *args, **kwargs)
        if abandon_first:
            abandon_first = False
            raise RuntimeError("injected submission failure")
        return future

    monkeypatch.setattr(ThreadPoolExecutor, "submit", fail_after_enqueue)
    with pytest.raises(RuntimeError, match="injected submission failure"):
        async with tool_io_scope(native_scope):
            pytest.fail("unaccepted work executed")
    assert events == []
    async with tool_io_scope(native_scope):
        with pytest.raises(RuntimeError, match="StopIteration"):
            await tool_io(next, iter(()))
    assert events == ["entry", "exit"]
