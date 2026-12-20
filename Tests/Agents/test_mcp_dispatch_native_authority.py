"""The normal Console MCP bridge keeps its accepted automatic-work check live."""

import asyncio
import contextlib
import inspect
import sys
import threading
import time

import pytest

from Tests.agent_runs_owner import owned_agent_runs_db
from Tests.Agents.test_mcp_tool_provider import (
    FakeMCPService,
    _catalog_record,
    _tool_dict,
)
from Tests.DB.test_automatic_wake_attempts import chain, claim, survivor
from tldw_chatbook.Agents.automatic_work_runtime import AutomaticWorkContext
from tldw_chatbook.Agents.mcp_tool_provider import MCPToolProvider
from tldw_chatbook.Agents.tool_catalog import ToolCatalogRegistry
from tldw_chatbook.DB.base_db import operation_owned_connection
from tldw_chatbook.MCP.permission_store import EffectiveToolState

pytestmark = [pytest.mark.bootstrap_profile, pytest.mark.requires_cleanup]


@pytest.mark.asyncio
async def test_accepted_mcp_bridge_keeps_real_ledger_reads_off_client_loop(tmp_path):
    reads, transports = [], []

    class LoopService(FakeMCPService):
        async def execute_hub_tool(self, *args, **kwargs):
            transports.append(threading.get_ident())
            return await super().execute_hub_tool(*args, **kwargs)

    db = owned_agent_runs_db(tmp_path / "runs.sqlite", client_id="mcp-automatic-work")
    try:
        chain_id = chain(db)
        claim(db, chain_id, [survivor(db, chain_id)])
        assert db.automatic_work.accept_wake("attempt", owner_id="owner")
        context = AutomaticWorkContext(db.automatic_work, chain_id, "owner", "attempt")
        context.mark_accepted()
        service = LoopService(
            catalog_records=[_catalog_record("srv", [_tool_dict("inspect")])],
            default_state=EffectiveToolState(state="allow", origin="global_default"),
        )
        provider = MCPToolProvider(
            service=service, main_loop=asyncio.get_running_loop()
        )
        await provider.compose_catalog()
        registry = ToolCatalogRegistry()
        registry.register_provider(provider)
        name = provider.list_catalog()[0].name

        def invoke():
            with operation_owned_connection(db), context.scope():
                return registry.invoke_by_name(name, {})

        def observe(frame, event, _arg):
            if (
                event == "call"
                and frame.f_code is AutomaticWorkContext._read_attempt.__code__
            ):
                reads.append(threading.get_ident())

        original, all_threads = sys.getprofile(), threading.getprofile()
        owner = threading.get_ident()
        try:
            threading.setprofile_all_threads(observe)
            result = await asyncio.to_thread(invoke)
        finally:
            threading.setprofile_all_threads(all_threads)
            sys.setprofile(original)
        assert result.ok, result.error
        assert transports == [owner]
        assert reads and owner not in reads, (
            "MCP admission read its ledger on the client loop"
        )
    finally:
        db.close()


@pytest.mark.asyncio
async def test_restricted_bridge_keeps_native_agent_admission_off_live_policy_loop():
    from tldw_chatbook.Agents.activation import _guard
    from tldw_chatbook.Agents.mcp_tool_provider import (
        MCPInvocationPolicy,
        restrict_mcp_invocation,
    )

    service = FakeMCPService(
        catalog_records=[_catalog_record("srv", [_tool_dict("inspect")])],
        default_state=EffectiveToolState(state="allow", origin="global_default"),
    )
    provider = MCPToolProvider(service=service, main_loop=asyncio.get_running_loop())
    await provider.compose_catalog()
    registry = ToolCatalogRegistry()
    registry.register_provider(provider)
    name = provider.list_catalog()[0].name
    authority_reads, policy_checks = [], []
    native_scope = inspect.unwrap(_guard.execution).__code__

    def current():
        policy_checks.append(threading.get_ident())
        return True

    def invoke():
        policy = MCPInvocationPolicy(
            current=current,
            deadline=time.monotonic() + 15,
            cancel_event=threading.Event(),
            allow_approval=True,
            wait_scope=lambda _kind: contextlib.nullcontext(),
        )
        with restrict_mcp_invocation(policy):
            return registry.invoke_by_name(name, {})

    def observe(frame, event, _arg):
        if (
            event == "call"
            and frame.f_code is native_scope
            and frame.f_locals["self"] is _guard
        ):
            authority_reads.append(threading.get_ident())

    owner = threading.get_ident()
    prior, all_threads = sys.getprofile(), threading.getprofile()
    try:
        threading.setprofile_all_threads(observe)
        result = await asyncio.to_thread(invoke)
    finally:
        threading.setprofile_all_threads(all_threads)
        sys.setprofile(prior)
    assert result.ok, result.error
    assert owner in policy_checks
    assert authority_reads and owner not in authority_reads


def hold_last_tool_review(monkeypatch, session):
    """Block the real session's request review after native entry but before the wire."""
    from tldw_chatbook.MCP import activation

    original = activation.execution
    arrived, release = threading.Event(), threading.Event()
    admissions = 0

    @contextlib.contextmanager
    def hold_request_review(owner, **kwargs):
        nonlocal admissions
        with original(owner, **kwargs):
            if owner is session:
                admissions += 1
                if admissions == 2:
                    arrived.set()
                    assert release.wait(10)
            yield

    monkeypatch.setattr(activation, "execution", hold_request_review)
    return arrived, release


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["hook", "session", "automatic"])
async def test_last_native_review_cannot_send_after_revocation(
    tmp_path, monkeypatch, change
):
    from Tests.MCP.test_typed_tool_results import (
        controlled_service,
        controlled_stdio_client,
    )
    from tldw_chatbook.Agents.mcp_tool_provider import (
        MCPInvocationPolicy,
        restrict_mcp_invocation,
    )

    async with (
        controlled_stdio_client(tmp_path) as client,
        contextlib.AsyncExitStack() as cleanup,
    ):
        service = await controlled_service(tmp_path, client)
        session = client.sessions["fixture"]
        arrived, release = hold_last_tool_review(monkeypatch, session)
        revoked = threading.Event()
        policy = MCPInvocationPolicy(
            current=lambda: not revoked.is_set(),
            deadline=time.monotonic() + 15,
            cancel_event=threading.Event(),
            allow_approval=False,
            wait_scope=lambda _kind: contextlib.nullcontext(),
        )

        async def invoke():
            return await service.execute_hub_tool_result("local:fixture", "fixture", {})

        if change == "automatic":
            db = owned_agent_runs_db(tmp_path / "wake.sqlite", client_id="mcp-wire-test")
            cleanup.callback(db.close)
            chain_id = chain(db)
            claim(db, chain_id, [survivor(db, chain_id)])
            assert db.automatic_work.accept_wake("attempt", owner_id="owner")
            work = AutomaticWorkContext(db.automatic_work, chain_id, "owner", "attempt")
            work.mark_accepted()
            provider = MCPToolProvider(
                service=service,
                main_loop=asyncio.get_running_loop(),
                approval_callback=lambda calls: {
                    call.llm_name: "approve_once" for call in calls
                },
            )
            await provider.compose_catalog()
            registry = ToolCatalogRegistry()
            registry.register_provider(provider)
            name = provider.list_catalog()[0].name

            def dispatch():
                with operation_owned_connection(db), work.scope():
                    return registry.invoke_by_name(name, {})

            async def invoke():
                return await asyncio.to_thread(dispatch)

        try:
            with (
                contextlib.nullcontext()
                if change == "automatic"
                else restrict_mcp_invocation(policy)
            ):
                task = asyncio.create_task(invoke())
                assert await asyncio.to_thread(arrived.wait, 5), (
                    task.result() if task.done() else "review pending"
                )
                if change == "hook":
                    revoked.set()
                elif change == "automatic":
                    db.automatic_work.pause(chain_id, "operator_pause")
                else:
                    client.sessions["fixture"] = object()
                release.set()
                result = await task
        finally:
            release.set()
            client.sessions["fixture"] = session
        counter = await client.call_tool_result("fixture", "fixture", {"counter": True})
        assert counter.content[0]["text"] == "1", (
            "the peer received the revoked tool call"
        )
        assert result.dispatch_state == "not_started"


@pytest.mark.asyncio
async def test_http_hook_revoked_after_last_review_sends_no_request(
    tmp_path, monkeypatch
):
    from Tests.Agents.test_hooks_v2_mcp_execution import http_hook_service
    from tldw_chatbook.Agents.mcp_tool_provider import (
        MCPInvocationPolicy,
        restrict_mcp_invocation,
    )

    async with http_hook_service(tmp_path, monkeypatch) as (service, client, messages):
        arrived, release = hold_last_tool_review(
            monkeypatch, client.sessions["fixture"]
        )
        cancelled = threading.Event()
        policy = MCPInvocationPolicy(
            current=lambda: True,
            deadline=time.monotonic() + 15,
            cancel_event=cancelled,
            allow_approval=False,
            wait_scope=lambda _: contextlib.nullcontext(),
        )
        with restrict_mcp_invocation(policy):
            task = asyncio.create_task(
                service.execute_hub_tool_result("local:fixture", "fixture", {})
            )
            try:
                assert await asyncio.to_thread(arrived.wait, 5)
                cancelled.set()
            finally:
                release.set()
            result = await task
        assert result.dispatch_state == "not_started"
        assert all(message.get("method") != "tools/call" for message in messages)
