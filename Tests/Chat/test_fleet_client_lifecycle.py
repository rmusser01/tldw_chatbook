"""Pool ownership through real primary and surviving-child lifelines."""

import asyncio
import threading

import httpx
import pytest

from Tests.Agents.conftest import pin_agent_settings
from Tests.Chat.test_console_agent_bridge import (
    _await_event,
    _bridge_with_gateway,
    _CrossTurnGateway,
    _join_fleet_threads,
    _run,
)
from tldw_chatbook.Chat import console_agent_bridge
from tldw_chatbook.Chat.console_agent_bridge import _ModelCallLifeline
from tldw_chatbook.Chat.console_provider_gateway import ConsoleProviderGateway


@pytest.fixture
def owned_workspace_registry(monkeypatch):
    """The real bridge initializes a process-wide workspace DB on its caller."""
    from tldw_chatbook.Tools import workspace_file_roots

    monkeypatch.setattr(workspace_file_roots, "_default_registry_instance", None)
    yield
    registry = workspace_file_roots._default_registry_instance
    if registry is not None:
        registry.db.close()


@pytest.mark.parametrize("injected", [False, True])
@pytest.mark.bootstrap_profile
@pytest.mark.usefixtures("owned_workspace_registry")
def test_surviving_child_releases_its_pool_only_when_its_lifeline_ends(
    tmp_path, monkeypatch, injected
):
    pin_agent_settings(monkeypatch, subagents_outlive_turn=True)
    release_child = threading.Event()
    source = _CrossTurnGateway(release_child)
    external_client = httpx.AsyncClient() if injected else None
    gateway = ConsoleProviderGateway(http_client=external_client)
    clients = {}

    async def stream(resolution, messages, **kwargs):
        loop = asyncio.get_running_loop()
        clients[loop] = gateway._active_http_client()
        async for chunk in source.stream_chat(resolution, messages, **kwargs):
            yield chunk

    monkeypatch.setattr(gateway, "stream_chat", stream)
    bridge, db, store, session, aid = _bridge_with_gateway(tmp_path, gateway)
    try:
        outcome = _run(bridge, store, session, aid)
        assert outcome.status == "done"
        parent_loop = source.parent_loops[0]
        child_loop = source.child_loops[0]
        assert parent_loop.is_closed()
        assert not child_loop.is_closed()
        child_client = clients[child_loop]
        assert not child_client.is_closed
        # App teardown must not close a pool underneath the surviving call.
        asyncio.run(gateway.aclose())
        assert not child_client.is_closed
        release_child.set()
        _join_fleet_threads(timeout=10)
        child_rows = [
            r for r in db.list_runs("conv-1") if r["agent_kind"] == "subagent"
        ]
        assert len(child_rows) == 1
        assert child_rows[0]["result"] == "child answer after the turn"
        assert child_loop.is_closed()
        if injected:
            assert child_client is external_client
            assert not external_client.is_closed
        else:
            assert child_client.is_closed, "child pool outlived its owning lifeline"
            assert clients[parent_loop].is_closed, "primary pool also needs cleanup"
            assert not gateway._loop_clients
    finally:
        release_child.set()
        _join_fleet_threads(timeout=10)
        # Real clients above have no network I/O; the failing baseline still
        # needs explicit test cleanup after its closed loops strand the pools.
        for client in set(clients.values()):
            if not client.is_closed:
                asyncio.run(client.aclose())
        bridge.close_all_progress()
        store.end_app_runtime()
        db.close()


def test_lifeline_drains_cancelled_request_before_closing_pool_once():
    gateway = ConsoleProviderGateway()
    entered = threading.Event()
    order = []
    clients = []

    async def request():
        clients.append(gateway._active_http_client())
        entered.set()
        try:
            await asyncio.Future()
        finally:
            await asyncio.sleep(0)
            order.append("request settled")

    async def cleanup():
        assert asyncio.get_running_loop() is lifeline.loop
        assert order == ["request settled"]
        await gateway.aclose_current_loop()
        order.append("pool closed")

    lifeline = _ModelCallLifeline("test-drain", close_current_loop=cleanup)
    lifeline.start()
    try:
        asyncio.run_coroutine_threadsafe(request(), lifeline.loop)
        assert entered.wait(2)
    finally:
        lifeline.shutdown()
    lifeline.shutdown()
    assert order == ["request settled", "pool closed"]
    assert clients[0].is_closed
    assert lifeline.loop.is_closed()
    assert not gateway._loop_clients


def test_slow_cleanup_keeps_owning_loop_alive_then_closes_it(monkeypatch):
    gateway = ConsoleProviderGateway()
    release = threading.Event()
    entered = threading.Event()
    monkeypatch.setattr(console_agent_bridge, "_LOOP_THREAD_JOIN_SECONDS", 0.05)

    async def cleanup():
        entered.set()
        assert await _await_event(release, 3)
        await gateway.aclose_current_loop()

    async def touch():
        return gateway._active_http_client()

    lifeline = _ModelCallLifeline("test-delayed-close", close_current_loop=cleanup)
    lifeline.start()
    client = asyncio.run_coroutine_threadsafe(touch(), lifeline.loop).result(2)
    try:
        lifeline.shutdown()
        assert entered.wait(2)
        assert not client.is_closed
        assert not lifeline.loop.is_closed()
        # Repeated shutdown must not stop the loop while it runs cleanup.
        lifeline.shutdown()
    finally:
        release.set()
        lifeline._thread.join(3)
    assert client.is_closed
    assert lifeline.loop.is_closed()
    assert not gateway._loop_clients


def test_cleanup_failure_still_closes_the_lifeline():
    async def cleanup():
        raise RuntimeError("test cleanup failure")

    lifeline = _ModelCallLifeline("test-failed-cleanup", close_current_loop=cleanup)
    lifeline.start()
    lifeline.shutdown()
    assert lifeline.loop.is_closed()
    assert not lifeline._thread.is_alive()


def test_pool_is_closed_before_the_driver_loop_stops(monkeypatch):
    gateway = ConsoleProviderGateway()
    lifeline = _ModelCallLifeline(
        "test-no-idle-window", close_current_loop=gateway.aclose_current_loop
    )
    stopped_with_closed_pool = []
    run_forever = lifeline.loop.run_forever

    def observe_stop():
        run_forever()
        stopped_with_closed_pool.append(client.is_closed)

    async def touch():
        return gateway._active_http_client()

    monkeypatch.setattr(lifeline.loop, "run_forever", observe_stop)
    lifeline.start()
    client = asyncio.run_coroutine_threadsafe(touch(), lifeline.loop).result(2)
    lifeline.shutdown()
    assert stopped_with_closed_pool and all(stopped_with_closed_pool), (
        "an idle-loop window lets app teardown steal the client's cleanup"
    )


def test_failed_thread_start_closes_loop_without_calling_cleanup(monkeypatch):
    called = []

    async def cleanup():
        called.append(True)

    lifeline = _ModelCallLifeline("test-failed-start", close_current_loop=cleanup)

    def fail_start():
        raise RuntimeError("thread exhausted")

    monkeypatch.setattr(lifeline._thread, "start", fail_start)
    with pytest.raises(RuntimeError, match="thread exhausted"):
        lifeline.start()
    lifeline.shutdown()
    lifeline.shutdown()
    assert lifeline.loop.is_closed()
    assert called == []


@pytest.mark.bootstrap_profile
@pytest.mark.usefixtures("owned_workspace_registry")
@pytest.mark.loopback_network
@pytest.mark.parametrize("reused", [False, True], ids=["dedicated", "app-owned"])
def test_app_worker_reuses_primary_thread_loop_and_http_pool_until_dispose(
    tmp_path, monkeypatch, reused
):
    import ssl
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    from Tests.Chat.test_provider_tls_failures import _self_signed_context
    from tldw_chatbook.Utils import tls_trust

    peers = []

    class Origin(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self):
            peers.append(self.client_address)
            self.send_response(200)
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"ok")

        def log_message(self, *_):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Origin)
    server.socket = _self_signed_context(tmp_path).wrap_socket(
        server.socket, server_side=True
    )
    client_trust = ssl.create_default_context(cafile=str(tmp_path / "cert.pem"))
    monkeypatch.setattr(tls_trust, "httpx_verify", lambda: client_trust)
    serving = threading.Thread(target=server.serve_forever, daemon=True)
    serving.start()
    gateway = ConsoleProviderGateway()
    seen = []

    async def stream(resolution, messages, **kwargs):
        client = gateway._active_http_client()
        seen.append((threading.current_thread(), asyncio.get_running_loop(), client))
        response = await client.get(f"https://127.0.0.1:{server.server_port}/")
        assert response.text == "ok"
        yield "first answer" if len(seen) == 1 else "second answer"

    monkeypatch.setattr(gateway, "stream_chat", stream)
    bridge, db, store, session, aid = _bridge_with_gateway(
        tmp_path, gateway, persistent_workers=reused
    )
    try:
        for _ in range(2):
            outcome = _run(bridge, store, session, aid)
            assert outcome.status == "done", [
                (step.kind, step.result, step.summary) for step in outcome.steps
            ]
        assert len(seen) == len(peers) == 2
        assert (peers[0] == peers[1]) is reused
        for first, second in zip(*seen, strict=True):
            assert (first is second) is reused
        thread, loop, client = seen[0]
        assert thread.is_alive() is reused and loop.is_running() is reused
        assert client.is_closed is not reused
        assert not bridge.runtime_capacity.snapshot().executions
    finally:
        bridge.close_all_progress()
        server.shutdown()
        server.server_close()
        serving.join(2)
        store.end_app_runtime()
        db.close()
    assert not thread.is_alive() and loop.is_closed() and client.is_closed


@pytest.mark.bootstrap_profile
@pytest.mark.usefixtures("owned_workspace_registry")
def test_busy_model_worker_is_never_admitted_to_a_later_turn(tmp_path, monkeypatch):
    gateway = ConsoleProviderGateway()
    seen = []
    blocked, release = threading.Event(), threading.Event()

    def unfinished():
        blocked.set()
        release.wait(8)

    async def stream(resolution, messages, **kwargs):
        loop = asyncio.get_running_loop()
        seen.append((loop, gateway._active_http_client()))
        if len(seen) == 1:
            loop.run_in_executor(None, unfinished)
            assert blocked.wait(2)
        yield "answer"

    monkeypatch.setattr(gateway, "stream_chat", stream)
    monkeypatch.setattr(console_agent_bridge, "_LOOP_THREAD_JOIN_SECONDS", 0.03)
    bridge, db, store, session, aid = _bridge_with_gateway(
        tmp_path, gateway, persistent_workers=True
    )
    try:
        assert _run(bridge, store, session, aid).status == "done"
        assert bridge.runtime_capacity.snapshot().executions
        assert _run(bridge, store, session, aid).status == "done"
        assert seen[0][0] is not seen[1][0] and seen[0][1] is not seen[1][1]
    finally:
        release.set()
        bridge.close_all_progress()
        store.end_app_runtime()
        db.close()
    for loop, _client in seen:
        for _ in range(100):
            if loop.is_closed():
                break
            threading.Event().wait(0.02)
        assert loop.is_closed()


@pytest.mark.parametrize("pending", ["timer", "fd"])
def test_model_worker_with_a_prior_calls_callback_is_retired(pending):
    import socket
    from tldw_chatbook.Agents.execution_capacity import RuntimeCapacity, WorkOrigin
    from tldw_chatbook.Chat.console_model_workers import ModelWorkers

    capacity = RuntimeCapacity()
    owner = capacity.begin_execution(origin=WorkOrigin.MANUAL, conversation_id="one")
    workers = ModelWorkers(ConsoleProviderGateway())
    worker = workers.checkout(owner)
    reader, writer = socket.socketpair()
    fired = threading.Event()

    async def schedule():
        if pending == "timer":
            worker.loop.call_later(120, fired.set)
        else:
            worker.loop.add_reader(reader, fired.set)

    try:
        try:
            asyncio.run_coroutine_threadsafe(schedule(), worker.loop).result(3)
        except NotImplementedError:
            pytest.skip("the proactor loop has no external file-descriptor callbacks")
        workers.release(worker)
        assert worker.loop.is_closed()
        assert not fired.is_set()
    finally:
        workers.close()
        worker.shutdown()
        owner.finish_root()
        reader.close()
        writer.close()
