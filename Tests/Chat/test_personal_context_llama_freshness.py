"""Genuine agent llama HTTP attempts must recheck their captured source."""

from __future__ import annotations

import asyncio
import json
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager, contextmanager, nullcontext
from datetime import timedelta

import httpx
import pytest

from Tests.Agents.test_personal_context_dispatch_records import (
    expiring_snapshot,
    make_private,
    pin_dispatch_clock,
)
from Tests.Agents.test_personal_context_purge_dispatch import agent, config, run
from Tests.Agents.test_personal_context_purge_dispatch import canonical as _canonical
from Tests.Agents.test_personal_context_purge_dispatch import (
    installation as _installation,
)
from Tests.Agents.test_personal_context_purge_dispatch import (
    private_settings as _private_settings,
)
from Tests.Agents.test_personal_context_purge_dispatch import (
    record_factory as _record_factory,
)
from Tests.Chat.test_automatic_provider_budget import context_for
from Tests.Chat.test_console_agent_bridge import _test_resolution
from Tests.DB.test_automatic_work_budget import _automatic_work_db  # noqa: F401
from Tests.fixtures.agent_dispatch_resources import owned_agent_databases  # noqa: F401
from Tests.Personal_Context.test_purge_bootstrap import commit_barrier
from tldw_chatbook.Agents.agent_models import RUN_DONE, RUN_ERROR
from tldw_chatbook.Chat.console_agent_bridge import (
    _ModelCallLifeline,
    _StreamingModelAdapter,
)
from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore, ConsoleMessageRole
from tldw_chatbook.Chat.console_provider_gateway import ConsoleProviderGateway
from tldw_chatbook.DB.base_db import operation_owned_connection
from tldw_chatbook.Personal_Context.context_service import (
    ProfileContextRequest,
    ProfileContextService,
)
from tldw_chatbook.Personal_Context.key_protector import ProfileLockedError
from tldw_chatbook.Personal_Context.lifecycle import PersonalContextLifecycle
from tldw_chatbook.Utils.sensitive_llm_logging import sensitive_llm_request

canonical = _canonical
installation = _installation
private_settings = _private_settings
record_factory = _record_factory
pytestmark = pytest.mark.bootstrap_profile


@pytest.fixture
def snapshot(canonical, monkeypatch):
    service = canonical[1]
    service.set_runtime_enabled(True)
    builder = ProfileContextService(service)
    failures = []

    def observe(operation):
        def call(*args, **kwargs):
            try:
                return operation(*args, **kwargs)
            except Exception as error:
                failures.append((type(error).__name__, str(error)))
                raise

        return call

    monkeypatch.setattr(
        service, "authorized_context_view", observe(service.authorized_context_view)
    )
    monkeypatch.setattr(
        builder, "_snapshot_from_view", observe(builder._snapshot_from_view)
    )
    captured = builder.build_snapshot(
        ProfileContextRequest(
            current_user_text="question", available_input_tokens=20000
        )
    )
    assert captured.serialized_block, failures
    assert captured.dispatch_reference is not None
    return captured


@pytest.fixture
def live_agent(tmp_path, canonical):
    @contextmanager
    def start(handle, *, streaming=True, automatic_db=None):
        client = httpx.AsyncClient(transport=httpx.MockTransport(handle))
        gateway = ConsoleProviderGateway(http_client=client)
        store = ConsoleChatStore()
        session = store.ensure_session()
        assistant = store.append_message(
            session.id, role=ConsoleMessageRole.ASSISTANT, content=""
        )
        cleanup, cleanup_failures = [], []

        async def close_current_loop():
            try:
                try:
                    await gateway.aclose_current_loop()
                except BaseException as error:
                    cleanup_failures.append(error)
                    raise
            finally:
                try:
                    if automatic_db is not None:
                        automatic_db.close()
                except BaseException as error:
                    cleanup_failures.append(error)
                    raise
                finally:
                    cleanup.append(True)

        lifeline = _ModelCallLifeline(
            "physical-admission-test", close_current_loop=close_current_loop
        )
        adapter = _StreamingModelAdapter(
            store=store,
            provider_gateway=gateway,
            resolution=_test_resolution(
                base_url="http://localhost:8080",
                model="local-model",
                streaming=streaming,
            ),
            assistant_message_id=assistant.id,
            loop=lifeline.loop,
            native_tools=False,
            should_cancel=lambda: False,
        )
        target = agent(tmp_path, adapter.chat_call, canonical[0])
        lifeline.start()
        try:
            yield target
        finally:
            lifeline.shutdown()
            try:
                assert not lifeline._thread.is_alive()
                assert cleanup == [True]
                assert cleanup_failures == []
            finally:
                asyncio.run(client.aclose())

    return start


def wait_for_agent_boundary(event, work):
    while not event.wait(0.01):
        if work.done():
            pytest.fail(f"agent ended before the held boundary: {work.result()}")


@pytest.mark.parametrize("offset_ms", [-1, 0, 1])
def test_actual_agent_llama_fallback_rechecks_selected_expiry(
    tmp_path, canonical, monkeypatch, offset_ms
):
    repository = canonical[0]
    captured, now, expires = expiring_snapshot(canonical)
    pin_dispatch_clock(monkeypatch, now)
    requests, closed = [], []

    class EmptyBody(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b"data: [DONE]\n\n"

        async def aclose(self):
            pin_dispatch_clock(monkeypatch, expires + timedelta(milliseconds=offset_ms))
            closed.append(True)

    def handle(request):
        payload = json.loads(request.content)
        requests.append(payload)
        if len(requests) == 1:
            return httpx.Response(200, stream=EmptyBody())
        assert closed == [True], "fallback contacted HTTP before first response closed"
        return httpx.Response(200, json={"choices": [{"message": {"content": "done"}}]})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handle))
    gateway = ConsoleProviderGateway(http_client=client)
    store = ConsoleChatStore()
    session = store.ensure_session()
    assistant = store.append_message(
        session.id, role=ConsoleMessageRole.ASSISTANT, content=""
    )
    lifeline = _ModelCallLifeline(
        "llama-freshness-test", close_current_loop=gateway.aclose_current_loop
    )
    adapter = _StreamingModelAdapter(
        store=store,
        provider_gateway=gateway,
        resolution=_test_resolution(
            base_url="http://localhost:8080", model="local-model", streaming=True
        ),
        assistant_message_id=assistant.id,
        loop=lifeline.loop,
        native_tools=False,
        should_cancel=lambda: False,
    )
    target = agent(tmp_path, adapter.chat_call, repository)
    lifeline.start()
    try:
        outcome = run(target, config(captured, model="local-model"))
        assert closed == [True]
        assert requests and requests[0]["stream"] is True
        assert all(
            captured.serialized_block in payload["messages"][0]["content"]
            for payload in requests
        ), "original selected body did not reach the HTTP boundary"
        if len(requests) > 1:
            assert requests[1]["stream"] is False
        assert len(requests) == (2 if offset_ms < 0 else 1), outcome
        assert outcome.status == (RUN_DONE if offset_ms < 0 else RUN_ERROR)
    finally:
        lifeline.shutdown()
        assert not lifeline._thread.is_alive()
        asyncio.run(client.aclose())


@pytest.mark.parametrize(
    "mode", ["first_completion", "fallback_completion", "first_stream"]
)
@pytest.mark.parametrize("sensitive", [False, True])
def test_actual_agent_physical_response_settles_close_after_repeated_cancellation(
    tmp_path, canonical, snapshot, monkeypatch, mode, sensitive
):
    repository, _service, registry, _protector, _record = canonical
    closing, release, closed, interrupted = (threading.Event() for _ in range(4))
    requests, consumers = [], []

    class CompletionBody(httpx.AsyncByteStream):
        async def __aiter__(self):
            if mode == "first_stream":
                yield b'data: {"choices":[{"delta":{"content":"done"}}]}\n\n'
            else:
                yield b'{"choices":[{"message":{"content":"done"}}]}'

        async def aclose(self):
            closing.set()
            try:
                await asyncio.to_thread(release.wait)
            except asyncio.CancelledError:
                interrupted.set()
                raise
            closed.set()

    async def handle(request):
        payload = json.loads(request.content)
        requests.append(payload)
        if payload["stream"] and mode == "fallback_completion":
            return httpx.Response(200, content=b"data: [DONE]\n\n")
        consumers.append(asyncio.current_task())
        return httpx.Response(200, stream=CompletionBody())

    client = httpx.AsyncClient(transport=httpx.MockTransport(handle))
    gateway = ConsoleProviderGateway(http_client=client)
    store = ConsoleChatStore()
    session = store.ensure_session()
    assistant = store.append_message(
        session.id, role=ConsoleMessageRole.ASSISTANT, content=""
    )
    lifeline = _ModelCallLifeline(
        "llama-completion-close-test", close_current_loop=gateway.aclose_current_loop
    )
    adapter = _StreamingModelAdapter(
        store=store,
        provider_gateway=gateway,
        resolution=_test_resolution(
            base_url="http://localhost:8080",
            model="local-model",
            streaming=mode != "first_completion",
        ),
        assistant_message_id=assistant.id,
        loop=lifeline.loop,
        native_tools=False,
        should_cancel=lambda: False,
    )
    target = agent(tmp_path, adapter.chat_call, repository)

    def invoke():
        with sensitive_llm_request() if sensitive else nullcontext():
            return run(target, config(snapshot, model="local-model"))

    async def cancel_consumer():
        assert len(consumers) == 1
        for _ in range(3):
            consumers[0].cancel()
            await asyncio.sleep(0)
        assert not interrupted.is_set(), "HTTPX interrupted underlying EOF closure"
        assert not consumers[0].done()

    lifeline.start()
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            work = pool.submit(invoke)
            try:
                wait_for_agent_boundary(closing, work)
                asyncio.run_coroutine_threadsafe(
                    cancel_consumer(), lifeline.loop
                ).result()
                assert not work.done()
                with (
                    pytest.raises(ProfileLockedError),
                    PersonalContextLifecycle(
                        state_repository=registry.state_repository, timeout=0
                    ).mutation(snapshot.dispatch_reference.owner),
                ):
                    pytest.fail("purge entered before completion closure settled")
            finally:
                release.set()
            assert work.result().status == RUN_ERROR
        assert closed.is_set()
        assert not interrupted.is_set()
        assert len(requests) == (2 if mode == "fallback_completion" else 1)
        assert requests[-1]["stream"] is (mode == "first_stream")
        assert all(
            snapshot.serialized_block in payload["messages"][0]["content"]
            for payload in requests
        )
    finally:
        release.set()
        lifeline.shutdown()
        assert not lifeline._thread.is_alive()
        asyncio.run(client.aclose())


@pytest.mark.parametrize("change", ["current", "disable", "private", "purge"])
def test_actual_agent_fresh_fallback_admission_allows_intervening_mutation(
    canonical, snapshot, monkeypatch, live_agent, change
):
    repository, service, registry, _protector, record = canonical
    ready, release = threading.Event(), threading.Event()
    acquisitions, references, requests, closed = [], [], [], []
    saved_lease = repository._lifecycle._dispatch_lease
    saved_identity = repository._assert_dispatch_identity

    @contextmanager
    def acquire(*args, **kwargs):
        acquisitions.append(True)
        if len(acquisitions) == 3:
            ready.set()
            release.wait()
        with saved_lease(*args, **kwargs):
            yield

    def verify(reference):
        references.append(reference)
        saved_identity(reference)

    class EmptyBody(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b"data: [DONE]\n\n"

        async def aclose(self):
            closed.append(True)

    def handle(request):
        requests.append(json.loads(request.content))
        if len(requests) == 1:
            return httpx.Response(200, stream=EmptyBody())
        return httpx.Response(200, json={"choices": [{"message": {"content": "done"}}]})

    monkeypatch.setattr(repository._lifecycle, "_dispatch_lease", acquire)
    monkeypatch.setattr(repository, "_assert_dispatch_identity", verify)
    with live_agent(handle) as target, ThreadPoolExecutor(max_workers=1) as pool:
        work = pool.submit(run, target, config(snapshot, model="local-model"))
        try:
            wait_for_agent_boundary(ready, work)
            assert closed == [True]
            assert len(requests) == 1
            # No physical read lease spans this gap; use real exclusive APIs.
            if change == "disable":
                service.set_runtime_enabled(False)
            elif change == "private":
                make_private(service, record)
            elif change == "purge":
                commit_barrier(repository.db_path, registry)
            else:
                with PersonalContextLifecycle(
                    state_repository=registry.state_repository, timeout=0
                ).mutation(snapshot.dispatch_reference.owner):
                    pass
        finally:
            release.set()
        outcome = work.result()
    assert len(acquisitions) == 3
    assert all(reference is snapshot.dispatch_reference for reference in references)
    assert len(requests) == (2 if change == "current" else 1), outcome
    assert outcome.status == (RUN_DONE if change == "current" else RUN_ERROR)
    assert all(
        snapshot.serialized_block in payload["messages"][0]["content"]
        for payload in requests
    )


@pytest.mark.parametrize("streaming", [False, True])
def test_actual_initial_http_refuses_expiry_after_awaited_identity(
    canonical, monkeypatch, live_agent, streaming
):
    repository = canonical[0]
    captured, now, expires = expiring_snapshot(canonical)
    pin_dispatch_clock(monkeypatch, now)
    saved_identity = repository._assert_dispatch_identity
    verified, requests = [], []

    def verify(reference):
        saved_identity(reference)
        verified.append(reference)
        if len(verified) == 2:
            pin_dispatch_clock(monkeypatch, expires)

    def handle(request):
        requests.append(request)
        return httpx.Response(200, json={"choices": []})

    monkeypatch.setattr(repository, "_assert_dispatch_identity", verify)
    with live_agent(handle, streaming=streaming) as target:
        outcome = run(target, config(captured, model="local-model"))
    assert len(verified) == 2
    assert all(reference is captured.dispatch_reference for reference in verified)
    assert requests == [], outcome
    assert outcome.status == RUN_ERROR


@pytest.mark.parametrize("streaming", [False, True])
def test_actual_http_rechecks_automatic_revocation_after_awaited_admission(
    canonical, snapshot, monkeypatch, live_agent, db, streaming
):
    repository = canonical[0]
    automatic = context_for(db)
    ready, release = threading.Event(), threading.Event()
    saved_identity = repository._assert_dispatch_identity
    verified, requests = [], []

    def verify(reference):
        saved_identity(reference)
        verified.append(reference)
        if len(verified) == 2:
            ready.set()
            release.wait()

    def handle(request):
        requests.append(request)
        return httpx.Response(200, json={"choices": []})

    monkeypatch.setattr(repository, "_assert_dispatch_identity", verify)
    with live_agent(handle, streaming=streaming, automatic_db=db) as target:

        def invoke():
            with operation_owned_connection(db), automatic.scope():
                return run(target, config(snapshot, model="local-model"))

        with ThreadPoolExecutor(max_workers=1) as pool:
            work = pool.submit(invoke)
            try:
                wait_for_agent_boundary(ready, work)
                db.automatic_work.pause(automatic.chain_id, "wall_budget")
            finally:
                release.set()
            outcome = work.result()
    assert len(verified) == 2
    assert all(reference is snapshot.dispatch_reference for reference in verified)
    assert requests == [], outcome
    assert outcome.status == RUN_ERROR
    accounting = db.automatic_work.snapshot(automatic.chain_id)
    # Interrupted usage retains the existing conservative call/token accounting.
    assert accounting.reserved["tokens"] > 0
    assert accounting.used["model_call"] == 1
    assert accounting.status == "review_required"


def test_actual_agent_cancellation_during_live_canonical_sql_settles_creator(
    canonical, snapshot, monkeypatch, live_agent
):
    repository, _service, registry, _protector, _record = canonical
    ready, release = threading.Event(), threading.Event()
    local = threading.local()
    consumers, verified, closed, requests = [], [], [], []
    saved_dispatch = repository.dispatch
    saved_identity = repository._assert_dispatch_identity
    saved_connect = repository._connect

    @asynccontextmanager
    async def dispatch(reference):
        consumers.append((asyncio.current_task(), asyncio.get_running_loop()))
        async with saved_dispatch(reference):
            yield

    def identity(reference):
        verified.append(reference)
        local.invocation = len(verified)
        saved_identity(reference)

    class CreatorSQL:
        def __init__(self, connection, invocation):
            self.connection = connection
            self.invocation = invocation
            self.creator = threading.get_ident()

        def __getattr__(self, name):
            return getattr(self.connection, name)

        def execute(self, statement, *args, **kwargs):
            result = self.connection.execute(statement, *args, **kwargs)
            if statement == "BEGIN" and self.invocation == 2:
                assert threading.get_ident() == self.creator
                assert self.connection.in_transaction
                ready.set()
                release.wait()
                assert self.connection.in_transaction
            return result

        def close(self):
            assert threading.get_ident() == self.creator
            self.connection.close()
            with pytest.raises(sqlite3.ProgrammingError, match="closed"):
                self.connection.execute("SELECT 1")
            closed.append((self.invocation, self.creator))

    def connect(*args, **kwargs):
        return CreatorSQL(saved_connect(*args, **kwargs), local.invocation)

    def handle(request):
        requests.append(request)
        return httpx.Response(200, json={"choices": []})

    async def cancel_consumer():
        assert len(consumers) == 1
        task = consumers[0][0]
        for _ in range(3):
            task.cancel()
            await asyncio.sleep(0)
        assert not task.done()
        assert len(closed) == 1, "live SQL retired before its worker settled"

    monkeypatch.setattr(repository, "dispatch", dispatch)
    monkeypatch.setattr(repository, "_assert_dispatch_identity", identity)
    monkeypatch.setattr(repository, "_connect", connect)
    with live_agent(handle) as target, ThreadPoolExecutor(max_workers=1) as pool:
        work = pool.submit(run, target, config(snapshot, model="local-model"))
        try:
            wait_for_agent_boundary(ready, work)
            asyncio.run_coroutine_threadsafe(
                cancel_consumer(), consumers[0][1]
            ).result()
            assert not work.done()
            with (
                pytest.raises(ProfileLockedError),
                PersonalContextLifecycle(
                    state_repository=registry.state_repository, timeout=0
                ).mutation(snapshot.dispatch_reference.owner),
            ):
                pytest.fail("live SQL cancellation lost physical read admission")
        finally:
            release.set()
        outcome = work.result()
        assert [invocation for invocation, _creator in closed] == [1, 2]
        assert closed[0][1] != closed[1][1]
        assert all(creator != threading.get_ident() for _invocation, creator in closed)
    assert verified == [snapshot.dispatch_reference, snapshot.dispatch_reference]
    assert all(reference is snapshot.dispatch_reference for reference in verified)
    assert requests == [], outcome
    assert outcome.status == RUN_ERROR


@pytest.mark.asyncio
async def test_ordinary_completion_preserves_client_auth_cookies_hooks_and_redirects():
    requests, hooks, closed = [], [], []

    class ClientAuth(httpx.Auth):
        def auth_flow(self, request):
            request.headers["X-Test-Auth"] = "admitted"
            yield request

    class Body(httpx.AsyncByteStream):
        def __init__(self, content, label):
            self.content, self.label = content, label

        async def __aiter__(self):
            yield self.content

        async def aclose(self):
            closed.append(self.label)

    def handle(request):
        requests.append(request)
        assert request.headers["X-Test-Auth"] == "admitted"
        assert request.headers["X-Test-Default"] == "retained"
        assert request.headers["Cookie"] == "session=test-session"
        if len(requests) == 1:
            return httpx.Response(
                307,
                headers={"Location": "/completion"},
                stream=Body(b"redirect", "redirect"),
            )
        return httpx.Response(
            200,
            stream=Body(b'{"choices":[{"message":{"content":"done"}}]}', "completion"),
        )

    async def response_hook(response):
        hooks.append(response.status_code)

    client = httpx.AsyncClient(
        transport=httpx.MockTransport(handle),
        auth=ClientAuth(),
        headers={"X-Test-Default": "retained"},
        cookies={"session": "test-session"},
        follow_redirects=True,
        event_hooks={"response": [response_hook]},
    )
    gateway = ConsoleProviderGateway(http_client=client)

    async def admit():
        return gateway._capture_off_admission(None)

    try:
        result = await gateway.complete_llamacpp_chat(
            base_url="http://localhost:8080",
            model="local-model",
            messages=[{"role": "user", "content": "question"}],
            before_adapter=admit,
        )
        assert result == "done"
        assert len(requests) == 2
        assert hooks == [307, 200]
        assert closed == ["redirect", "completion"]
        assert requests[-1].url.path == "/completion"
    finally:
        await gateway.aclose()
        await client.aclose()
