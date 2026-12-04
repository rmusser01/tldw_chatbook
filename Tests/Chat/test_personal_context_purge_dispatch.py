"""Console agent transport cleanup must settle before dispatch admission ends."""

from __future__ import annotations

import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import aclosing
from types import SimpleNamespace

import httpx
import pytest

from Tests.Agents.conftest import pin_agent_settings
from Tests.Agents.test_personal_context_purge_dispatch import (
    canonical as _canonical,
)
from Tests.Agents.test_personal_context_purge_dispatch import (
    installation as _installation,
)
from Tests.Agents.test_personal_context_purge_dispatch import (
    record_factory as _record_factory,
)
from Tests.Agents.test_personal_context_purge_dispatch import (
    snapshot as _snapshot,
)
from Tests.Chat.test_console_agent_bridge import (
    _bridge_with_gateway,
    _ChunkGateway,
    _run,
    _test_resolution,
)
from Tests.Chat.test_console_chat_controller import (
    ConsoleChatStore as ControllerTestStore,
)
from Tests.Chat.test_console_chat_controller import (
    RecordingStreamingGateway,
    _arm_session,
)
from Tests.fixtures.agent_dispatch_resources import owned_agent_databases  # noqa: F401
from Tests.Personal_Context.test_purge_bootstrap import commit_barrier
from tldw_chatbook.Agents.agent_models import RUN_DONE, RUN_ERROR, RunOutcome
from tldw_chatbook.Chat import console_agent_bridge as bridge_module
from tldw_chatbook.Chat import stream_stall_watchdog as watchdog
from tldw_chatbook.Chat.chat_persistence_service import ChatPersistenceService
from tldw_chatbook.Chat.console_agent_bridge import (
    ConsoleAgentBridge,
    _ModelCallLifeline,
    _StreamingModelAdapter,
)
from tldw_chatbook.Chat.console_chat_controller import ConsoleChatController
from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore, ConsoleMessageRole
from tldw_chatbook.Chat.console_dispatch_checkpoint import (
    ConsoleEgressClass,
    ConsoleResolvedDestination,
)
from tldw_chatbook.Chat.console_provider_gateway import ConsoleProviderGateway
from tldw_chatbook.DB.AgentRuns_DB import AgentRunsDB
from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
from tldw_chatbook.Personal_Context.key_protector import ProfileLockedError
from tldw_chatbook.Personal_Context.lifecycle import PersonalContextLifecycle
from tldw_chatbook.Personal_Context.service import PersonalContextService

canonical = _canonical
installation = _installation
record_factory = _record_factory
snapshot = _snapshot
pytestmark = pytest.mark.bootstrap_profile


@pytest.fixture(autouse=True)
def private_settings(monkeypatch):
    pin_agent_settings(monkeypatch, run_log_enabled=False)


def test_lifeline_start_waits_until_driver_is_running(monkeypatch):
    entered, release = threading.Event(), threading.Event()
    saved = _ModelCallLifeline._run

    def delayed(self):
        entered.set()
        assert release.wait(4)
        saved(self)

    monkeypatch.setattr(_ModelCallLifeline, "_run", delayed)
    lifeline = _ModelCallLifeline("purge-test-delayed-loop")
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            work = pool.submit(lifeline.start)
            try:
                assert entered.wait(3)
                assert not work.done(), "start returned before the loop could run"
            finally:
                release.set()
            work.result(timeout=5)
            assert lifeline.loop.is_running()
    finally:
        release.set()
        lifeline.shutdown()
        assert not lifeline._thread.is_alive()


def test_stopped_model_loop_refuses_before_scheduling_or_provider_contact(monkeypatch):
    submissions = []
    gateway = _ChunkGateway([["unused"]])
    store = ConsoleChatStore()
    session = store.ensure_session()
    assistant = store.append_message(
        session.id, role=ConsoleMessageRole.ASSISTANT, content=""
    )
    lifeline = _ModelCallLifeline("purge-test-stopped-loop")
    adapter = _StreamingModelAdapter(
        store=store,
        provider_gateway=gateway,
        resolution=_test_resolution(),
        assistant_message_id=assistant.id,
        loop=lifeline.loop,
        native_tools=False,
        should_cancel=lambda: False,
    )

    def submit(coroutine, _loop):
        submissions.append(True)
        coroutine.close()
        pytest.fail("stopped driver accepted an unschedulable coroutine")

    monkeypatch.setattr(asyncio, "run_coroutine_threadsafe", submit)
    try:
        with pytest.raises(RuntimeError, match="model-call loop is not running"):
            adapter.chat_call(
                messages_payload=[{"role": "user", "content": "question"}]
            )
        assert submissions == []
        assert gateway.calls == 0
    finally:
        lifeline.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("locked", [False, True])
async def test_actual_controller_captures_available_owner_without_breaking_locked_send(
    canonical, monkeypatch, locked
):
    repository, service, _registry, _protector, _record = canonical
    facade = PersonalContextService.locked() if locked else service
    calls = []

    def run_reply(**kwargs):
        calls.append(kwargs)
        return "purge-controller-run", RunOutcome(
            status=RUN_DONE, steps=[], final_text="done"
        )

    store = ControllerTestStore()
    controller = ConsoleChatController(
        store=store,
        provider_gateway=RecordingStreamingGateway(),
        agent_runtime_enabled=True,
        agent_bridge=SimpleNamespace(run_reply=run_reply),
    )
    _arm_session(store)

    async def captured_service():
        return facade

    monkeypatch.setattr(controller, "_personal_context_service", captured_service)
    result = await controller.submit_draft("question")
    assert len(calls) == 1, (
        result,
        store.messages_for_session(store.active_session_id),
    )
    assert calls[0]["canonical_repository"] is (None if locked else repository)


@pytest.mark.asyncio
async def test_real_controller_bridge_and_agent_dispatch_captured_context(
    tmp_path, canonical, snapshot, monkeypatch
):
    _repository, service, registry, _protector, _record = canonical
    calls = []

    def provider(**kwargs):
        calls.append(kwargs)
        assert snapshot.serialized_block in kwargs["system_message"]
        with (
            pytest.raises(ProfileLockedError),
            PersonalContextLifecycle(
                state_repository=registry.state_repository, timeout=0
            ).mutation(snapshot.dispatch_reference.owner),
        ):
            pytest.fail(
                "actual controller composition did not retain dispatch admission"
            )
        return {"choices": [{"message": {"content": "done"}}]}

    class Gateway(ConsoleProviderGateway):
        async def resolve_for_send(self, _selection):
            return _test_resolution(
                provider="openai",
                execution_key="openai",
                model="test-model",
                api_key="disposable-key",
                streaming=False,
                resolved_destination=ConsoleResolvedDestination(
                    provider="openai",
                    model="test-model",
                    endpoint_identity="https://example.test/v1",
                    egress_class=ConsoleEgressClass.PUBLIC_NETWORK,
                ),
            )

    db = CharactersRAGDB(str(tmp_path / "console-notes.db"), "dispatch-test")
    store = ControllerTestStore(persistence=ChatPersistenceService(db))
    gateway = Gateway(http_client=object(), chat_api_call_fn=provider)
    bridge = ConsoleAgentBridge(
        store=store,
        provider_gateway=gateway,
        agent_runs_db=AgentRunsDB(tmp_path / "console-agent-runs.db"),
        native_tools_enabled=False,
    )
    controller = ConsoleChatController(
        store=store,
        provider_gateway=gateway,
        agent_bridge=bridge,
        agent_runtime_enabled=True,
    )
    session = _arm_session(store)
    assert not session.ephemeral

    async def captured_service():
        return service

    monkeypatch.setattr(controller, "_personal_context_service", captured_service)
    try:
        result = await controller.submit_draft("question")
        assert len(calls) == 1, result
        assert store.messages_for_session(session.id)[-1].content == "done"
    finally:
        await controller.shutdown()
        db.close()


@pytest.mark.parametrize("fenced", [False, True])
def test_actual_bridge_propagates_snapshot_identity_to_agent_attempt(
    tmp_path, canonical, snapshot, fenced
):
    repository, _service, registry, _protector, _record = canonical
    gateway = _ChunkGateway([["done"]])
    bridge, _db, store, session, assistant_id = _bridge_with_gateway(tmp_path, gateway)
    if fenced:
        commit_barrier(repository.db_path, registry)
    outcome = _run(
        bridge,
        store,
        session,
        assistant_id,
        personal_context_snapshot=snapshot,
        canonical_repository=repository,
    )
    assert outcome.status == (RUN_ERROR if fenced else RUN_DONE)
    assert gateway.calls == (0 if fenced else 1)
    if not fenced:
        assert snapshot.serialized_block in gateway.messages_seen[0][0]["content"]


@pytest.mark.parametrize("restriction", ["disable", "private"])
def test_actual_bridge_refuses_snapshot_after_restriction(
    tmp_path, canonical, snapshot, restriction
):
    repository, service, _registry, _protector, record = canonical
    gateway = _ChunkGateway([["unused"]])
    bridge, _db, store, session, assistant_id = _bridge_with_gateway(tmp_path, gateway)
    if restriction == "disable":
        service.set_runtime_enabled(False)
    else:
        from Tests.Agents.test_personal_context_dispatch_records import make_private

        make_private(service, record)

    outcome = _run(
        bridge,
        store,
        session,
        assistant_id,
        personal_context_snapshot=snapshot,
        canonical_repository=repository,
    )

    assert gateway.calls == 0, outcome
    assert outcome.status == RUN_ERROR


@pytest.mark.parametrize("cut", ["timeout", "stop", "redirect", "completion"])
def test_actual_adapter_waits_for_owned_stream_close(
    canonical, snapshot, monkeypatch, cut
):
    repository, _service, registry, _protector, _record = canonical
    closing, release, closed = threading.Event(), threading.Event(), threading.Event()
    stop = threading.Event()

    class HeldGateway:
        async def stream_chat(self, _resolution, _messages, **_kwargs):
            try:
                if cut == "timeout":
                    await asyncio.Event().wait()
                stop.set()
                yield "answer"
            finally:
                closing.set()
                assert await asyncio.to_thread(release.wait, 8)
                closed.set()

    store = ConsoleChatStore()
    session = store.ensure_session()
    assistant = store.append_message(
        session.id, role=ConsoleMessageRole.ASSISTANT, content=""
    )
    lifeline = _ModelCallLifeline("purge-test-agent-loop")
    adapter = _StreamingModelAdapter(
        store=store,
        provider_gateway=HeldGateway(),
        resolution=_test_resolution(),
        assistant_message_id=assistant.id,
        loop=lifeline.loop,
        native_tools=False,
        should_cancel=lambda: cut == "stop" and stop.is_set(),
    )
    adapter._primary_stream_abort = lambda: cut == "redirect" and stop.is_set()
    monkeypatch.setattr(
        bridge_module, "_CHAT_CALL_TIMEOUT_SECONDS", 0.2 if cut == "timeout" else 30
    )

    def call():
        with repository.dispatch_sync(snapshot.dispatch_reference):
            return adapter.chat_call(
                messages_payload=[{"role": "user", "content": "question"}]
            )

    lifeline.start()
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            work = pool.submit(call)
            try:
                assert closing.wait(4)
                with (
                    pytest.raises(ProfileLockedError),
                    PersonalContextLifecycle(
                        state_repository=registry.state_repository, timeout=0
                    ).mutation(snapshot.dispatch_reference.owner),
                ):
                    pytest.fail("purge entered before the agent stream closed")
            finally:
                release.set()
            if cut == "timeout":
                with pytest.raises(TimeoutError):
                    work.result(timeout=5)
            else:
                assert work.result(timeout=5)["choices"]
            assert closed.is_set()
    finally:
        release.set()
        lifeline.shutdown()
        assert not lifeline._thread.is_alive()


@pytest.mark.parametrize("cut", ["timeout", "stop", "redirect", "completion"])
def test_actual_llama_http_response_closes_before_agent_lease_releases(
    canonical, snapshot, monkeypatch, cut
):
    repository, _service, registry, _protector, _record = canonical
    closing, release, closed, stop = (threading.Event() for _ in range(4))
    deadlines = []
    saved_timeout = asyncio.timeout

    def physical_timeout(delay):
        deadline = saved_timeout(None if delay == 0.2 else delay)
        if delay == 0.2:
            deadlines.append(deadline)
        return deadline

    if cut in {"timeout", "completion"}:
        monkeypatch.setattr(asyncio, "timeout", physical_timeout)

    class Body(httpx.AsyncByteStream):
        async def __aiter__(self):
            if cut in {"timeout", "completion"}:
                assert len(deadlines) == 1
                deadlines[0].reschedule(asyncio.get_running_loop().time() + 0.2)
            stop.set()
            yield b'data: {"choices":[{"delta":{"content":"answer"}}]}\n\n'
            if cut == "timeout":
                await asyncio.Event().wait()

        async def aclose(self):
            closing.set()
            assert await asyncio.to_thread(release.wait, 8)
            closed.set()

    client = httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda _request: httpx.Response(200, stream=Body())
        )
    )
    gateway = ConsoleProviderGateway(http_client=client)
    store = ConsoleChatStore()
    session = store.ensure_session()
    assistant = store.append_message(
        session.id, role=ConsoleMessageRole.ASSISTANT, content=""
    )
    lifeline = _ModelCallLifeline(
        "purge-test-http-loop", close_current_loop=gateway.aclose_current_loop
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
        should_cancel=lambda: cut == "stop" and stop.is_set(),
    )
    adapter._primary_stream_abort = lambda: cut == "redirect" and stop.is_set()
    monkeypatch.setattr(
        bridge_module,
        "_CHAT_CALL_TIMEOUT_SECONDS",
        0.2 if cut in {"timeout", "completion"} else 30,
    )

    def call():
        with repository.dispatch_sync(snapshot.dispatch_reference):
            return adapter.chat_call(
                messages_payload=[{"role": "user", "content": "question"}]
            )

    lifeline.start()
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            work = pool.submit(call)
            try:
                assert closing.wait(4)
                # Completion exercises a deadline arriving INSIDE HTTP close.
                if cut == "completion":
                    assert not closed.wait(0.3)
                with (
                    pytest.raises(ProfileLockedError),
                    PersonalContextLifecycle(
                        state_repository=registry.state_repository, timeout=0
                    ).mutation(snapshot.dispatch_reference.owner),
                ):
                    pytest.fail(
                        "purge entered before the physical HTTP response closed"
                    )
            finally:
                release.set()
            if cut in {"timeout", "completion"}:
                with pytest.raises(TimeoutError):
                    work.result(timeout=5)
                assert deadlines[0].expired()
            else:
                assert work.result(timeout=5)["choices"]
            assert closed.wait(4)
    finally:
        release.set()
        lifeline.shutdown()
        assert not lifeline._thread.is_alive()


@pytest.mark.asyncio
@pytest.mark.parametrize("timeout", [None, 0, 30])
async def test_watchdog_cut_closes_owned_source_when_disabled(timeout):
    closed = []

    async def source():
        try:
            yield "first"
            yield "unused"
        finally:
            closed.append(True)

    async with aclosing(watchdog.watch_content_stalls(source(), timeout)) as stream:
        assert await anext(stream) == "first"
    assert closed == [True]


@pytest.mark.asyncio
async def test_cleanup_settles_through_repeated_caller_cancellation():
    started, release, closed = asyncio.Event(), asyncio.Event(), []

    async def close():
        started.set()
        await release.wait()
        closed.append(True)

    work = asyncio.create_task(watchdog.await_stream_cleanup(close()))
    try:
        await started.wait()
        for _ in range(3):
            work.cancel()
            await asyncio.sleep(0)
        assert not work.done()
    finally:
        release.set()
    with pytest.raises(asyncio.CancelledError):
        await work
    assert closed == [True]


@pytest.mark.parametrize("hold", ["call", "close"])
def test_actual_generic_provider_physical_work_drains_before_agent_return(
    canonical, snapshot, monkeypatch, hold
):
    repository, _service, registry, _protector, _record = canonical
    held, release, closed = threading.Event(), threading.Event(), threading.Event()
    outer_closed = threading.Event()

    class Response(dict):
        def close(self):
            if hold == "close":
                held.set()
                assert release.wait(8)
            closed.set()

    def provider(**_kwargs):
        if hold == "call":
            held.set()
            assert release.wait(8)
        return Response({"choices": [{"message": {"content": "answer"}}]})

    class Gateway(ConsoleProviderGateway):
        async def stream_chat(self, *args, **kwargs):
            try:
                async with aclosing(super().stream_chat(*args, **kwargs)) as stream:
                    async for item in stream:
                        yield item
            finally:
                outer_closed.set()

    gateway = Gateway(http_client=object(), chat_api_call_fn=provider)
    store = ConsoleChatStore()
    session = store.ensure_session()
    assistant = store.append_message(
        session.id, role=ConsoleMessageRole.ASSISTANT, content=""
    )
    lifeline = _ModelCallLifeline("purge-test-generic-loop")
    adapter = _StreamingModelAdapter(
        store=store,
        provider_gateway=gateway,
        resolution=_test_resolution(
            provider="openai",
            execution_key="openai",
            model="test-model",
            api_key="disposable-key",
        ),
        assistant_message_id=assistant.id,
        loop=lifeline.loop,
        native_tools=False,
        should_cancel=lambda: False,
    )
    monkeypatch.setattr(bridge_module, "_CHAT_CALL_TIMEOUT_SECONDS", 0.2)

    def call():
        with repository.dispatch_sync(snapshot.dispatch_reference):
            return adapter.chat_call(
                messages_payload=[{"role": "user", "content": "question"}]
            )

    lifeline.start()
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            work = pool.submit(call)
            try:
                assert held.wait(4)
                assert outer_closed.wait(4)
                with (
                    pytest.raises(ProfileLockedError),
                    PersonalContextLifecycle(
                        state_repository=registry.state_repository, timeout=0
                    ).mutation(snapshot.dispatch_reference.owner),
                ):
                    pytest.fail("purge entered before physical provider work closed")
            finally:
                release.set()
            with pytest.raises(TimeoutError):
                work.result(timeout=5)
            assert closed.wait(4)
    finally:
        release.set()
        lifeline.shutdown()
        assert not lifeline._thread.is_alive()


@pytest.mark.parametrize("native_tools", [False, True])
def test_executing_provider_generator_retries_close_before_agent_lease_releases(
    canonical, snapshot, monkeypatch, native_tools
):
    repository, _service, registry, _protector, _record = canonical
    reading, release_read, attempted, closing, release_close, closed = (
        threading.Event() for _ in range(6)
    )

    def stream():
        try:
            reading.set()
            assert release_read.wait(8)
            yield {"choices": [{"delta": {"content": "answer"}}]}
        finally:
            closing.set()
            assert release_close.wait(8)
            closed.set()

    response = stream()

    class Response:
        def __iter__(self):
            return self

        def __next__(self):
            return next(response)

        def close(self):
            try:
                response.close()
            finally:
                attempted.set()

    gateway = ConsoleProviderGateway(
        http_client=object(), chat_api_call_fn=lambda **_kwargs: Response()
    )
    store = ConsoleChatStore()
    session = store.ensure_session()
    assistant = store.append_message(
        session.id, role=ConsoleMessageRole.ASSISTANT, content=""
    )
    lifeline = _ModelCallLifeline("purge-test-executing-generator")
    adapter = _StreamingModelAdapter(
        store=store,
        provider_gateway=gateway,
        resolution=_test_resolution(
            provider="openai",
            execution_key="openai",
            model="test-model",
            api_key="disposable-key",
        ),
        assistant_message_id=assistant.id,
        loop=lifeline.loop,
        native_tools=native_tools,
        should_cancel=lambda: False,
    )
    monkeypatch.setattr(bridge_module, "_CHAT_CALL_TIMEOUT_SECONDS", 0.2)

    def call():
        with repository.dispatch_sync(snapshot.dispatch_reference):
            return adapter.chat_call(
                messages_payload=[{"role": "user", "content": "question"}],
                tools=[{"type": "function", "function": {"name": "test_tool"}}]
                if native_tools
                else None,
            )

    lifeline.start()
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            work = pool.submit(call)
            try:
                assert reading.wait(4)
                assert attempted.wait(4)
                release_read.set()
                assert closing.wait(4), "failed concurrent close was never retried"
                with (
                    pytest.raises(ProfileLockedError),
                    PersonalContextLifecycle(
                        state_repository=registry.state_repository, timeout=0
                    ).mutation(snapshot.dispatch_reference.owner),
                ):
                    pytest.fail("purge entered before the generator finalizer settled")
            finally:
                release_read.set()
                release_close.set()
            with pytest.raises(TimeoutError):
                work.result(timeout=5)
            assert closed.is_set()
    finally:
        release_read.set()
        release_close.set()
        lifeline.shutdown()
        response.close()
        assert not lifeline._thread.is_alive()
