"""Regression coverage for frozen prefill and continuation at recovery boundaries."""

import asyncio
import json
from time import monotonic
from types import SimpleNamespace

import httpx
import pytest

from Helper_Scripts.QA import reasoning_prefill as qa
from Tests.Chat.test_console_chat_controller_exchanges import _choose_capture_on
from Tests.Chat.test_console_prompt_queue_coordinator import _queue
from Tests.Chat.test_console_trace_first_send_atomicity import (
    _fail_trace_request_once,
    _force_capture_on,
)
from Tests.integration.test_reasoning_prefill_end_to_end import CONFIG, wire_reply
from Tests.integration.test_reasoning_prefill_final_fixes import responder
from tldw_chatbook.Chat import console_chat_controller, console_provider_gateway
from tldw_chatbook.Chat.console_exchange_capture import CaptureDetail
from tldw_chatbook.Chat.console_trace_service import TraceCallPersistenceError
from tldw_chatbook.Chat.reasoning_prefill import PrefillValue

pytestmark = [pytest.mark.bootstrap_profile, pytest.mark.asyncio]


def expire_metadata(monkeypatch, gateway, refresh_requested):
    refresh_identity = gateway.refresh_native_continuation_identity

    async def refresh(resolution):
        refresh_requested.set()
        await refresh_identity(resolution)

    monkeypatch.setattr(gateway, "refresh_native_continuation_identity", refresh)
    monkeypatch.setattr(
        console_provider_gateway,
        "monotonic",
        lambda: (
            monotonic() + console_provider_gateway.REASONING_METADATA_TTL_SECONDS + 1
        ),
    )


@pytest.mark.parametrize(
    "scenario", ["expiry", "trace-failure", "compaction-pause", "stop-refresh"]
)
async def test_queued_seed_recovery(tmp_path, monkeypatch, scenario):
    trace_failure = scenario == "trace-failure"
    posted = []
    metadata = responder([])
    first_started, release_first = asyncio.Event(), asyncio.Event()
    expired = False
    refresh_blocked, release_refresh = asyncio.Event(), asyncio.Event()
    refresh_requested = asyncio.Event()

    async def respond(request):
        if request.method == "GET":
            if expired and request.url.path == "/props":
                if scenario == "stop-refresh":
                    refresh_blocked.set()
                    await release_refresh.wait()
                else:
                    await refresh_requested.wait()
            return metadata(request)
        payload = json.loads(request.content)
        posted.append(payload)
        if len(posted) == 1:
            first_started.set()
            await release_first.wait()
        seed = payload["messages"][-1]["reasoning_content"]
        return wire_reply(
            payload,
            {"content": "Queue answer", "reasoning_content": seed + " generated"},
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        gateway = qa.qualification_gateway(CONFIG, client=client)
        async with qa.qualification_runtime(
            CONFIG, tmp_path, gateway, tools=False
        ) as h:
            session = h.store.create_session()
            qa.configure_session(
                h, session.id, "llama_cpp", "local-model", streaming=False
            )
            gateway.candidate = await qa.capture_target(h, session.id)
            state = h.store.reasoning_prefill_state(session.id)
            state.set_next(PrefillValue(text="First"))
            running = asyncio.create_task(
                h.controller.run_prompt_chain("manual", session_id=session.id)
            )
            try:
                await asyncio.wait_for(first_started.wait(), 10)
                queued_seed = PrefillValue(text="Frozen queue seed")
                state.set_next(queued_seed)
                entry = await _queue(h.controller, session.id, "queued")
                assert state.snapshot(entry).value == queued_seed
                if trace_failure:
                    _force_capture_on(monkeypatch)
                    _fail_trace_request_once(
                        "build", store=h.store, monkeypatch=monkeypatch
                    )
                elif scenario == "stop-refresh":

                    def expire_after_acceptance(_event):
                        nonlocal expired
                        expired = True
                        expire_metadata(monkeypatch, gateway, refresh_requested)

                    h.controller.on_queued_submission_accepted = expire_after_acceptance
                    release_first.set()
                    await asyncio.wait_for(refresh_blocked.wait(), 15)
                    assert h.controller.stop_active_run()
                elif scenario == "compaction-pause":
                    from Tests.Chat.test_console_compaction_gate import _HOLD
                    from tldw_chatbook.Chat.console_context_policy import (
                        ContextCompactionMode,
                    )

                    async def above_limit(**kwargs):
                        return _HOLD, None

                    with monkeypatch.context() as pause:
                        pause.setattr(
                            h.controller,
                            "_compaction_mode_for",
                            lambda _: ContextCompactionMode.ASK,
                        )
                        pause.setattr(
                            h.controller, "_assess_context_compaction", above_limit
                        )
                        release_first.set()
                        await asyncio.wait_for(running, 30)
                    assert (
                        h.controller.prompt_queue_registry.snapshot(
                            session.id
                        ).total_count
                        == 1
                    )
                    assert state.snapshot(entry).value == queued_seed
                    # Rolling back the queue echo changed the context epoch.
                    resumed = await h.controller.resume_prompt_queue(session.id)
                    paused = resumed.snapshot
                    assert paused.pause_reason.value == "context_changed"
                    await asyncio.wait_for(
                        h.controller.use_current_context_and_resume_prompt_queue(
                            session.id,
                            expected_revision=paused.revision,
                            reviewed_context_epoch=h.store.conversation_context_epoch(
                                session.id
                            ),
                        ),
                        30,
                    )
                else:
                    expired = True
                    expire_metadata(monkeypatch, gateway, refresh_requested)
                release_first.set()
                await asyncio.wait_for(running, 30)
                queue = h.controller.prompt_queue_registry.snapshot(session.id)
                assert queue.total_count == 0
                assert state.inspect()["reservation_count"] == 0
                if trace_failure or scenario == "stop-refresh":
                    assert len(posted) == 1
                    assert state.preview_snapshot().value == queued_seed
                else:
                    assert [
                        post["messages"][-1]["reasoning_content"] for post in posted
                    ] == ["First", "Frozen queue seed"]
                    assert state.next_value is None
            finally:
                release_refresh.set()
                release_first.set()
                await asyncio.gather(running, return_exceptions=True)


@pytest.mark.parametrize("retry_capture", [False, True])
async def test_save_and_send_preserves_the_reserved_seed(
    tmp_path, monkeypatch, retry_capture
):
    from tldw_chatbook.Chat.console_trace_runtime import ConsoleTraceBoundaryFactory
    from tldw_chatbook.Chat.console_trace_service import ConsoleTraceCallBoundary

    posted = []
    metadata = responder([])

    def respond(request):
        if request.method == "GET":
            return metadata(request)
        payload = json.loads(request.content)
        posted.append(payload)
        return wire_reply(
            payload,
            {"content": "Saved answer", "reasoning_content": "Private seed generated"},
        )

    class FailingBoundary:
        def reserve(self):
            raise TraceCallPersistenceError(
                boundary=self, reservation_status="not_established"
            )

    monkeypatch.setattr(
        console_chat_controller,
        "runtime_capture_policy",
        lambda: SimpleNamespace(enabled=True, detail=CaptureDetail.SAFE, generation=7),
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        gateway = qa.qualification_gateway(CONFIG, client=client)
        monkeypatch.setattr(
            gateway, "_trace_call_boundary_factory", lambda *_args: FailingBoundary()
        )
        monkeypatch.setattr(gateway, "_normalized_writes_enabled", lambda: True)
        async with qa.qualification_runtime(
            CONFIG, tmp_path, gateway, tools=False
        ) as h:
            if retry_capture:
                factory = ConsoleTraceBoundaryFactory(h.database)
                monkeypatch.setattr(gateway, "_trace_call_boundary_factory", factory)
                reserve = ConsoleTraceCallBoundary.reserve
                failed = False

                def fail_after_reservation(boundary):
                    nonlocal failed
                    record = reserve(boundary)
                    if not failed:
                        failed = True
                        raise TraceCallPersistenceError(
                            boundary=boundary, reservation_status="established"
                        )
                    return record

                monkeypatch.setattr(
                    ConsoleTraceCallBoundary, "reserve", fail_after_reservation
                )
            session = h.store.create_session(ephemeral=True)
            qa.configure_session(
                h, session.id, "llama_cpp", "local-model", streaming=False
            )
            gateway.candidate = await qa.capture_target(h, session.id)
            state = h.store.reasoning_prefill_state(session.id)
            state.set_next(PrefillValue(text="Private seed"))
            _choose_capture_on(h.store, session.id)
            paused = await h.controller.submit_draft(
                "capture this", session_id=session.id
            )
            assert paused.preparation_id is not None
            await h.controller.save_and_send(paused.preparation_id)
            assert not h.store.session_is_ephemeral(session.id)
            promoted = h.store.preparation_for_session(session.id)
            assert promoted is not None
            assert posted == []
            if retry_capture:
                assert failed
                result = await h.controller.retry_library_preparation(
                    promoted.preparation_id
                )
            else:
                result = await h.controller.send_without_capture(
                    promoted.preparation_id
                )
            assert result.accepted
            assert h.store.preparation_for_session(session.id) is None
            assert len(posted) == 1
            assert posted[0]["messages"][-1].get("reasoning_content") == "Private seed"
            assert state.next_value is None
            assert state.inspect()["reservation_count"] == 0


@pytest.mark.parametrize("answer_prefix", [None, "Begin here"])
async def test_unseeded_followup_replays_v4_after_metadata_expiry(
    tmp_path, monkeypatch, answer_prefix
):
    posted = []
    metadata = responder([])
    expired = False
    refresh_requested = asyncio.Event()

    async def respond(request):
        if request.method == "GET":
            if expired and request.url.path == "/props":
                await refresh_requested.wait()
            return metadata(request)
        payload = json.loads(request.content)
        posted.append(payload)
        message = {"content": "Answer", "reasoning_content": "Seed generated"}
        if len(posted) == 1:
            message["content"] = ""
            message["tool_calls"] = [
                {
                    "index": 0,
                    "id": "review-calc",
                    "type": "function",
                    "function": {
                        "name": "calculator",
                        "arguments": '{"expression":"1+1"}',
                    },
                }
            ]
        return wire_reply(payload, message)

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        gateway = qa.qualification_gateway(CONFIG, client=client)
        monkeypatch.setattr(
            gateway,
            "_chat_api_call",
            lambda **_kwargs: {
                "choices": [{"message": {"content": "Unseeded answer"}}]
            },
        )
        async with qa.qualification_runtime(CONFIG, tmp_path, gateway, tools=True) as h:
            session = h.store.create_session()
            qa.configure_session(
                h, session.id, "llama_cpp", "local-model", streaming=False
            )
            gateway.candidate = await qa.capture_target(h, session.id)
            state = h.store.reasoning_prefill_state(session.id)
            state.set_next(PrefillValue(text="Seed"))
            assert (
                await h.controller.submit_draft("Use calculator", session_id=session.id)
            ).accepted
            owner = qa._last_assistant(h, session.id)
            assert owner.provider_continuation.schema_version == 4
            assert owner.provider_continuation.state == "complete"
            assert len(posted) == 2
            assert state.next_value is None

            expired = True
            expire_metadata(monkeypatch, gateway, refresh_requested)
            if answer_prefix:
                h.store.set_session_one_shot_prefill(session.id, answer_prefix)
            result = await h.controller.submit_draft("Follow up", session_id=session.id)
            assert result.accepted
            assert len(posted) == 3
            history = posted[-1]["messages"]
            assert any(
                row.get("reasoning_content") == "Seed generated"
                and any(
                    call["id"] == "review-calc" for call in row.get("tool_calls", [])
                )
                for row in history
            )
            assert any(
                row["role"] == "tool" and row["tool_call_id"] == "review-calc"
                for row in history
            )
            if answer_prefix:
                assert history[-1] == {"role": "assistant", "content": answer_prefix}
                options = posted[-1].get("chat_template_kwargs", {})
                assert options.get("enable_thinking") is False
            else:
                assert history[-1]["content"] == "Follow up"
            assert "reasoning_content" not in history[-1]


async def test_next_send_preview_awaits_expired_native_identity(tmp_path, monkeypatch):
    posted = []
    refreshed = asyncio.Event()
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(responder(posted))
    ) as client:
        gateway = qa.qualification_gateway(CONFIG, client=client)
        async with qa.qualification_runtime(
            CONFIG, tmp_path, gateway, tools=False
        ) as h:
            session = h.store.create_session()
            qa.configure_session(
                h, session.id, "llama_cpp", "local-model", streaming=False
            )
            gateway.candidate = await qa.capture_target(h, session.id)
            state = h.store.reasoning_prefill_state(session.id)
            state.set_pinned(PrefillValue(text="Preview pin"))
            expire_metadata(monkeypatch, gateway, refreshed)
            snapshot = await h.controller.build_context_snapshot(
                "Preview", session_id=session.id
            )
            assert refreshed.is_set()
            assert "error" not in snapshot.next_send_payload
            assert snapshot.next_send_payload["reasoning_prefill"]["input_tokens"] > 0
            assert state.inspect()["reservation_count"] == 0
            assert not posted
