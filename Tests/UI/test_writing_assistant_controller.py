"""Unit tests for WritingAssistantController and GatewayWritingAssistantBackend."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pytest

from tldw_chatbook.UI.Writing_Modules.writing_assistant_controller import (
    GatewayWritingAssistantBackend,
    WritingAssistantBackend,
    WritingAssistantCapabilities,
    WritingAssistantController,
    WritingAssistantRequest,
    WritingSceneContext,
    truncate_scene_window,
)


class _FakeBackend:
    def __init__(self, chunks: list[str], *, fail_first: bool = False) -> None:
        self.chunks = chunks
        self.fail_first = fail_first
        self.cancelled = False
        self.requests: list[WritingAssistantRequest] = []

    def resolve_provider_label(self) -> tuple[str, str | None]:
        return ("TestProvider · test-model", None)

    async def stream_reply(self, request: WritingAssistantRequest):
        self.requests.append(request)
        for chunk in self.chunks:
            if self.cancelled:
                break
            yield chunk

    def cancel(self) -> None:
        self.cancelled = True

    def capabilities(self) -> WritingAssistantCapabilities:
        return WritingAssistantCapabilities()


@dataclass
class _FakeResolution:
    ready: bool = True
    provider: str = "openai"
    model: str | None = "gpt-4o-mini"
    streaming: bool = True
    visible_copy: str | None = None


class _FakeGateway:
    def __init__(
        self,
        *,
        stream_chunks: list[str] | None = None,
        non_stream_chunks: list[str] | None = None,
        fail_streaming: bool = False,
        fail_non_streaming: bool = False,
        fail_after_first_chunk: bool = False,
        ready: bool = True,
        visible_copy: str | None = None,
    ) -> None:
        self.stream_chunks = list(stream_chunks or [])
        self.non_stream_chunks = list(non_stream_chunks or [])
        self.fail_streaming = fail_streaming
        self.fail_non_streaming = fail_non_streaming
        self.fail_after_first_chunk = fail_after_first_chunk
        self.ready = ready
        self.visible_copy = visible_copy
        self.resolved_selections: list[Any] = []
        self.stream_calls: list[dict[str, Any]] = []
        self.closed = False

    async def resolve_for_send(self, selection: Any) -> _FakeResolution:
        self.resolved_selections.append(selection)
        return _FakeResolution(
            ready=self.ready,
            provider=selection.provider,
            model=selection.explicit_model or selection.configured_model,
            streaming=selection.streaming,
            visible_copy=self.visible_copy,
        )

    async def stream_chat(
        self,
        resolution: _FakeResolution,
        messages: list[dict[str, str]],
        *,
        route: Any = None,
    ):
        self.stream_calls.append(
            {
                "resolution": resolution,
                "messages": messages,
                "route": route,
                "streaming": resolution.streaming,
            }
        )
        if resolution.streaming:
            if self.fail_streaming and not self.fail_after_first_chunk:
                raise RuntimeError("SSE stream failed")
            for idx, chunk in enumerate(self.stream_chunks):
                yield chunk
                if self.fail_after_first_chunk and idx == 0:
                    raise RuntimeError("Mid-stream disconnect")
        else:
            if self.fail_non_streaming:
                raise RuntimeError("Non-streaming request failed")
            for chunk in self.non_stream_chunks:
                yield chunk

    async def aclose(self) -> None:
        self.closed = True


def _sample_context(
    *,
    source: str = "local",
    scene_id: str | None = "s1",
    scene_title: str = "Scene 1",
    scene_markdown: str = "Rain fell softly.",
    selected_text: str = "",
    cursor_offset: int = 0,
) -> WritingSceneContext:
    return WritingSceneContext(
        source=source,
        project_id="p1",
        project_title="Novel",
        project_genre="Mystery",
        project_synopsis="A rainy harbor mystery.",
        chapter_title="Ch 1",
        chapter_synopsis="Arrival.",
        scene_id=scene_id,
        scene_title=scene_title,
        scene_markdown=scene_markdown,
        selected_text=selected_text,
        cursor_offset=cursor_offset,
    )


def test_context_builder_wraps_selection_and_caps_scene_markdown() -> None:
    long_body = ("A" * 10000) + "TARGET_PASSAGE" + ("B" * 10000)
    ctx = WritingSceneContext(
        source="local",
        project_id="p1",
        project_title="Glass Harbor",
        project_genre="Mystery",
        project_synopsis="A harbor conspiracy.",
        chapter_title="Chapter 3",
        chapter_synopsis="Arrival by night.",
        scene_id="s1",
        scene_title="Opening",
        scene_markdown=long_body,
        selected_text="TARGET_PASSAGE",
        cursor_offset=10000,
    )
    ctrl = WritingAssistantController(_FakeBackend([]))
    messages = ctrl.build_messages(WritingAssistantRequest("Tighten this.", ctx, ()))
    system_msg = messages[0]["content"]
    assert "Glass Harbor" in system_msg
    assert "Chapter 3" in system_msg
    assert "<selected_passage>\nTARGET_PASSAGE\n</selected_passage>" in system_msg
    assert len(system_msg) < 18500
    assert messages[-1] == {"role": "user", "content": "Tighten this."}


def test_truncate_scene_window_centers_around_cursor_and_marks_edges() -> None:
    short = "Short scene prose."
    assert truncate_scene_window(short, cursor_offset=5, max_chars=100) == short

    body = ("L" * 500) + "CENTER_MARK" + ("R" * 500)
    mid_window = truncate_scene_window(body, cursor_offset=505, max_chars=120)
    assert len(mid_window) <= 120
    assert "CENTER_MARK" in mid_window
    assert mid_window.startswith("[... truncated ...]")
    assert mid_window.endswith("[... truncated ...]")

    start_window = truncate_scene_window(body, cursor_offset=0, max_chars=120)
    assert len(start_window) <= 120
    assert not start_window.startswith("[... truncated ...]")
    assert start_window.endswith("[... truncated ...]")

    end_window = truncate_scene_window(body, cursor_offset=len(body), max_chars=120)
    assert len(end_window) <= 120
    assert end_window.startswith("[... truncated ...]")
    assert not end_window.endswith("[... truncated ...]")


def test_context_builder_anchors_window_on_selected_text_when_cursor_zero() -> None:
    long_body = ("X" * 18000) + "LATE_SELECTION" + ("Y" * 1000)
    ctx = _sample_context(
        scene_markdown=long_body,
        selected_text="LATE_SELECTION",
        cursor_offset=0,
    )
    ctrl = WritingAssistantController(_FakeBackend([]))
    messages = ctrl.build_messages(WritingAssistantRequest("Polish this.", ctx, ()))
    system_msg = messages[0]["content"]
    assert "LATE_SELECTION" in system_msg
    assert "<selected_passage>\nLATE_SELECTION\n</selected_passage>" in system_msg
    assert "[... truncated ...]" in system_msg
    assert len(system_msg) < 18500


@pytest.mark.asyncio
async def test_stream_turn_records_ephemeral_thread_and_builds_handoff() -> None:
    backend = _FakeBackend(["Tighter ", "version."])
    ctrl = WritingAssistantController(backend)
    ctx = WritingSceneContext(
        source="local",
        project_id="p1",
        project_title="Novel",
        project_genre=None,
        project_synopsis=None,
        chapter_title="Ch 1",
        chapter_synopsis=None,
        scene_id="s1",
        scene_title="Scene 1",
        scene_markdown="Rain fell softly.",
    )
    out = [chunk async for chunk in ctrl.stream_turn(ctx, "Critique opening")]
    assert "".join(out) == "Tighter version."
    thread = ctrl.get_thread("local", "s1")
    assert [(t.role, t.content) for t in thread] == [
        ("user", "Critique opening"),
        ("assistant", "Tighter version."),
    ]
    payload = ctrl.build_console_handoff_payload(ctx)
    assert payload.source == "writing"
    assert payload.item_type == "writing-scene"
    assert payload.source_id == "s1"
    assert payload.source_owner == "local"
    assert payload.runtime_backend == "local"
    assert payload.display_summary
    assert payload.suggested_prompt
    assert "Rain fell softly." in payload.body
    assert "Tighter version." in payload.body


@pytest.mark.asyncio
async def test_per_scene_and_source_thread_isolation_and_clear() -> None:
    backend = _FakeBackend(["Reply A"])
    ctrl = WritingAssistantController(backend)

    local_s1 = _sample_context(source="local", scene_id="s1")
    server_s1 = _sample_context(source="server", scene_id="s1")

    _ = [c async for c in ctrl.stream_turn(local_s1, "First prompt")]
    backend.chunks = ["Reply B"]
    _ = [c async for c in ctrl.stream_turn(local_s1, "Follow-up")]
    backend.chunks = ["Server reply"]
    _ = [c async for c in ctrl.stream_turn(server_s1, "Server prompt")]

    # Second request for local/s1 carries the prior turn as history.
    assert len(backend.requests) == 3
    assert [(t.role, t.content) for t in backend.requests[1].history] == [
        ("user", "First prompt"),
        ("assistant", "Reply A"),
    ]
    assert backend.requests[2].history == ()

    assert len(ctrl.get_thread("local", "s1")) == 4
    assert len(ctrl.get_thread("server", "s1")) == 2
    assert ctrl.get_thread("local", "s2") == []

    ctrl.clear_thread("local", "s1")
    assert ctrl.get_thread("local", "s1") == []
    assert len(ctrl.get_thread("server", "s1")) == 2


@pytest.mark.asyncio
async def test_cancel_stops_streaming_and_omits_incomplete_turn() -> None:
    backend = _FakeBackend(["Part 1 ", "Part 2 ", "Part 3"])
    ctrl = WritingAssistantController(backend)
    ctx = _sample_context()

    received: list[str] = []
    async for chunk in ctrl.stream_turn(ctx, "Critique"):
        received.append(chunk)
        ctrl.cancel()

    assert received == ["Part 1 "]
    assert backend.cancelled is True
    assert ctrl.get_thread("local", "s1") == []


@pytest.mark.asyncio
async def test_gateway_backend_streams_and_falls_back_to_non_streaming_on_error() -> None:
    config = {
        "chat_defaults": {"provider": "openai", "model": "gpt-4o-mini"},
        "api_settings": {"openai": {"api_key": "sk-test-valid-key-123456"}},
    }
    gateway = _FakeGateway(
        stream_chunks=["ignored"],
        non_stream_chunks=["Recovered ", "without streaming."],
        fail_streaming=True,
    )
    backend = GatewayWritingAssistantBackend(
        config_provider=lambda: config,
        gateway=gateway,
        environ={},
    )
    assert isinstance(backend, WritingAssistantBackend)
    assert backend.capabilities() == WritingAssistantCapabilities(
        supports_tools=False,
        supports_background_jobs=False,
    )

    ctrl = WritingAssistantController(backend)
    ctx = _sample_context(scene_markdown="Fog drifted over the docks.")
    chunks = [chunk async for chunk in ctrl.stream_turn(ctx, "Tighten imagery")]
    assert "".join(chunks) == "Recovered without streaming."

    assert len(gateway.resolved_selections) == 2
    assert gateway.resolved_selections[0].streaming is True
    assert gateway.resolved_selections[1].streaming is False
    assert len(gateway.stream_calls) == 2
    assert gateway.stream_calls[0]["route"] is None
    assert gateway.stream_calls[1]["route"] is None
    assert gateway.stream_calls[0]["streaming"] is True
    assert gateway.stream_calls[1]["streaming"] is False


@pytest.mark.asyncio
async def test_gateway_backend_non_streaming_retry_failure_propagates() -> None:
    config = {
        "chat_defaults": {"provider": "openai", "model": "gpt-4o-mini"},
        "api_settings": {"openai": {"api_key": "sk-test-valid-key-123456"}},
    }
    gateway = _FakeGateway(fail_streaming=True, fail_non_streaming=True)
    backend = GatewayWritingAssistantBackend(
        config_provider=lambda: config,
        gateway=gateway,
        environ={},
    )
    ctrl = WritingAssistantController(backend)
    ctx = _sample_context()

    with pytest.raises(RuntimeError, match="Non-streaming request failed"):
        _ = [c async for c in ctrl.stream_turn(ctx, "Review")]

    assert len(gateway.stream_calls) == 2
    assert ctrl.get_thread("local", "s1") == []


@pytest.mark.asyncio
async def test_gateway_backend_cancel_stops_without_fallback() -> None:
    config = {
        "chat_defaults": {"provider": "openai", "model": "gpt-4o-mini"},
        "api_settings": {"openai": {"api_key": "sk-test-valid-key-123456"}},
    }
    gateway = _FakeGateway(stream_chunks=["First ", "Second ", "Third"])
    backend = GatewayWritingAssistantBackend(
        config_provider=lambda: config,
        gateway=gateway,
        environ={},
    )
    req = WritingAssistantRequest("Tighten", _sample_context(), ())

    seen: list[str] = []
    async for chunk in backend.stream_reply(req):
        seen.append(chunk)
        backend.cancel()

    assert seen == ["First "]
    assert len(gateway.stream_calls) == 1


def test_gateway_backend_resolve_provider_label_unconfigured_and_configured() -> None:
    empty_backend = GatewayWritingAssistantBackend(
        config_provider=lambda: {},
        environ={},
    )
    label, block_reason = empty_backend.resolve_provider_label()
    assert label
    assert block_reason is not None
    assert "Settings" in block_reason

    missing_key_config = {
        "chat_defaults": {"provider": "openai", "model": "gpt-4o-mini"},
    }
    missing_key_backend = GatewayWritingAssistantBackend(
        config_provider=lambda: missing_key_config,
        environ={},
    )
    label2, block_reason2 = missing_key_backend.resolve_provider_label()
    assert "gpt-4o-mini" in label2
    assert block_reason2 is not None

    ready_config = {
        "chat_defaults": {"provider": "openai", "model": "gpt-4o-mini"},
        "api_settings": {"openai": {"api_key": "sk-test-valid-key-123456"}},
    }
    ready_backend = GatewayWritingAssistantBackend(
        config_provider=lambda: ready_config,
        environ={},
    )
    label3, block_reason3 = ready_backend.resolve_provider_label()
    assert "gpt-4o-mini" in label3
    assert block_reason3 is None


def test_gateway_backend_resolve_provider_label_blocks_missing_model_for_non_llamacpp() -> (
    None
):
    openai_missing_model = GatewayWritingAssistantBackend(
        config_provider=lambda: {
            "chat_defaults": {"provider": "openai"},
            "api_settings": {"openai": {"api_key": "sk-test-valid-key-123456"}},
        },
        environ={},
    )
    label_openai, reason_openai = openai_missing_model.resolve_provider_label()
    assert "OpenAI" in label_openai
    assert "default model" not in label_openai
    assert reason_openai == "Select a model in Settings before sending."

    ollama_missing_model = GatewayWritingAssistantBackend(
        config_provider=lambda: {"chat_defaults": {"provider": "ollama"}},
        environ={},
    )
    label_ollama, reason_ollama = ollama_missing_model.resolve_provider_label()
    assert "Ollama" in label_ollama
    assert reason_ollama == "Select a model in Settings before sending."

    llamacpp_without_model = GatewayWritingAssistantBackend(
        config_provider=lambda: {"chat_defaults": {"provider": "llama_cpp"}},
        environ={},
    )
    label_llama, reason_llama = llamacpp_without_model.resolve_provider_label()
    assert "default model" in label_llama
    assert reason_llama is None

    local_llamacpp_without_model = GatewayWritingAssistantBackend(
        config_provider=lambda: {"chat_defaults": {"provider": "local_llamacpp"}},
        environ={},
    )
    label_local, reason_local = local_llamacpp_without_model.resolve_provider_label()
    assert "default model" in label_local
    assert reason_local is None


def test_writing_modules_package_exports_preserve_existing_and_add_assistant() -> None:
    from tldw_chatbook.UI import Writing_Modules

    for symbol in (
        "WritingController",
        "WritingSessionState",
        "WritingAssistantBackend",
        "WritingAssistantCapabilities",
        "WritingAssistantController",
        "WritingAssistantRequest",
        "WritingChatTurn",
        "WritingSceneContext",
        "GatewayWritingAssistantBackend",
        "truncate_scene_window",
    ):
        assert hasattr(Writing_Modules, symbol), f"Missing export: {symbol}"


@pytest.mark.asyncio
async def test_gateway_backend_mid_stream_failure_surfaces_without_splicing_retry() -> None:
    config = {
        "chat_defaults": {"provider": "openai", "model": "gpt-4o-mini"},
        "api_settings": {"openai": {"api_key": "sk-test-valid-key-123456"}},
    }
    gateway = _FakeGateway(
        stream_chunks=["Hello ", "dropped"],
        non_stream_chunks=["Completely different phrasing."],
        fail_after_first_chunk=True,
    )
    backend = GatewayWritingAssistantBackend(
        config_provider=lambda: config,
        gateway=gateway,
        environ={},
    )
    ctrl = WritingAssistantController(backend)
    ctx = _sample_context()

    received: list[str] = []
    with pytest.raises(RuntimeError, match="Mid-stream disconnect"):
        async for chunk in ctrl.stream_turn(ctx, "Continue"):
            received.append(chunk)

    assert received == ["Hello "]
    assert len(gateway.stream_calls) == 1
    assert ctrl.get_thread("local", "s1") == []


@pytest.mark.asyncio
async def test_gateway_backend_honors_llamacpp_config_and_env_overrides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("TLDW_CONSOLE_LLAMA_CPP_BASE_URL", raising=False)
    config = {
        "chat_defaults": {"provider": "llama_cpp"},
        "api_settings": {"llama_cpp": {"base_url": "http://127.0.0.1:9099"}},
        "console": {"llama_cpp_base_url_override": "http://127.0.0.1:18080"},
    }
    gateway = _FakeGateway(stream_chunks=["Local reply."])
    backend = GatewayWritingAssistantBackend(
        config_provider=lambda: config,
        gateway=gateway,
        environ={},
    )
    req = WritingAssistantRequest("Critique", _sample_context(), ())
    chunks = [chunk async for chunk in backend.stream_reply(req)]
    assert chunks == ["Local reply."]
    assert gateway.resolved_selections[0].base_url == "http://127.0.0.1:18080"

    monkeypatch.setenv("TLDW_CONSOLE_LLAMA_CPP_BASE_URL", "http://127.0.0.1:19090")
    chunks_env = [chunk async for chunk in backend.stream_reply(req)]
    assert chunks_env == ["Local reply."]
    assert gateway.resolved_selections[1].base_url == "http://127.0.0.1:19090"


@pytest.mark.asyncio
async def test_gateway_backend_logs_error_type_without_secrets_or_prose() -> None:
    from loguru import logger as loguru_logger

    captured: list[tuple[str, dict[str, Any], Any]] = []
    sink_id = loguru_logger.add(
        lambda message: captured.append(
            (str(message), dict(message.record["extra"]), message.record["exception"])
        ),
        level="WARNING",
    )
    try:
        # 1. resolve_provider_label exception path must not log secrets or tracebacks.
        def _broken_config() -> dict[str, Any]:
            raise ValueError("secret leak sk-label-secret-999")

        broken_backend = GatewayWritingAssistantBackend(
            config_provider=_broken_config,
            environ={},
        )
        label, reason = broken_backend.resolve_provider_label()
        assert label == "Unconfigured"
        assert reason is not None

        # 2. stream_reply pre-emission fallback warning must not log secrets, raw
        # error body, manuscript prose, or traceback frames.
        config = {
            "chat_defaults": {"provider": "openai", "model": "gpt-4o-mini"},
            "api_settings": {"openai": {"api_key": "sk-test-secret-api-key-777"}},
        }

        class _LeakyErrorGateway(_FakeGateway):
            async def stream_chat(
                self,
                resolution: _FakeResolution,
                messages: list[dict[str, str]],
                *,
                route: Any = None,
            ):
                if resolution.streaming:
                    raise RuntimeError("raw provider body sk-raw-error-secret-888")
                yield "Recovered."

        gateway = _LeakyErrorGateway()
        backend = GatewayWritingAssistantBackend(
            config_provider=lambda: config,
            gateway=gateway,
            environ={},
        )
        ctx = _sample_context(scene_markdown="PRIVATE_MANUSCRIPT_SENTINEL prose.")
        chunks = [
            chunk
            async for chunk in backend.stream_reply(
                WritingAssistantRequest("PRIVATE_PROMPT_SENTINEL", ctx, ())
            )
        ]
        assert chunks == ["Recovered."]
    finally:
        loguru_logger.remove(sink_id)

    writing_records = [
        (rendered, extra, exc)
        for rendered, extra, exc in captured
        if extra.get("module") == "WritingAssistantController"
    ]
    assert len(writing_records) >= 2
    error_types = {extra.get("error_type") for _rendered, extra, _exc in writing_records}
    assert {"ValueError", "RuntimeError"}.issubset(error_types)
    for rendered, _extra, exc in writing_records:
        assert exc is None
        assert "Traceback" not in rendered
        for forbidden in (
            "sk-label-secret-999",
            "sk-test-secret-api-key-777",
            "sk-raw-error-secret-888",
            "PRIVATE_MANUSCRIPT_SENTINEL",
            "PRIVATE_PROMPT_SENTINEL",
        ):
            assert forbidden not in rendered


@pytest.mark.asyncio
async def test_gateway_backend_unready_resolution_and_aclose_ownership() -> None:
    config = {
        "chat_defaults": {"provider": "openai", "model": "gpt-4o-mini"},
        "api_settings": {"openai": {"api_key": "sk-test-valid-key-123456"}},
    }
    injected = _FakeGateway(ready=False, visible_copy="API key rejected.")
    backend_injected = GatewayWritingAssistantBackend(
        config_provider=lambda: config,
        gateway=injected,
        environ={},
    )
    with pytest.raises(RuntimeError, match="API key rejected."):
        _ = [
            c
            async for c in backend_injected.stream_reply(
                WritingAssistantRequest("Check", _sample_context(), ())
            )
        ]
    await backend_injected.aclose()
    assert injected.closed is False

    owned = _FakeGateway(stream_chunks=["ok"])
    backend_owned = GatewayWritingAssistantBackend(
        config_provider=lambda: config,
        gateway_factory=lambda: owned,
        environ={},
    )
    chunks = [
        c
        async for c in backend_owned.stream_reply(
            WritingAssistantRequest("Check", _sample_context(), ())
        )
    ]
    assert chunks == ["ok"]
    await backend_owned.aclose()
    assert owned.closed is True


@pytest.mark.asyncio
async def test_empty_prompt_is_noop_and_clear_cancels_active_stream() -> None:
    backend = _FakeBackend(["One ", "Two"])
    ctrl = WritingAssistantController(backend)
    ctx = _sample_context()

    empty_out = [c async for c in ctrl.stream_turn(ctx, "   ")]
    assert empty_out == []
    assert backend.requests == []
    assert ctrl.get_thread("local", "s1") == []

    seen: list[str] = []
    async for chunk in ctrl.stream_turn(ctx, "Critique"):
        seen.append(chunk)
        ctrl.clear_thread("local", "s1")

    assert seen == ["One "]
    assert backend.cancelled is True
    assert ctrl.get_thread("local", "s1") == []


@pytest.mark.asyncio
async def test_console_handoff_includes_active_streaming_exchange() -> None:
    backend = _FakeBackend(["Partial ", "ending."])
    ctrl = WritingAssistantController(backend)
    ctx = _sample_context()

    handoff_mid_stream = None
    async for chunk in ctrl.stream_turn(ctx, "Tighten this paragraph"):
        if chunk == "Partial ":
            handoff_mid_stream = ctrl.build_console_handoff_payload(ctx)
            ctrl.cancel()

    assert handoff_mid_stream is not None
    assert "**User:** Tighten this paragraph" in handoff_mid_stream.body
    assert "**Assistant:** Partial " in handoff_mid_stream.body

    # After cancellation, pending turn is cleared and excluded from subsequent handoffs.
    after_cancel = ctrl.build_console_handoff_payload(ctx)
    assert "Tighten this paragraph" not in after_cancel.body
