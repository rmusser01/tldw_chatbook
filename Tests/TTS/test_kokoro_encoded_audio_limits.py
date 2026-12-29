"""A Kokoro request that yields no complete clip must fail, not end with partial or
empty output: at the audio budget, after a failed conversion, and without any audio.
"""

import tempfile
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock

import numpy as np
import pytest
from loguru import logger

from Tests.TTS.owned_output_fakes import forbid_native_audio  # noqa: F401
from Tests.TTS_Events.test_spoken_feedback_streaming import _RecordingSink
from tldw_chatbook.Event_Handlers.STTS_Events.stts_events import (
    STTSEventHandler,
    STTSPlaygroundGenerateEvent,
)
from tldw_chatbook.Event_Handlers.TTS_Events import tts_events
from tldw_chatbook.TTS import STTSPlaygroundRequest, audio_output_runs
from tldw_chatbook.TTS.adapter_registry import TTSAdapterRegistry
from tldw_chatbook.TTS.adapter_types import TTSOperationError
from tldw_chatbook.TTS.audio_output_ownership import AudioOutputOwnership
from tldw_chatbook.TTS.audio_schemas import OpenAISpeechRequest
from tldw_chatbook.TTS.backends import kokoro
from tldw_chatbook.TTS.effective_settings import (
    TTSSelectionOverrides,
    TTSStudioDraftSelection,
)
from tldw_chatbook.TTS.kokoro_voice_mix import KOKORO_MIX_VOICES
from tldw_chatbook.TTS.legacy_bridge import legacy_provider_specs
from tldw_chatbook.TTS.preferences import TTSPreferencesSnapshot
from tldw_chatbook.TTS.studio_preferences import StudioTTSPreferencesSnapshot
from tldw_chatbook.TTS.TTS_Generation import TTSService


@pytest.fixture
def make_backend(monkeypatch):
    # One second makes boundary checks cheap without synthesizing a long reply.
    monkeypatch.setattr(
        kokoro, "KOKORO_MAX_ENCODED_AUDIO_SAMPLES", 24000, raising=False
    )

    def build(engine, chunks):
        backend = kokoro.KokoroTTSBackend({"KOKORO_USE_ONNX": engine == "onnx"})
        backend.model_loaded = True
        backend.audio_service = SimpleNamespace(
            convert_audio=AsyncMock(return_value=b"complete encoded file")
        )
        calls = []
        closed = []

        async def create_stream(_text, *, voice, **_kwargs):
            try:
                for samples in chunks:
                    calls.append(voice)
                    yield samples, 24000
            finally:
                closed.append(voice)

        if engine == "onnx":
            backend.kokoro_instance = SimpleNamespace(
                create_stream=create_stream, voices=KOKORO_MIX_VOICES
            )
        else:
            backend.kokoro_model_pt = object()
            backend._torch = SimpleNamespace(Tensor=type("UnusedTensor", (), {}))
            monkeypatch.setattr(backend, "_download_voice_if_needed", AsyncMock())
            monkeypatch.setattr(backend, "_load_voice_pack", lambda _voice: object())

            def generate(_model, _text, _voice, **_kwargs):
                samples = chunks[len(calls)]
                calls.append("af_heart")
                return samples, "fixture phonemes"

            backend._kokoro_pt_modules = {"generate": generate}
        request = OpenAISpeechRequest(
            input="word " * (150 * len(chunks)),
            model="kokoro",
            voice="af_heart",
            response_format="wav",
        )
        return backend, request, calls, closed

    return build


@pytest.mark.asyncio
@pytest.mark.parametrize("engine", ["onnx", "pytorch"])
async def test_encoded_audio_at_limit_is_complete(make_backend, engine):
    samples = np.linspace(-0.2, 0.2, 24000, dtype=np.float32)
    backend, request, calls, closed = make_backend(
        engine, [samples[:12000], samples[12000:]]
    )
    output = [chunk async for chunk in backend.generate_speech_stream(request)]
    assert output == [b"complete encoded file"]
    assert len(calls) == 2
    actual = backend.audio_service.convert_audio.await_args.args[0]
    np.testing.assert_array_equal(actual, samples)
    if engine == "onnx":
        assert closed == ["af_heart"]


@pytest.mark.asyncio
@pytest.mark.parametrize("engine", ["onnx", "pytorch"])
async def test_encoded_audio_over_limit_stops_without_partial_file(
    make_backend, engine
):
    backend, request, calls, closed = make_backend(
        engine,
        [np.zeros(24000, dtype=np.float32), np.zeros(1), np.zeros(24000)],
    )
    output = []
    with pytest.raises(TTSOperationError, match="Shorten.*PCM") as caught:
        async for chunk in backend.generate_speech_stream(request):
            output.append(chunk)
    assert caught.value.code == "request_invalid"
    assert caught.value.retryable is False
    assert output == []
    assert len(calls) == 2
    backend.audio_service.convert_audio.assert_not_awaited()
    if engine == "onnx":
        assert closed == ["af_heart"]


@pytest.mark.asyncio
@pytest.mark.parametrize("engine", ["onnx", "pytorch"])
async def test_pcm_above_encoded_limit_stays_incremental(make_backend, engine):
    samples = np.full(24000, 0.2, dtype=np.float32)
    backend, request, calls, _ = make_backend(engine, [samples, samples])
    request.response_format = "pcm"
    output = [chunk async for chunk in backend.generate_speech_stream(request)]
    assert len(output) == len(calls) == 2
    assert b"".join(output) == np.int16(np.tile(samples, 2) * 32767).tobytes()
    backend.audio_service.convert_audio.assert_not_awaited()


TEXT = "My private reply."
CONVERTER_ERROR = "Audio conversion failed: /private/clips/tmp1.wav is missing"
AUDIO = np.full(2400, 0.2, dtype=np.float32)
SILENT_REPLY = np.zeros(0, dtype=np.float32)
SELECTION = {
    "provider_id": "kokoro",
    "model_mode": "exact",
    "model_id": "kokoro",
    "voice_mode": "exact",
    "voice_id": "af_heart",
    "speed": 1.0,
}

engines = pytest.mark.parametrize("engine", ["onnx", "pytorch"])


async def _refused(backend, request):
    """Return the error of a reply that must not yield audio or reveal a private path."""
    output, logged = [], []
    sink_id = logger.add(logged.append, diagnose=False)
    try:
        with pytest.raises(TTSOperationError) as caught:
            async for chunk in backend.generate_speech_stream(request):
                output.append(chunk)
    finally:
        logger.remove(sink_id)
    assert b"".join(output) == b""
    assert "tmp1.wav" not in "".join(logged) + str(caught.value)
    return caught.value


@engines
async def test_failed_conversion_says_what_to_install_or_choose(make_backend, engine):
    backend, request, *_ = make_backend(engine, [AUDIO])
    backend.audio_service.convert_audio.side_effect = RuntimeError(CONVERTER_ERROR)
    request.response_format = "mp3"
    error = await _refused(backend, request)
    assert (error.code, error.recovery_action) == ("audio_response_invalid", "use_wav")
    assert error.retryable is False
    for word in ("MP3", "pydub", "audioop-lts", "FFmpeg", "restart", "WAV"):
        assert word in str(error)


@engines
async def test_failed_wav_conversion_does_not_suggest_wav(make_backend, engine):
    backend, request, *_ = make_backend(engine, [AUDIO])
    backend.audio_service.convert_audio.side_effect = RuntimeError(CONVERTER_ERROR)
    error = await _refused(backend, request)
    assert (error.code, error.recovery_action) == ("generation_failed", "retry")


@engines
@pytest.mark.parametrize("response_format", ["mp3", "pcm"])
@pytest.mark.parametrize("chunks", [[], [SILENT_REPLY]], ids=["none", "empty"])
async def test_reply_without_audio_is_a_failure(
    make_backend, engine, response_format, chunks
):
    backend, request, *_ = make_backend(engine, chunks)
    request.response_format = response_format
    error = await _refused(backend, request)
    assert (error.code, error.recovery_action) == ("generation_failed", "edit_request")
    assert "no audio" in str(error)
    backend.audio_service.convert_audio.assert_not_awaited()


@pytest.fixture
def clip_folder(monkeypatch, tmp_path):
    """An empty temporary folder; both handlers create their clips there."""
    folder = tmp_path / "clips"
    folder.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(folder))
    return folder


@asynccontextmanager
async def _speech_service(backend, response_format):
    class Manager:
        async def get_backend(self, _internal_id):
            return backend

        async def close_all_backends(self):
            pass

    service = TTSService(
        TTSAdapterRegistry(
            specs=legacy_provider_specs(
                {"app_tts": {}}, manager_factory=lambda *_: Manager()
            ),
            aliases={},
        ),
        preferences_snapshot=TTSPreferencesSnapshot(
            **SELECTION, response_format=response_format
        ),
        studio_preferences_loader=StudioTTSPreferencesSnapshot,
    )
    try:
        yield service
    finally:
        await service.close()
        await service.wait_closed()


@engines
@pytest.mark.parametrize(
    ("audio", "advice"),
    [(AUDIO, "choose WAV"), (SILENT_REPLY, "Adjust the text")],
    ids=["conversion", "no audio"],
)
async def test_speech_lab_reports_the_failure_and_keeps_no_clip(
    make_backend, clip_folder, engine, audio, advice
):
    backend, *_ = make_backend(engine, [audio])
    backend.audio_service.convert_audio.side_effect = RuntimeError(CONVERTER_ERROR)
    notices = []
    handler = STTSEventHandler(
        SimpleNamespace(notify=lambda text, severity: notices.append((text, severity)))
    )
    request = STTSPlaygroundRequest(
        operation_id="failed-clip",
        provider_id="kokoro",
        model_id="kokoro",
        text=TEXT,
        voice_id="af_heart",
        response_format="mp3",
        studio_draft=TTSStudioDraftSelection(
            TTSSelectionOverrides(**SELECTION, response_format="mp3"), base_revision=0
        ),
        studio_preferences=StudioTTSPreferencesSnapshot(),
    )
    async with _speech_service(backend, "mp3") as service:
        handler._stts_service = service
        try:
            await handler.handle_playground_generate(
                STTSPlaygroundGenerateEvent(request)
            )
            [(notice, severity)] = notices
            assert severity == "error"
            assert advice in notice
            assert TEXT not in notice and "tmp1.wav" not in notice
            assert handler._current_playground_artifact is None
            assert list(clip_folder.iterdir()) == []
        finally:
            await handler.cleanup_tts_resources()


class _Console(tts_events.TTSEventHandler):
    def __init__(self, service):
        super().__init__()
        self.app = SimpleNamespace(audio_output=AudioOutputOwnership())
        self._tts_service = service
        self.results = []

    async def post_message(self, message):
        if isinstance(message, tts_events.TTSCompleteEvent):
            self.results.append(message)


@engines
@pytest.mark.parametrize(
    ("audio", "response_format", "live", "advice"),
    [
        (AUDIO, "mp3", False, "choose WAV"),
        (SILENT_REPLY, "mp3", False, "change the text"),
        (SILENT_REPLY, "pcm", True, "failed"),
    ],
    ids=["conversion", "no audio", "no live audio"],
)
async def test_console_reports_the_failure_and_keeps_no_clip(
    make_backend, monkeypatch, clip_folder, engine, audio, response_format, live, advice
):
    backend, *_ = make_backend(engine, [audio])
    backend.audio_service.convert_audio.side_effect = RuntimeError(CONVERTER_ERROR)
    monkeypatch.setattr(tts_events, "sink_available", lambda: live)
    monkeypatch.setattr(audio_output_runs, "StreamingPcmSink", _RecordingSink)
    async with _speech_service(backend, response_format) as service:
        handler = _Console(service)
        try:
            await handler._generate_tts(TEXT, "failed-clip", None)
            [result] = handler.results
            assert result.error and advice in result.error
            assert TEXT not in result.error and "tmp1.wav" not in result.error
            assert result.audio_file is None
            assert handler._audio_files == {}
            assert list(clip_folder.iterdir()) == []
        finally:
            await handler.cleanup_tts_resources()
