"""TASK-59126: OpenAI ends its speech models on 6 January 2027.

Its refusal used to read "TTS is not configured; open STTS Settings", which
sends people looking for a mistake they did not make.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime

import httpx
import pytest

from tldw_chatbook.Event_Handlers.STTS_Events.stts_events import STTSEventHandler
from tldw_chatbook.Event_Handlers.TTS_Events.tts_events import TTSEventHandler
from tldw_chatbook.TTS import openai_compatible_config as openai_config
from tldw_chatbook.TTS.adapter_types import TTSOperationError
from tldw_chatbook.TTS.audio_schemas import OpenAISpeechRequest
from tldw_chatbook.TTS.backends.openai import OpenAITTSBackend

pytestmark = [pytest.mark.unit, pytest.mark.bootstrap_profile]

_BEFORE = datetime(2027, 1, 5, 23, 59, tzinfo=UTC)
_AFTER = datetime(2027, 1, 6, tzinfo=UTC)
_CUSTOM = "http://127.0.0.1:8080/v1/audio/speech"


@pytest.fixture
def at(monkeypatch: pytest.MonkeyPatch):
    def set_clock(moment: datetime) -> None:
        monkeypatch.setattr(openai_config, "_utc_now", lambda: moment)

    return set_clock


async def _speak(
    status: int, *, model: str = "tts-1-hd", voice: str = "nova", url: str | None = None
) -> dict:
    """Send one request to a fake service; return the payload it received."""
    sent: list[dict] = []

    def respond(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return httpx.Response(status, content=b"audio")

    config = {"OPENAI_API_KEY": "test-key"}
    if url:
        config["OPENAI_BASE_URL"] = url
    backend = OpenAITTSBackend(config)
    await backend.client.aclose()
    backend.client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    try:
        request = OpenAISpeechRequest(model=model, input="hello", voice=voice)
        _ = [chunk async for chunk in backend.generate_speech_stream(request)]
    finally:
        await backend.close()
    return sent[0]


@pytest.mark.asyncio
@pytest.mark.parametrize("status", (400, 403, 404, 410))
@pytest.mark.parametrize(
    "model",
    ("tts-1", "tts-1-hd", "gpt-4o-mini-tts", "gpt-4o-mini-tts-2025-12-15", "TTS-1"),
)
async def test_a_refusal_after_the_date_says_that_openai_ended_the_model(
    at, model: str, status: int
) -> None:
    at(_AFTER)

    with pytest.raises(TTSOperationError) as caught:
        await _speak(status, model=model)

    for copy in (
        TTSEventHandler._tts_error_copy(caught.value),
        STTSEventHandler._generation_error_copy(caught.value),
        str(caught.value),  # the audiobook pane shows the error itself
    ):
        assert copy == (
            "OpenAI ended its speech models on 6 January 2027. Choose another "
            "provider or voice profile, or point OpenAI at a compatible server "
            "in Settings ▸ Speech & TTS."
        )
    assert TTSEventHandler._tts_outcome_code(caught.value) == "model_invalid"
    assert caught.value.retryable is False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("moment", "status", "overrides"),
    (
        pytest.param(_BEFORE, 404, {}, id="before-the-date"),
        pytest.param(_AFTER, 401, {}, id="a-rejected-key"),
        pytest.param(_AFTER, 429, {}, id="too-many-requests"),
        pytest.param(_AFTER, 503, {}, id="an-outage"),
        pytest.param(_AFTER, 404, {"url": _CUSTOM}, id="a-custom-server"),
        pytest.param(_AFTER, 404, {"model": "newer-tts"}, id="another-model"),
    ),
)
async def test_other_failures_keep_their_own_cause(
    at, moment: datetime, status: int, overrides: dict
) -> None:
    at(moment)

    with pytest.raises(ValueError, match=f"HTTP {status}"):
        await _speak(status, **overrides)


@pytest.mark.asyncio
@pytest.mark.parametrize("url", (None, _CUSTOM))
async def test_the_date_alone_stops_no_request(at, url: str | None) -> None:
    """OpenAI may move the date, and custom servers use these model names."""
    at(_AFTER)

    payload = await _speak(200, url=url)

    assert (payload["model"], payload["voice"]) == ("tts-1-hd", "nova")


@pytest.mark.asyncio
async def test_openai_gets_the_model_and_voice_as_typed() -> None:
    """Every other name became tts-1, so no newer model could ever be used."""
    payload = await _speak(200, model="newer-tts", voice="marin")

    assert (payload["model"], payload["voice"]) == ("newer-tts", "marin")


@pytest.mark.asyncio
async def test_alloy_still_reads_for_a_voice_that_tts_1_lacks() -> None:
    payload = await _speak(200, model="tts-1", voice="marin")

    assert payload["voice"] == "alloy"
