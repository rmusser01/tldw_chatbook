"""Synthesize bytes for Chatbook's local Audio and Media Reader surfaces."""

from __future__ import annotations

_LOCAL_MODEL_IDS = {
    "kokoro": "local_kokoro_default_onnx",
    "chatterbox": "local_chatterbox_default",
    "alltalk": "alltalk_default",
    "higgs": "local_higgs_default",
}

_CONTENT_TYPES = {
    "mp3": "audio/mpeg",
    "opus": "audio/opus",
    "aac": "audio/aac",
    "flac": "audio/flac",
    "wav": "audio/wav",
    "pcm": "application/octet-stream",
}


def speech_provider_for_model(model: str) -> str:
    """Return the provider name used in local speech metadata."""
    normalized = str(model or "").strip().lower()
    if normalized in _LOCAL_MODEL_IDS:
        return normalized
    if normalized.startswith("elevenlabs"):
        return "elevenlabs"
    return "openai"


def _internal_model_id(model: str) -> str:
    normalized = str(model or "").strip().lower()
    if normalized in {"tts-1", "tts-1-hd"}:
        from tldw_chatbook.TTS.legacy_bridge import openai_internal_model_id

        return openai_internal_model_id(normalized)
    if normalized.startswith("elevenlabs"):
        return f"elevenlabs_{normalized}"
    return _LOCAL_MODEL_IDS.get(normalized, normalized)


def speech_content_type(response_format: str) -> str:
    """Return the MIME type published by the local speech download surfaces."""
    return _CONTENT_TYPES.get(response_format, "application/octet-stream")


async def generate_local_speech(
    *,
    text: str,
    model: str,
    voice: str,
    response_format: str,
    stream: bool,
    speed: float | None,
) -> bytes:
    """Collect a local speech request from the application's bound TTS service."""
    from tldw_chatbook.TTS import OpenAISpeechRequest, get_tts_service

    service = await get_tts_service()
    request = OpenAISpeechRequest(
        model=model,
        input=text,
        voice=voice,
        response_format=response_format,  # type: ignore[arg-type]
        stream=stream,
        speed=speed or 1.0,
    )
    chunks = [
        bytes(chunk)
        async for chunk in service.generate_audio_stream(
            request, _internal_model_id(model)
        )
    ]
    return b"".join(chunks)
