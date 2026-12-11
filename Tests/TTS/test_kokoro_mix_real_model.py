"""A recipe speaks through the real kokoro-onnx model as one blended voice.

Skipped unless KOKORO_TEST_MODEL_PATH and KOKORO_TEST_VOICES_PATH name a real
ONNX model and voices file (chatbook's default file names differ from the
upstream release's, so the paths come from the environment).
"""

import os
from pathlib import Path

import numpy as np
import pytest

from tldw_chatbook.TTS.audio_schemas import OpenAISpeechRequest
from tldw_chatbook.TTS.backends.kokoro import KokoroTTSBackend

MODEL = os.environ.get("KOKORO_TEST_MODEL_PATH", "")
VOICES = os.environ.get("KOKORO_TEST_VOICES_PATH", "")

pytestmark = pytest.mark.skipif(
    not (MODEL and VOICES and Path(MODEL).is_file() and Path(VOICES).is_file()),
    reason="KOKORO_TEST_MODEL_PATH / KOKORO_TEST_VOICES_PATH do not name model files",
)


@pytest.mark.asyncio
async def test_recipe_speaks_through_real_onnx_model(tmp_path):
    pytest.importorskip("kokoro_onnx")
    backend = KokoroTTSBackend(
        {
            "KOKORO_USE_ONNX": True,
            "KOKORO_MODEL_PATH": MODEL,
            "KOKORO_VOICES_JSON_PATH": VOICES,
            "KOKORO_VOICE_DIR_PT": str(tmp_path),
        }
    )

    async def speak(voice):
        request = OpenAISpeechRequest(
            input="Hello there.", model="kokoro", voice=voice, response_format="pcm"
        )
        data = b"".join([chunk async for chunk in backend.generate_speech_stream(request)])
        return np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32767

    try:
        await backend.initialize()
        assert backend.use_onnx and backend.kokoro_instance is not None
        mixed = await speak("af_nicole+af_aoede(0.2)")
        sources = [await speak("af_nicole"), await speak("af_aoede")]
    finally:
        await backend.close()
    for samples in (mixed, *sources):
        assert np.abs(samples).max() > 0.01
    for source in sources:
        assert mixed.shape != source.shape or not np.array_equal(mixed, source)
