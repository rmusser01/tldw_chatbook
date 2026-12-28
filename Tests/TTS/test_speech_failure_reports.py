"""A failed clip must say what helps, and must not put a private path in the log."""

import sys
from types import SimpleNamespace

import numpy as np
import pytest
from loguru import logger

from tldw_chatbook.Event_Handlers.STTS_Events.stts_events import STTSEventHandler
from tldw_chatbook.Event_Handlers.TTS_Events.tts_events import TTSEventHandler
from tldw_chatbook.TTS import audio_service
from tldw_chatbook.TTS.adapter_types import TTSOperationError
from tldw_chatbook.TTS.audiobook_generator import AudioBookGenerator
from tldw_chatbook.TTS.backends.omnivoice import OmniVoiceOnnxTTSBackend


def _shown(error):
    """Return what Speech Lab and the Console tell the user about this error."""
    texts = (
        STTSEventHandler._generation_error_copy(error),
        TTSEventHandler._tts_error_copy(error),
    )
    assert not any("retry" in text.lower() for text in texts), texts
    return texts


@pytest.fixture
def logged():
    lines = []
    sink_id = logger.add(lines.append, diagnose=False)
    yield lines
    logger.remove(sink_id)


async def _refused(audio_format):
    """Return the error of an OmniVoice clip that cannot be made in this format."""
    with pytest.raises(TTSOperationError) as caught:
        await OmniVoiceOnnxTTSBackend({})._convert_format(
            np.full(240, 0.2, dtype=np.float32), audio_format
        )
    return caught.value


async def test_missing_converter_says_what_to_install_or_choose(monkeypatch):
    monkeypatch.setattr(audio_service, "PYDUB_AVAILABLE", False)
    error = await _refused("mp3")
    assert "soundfile" not in str(error)
    for text in _shown(error):
        for word in ("pydub", "FFmpeg", "audioop-lts", "restart", "choose WAV"):
            assert word in text


async def test_missing_flac_converter_also_names_soundfile(monkeypatch):
    monkeypatch.setattr(audio_service, "PYDUB_AVAILABLE", False)
    monkeypatch.setattr(audio_service, "SOUNDFILE_AVAILABLE", False)
    for text in _shown(await _refused("flac")):
        assert "or soundfile" in text


async def test_converter_without_packages_names_every_package(monkeypatch):
    monkeypatch.setattr(audio_service, "PYDUB_AVAILABLE", False)
    with pytest.raises(RuntimeError) as caught:
        await audio_service.AudioService().convert_audio(b"\0\0", "mp3", "pcm")
    for word in ("pydub", "FFmpeg", "audioop-lts", "restart", "choose WAV"):
        assert word in str(caught.value)


async def test_unsupported_format_says_to_choose_another():
    speech_lab, console = _shown(await _refused("wma"))
    assert "supported formats: mp3, wav" in speech_lab
    assert "format" in console and "choose WAV" in console


def test_skipped_audiobook_normalization_names_every_package(monkeypatch, logged):
    monkeypatch.setitem(sys.modules, "pydub", None)
    assert AudioBookGenerator._normalize_audio(None, b"clip", "wav", -20.0) == b"clip"
    assert "pydub" in logged[-1] and "audioop-lts" in logged[-1]


@pytest.mark.parametrize(
    ("pydub", "error_type"),
    [(True, PermissionError), (True, FileNotFoundError), (False, PermissionError)],
    ids=["pydub", "no-ffmpeg", "soundfile"],
)
async def test_failed_conversion_logs_the_error_type_without_its_text(
    monkeypatch, logged, pydub, error_type
):
    private_path = "/private/clips/tmp1.wav"

    def fail(*_args, **_kwargs):
        raise error_type(f"cannot open {private_path}")

    monkeypatch.setattr(audio_service, "PYDUB_AVAILABLE", pydub)
    monkeypatch.setattr(audio_service, "SOUNDFILE_AVAILABLE", True)
    monkeypatch.setattr(
        audio_service, "AudioSegment", SimpleNamespace(from_wav=fail), raising=False
    )
    monkeypatch.setattr(
        audio_service, "sf", SimpleNamespace(write=fail), raising=False
    )
    # OmniVoice logs the converter's error again, with its traceback.
    error = await _refused("flac")
    log = "".join(logged)
    assert error_type.__name__ in log
    assert ("FFmpeg is not installed" in log) is (error_type is FileNotFoundError)
    assert private_path not in log + str(error)
