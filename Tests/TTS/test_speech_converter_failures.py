"""A failed converter must say what helps, and keep its own text out of the log."""

import asyncio
import subprocess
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

PRIVATE_PATH = "/private/books/tmp1.wav"


@pytest.fixture
def logged():
    lines = []
    sink_id = logger.add(lines.append, diagnose=False)
    yield lines
    logger.remove(sink_id)


class _Clip:
    """Stand in for pydub's AudioSegment, which is not installed everywhere."""

    frame_rate = 24000
    channels = 1

    def __init__(self, error=None, fails_on=()):
        self.error = error
        self.fails_on = fails_on
        self.exported = []

    def _step(self, name):
        if name in self.fails_on:
            raise self.error
        return self

    def empty(self):
        return self

    def from_wav(self, _source):
        return self._step("load")

    def from_file(self, _source, **_kwargs):
        return self._step("load")

    def export(self, target, **_kwargs):
        self.exported.append(target)
        return self._step("export")

    def __add__(self, _other):
        return self

    def __len__(self):
        return 1000


@pytest.mark.parametrize("audio_format", ["mp3", "opus", "aac", "flac"])
async def test_omnivoice_without_ffmpeg_says_to_choose_wav(monkeypatch, audio_format):
    # pydub starts FFmpeg for every format but WAV and raw, so FLAC needs it too.
    no_ffmpeg = FileNotFoundError(2, "No such file or directory", "ffmpeg")
    monkeypatch.setattr(audio_service, "PYDUB_AVAILABLE", True)
    monkeypatch.setattr(
        audio_service, "AudioSegment", _Clip(no_ffmpeg, {"export"}), raising=False
    )
    with pytest.raises(TTSOperationError) as caught:
        await OmniVoiceOnnxTTSBackend({})._convert_format(
            np.full(240, 0.2, dtype=np.float32), audio_format
        )
    error = caught.value
    assert (error.code, error.recovery_action, error.retryable) == (
        "audio_response_invalid",
        "use_wav",
        False,
    )
    speech_lab = STTSEventHandler._generation_error_copy(error)
    console = TTSEventHandler._tts_error_copy(error)
    assert "FFmpeg" in speech_lab
    for text in (speech_lab, console):
        assert "choose WAV" in text
        assert "retry" not in text.lower()


def test_failed_normalization_logs_only_the_error_type(monkeypatch, logged):
    clip = _Clip(PermissionError(f"cannot open {PRIVATE_PATH}"), {"load"})
    monkeypatch.setitem(sys.modules, "pydub", SimpleNamespace(AudioSegment=clip))
    assert AudioBookGenerator._normalize_audio(None, b"clip", "wav", -20.0) == b"clip"
    log = "".join(logged)
    assert "PermissionError" in log
    assert PRIVATE_PATH not in log


@pytest.mark.parametrize(
    ("clip", "outcome", "made", "reason"),
    [
        (_Clip(), 183, True, "exit code 183"),
        (_Clip(), subprocess.TimeoutExpired([PRIVATE_PATH], 1), True, "timed out"),
        (_Clip(PermissionError(PRIVATE_PATH), {"load"}), 0, False, "PermissionError"),
    ],
    ids=["exit-code", "timeout", "exception"],
)
async def test_failed_chapter_markers_log_only_the_reason(
    monkeypatch, tmp_path, logged, clip, outcome, made, reason
):
    def run(command, **_kwargs):
        if isinstance(outcome, Exception):
            raise outcome
        return subprocess.CompletedProcess(command, outcome, "", PRIVATE_PATH)

    monkeypatch.setattr(audio_service, "PYDUB_AVAILABLE", True)
    monkeypatch.setattr(audio_service, "AudioSegment", clip, raising=False)
    monkeypatch.setattr(subprocess, "run", run)
    assert made is await audio_service.AudioService().create_m4b_with_chapters(
        [PRIVATE_PATH], ["One"], str(tmp_path / "book.m4b")
    )
    log = "".join(logged)
    assert reason in log
    assert PRIVATE_PATH not in log


async def test_added_chapter_markers_are_kept(monkeypatch, tmp_path, logged):
    clip = _Clip()
    monkeypatch.setattr(audio_service, "PYDUB_AVAILABLE", True)
    monkeypatch.setattr(audio_service, "AudioSegment", clip, raising=False)
    monkeypatch.setattr(
        subprocess, "run", lambda command, **_: subprocess.CompletedProcess(command, 0)
    )
    book = str(tmp_path / "book.m4b")
    assert await audio_service.AudioService().create_m4b_with_chapters(
        [PRIVATE_PATH], ["One"], book
    )
    # The fallback without chapters would write over the finished book.
    assert len(clip.exported) == 1 and book not in clip.exported
    assert "could not add the chapters" not in "".join(logged)


@pytest.mark.parametrize(
    ("outcome", "reason"),
    [(183, "exit code 183"), (PermissionError(PRIVATE_PATH), "PermissionError")],
    ids=["exit-code", "exception"],
)
async def test_failed_playground_conversion_logs_only_the_reason(
    monkeypatch, tmp_path, logged, outcome, reason
):
    async def start(*_command, **_kwargs):
        if isinstance(outcome, Exception):
            raise outcome

        async def communicate():
            return b"", f"{PRIVATE_PATH}: Invalid data".encode()

        return SimpleNamespace(returncode=outcome, communicate=communicate)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", start)
    source = tmp_path / "clip.wav"
    assert await STTSEventHandler._convert_audio_format(None, source, "mp3") is None
    log = "".join(logged)
    assert reason in log
    assert PRIVATE_PATH not in log
