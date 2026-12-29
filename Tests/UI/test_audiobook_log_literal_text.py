"""Titles and errors must reach the audiobook log and its toasts as written.

``[/b]`` made Rich raise, which dropped the line and all after it, and
``[draft]`` was taken for a style and vanished.
"""

import io
import tempfile
import wave

import pytest
from textual.app import App
from textual.widgets import Button, RichLog

from tldw_chatbook.Event_Handlers.STTS_Events.stts_events import (
    STTSAudioBookGenerateEvent,
    STTSEventHandler,
)
from tldw_chatbook.UI.STTS_Window import AudioBookGenerationWidget

pytestmark = [pytest.mark.asyncio, pytest.mark.bootstrap_profile]

TITLE = "[/b] Intro [draft]"
# FFmpeg starts its own messages with such a tag.
ERROR = "[out#0/wav @ 0x600] cannot write [/b]"


class _Host(App[None]):
    def compose(self):
        yield AudioBookGenerationWidget()


class _Speech:
    def __init__(self, error=None):
        self.error = error

    async def generate_audio_stream(self, _request, _model):
        if self.error:
            raise RuntimeError(self.error)
        clip = io.BytesIO()
        with wave.open(clip, "wb") as writer:
            writer.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
            writer.writeframes(b"\x10\x00" * 1000)
        yield clip.getvalue()


async def _generate(monkeypatch, tmp_path, error=None):
    """Make one book in the real widget; return its log, toasts and export state."""
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    app = _Host()
    async with app.run_test(size=(160, 48), notifications=True) as pilot:
        widget = app.query_one(AudioBookGenerationWidget)
        await pilot.pause()
        handler = STTSEventHandler(app)
        handler._stts_service = _Speech(error)
        await handler.handle_audiobook_generate(
            STTSAudioBookGenerateEvent(
                content="Some text.",
                chapters=[],
                narrator_voice="alloy",
                output_format="wav",
                options={
                    "title": TITLE,
                    "chapter_detection": False,
                    "normalize_audio": False,
                },
            )
        )
        await pilot.pause()
        log = widget.query_one("#audiobook-generation-log", RichLog)
        return (
            [line.text.rstrip() for line in log.lines],
            [str(toast.render()) for toast in app.screen.query("Toast")],
            not widget.query_one("#audiobook-export-btn", Button).disabled,
        )


async def test_title_is_shown_as_written(monkeypatch, tmp_path):
    lines, toasts, can_export = await _generate(monkeypatch, tmp_path)
    assert f"Processing: {TITLE}" in lines
    # The file name loses the "/" but keeps its brackets, in both lines and the toast.
    assert sum("[b] Intro [draft]" in line for line in lines) == 2, lines
    assert any("[b] Intro [draft]" in toast for toast in toasts), toasts
    assert can_export


async def test_error_is_shown_as_written(monkeypatch, tmp_path):
    lines, toasts, can_export = await _generate(monkeypatch, tmp_path, ERROR)
    assert f"Error: {ERROR}" in lines
    assert any(ERROR in toast for toast in toasts), toasts
    assert not can_export
