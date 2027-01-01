"""Exercise the public generator with a recording backend and decodable audio."""

import asyncio
import io
import json
import shutil
import struct
import subprocess
import sys
import tempfile
import wave
import xml.etree.ElementTree as ET

import pytest

from tldw_chatbook.TTS import audiobook_generator as books
from tldw_chatbook.TTS.audio_stitch import write_wav_segments


def wav_block(sample):
    payload = io.BytesIO()
    with wave.open(payload, "wb") as writer:
        writer.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
        writer.writeframes(struct.pack("<h", sample) * 1000)
    return payload.getvalue()


def samples(path):
    with wave.open(str(path), "rb") as reader:
        assert reader.getframerate() == 8000
        count = reader.getnframes()
        return list(struct.unpack(f"<{count}h", reader.readframes(count)))


def test_join_preserves_unsigned_eight_bit_silence_when_converting(tmp_path):
    pytest.importorskip("pydub")
    first = io.BytesIO()
    with wave.open(first, "wb") as stream:
        stream.setparams((1, 1, 8000, 0, "NONE", "not compressed"))
        stream.writeframes(bytes([128]) * 1000)
    output = tmp_path / "joined.wav"
    times = write_wav_segments([first.getvalue(), wav_block(0)], output, gap_ms=25)
    assert times == [0, 150, 275]
    with wave.open(str(output), "rb") as stream:
        assert stream.readframes(2200) == bytes([128]) * 2200


class RecordingBackend:
    def __init__(self, limit=4000):
        self.limit = limit
        self.calls = []
        self.fail_on = None
        self.hold = False
        self.started = asyncio.Event()

    async def generate_audio_stream(self, request, internal_model_id):
        self.calls.append(request)
        assert len(request.input) <= self.limit
        if self.fail_on == len(self.calls):
            raise RuntimeError("provider failed")
        self.started.set()
        if self.hold:
            await asyncio.Event().wait()
        payload = wav_block(len(self.calls))
        yield payload[:19]
        yield payload[19:]


def book(**options):
    settings = {
        "content": "Chapter 1: North\none\nChapter 2: South\ntwo",
        "title": "The book",
        "output_format": "wav",
        "normalize_audio": False,
        "chapter_pause_duration": 0,
        "sentence_pause_duration": 0,
    }
    return books.AudioBookRequest(**(settings | options))


@pytest.fixture(autouse=True)
def isolated_output(monkeypatch, tmp_path):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))


@pytest.mark.asyncio
@pytest.mark.parametrize("pause, gap_frames", [(0, 0), (0.025, 200)])
async def test_chapters_play_in_order_with_exact_pause(pause, gap_frames):
    backend = RecordingBackend()
    result = await books.AudioBookGenerator(backend).generate_audiobook(
        book(chapter_pause_duration=pause)
    )
    assert [r.input for r in backend.calls] == ["one", "two"]
    assert samples(result) == [1] * 1000 + [0] * gap_frames + [2] * 1000


@pytest.mark.asyncio
async def test_selected_voices_are_spoken_once_and_recorded(monkeypatch):
    backend = RecordingBackend()
    labels = []
    monkeypatch.setattr(
        books, "log_counter", lambda _, **kw: labels.append(kw["labels"])
    )
    result = await books.AudioBookGenerator(backend).generate_audiobook(
        book(
            content='Here. "Hello" said Alice',
            multi_voice=True,
            character_voices={"Alice": "echo"},
            narrator_voice="nova",
            sentence_pause_duration=0.05,
        )
    )
    assert [(r.input, r.voice) for r in backend.calls] == [
        ("Here.", "nova"),
        ('"Hello"said Alice', "echo"),
    ]
    assert labels == [
        {"provider": "openai", "model": "tts-1", "voice": v, "format": "wav"}
        for v in ("nova", "echo")
    ]
    assert samples(result) == [1] * 1000 + [0] * 400 + [2] * 1000


@pytest.mark.asyncio
@pytest.mark.parametrize("character_voices", [{}, {"Alice": "narrator"}])
async def test_a_speaker_without_an_own_voice_is_read_by_the_narrator(character_voices):
    backend = RecordingBackend()
    await books.AudioBookGenerator(backend).generate_audiobook(
        book(
            content='Here. "Hello" said Alice',
            multi_voice=True,
            character_voices=character_voices,
            narrator_voice="nova",
        )
    )
    assert [r.voice for r in backend.calls] == ["nova", "nova"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "content, readers",
    [
        # What stands before a colon is not always a speaker.
        ('It came from the dark: "One," said Ann.', {"One": "Ann"}),
        # After a line break, the name belongs to the next quote.
        ('Ann smiled. "One?"\nBob replied, "Two."', {"One": None, "Two": "Bob"}),
        ('"One."\n\nBob said, "Two."', {"One": None, "Two": "Bob"}),
        # In text wrapped at a fixed width it can belong to the quote before.
        ('Then she rose. "One,"\nAnn said, and left.', {"One": "Ann"}),
        ('Ann said, "One." Bob replied, "Two."', {"One": "Ann", "Two": "Bob"}),
        # A speech over several paragraphs leaves its first quotes open.
        (
            '"Zero.\n\n"One?" Ann replied.\n\nBob: "Two."\n\n"Three," said Cat.',
            {"One": "Ann", "Two": "Bob", "Three": "Cat"},
        ),
        # The speaker can cut a line in two.
        ('"One," Ann said, "Two."', {"One": "Ann", "Two": "Ann"}),
        ('"One,"\nAnn said, "Two."', {"One": "Ann", "Two": "Ann"}),
        (
            '"One," said Ann, "Two." "Three."',
            {"One": "Ann", "Two": "Ann", "Three": None},
        ),
        ('"One," said someone. "Two," she said.', {"One": None, "Two": None}),
        # A label before a colon speaks nothing; a name like one still does.
        (
            'Note: "One." NOTES: "Two." Warning: "Three." Tipper: "Four."',
            {"One": None, "Two": None, "Three": None, "Four": "Tipper"},
        ),
    ],
)
async def test_each_quote_is_read_by_the_speaker_named_beside_it(content, readers):
    backend = RecordingBackend()
    listed = books.CharacterDetector.detect_characters(content)
    assert listed == sorted({name for name in readers.values() if name})
    await books.AudioBookGenerator(backend).generate_audiobook(
        book(
            content=content,
            multi_voice=True,
            character_voices={name: f"voice of {name}" for name in listed},
            narrator_voice="nova",
        )
    )
    assert {
        quote: request.voice
        for quote in readers
        for request in backend.calls
        if quote in request.input
    } == {q: f"voice of {name}" if name else "nova" for q, name in readers.items()}
    spoken = "".join("".join(r.input for r in backend.calls).split())
    assert spoken == "".join(content.split())


@pytest.mark.asyncio
async def test_long_chapter_respects_budget_without_extra_pauses():
    backend = RecordingBackend(limit=200)
    content = "abcd" * 2450
    result = await books.AudioBookGenerator(backend).generate_audiobook(
        book(content=content, max_chunk_size=200, sentence_pause_duration=0.5)
    )
    assert "".join(r.input for r in backend.calls) == content
    assert len(backend.calls) == 49
    assert samples(result) == [v for v in range(1, 50) for _ in range(1000)]


@pytest.mark.asyncio
async def test_chunked_ssml_remains_complete_for_every_provider_request():
    backend = RecordingBackend(limit=180)
    text = "word " * 80 + "end"
    output = await books.AudioBookGenerator(backend).generate_audiobook(
        book(content=text, provider="elevenlabs", enable_ssml=True, max_chunk_size=180)
    )
    assert len(backend.calls) > 1
    spoken = [
        "".join(ET.fromstring(request.input).itertext()) for request in backend.calls
    ]
    assert " ".join(spoken) == text
    assert len(samples(output)) == 1000 * len(backend.calls)


@pytest.mark.asyncio
@pytest.mark.skipif(
    not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="requires ffmpeg"
)
@pytest.mark.parametrize(
    "extension,codec",
    [("m4b", "aac"), ("mp3", "mp3"), ("aac", "aac"), ("opus", "opus")],
)
async def test_playable_export_uses_wav_provider_intermediates(extension, codec):
    backend = RecordingBackend()
    output = await books.AudioBookGenerator(backend).generate_audiobook(
        book(output_format=extension, chapter_pause_duration=0.125)
    )
    assert [r.response_format for r in backend.calls] == ["wav", "wav"]
    assert output.suffix == "." + extension
    probe = await asyncio.to_thread(
        subprocess.run,
        [
            "ffprobe",
            "-v",
            "error",
            "-show_chapters",
            "-show_streams",
            "-of",
            "json",
            str(output),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    data = json.loads(probe.stdout)
    assert data["streams"][0]["codec_name"] == codec
    if extension == "m4b":
        assert [c["tags"]["title"] for c in data["chapters"]] == ["North", "South"]
        assert float(data["chapters"][1]["start_time"]) == pytest.approx(
            0.25, abs=0.002
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["first", "later", "encode", "cancel"])
async def test_failed_run_discards_only_its_own_files(
    failure, tmp_path, monkeypatch, request
):
    backend = RecordingBackend()
    errors = []
    sink = books.logger.add(
        errors.append, level="ERROR", filter=books.__name__, format="{message}"
    )
    request.addfinalizer(lambda: books.logger.remove(sink))
    generator = books.AudioBookGenerator(backend)
    first = await generator.generate_audiobook(book(content="already completed"))
    original = first.read_bytes()
    prior = set(tmp_path.rglob("*"))
    backend.calls.clear()
    backend.started.clear()
    if failure == "encode":
        start_encoder = asyncio.create_subprocess_exec

        async def reject(*args, **kwargs):
            return await start_encoder(
                sys.executable,
                "-c",
                "from pathlib import Path; import sys; Path(sys.argv[1]).write_bytes(b'partial'); sys.exit(1)",
                args[-1],
                **kwargs,
            )

        monkeypatch.setattr(asyncio, "create_subprocess_exec", reject)
    elif failure == "cancel":
        backend.hold = True
    else:
        backend.fail_on = 1 if failure == "first" else 2
    job = asyncio.create_task(
        generator.generate_audiobook(
            book(output_format="m4b" if failure == "encode" else "wav")
        )
    )
    if failure == "cancel":
        await asyncio.wait_for(backend.started.wait(), 2)
        await generator.cancel_generation()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(job, 2)
    else:
        with pytest.raises(RuntimeError):
            await job
        if failure in ("first", "later"):
            assert "provider failed" in generator.progress.errors
            assert "RuntimeError" in "".join(errors)
            assert "provider failed" not in "".join(errors)
    assert set(tmp_path.rglob("*")) == prior
    assert first.read_bytes() == original
    backend.fail_on = None
    backend.hold = False
    second = await generator.generate_audiobook(book(content="retry"))
    assert first != second
    assert first.read_bytes() == original
    assert len(samples(second)) == 1000
