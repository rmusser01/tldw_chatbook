"""Long Parakeet MLX audio is split at pauses, so no word is repeated or cut.

The recogniser is a fake that makes no mistakes, so every wrong word or time in
a result comes from how the recording was split and joined. ``sf`` is replaced
by a lossless store because the fake identifies a word by its exact level.
"""

from __future__ import annotations

import errno
import shutil
from types import SimpleNamespace

import pytest

from tldw_chatbook.Local_Ingestion import transcription_service as ts

np = pytest.importorskip("numpy")

pytestmark = pytest.mark.unit

RATE = 1000
MODEL = "fake/parakeet"
LEVEL_BASE, LEVEL_STEP = 0.1, 1e-4
WORDS = 1800
SENTENCE_WORDS = 10
# 250 ms words 50 ms apart, with a clear pause after every tenth word: 3 words/s.
WORD, GAP, PAUSE = 250, 50, 383


def _speech(word_count: int = WORDS):
    """Build audio whose word ``i`` is a burst at a level that identifies ``i``."""
    parts = []
    for i in range(word_count):
        parts.append(np.full(WORD, LEVEL_BASE + i * LEVEL_STEP))
        last = i % SENTENCE_WORDS == SENTENCE_WORDS - 1
        parts.append(np.zeros(PAUSE if last else GAP))
    return np.concatenate(parts)


def _words(waveform):
    """Yield (word, start, end) in seconds; a word split by a cut is heard twice."""
    if waveform.ndim == 2:
        waveform = waveform.max(axis=1)
    active = np.concatenate(([False], waveform > LEVEL_BASE / 2, [False]))
    edges = np.flatnonzero(active[1:] != active[:-1])
    for start, end in zip(edges[::2], edges[1::2], strict=True):
        word = round((float(waveform[start]) - LEVEL_BASE) / LEVEL_STEP)
        yield word, int(start) / RATE, int(end) / RATE


def _recognise(waveform):
    """Error-free recogniser with the library's result shape (text + sentences)."""
    sentences = []
    current = []
    for word, start, end in _words(waveform):
        current.append((f"w{word}", start, end))
        if word % SENTENCE_WORDS == SENTENCE_WORDS - 1:
            sentences.append(current)
            current = []
    if current:
        sentences.append(current)
    return SimpleNamespace(
        text=" ".join(w for sentence in sentences for w, _s, _e in sentence),
        sentences=[
            SimpleNamespace(
                text=" " + " ".join(w for w, _s, _e in sentence),
                start=sentence[0][1],
                end=sentence[-1][2],
            )
            for sentence in sentences
        ],
    )


@pytest.fixture
def run(monkeypatch, tmp_path):
    """Return ``run(audio, recognise, **kwargs) -> (result, chunks heard)``."""

    def _run(audio, recognise=_recognise, **kwargs):
        clip = tmp_path / "clip.wav"
        clip.write_bytes(b"")
        files = {str(clip): audio}
        heard = []

        def transcribe(path):
            # Enough for every case here; stops a planner that barely advances.
            assert len(heard) < 20
            heard.append(files[str(path)])
            return recognise(heard[-1])

        fake_sf = SimpleNamespace(
            info=lambda path: SimpleNamespace(
                duration=len(files[str(path)]) / RATE, samplerate=RATE
            ),
            read=lambda path: (files[str(path)], RATE),
            write=lambda path, data, rate: files.__setitem__(str(path), data),
        )
        monkeypatch.setattr(ts, "sf", kwargs.pop("sf", fake_sf))
        monkeypatch.setattr(ts, "PARAKEET_MLX_AVAILABLE", True)
        monkeypatch.setattr(ts, "get_cli_setting", lambda _key, default=None: default)
        service = ts._LegacyTranscriptionBackend()
        config = service._parakeet_mlx_config
        service._parakeet_mlx_model = SimpleNamespace(
            transcribe=transcribe,
            _model_name=MODEL,
            _precision=config["precision"],
            _attention_type=config["attention_type"],
        )
        result = service._transcribe_with_parakeet_mlx(str(clip), model=MODEL, **kwargs)
        return result, heard

    return _run


def _assert_in_order(segments, duration):
    """Segments lie inside the recording and never overlap."""
    previous_end = 0.0
    for segment in segments:
        # The STT bridge accepts only plain numbers, not NumPy ones.
        assert type(segment["start"]) is type(segment["end"]) is float
        assert previous_end <= segment["start"] <= segment["end"] <= duration
        assert (segment["Time_Start"], segment["Time_End"]) == (
            segment["start"],
            segment["end"],
        )
        previous_end = segment["end"]


@pytest.mark.parametrize("channels", [1, 2])
def test_default_settings_return_each_word_once(run, channels):
    audio = _speech()
    if channels == 2:
        # One silent channel: the pause search must look at every channel.
        audio = np.stack([np.zeros_like(audio), audio], axis=1)

    result, heard = run(audio)

    assert len(heard) > 1
    assert result["text"].split() == [f"w{i}" for i in range(WORDS)]


def test_sentences_keep_their_own_times_in_the_whole_recording(run):
    audio = _speech()
    truth = _recognise(audio).sentences

    result, _heard = run(audio)

    segments = result["segments"]
    assert [s["text"] for s in segments] == [s.text.strip() for s in truth]
    assert [s["start"] for s in segments] == pytest.approx([s.start for s in truth])
    assert [s["end"] for s in segments] == pytest.approx([s.end for s in truth])
    _assert_in_order(segments, len(audio) / RATE)


def test_result_without_sentences_gives_one_segment_per_chunk(run):
    audio = _speech()
    audio[: 130 * RATE] = 0.0  # the first chunk has nothing to say

    result, heard = run(
        audio, lambda waveform: SimpleNamespace(text=_recognise(waveform).text)
    )

    ends = np.cumsum([len(chunk) for chunk in heard]) / RATE
    assert [s["start"] for s in result["segments"]] == pytest.approx(list(ends[:-1]))
    assert [s["end"] for s in result["segments"]] == pytest.approx(list(ends[1:]))
    assert " ".join(s["text"] for s in result["segments"]) == result["text"]


def test_sentence_times_past_a_chunk_do_not_overlap_the_next(run):
    def late(waveform):
        length = len(waveform) / RATE
        return SimpleNamespace(
            text="a b",
            sentences=[
                SimpleNamespace(text="a", start=0.0, end=length - 1),
                SimpleNamespace(text="b", start=length - 2, end=length + 5),
            ],
        )

    audio = _speech()
    result, heard = run(audio, late)

    assert len(result["segments"]) == 2 * len(heard)
    _assert_in_order(result["segments"], len(audio) / RATE)


@pytest.mark.parametrize("overlap_duration", [-5.0, 0.0, 0.1, 15.0, 120.0, 500.0])
def test_audio_without_pauses_is_covered_once(run, overlap_duration):
    audio = np.sin(np.arange(400 * RATE) / 7.0)

    _result, heard = run(
        audio, lambda _w: "x", chunk_duration=120.0, overlap_duration=overlap_duration
    )

    np.testing.assert_array_equal(np.concatenate(heard), audio)
    assert max(map(len, heard)) <= 120 * RATE


def test_progress_reports_every_chunk(run):
    updates = []

    _result, heard = run(
        _speech(), progress_callback=lambda pct, _msg, meta: updates.append((pct, meta))
    )

    chunks = [(p, m) for p, m in updates if m.get("stage") == "chunk_transcribed"]
    assert [m["chunk"] for _p, m in chunks] == list(range(1, len(heard) + 1))
    assert {m["total_chunks"] for _p, m in chunks} == {len(heard)}
    assert chunks[-1][0] == 90


def test_unwritable_chunk_fails_instead_of_repeating_the_recording(run):
    audio = _speech()

    def refuse(*_args):
        raise OSError("No space left on device")

    broken_sf = SimpleNamespace(
        info=lambda _path: SimpleNamespace(duration=len(audio) / RATE, samplerate=RATE),
        read=lambda _path: (audio, RATE),
        write=refuse,
    )

    with pytest.raises(ts.TranscriptionError, match="No space left"):
        run(audio, sf=broken_sf)


def test_infinite_chunk_duration_transcribes_the_file_whole(run):
    audio = _speech(2000)  # past the 600 s threshold, so the planner runs

    result, heard = run(audio, chunk_duration=float("inf"))

    assert [len(chunk) for chunk in heard] == [len(audio)]
    assert result["text"].split() == [f"w{i}" for i in range(2000)]


def test_failed_temp_cleanup_keeps_the_transcript(run, monkeypatch):
    real_rmtree = shutil.rmtree

    def failing_rmtree(path, *args, onexc=None, **kwargs):
        real_rmtree(path, ignore_errors=True)
        try:
            raise OSError(errno.EIO, "Input/output error")
        except OSError as exc:
            onexc(None, path, exc)

    with monkeypatch.context() as patched:
        patched.setattr(shutil, "rmtree", failing_rmtree)
        result, _heard = run(_speech())

    assert result["text"].split() == [f"w{i}" for i in range(WORDS)]
