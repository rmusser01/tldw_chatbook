"""General-purpose WAV decode-and-concat stitching for multi-turn audio.

Briefing audio is synthesized one turn at a time (one speaker, one voice, one
provider request per turn) and must be joined into a single playable file.
:func:`concat_wav_segments` decodes and stitches briefing audio with pydub.
Audiobooks use :func:`write_wav_segments` to stream compatible PCM from
staged chapter files and record chapter offsets in the assembled timeline.

:func:`wav_duration_seconds` reports the duration of a WAV payload via pydub.

**pydub is optional, and this module must import cleanly without it.** pydub
is only installed via the ``audio``/``local_tts`` extras (see
``pyproject.toml`` and :mod:`tldw_chatbook.Utils.optional_deps`), and
``UI/Screens/screen_registry.py``'s ``load_screen_class`` swallows
``ImportError`` from any module in a screen's import chain and silently
drops the whole screen. A module-scope ``import pydub`` here would therefore
take down the entire Watchlists Collections screen for a user who never
installed the audio extra, not merely disable a Synthesize button. Following
the established pattern in :mod:`tldw_chatbook.TTS.audio_service`
(``PYDUB_AVAILABLE``), the import below is guarded and both public functions
raise :class:`AudioStitchError` at *call* time, naming the missing extra,
rather than failing at import time.

**`PYDUB_AVAILABLE` is derived from `Utils.optional_deps.check_dependency`,
not a private, second availability check.** That module's
``DEPENDENCIES_AVAILABLE`` registry already tracks ``"pydub"`` as the
project-wide source of truth for optional-dependency checks (Qodo review
round 1, FIX D) -- a bespoke ``try``/``except ImportError`` boolean here
would be a second, independently-drifting answer to the same question. The
actual ``from pydub import ...`` below still only runs when ``check_
dependency`` reports pydub available, so the import-safety property this
module depends on is unchanged: with pydub genuinely unreachable (the case
``screen_registry.load_screen_class`` creates for a user without the audio
extra), the guarded import is never attempted at all, exactly as before.

**ffmpeg is not required for this module.** pydub has a general reputation
for shelling out to an ffmpeg/avconv binary, but that is not true of the
pure-WAV-in/WAV-out path used here: ``AudioSegment.from_file(..., format=
"wav")`` decodes through pydub's own stdlib-``wave``-based parser (its
"safe wav" path), ``export(..., format="wav")`` with no codec/parameters
writes through the stdlib ``wave`` module directly (pydub's "easy wav"
path), and segment concatenation/resampling operate on raw PCM bytes via the
stdlib ``audioop`` module (``audioop-lts`` on Python >= 3.13, where stdlib
``audioop`` was removed). None of that shells out to ffmpeg — verified
empirically by pointing ``AudioSegment.converter`` at a nonexistent binary
and confirming stitching (including mixed-sample-rate resampling) still
succeeds. Only ``pydub`` (plus ``audioop-lts`` on Python >= 3.13) is required
to use this module; ffmpeg is not.
"""

from __future__ import annotations

import wave
from collections.abc import Sequence
from io import BytesIO
from pathlib import Path

from loguru import logger

from tldw_chatbook.Utils.optional_deps import check_dependency

# `check_dependency` is the project-wide source of truth for optional-
# dependency availability (Qodo review round 1, FIX D) -- see the module
# docstring's "PYDUB_AVAILABLE is derived from ..." section for why this
# replaces a second, bespoke try/except boolean. The actual pydub import
# below only runs once `check_dependency` has already confirmed the
# top-level package imports cleanly, so a genuinely missing pydub never
# reaches an unguarded `from pydub import ...` here.
PYDUB_AVAILABLE = check_dependency("pydub")
if PYDUB_AVAILABLE:
    from pydub import AudioSegment
    from pydub.exceptions import CouldntDecodeError
else:
    AudioSegment = None  # type: ignore[assignment, misc]
    CouldntDecodeError = Exception  # type: ignore[assignment, misc]
    logger.warning(
        "pydub not available. Audio stitching (tldw_chatbook.TTS.audio_stitch) "
        "will be unavailable until it is installed."
    )

PYDUB_MISSING_MESSAGE = (
    "Audio stitching requires the optional 'pydub' dependency, which is not "
    "installed. Install it with: pip install tldw_chatbook[audio] "
    "(or: pip install pydub audioop-lts, on Python 3.13+)."
)


class AudioStitchError(RuntimeError):
    """Raised when WAV audio cannot be stitched, decoded, or pydub is missing.

    Args:
        message: Human-readable description of what went wrong.
        segment_index: 0-based index, within the sequence passed to
            :func:`concat_wav_segments`, of the segment that failed to
            decode. ``None`` when the error is not about one specific
            segment (an empty input sequence, a missing pydub install, or a
            plain duration lookup via :func:`wav_duration_seconds`).

    Attributes:
        segment_index: See ``Args`` above. Callers — notably per-turn
            synthesis reporting "turn N" to a user — should read this
            attribute rather than parse the message to identify which
            segment failed.
    """

    def __init__(self, message: str, *, segment_index: int | None = None) -> None:
        super().__init__(message)
        self.segment_index = segment_index


def write_wav_segments(
    parts: Sequence[bytes | Path], destination: Path | BytesIO, *, gap_ms: int
) -> list[int]:
    """Write PCM to one WAV and return chapter starts plus the end, in milliseconds.

    Compatible inputs stream in frame blocks. A mixed-format input is converted
    to the first input's PCM layout with the optional audio extra.
    """
    if not parts:
        raise AudioStitchError("No audio segments to assemble")
    offsets = [0]
    total_frames = 0
    with wave.open(
        str(destination) if isinstance(destination, Path) else destination, "wb"
    ) as output:
        for index, part in enumerate(parts):
            source = str(part) if isinstance(part, Path) else BytesIO(part)
            with wave.open(source, "rb") as reader:
                layout = (
                    reader.getnchannels(),
                    reader.getsampwidth(),
                    reader.getframerate(),
                )
                if index == 0:
                    channels, width, rate = layout
                    output.setparams((*layout, 0, "NONE", "not compressed"))
                if layout == (channels, width, rate):
                    while frames := reader.readframes(65536):
                        output.writeframesraw(frames)
                        total_frames += len(frames) // (channels * width)
                else:
                    _require_pydub()
                    data = str(part) if isinstance(part, Path) else BytesIO(part)
                    audio = AudioSegment.from_file(data, format="wav")
                    audio = (
                        audio.set_frame_rate(rate)
                        .set_channels(channels)
                        .set_sample_width(width)
                    )
                    # pydub uses signed 8-bit PCM internally. Its WAV exporter
                    # restores the unsigned midpoint required by the container.
                    converted = BytesIO()
                    audio.export(converted, format="wav")
                    converted.seek(0)
                    with wave.open(converted, "rb") as normalized:
                        total_frames += normalized.getnframes()
                        while frames := normalized.readframes(65536):
                            output.writeframesraw(frames)
                if index + 1 < len(parts) and gap_ms > 0:
                    remaining = round(rate * gap_ms / 1000)
                    total_frames += remaining
                    silent_frame = (
                        b"\x80" if width == 1 else b"\x00" * width
                    ) * channels
                    while remaining:
                        count = min(remaining, 65536)
                        output.writeframesraw(silent_frame * count)
                        remaining -= count
                offsets.append(round(total_frames * 1000 / rate))
    return offsets


def _require_pydub() -> None:
    """Raise :class:`AudioStitchError` if pydub failed to import.

    Raises:
        AudioStitchError: Always, when :data:`PYDUB_AVAILABLE` is ``False``.
    """
    if not PYDUB_AVAILABLE:
        raise AudioStitchError(PYDUB_MISSING_MESSAGE)


def concat_wav_segments(segments: Sequence[bytes], *, gap_ms: int = 350) -> bytes:
    """Decode WAV segments and re-encode them as one continuous WAV payload.

    Each segment is decoded independently, so the segments may differ in
    sample rate or channel count; pydub resamples/upmixes as needed when the
    decoded segments are joined.

    Args:
        segments: WAV-encoded audio bytes, one entry per turn (or per chunk
            of a turn), in the order they should play.
        gap_ms: Milliseconds of silence to insert between consecutive
            segments. No gap is added after the final segment. A value of
            ``0`` joins segments with no silence at all.

    Returns:
        A single WAV-encoded payload covering every input segment in order,
        separated by ``gap_ms`` of silence.

    Raises:
        AudioStitchError: If pydub is not installed; if ``segments`` is
            empty; or if any segment fails to decode as audio, in which case
            ``segment_index`` on the raised exception names its 0-based
            index.
    """
    _require_pydub()

    if not segments:
        raise AudioStitchError("concat_wav_segments received no segments to stitch")

    decoded: list[AudioSegment] = []
    for index, segment in enumerate(segments):
        try:
            decoded.append(AudioSegment.from_file(BytesIO(segment), format="wav"))
        except (CouldntDecodeError, OSError, ValueError) as exc:
            raise AudioStitchError(
                f"Segment {index} could not be decoded as WAV audio: {type(exc).__name__}",
                segment_index=index,
            ) from exc

    combined = decoded[0]
    if len(decoded) > 1:
        gap = (
            AudioSegment.silent(duration=gap_ms, frame_rate=decoded[0].frame_rate)
            if gap_ms > 0
            else None
        )
        for segment in decoded[1:]:
            if gap is not None:
                combined = combined + gap
            combined = combined + segment

    buffer = BytesIO()
    combined.export(buffer, format="wav")
    return buffer.getvalue()


def wav_duration_seconds(payload: bytes) -> float:
    """Return the duration, in seconds, of a WAV payload.

    Args:
        payload: WAV-encoded audio bytes.

    Returns:
        The decoded duration in seconds.

    Raises:
        AudioStitchError: If pydub is not installed, or if ``payload`` cannot
            be decoded as WAV audio.
    """
    _require_pydub()

    try:
        audio = AudioSegment.from_file(BytesIO(payload), format="wav")
    except (CouldntDecodeError, OSError, ValueError) as exc:
        raise AudioStitchError(
            f"Payload could not be decoded as WAV audio: {type(exc).__name__}"
        ) from exc
    return len(audio) / 1000.0
