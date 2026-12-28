"""Opt-in Console audio notifications (ADR-383).

Provides pure-stdlib PCM WAV chime synthesis with an atomic disk cache,
custom sound file validation, strict per-player container allowlists,
fixed-argv native playback with scrubbed subprocess environments, bounded
playback with process-group shutdown reaping, and a priority-tiered
single-flight dispatcher with a 1-slot pending queue.

This module sits in the Rank 0 kernel layer (``Utils/``) and intentionally
has zero Textual, UI, Chat, or TTS imports. Terminal bell delivery is
supplied by callers via a UI-thread-safe ``bell_callback``.
"""

from __future__ import annotations

import math
import os
import signal
import stat
import struct
import subprocess
import sys
import tempfile
import threading
import time
import wave
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from loguru import logger

from tldw_chatbook.Utils.Utils import coerce_bool_flag
from tldw_chatbook.Utils.path_programs import find_path_program
from tldw_chatbook.Utils.path_validation import validate_browsing_path
from tldw_chatbook.Utils.paths import get_user_data_dir

AudioNotificationKind = Literal[
    "run_finished", "run_failed", "ask_user", "needs_approval"
]
AudioMode = Literal["chime", "bell", "custom"]
AudioFocusPolicy = Literal["unfocused", "always"]

#: Environment override for ``[console.audio_notifications] enabled``.
AUDIO_NOTIFICATION_ENV_VAR = "TLDW_CONSOLE_AUDIO_NOTIFICATIONS"

#: Supported Console audio notification event categories.
AUDIO_NOTIFICATION_KINDS: tuple[str, ...] = (
    "run_finished",
    "run_failed",
    "ask_user",
    "needs_approval",
)

#: Supported audio playback modes.
AUDIO_MODES: tuple[str, ...] = ("chime", "bell", "custom")

#: Supported Console focus gating policies.
AUDIO_FOCUS_POLICIES: tuple[str, ...] = ("unfocused", "always")

#: Supported custom audio container extensions (lowercased).
AUDIO_CUSTOM_EXTENSIONS: frozenset[str] = frozenset(
    {".wav", ".aiff", ".aif", ".flac", ".ogg", ".mp3", ".m4a"}
)

#: Hard file size ceiling for user-configured custom sound files (10 MiB).
AUDIO_CUSTOM_FILE_MAX_BYTES = 10 * 1024 * 1024

#: Maximum playback duration for synthesized chimes (seconds).
AUDIO_CHIME_TIMEOUT_S = 3.0

#: Maximum playback duration for custom audio files (seconds).
AUDIO_CUSTOM_TIMEOUT_S = 5.0

_DEFAULT_VOLUME = 0.6
_DEFAULT_COOLDOWN_SECONDS = 1.5
_MAX_COOLDOWN_SECONDS = 30.0
_CHIME_SAMPLE_RATE = 44100
_CHIME_PEAK_CEILING = 0.85
_CHIME_CACHE_VERSION = "v1"
_POSIX_POLL_INTERVAL_S = 0.02

_EVENT_TIERS: dict[str, int] = {
    "run_finished": 1,
    "run_failed": 2,
    "ask_user": 2,
    "needs_approval": 2,
}

# Per-player container allowlists (ADR-383).
_AFPLAY_EXTENSIONS: frozenset[str] = frozenset(
    {".wav", ".aiff", ".aif", ".mp3", ".m4a", ".flac"}
)
_LINUX_SNDFILE_EXTENSIONS: frozenset[str] = frozenset(
    {".wav", ".flac", ".ogg", ".aiff", ".aif"}
)
_WAV_ONLY_EXTENSIONS: frozenset[str] = frozenset({".wav"})

# Minimal platform audio environment allowlists (ADR-282 / ADR-383).
_LINUX_AUDIO_ENV_KEYS: tuple[str, ...] = (
    "XDG_RUNTIME_DIR",
    "PULSE_SERVER",
    "PULSE_COOKIE",
    "PIPEWIRE_REMOTE",
    "ALSA_CONFIG_PATH",
    "HOME",
)
_WIN32_AUDIO_ENV_KEYS: tuple[str, ...] = ("PATH", "SYSTEMROOT", "TEMP", "TMP")

# Chime note definitions: (frequency_hz, start_s, duration_s, weight).
_CHIME_SCORES: dict[str, tuple[float, tuple[tuple[float, float, float, float], ...]]] = {
    # Ascending C5 -> G5 perfect fifth (~280 ms)
    "run_finished": (
        0.280,
        (
            (523.25, 0.000, 0.145, 0.90),
            (783.99, 0.105, 0.175, 1.00),
        ),
    ),
    # Rising D5 -> B5 major sixth (~260 ms)
    "ask_user": (
        0.260,
        (
            (587.33, 0.000, 0.130, 0.90),
            (987.77, 0.100, 0.160, 1.00),
        ),
    ),
    # Crisp double-tap A5 pulses (~240 ms: 90 ms + 60 ms gap + 90 ms)
    "needs_approval": (
        0.240,
        (
            (880.00, 0.000, 0.090, 0.95),
            (880.00, 0.150, 0.090, 1.00),
        ),
    ),
    # Muted descending E4 -> C#4 minor third (~300 ms)
    "run_failed": (
        0.300,
        (
            (329.63, 0.000, 0.155, 1.00),
            (277.18, 0.125, 0.175, 0.92),
        ),
    ),
}


@dataclass(frozen=True)
class ConsoleAudioNotificationSettings:
    """Normalized ``[console.audio_notifications]`` configuration."""

    enabled: bool = False
    mode: str = "chime"
    focus_policy: str = "unfocused"
    volume: float = _DEFAULT_VOLUME
    cooldown_seconds: float = _DEFAULT_COOLDOWN_SECONDS
    suppress_during_speech: bool = True
    run_finished: bool = True
    run_failed: bool = True
    ask_user: bool = True
    needs_approval: bool = True
    custom_sound_path: str = ""
    custom_sound_run_finished: str = ""
    custom_sound_run_failed: str = ""
    custom_sound_ask_user: str = ""
    custom_sound_needs_approval: str = ""

    def allows(self, kind: str) -> bool:
        """Return whether ``kind`` may fire: master ON and its event toggle ON."""
        if kind not in AUDIO_NOTIFICATION_KINDS:
            return False
        return self.enabled and bool(getattr(self, kind, False))

    def custom_path_for(self, kind: str) -> str:
        """Return the per-event custom sound path, falling back to the shared path."""
        if kind in AUDIO_NOTIFICATION_KINDS:
            override = getattr(self, f"custom_sound_{kind}", "")
            if isinstance(override, str) and override.strip():
                return override.strip()
        return self.custom_sound_path.strip()

    def to_config(self) -> dict[str, object]:
        """Serialize to the flat 15-key ``[console.audio_notifications]`` shape."""
        return {
            "enabled": self.enabled,
            "mode": self.mode,
            "focus_policy": self.focus_policy,
            "volume": self.volume,
            "cooldown_seconds": self.cooldown_seconds,
            "suppress_during_speech": self.suppress_during_speech,
            "run_finished": self.run_finished,
            "run_failed": self.run_failed,
            "ask_user": self.ask_user,
            "needs_approval": self.needs_approval,
            "custom_sound_path": self.custom_sound_path,
            "custom_sound_run_finished": self.custom_sound_run_finished,
            "custom_sound_run_failed": self.custom_sound_run_failed,
            "custom_sound_ask_user": self.custom_sound_ask_user,
            "custom_sound_needs_approval": self.custom_sound_needs_approval,
        }


@dataclass(frozen=True)
class AudioNotificationResult:
    """Structured result returned by dispatch and Settings preview."""

    played: bool
    backend: str
    reason: str
    message: str


@dataclass(frozen=True)
class _PendingAudioEvent:
    kind: str
    tier: int
    settings: ConsoleAudioNotificationSettings
    bell_callback: Callable[[], None] | None


def _coerce_clamped_float(
    value: object,
    default: float,
    minimum: float,
    maximum: float,
) -> float:
    """Coerce a finite non-boolean numeric value and clamp to ``[minimum, maximum]``."""
    if isinstance(value, bool) or value is None:
        return default
    try:
        parsed = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default
    if not math.isfinite(parsed):
        return default
    return max(minimum, min(maximum, parsed))


def _coerce_stripped_str(value: object) -> str:
    """Return a stripped string or ``""`` for non-strings."""
    if not isinstance(value, str):
        return ""
    return value.strip()


def get_audio_notifications_env_override(
    env: Mapping[str, str] | None = None,
) -> tuple[bool | None, str | None]:
    """Read ``TLDW_CONSOLE_AUDIO_NOTIFICATIONS`` if set and non-empty.

    Args:
        env: Optional environment mapping (defaults to ``os.environ``).

    Returns:
        ``(parsed_bool, raw_stripped_value)`` when the override variable is
        set and non-empty; ``(None, None)`` otherwise. Unrecognized non-empty
        values fail closed to ``False``.
    """
    source = os.environ if env is None else env
    raw = source.get(AUDIO_NOTIFICATION_ENV_VAR)
    if not isinstance(raw, str):
        return (None, None)
    stripped = raw.strip()
    if not stripped:
        return (None, None)
    return (coerce_bool_flag(stripped, False), stripped)


def normalize_console_audio_notifications(
    values: Mapping[str, object] | object | None,
    *,
    env: Mapping[str, str] | None = None,
) -> ConsoleAudioNotificationSettings:
    """Normalize raw ``[console.audio_notifications]`` config values safely.

    Args:
        values: Raw mapping from config (or arbitrary corrupt value).
        env: Optional environment mapping for ``TLDW_CONSOLE_AUDIO_NOTIFICATIONS``.

    Returns:
        A validated :class:`ConsoleAudioNotificationSettings` instance.
    """
    raw = values if isinstance(values, Mapping) else {}

    enabled = coerce_bool_flag(raw.get("enabled"), False)
    env_enabled, _ = get_audio_notifications_env_override(env)
    if env_enabled is not None:
        enabled = env_enabled

    raw_mode = raw.get("mode")
    mode = (
        raw_mode.strip().lower()
        if isinstance(raw_mode, str) and raw_mode.strip().lower() in AUDIO_MODES
        else "chime"
    )

    raw_focus = raw.get("focus_policy")
    focus_policy = (
        raw_focus.strip().lower()
        if isinstance(raw_focus, str)
        and raw_focus.strip().lower() in AUDIO_FOCUS_POLICIES
        else "unfocused"
    )

    volume = _coerce_clamped_float(raw.get("volume"), _DEFAULT_VOLUME, 0.0, 1.0)
    cooldown_seconds = _coerce_clamped_float(
        raw.get("cooldown_seconds"),
        _DEFAULT_COOLDOWN_SECONDS,
        0.0,
        _MAX_COOLDOWN_SECONDS,
    )

    return ConsoleAudioNotificationSettings(
        enabled=enabled,
        mode=mode,
        focus_policy=focus_policy,
        volume=volume,
        cooldown_seconds=cooldown_seconds,
        suppress_during_speech=coerce_bool_flag(raw.get("suppress_during_speech"), True),
        run_finished=coerce_bool_flag(raw.get("run_finished"), True),
        run_failed=coerce_bool_flag(raw.get("run_failed"), True),
        ask_user=coerce_bool_flag(raw.get("ask_user"), True),
        needs_approval=coerce_bool_flag(raw.get("needs_approval"), True),
        custom_sound_path=_coerce_stripped_str(raw.get("custom_sound_path")),
        custom_sound_run_finished=_coerce_stripped_str(
            raw.get("custom_sound_run_finished")
        ),
        custom_sound_run_failed=_coerce_stripped_str(
            raw.get("custom_sound_run_failed")
        ),
        custom_sound_ask_user=_coerce_stripped_str(raw.get("custom_sound_ask_user")),
        custom_sound_needs_approval=_coerce_stripped_str(
            raw.get("custom_sound_needs_approval")
        ),
    )


def validate_custom_sound_path(raw_path: str) -> tuple[Path | None, str | None]:
    """Validate a user-configured custom audio file path.

    Rejects empty/control-character/relative inputs, non-regular files
    (directories, FIFOs, sockets, devices), unsupported container extensions,
    and files exceeding :data:`AUDIO_CUSTOM_FILE_MAX_BYTES`. Returned error
    messages are fixed copy and never echo raw paths or exception text.

    Args:
        raw_path: User-supplied filesystem path string.

    Returns:
        ``(resolved_path, None)`` on success, or ``(None, safe_reason)`` on failure.
    """
    if not isinstance(raw_path, str):
        return (None, "Custom sound path is invalid.")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in raw_path):
        return (None, "Custom sound path contains invalid characters.")
    cleaned = raw_path.strip()
    if not cleaned:
        return (None, "Custom sound path is empty.")

    try:
        expanded = Path(cleaned).expanduser()
        validated = validate_browsing_path(expanded)
    except (ValueError, RuntimeError, OSError):
        return (None, "Custom sound path must be an absolute path.")

    try:
        resolved = validated.resolve(strict=True)
    except FileNotFoundError:
        return (None, "Custom sound file was not found.")
    except PermissionError:
        return (None, "Custom sound file is not readable.")
    except (OSError, RuntimeError):
        return (None, "Custom sound file could not be accessed.")

    try:
        st = os.stat(resolved)
    except PermissionError:
        return (None, "Custom sound file is not readable.")
    except OSError:
        return (None, "Custom sound file could not be accessed.")

    if not stat.S_ISREG(st.st_mode):
        return (None, "Custom sound path must point to a regular file.")

    if resolved.suffix.lower() not in AUDIO_CUSTOM_EXTENSIONS:
        return (
            None,
            "Unsupported custom sound format (allowed: WAV, AIFF, FLAC, OGG, MP3, M4A).",
        )

    if st.st_size > AUDIO_CUSTOM_FILE_MAX_BYTES:
        return (None, "Custom sound file exceeds the 10 MiB size limit.")

    try:
        with open(resolved, "rb"):
            pass
    except PermissionError:
        return (None, "Custom sound file is not readable.")
    except OSError:
        return (None, "Custom sound file could not be accessed.")

    return (resolved, None)


def _quantize_volume_pct(volume: float) -> int:
    """Quantize volume ``[0.0, 1.0]`` into 5% integer steps ``0..100``.

    Any positive volume above ``0.0`` clamps to at least ``5`` so valid
    ``1%``–``2%`` configurations synthesize an audible ``vol5.wav`` rather
    than silent ``vol0.wav``.
    """
    clamped = _coerce_clamped_float(volume, _DEFAULT_VOLUME, 0.0, 1.0)
    if clamped <= 0.0:
        return 0
    return max(5, int(round(clamped * 20) * 5))


def _synthesize_chime_pcm(kind: str, volume_pct: int) -> bytes:
    """Synthesize 44.1 kHz 16-bit signed mono PCM samples for ``kind``."""
    score = _CHIME_SCORES.get(kind)
    if score is None:
        raise ValueError(f"Unsupported audio notification kind: {kind!r}")

    total_duration_s, notes = score
    total_samples = max(1, int(round(total_duration_s * _CHIME_SAMPLE_RATE)))
    amp = max(0.0, min(1.0, volume_pct / 100.0))
    if amp <= 0.0:
        return b"\x00\x00" * total_samples

    mix = [0.0] * total_samples
    two_pi = 2.0 * math.pi
    attack_s = 0.012

    for freq_hz, start_s, dur_s, weight in notes:
        start_idx = int(round(start_s * _CHIME_SAMPLE_RATE))
        n_note = max(1, int(round(dur_s * _CHIME_SAMPLE_RATE)))
        attack_samples = max(1, int(round(min(attack_s, dur_s * 0.25) * _CHIME_SAMPLE_RATE)))
        decay_tau = max(0.02, dur_s * 0.42)
        end_idx = min(total_samples, start_idx + n_note)

        for idx in range(start_idx, end_idx):
            local_i = idx - start_idx
            t = local_i / _CHIME_SAMPLE_RATE
            # Smooth raised-cosine attack, gentle exponential body, cosine tail fade
            if local_i < attack_samples:
                attack = 0.5 * (1.0 - math.cos(math.pi * local_i / attack_samples))
            else:
                attack = 1.0
            tail_frac = local_i / max(1, n_note - 1)
            tail = 0.5 * (1.0 + math.cos(math.pi * max(0.0, (tail_frac - 0.72) / 0.28))) if tail_frac > 0.72 else 1.0
            env = attack * math.exp(-t / decay_tau) * tail

            phase = two_pi * freq_hz * t
            sample = (
                math.sin(phase)
                + 0.22 * math.sin(2.0 * phase)
                + 0.08 * math.sin(3.0 * phase)
            )
            mix[idx] += weight * env * sample

    max_abs = max((abs(s) for s in mix), default=0.0)
    if max_abs <= 0.0:
        return b"\x00\x00" * total_samples

    scale = (_CHIME_PEAK_CEILING * amp * 32767.0) / max_abs
    pcm_samples = [
        max(-32767, min(32767, int(round(sample * scale)))) for sample in mix
    ]
    return struct.pack(f"<{len(pcm_samples)}h", *pcm_samples)


def ensure_chime_wav(
    kind: str,
    volume: float,
    *,
    cache_dir: Path | None = None,
) -> Path:
    """Ensure the synthesized PCM WAV chime for ``(kind, volume)`` exists in cache.

    Files are named ``<kind>_v1_vol<pct>.wav`` with volume quantized in 5% steps
    and baked directly into PCM sample amplitude. Writes are atomic via a temp
    file in the cache directory followed by ``os.replace()``.

    Args:
        kind: One of :data:`AUDIO_NOTIFICATION_KINDS`.
        volume: Desired playback volume in ``[0.0, 1.0]``.
        cache_dir: Optional override directory (defaults to
            ``get_user_data_dir() / "cache" / "audio_notifications"``).

    Returns:
        Path to the cached WAV file.

    Raises:
        ValueError: If ``kind`` is unsupported.
        OSError: If the cache directory cannot be created or written.
    """
    if kind not in AUDIO_NOTIFICATION_KINDS:
        raise ValueError(f"Unsupported audio notification kind: {kind!r}")

    vol_pct = _quantize_volume_pct(volume)
    target_dir = (
        cache_dir
        if cache_dir is not None
        else (get_user_data_dir() / "cache" / "audio_notifications")
    )
    target_path = target_dir / f"{kind}_{_CHIME_CACHE_VERSION}_vol{vol_pct}.wav"

    try:
        if target_path.is_file() and target_path.stat().st_size > 44:
            return target_path
    except OSError:
        pass

    dir_existed = target_dir.exists()
    target_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    if not dir_existed and os.name == "posix":
        os.chmod(target_dir, 0o700)

    pcm_bytes = _synthesize_chime_pcm(kind, vol_pct)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=target_dir,
            prefix=f".{kind}_",
            suffix=".tmp",
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            with wave.open(tmp_file, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(_CHIME_SAMPLE_RATE)
                wf.writeframes(pcm_bytes)
        if os.name == "posix":
            os.chmod(tmp_path, 0o600)
        os.replace(tmp_path, target_path)
        tmp_path = None
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass

    return target_path


def select_audio_player(
    platform: str,
    ext: str,
    *,
    which: Callable[[str], str | None] = find_path_program,
) -> tuple[str, str] | None:
    """Select the highest-priority local audio player supporting ``ext``.

    Args:
        platform: ``sys.platform``-style platform string.
        ext: File extension (e.g. ``".wav"`` or ``".mp3"``).
        which: Executable lookup callable (defaults to ``find_path_program``).

    Returns:
        ``(player_name, binary_path)`` or ``None`` if no compatible player is
        available on ``platform``.
    """
    if not isinstance(ext, str) or not ext.strip():
        return None
    ext_norm = ext.strip().lower()
    if not ext_norm.startswith("."):
        ext_norm = f".{ext_norm}"
    if ext_norm not in AUDIO_CUSTOM_EXTENSIONS:
        return None

    if platform == "darwin":
        if ext_norm in _AFPLAY_EXTENSIONS:
            binary = which("afplay")
            if not binary and which is find_path_program:
                if os.path.isfile("/usr/bin/afplay") and os.access("/usr/bin/afplay", os.X_OK):
                    binary = "/usr/bin/afplay"
            if binary:
                return ("afplay", binary)
        ffplay = which("ffplay")
        if ffplay:
            return ("ffplay", ffplay)
        return None

    if platform == "linux" or platform.startswith("linux"):
        candidates: tuple[tuple[str, frozenset[str]], ...] = (
            ("pw-play", _LINUX_SNDFILE_EXTENSIONS),
            ("paplay", _LINUX_SNDFILE_EXTENSIONS),
            ("aplay", _WAV_ONLY_EXTENSIONS),
            ("ffplay", AUDIO_CUSTOM_EXTENSIONS),
        )
        for name, allowed in candidates:
            if ext_norm not in allowed:
                continue
            binary = which(name)
            if binary:
                return (name, binary)
        return None

    if platform == "win32":
        if ext_norm in _WAV_ONLY_EXTENSIONS:
            return ("winsound", "winsound")
        ffplay = which("ffplay")
        if ffplay:
            return ("ffplay", ffplay)
        return None

    return None


def build_audio_argv(
    player_name: str,
    binary: str,
    path: Path,
    *,
    mode: str,
    volume: float,
) -> list[str]:
    """Build the exact fixed-argv command line for a CLI audio player.

    For ``mode == "chime"``, volume is already baked into the synthesized WAV
    samples so player volume flags are omitted. For ``mode == "custom"``,
    each player's exact volume flag and scale are included.

    Args:
        player_name: Logical player identifier (``afplay``, ``pw-play``,
            ``paplay``, ``aplay``, ``ffplay``).
        binary: Resolved player executable path.
        path: Resolved absolute audio file path.
        mode: ``"chime"`` or ``"custom"``.
        volume: Playback volume in ``[0.0, 1.0]``.

    Returns:
        Fixed argument list suitable for ``subprocess.Popen`` without a shell.

    Raises:
        ValueError: If ``mode`` or ``player_name`` is unsupported.
    """
    if mode not in ("chime", "custom"):
        raise ValueError(f"Unsupported playback argv mode: {mode!r}")

    vol = _coerce_clamped_float(volume, _DEFAULT_VOLUME, 0.0, 1.0)
    path_str = str(path)

    if mode == "chime":
        if player_name == "afplay":
            return [binary, path_str]
        if player_name in ("pw-play", "paplay"):
            return [binary, "--", path_str]
        if player_name == "aplay":
            return [binary, "-q", "--", path_str]
        if player_name == "ffplay":
            return [
                binary,
                "-nodisp",
                "-autoexit",
                "-loglevel",
                "quiet",
                "-i",
                path_str,
            ]
        raise ValueError(f"Unsupported audio player: {player_name!r}")

    # mode == "custom"
    if player_name == "afplay":
        return [binary, "-v", f"{vol:.2f}", path_str]
    if player_name == "pw-play":
        return [binary, "--volume", f"{vol:.2f}", "--", path_str]
    if player_name == "paplay":
        return [binary, "--volume", str(int(round(vol * 65536))), "--", path_str]
    if player_name == "aplay":
        return [binary, "-q", "--", path_str]
    if player_name == "ffplay":
        return [
            binary,
            "-nodisp",
            "-autoexit",
            "-loglevel",
            "quiet",
            "-volume",
            str(int(round(vol * 100))),
            "-i",
            path_str,
        ]
    raise ValueError(f"Unsupported audio player: {player_name!r}")


def audio_subprocess_env(
    platform: str,
    environ: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Build a scrubbed minimal environment for audio playback subprocesses.

    Drops all LLM provider keys, tokens, and application secrets, retaining
    only the minimal path and platform audio daemon variables needed to play.

    Args:
        platform: ``sys.platform``-style platform string.
        environ: Optional source environment mapping (defaults to ``os.environ``).

    Returns:
        Scrubbed environment dict.
    """
    source = os.environ if environ is None else environ
    if platform == "win32":
        env: dict[str, str] = {}
        for key in _WIN32_AUDIO_ENV_KEYS:
            value = source.get(key)
            if value:
                env[key] = value
        env.setdefault("PATH", "")
        return env

    env = {"PATH": source.get("PATH") or "/usr/local/bin:/usr/bin:/bin"}
    if platform == "linux" or platform.startswith("linux"):
        for key in _LINUX_AUDIO_ENV_KEYS:
            value = source.get(key)
            if value:
                env[key] = value
    return env


def _wav_duration_seconds(path: Path) -> float | None:
    """Return WAV duration in seconds, or ``None`` if unreadable."""
    try:
        with wave.open(str(path), "rb") as wf:
            rate = wf.getframerate()
            frames = wf.getnframes()
            if rate > 0:
                return frames / float(rate)
    except (OSError, wave.Error):
        return None
    return None


class ConsoleAudioNotificationDispatcher:
    """Thread-safe, bounded, priority-tiered Console audio notification dispatcher."""

    def __init__(
        self,
        *,
        platform: str | None = None,
        cache_dir: Path | None = None,
        environ: Mapping[str, str] | None = None,
        which: Callable[[str], str | None] | None = None,
        clock: Callable[[], float] | None = None,
        subprocess_runner: Callable[..., tuple[bool, int | None]] | None = None,
        winsound_runner: Callable[..., bool] | None = None,
    ) -> None:
        self._platform = platform if platform is not None else sys.platform
        self._cache_dir = cache_dir
        self._environ = environ
        self._which = which if which is not None else find_path_program
        self._clock = clock if clock is not None else time.monotonic
        self._subprocess_runner = subprocess_runner
        self._winsound_runner = winsound_runner

        self._lock = threading.Lock()
        self._shutdown_event = threading.Event()
        self._idle_event = threading.Event()
        self._idle_event.set()
        self._worker_thread: threading.Thread | None = None
        self._active_tier: int = 0
        self._pending_event: _PendingAudioEvent | None = None
        self._last_played_monotonic: float | None = None
        self._last_played_tier: int = 0

    def _current_env(self) -> Mapping[str, str]:
        return os.environ if self._environ is None else self._environ

    def _is_served_web_mode(self, env: Mapping[str, str]) -> bool:
        return env.get("CHATBOOK_SERVED_CHILD") == "1"

    def _is_ssh_session(self, env: Mapping[str, str]) -> bool:
        return bool(env.get("SSH_CONNECTION") or env.get("SSH_TTY"))

    def _ring_bell(
        self,
        bell_callback: Callable[[], None] | None,
        *,
        kind: str,
        mode: str,
        backend: str,
        reason: str,
        played_message: str,
        unavailable_message: str,
    ) -> AudioNotificationResult:
        if bell_callback is None:
            return AudioNotificationResult(
                played=False,
                backend="none",
                reason=reason,
                message=unavailable_message,
            )
        try:
            bell_callback()
        except Exception as exc:
            logger.debug(
                f"Audio notification bell failed "
                f"(kind={kind!r}, mode={mode!r}, backend={backend!r}, "
                f"error={type(exc).__name__})"
            )
            return AudioNotificationResult(
                played=False,
                backend="none",
                reason="bell_failed",
                message="Terminal bell failed.",
            )
        return AudioNotificationResult(
            played=True,
            backend=backend,
            reason=reason,
            message=played_message,
        )

    def _terminate_process_group(self, proc: subprocess.Popen[bytes]) -> None:
        if self._platform != "win32" and hasattr(os, "killpg"):
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            except OSError:
                try:
                    proc.kill()
                except OSError:
                    pass
        else:
            try:
                proc.kill()
            except OSError:
                pass
        try:
            proc.wait(timeout=1.0)
        except (OSError, subprocess.SubprocessError):
            pass

    def _run_posix_subprocess(
        self,
        argv: list[str],
        env: dict[str, str],
        *,
        timeout: float,
        shutdown_event: threading.Event,
        cancel_event: threading.Event | None = None,
    ) -> tuple[bool, int | None]:
        """Run a fixed-argv audio player with timeout and shutdown reaping."""
        if shutdown_event.is_set() or (
            cancel_event is not None and cancel_event.is_set()
        ):
            return (False, None)
        popen_kwargs: dict[str, object] = {
            "stdin": subprocess.DEVNULL,
            "stdout": subprocess.DEVNULL,
            "stderr": subprocess.DEVNULL,
            "env": env,
            "start_new_session": (self._platform != "win32"),
        }
        if self._platform == "win32":
            create_no_window = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            if create_no_window:
                popen_kwargs["creationflags"] = create_no_window
        if argv:
            popen_kwargs["executable"] = argv[0]
        try:
            proc = subprocess.Popen(argv, **popen_kwargs)  # type: ignore[arg-type]
        except (OSError, subprocess.SubprocessError) as exc:
            logger.debug(
                f"Audio notification subprocess failed (error={type(exc).__name__})"
            )
            return (False, None)

        deadline = time.monotonic() + max(0.0, float(timeout))
        while True:
            returncode = proc.poll()
            if returncode is not None:
                return (returncode == 0, returncode)
            remaining = deadline - time.monotonic()
            cancelled = cancel_event is not None and cancel_event.is_set()
            if shutdown_event.is_set() or cancelled or remaining <= 0.0:
                self._terminate_process_group(proc)
                return (False, proc.returncode)
            wait_step = min(_POSIX_POLL_INTERVAL_S, remaining)
            if cancel_event is not None:
                cancel_event.wait(timeout=wait_step)
            else:
                shutdown_event.wait(timeout=wait_step)

    def _run_winsound(
        self,
        path: Path,
        *,
        timeout: float,
        shutdown_event: threading.Event,
        cancel_event: threading.Event | None = None,
    ) -> bool:
        """Play a WAV file asynchronously via stdlib ``winsound`` with purge."""
        if shutdown_event.is_set() or (
            cancel_event is not None and cancel_event.is_set()
        ):
            return False
        try:
            import winsound  # type: ignore[import-not-found]
        except ImportError:
            return False

        duration = _wav_duration_seconds(path)
        cap_s = max(0.0, float(timeout))
        wait_s = cap_s if duration is None else min(duration + 0.25, cap_s)
        flags = (
            winsound.SND_FILENAME
            | winsound.SND_ASYNC
            | getattr(winsound, "SND_NODEFAULT", 0)
        )
        try:
            winsound.PlaySound(str(path), flags)
        except RuntimeError:
            return False

        if cancel_event is None:
            woken_early = shutdown_event.wait(timeout=wait_s)
        else:
            woken_early = False
            deadline = time.monotonic() + wait_s
            while True:
                if shutdown_event.is_set() or cancel_event.is_set():
                    woken_early = True
                    break
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    break
                cancel_event.wait(timeout=min(_POSIX_POLL_INTERVAL_S, remaining))
        if woken_early or duration is None or (duration + 0.25) > cap_s:
            try:
                winsound.PlaySound(None, winsound.SND_PURGE)
            except RuntimeError:
                pass
        return not woken_early

    def _play_file(
        self,
        *,
        kind: str,
        mode: str,
        player_name: str,
        binary: str,
        path: Path,
        volume: float,
        timeout: float,
        env: Mapping[str, str],
        cancel_event: threading.Event | None = None,
    ) -> AudioNotificationResult:
        if player_name == "winsound":
            try:
                if self._winsound_runner is not None:
                    ok = bool(
                        self._winsound_runner(
                            path,
                            timeout=timeout,
                            shutdown_event=self._shutdown_event,
                        )
                    )
                else:
                    ok = bool(
                        self._run_winsound(
                            path,
                            timeout=timeout,
                            shutdown_event=self._shutdown_event,
                            cancel_event=cancel_event,
                        )
                    )
            except Exception as exc:
                logger.debug(
                    f"Audio notification playback failed "
                    f"(kind={kind!r}, mode={mode!r}, backend='winsound', "
                    f"error={type(exc).__name__})"
                )
                return AudioNotificationResult(
                    played=False,
                    backend="winsound",
                    reason="playback_failed",
                    message="Audio playback failed.",
                )
            if not ok:
                if self._shutdown_event.is_set():
                    reason = "shutdown"
                elif cancel_event is not None and cancel_event.is_set():
                    reason = "cancelled"
                else:
                    reason = "playback_failed"
                logger.debug(
                    f"Audio notification playback failed "
                    f"(kind={kind!r}, mode={mode!r}, backend='winsound', "
                    f"reason={reason!r})"
                )
                return AudioNotificationResult(
                    played=False,
                    backend="winsound",
                    reason=reason,
                    message=(
                        "Audio preview cancelled."
                        if reason == "cancelled"
                        else "Audio playback did not complete."
                    ),
                )
            return AudioNotificationResult(
                played=True,
                backend="winsound",
                reason="played",
                message="Played via winsound.",
            )

        argv = build_audio_argv(
            player_name, binary, path, mode=mode, volume=volume
        )
        scrubbed_env = audio_subprocess_env(self._platform, env)
        try:
            if self._subprocess_runner is not None:
                ok, returncode = self._subprocess_runner(
                    argv,
                    scrubbed_env,
                    timeout=timeout,
                    shutdown_event=self._shutdown_event,
                )
            else:
                ok, returncode = self._run_posix_subprocess(
                    argv,
                    scrubbed_env,
                    timeout=timeout,
                    shutdown_event=self._shutdown_event,
                    cancel_event=cancel_event,
                )
        except (OSError, subprocess.SubprocessError) as exc:
            logger.debug(
                f"Audio notification playback failed "
                f"(kind={kind!r}, mode={mode!r}, backend={player_name!r}, "
                f"error={type(exc).__name__})"
            )
            return AudioNotificationResult(
                played=False,
                backend=player_name,
                reason="playback_failed",
                message="Audio playback failed.",
            )

        if not ok:
            if self._shutdown_event.is_set():
                reason = "shutdown"
            elif cancel_event is not None and cancel_event.is_set():
                reason = "cancelled"
            else:
                reason = "playback_failed"
            logger.debug(
                f"Audio notification playback failed "
                f"(kind={kind!r}, mode={mode!r}, backend={player_name!r}, "
                f"returncode={returncode})"
            )
            return AudioNotificationResult(
                played=False,
                backend=player_name,
                reason=reason,
                message=(
                    "Audio preview cancelled."
                    if reason == "cancelled"
                    else "Audio playback failed."
                ),
            )

        return AudioNotificationResult(
            played=True,
            backend=player_name,
            reason="played",
            message=(
                f"Played custom sound via {player_name}."
                if mode == "custom"
                else f"Played chime via {player_name}."
            ),
        )

    def _execute_event(
        self,
        kind: str,
        *,
        settings: ConsoleAudioNotificationSettings,
        bell_callback: Callable[[], None] | None,
        is_preview: bool,
        cancel_event: threading.Event | None = None,
    ) -> AudioNotificationResult:
        env = self._current_env()
        mode = settings.mode if settings.mode in AUDIO_MODES else "chime"

        if mode == "bell":
            return self._ring_bell(
                bell_callback,
                kind=kind,
                mode="bell",
                backend="bell",
                reason="played",
                played_message="Played via terminal bell.",
                unavailable_message="Terminal bell is unavailable.",
            )

        if self._is_served_web_mode(env):
            return AudioNotificationResult(
                played=False,
                backend="none",
                reason="served_web_mode",
                message="Skipped: host audio is disabled in served web mode.",
            )

        if settings.volume <= 0.0:
            return AudioNotificationResult(
                played=False,
                backend="none",
                reason="volume_zero",
                message="Skipped: volume is 0%.",
            )

        is_ssh = self._is_ssh_session(env)
        effective_mode = mode

        if effective_mode == "custom":
            raw_custom = settings.custom_path_for(kind)
            resolved_custom, custom_error = validate_custom_sound_path(raw_custom)
            if resolved_custom is None:
                logger.debug(
                    f"Audio notification custom file invalid "
                    f"(kind={kind!r}, mode='custom', backend='none', "
                    f"reason='invalid_custom_sound')"
                )
                if is_preview:
                    return AudioNotificationResult(
                        played=False,
                        backend="none",
                        reason="invalid_custom_sound",
                        message=custom_error or "Custom sound file is invalid.",
                    )
                effective_mode = "chime"
            else:
                if is_ssh:
                    return self._ring_bell(
                        bell_callback,
                        kind=kind,
                        mode="custom",
                        backend="bell_fallback",
                        reason="ssh_fallback",
                        played_message="SSH session detected; played terminal bell instead.",
                        unavailable_message="SSH session detected; terminal bell is unavailable.",
                    )
                player = select_audio_player(
                    self._platform, resolved_custom.suffix, which=self._which
                )
                if player is None:
                    logger.debug(
                        f"Audio notification custom format unsupported "
                        f"(kind={kind!r}, mode='custom', backend='none', "
                        f"reason='unsupported_custom_format')"
                    )
                    if is_preview:
                        return AudioNotificationResult(
                            played=False,
                            backend="none",
                            reason="unsupported_custom_format",
                            message="No installed audio player supports this custom sound format.",
                        )
                    effective_mode = "chime"
                else:
                    player_name, binary = player
                    return self._play_file(
                        kind=kind,
                        mode="custom",
                        player_name=player_name,
                        binary=binary,
                        path=resolved_custom,
                        volume=settings.volume,
                        timeout=AUDIO_CUSTOM_TIMEOUT_S,
                        env=env,
                        cancel_event=cancel_event,
                    )

        # Built-in chime path (or live fallback from invalid/unsupported custom file).
        if is_ssh:
            return self._ring_bell(
                bell_callback,
                kind=kind,
                mode=effective_mode,
                backend="bell_fallback",
                reason="ssh_fallback",
                played_message="SSH session detected; played terminal bell instead.",
                unavailable_message="SSH session detected; terminal bell is unavailable.",
            )

        player = select_audio_player(self._platform, ".wav", which=self._which)
        if player is None:
            logger.debug(
                f"Audio notification local player unavailable "
                f"(kind={kind!r}, mode={effective_mode!r}, backend='none')"
            )
            return self._ring_bell(
                bell_callback,
                kind=kind,
                mode=effective_mode,
                backend="bell_fallback",
                reason="no_player",
                played_message="No local audio player found; played terminal bell instead.",
                unavailable_message="No local audio player found and terminal bell is unavailable.",
            )

        try:
            wav_path = ensure_chime_wav(
                kind, settings.volume, cache_dir=self._cache_dir
            )
        except OSError as exc:
            logger.debug(
                f"Audio notification chime cache failed "
                f"(kind={kind!r}, mode={effective_mode!r}, backend='none', "
                f"error={type(exc).__name__})"
            )
            return self._ring_bell(
                bell_callback,
                kind=kind,
                mode=effective_mode,
                backend="bell_fallback",
                reason="cache_error",
                played_message="Chime cache unavailable; played terminal bell instead.",
                unavailable_message="Chime cache unavailable and terminal bell is unavailable.",
            )

        player_name, binary = player
        return self._play_file(
            kind=kind,
            mode="chime",
            player_name=player_name,
            binary=binary,
            path=wav_path,
            volume=settings.volume,
            timeout=AUDIO_CHIME_TIMEOUT_S,
            env=env,
            cancel_event=cancel_event,
        )

    def _worker_loop(self, initial: _PendingAudioEvent) -> None:
        current: _PendingAudioEvent | None = initial
        try:
            while current is not None and not self._shutdown_event.is_set():
                self._execute_event(
                    current.kind,
                    settings=current.settings,
                    bell_callback=current.bell_callback,
                    is_preview=False,
                )
                with self._lock:
                    if self._shutdown_event.is_set() or self._pending_event is None:
                        self._active_tier = 0
                        self._pending_event = None
                        self._worker_thread = None
                        self._idle_event.set()
                        return
                    current = self._pending_event
                    self._pending_event = None
                    self._active_tier = current.tier
                    self._last_played_monotonic = self._clock()
                    self._last_played_tier = current.tier
        finally:
            with self._lock:
                if self._worker_thread is threading.current_thread():
                    self._active_tier = 0
                    self._pending_event = None
                    self._worker_thread = None
                    self._idle_event.set()

    def notify(
        self,
        kind: str,
        *,
        settings: ConsoleAudioNotificationSettings,
        bell_callback: Callable[[], None] | None = None,
        is_headless: bool = False,
    ) -> AudioNotificationResult:
        """Dispatch a live Console audio notification with cooldown and queuing.

        ``bell`` mode and synchronous fallbacks (SSH / missing local player)
        run immediately on the caller's thread; ``chime`` and ``custom`` run
        off-thread on a single-flight non-daemon worker with a 1-slot higher-
        priority pending queue.

        Args:
            kind: One of :data:`AUDIO_NOTIFICATION_KINDS`.
            settings: Normalized audio notification settings.
            bell_callback: UI-thread-safe terminal bell callback.
            is_headless: True when running in a headless app/test.

        Returns:
            Structured :class:`AudioNotificationResult`.
        """
        if kind not in AUDIO_NOTIFICATION_KINDS:
            return AudioNotificationResult(
                played=False,
                backend="none",
                reason="invalid_kind",
                message="Unsupported notification event.",
            )
        if self._shutdown_event.is_set():
            return AudioNotificationResult(
                played=False,
                backend="none",
                reason="shutdown",
                message="Audio notifications are shutting down.",
            )
        if is_headless:
            return AudioNotificationResult(
                played=False,
                backend="none",
                reason="headless",
                message="Skipped: headless mode.",
            )
        if not settings.allows(kind):
            return AudioNotificationResult(
                played=False,
                backend="none",
                reason="disabled",
                message="Audio notifications are disabled for this event.",
            )

        env = self._current_env()
        mode = settings.mode if settings.mode in AUDIO_MODES else "chime"
        if mode != "bell":
            if self._is_served_web_mode(env):
                return AudioNotificationResult(
                    played=False,
                    backend="none",
                    reason="served_web_mode",
                    message="Skipped: host audio is disabled in served web mode.",
                )
            if settings.volume <= 0.0:
                return AudioNotificationResult(
                    played=False,
                    backend="none",
                    reason="volume_zero",
                    message="Skipped: volume is 0%.",
                )

        tier = _EVENT_TIERS[kind]
        event = _PendingAudioEvent(
            kind=kind,
            tier=tier,
            settings=settings,
            bell_callback=bell_callback,
        )

        sync_bell_reason: str | None = None
        if mode == "bell":
            sync_bell_reason = "played"
        elif self._is_ssh_session(env):
            sync_bell_reason = "ssh_fallback"
        elif (
            mode == "chime"
            and select_audio_player(self._platform, ".wav", which=self._which) is None
        ):
            sync_bell_reason = "no_player"

        worker_start_error: str | None = None
        with self._lock:
            if self._shutdown_event.is_set():
                return AudioNotificationResult(
                    played=False,
                    backend="none",
                    reason="shutdown",
                    message="Audio notifications are shutting down.",
                )
            now = self._clock()
            if self._active_tier > 0:
                if tier > self._active_tier and (
                    self._pending_event is None or tier > self._pending_event.tier
                ):
                    self._pending_event = event
                    return AudioNotificationResult(
                        played=True,
                        backend="queued",
                        reason="queued",
                        message="Queued urgent audio notification.",
                    )
                return AudioNotificationResult(
                    played=False,
                    backend="none",
                    reason="busy",
                    message="Skipped: audio notification already playing.",
                )

            if (
                self._last_played_monotonic is not None
                and settings.cooldown_seconds > 0.0
                and (now - self._last_played_monotonic) < settings.cooldown_seconds
                and tier <= self._last_played_tier
            ):
                return AudioNotificationResult(
                    played=False,
                    backend="none",
                    reason="cooldown",
                    message="Skipped: cooldown active.",
                )

            prev_last_played = self._last_played_monotonic
            prev_last_tier = self._last_played_tier
            self._last_played_monotonic = now
            self._last_played_tier = tier

            if sync_bell_reason is None:
                self._active_tier = tier
                self._idle_event.clear()
                worker = threading.Thread(
                    target=self._worker_loop,
                    args=(event,),
                    name="console-audio-notify",
                    daemon=False,
                )
                self._worker_thread = worker
                try:
                    worker.start()
                except RuntimeError as exc:
                    worker_start_error = type(exc).__name__
                    self._active_tier = 0
                    self._pending_event = None
                    self._worker_thread = None
                    self._last_played_monotonic = prev_last_played
                    self._last_played_tier = prev_last_tier
                    self._idle_event.set()

        if worker_start_error is not None:
            logger.debug(
                f"Audio notification worker failed "
                f"(kind={kind!r}, mode={mode!r}, backend='none', "
                f"error={worker_start_error})"
            )
            return AudioNotificationResult(
                played=False,
                backend="none",
                reason="worker_start_failed",
                message="Could not start audio notification playback.",
            )

        if sync_bell_reason == "played":
            return self._ring_bell(
                bell_callback,
                kind=kind,
                mode="bell",
                backend="bell",
                reason="played",
                played_message="Played via terminal bell.",
                unavailable_message="Terminal bell is unavailable.",
            )
        if sync_bell_reason == "ssh_fallback":
            return self._ring_bell(
                bell_callback,
                kind=kind,
                mode=mode,
                backend="bell_fallback",
                reason="ssh_fallback",
                played_message="SSH session detected; played terminal bell instead.",
                unavailable_message="SSH session detected; terminal bell is unavailable.",
            )
        if sync_bell_reason == "no_player":
            logger.debug(
                f"Audio notification local player unavailable "
                f"(kind={kind!r}, mode={mode!r}, backend='none')"
            )
            return self._ring_bell(
                bell_callback,
                kind=kind,
                mode=mode,
                backend="bell_fallback",
                reason="no_player",
                played_message="No local audio player found; played terminal bell instead.",
                unavailable_message="No local audio player found and terminal bell is unavailable.",
            )

        return AudioNotificationResult(
            played=True,
            backend=mode,
            reason="dispatched",
            message="Dispatched audio notification.",
        )

    def preview(
        self,
        kind: str,
        *,
        settings: ConsoleAudioNotificationSettings,
        bell_callback: Callable[[], None] | None = None,
        is_headless: bool = False,
        cancel_event: threading.Event | None = None,
    ) -> AudioNotificationResult:
        """Synchronously preview an audio notification (bypasses cooldown/enabled).

        Intended to be called from a worker thread by the Settings UI. Still
        respects headless mode, served web mode, ``shutdown_event``,
        ``cancel_event``, and playback timeouts. Unlike live :meth:`notify`,
        invalid/missing or unsupported custom sound files return
        ``played=False`` with an exact safe reason instead of silently
        substituting a built-in chime.

        Args:
            kind: One of :data:`AUDIO_NOTIFICATION_KINDS`.
            settings: Draft or active settings snapshot.
            bell_callback: UI-thread-safe terminal bell callback.
            is_headless: True when running in a headless app/test.
            cancel_event: Optional per-preview cancellation event.

        Returns:
            Structured :class:`AudioNotificationResult`.
        """
        if kind not in AUDIO_NOTIFICATION_KINDS:
            return AudioNotificationResult(
                played=False,
                backend="none",
                reason="invalid_kind",
                message="Unsupported notification event.",
            )
        if self._shutdown_event.is_set():
            return AudioNotificationResult(
                played=False,
                backend="none",
                reason="shutdown",
                message="Audio notifications are shutting down.",
            )
        if cancel_event is not None and cancel_event.is_set():
            return AudioNotificationResult(
                played=False,
                backend="none",
                reason="cancelled",
                message="Audio preview cancelled.",
            )
        if is_headless:
            return AudioNotificationResult(
                played=False,
                backend="none",
                reason="headless",
                message="Skipped: headless mode.",
            )

        return self._execute_event(
            kind,
            settings=settings,
            bell_callback=bell_callback,
            is_preview=True,
            cancel_event=cancel_event,
        )

    def wait_idle(self, timeout: float = 2.0) -> bool:
        """Wait until no background audio notification worker is running."""
        return self._idle_event.wait(timeout=max(0.0, float(timeout)))

    def shutdown(self, timeout: float = 1.0) -> None:
        """Signal shutdown, kill/reap any active player, and join the worker."""
        self._shutdown_event.set()
        with self._lock:
            self._shutdown_event.set()
            self._pending_event = None
            worker = self._worker_thread
        if worker is not None and worker is not threading.current_thread():
            worker.join(timeout=max(0.0, float(timeout)))
