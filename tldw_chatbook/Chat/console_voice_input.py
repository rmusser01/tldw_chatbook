"""Headless Console voice-dictation controller.

Deliberately free of Textual imports: the widget layer owns rendering and
threading policy, this module owns availability, provider resolution, and the
dictation state machine. That split is what makes the state machine unit
testable without a running app.
"""

from __future__ import annotations

# Detection itself lives in `Utils/local_stt_providers`, but these two stay
# imported here because they are the seams the provider-detection tests patch
# (`monkeypatch.setattr(cvi.importlib.util, "find_spec", ...)` and
# `monkeypatch.setattr(cvi.sys, "platform", ...)` both mutate the real module
# objects, which the detection helpers then read).
import importlib
import importlib.util  # noqa: F401 - patched seam; see comment above
import math
import string
import sys  # noqa: F401 - patched seam; see comment above
import threading
import time
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Callable

from loguru import logger

from ..config import get_cli_setting

# The provider catalogue lives in `Utils/local_stt_providers.py`, not here: the
# dictation service's privacy allowlist consumes the identical tuple, and when
# these were two separate lists they drifted twice -- once on a misspelled id,
# once on this module growing from three providers to seven while the service's
# allowlist stayed at three. Re-exported under the old names because they are
# this module's published surface (and the seams tests monkeypatch).
from ..Utils.local_stt_providers import (  # noqa: F401 - re-exported API
    DARWIN_ONLY_PROVIDERS,
    LOCAL_PROVIDER_MODULES,
    LOCAL_STT_PROVIDERS,
    installed_local_providers,
    model_fits_provider,
    module_installed as _module_installed,
    normalize_provider_id,
    provider_installed as _provider_installed,
)

# Capture backends, in preference order. AudioRecordingService picks between
# them itself; we only need to know whether at least one exists.
CAPTURE_MODULES: tuple[str, ...] = ("pyaudio", "sounddevice")

# `AudioRecordingService.__init__` raises `AudioRecordingError` unconditionally
# when NumPy is missing (`Audio/recording_service.py:127`), regardless of which
# backend was chosen -- so a backend resolving is not sufficient for capture to
# actually work. Without this, `capture_available()` could report a live
# microphone that deterministically fails the instant `start()` builds the
# service.
CAPTURE_REQUIRED_MODULES: tuple[str, ...] = ("numpy",)

CAPTURE_REASON = "No microphone backend installed."
CAPTURE_REMEDY = (
    "Microphone support isn't installed. "
    "Install with: pip install 'tldw_chatbook[speech_recording]'"
)
PROVIDER_REASON = "No speech-to-text provider installed."
PROVIDER_REMEDY = (
    "No speech-to-text provider installed. "
    "Install with: pip install 'tldw_chatbook[transcription_faster_whisper]'"
)

# --- Model preparation (warm-up) ------------------------------------------
#
# `TranscriptionService` has no preload API: the *only* way to make it load a
# model is to transcribe something. It also keeps `_model_cache` per instance
# (`transcription_service.py`), and the Console builds a fresh service on every
# press, so every capture pays a model load -- a 1.4 GB download on a fresh
# machine, ~1 s from disk afterwards. Doing that lazily on the first audio
# chunk means the load happens *while the user is already speaking* and behind
# the stop-side thread join, which is how a perfect capture came back as "No
# audio was captured from the microphone." Warming here moves the whole cost
# into `preparing`, before the microphone is ever opened.
WARMUP_SAMPLE_RATE = 16_000
WARMUP_CHANNELS = 1
WARMUP_SAMPLE_WIDTH = 2
WARMUP_DURATION_MS = 500
#: Half a second of digital silence: long enough that every provider's own
#: framing accepts it, short enough that a warm load stays imperceptible.
WARMUP_PCM = b"\x00" * (
    WARMUP_SAMPLE_RATE
    * WARMUP_CHANNELS
    * WARMUP_SAMPLE_WIDTH
    * WARMUP_DURATION_MS
    // 1000
)
# The chip these render into is `VOICE_CHIP_MAX_WIDTH = 42` cells and exactly
# one row high, so anything longer is silently cut mid-sentence -- an earlier
# draft of this ended on "...(first run may" and the duration warning, the only
# reason a separate first-run string exists, never reached anyone. Keep both
# under WARMUP_MESSAGE_MAX_CELLS *including* the chip's "◌ " prefix; the long
# explanation goes in WARMUP_DETAIL_FIRST_RUN, which the screen shows as a
# toast where it has room to be read.
WARMUP_MESSAGE_MAX_CELLS = 40
#: Shown in the chip while the model loads for the first time in this process.
WARMUP_MESSAGE_FIRST_RUN = "Preparing speech model…"
#: Shown on later presses, where the model is already on disk and only the
#: per-instance load remains (~1 s measured).
WARMUP_MESSAGE = "Loading speech model…"
#: The part that does not fit in a 42-cell chip. Deliberately open-ended about
#: duration: the real cost depends on the model and the network, and a
#: hard-coded number would be a promise this cannot keep.
WARMUP_DETAIL_FIRST_RUN = (
    "Preparing the speech model for the first time. The first run downloads it "
    "and can take several minutes. Nothing is being recorded yet — the "
    "microphone opens once the model is ready."
)
#: TASK-33621.21: every warm-up failure is fatal and reads the same way. The
#: warm-up transcribes silence through the very transcriber the capture would
#: use, so recording after it failed records into a transcriber that already
#: failed -- live, that was a "may be slow" warning followed by a streaming
#: load that hung forever. Each press builds a fresh service and warms again,
#: so a transient error costs one press, and pressing again is the retry. The
#: raw error (errno values, cache paths, parakeet-mlx's misleading local-path
#: fallback) goes to the log only. Dictate and Hands-free both reach this
#: copy, so the retry names neither button, and a cause the network does not
#: explain (a bad model name, a corrupt cache) names the view that picks the
#: dictation engine and its config key (TASK-45163), not Settings ▸ Speech &
#: TTS, which has no transcription controls.
WARMUP_REASON_TEMPLATE = (
    "The '{provider}' speech model could not be downloaded or loaded."
)
WARMUP_REMEDY = (
    "Nothing was recorded. Check your network connection and try again, or "
    "pick another engine in Lab ▸ Speech ▸ Speech Recognition "
    "(dictation.provider in config.toml). The log has the details."
)
#: Only an explicitly owned active HTTP artifact earns an inactivity failure.
WARMUP_STALLED_REASON_TEMPLATE = (
    "The '{provider}' speech model showed no download progress for {seconds} seconds."
)
WARMUP_STALLED_REMEDY = (
    "Nothing was recorded. Background preparation may still be finishing. "
    "Try again when ready, or quit to stop it. Check the network, or pick "
    "another engine in Lab ▸ Speech ▸ Speech Recognition "
    "(dictation.provider in config.toml)."
)
#: Chip text while a model download is visibly running. "◐ " plus this plus
#: "1.2 GB" stays inside WARMUP_MESSAGE_MAX_CELLS.
WARMUP_DOWNLOAD_MESSAGE_TEMPLATE = "Downloading speech model… {size}"
#: Inactivity bound for a positively attributed active HTTP artifact
#: (`dictation.model_prepare_stall_seconds`). Opaque native loading is excluded;
#: only observed bytes belonging to this attempt reset the download clock.
DEFAULT_MODEL_PREPARE_STALL_SECONDS = 120.0
#: TASK-33621.21 AC#1 (owner decision, 2026-11-20): opaque loading has no
#: automatic bound (ADR-284), so after `STILL_PREPARING_NOTICE_SECONDS` with
#: no visible progress the chip says the attempt is still going and how to
#: leave it. A note, not a failure: the attempt keeps waiting and Cancel is
#: unchanged. Sized by measurement at 80x24, where the preparing chip leaves
#: the draft no room: "◐ " plus this (28 cells) is the longest wording that
#: paints whole beside every cell of the Cancel button. "Still preparing…
#: keep waiting or Cancel" (41) pushed Cancel off the row entirely, and even
#: the busy copy's full-width presentation offers it 41 of the 42 cells it
#: needs. A painted test pins it at 80x24 and 235x52.
WARMUP_STILL_PREPARING_MESSAGE = "Still preparing… or Cancel"
#: Two minutes, the same time `DEFAULT_MODEL_PREPARE_STALL_SECONDS` lets an
#: observed download go without progress before calling it stalled; well past
#: a cached load (~1 s) and a fast first download (the 2.4 GB parakeet model
#: streamed at ~31 MB/s live, about 80 s), well short of the 52 minutes the
#: original report sat through with no word. Real progress is TASK-33621.110.
STILL_PREPARING_NOTICE_SECONDS = 120.0
WARMUP_CANCELLED_MESSAGE = (
    "Dictation cancelled. Model preparation may continue in the background. "
    "Quit to stop it."
)
WARMUP_PENDING_FAILURE = (
    "Speech model preparation is still finishing.",
    "Nothing was recorded. Try again when ready, or quit to stop background work.",
)
WARMUP_CLEANUP_FAILURE = (
    "Speech model cleanup failed.",
    "Nothing was recorded. Quit and restart the app before trying again.",
)

# --- Stop-side outcomes ----------------------------------------------------
#
# The transcription worker was still running when the service's join expired,
# so the transcript is not empty because the microphone was silent -- it is
# empty because the work never finished. Saying "no audio was captured" here
# blames the one component that was demonstrably working.
TRANSCRIPTION_INCOMPLETE_REASON = (
    "Transcription did not finish before dictation stopped."
)
TRANSCRIPTION_INCOMPLETE_REMEDY = (
    "The speech model was still running. Try a shorter capture or a faster "
    "model, or raise dictation.stop_join_timeout_seconds."
)
NO_CAPTURE_MESSAGE = "No audio was captured from the microphone."
NO_SPEECH_MESSAGE = "Transcription returned no speech."


@dataclass(frozen=True)
class Availability:
    """Whether dictation can run, and what to do about it if not."""

    ok: bool
    kind: str = "ok"  # "ok" | "missing-capture" | "missing-provider"
    reason: str = ""
    remedy: str = ""


def capture_available() -> bool:
    """Return True when at least one audio capture backend is installed.

    Returns:
        True when a `CAPTURE_MODULES` backend resolves AND every module in
        `CAPTURE_REQUIRED_MODULES` (NumPy) also resolves -- a backend alone
        is not enough, since `AudioRecordingService` refuses to construct
        without NumPy no matter which backend it picked.
    """
    if not all(_module_installed(name) for name in CAPTURE_REQUIRED_MODULES):
        return False
    return any(_module_installed(name) for name in CAPTURE_MODULES)


def _faster_whisper_model_is_local(model: str) -> bool:
    """Resolve a faster-whisper model from local cache without downloading."""

    try:
        from ..Utils.optional_deps import require_dependency

        utilities = require_dependency(
            "faster_whisper",
            "transcription_faster_whisper",
        )
        utilities.download_model(model, local_files_only=True)
    except Exception:  # noqa: BLE001 - cache misses vary by hub version
        logger.opt(exception=True).debug(
            "Faster-whisper retry model is not available in the local cache"
        )
        return False
    return True


def probe() -> Availability:
    """Report whether dictation is usable, distinguishing the two failures.

    Returns:
        `Availability(ok=True)` when a capture backend and a transcription
        provider are both present; otherwise `ok=False` with `kind` set to
        `"missing-capture"` or `"missing-provider"` and a UI-ready
        `reason`/`remedy` pair for whichever is absent.
    """
    if not capture_available():
        logger.debug("Console dictation unavailable: no capture backend")
        return Availability(
            ok=False,
            kind="missing-capture",
            reason=CAPTURE_REASON,
            remedy=CAPTURE_REMEDY,
        )
    if not installed_local_providers():
        logger.debug("Console dictation unavailable: no transcription provider")
        return Availability(
            ok=False,
            kind="missing-provider",
            reason=PROVIDER_REASON,
            remedy=PROVIDER_REMEDY,
        )
    return Availability(ok=True)


DEFAULT_LANGUAGE = "en"

#: The provider `resolve()` picks a dictation-specific fast model for when
#: `dictation.model` is unset -- see `_dictation_model_override` and the
#: `model` block in `resolve()` below.
DICTATION_FAST_MODEL_PROVIDER = "faster-whisper"
#: Measured on real hardware (a loaded machine, one short "console stop" WAV):
#: the transcription stack's own default faster-whisper model,
#: `distil-large-v3`, took 11.47s to transcribe it -- dead on arrival for a
#: spoken command, and with zero feedback while it ran (see
#: `VoiceSegmentTranscribing`). `base` measured 1.43s on the identical WAV,
#: transcribing it correctly. `dictation.model`, when set, always wins over
#: this; this is only the *unset* default for a dictation capture, and it
#: never changes what the transcription stack itself uses elsewhere.
DICTATION_FAST_MODEL_DEFAULT = "base"
DICTATION_RETRY_FAILED_REASON = "Dictation retry failed."


@dataclass(frozen=True)
class EffectiveConfig:
    """The transcription settings dictation will actually run with."""

    provider: str
    model: str | None
    language: str
    configured_provider: str
    was_overridden: bool
    #: True when `model` is NOT what `transcription.default_model` would have
    #: produced -- an explicit `dictation.model` override; (when that key is
    #: unset and `provider` resolved to `DICTATION_FAST_MODEL_PROVIDER`) the
    #: dictation-specific fast default; or (when that key is unset and
    #: `provider` resolved to anything else) `configured_model` naming
    #: something that is being deliberately discarded in favor of `None` --
    #: see the `model` block in `resolve()`: a non-faster-whisper provider
    #: never inherits `transcription.default_model`, since that value may
    #: name a model belonging to an entirely different provider (a Whisper
    #: model handed to parakeet-mlx 404s trying to load it as a HuggingFace
    #: repo). Mirrors `was_overridden`'s provenance role, scoped to the model
    #: rather than the provider: `was_overridden` means "the configured
    #: provider wasn't available," this means "dictation chose a different
    #: model than the transcription stack on purpose," which is a distinct
    #: reason and never itself a failure.
    model_overridden_for_dictation: bool = False
    #: `transcription.default_model`'s raw configured value, independent of
    #: what `model` ended up being -- the transcription stack's own answer to
    #: "what model would this be without dictation's fast-default policy."
    #: `None` when nothing is configured there.
    configured_model: str | None = None
    #: True only for the fast-default branch specifically (unset
    #: `dictation.model`, `provider` resolved to `DICTATION_FAST_MODEL_PROVIDER`)
    #: AND `configured_model` names something other than
    #: `DICTATION_FAST_MODEL_DEFAULT` -- i.e. the fast default actually
    #: displaced a value the user configured elsewhere, not merely a bare
    #: default winning over an equally-unconfigured slot. False for an
    #: explicit `dictation.model` override (the user's own deliberate choice
    #: needs no advisory) and false when there was nothing configured to
    #: displace. Drives `VoiceDictationModelDefaulted` (review finding L1).
    fast_default_displaced_configured_model: bool = False


def _dictation_model_override() -> str | None:
    """Read `dictation.model`, the dictation-specific model override.

    Same warn+fallback shape as this module's other config readers (see
    `command_prefix()`/`warm_before_capture_enabled()`): a blank or
    whitespace-only value is treated as unset, not an error, and a non-string
    value is logged and ignored rather than propagated as a confusing type
    into `EffectiveConfig.model`.

    Returns:
        The configured model name, stripped, or `None` when unset, blank, or
        not a string.
    """
    raw = get_cli_setting("dictation", "model", None)
    if raw is None:
        return None
    if not isinstance(raw, str):
        logger.warning(
            "dictation.model must be a string (got {!r}); ignoring",
            raw,
        )
        return None
    value = raw.strip()
    return value or None


#: The provider `resolve()` may choose over the shipped default when its model
#: is installed (TASK-45163). Exact id, as `LOCAL_PROVIDER_MODULES` spells it.
PARAKEET_ONNX_PROVIDER = "parakeet-onnx"

#: What the Parakeet path loads when handed no model:
#: `stt_batch_routing.PARAKEET_V2_MODEL`, spelled out because importing it
#: here would pull the STT stack into app start (a test pins the two equal).
PARAKEET_ONNX_DEFAULT_MODEL = "nemo-parakeet-tdt-0.6b-v2"

#: `dictation.provider` values that mean "no explicit choice". The STTS
#: Dictation view saves `auto` by default.
_DICTATION_PROVIDER_UNSET = frozenset({"", "auto"})


def _dictation_provider_override(installed: tuple[str, ...]) -> str | None:
    """Read `dictation.provider`, the explicit dictation engine (TASK-45163).

    Honoured only when it names an installed local provider. `auto` or blank
    means no choice; a cloud provider (the STTS Dictation view offers two) is
    ignored because the Console never sends audio off the machine; and a
    local provider that is not installed is ignored rather than failing the
    press, with an info line in the log. A legacy id is read through
    `normalize_provider_id`, never written back.

    Args:
        installed: `installed_local_providers()`'s answer for this resolution.

    Returns:
        The provider to use, or `None` when there is no usable explicit choice.
    """
    raw = get_cli_setting("dictation", "provider", None)
    if raw is None:
        return None
    if not isinstance(raw, str):
        logger.warning(
            "dictation.provider must be a string (got {}); ignoring",
            type(raw).__name__,
        )
        return None
    value = normalize_provider_id(raw.strip())
    if value in _DICTATION_PROVIDER_UNSET:
        return None
    if value in installed:
        return value
    logger.info(
        "dictation.provider '{}' is not an installed local engine; ignoring it",
        value,
    )
    return None


def _parakeet_source_ready(model: str | None) -> bool:
    """Whether Parakeet ONNX has a local model to load for this dictation.

    Asks `STT.parakeet_sources.parakeet_source_available` about the exact
    root the Console's Parakeet path would load: `model` (or Parakeet v2 when
    unset) at `transcription.default_precision`, the same two values
    `TranscriptionService.transcribe_buffer` resolves. A `model` that is not
    a Parakeet model (a Whisper name in `dictation.model`) has no root, so
    the answer is False and dictation stays on faster-whisper.

    Imported here, not at module top: the Parakeet source stack pulls in the
    model-artifact store, and `resolve()` runs at app start. Callers reach
    this only once `parakeet-onnx` is installed. Config reads go through this
    module's `get_cli_setting`, the seam tests patch.

    Args:
        model: The `dictation.model` override, or `None`.

    Returns:
        True when a source exists; False when none does, or when looking
        failed (logged), so a probe fault never breaks the press.
    """
    try:
        from ..Local_Ingestion.stt_batch_routing import PARAKEET_V2_MODEL
        from ..STT.parakeet_sources import (
            ParakeetSourceKey,
            parakeet_source_available,
        )

        precision = (
            str(get_cli_setting("transcription", "default_precision", "int8") or "int8")
            .strip()
            .lower()
        )
        try:
            key = ParakeetSourceKey.from_values(model or PARAKEET_V2_MODEL, precision)
        except ValueError:
            return False
        return parakeet_source_available(key, read_setting=get_cli_setting)
    except Exception:  # noqa: BLE001 - a probe fault must not break dictation
        logger.opt(exception=True).warning(
            "Console dictation could not check for an installed Parakeet model"
        )
        return False


def _parakeet_models_for(language: str) -> tuple[str, ...]:
    """The Parakeet models that can transcribe `language`, best first.

    The same rule as the Library's batch routing (`stt_batch_routing`): v2 is
    English-only and v3 covers a validated list of European languages. v3
    also reads English, so it serves an English user who installed only v3.
    `auto` and every other language get none: Parakeet would write wrong text
    without saying so, where faster-whisper handles them.

    Args:
        language: The `transcription.default_language` value.

    Returns:
        Model ids to look for, in order; empty when Parakeet cannot serve it.
    """
    from ..Local_Ingestion.stt_batch_routing import (
        PARAKEET_V2_MODEL,
        PARAKEET_V3_MODEL,
    )
    from ..STT.contracts import language_code
    from ..STT.routing import VALIDATED_V3_LANGUAGES

    code = language_code(language)
    if code == "en":
        return (PARAKEET_V2_MODEL, PARAKEET_V3_MODEL)
    if code in VALIDATED_V3_LANGUAGES:
        return (PARAKEET_V3_MODEL,)
    return ()


def _installed_parakeet_model(
    language: str, *, any_language: bool = False
) -> str | None:
    """The first installed Parakeet model that can transcribe `language`.

    Args:
        language: The configured transcription language.
        any_language: Then look for v3 and v2 whatever they read.

    Returns:
        The model id, or `None` when none of them is installed.
    """
    try:
        models = _parakeet_models_for(language)
        if any_language:
            models += tuple(reversed(_parakeet_models_for("en")))
    except Exception:  # noqa: BLE001 - as in `_parakeet_source_ready`
        logger.opt(exception=True).warning(
            "Console dictation could not list the Parakeet models"
        )
        return None
    return next((model for model in models if _parakeet_source_ready(model)), None)


def parakeet_model_override(language: str) -> str | None:
    """The model to name when Parakeet ONNX was chosen without one.

    The user named the engine, so an installed model is used even when none
    reads `language` (`auto` included): asking for one that is not there would
    only fail. v3 goes first then, since v2 writes everything as English.

    Args:
        language: The configured transcription language.

    Returns:
        The first installed model of those that read `language`, then v3, then
        v2; `None` when that is the engine's own default or none is installed.
        Loading the default then reports what is missing.
    """
    model = _installed_parakeet_model(language, any_language=True)
    return None if model == PARAKEET_ONNX_DEFAULT_MODEL else model


def _parakeet_model_to_prefer(
    installed: tuple[str, ...],
    dictation_model: str | None,
    language: str,
) -> str | None:
    """The installed Parakeet model that should win over the shipped default.

    Also what decides whether Parakeet may stand in for a configured engine
    that is not installed.

    A fresh config on Windows and Linux writes `faster-whisper`, and nothing
    that installs Parakeet (Lab ▸ Models, the Library import rail) changes it,
    so before TASK-45163 a user with Parakeet installed still had Whisper
    downloaded on the first press. The owner's rule (2026-12-04): while the
    configured provider is unset or still `faster-whisper`, an installed
    Parakeet with a model on disk wins; any other configured provider is a
    deliberate choice and stays. `dictation.provider` is the way to keep
    faster-whisper anyway.

    Args:
        installed: `installed_local_providers()`'s answer.
        dictation_model: The `dictation.model` override, or `None`. A Parakeet
            id there is the user's own pick, so the language is not checked.
        language: The configured transcription language.

    Returns:
        The model `resolve()` should load with `parakeet-onnx`, or `None` to
        use another engine.
    """
    if PARAKEET_ONNX_PROVIDER not in installed:
        return None
    if dictation_model is not None:
        return dictation_model if _parakeet_source_ready(dictation_model) else None
    return _installed_parakeet_model(language)


def resolve_configured() -> EffectiveConfig | None:
    """Resolve the configured engine, without the dictation-only choices.

    For callers that borrow dictation's config reading but cannot run every
    engine dictation can (TASK-45163):

    - Meetings build a `TranscriptionService` with no shared local executor,
      and `parakeet-onnx` refuses to transcribe without one.
    - The process-based hands-free pipeline loads its model in a child that
      gets neither this profile's location nor a Parakeet source, and resolves
      on the UI loop, where the Parakeet probe is too slow.

    `dictation.provider` and the installed-Parakeet preference are therefore
    not consulted here.

    Returns:
        The settings to run with, or None when no local provider is installed.
    """
    return _resolve(dictation_choices=False)


def resolve() -> EffectiveConfig | None:
    """Choose the provider before the dictation service gets the chance.

    `LazyLiveDictationService._initialize_streaming_transcriber` rewrites the
    provider to `parakeet-mlx` whenever privacy mode is on and the chosen
    provider is not local -- silently, and to an Apple-Silicon-only provider.
    This function only ever returns something from `LOCAL_STT_PROVIDERS`, which
    is the identical tuple that privacy check consumes, so that branch cannot
    fire on anything this returns.

    That guarantee is structural, not incidental: it held by luck when both
    lists happened to name the same three providers, and broke the moment this
    module's catalogue grew to seven while the service's allowlist stayed at
    three -- the Console warmed and announced one model, then transcribed with
    another. Both now read `Utils/local_stt_providers.LOCAL_STT_PROVIDERS`.

    Model resolution is provider-scoped and never inherits
    `transcription.default_model` across providers: `dictation.model` wins
    when set (for any provider); failing that, a `DICTATION_FAST_MODEL_PROVIDER`
    (`faster-whisper`) resolution defaults to `DICTATION_FAST_MODEL_DEFAULT`
    rather than inheriting whatever (potentially much slower) model the
    transcription stack is configured with (see `_dictation_model_override`'s
    docstring for the measured numbers behind that default); and every other
    provider gets `None`, letting that provider's own transcription path load
    its own default. `transcription.default_model` is a single, provider-
    agnostic config key, so its value belongs to whichever provider the
    transcription stack itself is configured for -- handing that name to a
    *different* resolved provider is not a fallback, it is a wrong argument:
    parakeet-mlx asked to load a Whisper model name (e.g. `distil-large-v3`)
    tries to fetch it as a HuggingFace repo and 404s, which previously killed
    the capture outright (live-reproduced). `None` flows through
    `warm_transcription_model()`/`LazyLiveDictationService` to
    `TranscriptionService.transcribe_buffer()`/`create_streaming_transcriber()`
    unchanged -- both already do `model or <their own default>`, which is
    exactly the "no model given" case they use for direct calls, so this
    needs no matching change on that side.

    Provider precedence (TASK-45163): `dictation.provider` when it names an
    installed local provider; then `parakeet-onnx` when the configured
    provider is unset or the shipped `faster-whisper` default and a Parakeet
    model for the configured language is installed
    (`_parakeet_model_to_prefer`); then the configured provider; then the
    first installed one, which alone sets `was_overridden`, and is Parakeet
    ONNX only with a model for the language, or with nothing else installed. A
    `dictation.model` that belongs to another engine than the one chosen is ignored.

    Returns:
        The settings to run with, or None when no local provider is installed.
    """
    return _resolve(dictation_choices=True)


def resolve_automatic(language: str) -> EffectiveConfig | None:
    """What `resolve()` chooses for a caller whose own engine choice is Auto.

    The Speech Recognition view has its own language, and its pick may not be
    saved yet, so `dictation.provider` is not read.

    Args:
        language: The caller's language, instead of
            `transcription.default_language`.

    Returns:
        The settings to run with, or None when no local provider is installed.
    """
    return _resolve(dictation_choices=True, own_language=language)


def _resolve(
    *, dictation_choices: bool, own_language: str | None = None
) -> EffectiveConfig | None:
    """Shared body of `resolve()`, `resolve_configured()` and `resolve_automatic()`.

    Args:
        dictation_choices: Whether `dictation.provider` and the installed
            Parakeet preference take part.
        own_language: The language of a caller that decides it, and the
            engine, itself: then `dictation.provider` does not take part.

    Returns:
        The settings to run with, or None when no local provider is installed.
    """
    installed = installed_local_providers()
    if not installed:
        return None

    # Key names matter and are easy to get wrong: the [transcription] section
    # uses `default_provider`/`default_model`/`default_language` (config.py:3333),
    # and the raw TOML section `STTSettings` is stored in the loaded config under
    # `STT_settings` (config.py:1548). Reading `provider`/`model`/`language` or
    # `STTSettings` silently returns the default and defeats this whole function.
    configured = get_cli_setting(
        "transcription", "default_provider", None
    ) or get_cli_setting("STT_settings", "default_stt_provider", "")
    configured = str(configured or "")
    dictation_model = _dictation_model_override()
    language = own_language or str(
        get_cli_setting("transcription", "default_language", DEFAULT_LANGUAGE)
        or DEFAULT_LANGUAGE
    )

    # TASK-45163, in precedence order: an explicit `dictation.provider`; an
    # installed Parakeet over the shipped `faster-whisper` default; the
    # configured provider; the first installed one. Only that last step is a
    # substitution the user is told about (`was_overridden`) -- the first two
    # are the user's own choice and the documented default.
    substituted = False
    shipped_default = configured in ("", DICTATION_FAST_MODEL_PROVIDER)
    parakeet_model: str | None = None
    explicit_provider = None
    if dictation_choices:
        if own_language is None:
            explicit_provider = _dictation_provider_override(installed)
        if explicit_provider is None and (
            shipped_default or configured not in installed
        ):
            parakeet_model = _parakeet_model_to_prefer(
                installed, dictation_model, language
            )
    if explicit_provider is not None:
        provider = explicit_provider
    elif shipped_default and parakeet_model is not None:
        provider = PARAKEET_ONNX_PROVIDER
        logger.info(
            "Console dictation using the installed Parakeet model instead of "
            "the default '{}'",
            configured or DICTATION_FAST_MODEL_PROVIDER,
        )
    elif configured in installed:
        provider = configured
    else:
        # Preference order is LOCAL_PROVIDER_MODULES' declaration order, headed
        # by Parakeet ONNX: that one only with a model to load, and never for a
        # caller that cannot run it, while another engine is installed.
        others = [name for name in installed if name != PARAKEET_ONNX_PROVIDER]
        provider = PARAKEET_ONNX_PROVIDER
        if parakeet_model is None and others:
            provider = others[0]
        substituted = bool(configured)
        if configured:
            logger.info(
                "Console dictation provider '{}' unavailable; using '{}'",
                configured,
                provider,
            )

    if dictation_model is not None and not model_fits_provider(
        provider, dictation_model
    ):
        logger.info(
            "dictation.model does not belong to '{}'; using that engine's default",
            provider,
        )
        dictation_model = None
    if (
        dictation_choices
        and provider == PARAKEET_ONNX_PROVIDER
        and dictation_model is None
        and parakeet_model is None
    ):
        # Parakeet was named outright, with no model of its own.
        parakeet_model = parakeet_model_override(language)

    # `dictation.model` (when set for this engine) wins; failing that, a
    # `faster-whisper` resolution gets a dictation-specific fast default
    # rather than inheriting `transcription.default_model` (typically
    # distil-large-v3, measured ~11.5s per short segment on a loaded machine
    # -- see `DICTATION_FAST_MODEL_DEFAULT`). Every OTHER provider gets
    # `None`: `transcription.default_model` is not scoped to any particular
    # provider, so it may well name a model that belongs to a provider other
    # than the one that just resolved (see the `model` docstring block above
    # `resolve()` and `EffectiveConfig.model_overridden_for_dictation`).
    #
    # Read once, up front: needed both to decide whether the `else` branch's
    # `None` is itself a displacement (`model_overridden_for_dictation`) and,
    # in the fast-default branch, to tell "displaced a value the user
    # actually configured" apart from "there was nothing there to displace"
    # (`fast_default_displaced_configured_model`, review finding L1).
    configured_model_raw = get_cli_setting("transcription", "default_model", None)
    configured_model = str(configured_model_raw) if configured_model_raw else None

    fast_default_displaced_configured_model = False
    if dictation_model is not None:
        model = dictation_model
        model_overridden_for_dictation = True
    elif provider == DICTATION_FAST_MODEL_PROVIDER:
        model = DICTATION_FAST_MODEL_DEFAULT
        model_overridden_for_dictation = True
        fast_default_displaced_configured_model = bool(
            configured_model and configured_model != DICTATION_FAST_MODEL_DEFAULT
        )
    else:
        # Not `configured_model`: see the provider-scoping note above. `None`
        # lets the provider's own transcription path pick its own default
        # (`TranscriptionService.transcribe_buffer()`/
        # `create_streaming_transcriber()` both already do
        # `model or <their own default>`). Parakeet ONNX is the exception:
        # the model found installed above, unless it is that default.
        model = None if parakeet_model == PARAKEET_ONNX_DEFAULT_MODEL else parakeet_model
        model_overridden_for_dictation = configured_model is not None

    return EffectiveConfig(
        provider=provider,
        model=model,
        language=language,
        configured_provider=configured,
        was_overridden=substituted,
        model_overridden_for_dictation=model_overridden_for_dictation,
        configured_model=configured_model,
        fast_default_displaced_configured_model=fast_default_displaced_configured_model,
    )


STATE_UNAVAILABLE = "unavailable"
STATE_IDLE = "idle"
STATE_PREPARING = "preparing"
STATE_LISTENING = "listening"
STATE_FINISHING = "finishing"
STATE_ERROR = "error"


@dataclass(frozen=True)
class VoicePartial:
    """In-flight recognizer text; superseded by the next partial or final."""

    text: str


@dataclass(frozen=True)
class VoiceFinal:
    """A segment the recognizer finalized on the silence threshold."""

    text: str


@dataclass(frozen=True)
class VoiceSegmentTranscribing:
    """The silence gate closed a segment; its transcription is starting or done.

    Recognizer-driven, exactly like `VoicePartial`: fired from
    `LazyLiveDictationService._transcribe_segment_audio`, on the processing
    thread, TWICE per segment -- `done=False` right before the call that can
    take seconds, `done=True` right after it returns, unconditionally
    (`dictation_service_lazy.py`'s module docstring has the measured
    latencies, and `_transcribe_segment_audio`'s docstring has the
    unconditional-completion rationale). Under the segment-at-silence
    architecture there is otherwise no signal at all in that gap -- no live
    partial text, nothing -- so without the `done=False` half a multi-second
    pause between the silence pause and the next `VoiceFinal`/`VoiceCommand`
    looks identical to a dead capture.

    The `done=True` half exists for a narrower but load-bearing reason
    (review finding M1): a segment that transcribes to blank/whitespace --
    routine for room noise or a too-short VAD sliver -- fires neither
    `VoicePartial` nor `VoiceFinal`, so without an unconditional completion
    signal a consumer that shows a transcribing indication on `done=False`
    and clears it on the next final/command/state-change would have nothing
    to clear it on; the indication would stick for the rest of the capture,
    claiming work is in flight when it is not. Consumers therefore clear the
    indication on `done=True` OR on the next final/command/state-change,
    whichever comes first; see `ConsoleComposerBar.set_voice_segment_transcribing`.

    Carries no payload beyond `done` -- there is nothing else to say.

    Not proof the recognizer produced anything: it only proves the silence
    gate fired (and, for `done=True`, that the transcription call returned).
    `ConsoleStreamingDictationSession._handle_event` deliberately does NOT
    set `_heard_recognizer_output` for either half of this event -- see that
    method's docstring for why the distinction matters for the silent-capture
    messaging in `stop_and_transcribe()`.

    Attributes:
        done: False for the "started" signal, True for the "completed"
            signal (fired unconditionally, blank result or not).
    """

    done: bool = False


@dataclass(frozen=True)
class VoiceSpeechResumed:
    """The microphone is delivering speech again after a silence-gated pause.

    Fired from `LazyLiveDictationService._audio_callback` the instant a frame
    arrives with `last_speech_time == 0` for any reason other than being the
    capture's very first frame -- which only happens right after
    `_processing_loop`'s silence gate has zeroed it mid-capture (see
    `SILENCE_THRESHOLD_SECONDS`). Capture start itself never fires this: that
    is `_capture_saw_first_frame`'s whole job (see `_audio_callback`'s inline
    comment for the exact rule).

    A mic-side fact, not recognizer output: it says only that the recorder is
    receiving audio again, nothing about what the recognizer will eventually
    produce from it. `ConsoleStreamingDictationSession._handle_event`
    (chat_screen.py) forwards it like any other unhandled event -- generation
    gated, same as `VoicePartial` -- and deliberately does NOT set
    `_heard_recognizer_output` and does NOT touch `_segments` for it, for the
    same reason `VoiceSegmentTranscribing`'s docstring gives, one step further
    upstream: even a `VoiceSegmentTranscribing` proves the silence gate fired
    on real accumulated audio, but this event proves nothing more than "a
    frame arrived."

    Carries no payload -- there is nothing else to say.
    """


@dataclass(frozen=True)
class VoiceSegmentNoFinal:
    """A segment finished transcribing to nothing -- no `VoiceFinal` will
    ever follow it.

    Fired from `LazyLiveDictationService._transcribe_segment_audio`, on the
    processing thread, immediately after its own unconditional
    `VoiceSegmentTranscribing(done=True)`, and only on that method's
    blank/whitespace-only branch (routine for room noise or a too-short VAD
    sliver, same as `VoiceSegmentTranscribing`'s own docstring explains --
    `_handle_partial_text` no-ops on blank input, so neither a partial nor a
    final ever fires for a segment like this).

    `ChatScreen._handle_console_dictation_event` (chat_screen.py) forwards
    it like any other unhandled event -- generation gated, same as
    `VoiceSpeechResumed` -- and routes it to the hands-free loop's
    `HandsFreeController.on_segment_no_final()`, which is the one consumer
    that needs it: without a positive "nothing is coming" signal for a
    blank segment, a resume latch armed while that segment was (unknowingly)
    about to produce nothing would sit armed and incorrectly swallow the
    NEXT real segment's `VoiceFinal` (see that method's docstring for the
    full mechanism).

    Carries no payload -- there is nothing else to say.
    """


@dataclass(frozen=True)
class VoiceCommand:
    """A finalized segment that matched the spoken-command grammar.

    Kept as dumb as its `VoiceFinal`/`VoicePartial` siblings: it will later
    cross a thread boundary through the same `post_message` wrappers, so it
    carries nothing beyond the resolved command name.

    Attributes:
        name: One of `COMMAND_PHRASES`' values (e.g. `"send"`,
            `"new-paragraph"`).
    """

    name: str


@dataclass(frozen=True)
class VoiceStateChanged:
    """The controller's state machine transitioned to `state`."""

    state: str


@dataclass(frozen=True)
class VoiceFailed:
    """Dictation could not proceed; `reason`/`remedy` are UI-ready text."""

    reason: str
    remedy: str = ""
    retry_available: bool = False


@dataclass(frozen=True)
class VoiceLocalSTTBusy:
    """Shared local transcription is active; this capture owns next admission."""

    message: str = "Local transcription busy — dictation will run next."


@dataclass(frozen=True)
class VoiceProviderOverridden:
    """The `configured` provider was unavailable; `effective` is what ran instead."""

    configured: str
    effective: str


@dataclass(frozen=True)
class VoiceDictationModelDefaulted:
    """Dictation's fast-model default (`effective`) displaced `configured`.

    Emitted only when `EffectiveConfig.fast_default_displaced_configured_model`
    is True: `dictation.model` was unset, the resolved provider is
    `DICTATION_FAST_MODEL_PROVIDER`, and the transcription stack has its own
    `transcription.default_model` configured to something else. A user who
    deliberately set that value otherwise gets `DICTATION_FAST_MODEL_DEFAULT`
    with no runtime signal at all (review finding L1) -- the only prior
    disclosure was a comment in the config guide. Mirrors
    `VoiceProviderOverridden`'s shape and its two-tier once-per-run latch
    (per-controller `_model_default_announced`, app-instance
    `_console_dictation_model_default_notified`).

    Attributes:
        configured: `transcription.default_model`'s raw configured value.
        effective: The model dictation is actually using instead
            (`DICTATION_FAST_MODEL_DEFAULT`).
    """

    configured: str
    effective: str


@dataclass(frozen=True)
class VoiceModelPreparing:
    """The speech model is loading, before the microphone opens.

    Emitted from `preparing`, so the UI can say *why* it is sitting there --
    a first-run model download is minutes long and looks exactly like a hang
    otherwise.

    Attributes:
        message: Chip-sized status text, short enough to paint whole in the
            composer's one-row voice chip.
        detail: The longer explanation, for a surface with room to show it.
            Empty when there is nothing more to say than `message`.
        first_run: True when this process has not loaded this model before.
    """

    message: str
    detail: str = ""
    first_run: bool = False


@dataclass(frozen=True)
class VoiceVadUnavailable:
    """The capture started, but the recorder's voice-activity detection did not.

    Dictation itself still works -- the recorder falls back to forwarding
    every frame -- but a segment then only finalizes when the capture stops,
    so a command spoken mid-capture (see `COMMAND_PHRASES`) can never fire.
    """


#: Shown once per app run when `VoiceVadUnavailable` fires (see
#: `ConsoleVoiceInputController._maybe_report_vad_unavailable`). Not spoken:
#: the microphone is open when this would need to be said, and speaking over
#: an open mic is exactly what `spoken_feedback` avoids everywhere else.
VAD_UNAVAILABLE_MESSAGE = (
    "Voice input is degraded: voice-activity detection (webrtcvad) is not "
    "installed in this Python environment. NOTHING will appear until you "
    "press stop, and voice commands will not fire. Run the app from a "
    "Python with the speech_recording extras installed."
)


@dataclass(frozen=True)
class CaptureOutcome:
    """What the dictation service reported about a finished capture.

    Exists so an empty transcript can be attributed correctly instead of
    always being blamed on the microphone.

    Attributes:
        captured_bytes: PCM bytes the recorder actually delivered, or None
            when the service did not say (older/fake services).
        transcription_complete: False when the service's processing thread was
            still working at the moment its join expired, so anything still in
            flight was dropped.
    """

    captured_bytes: int | None = None
    transcription_complete: bool = True


# --- Spoken-command grammar -------------------------------------------------
#
# A finalized segment is either a command ("Console, send.") or dictated text
# -- there is no third option, and an ambiguous segment always resolves to
# text. Whole-segment match only, against the *normalized* segment: matching
# on a substring or a prefix would make "Console send button is broken" (a
# sentence a user might actually dictate) fire the send command.
DEFAULT_COMMAND_PREFIX = "console"

#: Normalized phrase (after `normalize_spoken`, prefix stripped) -> command
#: name. Command names are kebab-case, independent of the spoken phrasing.
COMMAND_PHRASES: dict[str, str] = {
    "new paragraph": "new-paragraph",
    "new line": "new-line",
    "stop": "stop",
    "send": "send",
    "discard": "discard",
    "read that back": "read-that-back",
    "new session": "new-session",
    "hands free": "hands-free",
}

#: Recognizer mis-hearings observed on real hardware, mapped to the phrase
#: the speaker actually said. Consulted ONLY after an exact `COMMAND_PHRASES`
#: match fails, and only for the whole prefix-stripped remainder -- so the
#: fail-open rule ("ambiguous resolves to text") still governs everything not
#: literally in this table. Every entry must name the incident that earned
#: it; do not add speculative homophones, each one widens what can no longer
#: be dictated as text.
MISHEARD_PHRASES: dict[str, str] = {
    # parakeet-mlx, live 2026-07-31: the user's spoken "stop" repeatedly
    # transcribed as "dot" ("Console dot.").
    "dot": "stop",
    # parakeet-mlx, live 2026-07-31 (app run): spoken "console stop" heard as
    # "console dot", then parakeet's LM auto-completed the familiar pattern to
    # "Console.com" -- which normalizes to "console com". "stop"'s false-fire
    # cost is low (it just ends the capture), unlike e.g. "send".
    "dot com": "stop",
    "com": "stop",
}

#: Mis-heard prefix variants, same evidence rule as `MISHEARD_PHRASES`.
#: parakeet-mlx, live 2026-07-31: "console" transcribed as "consoles"
#: ("Consoles. Stop.").
MISHEARD_PREFIXES: tuple[str, ...] = ("consoles",)


def normalize_spoken(text: str) -> str:
    """Fold recognizer output down to the shape the grammar matches against.

    Lowercases, removes ALL punctuation, and collapses whitespace.
    Punctuation is stripped entirely rather than just trimmed from the ends:
    recognizers commonly emit an internal comma after the command prefix
    ("Console, send."), and preserving it would mean that -- the single most
    natural phrasing -- could never match.

    "All punctuation" means every character whose `unicodedata.category`
    starts with `"P"` (the Unicode punctuation categories: Po, Pc, Pd, Ps,
    Pe, Pi, Pf), plus everything in ASCII `string.punctuation` as a belt.
    The two are not the same set: several ASCII punctuation characters
    (`$+<=>^`|~`) are Unicode Symbol characters (category `S`), not
    Punctuation, so `unicodedata` alone would miss them. Conversely, plain
    `string.punctuation` alone would miss the Unicode marks Whisper-family
    recognizers actually emit -- right single quote U+2019, em dash U+2014,
    ellipsis U+2026 -- so a hesitant "Console… send" or a curly-quoted
    "Console, 'send'" would fail open to text and the command would silently
    never fire.

    Args:
        text: Raw recognizer output for one finalized segment.

    Returns:
        The normalized text, e.g. `"Console, send."` -> `"console send"`,
        `"Console… send"` -> `"console send"`.
    """
    lowered = text.lower()
    # Punctuation becomes a SPACE, never plain deletion: parakeet's inverse
    # text normalization writes patterns like "Console.com" with no spaces
    # (live 2026-07-31, spoken "console stop"), and deleting the period glued
    # the words into "consolecom" -- a token no grammar entry or mis-hear
    # alias could ever match. Splitting on the space and re-collapsing keeps
    # every previously-matching form matching.
    kept = [
        " "
        if (unicodedata.category(ch).startswith("P") or ch in string.punctuation)
        else ch
        for ch in lowered
    ]
    return " ".join("".join(kept).split())


def command_prefix() -> str:
    """Return the configured wake phrase that precedes every voice command.

    Reads `dictation.command_prefix`. A blank (empty or whitespace-only)
    value is treated the same as unset, since it would otherwise make every
    normalized segment match every command phrase.

    Returns:
        The configured prefix, lowercased and stripped, or
        `DEFAULT_COMMAND_PREFIX` when unset or blank.
    """
    configured = get_cli_setting("dictation", "command_prefix", None)
    prefix = str(configured or "").strip().lower()
    return prefix or DEFAULT_COMMAND_PREFIX


def classify_segment(text: str) -> "VoiceCommand | VoiceFinal":
    """Classify one finalized segment as a spoken command or dictated text.

    Matches only the whole normalized segment against
    `f"{command_prefix()} {phrase}"` for each phrase in `COMMAND_PHRASES`.
    Anything else -- including a correctly prefixed typo, or the prefix
    followed by unrelated words -- fails open to `VoiceFinal` with the
    original, unmodified text, since misrecognizing dictated text as a
    command silently discards what the user said.

    Exact matches are tried first. When none hits, the whole segment is
    retried against `MISHEARD_PHRASES`/`MISHEARD_PREFIXES` -- curated,
    incident-backed recognizer mis-hearings ("Console dot." for "console
    stop") -- still whole-segment-only, so ordinary prose can no more match
    an alias than it could match the real phrase.

    Args:
        text: Raw recognizer output for one finalized segment.

    Returns:
        A `VoiceCommand` when the segment matches the grammar exactly,
        otherwise a `VoiceFinal` carrying `text` unchanged.
    """
    normalized = normalize_spoken(text)
    configured_prefix = command_prefix()
    prefixes = (
        configured_prefix,
        *(
            alias
            for alias in MISHEARD_PREFIXES
            if configured_prefix == DEFAULT_COMMAND_PREFIX
        ),
    )
    for prefix in prefixes:
        marker = f"{prefix} "
        if not normalized.startswith(marker):
            continue
        remainder = normalized[len(marker) :]
        name = COMMAND_PHRASES.get(remainder)
        if name is None:
            corrected = MISHEARD_PHRASES.get(remainder)
            if corrected is not None:
                name = COMMAND_PHRASES.get(corrected)
        if name is not None:
            return VoiceCommand(name)
    return VoiceFinal(text)


#: (provider, model) pairs already warmed *in this process*. Only drives which
#: preparing message is shown -- the load itself is repeated every press,
#: because `TranscriptionService._model_cache` is per instance and the Console
#: builds a fresh service each time.
_WARMED_MODELS: set[tuple[str, str]] = set()
_WARMED_MODELS_LOCK = threading.Lock()

# ADR-284: the screen's maintenance set cannot survive screen replacement.
# ponytail: serialize Console preparation process-wide; per-model admission
# requires evidence that the native resources are independent.
_MODEL_PREPARATION_ADMISSION = threading.Lock()


@dataclass
class _ModelPreparation:
    service: Any
    transcriber: Any
    native_done: threading.Event = field(default_factory=threading.Event)
    handoff: threading.Event = field(default_factory=threading.Event)
    capture_done: threading.Event = field(default_factory=threading.Event)
    capture_committed: threading.Event = field(default_factory=threading.Event)
    done: threading.Event = field(default_factory=threading.Event)
    start_capture: Callable[[], bool] | None = None
    started: bool = False
    thread: threading.Thread | None = None
    error: BaseException | None = None
    release_when_done: bool = False
    accepted: bool = False
    released: bool = False
    cleanup_failed: bool = False


_ACTIVE_MODEL_PREPARATION: _ModelPreparation | None = None


class SpeechModelPreparing(RuntimeError):
    """A previous Console attempt still owns physical preparation."""


class SpeechModelCleanupFailed(RuntimeError):
    """Failed native disposal still owns admission until process exit."""


def _warmup_key(effective: EffectiveConfig) -> tuple[str, str]:
    return (effective.provider, effective.model or "")


def _is_first_warmup(effective: EffectiveConfig) -> bool:
    """Return True when this provider/model has not been warmed in this run."""
    with _WARMED_MODELS_LOCK:
        return _warmup_key(effective) not in _WARMED_MODELS


def _mark_warmed(effective: EffectiveConfig) -> None:
    """Record that this provider/model has now been loaded at least once."""
    with _WARMED_MODELS_LOCK:
        _WARMED_MODELS.add(_warmup_key(effective))


def reset_model_warmup_state() -> None:
    """Forget which models have been warmed. For tests only."""
    with _WARMED_MODELS_LOCK:
        _WARMED_MODELS.clear()


def warmup_target(service: Any) -> Any | None:
    """Return the transcription service a dictation service will really use.

    Warming a throwaway `TranscriptionService()` would only prime the on-disk
    HuggingFace cache; the ~1 s per-instance load would still land on the first
    audio chunk. This reaches the dictation service's *own* lazily built
    transcriber, which is the identical object `_process_audio_buffer()` uses,
    so the warmed `_model_cache` entry is the one the capture hits.

    Args:
        service: The dictation service that is about to start capturing.

    Returns:
        The transcription service to warm, or None when this service does not
        expose one (test fakes).
    """
    # Checked on the *class* so a fake without the property is skipped without
    # invoking anything, and so a genuine AttributeError raised inside the real
    # property is never silently swallowed by a `getattr` default.
    if not hasattr(type(service), "transcription_service"):
        return None
    return service.transcription_service


def warm_before_capture_enabled() -> bool:
    """Return whether the model should be pre-loaded before capture opens.

    `dictation.warm_model_before_capture`, default True. The escape hatch
    exists because warming runs on *every* press (the Console builds a fresh
    service each time), and a failed warm-up ends the attempt (TASK-33621.21),
    so a provider that chokes on digital silence would otherwise fail every
    press.

    Returns:
        True when the warm-up should run.
    """
    raw = get_cli_setting("dictation.warm_model_before_capture", True)
    if isinstance(raw, str):
        return raw.strip().lower() not in {"false", "no", "0", "off"}
    return bool(raw)


def model_prepare_stall_seconds() -> float:
    """Allowed inactivity of an explicitly observed download artifact.

    `dictation.model_prepare_stall_seconds`, default
    `DEFAULT_MODEL_PREPARE_STALL_SECONDS`. Same validation as
    `handsfree_send_delay_seconds`: a non-numeric, non-positive or non-finite
    value is logged and replaced by the default, because a zero bound would
    fail every observed download. Opaque native loading has no automatic bound.

    Returns:
        The bound in seconds, always positive and finite.
    """
    raw = get_cli_setting(
        "dictation",
        "model_prepare_stall_seconds",
        DEFAULT_MODEL_PREPARE_STALL_SECONDS,
    )
    try:
        value = float(raw)
    except (TypeError, ValueError):
        value = 0.0
    if not math.isfinite(value) or value <= 0:
        logger.warning(
            "dictation.model_prepare_stall_seconds invalid ({!r}); using {}",
            raw,
            DEFAULT_MODEL_PREPARE_STALL_SECONDS,
        )
        return DEFAULT_MODEL_PREPARE_STALL_SECONDS
    return value


def download_progress_probe() -> Any:
    """Return no observer until a provider supplies an owned HTTP artifact.

    Legacy loaders expose start/loaded stages, not exact attempt-owned paths.
    Neither the selected repo nor cache-wide growth proves ownership. Xet,
    Lightning/NeMo caches and native loading remain unobservable (ADR-284).
    Tests with a known exact artifact replace this existing seam.
    """
    return None


def _format_download_size(num_bytes: int) -> str:
    from ..Utils.model_download_guard import format_download_size

    return format_download_size(num_bytes)


class SpeechModelStalled(TimeoutError):
    """The model load made no visible progress for the stall bound."""

    def __init__(self, seconds: float) -> None:
        super().__init__(f"speech model load made no progress for {seconds:g} s")
        self.seconds = seconds


#: Default seconds a finalized segment sits in `countdown` before the
#: hands-free loop auto-sends it (`HandsFreeController`'s own default is
#: identical -- this is the config-resolved value the screen passes in as
#: `send_delay_seconds`). See `Docs/superpowers/specs/2026-08-02-hands-free-
#: loop-design.md`'s honest pause-to-send arithmetic.
DEFAULT_HANDSFREE_SEND_DELAY_SECONDS = 1.5


def handsfree_send_delay_seconds() -> float:
    """Countdown duration from `dictation.handsfree_send_delay_seconds`.

    Sibling validation shape to `Chat/attachment_core.py`'s numeric config
    readers (e.g. `max_image_bytes`): a non-numeric, non-positive, or
    non-finite configured value is invalid, logged, and falls back to the
    default rather than arming a zero/negative/broken countdown. The
    finite guard matters because `value <= 0` is False for NaN (it
    compares False to everything) and infinity is positive yet would arm
    a countdown that never expires (PR #2638 Qodo #5).

    Returns:
        The countdown duration in seconds, always positive and finite.
    """
    raw = get_cli_setting(
        "dictation",
        "handsfree_send_delay_seconds",
        DEFAULT_HANDSFREE_SEND_DELAY_SECONDS,
    )
    try:
        value = float(raw)
    except (TypeError, ValueError):
        value = 0.0
    if not math.isfinite(value) or value <= 0:
        logger.warning(
            "dictation.handsfree_send_delay_seconds invalid ({!r}); using {}",
            raw,
            DEFAULT_HANDSFREE_SEND_DELAY_SECONDS,
        )
        return DEFAULT_HANDSFREE_SEND_DELAY_SECONDS
    return value


def _realtime_read(section, key=None, default=None, *, config=None):
    """Read one voice-config value, from a preloaded mapping when supplied.

    task-32804.8: the Speech & TTS settings panel builds its draft from ~9 of
    these readers on first open; passing the config it loaded ONCE lets each
    read a dict key instead of re-entering the storage-admission scope (~7 ms a
    call). `config=None` (every non-panel caller) reads live via
    `get_cli_setting`, byte-identical to before. Mirrors get_cli_setting's flat
    and one-level-dotted resolution against the mapping.
    """
    if config is None:
        return get_cli_setting(section, key, default)
    if key is None and "." in section:
        section, key = section.split(".", 1)
    node = config.get(section)
    if isinstance(node, dict) and key in node:
        return node[key]
    return default


def acoustic_barge_in_enabled(config: dict | None = None) -> bool:
    """Return whether acoustic (voice) barge-in is enabled for hands-free.

    `dictation.acoustic_barge_in`, default False -- opt-in, "headphones
    recommended" (see the design doc): without echo cancellation, a spoken
    barge-in on speakers would have the recognizer transcribe the reply's
    own voice. Sibling validation shape to `warm_before_capture_enabled`.

    Returns:
        True when acoustic barge-in should be enabled.
    """
    raw = _realtime_read("dictation.acoustic_barge_in", default=False, config=config)
    if isinstance(raw, str):
        return raw.strip().lower() not in {"false", "no", "0", "off"}
    return bool(raw)


#: Provider default for `realtime_provider()`. OpenAI's Realtime API is the
#: only transport this V4 work implements first (see the design doc); other
#: providers are additive later, not a reason to leave this unset.
DEFAULT_REALTIME_PROVIDER = "openai"

#: Model default for `realtime_model()`, OpenAI's current realtime model id.
DEFAULT_REALTIME_MODEL = "gpt-realtime"

#: Default idle-session timeout in *minutes* for `realtime_idle_timeout_
#: seconds()` -- the raw config unit is minutes (human-facing), the reader's
#: return value is seconds (what the session timer actually consumes).
DEFAULT_REALTIME_IDLE_TIMEOUT_MINUTES = 5

#: Valid values for `dictation.handsfree_engine`; anything else falls back
#: to `"auto"`.
_HANDSFREE_ENGINE_VALUES = {"auto", "pipeline", "realtime"}

#: Valid values for `realtime.turn_detection` -- the provider's two
#: turn-detection modes, both live-confirmed accepted by the GA endpoint
#: (`Tests/LLM_Calls/openai_realtime_turn_detection_probe.py`).
_REALTIME_TURN_DETECTION_VALUES = {"semantic_vad", "server_vad"}

#: Default turn-detection mode. `semantic_vad`, NOT the provider's own
#: default of `server_vad`, and that difference is deliberate: the live
#: probe showed the server's server_vad defaults commit a turn after
#: 200 ms of silence at a fixed 0.5 energy threshold. In a normal room --
#: keyboard clatter (barge-in here IS a keypress, next to a hot mic),
#: a cough, a mid-sentence breath -- that chops one spoken question into
#: several "turns" and hands each fragment to the transcription model,
#: which then hallucinates words out of the noise (gate round 5: "picking
#: up random words instead of what I'm asking", with the capture path
#: independently exonerated). `semantic_vad` decides turn ends from the
#: content of the speech rather than from an energy gate, which is what
#: the provider positions it for.
DEFAULT_REALTIME_TURN_DETECTION = "semantic_vad"


def realtime_enabled(config: dict | None = None) -> bool:
    """Return whether the realtime voice engine is enabled at all.

    `realtime.enabled`, default False -- opt-in: the realtime engine talks
    to a provider's realtime API over a live connection (billed differently
    than the pipeline STT/TTS engines, and provider-specific), so it must be
    turned on explicitly before `resolve_handsfree_engine()` can ever select
    it via `"auto"`. Sibling validation shape to `acoustic_barge_in_enabled`.

    Returns:
        True when the realtime engine is enabled.
    """
    raw = _realtime_read("realtime", "enabled", False, config=config)
    if isinstance(raw, str):
        return raw.strip().lower() not in {"false", "no", "0", "off"}
    return bool(raw)


def realtime_provider(config: dict | None = None) -> str:
    """Return the configured realtime voice provider id.

    `realtime.provider`, default `"openai"`.

    Returns:
        The provider id.
    """
    return _realtime_read("realtime", "provider", DEFAULT_REALTIME_PROVIDER, config=config)


def realtime_model(config: dict | None = None) -> str:
    """Return the configured realtime voice model id.

    `realtime.model`, default `"gpt-realtime"`.

    Returns:
        The model id.
    """
    return _realtime_read("realtime", "model", DEFAULT_REALTIME_MODEL, config=config)


def realtime_voice(config: dict | None = None) -> str | None:
    """Return the configured realtime output voice name.

    `realtime.voice`, default None -- leaving this unset means the
    provider's server-side default voice is used rather than this app
    pinning one.

    Returns:
        The configured voice name, or None to use the provider default.
    """
    return _realtime_read("realtime", "voice", None, config=config)


def realtime_idle_timeout_seconds() -> float:
    """Idle-session timeout, in seconds, from `realtime.idle_timeout_minutes`.

    The configured unit is minutes (human-facing config), default 5 minutes
    -- returned here as 300.0 seconds, the unit the session's idle timer
    actually consumes. Sibling validation shape to `handsfree_send_delay_
    seconds`: a non-numeric or non-positive configured value is invalid,
    logged, and falls back to the default rather than arming a zero/
    negative/broken timeout.

    Returns:
        The idle timeout in seconds, always positive.
    """
    raw = get_cli_setting(
        "realtime", "idle_timeout_minutes", DEFAULT_REALTIME_IDLE_TIMEOUT_MINUTES
    )
    try:
        minutes = float(raw)
    except (TypeError, ValueError):
        minutes = 0.0
    if minutes <= 0:
        logger.warning(
            "realtime.idle_timeout_minutes invalid ({!r}); using {} minutes",
            raw,
            DEFAULT_REALTIME_IDLE_TIMEOUT_MINUTES,
        )
        return float(DEFAULT_REALTIME_IDLE_TIMEOUT_MINUTES) * 60.0
    return minutes * 60.0


def realtime_turn_detection(config: dict | None = None) -> str:
    """Return the configured realtime turn-detection mode.

    `realtime.turn_detection`, one of `"semantic_vad"` or `"server_vad"`;
    default `DEFAULT_REALTIME_TURN_DETECTION` (see its comment for why the
    default diverges from the provider's own). Any other value is invalid,
    logged, and falls back to the default rather than being sent to the
    provider, which would reject the whole `session.update` and take the
    conversation with it.

    Returns:
        `"semantic_vad"` or `"server_vad"`.
    """
    raw = _realtime_read("realtime", "turn_detection", DEFAULT_REALTIME_TURN_DETECTION, config=config)
    value = raw.strip().lower() if isinstance(raw, str) else raw
    if value not in _REALTIME_TURN_DETECTION_VALUES:
        logger.warning(
            "realtime.turn_detection invalid ({!r}); using '{}'",
            raw,
            DEFAULT_REALTIME_TURN_DETECTION,
        )
        return DEFAULT_REALTIME_TURN_DETECTION
    return value


def realtime_vad_threshold(config: dict | None = None) -> float | None:
    """Return the server-VAD energy threshold, or None to leave it unset.

    `realtime.vad_threshold`, a 0-1 float. Applies to `server_vad` ONLY --
    the live probe rejects it under `semantic_vad` with
    `unknown_parameter`, so the session must not send it in that mode.

    Unset (the default) means the key is omitted entirely and the provider
    picks: this app does not restate someone else's default, which would
    silently freeze it at whatever it happened to be the day this was
    written.

    Returns:
        The configured threshold, or None when unset or invalid.
    """
    raw = _realtime_read("realtime", "vad_threshold", None, config=config)
    if raw is None:
        return None
    if isinstance(raw, bool):
        # `bool` is a subclass of `int`, so `float(True)` is 1.0 and would
        # sail through the range check below -- pinning the gate at "only
        # the loudest possible audio counts as speech", which reads as a
        # microphone that stopped working. Same guard its sibling
        # `realtime_vad_silence_ms` already had.
        value = None
    else:
        try:
            value = float(raw)
        except (TypeError, ValueError):
            value = None
    if value is None or not 0.0 <= value <= 1.0:
        logger.warning(
            "realtime.vad_threshold must be a number between 0 and 1 "
            "(got {!r}); leaving it to the provider",
            raw,
        )
        return None
    return value


def realtime_vad_silence_ms(config: dict | None = None) -> int | None:
    """Return the server-VAD end-of-turn silence window in milliseconds.

    `realtime.vad_silence_ms`, a positive int. Applies to `server_vad`
    ONLY (same provider restriction as `realtime_vad_threshold`). Unset
    means the provider decides -- currently 200 ms, which is short enough
    that an ordinary mid-sentence pause ends the turn; raising it is the
    server_vad-side answer to the fragmenting this reader exists for.

    Returns:
        The configured window in milliseconds, or None when unset or
        invalid.
    """
    raw = _realtime_read("realtime", "vad_silence_ms", None, config=config)
    if raw is None:
        return None
    if isinstance(raw, bool):
        value = None
    else:
        try:
            value = int(raw)
        except (TypeError, ValueError):
            value = None
    if value is None or value <= 0:
        logger.warning(
            "realtime.vad_silence_ms must be a positive number of "
            "milliseconds (got {!r}); leaving it to the provider",
            raw,
        )
        return None
    return value


def handsfree_engine(config: dict | None = None) -> str:
    """Return the configured hands-free engine selection.

    `dictation.handsfree_engine`, one of `"auto"`, `"pipeline"`, or
    `"realtime"`; default `"auto"`. Any other value is invalid, logged, and
    falls back to `"auto"` rather than propagating an unrecognized engine
    name into `resolve_handsfree_engine()`.

    Returns:
        One of `"auto"`, `"pipeline"`, `"realtime"`.
    """
    raw = _realtime_read("dictation", "handsfree_engine", "auto", config=config)
    value = raw.strip().lower() if isinstance(raw, str) else raw
    if value not in _HANDSFREE_ENGINE_VALUES:
        logger.warning("dictation.handsfree_engine invalid ({!r}); using 'auto'", raw)
        return "auto"
    return value


def resolve_handsfree_engine() -> str:
    """Resolve which engine the hands-free loop should actually use.

    Pure combination of `handsfree_engine()` and `realtime_enabled()`:
    `"pipeline"` unless the engine is explicitly forced to `"realtime"`, or
    the engine is `"auto"` and the realtime engine is enabled.

    This function does NOT gate on whether realtime is actually usable
    (e.g. an API key configured, the `realtime` extra installed) -- forcing
    `"realtime"` while `realtime_enabled()` is False still returns
    `"realtime"` here. That is deliberate: this reader stays a pure,
    testable combination, and it is the caller's job to be honest with the
    user about *why* a forced-but-disabled selection can't proceed (toast +
    refuse), rather than this function silently downgrading the user's
    explicit choice to `"pipeline"`.

    Returns:
        `"pipeline"` or `"realtime"`.
    """
    engine = handsfree_engine()
    if engine == "realtime":
        return "realtime"
    if engine == "auto" and realtime_enabled():
        return "realtime"
    return "pipeline"


def warm_transcription_model(transcriber: Any, effective: EffectiveConfig) -> None:
    """Load the speech model by transcribing silence through it.

    There is no preload/warm entry point on `TranscriptionService`; performing
    a transcription is the only way to populate its model cache. The arguments
    mirror `LazyLiveDictationService._process_audio_buffer()` exactly so the
    cache entry this creates is the one the capture will hit.

    Args:
        transcriber: The transcription service to warm.
        effective: The provider/model/language the capture will run with.

    Raises:
        Exception: Whatever the provider raises; the caller reports it as a
            model/provider failure.
    """
    transcriber.transcribe_buffer(
        audio_data=WARMUP_PCM,
        sample_rate=WARMUP_SAMPLE_RATE,
        channels=WARMUP_CHANNELS,
        sample_width=WARMUP_SAMPLE_WIDTH,
        provider=effective.provider,
        model=effective.model,
        language=effective.language,
    )


def capture_outcome_from(result: Any) -> CaptureOutcome:
    """Read a `DictationResult` without depending on its exact type.

    Args:
        result: Whatever `stop_dictation()` returned (services under test
            return None).

    Returns:
        The outcome, with unknown fields left as their "not reported" defaults.
    """
    if result is None:
        return CaptureOutcome()
    captured = getattr(result, "captured_bytes", None)
    complete = getattr(result, "transcription_complete", True)
    return CaptureOutcome(
        captured_bytes=int(captured) if isinstance(captured, int) else None,
        transcription_complete=bool(complete),
    )


def _caused_by_busy_managed_model(error: BaseException | None) -> bool:
    """Whether ``error`` came from an installed pin that could not be leased.

    Checked by name along the cause chain so this module never imports the
    STT package just to classify a failure.
    """
    seen: set[int] = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        if type(error).__name__ == "ManagedSpeechModelBusy":
            return True
        error = error.__cause__ or error.__context__
    return False


def default_service_factory(**kwargs: Any) -> Any:
    """Build a LazyLiveDictationService, importing it as late as possible.

    The import lives in the function body on purpose: `tldw_chatbook.Audio`
    (the package) chains to `transcription_service`, which imports
    faster-whisper and NeMo at module scope. Importing the submodule directly,
    at call time, keeps that cost off app start entirely.

    Args:
        **kwargs: Forwarded verbatim to `LazyLiveDictationService.__init__`
            (e.g. `transcription_provider`, `transcription_model`, `language`,
            `enable_commands`).

    Returns:
        The constructed `LazyLiveDictationService`.
    """
    from ..Audio.dictation_service_lazy import LazyLiveDictationService

    return LazyLiveDictationService(**kwargs)


class ConsoleVoiceInputController:
    """Own the dictation lifecycle without touching the UI.

    Threading policy lives in the caller: `spawn` runs a thunk off the UI
    thread (a Textual worker in the app, a direct call in tests), because both
    `start_dictation()` and `stop_dictation()` (a thread join) block.
    """

    #: How often the abandon-aware warm-up wait re-checks. Small enough that
    #: quitting mid-download feels immediate, large enough not to spin.
    WARMUP_POLL_SECONDS = 0.05
    #: How often that wait samples an attributed HTTP artifact, if supported,
    #: and checks its inactivity bound. Opaque loading has no such deadline.
    WARMUP_PROGRESS_POLL_SECONDS = 1.0
    #: Quiet time before the chip shows `WARMUP_STILL_PREPARING_MESSAGE`.
    #: Checked at the progress cadence above. A class attribute so tests can
    #: shorten it.
    WARMUP_STILL_PREPARING_SECONDS = STILL_PREPARING_NOTICE_SECONDS

    def __init__(
        self,
        *,
        emit: Callable[..., None],
        spawn: Callable[[Callable[[], None]], None],
        service_factory: Callable[..., Any] = default_service_factory,
    ) -> None:
        """Build the controller.

        Args:
            emit: Called for every controller event. Most calls pass just the
                event; the three recognizer-driven closures `_run_begin()`
                wires (`on_partial_transcript`, `on_final_transcript`, and,
                via `_report_service_error`, `on_error`) also pass this
                attempt's capture-generation token as a second, optional
                argument -- see `start()`'s `capture_generation` parameter.
            spawn: Runs a thunk off the UI thread.
            service_factory: Builds the dictation service.
        """
        self._emit = emit
        self._spawn = spawn
        self._service_factory = service_factory
        self._service: Any | None = None
        self._model_preparation: _ModelPreparation | None = None
        # Transcriber cleanups still waiting for a released service's
        # processors to exit (TASK-33621.110.1).
        self._retiring: set[threading.Thread] = set()
        # A transcriber whose cleanup failed may still hold its model lease:
        # keep Backup's barrier closed until the process exits, as the
        # preparation disposal does (`cleanup_failed`).
        self._retire_failed = False
        self._state = STATE_IDLE
        self._state_lock = threading.Lock()
        self._override_announced = False
        # Same shape as `_override_announced`, for `VoiceDictationModelDefaulted`
        # (review finding L1) -- see that event's docstring for the two-tier
        # scheme.
        self._model_default_announced = False
        # Same shape as `_override_announced`: latches `VoiceVadUnavailable`
        # to once per controller instance. `_handle_console_dictation_event`
        # (chat_screen.py) latches it a second time on `self.app_instance`,
        # the same two-tier scheme `VoiceProviderOverridden` uses, since a
        # fresh controller is built on every new dictation session.
        self._vad_unavailable_announced = False
        self.save_audio_requested = False
        # One-way latch: once `abandon()` has run, an in-flight `_begin()`
        # (still building/starting a service on another thread, a cold model
        # load can take tens of seconds) must release what it built instead
        # of transitioning to `listening`. Never reset -- `abandon()` is a
        # teardown path (unmount, app quit); the controller is not expected
        # to `start()` again afterward.
        self._abandoned = False
        # Per-attempt (not per-instance) latch: set when the service reports a
        # real cause through `on_error`, cleared at the top of every
        # `_run_begin()` so a failed attempt can never silence a later one.
        self._error_reported = False
        # What the service said about the last finished capture. Reset per
        # attempt in `start()`; read by the caller to tell a silent microphone
        # apart from a transcription that never finished.
        self._last_capture_outcome = CaptureOutcome()
        # The caller's opaque capture-generation token for the attempt
        # `start()` is about to begin, set alongside the other per-attempt
        # state under `_state_lock`. `_run_begin()` reads it once into a
        # local before wiring `on_partial_transcript`/`on_final_transcript`/
        # `on_error`, so those closures bind *this* attempt's token even if a
        # later `start()` overwrites this attribute before an orphaned
        # processing thread from THIS attempt finally calls one of them (see
        # `start()`'s `capture_generation` parameter).
        self._pending_capture_generation: int | None = None
        self._retry_action: Callable[[], tuple[str, ...]] | None = None

    @property
    def state(self) -> str:
        """The controller's current state.

        Returns:
            One of the `STATE_*` constants (`STATE_UNAVAILABLE`, `STATE_IDLE`,
            `STATE_PREPARING`, `STATE_LISTENING`, `STATE_FINISHING`,
            `STATE_ERROR`).
        """
        return self._state

    @property
    def last_capture_outcome(self) -> CaptureOutcome:
        """What the service reported about the most recently stopped capture."""
        return self._last_capture_outcome

    @property
    def retry_available(self) -> bool:
        """Return whether this controller owns one explicit bounded retry."""

        with self._state_lock:
            return self._retry_action is not None

    def clear_retry(self) -> None:
        """Discard any retained retry PCM owned by this controller."""

        with self._state_lock:
            self._retry_action = None

    def retry_with_faster_whisper(self) -> str:
        """Consume the one retained faster-whisper retry and return its text."""

        return " ".join(self.retry_segments_with_faster_whisper())

    def retry_segments_with_faster_whisper(self) -> tuple[str, ...]:
        """Consume the retry while preserving its logical segment texts."""

        with self._state_lock:
            action, self._retry_action = self._retry_action, None
        if action is None:
            raise RuntimeError("No dictation retry is available.")
        return action()

    @property
    def is_active(self) -> bool:
        """True while a microphone is or is about to be live."""
        return self._state in (STATE_PREPARING, STATE_LISTENING, STATE_FINISHING)

    def _set_state(self, state: str) -> None:
        self._state = state
        self._emit(VoiceStateChanged(state))

    def _emit_capture_event(self, event: Any, generation: int | None = None) -> None:
        """Forward a recognizer-driven event, adding the generation only when known.

        `emit` (the caller-supplied callback, e.g.
        `ConsoleStreamingDictationSession._handle_event`) is called with just
        the event whenever `generation` is `None` -- preserving the original
        single-argument contract every non-Console caller and every existing
        test double still relies on -- and with `(event, generation)` only
        when a real token is in play (a capture wired through
        `ConsoleStreamingDictationSession`, whose `start()` always supplies
        one). This is what lets `on_partial_transcript`/`on_final_transcript`
        (in `_run_begin()`) and `_fail()`'s `VoiceFailed` emit unconditionally
        pass whatever `capture_generation` they were bound with, including
        `None`, without changing `emit`'s call arity for every caller that
        never opted into generation tracking.

        Args:
            event: The event to forward.
            generation: This attempt's capture-generation token, or `None`.
        """
        if generation is None:
            self._emit(event)
        else:
            self._emit(event, generation)

    def _fail(
        self,
        reason: str,
        remedy: str = "",
        *,
        generation: int | None = None,
        retry_available: bool = False,
    ) -> None:
        # Mutate first so a throwing `emit` cannot leave the machine wedged,
        # but keep VoiceFailed ahead of VoiceStateChanged(idle): the UI clears
        # its pending-send on the failure and fires it on the idle transition,
        # so reversing these would send the message on a failed dictation.
        #
        # `generation` is only ever non-`None` when this came from
        # `_report_service_error()`'s delayed, capture-bound path (see its
        # docstring): every other caller is synchronous within the current
        # attempt's own call chain and passes nothing, which
        # `ConsoleStreamingDictationSession._handle_event` treats as "always
        # current" -- there is no orphaned thread to be stale relative to.
        # The paired `VoiceStateChanged(idle)` never carries one: Task 3's
        # screen-side session-identity/state guards already cover a stale
        # idle transition, and `_handle_event` does not gate that event type.
        self._state = STATE_IDLE
        self._emit_capture_event(
            VoiceFailed(
                reason=reason,
                remedy=remedy,
                retry_available=retry_available,
            ),
            generation,
        )
        self._emit(VoiceStateChanged(STATE_IDLE))

    def start(self, *, capture_generation: int | None = None) -> None:
        """Begin capture. Rejected unless currently idle and never abandoned.

        Args:
            capture_generation: The caller's opaque token for this attempt.
                Stored so `_run_begin()` can read it once, before wiring
                `on_partial_transcript`/`on_final_transcript`/`on_error`, and
                bind it into those specific closures -- the ones a real
                orphaned processing thread can still call after a *later*
                capture has already reassigned `self._pending_capture_generation`.
                Reading `self._pending_capture_generation` dynamically inside
                those closures instead would report whichever capture is
                current at call time, not the one that produced the event,
                defeating the whole point. `None` (the default, and every
                caller except `ConsoleStreamingDictationSession`) means the
                caller does not distinguish captures, in which case nothing
                downstream is gated.
        """
        with self._state_lock:
            if self._abandoned or self._state != STATE_IDLE:
                logger.debug(
                    "Console dictation start ignored (abandoned={}, state={})",
                    self._abandoned,
                    self._state,
                )
                return
            self._last_capture_outcome = CaptureOutcome()
            self._state = STATE_PREPARING
            self._pending_capture_generation = capture_generation
            self._retry_action = None
        self._emit(VoiceStateChanged(STATE_PREPARING))

        # Each `try` below covers only the call that can crash unexpectedly,
        # never the `_fail()` that handles its result: `_fail()`'s own emit
        # can itself raise (that's the whole point of Finding 2), and if that
        # raise were caught by one of these `except` blocks it would trigger
        # a second, mislabeled `_fail()` describing the plumbing exception
        # instead of the real cause.
        try:
            availability = probe()
        except Exception as exc:  # noqa: BLE001 - a probe crash must not wedge preparing
            logger.opt(exception=True).warning(
                "Console dictation availability probe crashed"
            )
            self._fail(str(exc))
            return

        if not availability.ok:
            self._fail(availability.reason, availability.remedy)
            return

        try:
            effective = resolve()
        except Exception as exc:  # noqa: BLE001 - a resolve crash must not wedge preparing
            logger.opt(exception=True).warning(
                "Console dictation provider resolution crashed"
            )
            self._fail(str(exc))
            return

        if effective is None:
            self._fail(PROVIDER_REASON, PROVIDER_REMEDY)
            return

        try:
            if effective.was_overridden and not self._override_announced:
                self._override_announced = True
                self._emit(
                    VoiceProviderOverridden(
                        configured=effective.configured_provider,
                        effective=effective.provider,
                    )
                )

            if (
                effective.fast_default_displaced_configured_model
                and not self._model_default_announced
            ):
                self._model_default_announced = True
                self._emit(
                    VoiceDictationModelDefaulted(
                        configured=effective.configured_model or "",
                        effective=effective.model or "",
                    )
                )

            self._spawn(lambda: self._begin(effective))
        except Exception as exc:  # noqa: BLE001 - override-announce/spawn must not wedge preparing
            logger.opt(exception=True).warning("Console dictation could not be spawned")
            self._fail(str(exc))
            return

    def _begin(self, effective: EffectiveConfig) -> None:
        """Blocking half of start(); always runs via `spawn`.

        A thread boundary: when `spawn` is inline -- the default in nearly
        every test, and any future ad-hoc caller -- this method runs
        synchronously inside `start()`'s own try/except around the `spawn()`
        call. That guard exists to catch a real `spawn()` failing to
        *schedule* work and must stay in place, so nothing raised in here may
        propagate back through `spawn()` into it: `_run_begin()`'s own
        `_fail()` calls have a raising emit as their whole reason for
        existing (Finding 2), and letting that reach `start()`'s guard would
        fire a second, mislabeled `VoiceFailed` describing this method's
        plumbing instead of the real cause -- the exact cascade N1 fixed in
        `start()`, recurring one call frame deeper.
        """
        try:
            self._run_begin(effective)
        except Exception:  # noqa: BLE001 - nothing may escape _begin(); see docstring
            logger.opt(exception=True).warning(
                "Console dictation _begin() raised unexpectedly"
            )

    def _run_begin(self, effective: EffectiveConfig) -> None:
        """The actual work of `_begin()`, shielded from its caller by `_begin()`."""
        # Cleared per attempt, before anything can set it: `on_error` fires
        # synchronously from inside `start_dictation()` (see
        # `_report_service_error`), and a latch left over from an earlier
        # failed attempt would silence this attempt's fallback report.
        self._error_reported = False
        # Read once, into a local, before `on_partial_transcript`/
        # `on_final_transcript`/`on_error` are wired below: those three
        # closures bind `capture_generation` as an early-evaluated default
        # argument, so a later `start()` overwriting
        # `self._pending_capture_generation` cannot change what an already
        # orphaned processing thread from THIS attempt reports when it
        # finally calls one of them.
        capture_generation = self._pending_capture_generation
        # TASK-33621.21: before anything can download a model -- the warm-up
        # below, or the streaming load inside `start_dictation()` -- make
        # tqdm's process-wide lock buildable under Textual's fd-less stderr.
        # Unguarded, the first download died on `fds_to_keep` and left that
        # lock held, so the next load blocked forever.
        try:
            from ..Utils.model_download_guard import (
                allow_tqdm_without_stderr_descriptor,
            )

            allow_tqdm_without_stderr_descriptor()
        except Exception:  # noqa: BLE001 - the guard must never cost a capture
            logger.opt(exception=True).warning(
                "Console dictation could not prepare tqdm for in-app downloads"
            )
        try:
            service = self._service_factory(
                transcription_provider=effective.provider,
                transcription_model=effective.model,
                language=effective.language,
                enable_commands=False,  # V2 owns voice commands, not V1
            )
        except Exception as exc:  # noqa: BLE001 - surfaced to the user verbatim
            logger.opt(exception=True).warning(
                "Console dictation service could not be built"
            )
            self._fail(str(exc))
            return

        set_cancellation = getattr(service, "set_capture_cancellation", None)
        if callable(set_cancellation):
            set_cancellation(lambda: self._abandoned)

        if effective.provider == "parakeet-onnx":
            reserve = getattr(service, "reserve_deferred_dictation", None)
            if callable(reserve):
                try:
                    handle = reserve(
                        capture_generation
                        if isinstance(capture_generation, int)
                        and capture_generation >= 0
                        else 0
                    )
                except Exception as exc:  # noqa: BLE001 - reservation is required
                    logger.opt(exception=True).warning(
                        "Console dictation could not reserve shared local STT"
                    )
                    self._release(service)
                    self._fail(str(exc))
                    return
                if handle is not None and bool(
                    getattr(handle, "waiting_for_executor", False)
                ):
                    self._emit_quietly(
                        VoiceLocalSTTBusy(),
                        "local transcription busy notice",
                    )

        # Before the microphone opens, never after: a model load that happens
        # on the first audio chunk runs while the user is already speaking and
        # behind the stop-side join, which is exactly how a good capture came
        # back as "No audio was captured from the microphone."
        if not self._prepare_speech_model(service, effective):
            return

        try:
            started = self._start_service_capture(
                service,
                lambda: service.start_dictation(
                    on_partial_transcript=lambda text, _gen=capture_generation: (
                        self._emit_capture_event(VoicePartial(text), _gen)
                    ),
                    on_final_transcript=lambda text, _gen=capture_generation: (
                        self._emit_capture_event(classify_segment(text), _gen)
                    ),
                    on_segment_transcribing=lambda done, _gen=capture_generation: (
                        self._emit_capture_event(
                            VoiceSegmentTranscribing(done=done), _gen
                        )
                    ),
                    on_speech_resumed=lambda _gen=capture_generation: (
                        self._emit_capture_event(VoiceSpeechResumed(), _gen)
                    ),
                    on_segment_no_final=lambda _gen=capture_generation: (
                        self._emit_capture_event(VoiceSegmentNoFinal(), _gen)
                    ),
                    on_state_change=lambda _state: (
                        None
                    ),  # our state machine is authoritative
                    on_error=lambda error, _gen=capture_generation: (
                        self._report_service_error(error, generation=_gen)
                    ),
                    save_audio=self.save_audio_requested,
                ),
            )
        except Exception as exc:  # noqa: BLE001 - surfaced to the user verbatim
            self._release(service)
            if self._abandoned:
                return
            logger.opt(exception=True).warning("Console dictation failed to start")
            # `on_error` is invoked from *inside* `start_dictation()`, i.e.
            # from inside the `try` above, so this `exc` can be the real
            # cause's own `_fail()` emit raising rather than a start failure.
            # Reporting again would bury the real cause under plumbing --
            # the same latch `_fail_not_started()` consults, for the same
            # reason.
            if self._error_reported:
                logger.debug(
                    "Console dictation start crashed after the service reported the cause"
                )
                return
            self._fail(str(exc))
            return

        # Claim the freshly built service unless `abandon()` won the race
        # while the factory/`start_dictation()` call (a cold model load can
        # take tens of seconds) was still in flight. That check happened
        # against no service to release, so it's on us to release this one.
        with self._state_lock:
            claimed = started and not self._abandoned
            if claimed:
                self._service = service
            work = self._model_preparation
            if work is not None and work.service is service:
                work.accepted = claimed
                work.release_when_done = not claimed
                work.capture_committed.set()

        if not claimed:
            self._release(service)
            if not self._abandoned and not started:
                self._fail_not_started()
            return

        if self._enter_listening():
            self._maybe_report_vad_unavailable(service)

    def _start_service_capture(self, service: Any, start: Callable[[], bool]) -> bool:
        """Keep native startup on the retained owner, waiting abandon-aware."""
        work = self._model_preparation
        if work is None or work.service is not service:
            return False if self._abandoned else start()
        with self._state_lock:
            if self._abandoned:
                work.release_when_done = True
                work.capture_committed.set()
            else:
                work.start_capture = start
            work.handoff.set()
        while not work.capture_done.wait(self.WARMUP_POLL_SECONDS):
            if self._abandoned:
                return False
        if self._abandoned:
            return False
        error = work.error
        if error is not None:
            self._release(service)
            raise error
        return work.started

    def _prepare_speech_model(self, service: Any, effective: EffectiveConfig) -> bool:
        """Load the speech model while still in `preparing`, before capture.

        The whole point of the `preparing` phase: on a fresh machine this is a
        1.4 GB download, and it used to happen lazily on the first audio chunk
        -- recording into a void, then losing the download to the stop-side
        thread join. Doing it here costs a warm press nothing extra (the load
        it performs is the one the first chunk would have performed anyway).

        Every failure here is fatal and never opens the microphone
        (TASK-33621.21): the transcriber cannot be built, the warm-up raised
        (a download or load error), or an attributed active download showed no
        progress for `model_prepare_stall_seconds()`. Each ends `preparing` with one
        plain message and a retry (press Dictate or Hands-free again); the
        raw error is logged, never shown.

        Opt out entirely with `dictation.warm_model_before_capture = false`.

        Args:
            service: The dictation service that is about to start capturing.
            effective: The provider/model/language the capture will run with.

        Returns:
            True when capture may proceed. False when this attempt is over --
            either the model could not be prepared (already reported through
            `_fail`) or `abandon()` landed while the model was loading.
        """
        if self._abandoned:
            self._release(service)
            return False
        # Even opt-out/deferred starts must respect an already-retained owner.
        # This snapshot does not serialize otherwise unowned opt-out startup.
        if not _MODEL_PREPARATION_ADMISSION.acquire(blocking=False):
            active = _ACTIVE_MODEL_PREPARATION
            error = (
                SpeechModelCleanupFailed()
                if active is not None and active.cleanup_failed
                else SpeechModelPreparing()
            )
            self._release(service)
            self._fail(*self._warmup_failure(effective, error))
            return False
        _MODEL_PREPARATION_ADMISSION.release()
        if bool(getattr(service, "uses_deferred_dictation", False)):
            return True
        if not warm_before_capture_enabled():
            logger.debug(
                "Console dictation model warm-up disabled by "
                "dictation.warm_model_before_capture"
            )
            return True
        try:
            transcriber = warmup_target(service)
        except Exception:  # noqa: BLE001 - reported as a model failure
            logger.opt(exception=True).warning(
                "Console dictation transcription service could not be built"
            )
            self._release(service)
            self._fail(*self._warmup_failure(effective))
            return False
        if transcriber is None:
            return True

        first_run = _is_first_warmup(effective)
        self._emit_quietly(
            VoiceModelPreparing(
                message=WARMUP_MESSAGE_FIRST_RUN if first_run else WARMUP_MESSAGE,
                detail=WARMUP_DETAIL_FIRST_RUN if first_run else "",
                first_run=first_run,
            ),
            "model-preparing notice",
        )

        error = self._run_warmup_off_the_executor(transcriber, effective, service)
        if self._abandoned:
            # A first-run warm-up runs for minutes; the screen can unmount
            # inside it. Never hand a live microphone to a torn-down machine.
            self._release(service)
            return False
        if error is not None:
            logger.opt(exception=error).warning(
                "Console dictation model warm-up failed ({}); not opening the "
                "microphone",
                type(error).__name__,
            )
            self._release(service)
            self._fail(*self._warmup_failure(effective, error))
            return False
        _mark_warmed(effective)
        return True

    def _run_warmup_off_the_executor(
        self, transcriber: Any, effective: EffectiveConfig, service: Any
    ) -> BaseException | None:
        """Perform the warm-up on a daemon thread, waiting abandon-aware.

        `_run_begin()` runs on the default asyncio executor (via the screen's
        `asyncio.to_thread`), and `asyncio.run()` **joins that executor at
        shutdown**. Doing a multi-minute model download directly on it means a
        user who gets bored and quits sits in front of a dead terminal until
        the download finishes -- `abandon()` cannot interrupt a blocking C
        call. Running it on a daemon thread and waiting here means `abandon()`
        releases this frame promptly, the executor thread returns, and the
        process can exit; the orphaned download dies with it.

        Only an attributed active download earns the inactivity bound. Current
        legacy adapters have no such observer and remain Loading until return
        or Cancel; after `WARMUP_STILL_PREPARING_SECONDS` of that quiet loading
        the chip shows `WARMUP_STILL_PREPARING_MESSAGE` instead, without ending
        the attempt (TASK-33621.21). The retained record and admission survive
        logical retirement; abandoned services are disposed after native
        return, without UI joining.

        Args:
            transcriber: The transcription service to warm.
            effective: The provider/model/language the capture will run with.

        Returns:
            None when the model loaded, the exception when it did not,
            `SpeechModelStalled` when it stopped making progress, or a
            `RuntimeError` placeholder when `abandon()` ended the wait early
            (the caller checks `_abandoned` first, so that value is unused).
        """
        global _ACTIVE_MODEL_PREPARATION
        stall_seconds = model_prepare_stall_seconds()
        progress = self._download_progress()
        downloaded = self._read_downloaded_bytes(progress) or 0
        if not _MODEL_PREPARATION_ADMISSION.acquire(blocking=False):
            active = _ACTIVE_MODEL_PREPARATION
            if active is not None and active.cleanup_failed:
                return SpeechModelCleanupFailed()
            return SpeechModelPreparing()
        work = _ModelPreparation(service=service, transcriber=transcriber)
        _ACTIVE_MODEL_PREPARATION = work
        self._model_preparation = work

        def _work() -> None:
            try:
                warm_transcription_model(transcriber, effective)
            except BaseException as exc:  # noqa: BLE001 - handed back to the caller
                work.error = exc
            finally:
                work.native_done.set()
                # Only this daemon disposes native resources, even when return
                # wins the race with Cancel/error processing on the executor.
                work.handoff.wait()
                try:
                    if not work.release_when_done and work.start_capture is not None:
                        work.started = work.start_capture()
                except BaseException as exc:
                    work.error = exc
                finally:
                    work.capture_done.set()
                work.capture_committed.wait()
                self._finish_model_preparation(work, captured=True)

        shown = ""
        last_progress_at = next_check = quiet_since = time.monotonic()
        work.thread = threading.Thread(
            target=_work, daemon=True, name="ConsoleDictationModelWarmup"
        )
        try:
            work.thread.start()
        except BaseException:
            work.native_done.set()
            _ACTIVE_MODEL_PREPARATION = None
            _MODEL_PREPARATION_ADMISSION.release()
            work.done.set()
            raise
        active_before = False
        while not work.native_done.wait(self.WARMUP_POLL_SECONDS):
            if self._abandoned:
                logger.debug(
                    "Console dictation abandoned while the speech model was loading; "
                    "leaving the load to finish on its daemon thread"
                )
                return RuntimeError("abandoned during model warm-up")
            now = time.monotonic()
            if now < next_check:
                continue
            next_check = now + self.WARMUP_PROGRESS_POLL_SECONDS
            current = self._read_downloaded_bytes(progress)
            active = current is not None and bool(getattr(progress, "active", False))
            if not active:
                last_progress_at = now
                if active_before:
                    # Visible progress just ended; quiet time starts now.
                    quiet_since = now
                active_before = False
                # TASK-33621.21 AC#1: a long quiet load gets a note, never a
                # failure; the attempt keeps waiting and Cancel is unchanged.
                message = (
                    WARMUP_STILL_PREPARING_MESSAGE
                    if now - quiet_since >= self.WARMUP_STILL_PREPARING_SECONDS
                    else WARMUP_MESSAGE
                )
                if shown != message:
                    shown = message
                    self._emit_quietly(
                        VoiceModelPreparing(message=shown), "model loading"
                    )
                continue
            if not active_before:
                last_progress_at = now
            active_before = True
            if current > downloaded:
                downloaded, last_progress_at = current, now
                message = WARMUP_DOWNLOAD_MESSAGE_TEMPLATE.format(
                    size=_format_download_size(current)
                )
                if message != shown:
                    shown = message
                    self._emit_quietly(
                        VoiceModelPreparing(message=message), "download progress"
                    )
            elif now - last_progress_at >= stall_seconds:
                logger.warning(
                    "Console dictation speech model load made no progress for "
                    "{:g} s ({} bytes downloaded); giving up on this attempt",
                    stall_seconds,
                    downloaded,
                )
                return SpeechModelStalled(now - last_progress_at)
        return work.error

    def _finish_model_preparation(
        self, work: _ModelPreparation, *, captured: bool = False
    ) -> None:
        """Release admission once, after handoff or abandoned-service disposal."""
        global _ACTIVE_MODEL_PREPARATION
        with self._state_lock:
            retire = captured and (work.release_when_done or not work.accepted)
            if retire:
                work.release_when_done = True
            elif not work.done.is_set():
                if _ACTIVE_MODEL_PREPARATION is not work:
                    return
                work.transcriber = None
                work.error = None
                _ACTIVE_MODEL_PREPARATION = None
                _MODEL_PREPARATION_ADMISSION.release()
                work.done.set()
        if retire:
            self._dispose_model_preparation(work)

    def _dispose_model_preparation(self, work: _ModelPreparation) -> None:
        """Dispose abandoned native state on its retained daemon, then admit."""
        self._release_service(work.service)
        # An admitted capture can have a processor using this model even after
        # nonjoining abandon returns. Keep its exact owner until that user exits.
        while not getattr(work.service, "maintenance_ready", True):
            time.sleep(self.WARMUP_POLL_SECONDS)
        cleanup = getattr(work.transcriber, "cleanup", None)
        if callable(cleanup):
            try:
                cleanup()
            except Exception:
                # Native cleanup may retain its own custody after failure.
                # Keep the record and admission until process exit.
                work.cleanup_failed = True
                logger.opt(exception=True).warning(
                    "Abandoned Console model preparation cleanup failed"
                )
                return
        work.released = True
        self._finish_model_preparation(work)

    @property
    def maintenance_ready(self) -> bool:
        """Whether this controller's preparation and transcriber cleanups retired."""
        work = self._model_preparation
        with self._state_lock:
            # A thread added but not yet started has no ident: keep it too.
            self._retiring = {
                thread
                for thread in self._retiring
                if thread.ident is None or thread.is_alive()
            }
            retiring = bool(self._retiring) or self._retire_failed
        return (work is None or work.done.is_set()) and not retiring

    @staticmethod
    def _download_progress() -> Any | None:
        """Build this attempt's download-progress probe; None if it cannot."""
        try:
            return download_progress_probe()
        except Exception:  # noqa: BLE001 - no probe means no progress, not a crash
            logger.opt(exception=True).debug(
                "Console dictation download progress is unavailable"
            )
            return None

    @staticmethod
    def _read_downloaded_bytes(progress: Any | None) -> int | None:
        """Read the probe, treating a failure as unobservable, never stalled."""
        if progress is None:
            return None
        try:
            return int(progress.downloaded_bytes())
        except Exception:  # noqa: BLE001 - a broken probe is no progress
            logger.opt(exception=True).debug(
                "Console dictation download progress could not be read"
            )
            return None

    def _emit_quietly(self, event: Any, description: str) -> None:
        """Emit an advisory event, swallowing a plumbing failure.

        Progress and degraded-mode notices are cosmetic: a raising `emit` must
        never cost the user their capture. Real failures still go through
        `_fail()`, whose raising-emit contract is deliberately different.

        Args:
            event: The event to emit.
            description: What it was, for the log line if emitting fails.
        """
        try:
            self._emit(event)
        except Exception:  # noqa: BLE001 - advisory copy must never abort a start
            logger.opt(exception=True).debug(
                "Console dictation {} could not be emitted", description
            )

    @staticmethod
    def _warmup_failure(
        effective: EffectiveConfig, error: BaseException | None = None
    ) -> tuple[str, str]:
        """Phrase a warm-up failure as a model problem, never a microphone one.

        The raw error is deliberately not included: it is logged by the
        caller, and what it says is often misleading (parakeet-mlx reports a
        failed fetch as a missing local `config.json`) and carries errno
        values and cache paths (TASK-33621.21).

        Returns:
            The `(reason, remedy)` pair for `_fail()`.
        """
        if isinstance(error, SpeechModelCleanupFailed):
            return WARMUP_CLEANUP_FAILURE
        if isinstance(error, SpeechModelPreparing):
            return WARMUP_PENDING_FAILURE
        if _caused_by_busy_managed_model(error):
            from ..STT.speech_model_artifacts import MANAGED_SPEECH_MODEL_BUSY

            return (MANAGED_SPEECH_MODEL_BUSY, "Nothing was recorded.")
        if isinstance(error, SpeechModelStalled):
            return (
                WARMUP_STALLED_REASON_TEMPLATE.format(
                    provider=effective.provider, seconds=f"{error.seconds:g}"
                ),
                WARMUP_STALLED_REMEDY,
            )
        return (
            WARMUP_REASON_TEMPLATE.format(provider=effective.provider),
            WARMUP_REMEDY,
        )

    def _report_service_error(
        self, error: Any, *, generation: int | None = None
    ) -> None:
        """Turn a service-reported error into a failure, recording that we did.

        `LazyLiveDictationService` reports through this callback
        *synchronously, from inside `start_dictation()`*, and then returns
        `False` rather than raising -- all three of its failure branches do
        (`dictation_service_lazy.py` lines 285-290, 323-329 and 332-335, each
        `self._notify_error(...)` followed by `return False`). Without the
        latch, that one failure produces two `VoiceFailed` events: the real
        cause from here, then `_fail_not_started()`'s generic one, which
        arrives *last* and buries the actionable diagnostic in the UI.

        This is also the path an orphaned processing thread uses to report a
        recognizer error long after its own capture's `stop_dictation()` join
        gave up. Fix round 1 (Finding, HIGH): tagging the eventual `VoiceFailed`
        emit with `generation` is not enough on its own -- `_claim_service()`/
        `_release()` below reach for `self._service`, i.e. whatever capture is
        CURRENTLY live, not the one that produced this report, and `_fail()`
        unconditionally flips the FSM to `idle`. Left unchecked, a stale call
        would rip the microphone out from under a live capture 2 and silently
        idle the controller, while the session's own generation gate in
        `ConsoleStreamingDictationSession._handle_event` only swallows the
        *notification* -- the screen would show "Rec ●" over a dead
        microphone with no toast at all, worse than doing nothing. So the
        check happens here, first, before the latch, before any claim/release,
        before `_fail()` ever runs: a stale call is a no-op start to finish.

        Args:
            error: The exception the service reported.
            generation: This attempt's capture-generation token, bound at
                `on_error`'s creation time in `_run_begin()`. `None` when the
                caller does not distinguish captures. Compared against
                `self._pending_capture_generation` -- the token the most
                recent `start()` recorded -- which is exactly what changed if
                a newer capture has begun since this callback was wired.
        """
        if generation is not None and generation != self._pending_capture_generation:
            logger.debug(
                "Console dictation ignoring a stale service error (generation "
                "{}, current generation {})",
                generation,
                self._pending_capture_generation,
            )
            return
        # Set before `_fail()`, which emits and can therefore raise: the
        # report has happened either way, and the service's own
        # `_notify_error()` only logs whatever escapes this callback.
        self._error_reported = True
        # Claim and release the service *before* reporting: a mid-session
        # error (state LISTENING, `self._service` already claimed by
        # `_run_begin()`) must not leave a live recorder behind an idle
        # machine, and must not be silently orphaned when a retry claims a
        # second service. During the startup path there is nothing to claim
        # yet (`_claim_service()` returns None), so this is a no-op there.
        # `_release()` never raises, so it cannot disturb the `_fail()`
        # raising-emit contract this callback depends on (see
        # `_run_begin`'s `except` and the `_error_reported` latch above).
        service = self._claim_service()
        if service is not None:
            self._release(service)
        self._fail(str(error), generation=generation)

    def _fail_not_started(self) -> None:
        """Report that `start_dictation()` returned `False`.

        Stays quiet in two cases. If `abandon()` landed in the narrow window
        between the claim above and this check, the controller is already
        idle and torn down, so a `VoiceFailed`/`VoiceStateChanged(idle)` pair
        here would be noise on top of teardown. And if the service already
        told us *why* it could not start (see `_report_service_error`), this
        generic message would land second and bury that real cause.
        """
        if self._abandoned:
            return
        if self._error_reported:
            logger.debug(
                "Console dictation start failed; real cause already reported by the service"
            )
            return
        self._fail("Could not start the microphone.")

    def _enter_listening(self) -> bool:
        """Atomically transition to `listening`, re-checking abandonment.

        Between claiming the service above (under `_state_lock`) and this
        call, `abandon()` may have run on another thread -- a real one in
        production, since `_begin()` runs on a worker thread while `abandon()`
        fires from the UI thread -- and already released the microphone and
        returned the machine to idle. Re-checking `_abandoned` here, under
        the same lock, closes that window instead of stomping the state back
        to `listening` with no service behind it.

        Returns:
            True once the transition to `listening` actually happened; False
            when `abandon()` won the race and the machine is idle instead.
            The caller uses this to skip work (e.g. the VAD-unavailable
            check) that only makes sense for a capture that is actually live.
        """
        with self._state_lock:
            if self._abandoned:
                return False
            self._state = STATE_LISTENING
        self._emit(VoiceStateChanged(STATE_LISTENING))
        return True

    def _maybe_report_vad_unavailable(self, service: Any) -> None:
        """Emit `VoiceVadUnavailable` once per controller instance.

        Voice commands rely on the recorder's own VAD to gate mid-capture
        finalization (`LazyLiveDictationService.SILENCE_THRESHOLD_SECONDS`'s
        docstring has the mechanism); without it the recorder forwards every
        frame and a segment only finalizes when the capture stops, so a
        command spoken mid-capture never fires. That degrade path is
        otherwise silent, so this tells the user once.

        `service._audio_service` is read with the same defensive
        `getattr`-only pattern `_release()` uses: a fake or a service that
        has not populated the attribute yet reports neither `True` nor
        `False` from the inner `getattr`, and only an explicit `False` (VAD
        was requested and did not come up) counts as degraded.

        Args:
            service: The dictation service this capture just started on.
        """
        if self._vad_unavailable_announced:
            return
        audio = getattr(service, "_audio_service", None)
        if getattr(audio, "use_vad", None) is False:
            self._vad_unavailable_announced = True
            logger.warning(
                "Console dictation started without VAD; voice commands "
                "cannot finalize mid-capture this session"
            )
            self._emit(VoiceVadUnavailable())

    def stop(self) -> None:
        """End capture and commit. No-op unless currently listening."""
        with self._state_lock:
            if self._state != STATE_LISTENING:
                logger.debug("Console dictation stop ignored in state {}", self._state)
                return
            self._state = STATE_FINISHING
        # Same guard `start()` carries, for the same reason: nothing else
        # unwinds `finishing`, so a raising emit or a `spawn()` that fails to
        # schedule would wedge the machine there forever with `is_active`
        # true. `_finish()` is an exception boundary (see its docstring), so
        # with an inline `spawn` this `try` cannot transitively swallow
        # `_finish()`'s own `_fail()` and cascade a mislabeled failure.
        try:
            self._emit(VoiceStateChanged(STATE_FINISHING))
            self._spawn(self._finish)
        except Exception as exc:  # noqa: BLE001 - finishing must never wedge
            logger.opt(exception=True).warning(
                "Console dictation could not be finished"
            )
            # The microphone is live and no worker will ever run `_finish()`
            # now, so drop it here rather than leave it recording behind an
            # idle state machine.
            service = self._claim_service()
            if service is not None:
                self._release(service)
            self._fail(str(exc))
            return

    def _finish(self) -> None:
        """Blocking half of stop(); always runs via `spawn`.

        An exception boundary, exactly like `_begin()`: with an inline
        `spawn` this runs synchronously inside `stop()`'s try around the
        `spawn()` call, and `_run_finish()`'s `_fail()` has a raising emit as
        its whole reason for existing -- letting that reach `stop()`'s guard
        would re-fire a second, mislabeled `VoiceFailed` describing this
        method's plumbing instead of the real cause.
        """
        try:
            self._run_finish()
        except Exception:  # noqa: BLE001 - nothing may escape _finish(); see docstring
            logger.opt(exception=True).warning(
                "Console dictation _finish() raised unexpectedly"
            )

    def _run_finish(self) -> None:
        """The actual work of `_finish()`, shielded from its caller by `_finish()`."""
        service = self._claim_service()
        try:
            result = service.stop_dictation() if service is not None else None
        except Exception as exc:  # noqa: BLE001
            # Imported only on the stop-side failure path: keeping the STT
            # package out of this module's import graph preserves cheap
            # Console startup and the existing import-cost contract.
            from ..STT.dispatch_coordinator import RetryableDictationFailure

            if isinstance(exc, RetryableDictationFailure):
                retry_action = None
                if (
                    service is not None
                    and "faster-whisper" in installed_local_providers()
                    and _faster_whisper_model_is_local(DICTATION_FAST_MODEL_DEFAULT)
                ):
                    transcriber = service.transcription_service
                    language = getattr(service, "language", DEFAULT_LANGUAGE)
                    retry_action = self._build_faster_whisper_retry(
                        transcriber,
                        language,
                        exc.retry_buffer,
                    )
                    with self._state_lock:
                        self._retry_action = retry_action
                else:
                    self.clear_retry()
                if service is not None:
                    self._release(service)
                self._fail(
                    str(exc),
                    retry_available=retry_action is not None,
                )
                return
            logger.opt(exception=True).warning("Console dictation failed to stop")
            # The service was already claimed, so nothing else will ever
            # release it: without this, a `stop_dictation()` that raises
            # (`Thread.join(timeout=nan)` -> ValueError is one real way to get
            # here) leaves a live microphone behind an idle state machine.
            # `_release` never raises, so it cannot disturb the raising-emit
            # contract `_fail()` depends on.
            if service is not None:
                self._release(service)
            self._fail(str(exc))
            return
        self.clear_retry()
        # How many bytes the recorder delivered, and whether the transcription
        # thread actually finished. Without this the caller can only guess from
        # an empty transcript -- and it guessed "microphone", every time.
        self._last_capture_outcome = capture_outcome_from(result)
        # Belt-and-braces: `LazyLiveDictationService.stop_dictation()` has
        # historically returned successfully without releasing capture, so
        # the Console does not trust the dependency alone. `stop_recording()`
        # early-returns when not already recording, so releasing again here
        # cannot double-stop a service that already released itself
        # correctly -- it logs a warning at worst.
        if service is not None:
            self._release(service)
        self._enter_idle()

    @staticmethod
    def _build_faster_whisper_retry(
        transcriber: Any,
        language: str,
        retry_buffer: Any,
    ) -> Callable[[], tuple[str, ...]]:
        """Build one replay over exactly the retained logical boundaries."""

        def _retry() -> tuple[str, ...]:
            try:
                source = retry_buffer.source
                frame_bytes = source.channels * source.sample_width
                start_frame = 0
                texts: list[str] = []
                for end_frame in retry_buffer.segment_end_frames:
                    audio = source.audio[
                        start_frame * frame_bytes : end_frame * frame_bytes
                    ]
                    start_frame = end_frame
                    if not audio:
                        continue
                    result = transcriber.transcribe_buffer(
                        audio_data=audio,
                        sample_rate=source.sample_rate,
                        channels=source.channels,
                        sample_width=source.sample_width,
                        provider=DICTATION_FAST_MODEL_PROVIDER,
                        model=DICTATION_FAST_MODEL_DEFAULT,
                        language=language,
                        local_files_only=True,
                    )
                    text = result.get("text", "") if isinstance(result, dict) else ""
                    if isinstance(text, str) and text.strip():
                        texts.append(text.strip())
                return tuple(texts)
            except Exception:  # noqa: BLE001 - retry errors are sanitized
                logger.opt(exception=True).warning(
                    "Console dictation faster-whisper retry failed"
                )
                raise RuntimeError(DICTATION_RETRY_FAILED_REASON) from None

        return _retry

    def _enter_idle(self) -> None:
        """Atomically return to `idle`, re-checking abandonment.

        The mirror of `_enter_listening()`, and needed for the same reason:
        `_run_finish()` runs on a worker thread while `abandon()` fires from
        the UI thread, so teardown can complete while this is still in
        flight. Announcing `idle` again afterwards would emit a state change
        for a controller that has already been torn down -- and a later task
        treats `VoiceStateChanged(idle)` as the trigger to send a deferred
        message.
        """
        with self._state_lock:
            if self._abandoned:
                return
            self._state = STATE_IDLE
        self._emit(VoiceStateChanged(STATE_IDLE))

    def _claim_service(self) -> Any | None:
        """Take sole ownership of the current service, under `_state_lock`.

        Every other read-and-clear of `self._service` is serialized against
        `abandon()` this way. Without the lock, `abandon()` on the UI thread
        and `_run_finish()` on a worker can both come away with the same
        service (double release), or `_run_finish()` can call
        `stop_dictation()` on one `abandon()` has already released -- which
        lands in its `except` and reports a spurious failure after teardown.

        Returns:
            The service that was held, or None if there was none to take.
        """
        with self._state_lock:
            service, self._service = self._service, None
        return service

    def abandon(self) -> None:
        """Release the microphone without waiting on the 2s join.

        For teardown paths (unmount, app quit) where blocking would show up
        as a hang. Best effort by design. Safe to call from any state,
        including mid-`preparing`: sets a one-way latch that `_begin()`
        checks after it finishes building/starting a service, so a service
        that only comes into existence after this call still gets released
        instead of handed off to `listening`.
        """
        with self._state_lock:
            self._abandoned = True
            work = self._model_preparation
            if work is not None and not work.done.is_set():
                work.release_when_done = True
                work.handoff.set()
                work.capture_committed.set()
            service, self._service = self._service, None
            self._state = STATE_IDLE
            self._retry_action = None
        if service is not None:
            self._release(service)

    def _release(self, service: Any) -> None:
        """Best-effort microphone release, skipping the 2s join. Never raises.

        Used by `abandon()` at teardown, by `_run_begin()` when `abandon()`
        won the race, and by `stop()` when no worker will ever run
        `_finish()`.

        Beyond the audio stream, this must also tell the service's
        `DictationProcessor` daemon thread (`LazyLiveDictationService.
        _processing_loop`) to exit. That thread only ever gets stopped from
        inside `stop_dictation()`'s `stop_processing.set()` -- exactly the
        blocking join path `abandon()` exists to skip -- so without this the
        thread (and the service instance it holds a reference to) survives
        forever after every abandoned or mid-session-failed capture. No join
        here: `abandon()`'s entire point is that it never blocks.

        Args:
            service: The dictation service instance to release.
        """
        with self._state_lock:
            work = self._model_preparation
            if work is not None and work.service is service:
                if work.released:
                    return
                if not work.done.is_set():
                    work.release_when_done = True
                    work.handoff.set()
                    work.capture_committed.set()
                    return
                work.service = None
        self._release_service(service)
        self._retire_transcriber(service)

    def _retire_transcriber(self, service: Any) -> None:
        """Unload this press's transcriber once its processors have exited.

        Each press builds a fresh dictation service, so its transcriber is
        never reused. ``cleanup()`` drops its resident model and that model's
        managed artifact lease (TASK-33621.110.1, ADR-025/369), which Lab
        Delete and Backup's pause wait on. Never raises.

        Args:
            service: The dictation service just released.
        """
        transcriber = getattr(service, "built_transcription_service", None)
        cleanup = getattr(transcriber, "cleanup", None)
        if not callable(cleanup):
            return

        def retire() -> None:
            while not getattr(service, "maintenance_ready", True):
                time.sleep(self.WARMUP_POLL_SECONDS)
            try:
                cleanup()
            except Exception:  # noqa: BLE001 - teardown must never raise
                with self._state_lock:
                    self._retire_failed = True
                logger.opt(exception=True).warning(
                    "Console dictation transcriber cleanup failed"
                )

        if getattr(service, "maintenance_ready", True):
            retire()
            return
        thread = threading.Thread(
            target=retire, name="console-dictation-retire", daemon=True
        )
        with self._state_lock:
            self._retiring.add(thread)
        try:
            thread.start()
        except Exception:  # noqa: BLE001 - teardown must never raise
            with self._state_lock:
                self._retiring.discard(thread)
                self._retire_failed = True
            logger.opt(exception=True).warning(
                "Console dictation transcriber cleanup could not start"
            )

    @staticmethod
    def _release_service(service: Any) -> None:
        """Release capture/processor resources without joining native work."""
        abandon = getattr(service, "abandon", None)
        if callable(abandon):
            try:
                abandon()
            except Exception:  # noqa: BLE001 - teardown must never raise
                logger.opt(exception=True).debug(
                    "Console dictation service abandon failed"
                )
            return
        try:
            audio = getattr(service, "_audio_service", None)
            if audio is not None and hasattr(audio, "stop_recording"):
                audio.stop_recording()
        except Exception:  # noqa: BLE001 - teardown must never raise
            logger.opt(exception=True).debug("Console dictation abandon failed")
        try:
            stop_processing = getattr(service, "stop_processing", None)
            if stop_processing is not None and hasattr(stop_processing, "set"):
                stop_processing.set()
        except Exception:  # noqa: BLE001 - teardown must never raise
            logger.opt(exception=True).debug(
                "Console dictation abandon failed to stop the processing thread"
            )
