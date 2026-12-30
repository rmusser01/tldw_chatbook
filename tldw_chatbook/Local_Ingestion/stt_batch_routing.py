"""Dependency-free routing policy for batch speech-to-text requests."""

import json
from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from tldw_chatbook.STT.routing import VALIDATED_V3_LANGUAGES


PARAKEET_V2_MODEL = "nemo-parakeet-tdt-0.6b-v2"
PARAKEET_V3_MODEL = "nemo-parakeet-tdt-0.6b-v3"
PARAKEET_MLX_DEFAULT_MODEL = "mlx-community/parakeet-tdt-0.6b-v2"

_DEFAULT_PROVIDER = "default"
_FASTER_WHISPER_PROVIDER = "faster-whisper"
_PARAKEET_PROVIDER = "parakeet-onnx"
_PARAKEET_MLX_PROVIDER = "parakeet-mlx"
_TRANSCRIBE_CPP_PROVIDER = "transcribe-cpp"
_REMOTE_WHISPER_PROVIDER = "remote-whisper"
_AUTO_LANGUAGE = "auto"
_OTHER_ENGINE_MODELS = ("parakeet", "nemo-parakeet", "canary", "qwen2-audio")
# Qodo review (task-1301 PR #1184): this set used to be a hand-duplicated
# copy of tldw_chatbook.STT.routing's validated-v3 allowlist. Now sourced
# from the one canonical declaration -- but batch routing's own gate is not
# "the v3 set", it's "every language Parakeet (v2 or v3) can serve": v2
# owns English, so it is unioned in explicitly here rather than folded into
# the canonical set (which must stay English-free -- RoutingPolicy enforces
# that). _parakeet_route below picks v2 vs v3 by language ("en" -> v2,
# everything else in this set -> v3); this set only gates "is this language
# servable by Parakeet at all".
_PARAKEET_V3_LANGUAGES = VALIDATED_V3_LANGUAGES | {"en"}


class BatchSTTRoutingError(ValueError):
    """Raised when a requested batch STT provider cannot serve a request."""


@dataclass(frozen=True)
class BatchSTTRoute:
    """Resolved batch STT provider settings."""

    requested_provider: str
    provider: str
    model: str | None
    requested_language: str
    target_language: str | None
    precision: str
    local_files_only: bool
    reason: str


def _is_openai_model(model: str) -> bool:
    """Whether a name is OpenAI's own: setup's Cloud choice saves these."""
    name = model.strip().lower()
    return name == "whisper-1" or name.startswith(("gpt-4o-", "gpt-transcribe"))


def whisper_model_or_base(configured: object) -> str:
    """Return the configured default model if Faster Whisper can load it.

    ``transcription.default_model`` is shared by every engine, and the first-run
    wizard writes the chosen engine's own model there.

    Args:
        configured: The raw ``transcription.default_model`` setting.

    Returns:
        The setting, or ``base`` when it is unusable or names another engine's model.
    """
    if not isinstance(configured, str) or not configured.strip():
        return "base"
    if _is_openai_model(configured) or Path(configured).name.lower().startswith(
        _OTHER_ENGINE_MODELS
    ):
        return "base"
    return configured.strip()


def remote_whisper_host(endpoint: object) -> str:
    """Return only the host of a transcription server, never a path or credentials."""
    try:
        return urlsplit(str(endpoint or "")).hostname or "an unnamed server"
    except ValueError:
        return "an unnamed server"


def resolve_batch_stt_model(
    route: BatchSTTRoute,
    *,
    selected_model: str | None = None,
    default_model: str | None = None,
) -> str | None:
    """Resolve the model without overriding an existing configured default.

    Args:
        route: The resolved provider/language route.
        selected_model: Explicit Faster Whisper model, when selected.
        default_model: Configured Auto model; None defers to worker config.

    Returns:
        The exact model, or None for deferred Auto or direct-local GGUF.
    """
    if route.model is not None:
        return route.model
    if route.provider != _FASTER_WHISPER_PROVIDER:
        return None
    if route.requested_provider == _FASTER_WHISPER_PROVIDER:
        # Jobs saved before TASK-64963 can name OpenAI's model here.
        if not selected_model or _is_openai_model(selected_model):
            return "base"
        return selected_model
    return default_model


def resolve_batch_stt_route(
    *,
    provider: object | None,
    language: object | None,
    target_language: object | None = None,
    precision: object | None = None,
    parakeet_defaults_enabled: bool = False,
    default_provider: object | None = None,
    parakeet_mlx_model: str | None = None,
    parakeet_mlx_ready: bool = True,
    vad_filter: bool = False,
    remote_whisper: Mapping[str, str] | None = None,
    diarize: bool = False,
) -> BatchSTTRoute:
    """Resolve a batch STT request to its permitted implementation.

    Args:
        provider: Requested provider, or ``None`` for the semantic default.
        language: Requested source language, or ``None`` for English.
        target_language: Translation target, when requested.
        precision: Optional Parakeet precision (``int8`` or ``f32``).
        parakeet_defaults_enabled: Whether the Parakeet default promotion gate is open.
        default_provider: The configured ``transcription.default_provider``. A
            Parakeet engine or ``remote-whisper`` named here serves the
            semantic default whenever it can do the work; any other value leaves
            the default unchanged.
        parakeet_mlx_model: The configured Parakeet MLX model name.
        parakeet_mlx_ready: Whether Parakeet MLX and its model are installed.
            When false, the semantic default uses faster-whisper instead.
        vad_filter: Whether the request needs the voice activity filter, which
            Parakeet MLX and a transcription server lack. Only the semantic
            default changes engine for it.
        remote_whisper: The configured transcription server, or ``None`` when
            it is turned off: the semantic default then uses faster-whisper.
        diarize: Whether the request needs speaker labels, which a server's
            untimed text cannot carry. Only the semantic default changes engine.

    Returns:
        The immutable routing decision.

    Raises:
        BatchSTTRoutingError: If the provider is unknown or an explicit Parakeet
            request cannot be fulfilled.
    """
    requested_provider = _normalize_provider(provider)
    requested_language = _normalize_source_language(language)
    normalized_target = _normalize_target_language(target_language)

    if requested_provider == _FASTER_WHISPER_PROVIDER:
        return _faster_whisper_route(
            requested_provider,
            requested_language,
            normalized_target,
            "explicit_faster_whisper",
        )

    if requested_provider == _PARAKEET_PROVIDER:
        return _parakeet_route(
            requested_provider,
            requested_language,
            normalized_target,
            precision,
        )

    if requested_provider == _PARAKEET_MLX_PROVIDER:
        return _parakeet_mlx_route(
            requested_provider,
            requested_language,
            normalized_target,
            parakeet_mlx_model,
        )

    if requested_provider == _TRANSCRIBE_CPP_PROVIDER:
        if normalized_target is not None:
            raise BatchSTTRoutingError(
                "transcribe-cpp does not support translation in Library batch ingest."
            )
        return BatchSTTRoute(
            requested_provider=requested_provider,
            provider=_TRANSCRIBE_CPP_PROVIDER,
            model=None,
            requested_language=requested_language,
            target_language=None,
            precision="native",
            local_files_only=True,
            reason="explicit_transcribe_cpp",
        )

    if requested_provider == _REMOTE_WHISPER_PROVIDER:
        if normalized_target is not None:
            raise BatchSTTRoutingError(
                "A transcription server does not support translation in Library "
                "imports. Retry with faster-whisper only for target en."
            )
        return _remote_whisper_route(requested_provider, requested_language)

    if requested_provider != _DEFAULT_PROVIDER:
        raise BatchSTTRoutingError(
            f"Unsupported batch STT provider: {requested_provider}"
        )

    if default_provider == _REMOTE_WHISPER_PROVIDER and remote_whisper:
        if normalized_target is None and not vad_filter and not diarize:
            return _remote_whisper_route(requested_provider, requested_language)
        return _faster_whisper_route(
            requested_provider,
            requested_language,
            normalized_target,
            "translation_requires_faster_whisper"
            if normalized_target is not None
            else "vad_requires_faster_whisper"
            if vad_filter
            else "diarization_requires_faster_whisper",
        )

    uses_mlx = default_provider == _PARAKEET_MLX_PROVIDER
    if not (
        uses_mlx or default_provider == _PARAKEET_PROVIDER or parakeet_defaults_enabled
    ):
        return _faster_whisper_route(
            requested_provider,
            requested_language,
            normalized_target,
            "parakeet_promotion_gate_closed",
        )

    if normalized_target is not None:
        return _faster_whisper_route(
            requested_provider,
            requested_language,
            normalized_target,
            "translation_requires_faster_whisper",
        )
    if requested_language == _AUTO_LANGUAGE or requested_language not in (
        _parakeet_mlx_languages(parakeet_mlx_model)
        if uses_mlx
        else _PARAKEET_V3_LANGUAGES
    ):
        return _faster_whisper_route(
            requested_provider,
            requested_language,
            normalized_target,
            "language_requires_faster_whisper",
        )
    if uses_mlx and (vad_filter or not parakeet_mlx_ready):
        return _faster_whisper_route(
            requested_provider,
            requested_language,
            normalized_target,
            "vad_requires_faster_whisper" if vad_filter else "parakeet_mlx_not_ready",
        )
    if uses_mlx:
        return _parakeet_mlx_route(
            requested_provider,
            requested_language,
            normalized_target,
            parakeet_mlx_model,
        )
    return _parakeet_route(
        requested_provider,
        requested_language,
        normalized_target,
        precision,
    )


def freeze_batch_stt_options(
    options: Mapping[str, Any],
    *,
    default_model: str,
    default_provider: object | None = None,
    parakeet_mlx_model: str | None = None,
    parakeet_mlx_ready: bool = True,
    remote_whisper: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Replace Auto with the engine it resolves to, and capture its model.

    A queued job must run what the form showed, not what the configuration
    says by the time the job starts.

    Args:
        options: Audio/video import options; never modified.
        default_model: Configured Whisper model for Auto.
        default_provider: The configured ``transcription.default_provider``.
        parakeet_mlx_model: The configured Parakeet MLX model name.
        parakeet_mlx_ready: Whether Parakeet MLX and its model are installed.
        remote_whisper: The configured transcription server, or ``None``. Its
            address and model are not captured: they are read when the job
            starts, so that a retry uses a corrected setting.

    Returns:
        A copy naming an exact provider and, where it applies, its model.

    Raises:
        BatchSTTRoutingError: If the options cannot be routed.
    """
    frozen = dict(options)
    provider = options.get("transcription_provider") or _DEFAULT_PROVIDER
    if provider == _DEFAULT_PROVIDER:
        target = options.get("translation_target_language")
        if target is None:
            target = options.get("target_language")
        if target is None and options.get("translate_to_english"):
            target = "en"
        provider = resolve_batch_stt_route(
            provider=provider,
            language=options.get("language"),
            target_language=target,
            default_provider=default_provider,
            parakeet_mlx_model=parakeet_mlx_model,
            parakeet_mlx_ready=parakeet_mlx_ready,
            vad_filter=bool(options.get("vad_filter")),
            remote_whisper=remote_whisper,
            diarize=bool(options.get("diarization")),
        ).provider
        if provider == _FASTER_WHISPER_PROVIDER:
            frozen["transcription_model"] = frozen["model"] = default_model
        if provider == _PARAKEET_PROVIDER:
            # Greyed out under Auto: values left from an earlier explicit
            # choice must not decide this import.
            frozen.pop("transcription_model_dir", None)
            frozen.pop("transcription_precision", None)
        frozen["transcription_provider"] = provider
    if provider == _PARAKEET_MLX_PROVIDER:
        # Its own key: the inert Whisper model field keeps its value, and
        # Parakeet MLX asked for "base" fails to load.
        frozen["parakeet_mlx_model"] = parakeet_mlx_model
    return frozen


def _normalize_provider(provider: object | None) -> str:
    if provider is None:
        return _DEFAULT_PROVIDER
    if not isinstance(provider, str):
        raise BatchSTTRoutingError("Batch STT provider must be a string.")
    return provider


def _normalize_source_language(language: object | None) -> str:
    """Normalize a source language, defaulting omitted values to English."""
    if language is None:
        return "en"
    if not isinstance(language, str):
        raise BatchSTTRoutingError("Batch STT language must be a string.")
    normalized = language.strip().lower()
    return normalized or "en"


def _normalize_target_language(language: object | None) -> str | None:
    """Normalize an optional target language."""
    if language is None:
        return None
    if not isinstance(language, str):
        raise BatchSTTRoutingError("Batch STT target_language must be a string.")
    return language.strip().lower() or None


def _normalize_parakeet_precision(precision: object | None) -> str:
    if precision is None:
        return "int8"
    if not isinstance(precision, str):
        raise BatchSTTRoutingError("Parakeet precision must be a string.")
    normalized = precision.strip().lower() or "int8"
    if normalized not in {"int8", "f32"}:
        raise BatchSTTRoutingError(
            "Unsupported Parakeet precision; choose int8 or f32."
        )
    return normalized


def _parakeet_route(
    requested_provider: str,
    requested_language: str,
    target_language: str | None,
    precision: object | None,
) -> BatchSTTRoute:
    if target_language is not None:
        raise BatchSTTRoutingError(
            "Parakeet does not support translation. Retry with faster-whisper "
            "only for target en."
        )
    if (
        requested_language == _AUTO_LANGUAGE
        or requested_language not in _PARAKEET_V3_LANGUAGES
    ):
        raise BatchSTTRoutingError(
            "Parakeet does not support this language. Retry with faster-whisper."
        )

    model = PARAKEET_V2_MODEL if requested_language == "en" else PARAKEET_V3_MODEL
    return BatchSTTRoute(
        requested_provider=requested_provider,
        provider=_PARAKEET_PROVIDER,
        model=model,
        requested_language=requested_language,
        target_language=target_language,
        precision=_normalize_parakeet_precision(precision),
        local_files_only=True,
        reason="parakeet_v2_english"
        if model == PARAKEET_V2_MODEL
        else "parakeet_v3_language",
    )


# ponytail: read once per path; a folder whose model is swapped needs a restart.
@lru_cache(maxsize=8)
def _is_parakeet_v3(model: str) -> bool:
    """Return whether a Parakeet model is the multilingual v3.

    A local folder is judged by its own config, not its name: the v3 vocabulary
    has 8,192 entries, the English-only models have 1,024.
    """
    model = model.strip()
    if not model:
        return False
    try:
        config = json.loads((Path(model) / "config.json").read_text(encoding="utf-8"))
        return len(config["joint"]["vocabulary"]) > 4096
    except (OSError, ValueError, KeyError, TypeError):
        return "-v3" in Path(model).name.lower()


def _parakeet_mlx_languages(model: str | None) -> frozenset[str] | set[str]:
    """Return the languages a Parakeet MLX model serves; only v3 is multilingual."""
    if model is not None and not isinstance(model, str):
        raise BatchSTTRoutingError("The Parakeet MLX model must be a string.")
    if _is_parakeet_v3((model or "").strip() or PARAKEET_MLX_DEFAULT_MODEL):
        return _PARAKEET_V3_LANGUAGES
    return {"en"}


def _parakeet_mlx_route(
    requested_provider: str,
    requested_language: str,
    target_language: str | None,
    model: str | None,
) -> BatchSTTRoute:
    if target_language is not None:
        raise BatchSTTRoutingError(
            "Parakeet MLX does not support translation. Retry with faster-whisper "
            "only for target en."
        )
    if requested_language not in _parakeet_mlx_languages(model):
        raise BatchSTTRoutingError(
            "The configured Parakeet MLX model does not support this language. "
            "Retry with faster-whisper."
        )
    return BatchSTTRoute(
        requested_provider=requested_provider,
        provider=_PARAKEET_MLX_PROVIDER,
        model=model or PARAKEET_MLX_DEFAULT_MODEL,
        requested_language=requested_language,
        target_language=None,
        precision="native",
        local_files_only=True,
        reason="parakeet_mlx",
    )


def _remote_whisper_route(
    requested_provider: str, requested_language: str
) -> BatchSTTRoute:
    return BatchSTTRoute(
        requested_provider=requested_provider,
        provider=_REMOTE_WHISPER_PROVIDER,
        model=None,
        requested_language=requested_language,
        target_language=None,
        precision="native",
        local_files_only=False,
        reason="remote_whisper",
    )


def _faster_whisper_route(
    requested_provider: str,
    requested_language: str,
    target_language: str | None,
    reason: str,
) -> BatchSTTRoute:
    if target_language is not None and target_language != "en":
        raise BatchSTTRoutingError(
            "faster-whisper translation only supports target en."
        )
    return BatchSTTRoute(
        requested_provider=requested_provider,
        provider=_FASTER_WHISPER_PROVIDER,
        model=None,
        requested_language=requested_language,
        target_language=target_language,
        precision="int8",
        local_files_only=True,
        reason=reason,
    )
