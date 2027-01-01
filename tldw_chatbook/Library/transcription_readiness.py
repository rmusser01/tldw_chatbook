"""Download-free transcription readiness checks, run off the UI thread."""

from __future__ import annotations

import importlib
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any


class TranscriptionReadinessError(RuntimeError):
    """A path-private readiness failure with an actionable remedy."""

    def __init__(self, reason: str, message: str) -> None:
        self.reason = reason
        super().__init__(message)


def parakeet_readiness_error(error: BaseException) -> TranscriptionReadinessError:
    """Describe missing model/VAD separately without exposing native paths.

    Args:
        error: The source-resolution or verification failure.

    Returns:
        A path-private readiness failure and its specific repair instruction.
    """
    code = getattr(getattr(error, "code", None), "value", None)
    if code == "managed_vad_unavailable":
        return TranscriptionReadinessError(
            "vad_missing",
            "Parakeet requires the managed Silero VAD dependency. Install Silero "
            "VAD in Lab > Models, or choose an external Parakeet folder "
            "and review its VAD install plan, then retry.",
        )
    if isinstance(error, FileNotFoundError) or code == "managed_source_unavailable":
        return TranscriptionReadinessError(
            "model_missing",
            "Parakeet model files are not installed for the selected language "
            "and precision. Install the matching model in Lab > Models "
            "(or Install verified Parakeet v2 INT8 for English/INT8), or select "
            "a complete local model folder, then retry.",
        )
    return TranscriptionReadinessError(
        "model_invalid",
        "The Parakeet model folder could not be verified. Select a complete "
        "model matching the language and precision, or install a verified "
        "model in Lab > Models, then retry.",
    )


def configured_auto_transcription() -> dict[str, Any]:
    """Read the settings that decide which engine Auto resolves to.

    Returns:
        ``default_provider`` and ``parakeet_mlx_model``, in the shape
        ``resolve_batch_stt_route`` and ``freeze_batch_stt_options`` accept, and
        ``remote_whisper`` when the default is a transcription server.
    """
    from tldw_chatbook.config import get_cli_setting
    from tldw_chatbook.Local_Ingestion.stt_batch_routing import (
        PARAKEET_MLX_DEFAULT_MODEL,
    )

    model = get_cli_setting("transcription.parakeet_model", None)
    if not isinstance(model, str) or not model.strip():
        model = PARAKEET_MLX_DEFAULT_MODEL
    provider = get_cli_setting("transcription.default_provider", None)
    if isinstance(provider, str):
        provider = provider.strip().lower()
    auto = {"default_provider": provider, "parakeet_mlx_model": model}
    if provider == "remote-whisper":
        auto["remote_whisper"] = configured_remote_whisper()
    return auto


def configured_remote_whisper() -> dict[str, str] | None:
    """Read the server that ``[transcription.remote_whisper]`` sends audio to.

    Returns:
        Its ``endpoint`` and ``model``, or ``None`` when it is turned off.
    """
    from tldw_chatbook.config import get_cli_setting
    from tldw_chatbook.Local_Ingestion.openai_transcription import DEFAULT_ENDPOINT

    remote = get_cli_setting("transcription.remote_whisper", None)
    if not isinstance(remote, Mapping) or not remote.get("enabled"):
        return None
    return {
        "endpoint": str(remote.get("api_endpoint") or DEFAULT_ENDPOINT),
        "model": str(
            remote.get("model")
            or get_cli_setting("transcription.default_model", None)
            or "whisper-1"
        ),
    }


def remote_whisper_job() -> tuple[str | None, tuple[str, Any] | None]:
    """Resolve what an import process needs to use the transcription server.

    That process never gets the config password, so it cannot read an encrypted
    key itself.

    Returns:
        The model, and the endpoint with its key wrapped so that no log or
        traceback prints it. Both ``None`` when the server is turned off.
    """
    from pydantic import SecretStr

    from tldw_chatbook.config import get_cli_setting
    from tldw_chatbook.Local_Ingestion.openai_transcription import remote_whisper_key

    remote = configured_remote_whisper()
    if remote is None:
        return None, None
    key = remote_whisper_key(get_cli_setting("transcription.remote_whisper", {}))
    return remote["model"], (remote["endpoint"], SecretStr(key))


def check_remote_whisper() -> None:
    """Refuse an import that a transcription server is certain to turn down.

    Raises:
        TranscriptionReadinessError: The server is off, or OpenAI has no key.
    """
    from tldw_chatbook.Chat.console_provider_endpoints import is_openai_https_url

    _, credential = remote_whisper_job()
    if credential is None:
        raise TranscriptionReadinessError(
            "server_off",
            "The transcription server is turned off in config.toml "
            "([transcription.remote_whisper] enabled). Turn it on, or choose "
            "another transcription provider, then retry.",
        )
    endpoint, key = credential
    if is_openai_https_url(endpoint) and not key.get_secret_value():
        raise TranscriptionReadinessError(
            "key_missing",
            "Audio and video are set to go to OpenAI, but no OpenAI key is "
            "available. Add one in Settings ▸ Providers & Models, or choose "
            "another transcription provider, then retry.",
        )


def check_auto_transcription(auto: Mapping[str, Any]) -> dict[str, Any]:
    """Record whether the Parakeet MLX engine Auto would use can run now.

    New configurations name Parakeet MLX whenever its package is installed, so
    an Auto import without the model must use Faster Whisper, not stop.

    Args:
        auto: The result of :func:`configured_auto_transcription`.

    Returns:
        A copy with ``parakeet_mlx_ready`` when Parakeet MLX is configured.
        Reads the disk and imports packages: call it off the UI thread.
    """
    if auto.get("default_provider") != "parakeet-mlx":
        return dict(auto)
    try:
        check_parakeet_mlx(auto["parakeet_mlx_model"])
    except (RuntimeError, OSError):  # Also a model store paused for a backup.
        return {**auto, "parakeet_mlx_ready": False}
    return {**auto, "parakeet_mlx_ready": True}


def note_auto_readiness(owner: Any, report: Any) -> Any:
    """Let an audio or video pre-check decide which engine Auto can use.

    Args:
        owner: The screen holding the captured transcription settings.
        report: The pre-check result for the selected source.

    Returns:
        ``report``, unchanged. Runs on the pre-check's worker thread, before
        the line that names the engine beside Start is drawn.
    """
    if "audio_video" in report.type_groups:
        owner._transcription_auto = check_auto_transcription(
            getattr(owner, "_transcription_auto", {})
        )
    return report


def freeze_audio_options(owner: Any, options: Mapping[str, Any]) -> dict[str, Any]:
    """Return import options naming the engine and model the form is showing.

    Args:
        owner: The screen holding the captured transcription settings.
        options: The form's audio/video options; never modified.

    Returns:
        A copy with Auto resolved to an exact engine. Options that cannot be
        routed come back unresolved: a text import must not fail over them, and
        the readiness check explains them for audio and video.
    """
    from tldw_chatbook.Local_Ingestion.stt_batch_routing import (
        BatchSTTRoutingError,
        freeze_batch_stt_options,
    )

    default_model = getattr(owner, "_transcription_default_model", "base") or "base"
    try:
        return freeze_batch_stt_options(
            options,
            default_model=default_model,
            **getattr(owner, "_transcription_auto", {}),
        )
    except BatchSTTRoutingError:
        return dict(options)


def freeze_queued_options(options: Mapping[str, Any]) -> dict[str, Any]:
    """Resolve what a queued job left open, using the current configuration.

    Args:
        options: The job's audio/video options; never modified.

    Returns:
        A copy that always has ``transcription_provider``. Jobs the Library
        form already froze come back unchanged.

    Raises:
        BatchSTTRoutingError: If the options cannot be routed.
    """
    from tldw_chatbook.Local_Ingestion.stt_batch_routing import freeze_batch_stt_options

    provider = options.get("transcription_provider")
    if provider is None:
        provider = "default"
    options = {**options, "transcription_provider": provider}
    if provider == "default" or (
        provider == "parakeet-mlx" and not options.get("parakeet_mlx_model")
    ):
        auto = configured_auto_transcription()
        if provider == "default":
            # ponytail: the queue calls this on the UI thread, so the first check
            # in a session can pause it briefly; resolve in the worker if noticed.
            auto = check_auto_transcription(auto)
        return freeze_batch_stt_options(
            options, default_model=configured_whisper_model(), **auto
        )
    return options


def configured_whisper_model() -> str:
    """Return the Whisper model Auto and a Faster Whisper retry use."""
    from tldw_chatbook.config import get_cli_setting
    from tldw_chatbook.Local_Ingestion.stt_batch_routing import whisper_model_or_base

    return whisper_model_or_base(get_cli_setting("transcription.default_model", "base"))


def faster_whisper_retry_options(options: Mapping[str, Any]) -> dict[str, Any]:
    """Return a failed job's audio options, switched to Faster Whisper.

    Args:
        options: The failed job's audio/video options; never modified.

    Returns:
        A copy naming Faster Whisper. A job that ran on another engine gets the
        configured model: its own model field was greyed out in the form.
    """
    retry = {**options, "transcription_provider": "faster-whisper"}
    if options.get("transcription_provider") != "faster-whisper":
        retry["model"] = retry["transcription_model"] = configured_whisper_model()
    return retry


def check_parakeet_mlx(model: str) -> None:
    """Refuse a Parakeet MLX import that cannot run or would start a download.

    Args:
        model: Repository name or local folder of the model to use.

    Raises:
        TranscriptionReadinessError: The package or the model is missing.
    """
    from tldw_chatbook.STT import speech_model_artifacts
    from tldw_chatbook.Utils import local_stt_providers

    if not local_stt_providers.provider_installed("parakeet-mlx"):
        raise TranscriptionReadinessError(
            "package_missing",
            "Parakeet MLX is not installed, or this computer is not an Apple "
            "Silicon Mac. On one, run in the Python environment that launches "
            "Chatbook: python -m pip install -e '.[mlx_whisper]'. Restart "
            "Chatbook, then retry, or choose Faster Whisper.",
        )
    if speech_model_artifacts.local_parakeet_mlx_dir(model) is not None:
        return
    raise TranscriptionReadinessError(
        "model_missing",
        "The configured Parakeet MLX model is not downloaded. "
        + (
            "Install it in Lab > Models, then retry, "
            if speech_model_artifacts.speech_model_pin("parakeet-mlx", model)
            else "Lab does not offer this model: download it to the Hugging Face "
            "cache, or set parakeet_model to a folder that holds its config.json "
            "and model.safetensors, then retry, "
        )
        + "or choose Faster Whisper.",
    )


def check_transcription_readiness(
    options: Mapping[str, Any],
    *,
    default_model: str = "base",
    parakeet_source_service: Any = None,
    transcribe_cpp_model_path: str | None = None,
    scope_id: str | None = None,
    import_module: Callable[[str], Any] = importlib.import_module,
) -> None:
    """Check only the selected runtime and local model; never load weights.

    Args:
        options: Captured audio/video import options.
        default_model: Whisper default from the captured configuration.
        parakeet_source_service: Existing app-owned Parakeet source service.
        transcribe_cpp_model_path: Configured direct-local GGUF path.
        scope_id: Disposable verification scope owned by this submission.
        import_module: Import boundary, injectable for dependency-free tests.

    Raises:
        TranscriptionReadinessError: A runtime, model or VAD is unavailable.
        ValueError: The selected provider or language route is invalid.
    """
    from tldw_chatbook.Local_Ingestion.stt_batch_routing import (
        resolve_batch_stt_model,
        resolve_batch_stt_route,
    )
    from tldw_chatbook.Library.ingest_capabilities import (
        field_gate_open,
        get_capabilities,
    )

    provider = options.get("transcription_provider") or "default"
    target = options.get("translation_target_language")
    if target is None:
        target = options.get("target_language")
    if (
        target is None
        and options.get("translate_to_english")
        and field_gate_open(
            "audio_video",
            "translate_to_english",
            {**options, "transcription_provider": provider},
        )
    ):
        target = "en"
    route = resolve_batch_stt_route(
        provider=provider,
        language=options.get("language"),
        target_language=target,
        precision=options.get("transcription_precision"),
        parakeet_mlx_model=options.get("parakeet_mlx_model"),
    )
    if route.provider == "parakeet-mlx":
        # Presence only: importing the package here would start its GPU runtime
        # in the app process.
        check_parakeet_mlx(route.model or "")
        return
    if route.provider == "remote-whisper":
        check_remote_whisper()
        return
    module, extra = {
        "faster-whisper": ("faster_whisper", "transcription_faster_whisper"),
        "parakeet-onnx": ("onnx_asr", "transcription_parakeet_onnx"),
        "transcribe-cpp": ("transcribe_cpp", "transcription_transcribe_cpp"),
    }[route.provider]
    try:
        import_module(module)
    except (ImportError, OSError):
        raise TranscriptionReadinessError(
            "package_missing",
            f"The {route.provider} runtime package or a native dependency is "
            "missing or cannot be imported. In the same Python environment "
            f"that launches Chatbook, run: python -m pip install -e '.[{extra}]'. "
            "Restart Chatbook, then retry.",
        ) from None

    if route.provider == "faster-whisper":
        from tldw_chatbook.Utils.path_validation import validate_path_simple

        model = (
            resolve_batch_stt_model(
                route,
                selected_model=options.get("model")
                or options.get("transcription_model"),
                default_model=default_model or "base",
            )
            or "base"
        )
        try:
            if Path(model).is_dir():
                root = Path(model)
            else:
                utilities = import_module("faster_whisper.utils")
                root = Path(utilities.download_model(model, local_files_only=True))
            root = validate_path_simple(
                root, require_exists=True, reject_shell_metacharacters=False
            )
            if not all(
                (root / name).is_file()
                for name in (
                    "model.bin",
                    "config.json",
                    "tokenizer.json",
                )
            ) or not any(
                (root / name).is_file()
                for name in ("vocabulary.json", "vocabulary.txt")
            ):
                raise FileNotFoundError
        except (OSError, ValueError, RuntimeError, ImportError):
            label = (
                model
                if model
                in next(
                    field.options
                    for field in get_capabilities("audio_video").fields
                    if field.name == "transcription_model"
                )
                else "selected"
            )
            raise TranscriptionReadinessError(
                "model_missing",
                f"Faster Whisper {label} model files are missing or incomplete. "
                "Download the selected model into the local Faster Whisper "
                "cache before retrying; installing the Python package does not "
                "download model files. "
                + (
                    "In Chatbook's Python environment, run: python -c "
                    f"\"from faster_whisper.utils import download_model; download_model('{label}')\""
                    if label != "selected"
                    else "Select an installed model, or download the matching model revision."
                ),
            ) from None
        return

    if route.provider == "parakeet-onnx":
        # The existing external-folder workflow verifies the exact files and
        # offers explicit VAD-install consent before it can enqueue anything.
        if str(options.get("transcription_model_dir") or "").strip():
            return
        from tldw_chatbook.STT.parakeet_sources import ParakeetSourceKey

        try:
            parakeet_source_service.resolve(
                ParakeetSourceKey.from_values(route.model, route.precision),
                scope_id=scope_id,
            )
        except (OSError, RuntimeError, ValueError) as error:
            raise parakeet_readiness_error(error) from None
        return

    from tldw_chatbook.Model_Artifacts.gguf_admission import validate_local_gguf

    if not transcribe_cpp_model_path:
        raise TranscriptionReadinessError(
            "model_missing",
            "transcribe.cpp needs a local GGUF model. Use Choose GGUF model "
            "in the Audio & video options, then retry.",
        )
    try:
        validate_local_gguf(transcribe_cpp_model_path)
    except (OSError, ValueError):
        raise TranscriptionReadinessError(
            "model_invalid",
            "The selected transcribe.cpp GGUF model is missing or invalid. "
            "Use Choose GGUF model to select a complete supported file, then retry.",
        ) from None
